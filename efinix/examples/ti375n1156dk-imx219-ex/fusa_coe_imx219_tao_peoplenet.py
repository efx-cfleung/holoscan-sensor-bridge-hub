# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Portions Copyright (c) 2013-2026, Efinix Inc.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Single IMX219 sensor on Efinix Ti375N1156 via FusaCoeCaptureOp, running TAO PeopleNet
# (person + face detection) and overlaying the boxes on the live video in Holoviz.
# Mechanical sensor swap of examples/fusa_coe_imx274_tao_peoplenet.py -- see that file's own
# header for the capture/inference merge rationale. Capture bring-up matches
# examples/fusa_coe_imx219_body_pose_estimation.py (packetizer optional + Imx219Cam).
#
#   FusaCoeCaptureOp -> [PackedFormatConverterOp | CsiToBayerOp] -> ImageProcessorOp ->
#     BayerDemosaicOp -> ImageShiftToUint8Op
#     -> (a) HolovizOp "video" image layer
#     -> (b) ResizeOp -> ConvertToOp -> FormatInferenceInputOp -> InferenceOp -> PostprocessorOp
#          -> HolovizOp "person"/"faces" geometry layers
#
# packetizer_enabled is on unless --no-packetizer is supplied or the mode is RAW_8.
#
# Usage:
#   fusa_coe_imx219_tao_peoplenet.py [OPTIONS]
#
# Options:
#   --interface NAME    Override the Ethernet interface (default: read from board metadata)
#   --engine PATH       TAO PeopleNet ONNX model path (default: examples/resnet34_peoplenet_int8.onnx)
#   --frame-limit N     Number of frames to capture (default: unlimited)
#   --headless          Run without opening a window (still renders, presents nowhere)
#   --fullscreen        Run in fullscreen mode
#   --log-level N       Python logging level (default: 20 = INFO)

import argparse
import logging
import os
import signal
import sys
from datetime import timedelta

import cupy as cp
import hololink as hl
import holoscan as hs
import holoscan_vision
import holoscan_visualization as hz  # noqa: F401 -- registers "holoscan.visualization.HolovizOp"
import imx219
import numpy as np
from cuda.bindings import driver as cuda_driver

# PeopleNet has three output classes: 0 person, 1 bag, 2 face. Only person/face are shown,
# matching the old app's own selection (bag is decoded but discarded).
_PERSON_FACE_BOX_CHANNELS = [0, 1, 2, 3, 8, 9, 10, 11]
_PERSON_FACE_SCORE_CHANNELS = [0, 2]

# Bounded-window pairing for InferenceOp's two sibling output ports (scores, boxes), which it
# always emits together from the same compute() call.
_INFERENCE_OUTPUT_PAIRING_WINDOW = timedelta(microseconds=500)

# Conservative overlay capacity: PeopleNet's 34x60 grid yields far more candidate boxes per
# class than real people/faces visible in one frame after NMS; 64 is generous headroom, not a
# value derived from the model itself.
_MAX_OVERLAY_BOXES = 64

# Allow up to 500 ms between an overlay's capture time and the video trigger.
# SDK 5.0 does not redraw geometry on frames without a new overlay sample.
_OVERLAY_MAX_AGE = timedelta(milliseconds=500)


def _cuda_check(result):
    err = result[0]
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        _, description = cuda_driver.cuGetErrorString(err)
        raise RuntimeError(f"CUDA error: {description}")
    if len(result) == 2:
        return result[1]
    return result[1:]


def _resolve_fusa_coe_geometry(pixel_format, width, height, packetizer_enabled):
    # Resolve 64-byte HSB-aligned CSI geometry for FusaCoeCaptureOp with a pure-Python sensor.
    fmt_int = int(pixel_format)
    if hasattr(hl, "resolve_geometry_from_dimensions"):
        return hl.resolve_geometry_from_dimensions(fmt_int, width, height, packetizer_enabled)
    if fmt_int == int(hl.PixelFormat.RAW_8):
        csi_line_bytes = width
        fmt_name = "raw_8"
    elif fmt_int == int(hl.PixelFormat.RAW_10):
        csi_line_bytes = width * 5 // 4
        fmt_name = "raw_10"
    elif fmt_int == int(hl.PixelFormat.RAW_12):
        csi_line_bytes = width * 3 // 2
        fmt_name = "raw_12"
    else:
        raise ValueError(f"Unsupported pixel format: {pixel_format}")

    if packetizer_enabled:
        program = hl.get_packetizer_program(fmt_int)
        if not program.packetizes():
            raise RuntimeError(f"The packetizer has no program for pixel format {fmt_name}")
        bytes_per_line = program.padded_output_size(csi_line_bytes)
    else:
        bytes_per_line = hl.round_up(csi_line_bytes, 8)

    return {
        "start_byte": 0,
        "bytes_per_line": int(bytes_per_line),
        "pixel_width": int(width),
        "pixel_height": int(height),
        "pixel_format": fmt_name,
        "trailing_bytes": 0,
    }


def import_tensor(tensor, stream):
    """Borrow a read-only GPU view; callers finish reads before compute returns."""
    return cp.from_dlpack(tensor.__dlpack__(stream=stream.ptr, max_version=(1, 0), copy=False))


def emit_host_tensor(port, values, options):
    values = np.ascontiguousarray(values, dtype=np.float32).ravel()
    port.emit(hs.Tensor.as_tensor(values), options=options)


def wait_for_completion(session, observer=None, frame_limit=0):
    """Notice runtime failure as well as capture completion, including multi-leg observers."""
    interrupted = False
    try:
        if observer is None:
            session.wait()
        while observer is not None and not session.wait(timeout=0.1):
            if frame_limit:
                with observer.condition:
                    done = (
                        observer._done_locked()
                        if hasattr(observer, "_done_locked")
                        else observer.count >= frame_limit
                    )
                if done:
                    session.request_stop()
    except KeyboardInterrupt:
        interrupted = True
        session.request_stop()
        session.wait()
    incomplete = bool(
        frame_limit and (interrupted or session.termination == hs.RunTermination.STOPPED)
    )
    if incomplete:
        print("Capture incomplete: bounded run was interrupted or stopped.", file=sys.stderr)
    return (
        incomplete
        or session.termination == hs.RunTermination.FAILED
        or any(
            diag.severity == hs.diagnostics.DiagnosticSeverity.ERROR for diag in session.diagnostics
        )
    )


class ImageShiftToUint8Op(hs.Operator):
    """Right-shifts a 16-bit image down to 8 bits per channel (shift=8 keeps the high byte).
    Uses an SDK-owned output buffer so native CUDA consumers can track its lifetime."""

    input = hs.Input("input", hs.schema.Image)
    output = hs.Output("output", hs.schema.Image)

    shift = hs.Param(0)

    def setup(self, spec):
        spec.input(self.input, queue_depth=4)
        spec.output(self.output).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                dtype=hs.tensor.DLDataType(1, 8, 1),
                rank=3,
            ),
            hs.tensor.byte_span(3840 * 2160 * 3),
            field="data",
        )

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.input))

    def compute(self, context):
        # TensorRT may capture concurrently; avoid implicit legacy-stream dependencies.
        # Keep the stream alive through SDK callback-exit completion recording.
        if not hasattr(self, "_cupy_stream"):
            self._cupy_stream = cp.cuda.Stream(non_blocking=True)
            self._input_views = []
        with self._cupy_stream as stream:
            try:
                self._compute(context, stream)
            finally:
                stream.synchronize()
                self._input_views.clear()

    def _compute(self, context, stream):
        sample = self.input.receive()
        image = sample.data
        # Import versioned DLPack without copying, using an explicit consumer stream.
        # Complete GPU reads before returning from this callback.
        capsule = image.data.__dlpack__(stream=stream.ptr, max_version=(1, 0), copy=False)
        cp_frame = cp.from_dlpack(capsule)
        self._input_views.append(cp_frame)
        descriptor = hs.schema.Image(
            height=image.height,
            width=image.width,
            encoding=hs.schema.image.ImageEncoding.RGB8,
        )
        request = hs.tensor.LoanRequest(shape=cp_frame.shape, dtype=hs.tensor.DLDataType(1, 8, 1))
        # Keep the camera's capture time, which BayerDemosaicOp passes on: HolovizOp draws
        # the overlays captured no later than this frame with it.
        provenance = hs.sensor_io.ProvenanceAccumulator()
        provenance.observe(sample.metadata)
        options = provenance.emit_options(hs.sensor_io.CaptureTimePolicy.EARLIEST)
        with self.output.allocate_tensors(descriptor, {"data": request}, options=options) as loan:
            tensor = loan.tensors["data"]
            memory = cp.cuda.UnownedMemory(tensor.data, cp_frame.size, tensor)
            destination = cp.ndarray(
                cp_frame.shape,
                dtype=cp.uint8,
                memptr=cp.cuda.MemoryPointer(memory, 0),
            )
            # Finish the CuPy write before the loan publishes to native consumers.
            cp.right_shift(cp_frame, self.shift, out=destination, casting="unsafe")
            stream.synchronize()


class FormatInferenceInputOp(hs.Operator):
    """Transposes HWC->CHW and adds a batch dimension, matching InferenceOp's expected input
    layout. Keeps the original CPU roundtrip and publishes contiguous data
    through an SDK-owned CUDA output buffer."""

    input = hs.Input("input", hs.schema.Image)
    output = hs.Output("output", hs.payload.Tensor)

    width = hs.Param(960)
    height = hs.Param(544)

    def setup(self, spec):
        spec.input(self.input, queue_depth=4)
        spec.output(self.output).produces_tensor(
            hs.tensor.OutputSpec(
                storage="runtime_pool",
                memory_kind=hs.tensor.MemoryKind.CUDA_DEVICE,
                dtype=hs.tensor.DLDataType(2, 32, 1),
                rank=4,
            ),
            hs.tensor.byte_span(1 * 3 * self.height * self.width * 4),
        )

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.input))

    def compute(self, context):
        # TensorRT may capture concurrently; avoid implicit legacy-stream dependencies.
        # Keep the stream alive through SDK callback-exit completion recording.
        if not hasattr(self, "_cupy_stream"):
            self._cupy_stream = cp.cuda.Stream(non_blocking=True)
            self._input_views = []
        with self._cupy_stream as stream:
            try:
                self._compute(context, stream)
            finally:
                stream.synchronize()
                self._input_views.clear()

    def _compute(self, context, stream):
        sample = self.input.receive()
        image = sample.data
        provenance = hs.sensor_io.ProvenanceAccumulator()
        provenance.observe(sample.metadata)
        options = provenance.emit_options(hs.sensor_io.CaptureTimePolicy.EARLIEST)
        capsule = image.data.__dlpack__(stream=stream.ptr, max_version=(1, 0), copy=False)
        frame = cp.from_dlpack(capsule)
        self._input_views.append(frame)
        tensor = frame.get()
        tensor = np.moveaxis(tensor, 2, 0)[None]
        tensor = np.ascontiguousarray(tensor, dtype=np.float32)
        with self.output.allocate_tensor(
            shape=tensor.shape, dtype="float32", options=options
        ) as loan:
            memory = cp.cuda.UnownedMemory(loan.tensor.data, tensor.nbytes, loan.tensor)
            destination = cp.ndarray(
                tensor.shape, dtype=cp.float32, memptr=cp.cuda.MemoryPointer(memory, 0)
            )
            destination.set(tensor)
            stream.synchronize()


class PostprocessorOp(hs.Operator):
    """Reparameterizes PeopleNet's grid-encoded boxes, runs NMS, emits flat float32
    [x0,y0,x1,y1, ...] box arrays for HolovizOp's rectangle_list geometry layers (4 floats per
    box, confirmed against holoscan_visualization's own kGeometryRectFloats constant). Box math
    (reparameterize_boxes/nms) ported unchanged from this repo's own HSDK4-era
    tao_peoplenet.py PostprocessorOp; only I/O changed to HSDK5's typed ports and the new flat
    rank-1-tensor geometry format (the old code's final (1, N, 2) point-pair reshape, for the
    old HolovizOp InputSpec convention, becomes a flat (4*N,) ravel here instead)."""

    in_scores = hs.Input("in_scores", hs.payload.Tensor)
    in_boxes = hs.Input("in_boxes", hs.payload.Tensor)
    person = hs.Output("person", hs.payload.Tensor)
    faces = hs.Output("faces", hs.payload.Tensor)

    iou_threshold = hs.Param(0.15)
    score_threshold = hs.Param(0.5)
    image_width = hs.Param(0)
    image_height = hs.Param(0)
    box_scale = hs.Param(0.0)
    box_offset = hs.Param(0.0)
    grid_height = hs.Param(0)
    grid_width = hs.Param(0)

    def setup(self, spec):
        spec.input(self.in_scores, queue_depth=4)
        spec.input(self.in_boxes, queue_depth=4)
        spec.output(self.person)
        spec.output(self.faces)

    def contract(self):
        return (
            hs.Contract()
            .trigger(
                hs.OnAligned(
                    ports=[self.in_scores, self.in_boxes],
                    window=_INFERENCE_OUTPUT_PAIRING_WINDOW,
                )
            )
            .input(self.in_scores, hs.Exact())
            .input(self.in_boxes, hs.Exact())
        )

    def compute(self, context):
        # Keep the stream alive through SDK callback-exit completion recording.
        if not hasattr(self, "_cupy_stream"):
            self._cupy_stream = cp.cuda.Stream(non_blocking=True)
            self._input_views = []
        with self._cupy_stream as stream:
            try:
                self._compute(context, stream)
            finally:
                stream.synchronize()
                self._input_views.clear()

    def _compute(self, context, stream):
        # ONNX models produce a singleton batch dimension that we skip.
        boxes_sample = self.in_boxes.receive()
        scores_sample = self.in_scores.receive()
        # Overlay geometry describes the aligned inference inputs, not this activation.
        provenance = hs.sensor_io.ProvenanceAccumulator()
        provenance.observe(boxes_sample.metadata)
        provenance.observe(scores_sample.metadata)
        self._overlay_options = provenance.emit_options(hs.sensor_io.CaptureTimePolicy.EARLIEST)
        boxes = import_tensor(boxes_sample.data, stream)
        self._input_views.append(boxes)
        scores = import_tensor(scores_sample.data, stream)
        self._input_views.append(scores)
        boxes = boxes[0, ...]
        scores = scores[0, ...]

        boxes = boxes[_PERSON_FACE_BOX_CHANNELS, ...][None]
        scores = scores[_PERSON_FACE_SCORE_CHANNELS, ...][None]

        outputs = {}
        for i, label in enumerate(("person", "faces")):
            label_boxes, label_scores = self._reparameterize_boxes(
                boxes[:, 0 + i * 4 : 4 + i * 4, ...],
                scores[:, i, ...][None],
            )
            label_boxes, _ = self._nms(label_boxes, label_scores, _MAX_OVERLAY_BOXES)
            if len(label_boxes) == 0:
                outputs[label] = np.zeros((0,), dtype=np.float32)
            else:
                label_boxes[:, [0, 2]] /= self.image_width
                label_boxes[:, [1, 3]] /= self.image_height
                outputs[label] = cp.asnumpy(label_boxes).astype(np.float32).ravel()

        emit_host_tensor(self.person, outputs["person"], self._overlay_options)
        emit_host_tensor(self.faces, outputs["faces"], self._overlay_options)

    def _nms(self, boxes, scores, max_detections):
        """Non-max suppression (NMS). boxes: array (4, n); scores: array (n,).
        Returns boxes: array (m, 4), scores: array (m,)."""
        if len(boxes) == 0:
            return cp.asarray([]), cp.asarray([])

        x0, y0, x1, y1 = boxes[0, :], boxes[1, :], boxes[2, :], boxes[3, :]
        area = (x1 - x0 + 1) * (y1 - y0 + 1)
        indices = cp.argsort(scores)

        boxes_out, scores_out = [], []
        while len(indices) > 0:
            index = indices[-1]
            boxes_out.append(boxes[:, index])
            scores_out.append(scores[index])
            if len(boxes_out) >= max_detections:
                break

            x00 = cp.maximum(x0[index], x0[indices[:-1]])
            x11 = cp.minimum(x1[index], x1[indices[:-1]])
            y00 = cp.maximum(y0[index], y0[indices[:-1]])
            y11 = cp.minimum(y1[index], y1[indices[:-1]])

            width = cp.maximum(0, x11 - x00 + 1)
            height = cp.maximum(0, y11 - y00 + 1)
            overlap = width * height
            union = area[index] + area[indices[:-1]] - overlap
            iou = overlap / union

            left = cp.where(iou < self.iou_threshold)
            indices = indices[left]

        return cp.asarray(boxes_out), cp.asarray(scores_out)

    def _reparameterize_boxes(self, boxes, scores):
        """Reparameterize boxes from corner+width+height to corner+corner.
        boxes: array (1, 4, grid_height, grid_width); scores: array (1, 1, grid_height, grid_width).
        Returns boxes: array (4, n), scores: array (n,)."""
        cell_height = self.image_height / self.grid_height
        cell_width = self.image_width / self.grid_width

        mx, my = cp.meshgrid(cp.arange(self.grid_width), cp.arange(self.grid_height))
        mx = mx.astype(np.float32).reshape((1, 1, self.grid_height, self.grid_width))
        my = my.astype(np.float32).reshape((1, 1, self.grid_height, self.grid_width))

        xmin = -(boxes[0, 0, ...] + self.box_offset) * self.box_scale + mx * cell_width
        ymin = -(boxes[0, 1, ...] + self.box_offset) * self.box_scale + my * cell_height
        xmax = (boxes[0, 2, ...] + self.box_offset) * self.box_scale + mx * cell_width
        ymax = (boxes[0, 3, ...] + self.box_offset) * self.box_scale + my * cell_height
        boxes = cp.concatenate([xmin, ymin, xmax, ymax], axis=1)

        scores_mask = scores > self.score_threshold
        scores = scores[scores_mask]
        scores_mask = cp.repeat(scores_mask, 4, axis=1)
        boxes = boxes[scores_mask]

        n = int(boxes.size / 4)
        boxes = boxes.reshape(4, n)

        return boxes, scores


class DiscardImageOp(hs.Operator):
    """With --headless, HolovizOp renders into a CUDA image on its output instead of a window;
    the output must be consumed, and this drops each rendered frame."""

    input = hs.Input("input", hs.schema.Image)

    def setup(self, spec):
        spec.input(self.input, queue_depth=1)

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.input))

    def compute(self, context):
        self.input.receive_data()


def run(
    hololink_ip,
    timeout_ms,
    interface_override,
    no_packetizer,
    engine,
    frame_limit,
    headless,
    fullscreen,
):
    import holoscan_inference  # noqa: F401 -- deferred; see tao_peoplenet_imx477.py's header.

    cuda_device_ordinal = 0

    print("Initializing CUDA...")
    _cuda_check(cuda_driver.cuInit(0))
    cu_device = _cuda_check(cuda_driver.cuDeviceGet(cuda_device_ordinal))
    cu_context = _cuda_check(cuda_driver.cuDevicePrimaryCtxRetain(cu_device))
    try:
        cuda_driver.cuCtxSetCurrent(cu_context)

        imx219.register_enumeration_strategy()
        print(f"Enumerating HSB board at {hololink_ip}...")
        metadata = hl.find_channel(hololink_ip)
        channel = hl.DataChannel(metadata)

        interface = interface_override or metadata.get_string("interface") or ""
        mac_str = metadata.get_string("mac_id") or ""
        if not interface:
            raise RuntimeError("CoE interface is unavailable; pass --interface")
        if not mac_str:
            raise RuntimeError("Hololink MAC address is unavailable from enumeration")
        mac_addr = [int(byte, 16) for byte in mac_str.split(":")]
        if len(mac_addr) != 6:
            raise ValueError("MAC address must have exactly 6 bytes")
        logging.info("Using FuSa CoE:")
        logging.info("  Interface: %s", interface)
        logging.info("  HSB MAC:   %s", mac_str)

        hololink_dev = channel.hololink()
    except BaseException:
        _cuda_check(cuda_driver.cuDevicePrimaryCtxRelease(cu_device))
        raise

    try:
        hololink_dev.start()
        hololink_dev.reset()

        camera = imx219.Imx219Cam(channel)
        camera.configure()

        pixel_format = camera.get_pixel_format()
        bayer_format = camera.get_bayer_format()
        frame_width = camera.get_width()
        frame_height = camera.get_height()

        # Enable SIF HSB repacker unless --no-packetizer is set. RAW_8 has no packetizer program.
        packetizer_enabled = not no_packetizer and pixel_format != 0
        geometry = _resolve_fusa_coe_geometry(
            pixel_format, frame_width, frame_height, packetizer_enabled
        )

        graph = hs.Graph("fusa_coe_imx219_tao_peoplenet")

        capture = graph.op(
            hl.operators.FusaCoeCaptureOp,
            "fusa_coe_capture",
            data_channel=channel,
            device_start=camera.start,
            device_stop=camera.stop,
            interface=interface,
            mac_addr=mac_addr,
            timeout=timeout_ms,
            pixel_format=geometry["pixel_format"],
            bayer_format=bayer_format,
            packetizer_enabled=packetizer_enabled,
            geometry=geometry,
            frame_limit=frame_limit or 0,
            frame_limit_ends_run=True,
            stall_timeout_ms=max(timeout_ms * 3, 5000) if frame_limit else 0,
        )

        if packetizer_enabled:
            converter = graph.op(
                hl.operators.PackedFormatConverterOp,
                "packed_format_converter",
                cuda_device_ordinal=cuda_device_ordinal,
                bayer_format=bayer_format,
                geometry=geometry,
            )
        else:
            converter = graph.op(
                hl.operators.CsiToBayerOp,
                "csi_to_bayer",
                cuda_device_ordinal=cuda_device_ordinal,
                geometry=geometry,
                bayer_format=bayer_format,
                header_included=False,
            )
        graph.add_flow(capture.tensor, converter.in_tensor, queue_depth=4)
        graph.add_flow(capture.metadata, converter.in_metadata, queue_depth=4)

        image_processor = graph.op(
            hl.operators.ImageProcessorOp,
            "image_processor",
            pixel_format=pixel_format,
            pixel_width=geometry["pixel_width"],
            pixel_height=geometry["pixel_height"],
            bayer_format={"bggr": 0, "rggb": 1, "gbrg": 2, "grbg": 3}[bayer_format],
            optical_black=64,
            cuda_device_ordinal=cuda_device_ordinal,
        )
        graph.add_flow(converter.tensor, image_processor.in_tensor, queue_depth=4)
        graph.add_flow(converter.metadata, image_processor.in_metadata, queue_depth=4)

        demosaic = graph.op(
            holoscan_vision.operators.BayerDemosaicOp,
            "bayer_demosaic",
            bayer_grid_pos=bayer_format,
            generate_alpha=False,
        )
        graph.add_flow(image_processor.tensor, demosaic.input, queue_depth=4)

        image_shift = graph.op(ImageShiftToUint8Op, "image_shift", shift=8)
        graph.add_flow(
            demosaic.output,
            image_shift.input,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )

        # Inference side-chain: resize -> float32 cast+scale -> HWC->CHW+batch -> InferenceOp ->
        # postprocess.
        resize = graph.op(
            holoscan_vision.operators.ResizeOp,
            "resize",
            width=960,
            height=544,
            max_batch_size=1,
        )
        graph.add_flow(
            image_shift.output,
            resize.input,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )

        convert = graph.op(
            holoscan_vision.operators.ConvertToOp,
            "convert",
            output_type="float32",
            alpha=1.0 / 255.0,
            beta=0.0,
        )
        graph.add_flow(
            resize.output,
            convert.input,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )

        format_input = graph.op(FormatInferenceInputOp, "transpose")
        graph.add_flow(
            convert.output,
            format_input.input,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )

        inference = graph.op(
            "holoscan.inference.InferenceOp",
            "inference",
            model_path_map={"face_detect": engine},
            input_map={"face_detect": ["preprocessed"]},
            output_map={"face_detect": ["scores", "boxes"]},
            backend="trt",
            input_on_cuda=True,
            is_engine_path=False,
            enable_fp16=True,
        )
        graph.add_flow(
            format_input.output,
            inference.preprocessed,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )

        postprocessor = graph.op(
            PostprocessorOp,
            "postprocessor",
            iou_threshold=0.15,
            score_threshold=0.5,
            box_scale=35.0,
            box_offset=0.5,
            grid_height=34,
            grid_width=60,
            image_width=960,
            image_height=544,
        )
        graph.add_flow(
            inference.scores,
            postprocessor.in_scores,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )
        graph.add_flow(
            inference.boxes,
            postprocessor.in_boxes,
            queue_depth=4,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
        )

        if headless:
            # Renders into a CUDA image on HolovizOp's output (consumed by DiscardImageOp). The
            # CUDA sink has no framebuffer_srgb: its sRGB format encodes on write instead.
            sink = {
                "kind": "cuda",
                "width": frame_width,
                "height": frame_height,
                "format": "rgba8_srgb",
            }
        else:
            sink = {
                "kind": "window",
                "framebuffer_srgb": True,
                "title": f"Holoviz - {hololink_ip}",
                "width": frame_width,
                "height": frame_height,
                "fullscreen": fullscreen,
                "close_on_escape": True,
            }
        viz = graph.op(
            "holoscan.visualization.HolovizOp",
            "holoviz",
            layers=[
                {
                    "port_name": "video",
                    "kind": "image",
                    "format": "rgb8_unorm",
                    "max_width": frame_width,
                    "max_height": frame_height,
                },
                {
                    "port_name": "person",
                    "kind": "geometry",
                    "topologies": ["rectangle_list"],
                    "max_primitives": _MAX_OVERLAY_BOXES,
                    "default_line_width": 4,
                },
                {
                    "port_name": "faces",
                    "kind": "geometry",
                    "topologies": ["rectangle_list"],
                    "max_primitives": _MAX_OVERLAY_BOXES,
                    "default_line_width": 4,
                },
            ],
            sink=sink,
            trigger={"kind": "layer", "layer": 0},
            max_input_age_ns=int(_OVERLAY_MAX_AGE.total_seconds() * 1e9),
        )
        graph.add_flow(
            image_shift.output,
            viz.video,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )
        graph.add_flow(
            postprocessor.person,
            viz.person,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )
        graph.add_flow(
            postprocessor.faces,
            viz.faces,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )
        if headless:
            discard = graph.op(DiscardImageOp, "discard")
            graph.add_flow(
                viz.output,
                discard.input,
                queue_policy=hs.QueuePolicy.DROP_OLDEST,
                queue_depth=1,
            )

        clock_key = graph.add_clock(hs.RealtimeClock, "clock")
        graph.set_default_clock(clock_key)

        options = hs.CompileOptions()
        tensor_output_operators = [
            "fusa_coe_capture",
            "packed_format_converter" if packetizer_enabled else "csi_to_bayer",
            "image_processor",
        ]
        for operator_path in tensor_output_operators:
            options.deployment.bind_tensor_output_device(
                operator_path=operator_path,
                output_port="tensor",
                device=hs.execution.DeviceId(cuda_device_ordinal),
            )
        for operator_path in (
            "bayer_demosaic",
            "image_shift",
            "resize",
            "convert",
            "transpose",
        ):
            options.deployment.bind_tensor_output_device(
                operator_path=operator_path,
                output_port="output",
                device=hs.execution.DeviceId(cuda_device_ordinal),
            )

        for output_port in ("scores", "boxes"):
            options.deployment.bind_tensor_output_device(
                operator_path="inference",
                output_port=output_port,
                device=hs.execution.DeviceId(cuda_device_ordinal),
            )

        if headless:
            options.deployment.bind_tensor_output_device(
                operator_path="holoviz",
                output_port="output",
                device=hs.execution.DeviceId(cuda_device_ordinal),
            )

        plan = hs.compile(graph, options)
        if not plan.ok:
            print("Graph compilation failed:", file=sys.stderr)
            for diag in plan.diagnostics:
                print(f"  {diag}", file=sys.stderr)
            return 1

        print(
            f"Capturing FuSa CoE IMX219 {frame_width}x{frame_height} "
            f"(packetizer_enabled={packetizer_enabled}) -- running (Ctrl+C to stop)..."
        )

        with hs.run_async(plan) as session:
            failed = wait_for_completion(session, frame_limit=frame_limit)

        if failed:
            print("Run failed or capture incomplete.", file=sys.stderr)
            return 1
        print("Done.")
        return 0

    finally:
        try:
            hololink_dev.stop()
        finally:
            _cuda_check(cuda_driver.cuDevicePrimaryCtxRelease(cu_device))


def main():
    # Like Ctrl+C, SIGTERM (kill, docker stop) raises KeyboardInterrupt, so the session stops
    # cooperatively and the camera and the board are stopped on the way out.
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    parser = argparse.ArgumentParser(
        description="IMX219 FuSa CoE Holoviz player with TAO PeopleNet"
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=1500,
        help="Per-frame capture timeout in milliseconds",
    )
    parser.add_argument(
        "--interface",
        default=None,
        help="Thor CoE interface; default is the interface found by enumeration",
    )
    parser.add_argument(
        "--no-packetizer",
        action="store_true",
        help="Capture unpacketized CSI-2 data instead of HSB-packed data",
    )
    parser.add_argument("--headless", action="store_true", help="Run in headless mode")
    parser.add_argument("--fullscreen", action="store_true", help="Run in fullscreen mode")
    parser.add_argument("--hololink", default="192.168.0.2", help="IP address of Hololink board")
    parser.add_argument(
        "--frame-limit",
        type=int,
        default=None,
        help="Exit after receiving this many frames (0 or omitted: unlimited)",
    )
    default_engine = os.path.join(os.path.dirname(__file__), "resnet34_peoplenet_int8.onnx")
    parser.add_argument("--engine", default=default_engine, help="TAO PeopleNet ONNX model")
    parser.add_argument("--log-level", type=int, default=20, help="Logging level to display")
    args = parser.parse_args()
    if args.frame_limit is not None and args.frame_limit < 0:
        parser.error("--frame-limit must be non-negative")

    logging.basicConfig(level=args.log_level)

    return run(
        args.hololink,
        args.timeout,
        args.interface,
        args.no_packetizer,
        args.engine,
        args.frame_limit,
        args.headless,
        args.fullscreen,
    )


if __name__ == "__main__":
    sys.exit(main())
