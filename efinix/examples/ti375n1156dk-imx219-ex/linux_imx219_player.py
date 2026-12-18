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

# Linux-socket IMX219 player (HSB 3.0 / HSDK5 Graph API).
# Refer to efinix/fpga/ti375n1156dk-imx219-ex/README.md for the board setup.
#
# Captures IMX219 1920x1080 RAW10 over UDP via LinuxReceiverOp and displays live Holoviz.
# Camera bring-up matches the Efinix Ti375N1156 IMX219 path; pipeline shape matches
# examples/linux_imx274_player.py.
#
#   LinuxReceiverOp -> CsiToBayerOp -> ImageProcessorOp -> BayerDemosaicOp -> HolovizOp
#
# A finite --frame-limit counts receiver frames and fails if capture stalls.
#
# Usage:
#   linux_imx219_player.py [OPTIONS]
#
# Options:
#   --hololink IP         IP address of Hololink board (default: 192.168.0.2)
#   --frame-limit N       Number of frames to capture (default: unlimited)
#   --headless            Run without opening a window (still renders, presents nowhere)
#   --fullscreen          Run in fullscreen mode
#   --log-level N         Python logging level (default: 20 = INFO)

import argparse
import itertools
import logging
import signal
import sys
import threading
import time

import capture_metadata
import hololink as hl
import holoscan as hs
import holoscan_vision as hv
import holoscan_visualization as hz  # noqa: F401 -- registers "holoscan.visualization.HolovizOp"
import imx219
from cuda.bindings import driver as cuda_driver

_FIRST_FRAME_TIMEOUT = 120.0
_FRAME_STALL_TIMEOUT = 10.0
_frame_monitors = {}
_frame_monitor_ids = itertools.count(1)


def _cuda_check(result):
    err = result[0]
    if err != cuda_driver.CUresult.CUDA_SUCCESS:
        _, description = cuda_driver.cuGetErrorString(err)
        raise RuntimeError(f"CUDA error: {description}")
    if len(result) == 2:
        return result[1]
    return result[1:]


def wait_for_completion(session):
    try:
        session.wait()
    except KeyboardInterrupt:
        session.request_stop()
        session.wait()
    return any(
        diag.severity == hs.diagnostics.DiagnosticSeverity.ERROR for diag in session.diagnostics
    )


class DiscardImageOp(hs.Operator):
    # With --headless, HolovizOp renders into a CUDA image on its output instead of a window;
    # this drops each rendered frame.

    input = hs.Input("input", hs.schema.Image)

    def setup(self, spec):
        spec.input(self.input, queue_depth=1)

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.input))

    def compute(self, context):
        self.input.receive_data()


class FrameMonitor:
    """Track receiver output frames and their most recent arrival time."""

    def __init__(self):
        self.lock = threading.Lock()
        self.count = 0
        self.last_frame = None

    def record(self):
        with self.lock:
            self.count += 1
            self.last_frame = time.monotonic()

    def snapshot(self):
        with self.lock:
            return self.count, self.last_frame

    def capture_status(self, started, frame_limit):
        with self.lock:
            deadline = (
                self.last_frame + _FRAME_STALL_TIMEOUT
                if self.last_frame is not None
                else started + _FIRST_FRAME_TIMEOUT
            )
            complete = self.count >= frame_limit
            stalled = not complete and time.monotonic() >= deadline
            return self.count, complete, stalled


class CountFramesOp(hs.Operator):
    metadata = hs.Input("metadata", capture_metadata.CaptureMetadata)
    monitor_id = hs.Param(0)

    def setup(self, spec):
        spec.input(self.metadata, queue_depth=16)

    def contract(self):
        return hs.Contract().trigger(hs.OnEach(self.metadata))

    def compute(self, context):
        self.metadata.receive_data()
        _frame_monitors[self.monitor_id].record()


def wait_for_bounded_capture(session, monitor, frame_limit):
    started = time.monotonic()
    interrupted = False
    timed_out = False
    try:
        while not session.wait(timeout=0.1):
            count, complete, stalled = monitor.capture_status(started, frame_limit)
            if complete:
                session.request_stop()
                break
            if stalled:
                timed_out = True
                print(f"Capture stalled after {count}/{frame_limit} frames.", file=sys.stderr)
                session.request_stop()
                break
    except KeyboardInterrupt:
        interrupted = True
        session.request_stop()
    session.wait()
    count, _ = monitor.snapshot()
    if count < frame_limit or interrupted or timed_out:
        print(f"Capture incomplete: {count}/{frame_limit} frames.", file=sys.stderr)
        return True
    return session.termination == hs.RunTermination.FAILED or any(
        diag.severity == hs.diagnostics.DiagnosticSeverity.ERROR for diag in session.diagnostics
    )


def run(hololink_ip, frame_limit, headless, fullscreen):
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
        hololink_dev = channel.hololink()
    except BaseException:
        _cuda_check(cuda_driver.cuDevicePrimaryCtxRelease(cu_device))
        raise

    monitor_id = None
    try:
        hololink_dev.start()
        hololink_dev.reset()

        camera = imx219.Imx219Cam(channel)
        camera.configure()

        pixel_format = camera.pixel_format()
        bayer_format = camera.bayer_format()
        frame_width = camera.get_width()
        frame_height = camera.get_height()
        geometry = hl.resolve_generic_geometry_from_dimensions(
            int(pixel_format), frame_width, frame_height
        )

        graph = hs.Graph("linux_imx219_player")

        bounded_capture = frame_limit is not None and frame_limit > 0
        rx = graph.op(
            hl.operators.LinuxReceiverOp,
            "rx",
            data_channel=channel,
            frame_context=int(cu_context),
            device_start=camera.start,
            device_stop=camera.stop,
            frame_size=(
                geometry["start_byte"]
                + geometry["bytes_per_line"] * geometry["pixel_height"]
                + geometry["trailing_bytes"]
            ),
            frame_limit=0 if bounded_capture else (frame_limit or 0),
            frame_limit_ends_run=not bounded_capture,
            watch_ingress=False,
        )

        if bounded_capture:
            monitor = FrameMonitor()
            monitor_id = next(_frame_monitor_ids)
            _frame_monitors[monitor_id] = monitor
            counter = graph.op(CountFramesOp, "frame_counter", monitor_id=monitor_id)
            graph.add_flow(
                rx.metadata,
                counter.metadata,
                queue_depth=16,
                queue_policy=hs.QueuePolicy.DROP_OLDEST,
            )

        csi = graph.op(
            hl.operators.CsiToBayerOp,
            "csi_to_bayer",
            cuda_device_ordinal=cuda_device_ordinal,
            geometry=geometry,
            bayer_format=bayer_format.name.lower(),
        )
        graph.add_flow(
            rx.tensor,
            csi.in_tensor,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )
        graph.add_flow(
            rx.metadata,
            csi.in_metadata,
            queue_policy=hs.QueuePolicy.DROP_OLDEST,
            queue_depth=1,
        )

        image_processor = graph.op(
            hl.operators.ImageProcessorOp,
            "image_processor",
            pixel_format=int(pixel_format),
            pixel_width=geometry["pixel_width"],
            pixel_height=geometry["pixel_height"],
            bayer_format=int(bayer_format),
            optical_black=64,
            cuda_device_ordinal=cuda_device_ordinal,
        )
        graph.add_flow(csi.tensor, image_processor.in_tensor, queue_depth=4)
        graph.add_flow(csi.metadata, image_processor.in_metadata, queue_depth=4)

        demosaic = graph.op(
            hv.operators.BayerDemosaicOp,
            "bayer_demosaic",
            bayer_grid_pos=bayer_format.name.lower(),
            generate_alpha=True,
            alpha_value=65535,
        )
        graph.add_flow(image_processor.tensor, demosaic.input, queue_depth=4)

        if headless:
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
                    "format": "rgba16_unorm",
                    "max_width": frame_width,
                    "max_height": frame_height,
                }
            ],
            sink=sink,
            trigger={"kind": "layer"},
        )
        graph.add_flow(
            demosaic.output,
            viz.video,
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
        for operator_path in ("rx", "csi_to_bayer", "image_processor"):
            options.deployment.bind_tensor_output_device(
                operator_path=operator_path,
                output_port="tensor",
                device=hs.execution.DeviceId(cuda_device_ordinal),
            )
        options.deployment.bind_tensor_output_device(
            operator_path="bayer_demosaic",
            output_port="output",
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

        print(f"Capturing IMX219 {frame_width}x{frame_height} -- running (Ctrl+C to stop)...")

        with hs.run_async(plan) as session:
            failed = (
                wait_for_bounded_capture(session, monitor, frame_limit)
                if bounded_capture
                else wait_for_completion(session)
            )

        if failed:
            print("Run failed.", file=sys.stderr)
            return 1
        print("Done.")
        return 0

    finally:
        if monitor_id is not None:
            del _frame_monitors[monitor_id]
        try:
            hololink_dev.stop()
        finally:
            _cuda_check(cuda_driver.cuDevicePrimaryCtxRelease(cu_device))


def main():
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    parser = argparse.ArgumentParser(description="IMX219 Linux-socket Holoviz player (RAW10)")
    parser.add_argument("--headless", action="store_true", help="Run in headless mode")
    parser.add_argument("--fullscreen", action="store_true", help="Run in fullscreen mode")
    parser.add_argument(
        "--frame-limit",
        type=int,
        default=None,
        help="Exit after receiving this many frames",
    )
    parser.add_argument(
        "--hololink",
        default="192.168.0.2",
        help="IP address of Hololink board",
    )
    parser.add_argument(
        "--log-level",
        type=int,
        default=20,
        help="Python logging level to display",
    )
    args = parser.parse_args()
    if args.frame_limit is not None and args.frame_limit < 0:
        parser.error("--frame-limit must be non-negative")

    logging.basicConfig(level=args.log_level)
    logging.info("Initializing IMX219 Linux-socket player.")

    return run(
        args.hololink,
        args.frame_limit,
        args.headless,
        args.fullscreen,
    )


if __name__ == "__main__":
    sys.exit(main())
