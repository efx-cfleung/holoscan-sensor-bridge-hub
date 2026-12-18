# Ti375N1156 IMX219 Examples

This project provides IMX219 sensor examples for the Efinix Ti375N1156
Holoscan Sensor Bridge design.

The project includes:

- A Linux socket video player.
- A TAO PeopleNet example.
- A YOLOv8 body pose example.
- FuSa CoE versions of the PeopleNet and pose examples.
- The local IMX219 Python sensor driver in `imx219.py`.

## Tested Configuration

| Component | Version |
| --- | --- |
| Holoscan Sensor Bridge | 3.0.0 |
| Holoscan SDK | 5.0.0 |
| Operating system | Ubuntu 24.04.5 LTS |
| Developer kit | NVIDIA Jetson AGX Thor Developer Kit |
| Jetson Thor software | L4T R39.2.2 |
| FPGA bitstream | See [efinix/fpga/ti375n1156dk-imx219-ex](../../fpga/ti375n1156dk-imx219-ex) |
| Efinity (Efinix IDE) | 2026.1.132 |

## Hardware

- Efinix Ti375N1156 Development Kit
- Dual Raspberry Pi Camera Connector Daughter Card
- Raspberry Pi Camera Module 2
- QSFP+ to SFP+ AOC
- Jetson AGX Thor for the FuSa CoE examples

Connections:

| From | To |
| --- | --- |
| Board P4 | Daughter Card J2 |
| Daughter Card FPC2 | Pi Camera V2 |
| Board J9 SFP+ | AGX Thor QSFP28 |

## Setup

Build the HSB 3.0.0 `hololink-demo` image with inference enabled (do not use
`--no-inference`), then start it from this examples directory. Replace the
path below with your HSB checkout:

```sh
export HSB_ROOT=/path/to/holoscan-sensor-bridge
sh "$HSB_ROOT/docker/build.sh"
sh "$HSB_ROOT/docker/demo.sh"
```

Starting the container from this directory makes the examples available inside it.

Graphical examples require the container to be authorized to access the host
display. Headless examples do not require X11 access.

Follow the [HSB examples guide](https://docs.nvidia.com/holoscan/sensor-bridge/getting-started/examples)
to download the TAO PeopleNet ONNX model and generate the YOLOv8 pose TensorRT
engine inside the HSB container.

Place `resnet34_peoplenet_int8.onnx` and `yolov8n-pose.engine.fp32` beside
the Python examples.

Configure the host by following the
[HSB host setup guide](https://docs.nvidia.com/holoscan/sensor-bridge/getting-started/host-setup).

## Build

This project contains Python applications and does not require a separate
compile step. Use the HSB release 3.0.0 container described above for the
Holoscan and HSB runtime.

## Run

Run from this directory.

Linux player:

```sh
python3 linux_imx219_player.py
```

Linux TAO PeopleNet:

```sh
python3 linux_imx219_tao_peoplenet.py
```

Linux body pose:

```sh
python3 linux_imx219_body_pose_estimation.py
```

FuSa CoE TAO PeopleNet:

```sh
python3 fusa_coe_imx219_tao_peoplenet.py
```

FuSa CoE body pose:

```sh
python3 fusa_coe_imx219_body_pose_estimation.py
```

Use `--headless` for a host without a display. Use `--frame-limit N` for
bounded capture. The Linux examples stop after observing at least N receiver
metadata samples; they may receive more frames if the counter falls behind.
Dropped counter samples can delay completion or cause a stall timeout.

## Test

With the programmed FPGA and camera connected, smoke-test the player:

```sh
python3 linux_imx219_player.py --headless --frame-limit 100
```

The run should print the IMX219 model ID and exit cleanly after receiving at
least 100 frames. This is a capture smoke test. You can also run the PeopleNet
or body pose scripts with these options, but a clean exit does not confirm
that inference ran.

## Expected Output

The player displays the live IMX219 video in Holoviz. The PeopleNet example
draws person and face boxes. The body pose example draws body keypoints and
skeleton segments.

Expected logs:

```text
IMX219 MODEL_ID=0x0219
Capturing IMX219 1920x1080 -- running (Ctrl+C to stop)...
```

## Limitations

- The examples support the fixed IMX219 1920x1080 RAW10 mode.
- The FuSa CoE examples require AGX Thor hardware.
- FPGA programming requires the Efinity toolchain.

## Support

Contact **<support@efinixinc.com>** for Efinix Holoscan support inquiries.
