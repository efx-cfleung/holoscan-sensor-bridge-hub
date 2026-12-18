# Ti375N1156 IMX219 FPGA Design

This project provides the Efinix Ti375N1156 FPGA design for the IMX219
Holoscan Sensor Bridge examples.

The RTL is in the `rtl/` directory. The Python build helpers are in the
`scripts/` directory.

## Tested Configuration

| Component | Version |
| --- | --- |
| Holoscan Sensor Bridge IP | Release 3.0.0 |
| Efinity | 2026.1.132 |
| Board | Efinix Ti375N1156 |

## Hardware

- Efinix Ti375N1156 Development Kit
- Dual Raspberry Pi Camera Connector Daughter Card
- Raspberry Pi Camera Module 2
- QSFP+ to SFP+ AOC

Connections:

| From | To |
| --- | --- |
| Board P4 | Daughter Card J2 |
| Daughter Card FPC2 | Pi Camera V2 |
| Board J9 SFP+ | Host QSFP28 |

## Environment Setup

Install Efinity on Windows or x64 Linux.

Windows:

```bat
/path/to/efinity/bin/setup.bat
```

x64 Linux:

```sh
source /path/to/efinity/bin/setup.sh
```

## Build

From this project directory:

```sh
python3 scripts/full_flow.py
efinity
```

This repository does not include or redistribute the Holoscan Sensor Bridge RTL
(`nv_hsb_ip`). Obtain it separately from a compatible HSB release and follow
its licensing terms. **Before running `full_flow.py`, make the release's
`fpga/nv_hsb_ip` directory available at this project's `rtl/nv_hsb_ip`.**
The script needs to confirm the presence of the IP before generating the project.

Close the Efinity GUI before regenerating. `full_flow.py` retains a complete
backup of any existing generated project in a sibling `Ti375N1156_HSB.backup-*`
directory and restores it if generation fails. Backups and failed outputs are
not removed automatically and can require significant disk space. Project
symlinks and hard-linked files are not supported by this backup.

Open the generated `Ti375N1156_HSB/N1156_HSB.xml` project in Efinity.
Run synthesis, placement, routing, and bitstream generation.

## Program

Connect the computer to the board FTDI port. Program the board with
`SPI Active using JTAG Bridge` mode. Reload the FPGA from flash before running the camera test.

## Test

Refer to the
[IMX219 examples README](../../examples/ti375n1156dk-imx219-ex/README.md).

## Support

Contact **<support@efinixinc.com>** for Efinix Holoscan support inquiries.
