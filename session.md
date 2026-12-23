# Session log

## 2026-12-23, turn 1
- User: "We want to have ubuntu on a Alcatel 8082 tablet"
- Checked: repo has no related content; no earlier session matched.
- Found: 8082 = Alcatel 1T 10 (2018), MediaTek MT8321, quad Cortex-A7 (32-bit ARMv7), 1 GB RAM, 16 GB storage, Android 8.1 Go.
- Found: no Ubuntu Touch or postmarketOS port turned up; bootloader and TWRP guides conflict.
- Found: proot-distro README uses `proot-distro install ubuntu:24.04` and accepts `arm`; Ubuntu publishes 24.04 armhf base images.
- Recommended: Ubuntu 24.04 inside Termux via proot-distro, no root or flashing.
- Not tested on the tablet.
