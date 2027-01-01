# Session log

## 2026-12-23, turn 1
- User: "We want to have ubuntu on a Alcatel 8082 tablet"
- Checked: repo has no related content; no earlier session matched.
- Found: 8082 = Alcatel 1T 10 (2018), MediaTek MT8321, quad Cortex-A7 (32-bit ARMv7), 1 GB RAM, 16 GB storage, Android 8.1 Go.
- Found: no Ubuntu Touch or postmarketOS port turned up; bootloader and TWRP guides conflict.
- Found: proot-distro README uses `proot-distro install ubuntu:24.04` and accepts `arm`; Ubuntu publishes 24.04 armhf base images.
- Recommended: Ubuntu 24.04 inside Termux via proot-distro, no root or flashing.
- Not tested on the tablet.

## 2026-12-23, turn 2
- User: Android was corrupted by a virus; the factory reset did not work.
- Changed advice: do not install Termux until the system is clean. A reset does not rewrite the system partition.
- Found: 8082 firmware listings exist only on unofficial mirrors, and file names say MT6580 while spec sheets say MT8321. Not downloaded or verified.
- Found: mtkclient lists MT8321 with MT6570, and MT6580 separately, so the real chip must be read before flashing.
- Recommended: isolate, secure accounts, reset from recovery, then reflash stock firmware from a PC after a backup.
- Open: how the reset failed, and whether a PC is available.

## 2026-12-23, turn 3
- User: wants to rewrite the firmware, has a PC, asks whether several firmwares can be tried and whether one failed try makes the tablet unusable.
- Checked: no computer folder is shared with this session, so the user must run the steps.
- Answer: a failed try is usually recoverable with a full backup; do not flash firmware for another chip, the preloader, or use Format All.
- Next: identify the chip and make a full backup with mtkclient (read only). Hardware code 0x6580 = MT6580; 0x321, 0x335 or 0x633 to be read from the tool's output.
- Nothing flashed; nothing tested on the tablet.

## 2027-01-01, turn 4
- User: has a Windows PC, is using it now, asks whether Claude can interact with the tablet over the cable.
- Checked: still no computer folder shared with this cloud session, so it cannot reach USB here.
- Did: requested a local session card for the PC, limited to chip identification and backup (read only).
- Later (messages from the other session): the first card opened in the cloud, so nothing was done on the PC or tablet. A second card was proposed here, to be started only if it says Local.

## 2027-01-01, turn 5
- User: the card asks to select the clone folder; asks what that means.
- Answer: a clone is a copy of the Textor repository on the PC; the tablet job does not need it. Advised dismissing the card and opening a new Local session in an empty folder.
