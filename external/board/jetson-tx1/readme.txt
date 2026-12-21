NVIDIA Jetson TX1 Developer Kit
===============================

Recommended base
----------------
- This external defconfig: jetson_tx1_agent_defconfig
- Kernel: L4T kernel or mainline with tegra210 support
- Device tree: tegra210-p2371-2180 (TX1 dev kit)

Build
-----
cd buildroot
make BR2_EXTERNAL=/path/to/embedded-agent-os/external jetson_tx1_agent_defconfig
make

Flash
-----
Use the resulting sdcard image or rootfs with the Jetson flash tools
(or dd to the eMMC/SD depending on your carrier).

Hardware notes for the agent
----------------------------
- UART: typically /dev/ttyS0 or /dev/ttyTHS*
- I2C: /dev/i2c-* (enable in device tree)
- USB serial for LiDAR/GPS: /dev/ttyUSB*
- Camera: /dev/video0 after enabling the camera stack
- GPIO/PWM: available via sysfs once pinmux is set
- CUDA/GPU: not in the minimal image; the agent runs on CPU by default.
  Add NVIDIA userspace packages later if you want GPU inference.

The wake-up script and Grok-assisted discovery work the same as on other boards.
