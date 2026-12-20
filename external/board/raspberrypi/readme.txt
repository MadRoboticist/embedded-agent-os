Raspberry Pi notes
------------------
Recommended base: raspberrypi4_64_defconfig or raspberrypi0_defconfig

After loading the base defconfig:
  make BR2_EXTERNAL=... menuconfig
  - Target packages → Agentic OS packages → agentic adaptive LLM
  - Optionally enable python-pytorch if available for your arch
  - System configuration → set hostname to agentos

For camera / GPIO later:
  - Enable appropriate kernel drivers in the Linux menuconfig
  - Extend hardware/interface.py inside the image or via overlay

Hardware drivers
----------------
The rootfs overlay installs real driver code to /opt/agent/hardware/:
- drivers.py  — GPIO (sysfs), I2C, Serial, Camera, MotorController
- interface.py — uses real drivers when available, falls back to stub

On Raspberry Pi:
- Enable I2C/SPI in config.txt or via raspi-config equivalent in Buildroot
- GPIO via /sys/class/gpio (or use libgpiod for newer kernels)
- Camera via /dev/video0 after enabling the camera module
