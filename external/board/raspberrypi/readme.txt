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
