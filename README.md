# Embedded Agent OS

Buildroot external tree that produces a minimal Linux image whose primary
userspace service is the agentic adaptive LLM.

## One-command builds
```bash
git clone https://github.com/buildroot/buildroot.git
cd buildroot

# Raspberry Pi 4 (64-bit)
make BR2_EXTERNAL=/path/to/embedded-agent-os/external raspberrypi4_64_agent_defconfig
make

# Raspberry Pi Zero 2 W
make BR2_EXTERNAL=/path/to/embedded-agent-os/external raspberrypi0_2w_agent_defconfig
make

# BeagleBone Black
make BR2_EXTERNAL=/path/to/embedded-agent-os/external beaglebone_agent_defconfig
make

# ODROID-XU4
make BR2_EXTERNAL=/path/to/embedded-agent-os/external odroidxu4_agent_defconfig
make

# Jetson TX1
make BR2_EXTERNAL=/path/to/embedded-agent-os/external jetson_tx1_agent_defconfig
make
```

Flash the resulting image under `output/images/` and boot.
The agent starts automatically, discovers hardware, and can update/rollback itself.

## Kernel fragments
Located in `external/configs/kernel/`.
Merge into your kernel config with:
```bash
scripts/kconfig/merge_config.sh .config /path/to/embedded-agent-os/external/configs/kernel/agent_hw.fragment
```

## Included
- Agent package + init scripts
- Rootfs overlay with drivers, planner, occupancy grid, safety, self-update
- First-boot wake-up with Grok/Internet-assisted hardware discovery
- Full defconfigs for Pi 4, Pi Zero 2 W, BeagleBone, ODROID-XU4, Jetson TX1
- OS-level A/B update with health check and rollback

See `TODO.md` for remaining items.
