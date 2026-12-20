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
```

Flash the resulting image under `output/images/` and boot.
The agent starts automatically and can update/rollback itself.

## Included
- Agent package + init script
- Rootfs overlay with drivers, planner, occupancy grid, safety, self-update
- Full defconfigs for Pi 4, Pi Zero 2 W, BeagleBone, ODROID-XU4
- OS-level A/B update with health check and rollback

See `TODO.md` for remaining items.
