# Embedded Agent OS

Buildroot external tree for a minimal Linux image whose primary service is the agentic adaptive LLM.

## Ready-to-use fragments
- `external/configs/raspberrypi4_agent_defconfig`
- `external/configs/beaglebone_agent_defconfig`
- `external/configs/agent_minimal_defconfig`
- `external/configs/agent_debug_defconfig`

## Hardware drivers (in overlay)
Installed to `/opt/agent/hardware/`:
- GPIO, I2C, Serial, Camera
- LiDAR (serial)
- IMU (MPU6050-style I2C)
- GPS (NMEA serial)
- Motor controller

The agent auto-updates these drivers from GitHub when online.

## Quick Build (Raspberry Pi 4 example)
```bash
git clone https://github.com/buildroot/buildroot.git
cd buildroot
make BR2_EXTERNAL=/path/to/embedded-agent-os/external raspberrypi4_64_defconfig
# Merge the agent fragment (or enable package in menuconfig)
make BR2_EXTERNAL=/path/to/embedded-agent-os/external menuconfig
make
```

See `external/board/` for board notes.
