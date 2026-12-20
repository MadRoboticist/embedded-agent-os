# Embedded Agent OS

Buildroot external tree that builds a minimal Linux image whose primary
userspace service is the **agentic adaptive LLM**.

Source of the agent: https://github.com/MadRoboticist/embedded-adaptive-llm-bot

## Features in this tree
- `package/agent` — clones and installs the agent to `/opt/agent`
- Init script `S99agent` starts it at boot and logs to `/var/log/agent.log`
- Rootfs overlay (`overlay/`) with motd and profile helpers
- Config fragments for minimal and debug images
- Board notes (starting with Raspberry Pi)

## Quick Start
```bash
git clone https://github.com/buildroot/buildroot.git
cd buildroot

# Example for Raspberry Pi 4 64-bit
make BR2_EXTERNAL=/path/to/embedded-agent-os/external raspberrypi4_64_defconfig
make BR2_EXTERNAL=/path/to/embedded-agent-os/external menuconfig
# Enable: Target packages → Agentic OS packages → agentic adaptive LLM
# Optionally set rootfs overlay if not already in the fragment

make
```

Flash the resulting `output/images/sdcard.img` (or equivalent) and boot.
The agent starts automatically.

## Next extensions (easy to add)
- Real hardware drivers in an overlay or post-build script
- Kernel config fragments for camera, I2C, SPI, GPIO
- systemd unit instead of SysV init (if you enable systemd)
- Pinned agent version instead of `main`
- Additional packages (networking helpers, storage tools, etc.)

## License
MIT
