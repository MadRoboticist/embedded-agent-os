# Embedded Agent OS

Buildroot external tree that produces a minimal Linux image where the
**agentic adaptive LLM** (from [embedded-adaptive-llm-bot](https://github.com/MadRoboticist/embedded-adaptive-llm-bot))
is the primary userspace service.

## Targets
Raspberry Pi, ODROID, BeagleBone, Jetson TX2, and other embedded Linux boards
supported by Buildroot.

## Quick Build
```bash
# 1. Get Buildroot
git clone https://github.com/buildroot/buildroot.git
cd buildroot

# 2. Point to this external tree
make BR2_EXTERNAL=/path/to/embedded-agent-os/external menuconfig
# or
make BR2_EXTERNAL=/path/to/embedded-agent-os/external raspberrypi4_64_defconfig
# then enable the agent package and adjust as needed

# 3. Build
make
```

The resulting image boots into a system that starts `/opt/agent/agent.py`
via the init script `S99agent`.

## Structure
```
external/
  Config.in
  external.mk
  external.desc
  package/agent/          # packages the agent repo
  configs/agent_defconfig # fragment to merge
```

## Notes
- The agent package clones the latest `main` of the bot repo at build time.
- For production, pin a commit or use a local path.
- Hardware drivers are still stubs; replace `hardware/interface.py` logic
  with real board support (GPIO, I2C, camera, etc.) inside the image.
- Optional USB hard-drive memory works the same way once a drive is mounted.

## License
MIT
