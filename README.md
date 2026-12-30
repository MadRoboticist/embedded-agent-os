# Embedded Agent OS

| | |
| --- | --- |
| [`jetson-native/`](jetson-native/README.md) | **Twisty**, the agent that runs on the Jetson TX1 today: web page, local models, voice, map, driving, learning. Start there |
| [`docs/`](docs) | plans and notes: [following somebody and bringing things](docs/follow-and-deliver.md) (not built), [Wi-Fi on a laptop](docs/rtw89-wifi-hp255-ubuntu18.04-kernel5.15.220.md) (not about the robot) |
| `external/`, `scripts/` | the older Buildroot image, below. Twisty uses one file of it, so don't delete it: `external/overlay/opt/agent/hardware/robot_base.py`, which speaks with the Mega |
| `agent.py`, `simple_agent.py`, `learning_agent.py`, `robot_brain.py`, `self_improver.py` | early single-file agents. Twisty doesn't use them |

Twisty's motor base has its own repository, [robot-base-controller](https://github.com/MadRoboticist/robot-base-controller).

## The Buildroot image

An external tree for Buildroot that makes a minimal Linux image with an agent as its main service. Twisty does not run it: he runs on NVIDIA's Ubuntu 18.04.

The agent itself is fetched from [embedded-adaptive-llm-bot](https://github.com/MadRoboticist/embedded-adaptive-llm-bot) while building, see `external/package/agent/agent.mk`. The defconfigs name a kernel configuration, such as `board/jetson-tx1/linux.config`, that is not in this repository.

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
The agent starts at boot (`S99agent`).

## Kernel fragments
Located in `external/configs/kernel/`.
Merge into your kernel config with:
```bash
scripts/kconfig/merge_config.sh .config /path/to/embedded-agent-os/external/configs/kernel/agent_hw.fragment
```

## Included
- Agent package + init scripts
- Rootfs overlay (`external/overlay/opt/agent`) with drivers, planner, occupancy grid, safety, self-update
- First-boot wake-up with Grok/Internet-assisted hardware discovery
- Defconfigs for Pi 4, Pi Zero 2 W, BeagleBone, ODROID-XU4, Jetson TX1
- OS-level A/B update with health check and rollback

See `TODO.md` for remaining items.
