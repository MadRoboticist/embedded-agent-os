# TODO — Embedded Agent OS (Buildroot image)

> This list is about the Buildroot image and the agent under `external/`. The agent that runs on Twisty today is in `jetson-native/`, and what it can do is in [jetson-native/README.md](jetson-native/README.md). It already has some of what is open here: camera pictures, microphone and voice, an RPLIDAR driver and a motion sensor. They are not part of the image.

The agent **is** the OS. It must be able to improve its own code, drivers, model, configuration, and eventually the system image itself, using the same core mechanisms already present in the agent (low-confidence Grok fallback, knowledge base, self-improvement cycle, internet updater).

## Core Self-Improvement (must stay first-class)
- [x] Agent can propose and apply changes to its own Python code (`agent.py`, `agentic.py`, `model.py`, drivers, planner) via the existing `self_improve` path
- [ ] Agent can request Grok to generate improved drivers, planner logic, or OS service scripts and install them through the updater
- [x] Safe apply + rollback: backup current files before any self-modification; revert on crash or failed health check
- [ ] Agent can update its own Buildroot package definition or overlay files and trigger a rebuild note (or download a pre-built delta)
- [x] Persistent log of every self-modification (what changed, why, confidence, outcome) stored in the knowledge base / hard-drive

## Hardware & Sensing
- [x] Occupancy grid / simple mapping from LiDAR, stored on hard-drive
- [x] Hardware PWM motor control (replace on/off GPIO)
- [x] Emergency-stop GPIO + software watchdog
- [ ] Real camera frame capture (libcamera / OpenCV)
- [ ] Microphone + TTS pipeline
- [ ] Better LiDAR protocol parsers (RPLidar, YDLidar, etc.)
- [ ] IMU calibration and orientation filter

## OS Image & Boot
- [x] First-boot self-discovery and autonomous wake-up
- [x] Grok/Internet-assisted hardware self-discovery
- [x] Full ready-to-build defconfigs for Raspberry Pi 4, Pi Zero 2, BeagleBone, ODROID, Jetson TX1
- [x] Kernel config fragments (camera, I2C, SPI, PWM, USB-serial)
- [ ] Systemd unit file (in addition to SysV init)
- [x] Auto-mount USB hard-drive and prefer it for models / knowledge / maps
- [ ] Read-only root with overlayfs or A/B update slots so the agent can update the system safely

## Planning & Agency
- [x] A* or sampling-based planner on the occupancy grid
- [ ] Multi-goal / mission queue
- [ ] Temporal plan learning: store successful trajectories and fine-tune on them
- [ ] Agent can re-train its own motion policy and hot-swap the weights

## Update & Recovery
- [x] Signed or hashed updates before apply
- [x] Automatic rollback if the new agent fails to start or health-check fails
- [x] Agent can download and stage a new rootfs or kernel when it decides the OS itself needs an upgrade
- [ ] Offline queue: remember needed packages/drivers and fetch them next time internet appears

## Observability
- [x] Base GUI (web) with keyboard/mouse — agent can rewrite it
- [x] Basic graphical UI on HDMI/framebuffer with keyboard and mouse
- [ ] Simple status endpoint or serial console summary (pose, plan, battery, last update)
- [ ] Structured logging the agent can later query for self-diagnosis

## Documentation & Reproducibility
- [ ] One-command build instructions per board
- [ ] Hardware wiring examples
- [ ] Example “improve yourself” session transcript

---
Priority order for the agent’s own use:
1. Safe self-modification of its code and drivers
2. Mapping + better planning
3. Robust update/rollback so it can change the OS underneath itself
4. Full board support so the improved OS can be rebuilt and deployed
