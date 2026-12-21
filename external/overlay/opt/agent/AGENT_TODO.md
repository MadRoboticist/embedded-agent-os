# Agent TODO
This list is for the agent. Items here are safe for the agent to work on
using self_os / improve_os / Grok when it chooses. They are not required for boot.

## Sensing & actuation
- [ ] Real camera frame capture
- [ ] Microphone input + TTS output
- [ ] Proper LiDAR protocol parsers (RPLidar, YDLidar, etc.)
- [ ] IMU calibration and orientation filter
- [ ] Ensure PWM device-tree overlay is enabled on target boards

## Planning & learning
- [ ] Multi-goal mission queue
- [ ] Store successful trajectories and fine-tune on them
- [ ] Hot-swap motion policy weights

## OS evolution
- [ ] Systemd unit alongside SysV
- [ ] Read-only root + overlayfs for safer updates
- [ ] Auto-merge kernel fragments into defconfigs
- [ ] Offline queue of needed packages

## Interface
- [ ] Improve framebuffer UI (better font, map view, controls)
- [ ] Improve web GUI
- [ ] Structured logs the agent can query

## Docs
- [ ] Hardware wiring examples
- [ ] Example self-improvement session

The agent may rewrite this file as it completes or adds items.
