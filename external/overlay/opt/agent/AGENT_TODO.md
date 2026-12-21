# Agent TODO
Items the agent may work on. OS and hardware changes are now possible
via os_hardware.py / improve_os_hw.py (with backup).

## OS & hardware (agent can do these)
- [ ] Enable missing device-tree overlays
- [ ] Load and persist kernel modules
- [ ] Install packages needed for new sensors
- [ ] Adjust kernel command line
- [ ] Write/enable systemd units

## Sensing & actuation
- [ ] Real camera frame capture
- [ ] Microphone + TTS
- [ ] Better LiDAR parsers
- [ ] IMU calibration

## Planning & learning
- [ ] Multi-goal queue
- [ ] Trajectory learning and weight hot-swap

## Still higher privilege
- [ ] Full kernel rebuild and flash
- [ ] Bootloader changes
- [ ] Complete rootfs replacement (use Buildroot image path)
