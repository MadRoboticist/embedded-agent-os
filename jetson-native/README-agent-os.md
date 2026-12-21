# Local Agent OS install (Jetson TX1)

This installs the **Agent OS** as the primary system on the existing Ubuntu,
not merely an agent service.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
sudo reboot
```

## What changes
- Full agent + OS modules installed to `/opt/agent-os`
- Custom graphical session (`agent-session.sh`) that starts:
  - The agent
  - The web GUI
  - A minimal window manager
- Systemd service `agent-os.service` launches that session on boot
- Fallback headless service `agent-os-core.service`
- Default target set to graphical

## After reboot
- The TX1 boots into the Agent OS session
- Browser on the desktop can open http://localhost:8080
- The agent is the main userspace, not a background add-on

## Uninstall / return to normal Ubuntu desktop
```bash
sudo systemctl disable agent-os.service agent-os-core.service
sudo systemctl set-default graphical.target
# then log in normally or start the regular desktop
```
