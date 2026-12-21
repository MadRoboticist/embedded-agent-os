# Native install on Jetson TX1 (Ubuntu desktop)

This path lets you compile/install the agent OS directly on the TX1
without cross-compiling a full Buildroot image.

## One-liner
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install.sh | bash
```

## Or from a clone
```bash
git clone https://github.com/MadRoboticist/embedded-agent-os.git
cd embedded-agent-os
./jetson-native/install.sh
```

## What it does
- Installs Python 3, pip, i2c-tools, v4l-utils, etc. via apt
- Copies the agent + OS overlay modules into `/opt/agent`
- Creates systemd services:
  - `agentos.service` — autonomous agent
  - `agentos-gui.service` — web GUI on port 8080
- Enables and starts them

## After install
- Open a browser on the TX1 desktop to http://localhost:8080
- Check status: `sudo systemctl status agentos`
- The agent can still self-update and self-improve using the same mechanisms

## Notes
- Runs on the existing Ubuntu rootfs (no need to reflash)
- CUDA is already present on the TX1 Ubuntu image if you later want GPU torch
- Framebuffer UI is optional; the web GUI works immediately on the desktop
