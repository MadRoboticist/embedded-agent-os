# Native install on Jetson TX1 (CLI)

CLI-only path. The agent runs in the terminal. No GUI takeover.

## Install
```bash
curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
```

## Run
```bash
cd /opt/agent-os && python3 os_agent.py
```

## Rescue
```bash
sudo rescue-agent-os && sudo reboot
```

See `README-agent-os.md` for full details.
