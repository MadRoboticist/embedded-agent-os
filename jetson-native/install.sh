#!/bin/bash
# Native installer for Agentic OS on Jetson TX1 (Ubuntu desktop)
# Run on the TX1 itself:
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install.sh | bash
# or clone the repo and run ./jetson-native/install.sh
set -e
echo "=== Agentic OS native install for Jetson TX1 ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip python3-venv git \
    python3-serial i2c-tools python3-smbus \
    v4l-utils alsa-utils

sudo apt-get install -y python3-opencv || true

sudo mkdir -p /opt/agent
sudo chown "$USER":"$USER" /opt/agent

if [ -d /opt/agent/.git ]; then
    git -C /opt/agent pull
else
    git clone https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git /tmp/agent-core || true
    if [ -d /tmp/agent-core ]; then
        cp -a /tmp/agent-core/* /opt/agent/ || true
    fi
    git clone --depth 1 https://github.com/MadRoboticist/embedded-agent-os.git /tmp/agent-os || true
    if [ -d /tmp/agent-os/external/overlay/opt/agent ]; then
        cp -a /tmp/agent-os/external/overlay/opt/agent/* /opt/agent/
    fi
fi

cd /opt/agent
python3 -m pip install --user -r requirements.txt || true

sudo tee /etc/systemd/system/agentos.service > /dev/null << 'SERVICE'
[Unit]
Description=Agentic OS
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/agent
ExecStart=/usr/bin/python3 /opt/agent/agent_auto.py
Restart=on-failure
RestartSec=5
User=root

[Install]
WantedBy=multi-user.target
SERVICE

sudo tee /etc/systemd/system/agentos-gui.service > /dev/null << 'SERVICE'
[Unit]
Description=Agentic OS GUI
After=network.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /opt/agent/gui/server.py
Restart=on-failure
User=root

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable agentos.service agentos-gui.service
sudo systemctl restart agentos.service agentos-gui.service || true

echo "=== Install complete ==="
echo "Agent is at /opt/agent"
echo "Web GUI: http://localhost:8080"
echo "Status:  sudo systemctl status agentos"
echo "Logs:    journalctl -u agentos -f"
