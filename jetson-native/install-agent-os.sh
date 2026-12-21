#!/bin/bash
# Install Agent OS (CLI, 4-pane tmux, logging, auto-start with skip).
set -e
echo "=== Installing Agent OS ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip git tmux \
    python3-serial i2c-tools python3-smbus \
    v4l-utils alsa-utils python3-venv

python3 -m pip install --user requests || true

sudo mkdir -p /opt/agent-os/logs
sudo chown -R "$USER":"$USER" /opt/agent-os

rm -rf /tmp/agent-os-src /tmp/agent-core
git clone --depth 1 https://github.com/MadRoboticist/embedded-agent-os.git /tmp/agent-os-src
git clone --depth 1 https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git /tmp/agent-core || true

mkdir -p /opt/agent-os
if [ -d /tmp/agent-core ]; then
    cp -a /tmp/agent-core/* /opt/agent-os/ || true
fi
if [ -d /tmp/agent-os-src/external/overlay/opt/agent ]; then
    cp -a /tmp/agent-os-src/external/overlay/opt/agent/* /opt/agent-os/
fi

# Scripts
cp /tmp/agent-os-src/jetson-native/agent-os-wrapper.sh /opt/agent-os/
cp /tmp/agent-os-src/jetson-native/agent-os-tmux.sh /opt/agent-os/
cp /tmp/agent-os-src/jetson-native/push-logs.sh /opt/agent-os/
chmod +x /opt/agent-os/*.sh /opt/agent-os/os_agent.py 2>/dev/null || true

# Rescue
cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /opt/agent-os/ 2>/dev/null || true
sudo cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /usr/local/bin/rescue-agent-os 2>/dev/null || true
sudo chmod +x /usr/local/bin/rescue-agent-os 2>/dev/null || true

sudo tee /etc/systemd/system/agent-os.service > /dev/null << 'SERVICE'
[Unit]
Description=Agent OS (4-pane CLI)
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/agent-os
Environment=PYTHONPATH=/opt/agent-os
ExecStart=/opt/agent-os/agent-os-wrapper.sh
Restart=on-failure
RestartSec=15
User=root
StandardInput=tty
TTYPath=/dev/tty1

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable agent-os.service
sudo systemctl set-default multi-user.target

echo ""
echo "=== Installed ==="
echo "Boots into 4-pane tmux:"
echo "  1) agent output"
echo "  2) your input"
echo "  3) task queue"
echo "  4) current running task"
echo ""
echo "Skip while loading: press any key in the 8s window, or"
echo "  Ctrl+Alt+F2 then: sudo systemctl stop agent-os"
echo "  or: sudo touch /opt/agent-os/SKIP_AGENT"
echo ""
echo "Push logs to repo:  /opt/agent-os/push-logs.sh"
echo "  (or type 'pushlogs' in the agent)"
