#!/bin/bash
# Install Agent OS (CLI, 4-pane tmux, logging, auto-start with skip, root GPU setup).
set -e
echo "=== Installing Agent OS ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip git tmux \
    python3-serial i2c-tools \
    v4l-utils alsa-utils python3-venv sudo

# Optional I2C Python bindings (package name varies or may be missing on older images)
sudo apt-get install -y python3-smbus || true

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

# Scripts (including GPU setup)
cp /tmp/agent-os-src/jetson-native/agent-os-wrapper.sh /opt/agent-os/
cp /tmp/agent-os-src/jetson-native/agent-os-tmux.sh /opt/agent-os/
cp /tmp/agent-os-src/jetson-native/push-logs.sh /opt/agent-os/
cp /tmp/agent-os-src/jetson-native/setup-gpu.sh /opt/agent-os/
chmod +x /opt/agent-os/*.sh /opt/agent-os/os_agent.py 2>/dev/null || true

# Rescue
cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /opt/agent-os/ 2>/dev/null || true
sudo cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /usr/local/bin/rescue-agent-os 2>/dev/null || true
sudo chmod +x /usr/local/bin/rescue-agent-os 2>/dev/null || true

# Allow the agent user to run the setup script without password
echo "$USER ALL=(ALL) NOPASSWD: /opt/agent-os/setup-gpu.sh" | sudo tee /etc/sudoers.d/agent-os >/dev/null || true
sudo chmod 440 /etc/sudoers.d/agent-os || true

# Service does NOT claim tty1 (avoids fighting getty). Agent runs in background.
# Attach the 4-pane view manually from the shell.
sudo tee /etc/systemd/system/agent-os.service > /dev/null << 'SERVICE'
[Unit]
Description=Agent OS (background)
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/agent-os
Environment=PYTHONPATH=/opt/agent-os
ExecStart=/opt/agent-os/agent-os-wrapper.sh
Restart=on-failure
RestartSec=15
User=root

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable agent-os.service
sudo systemctl set-default multi-user.target

echo ""
echo "=== Installed ==="
echo "Agent runs in the background on boot."
echo "To see the 4-pane view, log in and run:"
echo "  sudo /opt/agent-os/agent-os-tmux.sh"
echo ""
echo "In the input pane just type plain English."
echo "Skip / stop: sudo systemctl stop agent-os"
echo "Full rescue: sudo rescue-agent-os && sudo reboot"
