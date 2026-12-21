#!/bin/bash
# Install Agent OS locally on Jetson TX1 Ubuntu (CLI only).
# Agent starts automatically on boot, but can be interrupted early
# so you drop to a normal shell for maintenance (git pull, etc.).
# Run on the TX1:
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
set -e
echo "=== Installing Agent OS (CLI, auto-start with skip) ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip git \
    python3-serial i2c-tools python3-smbus \
    v4l-utils alsa-utils python3-venv

echo "Installing basic Python deps..."
python3 -m pip install --user requests || true

sudo mkdir -p /opt/agent-os
sudo chown "$USER":"$USER" /opt/agent-os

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

# Wrapper + agent
cp /tmp/agent-os-src/jetson-native/agent-os-wrapper.sh /opt/agent-os/agent-os-wrapper.sh
chmod +x /opt/agent-os/agent-os-wrapper.sh /opt/agent-os/os_agent.py 2>/dev/null || true

# Rescue script
cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /opt/agent-os/rescue-agent-os.sh 2>/dev/null || true
sudo cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /usr/local/bin/rescue-agent-os 2>/dev/null || true
sudo chmod +x /usr/local/bin/rescue-agent-os /opt/agent-os/rescue-agent-os.sh 2>/dev/null || true

sudo tee /etc/systemd/system/agent-os.service > /dev/null << 'SERVICE'
[Unit]
Description=Agent OS (CLI, skippable)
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
StandardOutput=journal
StandardError=journal
TTYPath=/dev/tty1

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable agent-os.service
sudo systemctl set-default multi-user.target

echo ""
echo "=== Agent OS installed ==="
echo "On boot the agent will start automatically (CLI)."
echo ""
echo "To skip it while loading and get a normal shell:"
echo "  - Press any key during the 8-second countdown (on the console), or"
echo "  - Switch to another TTY (Ctrl+Alt+F2), log in, and run:"
echo "      sudo systemctl stop agent-os"
echo "  - Or create a permanent skip flag before reboot:"
echo "      sudo touch /opt/agent-os/SKIP_AGENT"
echo ""
echo "After skipping you have a normal command line for git pull, etc."
echo "To enter the agent later:  sudo systemctl start agent-os"
echo "To fully disable auto-start:  sudo rescue-agent-os && sudo reboot"
