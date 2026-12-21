#!/bin/bash
# Install Agent OS locally on Jetson TX1 Ubuntu (CLI only).
# The agent runs in the command line. No GUI is started.
# Run on the TX1:
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
set -e
echo "=== Installing Agent OS (CLI only) ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip git \
    python3-serial i2c-tools python3-smbus \
    v4l-utils alsa-utils python3-venv

echo "Installing basic Python deps..."
python3 -m pip install --user requests || true
# Full torch for TX1 is platform-specific. Install separately if you want the local open-weights model.

sudo mkdir -p /opt/agent-os
sudo chown "$USER":"$USER" /opt/agent-os

rm -rf /tmp/agent-os-src /tmp/agent-core
git clone --depth 1 https://github.com/MadRoboticist/embedded-agent-os.git /tmp/agent-os-src
git clone --depth 1 https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git /tmp/agent-core || true

mkdir -p /opt/agent-os
if [ -d /tmp/agent-core ]; then
    cp -a /tmp/agent-core/* /opt/agent-os/ || true
    echo "Copied adaptive LLM bot."
fi
if [ -d /tmp/agent-os-src/external/overlay/opt/agent ]; then
    cp -a /tmp/agent-os-src/external/overlay/opt/agent/* /opt/agent-os/
    echo "Copied OS overlay."
fi

chmod +x /opt/agent-os/os_agent.py 2>/dev/null || true

# Rescue script
cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /opt/agent-os/rescue-agent-os.sh 2>/dev/null || true
sudo cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /usr/local/bin/rescue-agent-os 2>/dev/null || true
sudo chmod +x /usr/local/bin/rescue-agent-os /opt/agent-os/rescue-agent-os.sh 2>/dev/null || true

# Optional background service (non-interactive; logs only). Prefer running manually in a terminal.
sudo tee /etc/systemd/system/agent-os.service > /dev/null << 'SERVICE'
[Unit]
Description=Agent OS (CLI)
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/agent-os
Environment=PYTHONPATH=/opt/agent-os
ExecStart=/usr/bin/python3 /opt/agent-os/os_agent.py
Restart=on-failure
RestartSec=10
User=root
StandardOutput=journal
StandardError=journal

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
# Do NOT enable by default so the system always boots to a normal login shell.
# You start the agent yourself when ready:
#   cd /opt/agent-os && python3 os_agent.py
# or
#   sudo systemctl start agent-os

sudo systemctl set-default multi-user.target

echo ""
echo "=== Agent OS installed (CLI only) ==="
echo "The system will boot to a normal command-line login."
echo ""
echo "Start the agent when you are ready:"
echo "  cd /opt/agent-os && python3 os_agent.py"
echo ""
echo "Or as a background service (logs to journal):"
echo "  sudo systemctl start agent-os"
echo "  journalctl -u agent-os -f"
echo ""
echo "Rescue (return to plain command line / stop agent):"
echo "  sudo rescue-agent-os"
echo "  sudo reboot"
