#!/bin/bash
# Install Agent OS locally on Jetson TX1 Ubuntu.
# This makes the agent the primary system, not just a background service.
# Run on the TX1:
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
set -e
echo "=== Installing Agent OS locally ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip git \
    python3-serial i2c-tools python3-smbus \
    v4l-utils alsa-utils xinit openbox

sudo mkdir -p /opt/agent-os
sudo chown "$USER":"$USER" /opt/agent-os

rm -rf /tmp/agent-os-src
git clone --depth 1 https://github.com/MadRoboticist/embedded-agent-os.git /tmp/agent-os-src
git clone --depth 1 https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git /tmp/agent-core || true

mkdir -p /opt/agent-os
if [ -d /tmp/agent-core ]; then
    cp -a /tmp/agent-core/* /opt/agent-os/ || true
fi
if [ -d /tmp/agent-os-src/external/overlay/opt/agent ]; then
    cp -a /tmp/agent-os-src/external/overlay/opt/agent/* /opt/agent-os/
fi

mkdir -p /opt/agent-os/session
cat > /opt/agent-os/session/agent-session.sh << 'SESSION'
#!/bin/bash
export AGENT_OS=1
cd /opt/agent-os
python3 gui/server.py &
python3 agent_auto.py &
exec openbox
SESSION
chmod +x /opt/agent-os/session/agent-session.sh

cat > "$HOME/.xinitrc" << 'XINIT'
#!/bin/bash
exec /opt/agent-os/session/agent-session.sh
XINIT
chmod +x "$HOME/.xinitrc"

sudo tee /etc/systemd/system/agent-os.service > /dev/null << SERVICE
[Unit]
Description=Agent OS
After=systemd-user-sessions.service network.target

[Service]
Type=simple
User=$USER
PAMName=login
WorkingDirectory=/opt/agent-os
ExecStart=/usr/bin/startx /opt/agent-os/session/agent-session.sh -- :0 vt7
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical.target
SERVICE

sudo tee /etc/systemd/system/agent-os-core.service > /dev/null << 'SERVICE'
[Unit]
Description=Agent OS core
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/agent-os
ExecStart=/usr/bin/python3 /opt/agent-os/agent_auto.py
Restart=on-failure
User=root

[Install]
WantedBy=multi-user.target
SERVICE

sudo systemctl daemon-reload
sudo systemctl enable agent-os.service agent-os-core.service
sudo systemctl set-default graphical.target
sudo systemctl restart agent-os-core.service || true

echo "=== Agent OS installed locally ==="
echo "Reboot to enter the Agent OS session:"
echo "  sudo reboot"
echo ""
echo "After reboot the agent owns the graphical session."
echo "Web UI also available at http://localhost:8080"
echo "Core agent runs even without the desktop."
