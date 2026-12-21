#!/bin/bash
# Install Agent OS locally on Jetson TX1 Ubuntu.
# Makes the agent the primary system with full AdaptiveBot (local open-weights model + Grok fallback).
# Run on the TX1:
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/install-agent-os.sh | bash
set -e
echo "=== Installing Agent OS locally (full agent mode) ==="

sudo apt-get update
sudo apt-get install -y python3 python3-pip git \
    python3-serial i2c-tools python3-smbus \
    v4l-utils alsa-utils xinit openbox python3-venv

# Best-effort torch for Jetson (TX1 uses older CUDA; user may need NVIDIA Jetson torch wheel)
echo "Attempting basic Python deps..."
python3 -m pip install --user requests || true
# Note: full torch install for TX1 is platform-specific. See NVIDIA Jetson AI resources.
# If TX2 is the model host, set LOCAL_BRAIN_HOST later.

sudo mkdir -p /opt/agent-os
sudo chown "$USER":"$USER" /opt/agent-os

rm -rf /tmp/agent-os-src /tmp/agent-core
git clone --depth 1 https://github.com/MadRoboticist/embedded-agent-os.git /tmp/agent-os-src
git clone --depth 1 https://github.com/MadRoboticist/embedded-adaptive-llm-bot.git /tmp/agent-core || true

mkdir -p /opt/agent-os
if [ -d /tmp/agent-core ]; then
    cp -a /tmp/agent-core/* /opt/agent-os/ || true
    echo "Copied adaptive LLM bot (TinyLLM + agentic layer)."
fi
if [ -d /tmp/agent-os-src/external/overlay/opt/agent ]; then
    cp -a /tmp/agent-os-src/external/overlay/opt/agent/* /opt/agent-os/
    echo "Copied OS overlay (hardware, GUI, os_agent)."
fi

# Ensure os_agent is executable and preferred
chmod +x /opt/agent-os/os_agent.py || true

# Install the rescue script to a well-known location
cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /opt/agent-os/rescue-agent-os.sh 2>/dev/null || true
sudo cp /tmp/agent-os-src/jetson-native/rescue-agent-os.sh /usr/local/bin/rescue-agent-os 2>/dev/null || true
sudo chmod +x /usr/local/bin/rescue-agent-os /opt/agent-os/rescue-agent-os.sh 2>/dev/null || true

mkdir -p /opt/agent-os/session
cat > /opt/agent-os/session/agent-session.sh << 'SESSION'
#!/bin/bash
export AGENT_OS=1
export PYTHONPATH=/opt/agent-os:$PYTHONPATH
cd /opt/agent-os
# Start web monitoring GUI in background
python3 gui/server.py > /var/log/agent-gui.log 2>&1 &
# Start the real agent (introduces itself, local model + Grok, interactive monitoring)
# On graphical session this can attach to a terminal; for now runs the core loop
python3 os_agent.py
# If it exits, fall back to openbox for manual control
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
Description=Agent OS (full agent as primary system)
After=systemd-user-sessions.service network.target

[Service]
Type=simple
User=$USER
PAMName=login
WorkingDirectory=/opt/agent-os
Environment=PYTHONPATH=/opt/agent-os
ExecStart=/usr/bin/startx /opt/agent-os/session/agent-session.sh -- :0 vt7
Restart=on-failure
RestartSec=5

[Install]
WantedBy=graphical.target
SERVICE

sudo tee /etc/systemd/system/agent-os-core.service > /dev/null << 'SERVICE'
[Unit]
Description=Agent OS core (headless full agent)
After=network.target

[Service]
Type=simple
WorkingDirectory=/opt/agent-os
Environment=PYTHONPATH=/opt/agent-os
ExecStart=/usr/bin/python3 /opt/agent-os/os_agent.py
Restart=on-failure
User=root
StandardOutput=journal
StandardError=journal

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
echo "After reboot:"
echo "- Agent introduces itself to the world (keyboard/monitor) and its local brain."
echo "- Local TinyLLM used first; Grok only on low confidence."
echo "- Interactive monitoring: status, observe, goal, agent, chat"
echo "- Web UI at http://localhost:8080"
echo "- Core agent also runs headless via agent-os-core.service"
echo ""
echo "Set XAI_API_KEY for Grok fallback. For full local model on TX1/TX2, ensure torch + models/tiny_llm.pt."
echo ""
echo "=== RESCUE PATH ==="
echo "To return to normal Ubuntu desktop at any time:"
echo "  sudo rescue-agent-os"
echo "  or"
echo "  sudo /opt/agent-os/rescue-agent-os.sh"
echo "  or from any TTY / recovery shell:"
echo "  curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/rescue-agent-os.sh | sudo bash"
echo "Then: sudo reboot"
