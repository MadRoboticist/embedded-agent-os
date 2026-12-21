#!/bin/bash
# Rescue / uninstall script for Agent OS on Jetson TX1.
# Returns the system to a normal Ubuntu desktop.
#
# Can be run from:
#   - A normal terminal (if you can get one)
#   - Recovery mode / single-user / TTY (Ctrl+Alt+F2 etc.)
#   - After booting with the Force Recovery button if needed
#
# Usage:
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/rescue-agent-os.sh | bash
#   or
#   sudo /opt/agent-os/rescue-agent-os.sh
#   or
#   sudo bash /usr/local/bin/rescue-agent-os
set -e

echo "=== Rescuing OS — returning to normal Ubuntu desktop ==="

# Disable and stop the agent services
sudo systemctl disable --now agent-os.service agent-os-core.service 2>/dev/null || true
sudo systemctl stop agent-os.service agent-os-core.service 2>/dev/null || true

# Restore default graphical target (standard Ubuntu desktop)
sudo systemctl set-default graphical.target

# Remove the custom xinitrc so the normal session is used
if [ -f "$HOME/.xinitrc" ]; then
    if grep -q "agent-os" "$HOME/.xinitrc" 2>/dev/null || grep -q "agent-session" "$HOME/.xinitrc" 2>/dev/null; then
        rm -f "$HOME/.xinitrc"
        echo "Removed custom ~/.xinitrc"
    fi
fi

# Optional: leave the /opt/agent-os files in place so you can re-enable later,
# or uncomment the next line to fully remove them.
# sudo rm -rf /opt/agent-os

echo ""
echo "=== Rescue complete ==="
echo "Agent services have been disabled."
echo "Default target is now the normal graphical desktop."
echo ""
echo "Reboot to return to standard Ubuntu:"
echo "  sudo reboot"
echo ""
echo "After reboot you should get the normal Ubuntu desktop / login."
echo "The agent code remains in /opt/agent-os if you want to re-enable it later."
echo "To re-enable: re-run the install-agent-os.sh script."
