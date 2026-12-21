#!/bin/bash
# Simple rescue: stop the agent and return to a normal command-line login.
# Run from any shell / TTY:
#   sudo rescue-agent-os
#   or
#   curl -sL https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main/jetson-native/rescue-agent-os.sh | sudo bash
set -e

echo "=== Rescuing OS — returning to normal command line ==="

sudo systemctl disable --now agent-os.service 2>/dev/null || true
sudo systemctl disable --now agent-os-core.service 2>/dev/null || true
sudo systemctl disable --now agentos.service 2>/dev/null || true
sudo systemctl disable --now agentos-gui.service 2>/dev/null || true
sudo systemctl stop agent-os.service agent-os-core.service agentos.service agentos-gui.service 2>/dev/null || true

sudo systemctl set-default multi-user.target

# Remove any leftover graphical session hooks
if [ -f "$HOME/.xinitrc" ]; then
    if grep -q "agent" "$HOME/.xinitrc" 2>/dev/null; then
        rm -f "$HOME/.xinitrc"
        echo "Removed custom ~/.xinitrc"
    fi
fi

echo ""
echo "=== Done ==="
echo "Agent services stopped and disabled."
echo "Default target is multi-user (normal login shell)."
echo ""
echo "Reboot to a plain command-line prompt:"
echo "  sudo reboot"
