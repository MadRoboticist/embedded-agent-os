#!/bin/bash
# Boot wrapper for Agent OS.
# Starts the agent unless the user interrupts during the early boot window
# or a skip flag file exists.
#
# Skip methods (while it is loading):
#   1. Touch the flag file before/during boot:  sudo touch /opt/agent-os/SKIP_AGENT
#   2. Or press any key within the countdown (when a console is available)
#   3. Or switch to another TTY (Ctrl+Alt+F2) and run: sudo systemctl stop agent-os

SKIP_FLAG="/opt/agent-os/SKIP_AGENT"
AGENT="/opt/agent-os/os_agent.py"
COUNTDOWN=8

echo "=== Agent OS boot ==="
echo "Press any key within ${COUNTDOWN}s to skip and get a normal shell..."
echo "Or create ${SKIP_FLAG} to skip permanently until removed."

# Permanent skip flag
if [ -f "$SKIP_FLAG" ]; then
    echo "Skip flag present — not starting Agent OS."
    echo "Remove ${SKIP_FLAG} and reboot (or systemctl start) to enter Agent OS."
    exit 0
fi

# Short interrupt window (works when stdin is a terminal)
if [ -t 0 ]; then
    if read -t "$COUNTDOWN" -n 1 -s; then
        echo ""
        echo "Interrupted — skipping Agent OS. Normal shell available."
        exit 0
    fi
else
    # No interactive terminal (typical systemd service) — just a short delay
    # so the user can still switch TTY and stop the service if needed.
    sleep 3
fi

echo "Starting Agent OS..."
export PYTHONPATH="/opt/agent-os:${PYTHONPATH}"
cd /opt/agent-os
exec python3 "$AGENT"
