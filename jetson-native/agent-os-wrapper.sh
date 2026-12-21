#!/bin/bash
# Boot wrapper: interrupt window, then launch 4-pane tmux Agent OS.
SKIP_FLAG="/opt/agent-os/SKIP_AGENT"
COUNTDOWN=8

echo "=== Agent OS boot ==="
echo "Press any key within ${COUNTDOWN}s to skip and get a normal shell..."
echo "Or create ${SKIP_FLAG} to skip permanently."

if [ -f "$SKIP_FLAG" ]; then
    echo "Skip flag present — not starting Agent OS."
    exit 0
fi

if [ -t 0 ]; then
    if read -t "$COUNTDOWN" -n 1 -s; then
        echo ""
        echo "Interrupted — skipping Agent OS."
        exit 0
    fi
else
    sleep 3
fi

echo "Starting 4-pane Agent OS..."
export PYTHONPATH="/opt/agent-os:${PYTHONPATH}"
cd /opt/agent-os

# Start the agent process in the background so panes can attach to its logs/FIFO
if ! pgrep -f "os_agent.py" >/dev/null; then
    nohup python3 /opt/agent-os/os_agent.py >> /opt/agent-os/logs/agent.log 2>&1 &
fi

# Launch the split screen (blocks until tmux exits)
exec /opt/agent-os/agent-os-tmux.sh
