#!/bin/bash
# Boot wrapper: start the agent process, then (if we have a terminal) launch tmux.
# Does not fight getty for tty1.
SKIP_FLAG="/opt/agent-os/SKIP_AGENT"

if [ -f "$SKIP_FLAG" ]; then
    echo "Skip flag present — not starting Agent OS."
    exit 0
fi

export PYTHONPATH="/opt/agent-os:${PYTHONPATH}"
cd /opt/agent-os
mkdir -p /opt/agent-os/logs

# Start the agent if not already running
if ! pgrep -f "os_agent.py" >/dev/null; then
    nohup python3 /opt/agent-os/os_agent.py >> /opt/agent-os/logs/agent.log 2>&1 &
    sleep 1
fi

# If we have a real terminal, try to show the 4-pane view.
# Otherwise just keep the service alive (agent is already running).
if [ -t 0 ] && command -v tmux >/dev/null; then
    exec /opt/agent-os/agent-os-tmux.sh
else
    echo "Agent running in background. Attach the 4-pane view with:"
    echo "  sudo /opt/agent-os/agent-os-tmux.sh"
    # Stay alive so systemd considers the service running
    while true; do sleep 60; done
fi
