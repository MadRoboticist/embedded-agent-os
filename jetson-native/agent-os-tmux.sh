#!/bin/bash
# 4-pane tmux split screen for Agent OS:
# 1) agent output
# 2) user input (plain English)
# 3) task queue
# 4) current running task
set -e
SESSION="agentos"
LOG_DIR="/opt/agent-os/logs"
mkdir -p "$LOG_DIR"

if ! command -v tmux >/dev/null; then
    echo "tmux not installed. Run: sudo apt-get install -y tmux"
    exit 1
fi

# Kill any previous session
tmux kill-session -t "$SESSION" 2>/dev/null || true

# Create session with agent output pane
tmux new-session -d -s "$SESSION" -n main \
    "tail -n 50 -f ${LOG_DIR}/agent.log || true"

# Split for user input (right) — plain English
tmux split-window -h -t "$SESSION" \
    "echo '=== YOUR INPUT (plain English) ==='; echo 'Just type what you want and press Enter.'; echo 'Examples:'; echo '  what is your status?'; echo '  install pytorch so you can use the GPU'; echo '  set a goal to explore the room'; echo '  queue a task to check the camera'; echo '  push the logs'; while true; do read -r line; echo \"$line\" > ${LOG_DIR}/input.fifo; done"

# Split bottom-left for task queue
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION" \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"

# Split bottom-right for current task
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION" \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{\"status\": \"idle\"}'; sleep 1; done"

# Even layout
tmux select-layout -t "$SESSION" tiled

# Attach
tmux attach -t "$SESSION"
