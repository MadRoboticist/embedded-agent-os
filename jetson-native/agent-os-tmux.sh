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

# Ensure FIFO exists
if [ ! -p "${LOG_DIR}/input.fifo" ]; then
    rm -f "${LOG_DIR}/input.fifo"
    mkfifo "${LOG_DIR}/input.fifo"
fi

if ! command -v tmux >/dev/null; then
    echo "tmux not installed. Run: sudo apt-get install -y tmux"
    exit 1
fi

# Kill any previous session
tmux kill-session -t "$SESSION" 2>/dev/null || true

# Create session with agent output pane
tmux new-session -d -s "$SESSION" -n main \
    "tail -n 50 -f ${LOG_DIR}/agent.log || true"

# Split for user input (right) — always show a prompt
tmux split-window -h -t "$SESSION" \
    "echo '=== YOUR INPUT (plain English) ==='; echo 'Type below and press Enter.'; echo ''; while true; do printf 'you> '; read -r line || break; [ -n \"$line\" ] && echo \"$line\" > ${LOG_DIR}/input.fifo; done"

# Split bottom-left for task queue
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION" \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"

# Split bottom-right for current task
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION" \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{\"status\": \"idle\"}'; sleep 1; done"

# Even layout and select the input pane
tmux select-layout -t "$SESSION" tiled
tmux select-pane -t "$SESSION":0.1

# Attach
tmux attach -t "$SESSION"
