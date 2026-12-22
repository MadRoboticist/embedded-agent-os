#!/bin/bash
# 4-pane tmux split screen for Agent OS:
# 1) agent output
# 2) user input (plain English)  <-- focused on attach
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

# Pane 0: agent output
tmux new-session -d -s "$SESSION" -n main \
    "tail -n 50 -f ${LOG_DIR}/agent.log || true"

# Pane 1: user input (right of output)
tmux split-window -h -t "$SESSION":0.0 \
    "echo '=== YOUR INPUT (plain English) ==='; echo 'Type below and press Enter.'; echo ''; while true; do printf 'you> '; read -r line || break; [ -n \"$line\" ] && echo \"$line\" > ${LOG_DIR}/input.fifo; done"

# Pane 2: task queue (below output)
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION":0.0 \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"

# Pane 3: current task (below input)
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION":0.1 \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{\"status\": \"idle\"}'; sleep 1; done"

# Layout
tmux select-layout -t "$SESSION" tiled

# Focus the input pane. After the splits above it is pane 1.
# Confirm by selecting the pane whose command contains 'YOUR INPUT' or just hard-select 1.
tmux select-pane -t "$SESSION":0.1

# Attach (cursor will be in the input pane)
tmux attach -t "$SESSION"
