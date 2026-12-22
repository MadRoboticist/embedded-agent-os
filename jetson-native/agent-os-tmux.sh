#!/bin/bash
# 4-pane tmux for Agent OS. Compatible with tmux 2.1 (Ubuntu 16.04).
# Input is created first so it is pane 0 and stays focused.
set -e
SESSION="agentos"
LOG_DIR="/opt/agent-os/logs"
mkdir -p "$LOG_DIR"

if [ ! -p "${LOG_DIR}/input.fifo" ]; then
    rm -f "${LOG_DIR}/input.fifo"
    mkfifo "${LOG_DIR}/input.fifo"
fi

if ! command -v tmux >/dev/null; then
    echo "tmux not installed"
    exit 1
fi

tmux kill-session -t "$SESSION" 2>/dev/null || true

# Pane 0 = INPUT (created first, remains selected)
tmux new-session -d -s "$SESSION" -n main \
    "echo '=== YOUR INPUT (plain English) ==='; echo 'Type below and press Enter.'; echo 'Detach: Ctrl-b d'; echo ''; while true; do printf 'you> '; read -r line || break; if [ -n \"$line\" ]; then echo \"$line\" > ${LOG_DIR}/input.fifo & fi; done"

# Pane 1 = agent output (right of input)
tmux split-window -h -t "$SESSION":0.0 \
    "echo '=== AGENT OUTPUT ==='; tail -n 40 -f ${LOG_DIR}/agent.log || true"

# Pane 2 = task queue (below input)
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION":0.0 \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"

# Pane 3 = current task (below output)
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION":0.1 \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{\"status\": \"idle\"}'; sleep 1; done"

tmux select-layout -t "$SESSION" tiled

# Force focus back to pane 0 (the input pane)
tmux select-pane -t "$SESSION":0.0

tmux attach -t "$SESSION"
