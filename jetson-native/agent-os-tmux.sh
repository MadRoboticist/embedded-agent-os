#!/bin/bash
# 4-pane tmux. Input pane is tagged and always focused on attach.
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

# Create with input as the first pane and give it a title
tmux new-session -d -s "$SESSION" -n main \
    "echo '=== YOUR INPUT (plain English) ==='; echo 'Type below and press Enter.'; echo 'Detach: Ctrl-b d'; echo ''; while true; do printf 'you> '; read -r line || break; if [ -n \"$line\" ]; then echo \"$line\" > ${LOG_DIR}/input.fifo & fi; done"
tmux select-pane -t "$SESSION":0.0 -T "INPUT"

# Agent output
tmux split-window -h -t "$SESSION":0.0 \
    "echo '=== AGENT OUTPUT ==='; tail -n 40 -f ${LOG_DIR}/agent.log || true"
tmux select-pane -T "OUTPUT"

# Task queue
tmux select-pane -t "$SESSION":0.0
tmux split-window -v \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"
tmux select-pane -T "QUEUE"

# Current task
tmux select-pane -t INPUT
tmux split-window -v \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{\"status\": \"idle\"}'; sleep 1; done"
tmux select-pane -T "CURRENT"

tmux select-layout -t "$SESSION" tiled

# Always focus the INPUT pane by title
tmux select-pane -t INPUT

tmux attach -t "$SESSION"
