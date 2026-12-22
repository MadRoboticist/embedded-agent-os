#!/bin/bash
# 4-pane tmux. Input is the MAIN pane (pane 0) so focus is always correct.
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

# MAIN pane (0) = YOUR INPUT. This stays selected.
tmux new-session -d -s "$SESSION" -n main \
    "echo '=== YOUR INPUT (plain English) ==='; echo 'Type below and press Enter.'; echo 'Detach: Ctrl-b d'; echo ''; while true; do printf 'you> '; read -r line || break; if [ -n \"$line\" ]; then echo \"$line\" > ${LOG_DIR}/input.fifo & fi; done"

# Right: agent output
tmux split-window -h -t "$SESSION":0.0 \
    "echo '=== AGENT OUTPUT ==='; tail -n 40 -f ${LOG_DIR}/agent.log || true"

# Bottom-left: task queue
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION":0.0 \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"

# Bottom-right: current task
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION":0.1 \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{\"status\": \"idle\"}'; sleep 1; done"

tmux select-layout -t "$SESSION" tiled

# Force focus back to the input pane (pane 0)
tmux select-pane -t "$SESSION":0.0

tmux attach -t "$SESSION"
