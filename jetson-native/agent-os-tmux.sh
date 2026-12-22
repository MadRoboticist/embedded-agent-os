#!/bin/bash
# 4-pane tmux. Input pane appends to input.txt (verified working path).
set -e
SESSION="agentos"
LOG_DIR="/opt/agent-os/logs"
mkdir -p "$LOG_DIR"
touch "${LOG_DIR}/input.txt"
chmod 666 "${LOG_DIR}/input.txt"

if ! command -v tmux >/dev/null; then
    echo "tmux not installed"
    exit 1
fi

tmux kill-session -t "$SESSION" 2>/dev/null || true

# Pane 0 = INPUT. Uses a simple loop that appends every line.
tmux new-session -d -s "$SESSION" -n main \
    "bash -c 'echo \"=== YOUR INPUT ===\"; echo \"Type and press Enter.\"; echo \"\"; while true; do printf \"you> \"; IFS= read -r line || break; [ -z \"\$line\" ] && continue; echo \"\$line\" >> ${LOG_DIR}/input.txt; done'"

# Pane 1 = output
tmux split-window -h -t "$SESSION":0.0 \
    "echo '=== AGENT OUTPUT ==='; tail -n 30 -f ${LOG_DIR}/agent.log || true"

# Pane 2 = queue
tmux select-pane -t "$SESSION":0.0
tmux split-window -v -t "$SESSION":0.0 \
    "echo '=== TASK QUEUE ==='; while true; do clear; echo '=== TASK QUEUE ==='; cat ${LOG_DIR}/queue.json 2>/dev/null || echo '[]'; sleep 1; done"

# Pane 3 = current
tmux select-pane -t "$SESSION":0.1
tmux split-window -v -t "$SESSION":0.1 \
    "echo '=== CURRENT TASK ==='; while true; do clear; echo '=== CURRENT TASK ==='; cat ${LOG_DIR}/current.json 2>/dev/null || echo '{}'; sleep 1; done"

tmux select-layout -t "$SESSION" tiled
tmux select-pane -t "$SESSION":0.0
tmux attach -t "$SESSION"
