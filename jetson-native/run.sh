#!/usr/bin/env bash
# Start the agent in the background: it keeps running when the terminal or SSH session is closed.
#
#   bash jetson-native/run.sh                start
#   bash jetson-native/run.sh stop           stop (same as Exit in the web UI)
#   bash jetson-native/run.sh status         is it running, and where
#   bash jetson-native/run.sh log            follow what it prints (Ctrl-C only stops watching)
#   bash jetson-native/run.sh --foreground   run in this terminal, Ctrl-C stops the agent
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}"
MODELS_DIR="$DATA/models"
PID="$DATA/agent.pid"
LOG="$DATA/agent.log"
PORT="${AGENT_PORT:-8888}"

# The process id stays the same through an update, see start_agent.sh and update.py.
running() {
    P="$(cat "$PID" 2>/dev/null)"
    [ -n "$P" ] && [ -r "/proc/$P/cmdline" ] || return 1
    CMD="$(tr '\0' ' ' < "/proc/$P/cmdline")"
    [[ "$CMD" == *run.sh* || "$CMD" == *start_agent.sh* || "$CMD" == *update.py* ]]
}
answers() { curl -fs -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/api/update"; }
address() {
    local ip
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    echo "http://${ip:-127.0.0.1}:$PORT"
}

prepare() {
    echo "=== 1/2: Checking SATA SSD swap ==="
    if swapon --show | grep -q swapfile; then
        echo "Swapfile already active, skipping."
    else
        bash "$SCRIPT_DIR/setup_ssd_swap.sh" || echo "Note: Swap setup skipped or needs SSD mount; continuing..."
    fi

    if ! ls "$MODELS_DIR"/SmolVLM-500M-Instruct-*.gguf >/dev/null 2>&1 || ! ls "$MODELS_DIR"/mmproj-SmolVLM-500M-Instruct-*.gguf >/dev/null 2>&1; then
        echo ""
        echo "Note: SmolVLM-500M is not installed yet — run 'bash jetson-native/setup_vlm.sh' once to enable local VLM + video overlays."
    fi

    echo ""
    echo "=== 2/2: Starting local agent ==="
}

case "${1:-start}" in
    --foreground)
        mkdir -p "$DATA"
        echo $$ > "$PID"
        [ "${2:-}" = "--prepared" ] || prepare
        exec bash "$SCRIPT_DIR/start_agent.sh"
        ;;
    start)
        if running || answers; then
            echo "The agent is already running: $(address)"
            exit 0
        fi
        prepare             # here, because it may ask for your password
        mkdir -p "$DATA"
        [ -f "$LOG" ] && mv -f "$LOG" "$LOG.old"
        setsid nohup bash "$SCRIPT_DIR/run.sh" --foreground --prepared < /dev/null >> "$LOG" 2>&1 &
        NEW=$!
        echo "Starting in the background. This can take a few minutes; you can close this window at any time."
        while ! answers; do
            if ! kill -0 "$NEW" 2>/dev/null; then
                echo "The agent did not start:"
                tail -n 30 "$LOG"
                exit 1
            fi
            sleep 1
        done
        echo "Running: $(address)"
        echo "It keeps running when you close this window. Stop it with Exit in the web UI or: bash jetson-native/run.sh stop"
        ;;
    stop)
        if ! running; then
            if answers; then
                echo "It was not started by this script. Use Exit in the web UI: $(address)"
                exit 1
            fi
            echo "The agent is not running."
            exit 0
        fi
        if [[ "$CMD" == *update.py* ]]; then
            echo "It is installing an update. Wait until that is done: $(address)"
            exit 1
        fi
        kill -TERM "$P"
        for _ in $(seq 1 45); do
            running || { echo "Stopped."; exit 0; }
            sleep 1
        done
        echo "It is still stopping. See: bash jetson-native/run.sh log"
        exit 1
        ;;
    status)
        if answers; then echo "Running: $(address)"
        elif running; then echo "Starting or stopping. See: bash jetson-native/run.sh log"
        else echo "Not running."; exit 1; fi
        ;;
    log)
        tail -n 50 -F "$LOG"
        ;;
    *)
        sed -n '2,8p' "${BASH_SOURCE[0]}"
        exit 1
        ;;
esac
