#!/bin/bash
# Start the local llama-server (GPU) and the TX1 agent web UI.
# Usage: bash jetson-native/start_agent.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

MODEL="$HOME/ssd-weights/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
INDEX="$HOME/ssd-weights/index.json"
LLAMA_BIN="${LLAMA_SERVER:-/usr/local/bin/llama-server}"
LLAMA_LOG="${LLAMA_LOG:-/tmp/llama-server-agent.log}"
LLAMA_PID=""
STARTED_LLAMA=0

cleanup() {
    echo
    echo "Stopping agent..."
    if [ -n "${AGENT_PID:-}" ]; then
        kill "$AGENT_PID" 2>/dev/null || true
    fi
    if [ "$STARTED_LLAMA" -eq 1 ] && [ -n "$LLAMA_PID" ]; then
        kill "$LLAMA_PID" 2>/dev/null || true
        wait "$LLAMA_PID" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

health_ok() {
    curl -fs -o /dev/null --max-time 2 http://127.0.0.1:8080/health
}

if [ ! -f "$MODEL" ]; then
    echo "Model not found: $MODEL"
    echo "Run: bash jetson-native/setup_local_llm.sh"
    exit 1
fi
if [ ! -x "$LLAMA_BIN" ]; then
    echo "llama-server not found: $LLAMA_BIN"
    exit 1
fi

python3 "$HERE/weight_index.py" >/dev/null || true

if health_ok; then
    echo "llama-server already running on 127.0.0.1:8080; reusing it."
else
    LORA_ARGS=()
    HELP="$("$LLAMA_BIN" --help 2>&1 || true)"
    if echo "$HELP" | grep -q -- "--lora"; then
        while IFS= read -r p; do
            [ -n "$p" ] || continue
            p="${p/#\~/$HOME}"
            if [ -f "$p" ]; then
                LORA_ARGS+=(--lora "$p")
                echo "Will load LoRA: $p"
            else
                echo "Index lists a LoRA that is missing, skipping: $p"
            fi
        done < <(python3 - "$INDEX" <<'PY'
import json, os, sys
path = sys.argv[1]
try:
    data = json.load(open(path))
except Exception:
    data = {}
seen = set()
for e in data.get("adapters", []):
    p = (e.get("path") or "").strip()
    if not p or p in seen:
        continue
    seen.add(p)
    full = os.path.expanduser(p)
    if not os.path.isfile(full):
        continue
    try:
        with open(full, "rb") as f:
            magic = f.read(4)
    except Exception:
        magic = b""
    if magic != b"GGUF":
        sys.stderr.write("Skipping non-GGUF adapter in index: %s\n" % full)
        continue
    print(full)
PY
)
        if [ "${#LORA_ARGS[@]}" -gt 0 ] && echo "$HELP" | grep -q -- "--lora-init-without-apply"; then
            LORA_ARGS+=(--lora-init-without-apply)
        fi
    fi

    echo "Starting llama-server..."
    "$LLAMA_BIN" \
        -m "$MODEL" \
        -ngl 99 \
        -c 1024 \
        -b 256 \
        --no-mmap \
        --host 127.0.0.1 \
        --port 8080 \
        ${LORA_ARGS[@]+"${LORA_ARGS[@]}"} \
        > "$LLAMA_LOG" 2>&1 &
    LLAMA_PID=$!
    STARTED_LLAMA=1

    echo "Waiting for llama-server health (first GPU start can take a minute)..."
    ok=0
    for i in $(seq 1 180); do
        if health_ok; then ok=1; break; fi
        if ! kill -0 "$LLAMA_PID" 2>/dev/null; then
            echo "llama-server exited. Log:"
            tail -n 40 "$LLAMA_LOG" || true
            exit 1
        fi
        sleep 1
    done
    if [ "$ok" -ne 1 ]; then
        echo "llama-server did not become healthy. Log:"
        tail -n 40 "$LLAMA_LOG" || true
        exit 1
    fi
    echo "llama-server is ready."
fi

IP="$(hostname -I 2>/dev/null | awk '{print $1}')"
[ -n "$IP" ] || IP="127.0.0.1"
echo
echo "Open on your phone: http://$IP:8888"
echo "Local LLM log: $LLAMA_LOG"
echo "Press Ctrl-C to stop."
echo

python3 "$HERE/agent_server.py" &
AGENT_PID=$!
wait "$AGENT_PID"
