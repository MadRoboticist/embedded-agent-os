#!/bin/bash
# Start the local llama-server (SmolVLM-500M VLM if installed, else Qwen2.5-0.5B)
# and the TX1 agent web UI.
# Usage: bash jetson-native/start_agent.sh
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
cd "$ROOT"

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export ENABLE_YOLO="${ENABLE_YOLO:-0}"

MODELS_DIR="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/models"
FALLBACK_MODEL="$MODELS_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf"
INDEX="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/index.json"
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

if [ ! -x "$LLAMA_BIN" ]; then
    echo "llama-server not found: $LLAMA_BIN"
    exit 1
fi

HELP="$("$LLAMA_BIN" --help 2>&1 || true)"

# Auto-detect SmolVLM-500M + mmproj + --mmproj support
SMOL_MODEL=""
for cand in "$MODELS_DIR"/SmolVLM-500M-Instruct-Q8_0.gguf "$MODELS_DIR"/SmolVLM-500M-Instruct-*.gguf; do
    if [ -f "$cand" ]; then
        SMOL_MODEL="$cand"
        break
    fi
done

SMOL_MMPROJ=""
for cand in "$MODELS_DIR"/mmproj-SmolVLM-500M-Instruct-f16.gguf "$MODELS_DIR"/mmproj-SmolVLM-500M-Instruct-*.gguf; do
    if [ -f "$cand" ]; then
        SMOL_MMPROJ="$cand"
        break
    fi
done

USE_VLM=0
if [ -n "$SMOL_MODEL" ] && [ -n "$SMOL_MMPROJ" ] && echo "$HELP" | grep -q -- "--mmproj"; then
    USE_VLM=1
    MODEL="$SMOL_MODEL"
    CTX_SIZE=2048
    export AGENT_VLM_MODE=1
    export AGENT_MODEL_LABEL="SmolVLM-500M"
    echo "VLM mode enabled: $(basename "$SMOL_MODEL") + $(basename "$SMOL_MMPROJ")"
else
    MODEL="$FALLBACK_MODEL"
    CTX_SIZE=1024
    export AGENT_VLM_MODE=0
    export AGENT_MODEL_LABEL="Qwen-0.5B"
    if [ ! -f "$MODEL" ]; then
        echo "Model not found: $MODEL"
        echo "Run: bash jetson-native/setup_vlm.sh  (for SmolVLM-500M VLM)"
        echo "  or bash jetson-native/setup_local_llm.sh  (for Qwen2.5-0.5B)"
        exit 1
    fi
    echo "Fallback LLM mode: $(basename "$MODEL") (run bash jetson-native/setup_vlm.sh for SmolVLM-500M)"
fi

python3 "$HERE/weight_index.py" >/dev/null || true

if health_ok; then
    echo "llama-server already running on 127.0.0.1:8080; reusing it."
else
    LORA_ARGS=()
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

    MMPROJ_ARGS=()
    if [ "$USE_VLM" -eq 1 ]; then
        MMPROJ_ARGS=(--mmproj "$SMOL_MMPROJ")
    fi

    echo "Starting llama-server..."
    "$LLAMA_BIN" \
        -m "$MODEL" \
        ${MMPROJ_ARGS[@]+"${MMPROJ_ARGS[@]}"} \
        -ngl 99 \
        -c "$CTX_SIZE" \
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
