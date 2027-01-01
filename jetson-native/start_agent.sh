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
export AGENT_CAN_UPDATE=1      # this script hands over to update.py, see the end

MODELS_DIR="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/models"
FALLBACK_MODEL="$MODELS_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf"
INDEX="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/index.json"
LLAMA_BIN="${LLAMA_SERVER:-/usr/local/bin/llama-server}"
LLAMA_LOG="${LLAMA_LOG:-/tmp/llama-server-agent.log}"
LLAMA_PID=""

WEIGHTS_ROOT="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}"
LAUNCH_SCRIPT="$WEIGHTS_ROOT/llama_launch.sh"
PID_FILE="$WEIGHTS_ROOT/llama_server.pid"

# Record how llama-server is launched so the LoRA trainer can restart it after
# writing a new adapter (llama-server b5488 only loads LoRA files at startup).
# LoRA paths are re-read from index.json each time, so newly trained adapters load.
write_launch_script() {
    mkdir -p "$WEIGHTS_ROOT"
    {
        echo '#!/bin/bash'
        echo '# Written by start_agent.sh. Restarts llama-server with every GGUF LoRA listed in index.json.'
        echo 'export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"'
        printf 'INDEX=%q\n' "$INDEX"
        printf 'LLAMA_BIN=%q\n' "$LLAMA_BIN"
        printf 'MODEL=%q\n' "$MODEL"
        printf 'CTX_SIZE=%q\n' "$CTX_SIZE"
        printf 'MMPROJ=%q\n' "${SMOL_MMPROJ:-}"
        printf 'USE_VLM=%q\n' "$USE_VLM"
        cat <<'EOS'
ARGS=(-m "$MODEL" -ngl 99 -c "$CTX_SIZE" -b 256 --no-mmap --host 127.0.0.1 --port 8080)
if [ "$USE_VLM" = "1" ] && [ -n "$MMPROJ" ]; then
    ARGS+=(--mmproj "$MMPROJ")
fi
N=0
while IFS= read -r p; do
    [ -n "$p" ] || continue
    if [ -f "$p" ] && [ "$(head -c 4 "$p")" = "GGUF" ]; then
        ARGS+=(--lora "$p")
        N=$((N+1))
    fi
done < <(python3 - "$INDEX" "$MODEL" $(grep -q "dropping lora adapter" "$LLAMA_BIN" && echo swap) <<'PY'
import json, os, struct, sys

def gguf_arch(path):
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                return None
            ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
            def rd_str():
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", "replace")
            sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
            def skip_val(vt):
                if vt == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                elif vt == 9:
                    at, cnt = struct.unpack("<IQ", f.read(12))
                    if at in sizes:
                        f.seek(sizes[at] * cnt, 1)
                    else:
                        for _ in range(cnt):
                            skip_val(at)
                elif vt in sizes:
                    f.seek(sizes[vt], 1)
                else:
                    raise ValueError(vt)
            for _ in range(min(n_kv, 256)):
                k = rd_str()
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "general.architecture" and vt == 8:
                    return rd_str()
                skip_val(vt)
    except Exception:
        return None
    return None

try:
    data = json.load(open(sys.argv[1]))
except Exception:
    data = {}
base_arch = gguf_arch(sys.argv[2]) if len(sys.argv) > 2 else None
seen = set()
# One that can load sets while it runs (setup_fast_weights.sh) starts with the router and the sets used last. The rest come when they are needed.
files = []
try:
    room = max(2, int(os.environ.get("AGENT_LORA_SETS") or 10))
except ValueError:
    room = 10

def when(e):
    try:
        return float(e.get("last_used") or 0)
    except (TypeError, ValueError):
        return 0.0

for e in data.get("adapters", []):
    p = (e.get("path") or e.get("lora_path") or "").strip()
    if not p:
        continue
    full = os.path.expanduser(p)
    if full in seen or not os.path.isfile(full):
        continue
    seen.add(full)
    if base_arch:
        la = gguf_arch(full)
        if la and la != base_arch:
            sys.stderr.write("Skipping LoRA %s (arch %s != base %s)\n" % (full, la, base_arch))
            continue
    files.append((e.get("id") != "router", -when(e), full))
files = [f for _, _, f in files] if sys.argv[3:] != ["swap"] else [f for _, _, f in sorted(files)][:room]
print("\n".join(files))
PY
)
LAUNCH_HELP="$("$LLAMA_BIN" --help 2>&1 || true)"
if [ "$N" -gt 0 ] && [[ "$LAUNCH_HELP" == *"--lora-init-without-apply"* ]]; then
    ARGS+=(--lora-init-without-apply)
fi
exec "$LLAMA_BIN" "${ARGS[@]}"
EOS
    } > "$LAUNCH_SCRIPT.tmp"
    mv "$LAUNCH_SCRIPT.tmp" "$LAUNCH_SCRIPT"
    chmod +x "$LAUNCH_SCRIPT"
}
STARTED_LLAMA=0

EARLY_PID=""
cleanup() {
    echo
    echo "Stopping agent..."
    if [ -n "$EARLY_PID" ] && grep -qs not_yet.py "/proc/$EARLY_PID/cmdline"; then
        kill "$EARLY_PID" 2>/dev/null || true
    fi
    if [ -n "${AGENT_PID:-}" ]; then
        kill "$AGENT_PID" 2>/dev/null || true
    fi
    if [ -f "$PID_FILE" ]; then
        kill "$(cat "$PID_FILE")" 2>/dev/null || true
    fi
    if [ "$STARTED_LLAMA" -eq 1 ] && [ -n "$LLAMA_PID" ]; then
        kill "$LLAMA_PID" 2>/dev/null || true
        wait "$LLAMA_PID" 2>/dev/null || true
    fi
    # Leftover background training / image embedding, if any (exact process name).
    pkill -TERM -x tx1-lora-train 2>/dev/null || true
    pkill -TERM -x tx1-img-embed 2>/dev/null || true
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
if [ -n "$SMOL_MODEL" ] && [ -n "$SMOL_MMPROJ" ] && [[ "$HELP" == *"--mmproj"* ]]; then
    USE_VLM=1
    MODEL="$SMOL_MODEL"
    CTX_SIZE="${LLAMA_CTX:-4096}"
    export AGENT_VLM_MODE=1
    export AGENT_MODEL_LABEL="SmolVLM-500M"
    echo "VLM mode enabled: $(basename "$SMOL_MODEL") + $(basename "$SMOL_MMPROJ")"
else
    MODEL="$FALLBACK_MODEL"
    CTX_SIZE="${LLAMA_CTX:-4096}"
    export AGENT_VLM_MODE=0
    export AGENT_MODEL_LABEL="Qwen-0.5B"
    if [ ! -f "$MODEL" ]; then
        echo "Model not found: $MODEL"
        echo "Run: bash jetson-native/setup_vlm.sh  (for SmolVLM-500M VLM)"
        echo "  or bash jetson-native/setup_local_llm.sh  (for Qwen2.5-0.5B)"
        exit 1
    fi
    echo "Fallback LLM mode: $(basename "$MODEL") (run bash jetson-native/setup_vlm.sh for SmolVLM-500M)"
    echo "  (VLM check: model=${SMOL_MODEL:-missing}, mmproj=${SMOL_MMPROJ:-missing}, llama-server --mmproj=$([[ "$HELP" == *"--mmproj"* ]] && echo yes || echo no))"
fi

# Context window for llama-server. Default 4096 is safe on the 4 GB TX1 for
# SmolVLM-500M (~416 MB + ~190 MB mmproj); override with LLAMA_CTX.
case "$CTX_SIZE" in
    ''|*[!0-9]*) CTX_SIZE=4096 ;;
esac
export LLAMA_CTX="$CTX_SIZE"
export AGENT_LLAMA_CTX="$CTX_SIZE"
echo "llama-server context size: $CTX_SIZE tokens"

# Until the agent runs, this answers in the chat and by voice that he is still loading. See not_yet.py.
nice -n 5 python3 "$HERE/not_yet.py" &
EARLY_PID=$!
export AGENT_EARLY_PID="$EARLY_PID"

python3 "$HERE/weight_index.py" >/dev/null || true

if health_ok; then
    echo "llama-server already running on 127.0.0.1:8080; reusing it."
    write_launch_script
else
    LORA_ARGS=()
    if [[ "$HELP" == *"--lora"* ]]; then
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
        if [ "${#LORA_ARGS[@]}" -gt 0 ] && [[ "$HELP" == *"--lora-init-without-apply"* ]]; then
            LORA_ARGS+=(--lora-init-without-apply)
        fi
    fi

    MMPROJ_ARGS=()
    if [ "$USE_VLM" -eq 1 ]; then
        MMPROJ_ARGS=(--mmproj "$SMOL_MMPROJ")
    fi

    write_launch_script
    echo "Starting llama-server..."
    bash "$LAUNCH_SCRIPT" > "$LLAMA_LOG" 2>&1 &
    LLAMA_PID=$!
    echo "$LLAMA_PID" > "$PID_FILE"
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

# Else every thread gets a pool of memory of its own, and what is freed in one stays there. Pieces of a megabyte and more go back at once.
MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}" MALLOC_MMAP_THRESHOLD_="${MALLOC_MMAP_THRESHOLD_:-1048576}" python3 "$HERE/agent_server.py" &
AGENT_PID=$!
wait "$AGENT_PID"
AGENT_STATUS=$?
# If the wait was interrupted by a signal, wait again for the agent to finish.
while kill -0 "$AGENT_PID" 2>/dev/null; do
    wait "$AGENT_PID"
    AGENT_STATUS=$?
done
if [ "$AGENT_STATUS" -eq 0 ]; then
    echo "Agent stopped."
fi
# Update requested in the web UI, or a new version that failed: see update.py. It starts run.sh again.
UPDATE_DIR="$WEIGHTS_ROOT/update"
if [ "$AGENT_STATUS" -eq 0 ] && [ -f "$UPDATE_DIR/request.json" ]; then
    trap - EXIT INT TERM
    cleanup
    exec python3 "$HERE/update.py" apply
fi
if [ "$AGENT_STATUS" -ne 0 ] && [ "$AGENT_STATUS" -lt 128 ] && [ -f "$UPDATE_DIR/trial.json" ]; then
    trap - EXIT INT TERM
    cleanup
    python3 "$HERE/update.py" rollback
fi
exit "$AGENT_STATUS"
