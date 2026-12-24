#!/bin/bash
# Install CUDA 10.2 prebuilt llama.cpp (Tegra X1 / sm_53) + Qwen2.5-0.5B-Instruct GGUF
# and run a quick GPU smoke test on Jetson TX1.
set -euo pipefail

BASE_URL="https://kreier.github.io/llama.cpp-jetson.nano/bin"
MODEL_DIR="$HOME/ssd-weights/models"
MODEL_FILE="$MODEL_DIR/qwen2.5-0.5b-instruct-q4_k_m.gguf"
MODEL_URL="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"

echo "=== 1. Checking dependencies ==="
for cmd in curl sudo; do
    command -v "$cmd" >/dev/null || { echo "Missing required command: $cmd"; exit 1; }
done

mkdir -p "$MODEL_DIR"
AVAIL_MB=$(df -m "$MODEL_DIR" | awk 'NR==2 {print $4}')
echo "Free space at $MODEL_DIR: ${AVAIL_MB} MB"
if [ "$AVAIL_MB" -lt 800 ]; then
    echo "Need at least 800 MB free at $MODEL_DIR. Aborting."
    exit 1
fi

echo "=== 2. Installing CUDA 10.2 llama.cpp binaries ==="
TMP_DIR=$(mktemp -d)
trap 'rm -rf "$TMP_DIR"' EXIT

BINARIES="llama-cli llama-server llama-bench"
LIBS="libllama.so libggml.so libggml-base.so libggml-cpu.so libggml-cuda.so"

for f in $BINARIES $LIBS; do
    echo "  Downloading $f..."
    curl -fsSL -o "$TMP_DIR/$f" "$BASE_URL/$f"
done

sudo install -d -m 755 /usr/local/bin /usr/local/lib
for f in $BINARIES; do
    sudo install -m 755 "$TMP_DIR/$f" "/usr/local/bin/$f"
done
for f in $LIBS; do
    sudo install -m 644 "$TMP_DIR/$f" "/usr/local/lib/$f"
done
sudo ldconfig

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
if ! grep -q '/usr/local/lib' "$HOME/.bashrc" 2>/dev/null; then
    echo 'export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"' >> "$HOME/.bashrc"
fi

echo "=== 3. Checking shared libraries and version ==="
MISSING=$(ldd /usr/local/bin/llama-cli | grep "not found" || true)
if [ -n "$MISSING" ]; then
    echo "WARNING: Missing shared libraries:"
    echo "$MISSING"
    exit 1
fi
/usr/local/bin/llama-cli --version

echo "=== 4. Downloading Qwen2.5-0.5B-Instruct (Q4_K_M, ~491 MB) ==="
if [ -f "$MODEL_FILE" ] && [ "$(stat -c%s "$MODEL_FILE")" -gt 450000000 ]; then
    echo "Model already present: $MODEL_FILE"
else
    curl -fSL -C - --progress-bar -o "$MODEL_FILE" "$MODEL_URL"
fi

echo "=== 5. Running GPU smoke test ==="
/usr/local/bin/llama-cli \
    -m "$MODEL_FILE" \
    -ngl 99 \
    -c 1024 \
    -n 48 \
    -no-cnv \
    --no-display-prompt \
    -p "<|im_start|>system
You are a concise robotics assistant running locally on a Jetson TX1.<|im_end|>
<|im_start|>user
Confirm in one short sentence that you are running locally.<|im_end|>
<|im_start|>assistant
" < /dev/null

echo ""
echo "=== DONE: Local GPU LLM is installed and working ==="
