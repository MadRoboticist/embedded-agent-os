#!/bin/bash
# Build the on-device LoRA trainer (tx1-lora-train) for the Jetson TX1.
# Needs only g++ (build-essential). It does not link llama.cpp: it reads the
# base GGUF and writes b5488-compatible LoRA GGUF files directly.
# Usage: bash jetson-native/setup_lora_trainer.sh
set -u

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/lora/tx1_lora_train.cpp"
OUT="$HERE/lora/tx1-lora-train"

if [ ! -f "$SRC" ]; then
    echo "Missing $SRC"
    exit 1
fi

if ! command -v g++ >/dev/null 2>&1; then
    echo "g++ not found. Installing build-essential..."
    sudo apt-get update
    sudo apt-get install -y build-essential
fi

echo "Compiling tx1-lora-train..."
if ! g++ -O3 -march=native -ffast-math -std=c++11 -fopenmp -o "$OUT" "$SRC"; then
    echo "Retrying with portable flags..."
    if ! g++ -O3 -std=c++11 -fopenmp -o "$OUT" "$SRC"; then
        g++ -O3 -std=c++11 -o "$OUT" "$SRC" || { echo "Compile failed."; exit 1; }
    fi
fi
chmod +x "$OUT"
echo "Built $OUT"

echo "Installing /usr/local/bin/tx1-lora-train (sudo may ask for your password)..."
if sudo install -m 755 "$OUT" /usr/local/bin/tx1-lora-train; then
    echo "Installed /usr/local/bin/tx1-lora-train"
else
    echo "Could not install to /usr/local/bin; the agent will use $OUT directly."
fi

mkdir -p "${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/loras"
echo
echo "LoRA trainer ready. Restart the agent with: bash jetson-native/run.sh"
