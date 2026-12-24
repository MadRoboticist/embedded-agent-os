#!/bin/bash
# Quick TX1 GPU smoke test for llama.cpp (pass GPU layer count as $1, default 12).
set -euo pipefail

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
MODEL="$HOME/ssd-weights/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
NGL="${1:-12}"

echo "=== Memory before load ==="
free -h

echo "=== Running llama-cli (--no-mmap -ngl $NGL -c 512) ==="
/usr/local/bin/llama-cli \
    -m "$MODEL" \
    --no-mmap \
    -ngl "$NGL" \
    -c 512 \
    -n 40 \
    -no-cnv \
    --no-display-prompt \
    -p "<|im_start|>system
You are a concise robotics assistant running locally on a Jetson TX1.<|im_end|>
<|im_start|>user
Confirm in one short sentence that you are running locally.<|im_end|>
<|im_start|>assistant
" < /dev/null

echo ""
echo "=== DONE ==="
