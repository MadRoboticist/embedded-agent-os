#!/bin/bash
# Diagnostic test: checks CPU load first, then GPU load with verbose logging.
# Run WITHOUT sudo so CUDA JIT cache stays in ~/.nv/ComputeCache.
set -euo pipefail

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
MODEL="$HOME/ssd-weights/models/qwen2.5-0.5b-instruct-q4_k_m.gguf"
NGL="${1:-12}"

echo "=== 1. Model file & RAM ==="
ls -lh "$MODEL"
free -h

echo ""
echo "=== 2. Quick CPU test (-ngl 0, confirms model loads cleanly) ==="
/usr/local/bin/llama-cli \
    -m "$MODEL" \
    -ngl 0 \
    -c 512 \
    -n 20 \
    -no-cnv \
    --no-display-prompt \
    -p "<|im_start|>user
Say hi in 5 words.<|im_end|>
<|im_start|>assistant
" < /dev/null

echo ""
echo "=== 3. GPU test (-ngl $NGL, verbose) ==="
echo "(Note: first GPU run on sm_53 may pause 30-90s while CUDA JIT-compiles & caches kernels)"
/usr/local/bin/llama-cli \
    -m "$MODEL" \
    -ngl "$NGL" \
    -c 512 \
    -n 20 \
    -no-cnv \
    --verbose \
    --no-display-prompt \
    -p "<|im_start|>user
Say hi in 5 words.<|im_end|>
<|im_start|>assistant
" < /dev/null

echo ""
echo "=== DONE ==="
