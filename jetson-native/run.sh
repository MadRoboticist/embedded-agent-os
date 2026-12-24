#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

echo "=== 1/3: Checking SATA SSD swap ==="
if swapon --show | grep -q swapfile; then
    echo "Swapfile already active, skipping."
else
    bash "$SCRIPT_DIR/setup_ssd_swap.sh" || echo "Note: Swap setup skipped or needs SSD mount; continuing..."
fi

echo ""
echo "=== 2/3: Checking TensorRT vision detector ==="
if [ -f "$HOME/ssd-weights/vision/detector.engine" ]; then
    echo "TensorRT detector engine already built, skipping."
else
    bash "$SCRIPT_DIR/setup_vision_model.sh" || echo "Note: Vision engine build skipped/failed; camera + LLM will still start..."
fi

echo ""
echo "=== 3/3: Starting local agent ==="
exec bash "$SCRIPT_DIR/start_agent.sh"
