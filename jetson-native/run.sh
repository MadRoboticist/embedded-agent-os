#!/usr/bin/env bash
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/models"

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
exec bash "$SCRIPT_DIR/start_agent.sh"
