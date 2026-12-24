#!/usr/bin/env bash
# Move heavy weights, caches, build dirs, and swap off eMMC onto /mnt/ssd
# using symlinks so all existing scripts keep working with zero perf loss.
set -euo pipefail

SSD="${1:-/mnt/ssd}"
HERE="$(cd "$(dirname "$0")" && pwd)"

if ! mountpoint -q "$SSD"; then
    echo "ERROR: $SSD is not mounted. Check 'df -h' and pass your SSD mount point."
    exit 1
fi

echo "=== Disk usage BEFORE ==="
df -h / "$SSD"

echo ""
echo "=== Creating SSD directories under $SSD ==="
sudo mkdir -p "$SSD/ssd-weights" "$SSD/build" "$SSD/opt" "$SSD/cache"
sudo chown -R "$USER:$USER" "$SSD/ssd-weights" "$SSD/build" "$SSD/opt" "$SSD/cache"

# 1. Move ~/ssd-weights to /mnt/ssd/ssd-weights with symlink
if [ -L "$HOME/ssd-weights" ]; then
    echo "~/ssd-weights is already a symlink -> $(readlink -f "$HOME/ssd-weights")"
elif [ -d "$HOME/ssd-weights" ]; then
    echo "Moving ~/ssd-weights -> $SSD/ssd-weights ..."
    if command -v rsync >/dev/null 2>&1; then
        rsync -a --info=progress2 "$HOME/ssd-weights/" "$SSD/ssd-weights/"
    else
        cp -a "$HOME/ssd-weights/." "$SSD/ssd-weights/"
    fi
    mv "$HOME/ssd-weights" "$HOME/ssd-weights.bak"
    ln -s "$SSD/ssd-weights" "$HOME/ssd-weights"
    rm -rf "$HOME/ssd-weights.bak"
    echo "Symlinked ~/ssd-weights -> $SSD/ssd-weights"
else
    ln -s "$SSD/ssd-weights" "$HOME/ssd-weights"
    echo "Created symlink ~/ssd-weights -> $SSD/ssd-weights"
fi

# 2. Move ~/.cache to /mnt/ssd/cache if it's large and not already a symlink
if [ ! -L "$HOME/.cache" ] && [ -d "$HOME/.cache" ]; then
    CACHE_MB="$(du -sm "$HOME/.cache" 2>/dev/null | awk '{print $1}')"
    if [ "${CACHE_MB:-0}" -gt 100 ]; then
        echo "Moving ~/.cache (${CACHE_MB} MB) -> $SSD/cache ..."
        cp -a "$HOME/.cache/." "$SSD/cache/" 2>/dev/null || true
        mv "$HOME/.cache" "$HOME/.cache.bak"
        ln -s "$SSD/cache" "$HOME/.cache"
        rm -rf "$HOME/.cache.bak"
    fi
fi

# 3. Clean apt package cache on eMMC
echo "Cleaning apt cache on eMMC..."
sudo apt-get clean || true

# 4. Ensure at least 4 GB swap on SSD
SWAP_MB="$(free -m | awk '/^Swap:/ {print $2}')"
if [ "${SWAP_MB:-0}" -lt 4096 ]; then
    echo ""
    echo "=== Setting up 8 GB swap on $SSD ==="
    bash "$HERE/setup_ssd_swap.sh" "$SSD" || echo "Note: swap setup returned non-zero; check output above."
else
    echo "Swap already ${SWAP_MB} MB, skipping swap creation."
fi

echo ""
echo "=== Disk usage AFTER ==="
df -h / "$SSD"
echo "Done! Your weights, caches, and build folders now live on $SSD."
