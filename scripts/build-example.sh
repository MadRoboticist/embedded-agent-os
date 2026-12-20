#!/bin/sh
# Example helper — adjust paths and board as needed
set -e
BR2_EXTERNAL="$(cd "$(dirname "$0")/.." && pwd)/external"
BOARD=${1:-raspberrypi4_64_defconfig}

echo "Using external: $BR2_EXTERNAL"
echo "Board: $BOARD"
echo "Run from a Buildroot directory:"
echo "  make BR2_EXTERNAL=$BR2_EXTERNAL $BOARD"
echo "  make BR2_EXTERNAL=$BR2_EXTERNAL menuconfig   # enable agent"
echo "  make"
