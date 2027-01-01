#!/usr/bin/env bash
# Teaches llama-server to load and drop weight sets while it runs (lora/llama-server-swap.patch, used by lora_cache.py), so that freshly
# trained weights need no restart. Compiles one file in the llama.cpp folder that setup_vlm.sh left.
#
# Usage: bash jetson-native/setup_fast_weights.sh          build and install it
#        bash jetson-native/setup_fast_weights.sh --undo   put the llama-server from before back
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PATCH="$HERE/lora/llama-server-swap.patch"
BIN="${LLAMA_BIN:-/usr/local/bin/llama-server}"
BEFORE="$BIN.before-fast-weights"
SUDO=""
[ -w "$(dirname "$BIN")" ] || SUDO="sudo"
has_it() { grep -q "dropping lora adapter" "$1"; }

if [ "${1:-}" = "--undo" ]; then
    if [ ! -f "$BEFORE" ]; then
        echo "There is no earlier llama-server to go back to ($BEFORE)."
        exit 1
    fi
    $SUDO cp -p "$BEFORE" "$BIN.new"
    $SUDO mv "$BIN.new" "$BIN"
    echo "The llama-server from before is back. Restart Twisty to use it."
    exit 0
fi

DIR=""
for d in "${LLAMA_BUILD_DIR:-}" /mnt/ssd/build/llama-vlm-b5488 "$HOME/llama-vlm-b5488" ${SUDO_USER:+"$(getent passwd "$SUDO_USER" | cut -d: -f6)/llama-vlm-b5488"}; do
    if [ -n "$d" ] && [ -f "$d/build/Makefile" ] && [ -f "$d/tools/server/server.cpp" ]; then
        DIR="$d"
        break
    fi
done
if [ -z "$DIR" ]; then
    echo "ERROR: The llama.cpp folder that setup_vlm.sh built is not there any more."
    echo "Run: bash jetson-native/setup_vlm.sh   (an hour or more; it builds this in as well)"
    exit 1
fi
# The folder belongs to whoever built it, and git refuses to work in another account's folder.
g() { git -c safe.directory="$DIR" -C "$DIR" "$@"; }

echo "=== Adding the command to $DIR ==="
g checkout -- tools/server/server.cpp tools/server/utils.hpp
g apply "$PATCH"

echo "=== Compiling llama-server (one file; some minutes on the TX1) ==="
OUT="$DIR/build/bin/llama-server"
KEEP="$OUT.keep"
cp -p "$OUT" "$KEEP" 2>/dev/null || true
# "/fast" leaves the CUDA libraries alone, which would take most of an hour.
if ! nice -n 10 make -C "$DIR/build" llama-server/fast; then
    [ ! -f "$KEEP" ] || mv "$KEEP" "$OUT"
    echo "ERROR: llama-server did not compile. The installed one is as it was."
    exit 1
fi
rm -f "$KEEP"
if ! has_it "$OUT" || ! LD_LIBRARY_PATH="$DIR/build/bin:/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}" "$OUT" --help >/dev/null 2>&1; then
    echo "ERROR: The new llama-server does not start. The installed one is as it was."
    exit 1
fi

if [ -f "$BIN" ] && ! has_it "$BIN"; then
    $SUDO cp -p "$BIN" "$BEFORE"
fi
$SUDO install -m 0755 "$OUT" "$BIN.new"
$SUDO mv "$BIN.new" "$BIN"          # the one that runs keeps its own file until it is restarted
echo
echo "Done. Restart Twisty to use it. To go back: bash jetson-native/setup_fast_weights.sh --undo"
