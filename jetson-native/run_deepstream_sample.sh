#!/bin/bash
# Try to run a simple DeepStream sample if the binary exists.
# Falls back to listing what is available.
set -e

DS_ROOT=/opt/nvidia/deepstream/deepstream-6.0
if [ ! -d "$DS_ROOT" ]; then
    DS_ROOT=$(ls -d /opt/nvidia/deepstream/deepstream* 2>/dev/null | head -1)
fi

if [ -z "$DS_ROOT" ]; then
    echo "DeepStream not found"
    exit 1
fi

# Look for a ready-to-run sample binary
SAMPLE_BIN=$(find "$DS_ROOT" -name "deepstream-app" -o -name "deepstream-test1-app" 2>/dev/null | head -1)

if [ -n "$SAMPLE_BIN" ]; then
    echo "Found sample: $SAMPLE_BIN"
    echo "Running with default config (Ctrl-C to stop)..."
    # Most samples expect a config file; try the common location
    CONFIG=$(find "$DS_ROOT" -name "source30_1080p_dec_infer-resnet_tiled_display_int8.txt" 2>/dev/null | head -1)
    if [ -n "$CONFIG" ]; then
        echo "Using config: $CONFIG"
        "$SAMPLE_BIN" -c "$CONFIG"
    else
        echo "No standard config found. Listing sample apps:"
        ls -1 "$DS_ROOT/sources/apps/sample_apps/" 2>/dev/null || true
    fi
else
    echo "No pre-built deepstream-app binary found."
    echo "Sample apps directory:"
    ls -1 "$DS_ROOT/sources/apps/sample_apps/" 2>/dev/null || echo "(none)"
    echo
    echo "You may need to build a sample. See:"
    echo "  cd $DS_ROOT/sources/apps/sample_apps/deepstream-test1 && make"
fi
