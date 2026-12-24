#!/bin/bash
# Run deepstream-app with the CSI camera config.
set -e

cd ~/embedded-agent-os
CONFIG=jetson-native/deepstream_csi_config.txt

if [ ! -f "$CONFIG" ]; then
    echo "Config not found: $CONFIG"
    exit 1
fi

echo "Starting deepstream-app with CSI camera (Ctrl-C to stop)..."
sudo deepstream-app -c "$CONFIG"
