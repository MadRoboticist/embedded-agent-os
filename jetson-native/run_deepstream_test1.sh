#!/bin/bash
# Build and run the simplest DeepStream sample (deepstream-test1) if possible.
set -e

DS=$(ls -d /opt/nvidia/deepstream/deepstream-6.0 2>/dev/null || ls -d /opt/nvidia/deepstream/deepstream* | head -1)
if [ -z "$DS" ]; then
    echo "DeepStream not found"
    exit 1
fi

TEST1="$DS/sources/apps/sample_apps/deepstream-test1"
if [ ! -d "$TEST1" ]; then
    echo "deepstream-test1 not found at $TEST1"
    echo "Available samples:"
    ls "$DS/sources/apps/sample_apps/"
    exit 1
fi

cd "$TEST1"
if [ ! -f deepstream-test1-app ]; then
    echo "Building deepstream-test1..."
    make
fi

echo "Running deepstream-test1 (Ctrl-C to stop)..."
# Default config is usually dstest1_config.yml or similar
CONFIG=$(ls *.txt *.yml 2>/dev/null | head -1)
if [ -n "$CONFIG" ]; then
    ./deepstream-test1-app "$CONFIG"
else
    ./deepstream-test1-app
fi
