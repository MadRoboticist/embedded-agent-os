#!/bin/bash
# List DeepStream samples and models available on this Jetson.
set -e

DS_ROOT=/opt/nvidia/deepstream/deepstream-6.0
if [ ! -d "$DS_ROOT" ]; then
    DS_ROOT=$(ls -d /opt/nvidia/deepstream/deepstream* 2>/dev/null | head -1)
fi

if [ -z "$DS_ROOT" ] || [ ! -d "$DS_ROOT" ]; then
    echo "DeepStream not found under /opt/nvidia/deepstream"
    exit 1
fi

echo "DeepStream root: $DS_ROOT"
echo
echo "=== Sample apps ==="
ls -1 "$DS_ROOT/sources/apps/sample_apps/" 2>/dev/null || echo "(none)"
echo
echo "=== Models ==="
ls -1 "$DS_ROOT/samples/models/" 2>/dev/null || echo "(none)"
echo
echo "=== Streams ==="
ls -1 "$DS_ROOT/samples/streams/" 2>/dev/null | head -10 || echo "(none)"
