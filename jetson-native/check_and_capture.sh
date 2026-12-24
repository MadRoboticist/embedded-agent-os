#!/bin/bash
# Check DeepStream/TensorRT and capture a short camera clip.
set -e

echo "=== DeepStream ==="
ls -d /opt/nvidia/deepstream/deepstream* 2>/dev/null || echo "no deepstream dir"
ls /opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/ 2>/dev/null || echo "no sample apps"

echo
echo "=== TensorRT packages ==="
dpkg -l | grep -E 'nvinfer|tensorrt' | head -5 || echo "none"

echo
echo "=== Camera devices ==="
ls -l /dev/video* 2>/dev/null || echo "no /dev/video*"

echo
echo "=== Capturing 5s to /tmp/camera_test.mp4 ==="
gst-launch-1.0 -e \
  nvarguscamerasrc sensor-id=0 num-buffers=150 ! \
  'video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1' ! \
  nvvidconv ! \
  nvv4l2h264enc ! \
  h264parse ! \
  qtmux ! \
  filesink location=/tmp/camera_test.mp4

echo
echo "Done."
ls -lh /tmp/camera_test.mp4
