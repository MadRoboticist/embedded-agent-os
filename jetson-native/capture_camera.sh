#!/bin/bash
# Capture a few frames from the CSI camera to /tmp using GStreamer.
# Works with the nvarguscamerasrc plugin confirmed on this TX1.
set -e

OUT=/tmp/camera_test.mp4
echo "Capturing 5 seconds from CSI camera to $OUT ..."

gst-launch-1.0 -e \
  nvarguscamerasrc sensor-id=0 num-buffers=150 ! \
  'video/x-raw(memory:NVMM),width=1280,height=720,framerate=30/1' ! \
  nvvidconv ! \
  nvv4l2h264enc ! \
  h264parse ! \
  qtmux ! \
  filesink location="$OUT"

echo "Done. File: $OUT"
ls -lh "$OUT"
