#!/bin/bash
# Starts the web GUI and a DeepStream pipeline that draws boxes
# and writes annotated frames for the GUI to serve.
set -e
cd ~/embedded-agent-os

# Kill any old instance
pkill -f camera_gui_annotated.py 2>/dev/null || true
pkill -f "gst-launch.*annotated" 2>/dev/null || true

# Start the web server in background
python3 jetson-native/camera_gui_annotated.py &
GUI_PID=$!
echo "GUI PID $GUI_PID"

# Give it a moment
sleep 1

# Pipeline: camera -> infer -> osd (draws boxes) -> jpeg frames
# Uses the existing pgie config from the test1 sample
PGIE=/opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/deepstream-test1/dstest1_pgie_config.txt

echo "Starting annotated pipeline..."
gst-launch-1.0 -e \
  nvarguscamerasrc sensor-id=0 ! \
  'video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1' ! \
  m.sink_0 nvstreammux name=m batch-size=1 width=640 height=480 ! \
  nvinfer config-file-path="$PGIE" ! \
  nvdsosd ! \
  nvvidconv ! \
  'video/x-raw,format=BGRx' ! \
  videoconvert ! \
  jpegenc ! \
  multifilesink location=/tmp/annotated.jpg max-files=1 &

echo "Open http://localhost:8080"
echo "Press Ctrl-C to stop"
wait
