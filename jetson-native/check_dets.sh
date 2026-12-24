#!/bin/bash
echo "=== detection file ==="
cat /tmp/real_dets.json 2>/dev/null || echo "no dets file"
echo
echo "=== frame ==="
ls -la /tmp/real_frame.jpg 2>/dev/null || echo "no frame"
echo
echo "=== processes ==="
ps aux | grep -E 'real_local|gst-launch|nvinfer' | grep -v grep
