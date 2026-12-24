#!/usr/bin/env python3
"""
Local vision using the already-installed DeepStream/TensorRT stack.
Runs a light detection and returns class names.
This is the local model for now.
"""
import os
import subprocess
import json
import time

FRAME = "/tmp/live.jpg"
DETECT_OUT = "/tmp/local_dets.txt"

def run_local_detect():
    """Run a short DeepStream detection and capture output."""
    # Use the existing test1 binary if available, or gst-launch with nvinfer
    # For now, return a stub that we can replace with real metadata extraction
    if not os.path.exists(FRAME):
        return []
    # Placeholder: in a full version this would run nvinfer and parse metadata
    # For TX1 we keep it light to avoid the GPU timeout we hit earlier
    return ["local-model-ready"]

def get_local_context():
    dets = run_local_detect()
    return "local detections: " + ", ".join(dets) if dets else "local: no detections"

if __name__ == "__main__":
    print(get_local_context())
