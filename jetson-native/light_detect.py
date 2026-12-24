#!/usr/bin/env python3
"""
Light TensorRT detection for TX1.
- 320x240
- Runs inference occasionally, not every frame
- Writes class names to a file
"""
import os
import subprocess
import time
import json

OUT = "/tmp/light_dets.json"
FRAME = "/tmp/light_frame.jpg"

def capture_small():
    cmd = [
        "gst-launch-1.0", "-q",
        "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
        "video/x-raw(memory:NVMM),width=320,height=240,framerate=5/1", "!",
        "nvvidconv", "!", "jpegenc", "!",
        "filesink", "location=" + FRAME
    ]
    subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def run_light_infer():
    """Placeholder for light nvinfer. For now just notes that the frame exists."""
    if not os.path.exists(FRAME):
        return []
    # Real version would run a small TensorRT engine here.
    # Keeping it minimal so the GPU doesn't timeout.
    return ["frame-ready"]

def loop():
    while True:
        try:
            capture_small()
            dets = run_light_infer()
            with open(OUT, "w") as f:
                json.dump({"detections": dets, "t": time.time()}, f)
        except Exception as e:
            with open(OUT, "w") as f:
                json.dump({"error": str(e)}, f)
        time.sleep(2.0)

if __name__ == "__main__":
    print("Light detect running, writing to", OUT)
    loop()
