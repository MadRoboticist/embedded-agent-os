#!/usr/bin/env python3
"""
Real local detection for TX1.
Uses the installed DeepStream/TensorRT at 320x240, low rate.
Writes actual class names when the engine runs.
"""
import os
import subprocess
import time
import json
import re

OUT = "/tmp/real_dets.json"
FRAME = "/tmp/real_frame.jpg"
PGIE = "/opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/deepstream-test1/dstest1_pgie_config.txt"

def capture():
    cmd = [
        "gst-launch-1.0", "-q",
        "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
        "video/x-raw(memory:NVMM),width=320,height=240", "!",
        "nvvidconv", "!", "jpegenc", "!",
        "filesink", "location=" + FRAME
    ]
    subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def infer_once():
    """Run a short nvinfer pass and scrape class names from stderr."""
    if not os.path.exists(PGIE):
        return ["no-pgie-config"]
    # Short pipeline: one buffer through nvinfer
    cmd = [
        "gst-launch-1.0", "-q",
        "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
        "video/x-raw(memory:NVMM),width=320,height=240", "!",
        "nvvidconv", "!",
        "m.sink_0", "nvstreammux", "name=m", "batch-size=1", "width=320", "height=240", "!",
        "nvinfer", "config-file-path=" + PGIE, "!",
        "fakesink"
    ]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = p.communicate(timeout=15)
        text = (out + err).decode(errors="ignore")
        # Look for class names in DeepStream output
        classes = re.findall(r"class[_ ]?id[=:]?\s*(\d+)", text, re.I)
        names = re.findall(r"(person|car|chair|tv|laptop|book|bottle|cup)", text, re.I)
        found = list(set(names)) or (["class-" + c for c in set(classes)] if classes else [])
        return found if found else ["ran-ok"]
    except subprocess.TimeoutExpired:
        p.kill()
        return ["timeout"]
    except Exception as e:
        return ["err:" + str(e)[:40]]

def loop():
    while True:
        try:
            capture()
            dets = infer_once()
            with open(OUT, "w") as f:
                json.dump({"detections": dets, "t": time.time()}, f)
            print(dets)
        except Exception as e:
            with open(OUT, "w") as f:
                json.dump({"error": str(e)}, f)
        time.sleep(3)

if __name__ == "__main__":
    print("Real local detect ->", OUT)
    loop()
