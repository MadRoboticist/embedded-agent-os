#!/usr/bin/env python3
"""
Agent core for TX1.
- Light camera detection (no heavy model)
- Feeds real context to Grok
- Structured so more sensors can be added later
"""
import os
import sys
import time
import json
import subprocess
import threading

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

FRAME = "/tmp/agent_frame.jpg"
CONTEXT_FILE = "/tmp/agent_context.json"

class SensorHub:
    def __init__(self):
        self.context = {"camera": "starting", "detections": []}
        self.lock = threading.Lock()

    def update_camera(self, note, detections=None):
        with self.lock:
            self.context["camera"] = note
            if detections is not None:
                self.context["detections"] = detections
            self.context["time"] = time.time()

    def get_context(self):
        with self.lock:
            return dict(self.context)

    def save(self):
        with open(CONTEXT_FILE, "w") as f:
            json.dump(self.get_context(), f)

hub = SensorHub()

def light_capture():
    """GPU capture at low rate. No inference."""
    cmd = [
        "gst-launch-1.0", "-q",
        "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
        "video/x-raw(memory:NVMM),width=320,height=240,framerate=5/1", "!",
        "nvvidconv", "!", "jpegenc", "!",
        "filesink", "location=" + FRAME
    ]
    while True:
        try:
            subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            hub.update_camera("frame captured", [])
            hub.save()
        except Exception:
            hub.update_camera("capture error")
        time.sleep(1.0)

def ask(text):
    ctx = hub.get_context()
    note = "camera: %s | detections: %s" % (ctx.get("camera"), ctx.get("detections"))
    return robot_chat.ask(text, note)

if __name__ == "__main__":
    threading.Thread(target=light_capture, daemon=True).start()
    print("Agent core running. Context file:", CONTEXT_FILE)
    while True:
        time.sleep(5)
        print(hub.get_context())
