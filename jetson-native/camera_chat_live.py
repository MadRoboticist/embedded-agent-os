#!/usr/bin/env python3
"""
Camera + chat that actually captures a frame from the CSI camera
and includes a simple description in the Grok request.
"""
import os
import sys
import time
import subprocess
import tempfile

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

def capture_frame(path="/tmp/frame.jpg"):
    """Capture one frame from the CSI camera using GStreamer."""
    cmd = [
        "gst-launch-1.0", "-e",
        "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=30/1", "!",
        "nvvidconv", "!",
        "jpegenc", "!",
        "filesink", "location=" + path
    ]
    try:
        subprocess.check_call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return path if os.path.exists(path) else None
    except Exception:
        return None

def describe_frame(path):
    """Stub description. Later replace with real detection or vision model."""
    if not path or not os.path.exists(path):
        return "no frame"
    size = os.path.getsize(path)
    return "captured frame (%d bytes)" % size

def main():
    print("Live camera + chat (type 'quit' to exit)")
    print("Robot ID:", robot_chat.ROBOT_ID)
    print("-" * 40)
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line or line.lower() in ("quit", "exit"):
            break
        frame = capture_frame()
        cam = describe_frame(frame)
        reply = robot_chat.ask(line, cam)
        print("agent>", reply)
        print()

if __name__ == "__main__":
    main()
