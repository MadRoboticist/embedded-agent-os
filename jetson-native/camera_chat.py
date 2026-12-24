#!/usr/bin/env python3
"""
Continuous camera + chat.
Shows a simple status line and lets you type messages.
Camera context is a stub for now (replace with real detections later).
"""
import os
import sys
import time
import subprocess

# reuse the robot chat client
sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

def get_camera_note():
    # stub: later pull from DeepStream or OpenCV
    return "live camera active, objects may be present"

def main():
    print("Camera + chat (type 'quit' to exit)")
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
        cam = get_camera_note()
        reply = robot_chat.ask(line, cam)
        print("agent>", reply)
        print()

if __name__ == "__main__":
    main()
