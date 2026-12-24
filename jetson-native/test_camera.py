#!/usr/bin/env python3
"""Quick CSI camera test for Jetson TX1."""
import sys

try:
    import cv2
except ImportError:
    print("cv2 not found. Try: python3 -c 'import cv2; print(cv2.__version__)'")
    print("Or install with: sudo apt-get install python3-opencv")
    sys.exit(1)

print("OpenCV version:", cv2.__version__)

# Try nvarguscamerasrc first (newer L4T), then nvcamerasrc
pipelines = [
    (
        "nvarguscamerasrc sensor-id=0 ! "
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=30/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink"
    ),
    (
        "nvcamerasrc ! "
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=30/1 ! "
        "nvvidconv ! video/x-raw,format=BGRx ! "
        "videoconvert ! video/x-raw,format=BGR ! appsink"
    ),
]

cap = None
for i, gst in enumerate(pipelines):
    print(f"Trying pipeline {i+1}...")
    cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
    if cap.isOpened():
        print("Opened with pipeline", i+1)
        break
    cap.release()
    cap = None

if cap is None or not cap.isOpened():
    print("Could not open camera with GStreamer pipelines.")
    print("Trying /dev/video0 directly...")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Failed to open camera.")
        sys.exit(1)

ret, frame = cap.read()
if ret:
    print("Got frame:", frame.shape)
    cv2.imwrite("/tmp/camera_test.jpg", frame)
    print("Saved /tmp/camera_test.jpg")
else:
    print("Opened camera but failed to read a frame.")

cap.release()
print("Done.")
