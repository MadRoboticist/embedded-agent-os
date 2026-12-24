#!/usr/bin/env python3
"""Inventory what vision / JetPack components are available on this TX1.
Python 3.6 compatible.
"""
import os
import subprocess
import sys

def run(cmd):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT)
        return out.decode("utf-8", errors="replace").strip()
    except Exception as e:
        return "(failed: %s)" % e

print("=== L4T / JetPack ===")
print(run("cat /etc/nv_tegra_release 2>/dev/null || echo 'no nv_tegra_release'"))
print(run("dpkg -l | grep -E 'nvidia-jetpack|nvidia-l4t|nvidia-container' | head -20"))

print("\n=== CUDA ===")
print("nvcc:", run("nvcc --version 2>/dev/null | grep release || echo 'not found'"))
print("CUDA libs:", run("ls /usr/local/cuda/lib64/libcudart* 2>/dev/null | head -3 || echo 'none'"))

print("\n=== Python ===")
print("python3:", sys.version.split()[0])
print("pip packages (cv/tensor):", run("python3 -m pip list 2>/dev/null | grep -iE 'opencv|torch|tensorrt|jetson|cuda' || echo 'none'"))

print("\n=== OpenCV ===")
try:
    import cv2
    print("cv2 version:", cv2.__version__)
    print("cv2 path:", cv2.__file__)
    if hasattr(cv2, "cuda"):
        print("CUDA devices:", cv2.cuda.getCudaEnabledDeviceCount())
    else:
        print("CUDA devices: no cuda module")
    info = cv2.getBuildInformation()
    print("GStreamer:", "yes" if "GStreamer" in info else "no")
except Exception as e:
    print("cv2 import failed:", e)

print("\n=== TensorRT ===")
print(run("dpkg -l | grep -i tensorrt | head -5 || echo 'no tensorrt packages'"))
try:
    import tensorrt
    print("tensorrt python:", tensorrt.__version__)
except Exception:
    print("no tensorrt python module")

print("\n=== DeepStream ===")
print(run("dpkg -l | grep -i deepstream | head -5 || echo 'no deepstream packages'"))
print(run("ls /opt/nvidia/deepstream* 2>/dev/null || echo 'no /opt/nvidia/deepstream'"))

print("\n=== GStreamer plugins ===")
print("nvarguscamerasrc:", run("gst-inspect-1.0 nvarguscamerasrc 2>/dev/null | head -2 || echo 'not found'"))
print("nvcamerasrc:", run("gst-inspect-1.0 nvcamerasrc 2>/dev/null | head -2 || echo 'not found'"))
print("nvvidconv:", run("gst-inspect-1.0 nvvidconv 2>/dev/null | head -2 || echo 'not found'"))

print("\n=== Camera devices ===")
print(run("ls -l /dev/video* 2>/dev/null || echo 'no /dev/video*'"))

print("\n=== Sample models / samples ===")
print(run("ls /usr/src/tensorrt/bin 2>/dev/null | head -10 || echo 'no tensorrt samples'"))
print(run("ls /opt/nvidia/deepstream/deepstream/samples 2>/dev/null | head -5 || echo 'no deepstream samples'"))

print("\nDone.")
