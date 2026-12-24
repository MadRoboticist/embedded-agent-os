#!/bin/bash
# Find where CUDA is actually installed on this Jetson.
echo "=== Looking for nvcc ==="
find /usr -name nvcc 2>/dev/null
find /opt -name nvcc 2>/dev/null

echo
echo "=== CUDA directories ==="
ls -ld /usr/local/cuda* 2>/dev/null || echo "no /usr/local/cuda*"
ls -ld /usr/local/cuda/bin 2>/dev/null || true

echo
echo "=== CUDA packages ==="
dpkg -l | grep -i cuda | head -15

echo
echo "=== Common Jetson CUDA paths ==="
ls /usr/local/cuda-10.2/bin/nvcc 2>/dev/null && echo "found /usr/local/cuda-10.2"
ls /usr/local/cuda/bin/nvcc 2>/dev/null && echo "found /usr/local/cuda"
ls /usr/bin/nvcc 2>/dev/null && echo "found /usr/bin/nvcc"
