#!/bin/bash
# Find where CUDA is actually installed on this Jetson.
echo "=== dpkg files for cuda-nvcc ==="
dpkg -L cuda-nvcc-10-2 2>/dev/null | grep -E 'nvcc$|/bin/' | head -20

echo
echo "=== find nvcc anywhere ==="
find /usr /opt /home -name nvcc -type f 2>/dev/null

echo
echo "=== /usr/local contents ==="
ls -ld /usr/local/cuda* 2>/dev/null || echo "no cuda* under /usr/local"
ls /usr/local/cuda-10.2/bin/ 2>/dev/null | head -10 || true

echo
echo "=== which / type ==="
which nvcc 2>/dev/null || echo "nvcc not in PATH"
type nvcc 2>/dev/null || true
