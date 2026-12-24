#!/bin/bash
# Add CUDA to PATH and LD_LIBRARY_PATH for this session and persist it.
set -e

CUDA_BIN=/usr/local/cuda/bin
CUDA_LIB=/usr/local/cuda/lib64

if [ -d "$CUDA_BIN" ]; then
    if ! grep -q "/usr/local/cuda/bin" ~/.bashrc 2>/dev/null; then
        echo "export PATH=/usr/local/cuda/bin:\$PATH" >> ~/.bashrc
        echo "export LD_LIBRARY_PATH=/usr/local/cuda/lib64:\${LD_LIBRARY_PATH:-}" >> ~/.bashrc
        echo "Added CUDA to ~/.bashrc"
    else
        echo "CUDA already in ~/.bashrc"
    fi
    export PATH=/usr/local/cuda/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
    echo "CUDA path set for this session"
    nvcc --version || echo "nvcc still not found"
else
    echo "CUDA bin directory not found at $CUDA_BIN"
fi
