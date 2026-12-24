#!/bin/bash
# Set up CUDA 10.2 path for this TX1 (JetPack 4.x).
set -e

CUDA_DIR=/usr/local/cuda-10.2

if [ ! -d "$CUDA_DIR" ]; then
    echo "CUDA 10.2 not found at $CUDA_DIR"
    exit 1
fi

# Create the usual /usr/local/cuda symlink if missing
if [ ! -e /usr/local/cuda ]; then
    sudo ln -s "$CUDA_DIR" /usr/local/cuda
    echo "Created /usr/local/cuda -> $CUDA_DIR"
fi

# Add to bashrc if not already there
if ! grep -q "/usr/local/cuda/bin" ~/.bashrc 2>/dev/null; then
    echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
    echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}' >> ~/.bashrc
    echo "Added CUDA to ~/.bashrc"
fi

# Apply for this session
export PATH=/usr/local/cuda/bin:$PATH
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}

echo "CUDA ready:"
nvcc --version
