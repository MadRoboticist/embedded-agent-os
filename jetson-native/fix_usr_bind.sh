#!/bin/bash
# Make the SSD /usr bind mount permanent and set CUDA path.
set -e

SSD_USR=/media/ubuntu/jetson-ssd/usr

if [ ! -d "$SSD_USR" ]; then
    echo "SSD /usr not found at $SSD_USR"
    exit 1
fi

# Add fstab entry if missing
if ! grep -q "jetson-ssd/usr" /etc/fstab 2>/dev/null; then
    echo "$SSD_USR /usr none bind 0 0" | sudo tee -a /etc/fstab
    echo "Added bind mount to /etc/fstab"
else
    echo "fstab entry already present"
fi

# Ensure bind is active now
if ! mount | grep -q ' /usr '; then
    sudo mount --bind "$SSD_USR" /usr
    echo "Bound $SSD_USR -> /usr"
fi

# Set CUDA path
if [ -d /usr/local/cuda-10.2/bin ]; then
    if ! grep -q "/usr/local/cuda" ~/.bashrc 2>/dev/null; then
        echo 'export PATH=/usr/local/cuda-10.2/bin:$PATH' >> ~/.bashrc
        echo 'export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}' >> ~/.bashrc
        echo "Added CUDA to ~/.bashrc"
    fi
    export PATH=/usr/local/cuda-10.2/bin:$PATH
    export LD_LIBRARY_PATH=/usr/local/cuda-10.2/lib64:${LD_LIBRARY_PATH:-}
    # Create symlink if missing
    if [ ! -e /usr/local/cuda ]; then
        sudo ln -s /usr/local/cuda-10.2 /usr/local/cuda
    fi
    echo "CUDA ready:"
    nvcc --version
else
    echo "cuda-10.2 not visible under /usr/local after bind"
fi
