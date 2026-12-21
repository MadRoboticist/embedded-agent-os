#!/bin/bash
# Root-privileged GPU / PyTorch setup for Jetson (especially TX1).
# Detects L4T/JetPack and attempts the correct install path for torch + CUDA.
# Logs everything. Safe to re-run.
set -e
LOG="/opt/agent-os/logs/setup-gpu.log"
mkdir -p /opt/agent-os/logs
exec > >(tee -a "$LOG") 2>&1

echo "=== GPU / PyTorch setup $(date) ==="
echo "Running as: $(whoami)"

# Must be root for apt and system packages
if [ "$(id -u)" -ne 0 ]; then
    echo "Re-running with sudo..."
    exec sudo bash "$0" "$@"
fi

echo "--- Platform detection ---"
if [ -f /etc/nv_tegra_release ]; then
    echo "L4T: $(cat /etc/nv_tegra_release)"
else
    echo "No /etc/nv_tegra_release (not a Jetson or unusual image)"
fi
uname -a
python3 --version || true

echo "--- CUDA check ---"
if command -v nvcc >/dev/null; then
    nvcc --version || true
else
    echo "nvcc not found"
    ls -d /usr/local/cuda* 2>/dev/null || echo "No /usr/local/cuda*"
fi

echo "--- Current torch ---"
python3 -c "import torch; print(torch.__version__); print('cuda:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no gpu')" 2>/dev/null || echo "torch not importable"

echo "--- Installing build/runtime deps ---"
apt-get update
apt-get install -y python3-pip python3-dev libopenblas-dev libjpeg-dev zlib1g-dev \
    build-essential cmake git wget || true

# Try to ensure CUDA toolkit pieces are present (Jetson-specific packages)
if apt-cache search nvidia-cuda-dev >/dev/null 2>&1; then
    apt-get install -y nvidia-cuda-dev || true
fi

echo "--- Attempting PyTorch install for Jetson ---"
# Prefer NVIDIA prebuilt wheels when they exist for this L4T.
# TX1 (JetPack 3.x / L4T R28) has no official modern wheel; we try common sources
# and fall back to a clear message + Grok-assisted path.

PIP="python3 -m pip"
$PIP install --upgrade pip setuptools wheel || true

# Detect approximate JetPack era
L4T=$(grep -o 'R[0-9]*' /etc/nv_tegra_release 2>/dev/null | head -1 || echo "unknown")
echo "Detected L4T major: $L4T"

install_wheel() {
    local url="$1"
    local name=$(basename "$url")
    echo "Trying wheel: $url"
    if wget -q --timeout=30 -O "/tmp/$name" "$url"; then
        $PIP install --no-cache-dir "/tmp/$name" && return 0
    fi
    return 1
}

SUCCESS=0
# Known NVIDIA redistributable patterns (newer JetPacks). TX1 may not match.
if [ "$L4T" = "R32" ] || [ "$L4T" = "R35" ] || [ "$L4T" = "R36" ]; then
    # Example recent wheels — agent can also query Grok for the exact current URL
    install_wheel "https://developer.download.nvidia.com/compute/redist/jp/v50/pytorch/torch-1.12.0a0+2c916ef.nv22.3-cp38-cp38-linux_aarch64.whl" && SUCCESS=1 || true
fi

if [ $SUCCESS -eq 0 ]; then
    echo "No prebuilt wheel succeeded for this platform."
    echo "On Jetson TX1 (JetPack 3.x) the usual path is to build PyTorch from source"
    echo "or use an older wheel built for L4T R28. Memory is tight (4 GB) — swap is recommended."
    echo "Creating 2G swap if none exists..."
    if ! swapon --show | grep -q .; then
        fallocate -l 2G /swapfile || dd if=/dev/zero of=/swapfile bs=1M count=2048
        chmod 600 /swapfile
        mkswap /swapfile
        swapon /swapfile
        echo "/swapfile none swap sw 0 0" >> /etc/fstab || true
        echo "Swap enabled."
    fi
    echo ""
    echo "To finish GPU support you can:"
    echo "  1. Ask the agent: 'setupgpu' (it will log and can query Grok for the exact commands)"
    echo "  2. Or manually follow the Jetson Zoo / dusty-nv instructions for your L4T version."
fi

echo "--- Final torch check ---"
python3 -c "import torch; print('torch', torch.__version__); print('cuda available:', torch.cuda.is_available())" 2>/dev/null || echo "torch still not usable"

echo "=== Setup finished. Log: $LOG ==="
