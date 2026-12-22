#!/bin/bash
# Safe GPU/PyTorch detection for Jetson TX1.
# NEVER builds from source. NEVER fills the disk.
# Only reports what is present and what options exist.
set -u
LOG=/opt/agent-os/logs/setup-gpu.log
mkdir -p /opt/agent-os/logs
exec > >(tee -a "$LOG") 2>&1

echo "=== GPU detect $(date) ==="
echo "--- board ---"
cat /etc/nv_tegra_release 2>/dev/null || echo "no nv_tegra_release"
uname -a
cat /etc/os-release | head -4

echo "--- python ---"
python3 --version 2>&1 || true

echo "--- cuda ---"
nvcc --version 2>/dev/null || echo "nvcc not found"
ls -d /usr/local/cuda* 2>/dev/null || echo "no cuda dir"

echo "--- torch ---"
python3 -c "import torch; print(torch.__version__); print('cuda', torch.cuda.is_available())" 2>&1 || echo "torch not importable"

echo "--- disk ---"
df -h / | tail -1
AVAIL=$(df / | tail -1 | awk '{print $4}')
echo "Available KB: $AVAIL"

# Refuse anything that writes a lot if under 2GB free
if [ "${AVAIL:-0}" -lt 2000000 ]; then
    echo "DISK LOW (<2GB free). Will not install or build anything."
    echo "Free space first, then re-run."
    exit 0
fi

echo "=== Detection only. No packages installed. No source build. ==="
echo "Options for local model:"
echo "  1. Flash to JetPack 4.6 (Ubuntu 18.04) and use official PyTorch 1.10 wheel (Python 3.6)."
echo "  2. Stay on 16.04 and use a pure-Python/numpy tiny model (no GPU, no torch)."
echo "  3. Do nothing and keep using Grok fallback."
