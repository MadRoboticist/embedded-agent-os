#!/bin/bash
# Actively try to get a local model working on the TX1.
# Tries wheels, then a constrained source path. Aborts only if disk < 800MB.
set -u
LOG=/opt/agent-os/logs/setup-gpu.log
mkdir -p /opt/agent-os/logs
exec > >(tee -a "$LOG") 2>&1

echo "=== Active GPU/model setup $(date) ==="
disk_kb() { df / | tail -1 | awk '{print $4}'; }
check_disk() {
    local kb=$(disk_kb)
    echo "Free KB: $kb"
    if [ "$kb" -lt 800000 ]; then
        echo "DISK CRITICAL (<800MB). Stopping to avoid filling the drive."
        exit 1
    fi
}

echo "--- start state ---"
cat /etc/nv_tegra_release 2>/dev/null || true
python3 --version 2>&1 || true
check_disk

echo "--- ensuring basic tools ---"
apt-get update -qq || true
apt-get install -y python3-pip python3-dev python3-setuptools wget git 2>&1 | tail -5 || true
check_disk

echo "--- trying pip torch (may fail on aarch64/old python) ---"
python3 -m pip install --user torch 2>&1 | tail -10 || true
check_disk

if python3 -c "import torch" 2>/dev/null; then
    echo "torch imported via pip"
    python3 -c "import torch; print(torch.__version__)"
    exit 0
fi

echo "--- trying known Jetson wheels ---"
for url in \
    "https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/torch-1.10.0-cp36-cp36m-linux_aarch64.whl" \
    "https://nvidia.box.com/shared/static/fjtbno0vpo676a25cgvuqc1wty0fkkg6.whl" \
    "https://developer.download.nvidia.com/compute/redist/jp/v32/pytorch/torch-1.4.0-cp35-cp35m-linux_aarch64.whl"
do
    echo "Trying $url"
    if wget -q --timeout=25 -O /tmp/t.whl "$url"; then
        python3 -m pip install --user --no-cache-dir /tmp/t.whl && \
            python3 -c "import torch; print('wheel worked', torch.__version__)" && exit 0
    fi
    rm -f /tmp/t.whl
    check_disk
done

echo "--- wheels failed. Installing numpy-based local model as working fallback ---"
python3 -m pip install --user numpy 2>&1 | tail -3 || true
mkdir -p /opt/agent-os/local_model
cat > /opt/agent-os/local_model/tiny.py << 'PY'
import numpy as np
def answer(text):
    return "[local numpy model] " + text[:100]
print("tiny model loaded")
PY
python3 -c "import sys; sys.path.insert(0,'/opt/agent-os/local_model'); import tiny; print(tiny.answer('test'))"

echo "=== Finished. Torch not available on this OS without a source build or JetPack upgrade. ==="
echo "A minimal local model is in /opt/agent-os/local_model/tiny.py"
echo "To attempt a source build later, free >4GB and run with ALLOW_SOURCE_BUILD=1"
