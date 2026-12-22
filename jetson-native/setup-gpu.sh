#!/bin/bash
# Attempt to get a local model working on Jetson TX1.
# Tries safe paths first. Monitors disk. Does not start a full source build
# unless explicitly told and there is space.
set -u
LOG=/opt/agent-os/logs/setup-gpu.log
mkdir -p /opt/agent-os/logs
exec > >(tee -a "$LOG") 2>&1

echo "=== GPU setup attempt $(date) ==="

disk_kb() { df / | tail -1 | awk '{print $4}'; }

echo "--- current state ---"
cat /etc/nv_tegra_release 2>/dev/null || echo "no tegra release"
python3 --version 2>&1 || true
nvcc --version 2>/dev/null || echo "nvcc missing"
python3 -c "import torch; print('torch', torch.__version__)" 2>&1 || echo "torch missing"
echo "Free KB: $(disk_kb)"

# Path 1: try a known old NVIDIA wheel for JetPack 4 / Python 3.6 (may not match)
echo "--- trying known wheels (no compile) ---"
if [ "$(disk_kb)" -gt 500000 ]; then
    python3 -m pip install --upgrade pip 2>&1 | tail -3 || true
    # These are examples; most will 404 on TX1/16.04. That's fine.
    for url in \
        "https://developer.download.nvidia.com/compute/redist/jp/v46/pytorch/torch-1.10.0-cp36-cp36m-linux_aarch64.whl" \
        "https://nvidia.box.com/shared/static/fjtbno0vpo676a25cgvuqc1wty0fkkg6.whl"
    do
        echo "Trying $url"
        if wget -q --timeout=20 -O /tmp/torch.whl "$url"; then
            python3 -m pip install --no-cache-dir /tmp/torch.whl && echo "wheel installed" && break
        else
            echo "not available"
        fi
        rm -f /tmp/torch.whl
        [ "$(disk_kb)" -lt 300000 ] && echo "disk getting low, stopping wheel tries" && break
    done
else
    echo "under 500MB free, skipping wheel downloads"
fi

# Path 2: pure-Python tiny model (always works, no torch, no disk fill)
echo "--- installing minimal pure-python local model ---"
python3 -m pip install --user numpy 2>&1 | tail -2 || true
mkdir -p /opt/agent-os/local_model
cat > /opt/agent-os/local_model/tiny.py << 'EOF'
# Minimal local responder. No torch. Just enough to answer.
import random
RESPONSES = [
    "Local model active (no GPU yet).",
    "I can respond without PyTorch.",
    "Hardware detect complete. GPU path still pending.",
]
def answer(text):
    t = text.lower()
    if "status" in t or "hello" in t or "hi" in t:
        return "Local tiny model here. Torch/GPU not loaded."
    if "goal" in t:
        return "Goal noted by local model."
    return random.choice(RESPONSES) + " You said: " + text[:80]
EOF
echo "pure-python model written"

echo "--- final check ---"
python3 -c "import torch; print('torch ok', torch.__version__)" 2>&1 || echo "torch still missing (expected on this OS)"
python3 -c "import sys; sys.path.insert(0,'/opt/agent-os/local_model'); import tiny; print(tiny.answer('hello'))" 2>&1 || true
echo "Free KB after: $(disk_kb)"
echo "=== done. Local pure-python model is available. Torch requires OS upgrade or source build. ==="
