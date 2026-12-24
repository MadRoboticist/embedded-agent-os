#!/bin/bash
# Download YOLOv5n (COCO, 80 classes) ONNX and build a TensorRT engine for the TX1.
#
# Source model: ultralytics/yolov5 release v6.0, yolov5n.onnx
#   FP32, input "images" [batch, 3, height, width], decoded output [1, 25200, 85].
#   It is exported at ONNX opset 14. TensorRT 8.2 targets opset <= 13, so this
#   script rewrites it to opset 13 with onnx_opset_patch.py (stdlib only) and
#   drops the opset-14 "allowzero" Reshape attributes, which are all 0.
#   (The v7.0 yolov5n.onnx is opset 17 with FP16 input/weights, so it is not used.)
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
VISION_DIR="$HOME/ssd-weights/vision"
SRC_URL="https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5n.onnx"
SRC="$VISION_DIR/yolov5n_v6.onnx"
MODEL="$VISION_DIR/yolov5n_op13.onnx"
ENGINE="$VISION_DIR/detector.engine"
TRTEXEC="/usr/src/tensorrt/bin/trtexec"
if [ ! -x "$TRTEXEC" ]; then
    TRTEXEC="$(command -v trtexec || true)"
fi

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

mkdir -p "$VISION_DIR"
echo "=== 1. Disk space ==="
df -h "$VISION_DIR"
AVAIL_MB=$(df -m "$VISION_DIR" | awk 'NR==2 {print $4}')
if [ "$AVAIL_MB" -lt 300 ]; then
    echo "Need at least 300 MB free at $VISION_DIR. Aborting."
    exit 1
fi

echo "=== 2. Download YOLOv5n ONNX ==="
if [ -f "$SRC" ] && [ "$(stat -c%s "$SRC")" -gt 7000000 ]; then
    echo "Already downloaded: $SRC"
else
    curl -fL --retry 3 --progress-bar -o "$SRC.part" "$SRC_URL"
    mv "$SRC.part" "$SRC"
fi
ls -lh "$SRC"

echo "=== 3. Rewrite ONNX opset 14 -> 13 for TensorRT 8.2 ==="
python3 "$HERE/onnx_opset_patch.py" "$SRC" "$MODEL" 13

if [ -z "$TRTEXEC" ] || [ ! -x "$TRTEXEC" ]; then
    echo "trtexec not found at /usr/src/tensorrt/bin/trtexec. Cannot build engine."
    exit 1
fi

echo "=== 4. Build TensorRT engine (this can take several minutes on a TX1) ==="
echo "Free memory before build:"
free -h

build() {
    local precision="$1"
    local log="$VISION_DIR/trtexec_${precision}.log"
    echo "--- trtexec $precision ---"
    set +e
    "$TRTEXEC" \
        --onnx="$MODEL" \
        --saveEngine="$ENGINE.tmp" \
        --shapes=images:1x3x640x640 \
        --workspace=256 \
        $precision \
        > "$log" 2>&1
    local rc=$?
    set -e
    if [ $rc -eq 0 ] && [ -s "$ENGINE.tmp" ]; then
        mv "$ENGINE.tmp" "$ENGINE"
        echo "Engine built ($precision): $ENGINE"
        tail -n 5 "$log" || true
        return 0
    fi
    echo "trtexec $precision failed (exit $rc). Last lines of $log:"
    tail -n 25 "$log" || true
    rm -f "$ENGINE.tmp"
    return 1
}

if build "--fp16"; then
    :
elif build ""; then
    echo "FP16 build failed; FP32 engine built instead."
else
    echo "Engine build failed in both FP16 and FP32. See logs in $VISION_DIR."
    exit 1
fi

ls -lh "$ENGINE"
echo "=== DONE: detector engine ready at $ENGINE ==="
echo "Restart the agent (bash jetson-native/start_agent.sh) to load it."
