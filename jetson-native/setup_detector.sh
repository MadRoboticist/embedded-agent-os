#!/bin/bash
# Build the on-demand TensorRT YOLOv5n detector (tx1-detect) for the Jetson TX1.
#
# Source model: ultralytics/yolov5 release v6.0, yolov5n.onnx
#   FP32, input "images" [batch, 3, height, width] (run at 1x3x640x640),
#   decoded output "output" [1, 25200, 85], plus 3 raw head outputs.
#   Exported at ONNX opset 14. TensorRT 8.2 targets opset <= 13, so this script
#   rewrites it to opset 13 with onnx_opset_patch.py (stdlib only) and drops the
#   opset-14 "allowzero" Reshape attributes, which are all 0.
#   (The v7.0 yolov5n.onnx is opset 17 with FP16 input/weights, so it is not used.)
#
# The detector is on-demand only: tx1-detect runs as a short-lived process for
# one frame and exits, so nothing stays resident in RAM/GPU.
#
# Usage: bash jetson-native/setup_detector.sh [--rebuild] [--full] [--input 320|640]
#   The engine is built "lean" by default: FP16, a 64 MB workspace, and without the
#   cuDNN, cuBLAS and cuBLASLt tactic sources (TensorRT 7.2 and later), so the detector
#   doesn't load those libraries. --full builds it as before. If the lean build fails,
#   it falls back to the old build. --input 320 builds a smaller input (needs the
#   tx1-detect built from this version, which reads the input size from the engine).
#   An engine that already exists is kept unless --rebuild is given.
set -euo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
DET_DIR="${AGENT_DETECTOR_DIR:-$HOME/ssd-weights/detector}"
SRC_URL="https://github.com/ultralytics/yolov5/releases/download/v6.0/yolov5n.onnx"
SRC="$DET_DIR/yolov5n_v6.onnx"
MODEL="$DET_DIR/yolov5n_op13.onnx"
ENGINE="$DET_DIR/yolov5n.engine"
CPP="$HERE/detector/tx1_detect.cpp"
REBUILD=0
LEAN=1
INPUT="${AGENT_DETECTOR_INPUT:-640}"
while [ $# -gt 0 ]; do
    case "$1" in
        --rebuild) REBUILD=1 ;;
        --full) LEAN=0 ;;
        --lean) LEAN=1 ;;
        --input) shift; INPUT="${1:-640}" ;;
        --input=*) INPUT="${1#--input=}" ;;
        -h|--help) echo "Usage: bash jetson-native/setup_detector.sh [--rebuild] [--full] [--input 320|640]"; exit 0 ;;
        *) echo "Unknown option: $1"; exit 2 ;;
    esac
    shift
done
case "$INPUT" in
    320|640) ;;
    *) echo "--input must be 320 or 640"; exit 2 ;;
esac

export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"
export PATH="/usr/local/cuda/bin:$PATH"

echo "=== 1/7: Checking build tools ==="
CXX=""
if command -v g++-8 >/dev/null 2>&1; then
    CXX="g++-8"
elif command -v g++ >/dev/null 2>&1; then
    CXX="g++"
fi
if [ -z "$CXX" ]; then
    echo "No C++ compiler found. Install it with: sudo apt-get install -y g++"
    exit 1
fi
echo "Compiler: $CXX ($($CXX -dumpfullversion 2>/dev/null || $CXX -dumpversion))"

if command -v nvcc >/dev/null 2>&1; then
    echo "CUDA: $(nvcc --version | grep -i release || echo nvcc found)"
elif [ -f /usr/local/cuda/include/cuda_runtime_api.h ]; then
    echo "CUDA headers found at /usr/local/cuda/include (nvcc not on PATH)"
else
    echo "CUDA not found (need /usr/local/cuda from JetPack 4.6)."
    exit 1
fi

TRT_INC=""
for d in /usr/include/aarch64-linux-gnu /usr/include /usr/local/include; do
    if [ -f "$d/NvInfer.h" ]; then TRT_INC="$d"; break; fi
done
if [ -z "$TRT_INC" ]; then
    echo "TensorRT headers (NvInfer.h) not found. Install libnvinfer-dev."
    exit 1
fi
echo "TensorRT headers: $TRT_INC/NvInfer.h"
if [ -f "$TRT_INC/NvInferVersion.h" ]; then
    grep -h -E "define NV_TENSORRT_(MAJOR|MINOR|PATCH)" "$TRT_INC/NvInferVersion.h" | tr '\n' ' ' || true
    echo ""
fi

TRTEXEC="/usr/src/tensorrt/bin/trtexec"
if [ ! -x "$TRTEXEC" ]; then
    TRTEXEC="$(command -v trtexec || true)"
fi
if [ -z "$TRTEXEC" ] || [ ! -x "$TRTEXEC" ]; then
    echo "trtexec not found at /usr/src/tensorrt/bin/trtexec or in PATH."
    exit 1
fi
echo "trtexec: $TRTEXEC"

CV_PKG=""
if command -v pkg-config >/dev/null 2>&1; then
    if pkg-config --exists opencv4; then
        CV_PKG="opencv4"
    elif pkg-config --exists opencv; then
        CV_PKG="opencv"
    fi
fi
if [ -z "$CV_PKG" ]; then
    echo "OpenCV not found via pkg-config (opencv4 or opencv). Install libopencv-dev."
    exit 1
fi
echo "OpenCV: $CV_PKG $(pkg-config --modversion "$CV_PKG")"

echo ""
echo "=== 2/7: Detector directory ==="
mkdir -p "$DET_DIR"
echo "Target: $DET_DIR"
df -h "$DET_DIR"
AVAIL_MB=$(df -Pm "$DET_DIR" | awk 'NR==2 {print $4}')
if [ "$AVAIL_MB" -lt 300 ]; then
    echo "Need at least 300 MB free at $DET_DIR. Aborting."
    exit 1
fi

echo ""
echo "=== 3/7: Download YOLOv5n ONNX ==="
if [ -f "$SRC" ] && [ "$(stat -c%s "$SRC")" -gt 7000000 ]; then
    echo "Already downloaded: $SRC ($(stat -c%s "$SRC") bytes)"
else
    echo "Downloading $SRC_URL"
    curl -fL --retry 3 --progress-bar -o "$SRC.part" "$SRC_URL"
    mv "$SRC.part" "$SRC"
    echo "Downloaded: $SRC ($(stat -c%s "$SRC") bytes)"
fi

echo ""
echo "=== 4/7: Rewrite ONNX opset 14 -> 13 for TensorRT 8.2 ==="
python3 "$HERE/onnx_opset_patch.py" "$SRC" "$MODEL" 13

echo ""
echo "=== 5/7: Build TensorRT engine ==="
if [ "$REBUILD" -eq 0 ] && [ -s "$ENGINE" ]; then
    echo "Engine already exists: $ENGINE (pass --rebuild to rebuild)"
else
    echo "This can take several minutes on a TX1. trtexec output follows live."
    free -h
    build() {
        local precision="$1" lean="$2"
        local extra=""
        local workspace=256
        if [ "$lean" = "1" ]; then
            extra="--tacticSources=-CUDNN,-CUBLAS,-CUBLAS_LT"
            workspace=64
        fi
        echo "--- trtexec ${precision:-FP32} $extra input ${INPUT}x${INPUT} workspace $workspace ---"
        set +e
        # shellcheck disable=SC2086
        "$TRTEXEC" \
            --onnx="$MODEL" \
            --saveEngine="$ENGINE.tmp" \
            --shapes=images:1x3x${INPUT}x${INPUT} \
            --workspace=$workspace \
            $extra \
            $precision 2>&1
        local rc=$?
        set -e
        if [ "$rc" -eq 0 ] && [ -s "$ENGINE.tmp" ]; then
            mv "$ENGINE.tmp" "$ENGINE"
            echo "lean=$lean input=$INPUT precision=${precision:-FP32} workspace=$workspace tacticSources=${extra:-default}" > "$ENGINE.info"
            echo "Engine built (${precision:-FP32}, $([ "$lean" = "1" ] && echo lean || echo full)): $ENGINE"
            return 0
        fi
        echo "trtexec ${precision:-FP32} $extra failed (exit $rc)."
        rm -f "$ENGINE.tmp"
        return 1
    }
    if [ "$LEAN" = "1" ] && ! "$TRTEXEC" --help 2>&1 | grep -q -- "--tacticSources"; then
        echo "This trtexec has no --tacticSources (needs TensorRT 7.2 or later). Building the full engine instead."
        LEAN=0
    fi
    if [ "$LEAN" = "1" ] && build "--fp16" 1; then
        :
    elif build "--fp16" 0; then
        [ "$LEAN" = "1" ] && echo "Lean build failed; the full FP16 engine was built instead."
    elif build "" 0; then
        echo "FP16 build failed; FP32 engine built instead."
    else
        echo "Engine build failed in both FP16 and FP32."
        exit 1
    fi
    echo "Measure the detector's memory on the robot: it is not measured here."
    ls -lh "$ENGINE"
fi

echo ""
echo "=== 6/7: Compile tx1-detect ==="
CV_CFLAGS="$(pkg-config --cflags "$CV_PKG")"
CV_LIBS="$(pkg-config --libs "$CV_PKG")"
TRT_LIBDIR=""
for d in /usr/lib/aarch64-linux-gnu /usr/lib; do
    if [ -e "$d/libnvinfer.so" ]; then TRT_LIBDIR="-L$d"; break; fi
done
OUT_LOCAL="$HERE/detector/tx1-detect"
echo "$CXX -O2 -std=c++11 $CPP -I$TRT_INC -I/usr/local/cuda/include -o $OUT_LOCAL $TRT_LIBDIR -L/usr/local/cuda/lib64 -lnvinfer -lcudart $CV_CFLAGS $CV_LIBS"
# shellcheck disable=SC2086
"$CXX" -O2 -std=c++11 "$CPP" -I"$TRT_INC" -I/usr/local/cuda/include -o "$OUT_LOCAL" $TRT_LIBDIR -L/usr/local/cuda/lib64 -lnvinfer -lcudart $CV_CFLAGS $CV_LIBS
echo "Compiled: $OUT_LOCAL"
BIN="$OUT_LOCAL"
if [ -w /usr/local/bin ]; then
    if cp "$OUT_LOCAL" /usr/local/bin/tx1-detect; then BIN=/usr/local/bin/tx1-detect; fi
elif command -v sudo >/dev/null 2>&1; then
    echo "Installing to /usr/local/bin (may ask for your sudo password)..."
    if sudo cp "$OUT_LOCAL" /usr/local/bin/tx1-detect; then
        BIN=/usr/local/bin/tx1-detect
    else
        echo "sudo install failed; keeping the local binary."
    fi
fi
if [ "$BIN" = "/usr/local/bin/tx1-detect" ]; then
    echo "Installed: $BIN"
else
    echo "Using local binary: $BIN (could not install to /usr/local/bin)"
fi
chmod +x "$OUT_LOCAL" || true
"$BIN" --version

echo ""
echo "=== 7/7: Self-test on a synthetic JPEG ==="
TEST_JPG="$DET_DIR/selftest.jpg"
python3 - "$TEST_JPG" <<'PY'
import sys
path = sys.argv[1]
ok = False
try:
    import cv2
    import numpy as np
    img = np.full((480, 640, 3), 114, dtype=np.uint8)
    cv2.rectangle(img, (200, 120), (420, 400), (40, 40, 200), -1)
    cv2.circle(img, (120, 360), 60, (200, 180, 40), -1)
    ok = bool(cv2.imwrite(path, img))
except Exception:
    ok = False
if not ok:
    try:
        from PIL import Image, ImageDraw
        im = Image.new("RGB", (640, 480), (114, 114, 114))
        d = ImageDraw.Draw(im)
        d.rectangle([200, 120, 420, 400], fill=(200, 40, 40))
        d.ellipse([60, 300, 180, 420], fill=(40, 180, 200))
        im.save(path, "JPEG", quality=85)
        ok = True
    except Exception:
        ok = False
if not ok:
    raise SystemExit("could not write self-test JPEG (need OpenCV or Pillow)")
print("Wrote", path)
PY
echo "Running: $BIN --engine $ENGINE --image $TEST_JPG"
set +e
RESULT="$("$BIN" --engine "$ENGINE" --image "$TEST_JPG" --conf 0.25 --iou 0.45 --max-det 20)"
RC=$?
set -e
echo "$RESULT"
rm -f "$TEST_JPG"
if [ "$RC" -eq 0 ] && echo "$RESULT" | grep -q '"ok": true'; then
    echo "Self-test passed: tx1-detect returned ok and exited."
else
    echo "Self-test FAILED (exit $RC)."
    exit 1
fi

echo ""
echo "=== DONE: on-demand detector ready ==="
echo "Binary: $BIN"
echo "Engine: $ENGINE"
echo "Restart the agent to pick it up: bash jetson-native/run.sh"
