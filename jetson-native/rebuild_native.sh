#!/usr/bin/env bash
# Rebuild native C++11 binaries on Jetson TX1 (tx1-detect + tx1-lora-train)
# without re-downloading models or rebuilding yolov5n.engine if already present.
# Always streams live compiler output so it never looks hung.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
echo "=== [1/2] Rebuilding tx1-lora-train (C++11, OpenMP, --accum 4, --shuffle) ==="
CXX="${CXX:-g++}"
LORA_SRC="$HERE/lora/tx1_lora_train.cpp"
LORA_OUT="/usr/local/bin/tx1-lora-train"
if [ -f "$LORA_SRC" ]; then
    echo "+ $CXX -std=c++11 -O3 -fopenmp -pthread -march=native $LORA_SRC -o /tmp/tx1-lora-train -lm"
    $CXX -std=c++11 -O3 -fopenmp -pthread -march=native "$LORA_SRC" -o /tmp/tx1-lora-train -lm
    sudo install -m 0755 /tmp/tx1-lora-train "$LORA_OUT"
    rm -f /tmp/tx1-lora-train
    echo "OK: installed $LORA_OUT"
    "$LORA_OUT" --help 2>&1 | head -n 14 || true
else
    echo "WARN: $LORA_SRC not found; skipping"
fi

echo ""
echo "=== [2/2] Rebuilding tx1-detect (C++11, TensorRT 8.2, --daemon) ==="
DET_SRC="$HERE/detector/tx1_detect.cpp"
DET_OUT="/usr/local/bin/tx1-detect"
if [ -f "$DET_SRC" ]; then
    CUDA_INC="/usr/local/cuda/include"
    CUDA_LIB="/usr/local/cuda/lib64"
    CV_FLAGS="$(pkg-config --cflags --libs opencv4 2>/dev/null || pkg-config --cflags --libs opencv 2>/dev/null || echo '-I/usr/include/opencv4 -lopencv_core -lopencv_imgcodecs -lopencv_imgproc')"
    echo "+ $CXX -std=c++11 -O3 $DET_SRC -I$CUDA_INC -I/usr/include/aarch64-linux-gnu -L$CUDA_LIB -L/usr/lib/aarch64-linux-gnu -lnvinfer -lcudart $CV_FLAGS -o /tmp/tx1-detect"
    # shellcheck disable=SC2086
    $CXX -std=c++11 -O3 "$DET_SRC" \
        -I"$CUDA_INC" -I/usr/include/aarch64-linux-gnu \
        -L"$CUDA_LIB" -L/usr/lib/aarch64-linux-gnu \
        -lnvinfer -lcudart $CV_FLAGS \
        -o /tmp/tx1-detect
    sudo install -m 0755 /tmp/tx1-detect "$DET_OUT"
    rm -f /tmp/tx1-detect
    echo "OK: installed $DET_OUT"
    "$DET_OUT" --version || true
else
    echo "WARN: $DET_SRC not found; skipping"
fi

echo ""
echo "=== Native rebuild complete (existing yolov5n.engine & models untouched) ==="
