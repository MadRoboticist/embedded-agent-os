#!/usr/bin/env bash
# Build llama.cpp b5488 (with libmtmd / --mmproj vision support) for Jetson TX1
# (Tegra X1 Maxwell sm_53, JetPack 4.6.6, CUDA 10.2, Ubuntu 18.04 aarch64)
# and download official ggml-org SmolVLM-500M-Instruct GGUF + mmproj.
#
# Usage: bash jetson-native/setup_vlm.sh
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LLAMA_TAG="b5488"
CMAKE_VER="3.28.6"
SSD_ROOT=""
if mountpoint -q /mnt/ssd 2>/dev/null; then
    SSD_ROOT="/mnt/ssd"
    sudo mkdir -p "$SSD_ROOT/build" "$SSD_ROOT/opt"
    sudo chown -R "$USER:$USER" "$SSD_ROOT/build" "$SSD_ROOT/opt"
    BUILD_DIR="${LLAMA_BUILD_DIR:-$SSD_ROOT/build/llama-vlm-${LLAMA_TAG}}"
    CMAKE_DIR="$SSD_ROOT/opt/cmake-${CMAKE_VER}"
else
    BUILD_DIR="${LLAMA_BUILD_DIR:-$HOME/llama-vlm-${LLAMA_TAG}}"
    CMAKE_DIR="/opt/cmake-${CMAKE_VER}"
fi

export PATH="/usr/local/cuda/bin:${CMAKE_DIR}/bin:/opt/cmake-${CMAKE_VER}/bin:/usr/local/bin:${PATH}"
export LD_LIBRARY_PATH="/usr/local/lib:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}"

MODELS_DIR="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/models"

SMOL_MODEL_NAME="SmolVLM-500M-Instruct-Q8_0.gguf"
SMOL_MODEL_URL="https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/${SMOL_MODEL_NAME}"
SMOL_MMPROJ_NAME="mmproj-SmolVLM-500M-Instruct-f16.gguf"
SMOL_MMPROJ_URL="https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/${SMOL_MMPROJ_NAME}"
CMAKE_URL="https://github.com/Kitware/CMake/releases/download/v${CMAKE_VER}/cmake-${CMAKE_VER}-linux-aarch64.tar.gz"

echo "============================================================"
echo " TX1 VLM Setup: llama.cpp ${LLAMA_TAG} (CUDA 10.2 sm_53) + SmolVLM-500M"
echo "============================================================"

# 1. Disk space & swap checks
mkdir -p "$(dirname "$BUILD_DIR")" "$MODELS_DIR"
AVAIL_MB="$(df -Pm "$(dirname "$BUILD_DIR")" | awk 'NR==2 {print $4}')"
echo "Build dir: $BUILD_DIR (${AVAIL_MB} MB free)"
echo "Models dir: $MODELS_DIR ($(df -Pm "$MODELS_DIR" | awk 'NR==2 {print $4}') MB free)"
if [ "${AVAIL_MB:-0}" -lt 1500 ]; then
    echo "ERROR: Need at least 1500 MB free (3000 MB recommended) to build llama.cpp and download SmolVLM."
    exit 1
elif [ "${AVAIL_MB:-0}" -lt 3000 ]; then
    echo "WARNING: Less than 3000 MB free (${AVAIL_MB} MB). Build + models need ~2.5-3 GB."
fi

SWAP_MB="$(free -m | awk '/^Swap:/ {print $2}')"
echo "Active swap: ${SWAP_MB:-0} MB"
if [ "${SWAP_MB:-0}" -lt 4096 ]; then
    echo "WARNING: Swap is below 4 GB (${SWAP_MB:-0} MB). Linking llama-server on 4 GB RAM may OOM."
    echo "         Consider running: bash jetson-native/setup_ssd_swap.sh"
fi

if ! command -v nvcc >/dev/null 2>&1; then
    echo "ERROR: nvcc not found in PATH (/usr/local/cuda/bin). Is CUDA 10.2 installed?"
    exit 1
fi
nvcc --version | tail -n 2

# 2. Ensure gcc-8, g++-8, git, curl, build-essential
NEED_APT=()
for pkg_cmd in "gcc-8:gcc-8" "g++-8:g++-8" "git:git" "curl:curl" "make:build-essential"; do
    cmd="${pkg_cmd%%:*}"
    pkg="${pkg_cmd##*:}"
    if ! command -v "$cmd" >/dev/null 2>&1; then
        NEED_APT+=("$pkg")
    fi
done
if [ "${#NEED_APT[@]}" -gt 0 ]; then
    echo ""
    echo "=== Installing build dependencies: ${NEED_APT[*]} ==="
    sudo apt-get update
    sudo apt-get install -y "${NEED_APT[@]}" libcurl4-openssl-dev
fi
gcc-8 --version | head -n 1

# 3. Ensure cmake >= 3.18 (Ubuntu 18.04 apt ships 3.10)
cmake_ok() {
    local bin="$1"
    [ -x "$bin" ] || return 1
    local ver
    ver="$("$bin" --version | awk 'NR==1 {print $3}')"
    python3 - "$ver" <<'PY'
import sys
parts = [int(x) for x in sys.argv[1].split(".")[:2]]
sys.exit(0 if tuple(parts) >= (3, 18) else 1)
PY
}

CMAKE_BIN="$(command -v cmake || true)"
if [ -z "$CMAKE_BIN" ] || ! cmake_ok "$CMAKE_BIN"; then
    if cmake_ok "${CMAKE_DIR}/bin/cmake"; then
        CMAKE_BIN="${CMAKE_DIR}/bin/cmake"
    elif cmake_ok "/opt/cmake-${CMAKE_VER}/bin/cmake"; then
        CMAKE_BIN="/opt/cmake-${CMAKE_VER}/bin/cmake"
    else
        echo ""
        echo "=== Installing prebuilt CMake ${CMAKE_VER} (aarch64) into ${CMAKE_DIR} ==="
        TMP_TGZ="$(dirname "$BUILD_DIR")/cmake-${CMAKE_VER}-linux-aarch64.tar.gz"
        curl -fL --retry 3 -o "$TMP_TGZ" "$CMAKE_URL"
        mkdir -p "${CMAKE_DIR}" 2>/dev/null || sudo mkdir -p "${CMAKE_DIR}"
        tar -xzf "$TMP_TGZ" --strip-components=1 -C "${CMAKE_DIR}" 2>/dev/null || sudo tar -xzf "$TMP_TGZ" --strip-components=1 -C "${CMAKE_DIR}"
        rm -f "$TMP_TGZ"
        CMAKE_BIN="${CMAKE_DIR}/bin/cmake"
        sudo ln -sf "$CMAKE_BIN" /usr/local/bin/cmake
    fi
fi
echo "Using CMake: $("$CMAKE_BIN" --version | head -n 1)"

# 4. Create minimal CUDA 10.2 bfloat16 stub headers if missing
if [ ! -f /usr/local/cuda/include/cuda_bf16.h ]; then
    echo ""
    echo "=== Installing CUDA 10.2 cuda_bf16.h / cuda_bf16.hpp stubs ==="
    sudo tee /usr/local/cuda/include/cuda_bf16.h >/dev/null <<'EOF'
#ifndef CUDA_BF16_H
#define CUDA_BF16_H

#include <cuda_fp16.h>

// Stub for CUDA 10.2 (nvcc < 11.0): map nv_bfloat16 to half
typedef half nv_bfloat16;

#endif // CUDA_BF16_H
EOF
fi
if [ ! -f /usr/local/cuda/include/cuda_bf16.hpp ]; then
    sudo tee /usr/local/cuda/include/cuda_bf16.hpp >/dev/null <<'EOF'
#ifndef CUDA_BF16_HPP
#define CUDA_BF16_HPP

#include "cuda_bf16.h"

namespace cuda {
    class BFloat16 {
    public:
        nv_bfloat16 value;
        __host__ __device__ BFloat16() : value(0) {}
        __host__ __device__ BFloat16(float f) { value = __float2half(f); }
        __host__ __device__ operator float() const { return __half2float(value); }
    };
}

#endif // CUDA_BF16_HPP
EOF
fi

# 5. Clone / checkout llama.cpp b5488 and apply CUDA 10.2 + GCC 8 patches
echo ""
echo "=== Preparing llama.cpp ${LLAMA_TAG} in ${BUILD_DIR} ==="
if [ ! -d "$BUILD_DIR/.git" ]; then
    git clone https://github.com/ggml-org/llama.cpp "$BUILD_DIR"
fi
cd "$BUILD_DIR"
if [ ! -x build/bin/llama-server ] || [ ! -x build/bin/llama-mtmd-cli ]; then       # a built one keeps its patches
    git fetch --tags origin
    git checkout --force "$LLAMA_TAG"
fi

if [ -x build/bin/llama-server ] && [ -x build/bin/llama-mtmd-cli ]; then
    echo "Already built: build/bin/llama-server and build/bin/llama-mtmd-cli (skipping compile)."
else
git checkout -- ggml/src/ggml-cuda/ 2>/dev/null || true
# Loads and drops weight sets while it runs, see setup_fast_weights.sh
git checkout -- tools/server/server.cpp tools/server/utils.hpp
git apply "$HERE/lora/llama-server-swap.patch"
echo "Applying CUDA 10.2 / sm_53 / GCC 8 patches..."
python3 - "$BUILD_DIR" <<'PY'
import os
import sys

root = sys.argv[1]

# Patch 1: ggml/CMakeLists.txt (link stdc++fs + --copy-dt-needed-entries for GCC 8)
ggml_cmake = os.path.join(root, "ggml", "CMakeLists.txt")
with open(ggml_cmake, "r") as f:
    src = f.read()
marker = 'set_target_properties(ggml PROPERTIES PUBLIC_HEADER "${GGML_PUBLIC_HEADERS}")'
patch1 = marker + "\ntarget_link_libraries(ggml PRIVATE stdc++fs)\nadd_link_options(-Wl,--copy-dt-needed-entries)"
if "stdc++fs" not in src:
    if marker not in src:
        raise RuntimeError("Could not find PUBLIC_HEADER marker in " + ggml_cmake)
    src = src.replace(marker, patch1, 1)
    with open(ggml_cmake, "w") as f:
        f.write(src)
    print("Patched:", ggml_cmake)
else:
    print("Already patched:", ggml_cmake)

# Patch 2: ggml/src/ggml-cuda/vendors/cuda.h (__builtin_assume + CUDA_R_16BF for CUDA 10.2)
cuda_h = os.path.join(root, "ggml", "src", "ggml-cuda", "vendors", "cuda.h")
with open(cuda_h, "r") as f:
    src = f.read()

assume_block = """#include <cuda_fp16.h>

#ifndef __builtin_assume
#  if defined(__has_builtin)
#    if __has_builtin(__builtin_unreachable)
#      define __builtin_assume(cond) do { if (!(cond)) __builtin_unreachable(); } while (0)
#    else
#      define __builtin_assume(cond) ((void)0)
#    endif
#  else
#    define __builtin_assume(cond) ((void)0)
#  endif
#endif"""

if "__builtin_assume" not in src:
    if "#include <cuda_fp16.h>" not in src:
        raise RuntimeError("Could not find cuda_fp16.h include in " + cuda_h)
    src = src.replace("#include <cuda_fp16.h>", assume_block, 1)

bf16_marker = "#define cublasComputeType_t cudaDataType_t"
if "CUDA_R_16BF" not in src:
    if bf16_marker not in src:
        raise RuntimeError("Could not find cublasComputeType_t marker in " + cuda_h)
    src = src.replace(bf16_marker, bf16_marker + "\n#define CUDA_R_16BF CUDA_R_16F", 1)

with open(cuda_h, "w") as f:
    f.write(src)
print("Patched:", cuda_h)

# Patch 3: ggml/src/ggml-cpu/ggml-cpu-impl.h (GCC 8.4 aarch64 lacks vld1q_*_x2/_x4)
impl_h = os.path.join(root, "ggml", "src", "ggml-cpu", "ggml-cpu-impl.h")
with open(impl_h, "r") as f:
    src = f.read()

old_vld = """#define ggml_vld1q_s16_x2 vld1q_s16_x2
#define ggml_vld1q_u8_x2  vld1q_u8_x2
#define ggml_vld1q_u8_x4  vld1q_u8_x4
#define ggml_vld1q_s8_x2  vld1q_s8_x2
#define ggml_vld1q_s8_x4  vld1q_s8_x4"""

new_vld = """inline static int16x8x2_t ggml_vld1q_s16_x2(const int16_t * ptr) {
    int16x8x2_t res;
    res.val[0] = vld1q_s16(ptr + 0);
    res.val[1] = vld1q_s16(ptr + 8);
    return res;
}
inline static uint8x16x2_t ggml_vld1q_u8_x2(const uint8_t * ptr) {
    uint8x16x2_t res;
    res.val[0] = vld1q_u8(ptr + 0);
    res.val[1] = vld1q_u8(ptr + 16);
    return res;
}
inline static uint8x16x4_t ggml_vld1q_u8_x4(const uint8_t * ptr) {
    uint8x16x4_t res;
    res.val[0] = vld1q_u8(ptr + 0);
    res.val[1] = vld1q_u8(ptr + 16);
    res.val[2] = vld1q_u8(ptr + 32);
    res.val[3] = vld1q_u8(ptr + 48);
    return res;
}
inline static int8x16x2_t ggml_vld1q_s8_x2(const int8_t * ptr) {
    int8x16x2_t res;
    res.val[0] = vld1q_s8(ptr + 0);
    res.val[1] = vld1q_s8(ptr + 16);
    return res;
}
inline static int8x16x4_t ggml_vld1q_s8_x4(const int8_t * ptr) {
    int8x16x4_t res;
    res.val[0] = vld1q_s8(ptr + 0);
    res.val[1] = vld1q_s8(ptr + 16);
    res.val[2] = vld1q_s8(ptr + 32);
    res.val[3] = vld1q_s8(ptr + 48);
    return res;
}"""

if old_vld in src:
    src = src.replace(old_vld, new_vld, 1)
    with open(impl_h, "w") as f:
        f.write(src)
    print("Patched:", impl_h)
else:
    print("Already patched:", impl_h)

# Patch 4: CUDA 10.2 does not allow __device__ variables to be marked constexpr
# Only patch the variable kvalues_iq4nl in common.cuh (keep constexpr __device__ functions intact!).
common_cuh = os.path.join(root, "ggml", "src", "ggml-cuda", "common.cuh")
with open(common_cuh, "r") as f:
    csrc = f.read()
old_line = "static constexpr __device__ int8_t kvalues_iq4nl[16]"
new_line = "static __device__ int8_t kvalues_iq4nl[16]"
if old_line in csrc:
    csrc = csrc.replace(old_line, new_line, 1)
    with open(common_cuh, "w") as f:
        f.write(csrc)
    print("Patched kvalues_iq4nl in:", common_cuh)
else:
    print("Already patched:", common_cuh)
PY

# 6. Configure and compile llama-server + llama-mtmd-cli (live output, -j2 for 4 GB RAM)
echo ""
echo "=== Configuring CMake (CUDA sm_53, gcc-8, CUDA C++14) ==="
if [ ! -f build/CMakeCache.txt ]; then
"$CMAKE_BIN" -B build \
    -DGGML_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=53 \
    -DCMAKE_CUDA_STANDARD=14 \
    -DCMAKE_CUDA_STANDARD_REQUIRED=ON \
    -DCMAKE_C_COMPILER=gcc-8 \
    -DCMAKE_CXX_COMPILER=g++-8 \
    -DCMAKE_CUDA_HOST_COMPILER=g++-8 \
    -DGGML_CPU_ARM_ARCH=armv8-a \
    -DGGML_NATIVE=OFF \
    -DLLAMA_CURL=OFF \
    -DBUILD_SHARED_LIBS=ON
fi

echo ""
echo "=== Compiling llama-server & llama-mtmd-cli (-j2, ~20-35 min on TX1) ==="
"$CMAKE_BIN" --build build --config Release --target llama-server llama-mtmd-cli -j2

fi

# 7. Install binaries and shared libraries
echo ""
echo "=== Installing binaries to /usr/local/bin and libs to /usr/local/lib ==="
sudo install -m 0755 build/bin/llama-server /usr/local/bin/llama-server
if [ -f build/bin/llama-mtmd-cli ]; then
    sudo install -m 0755 build/bin/llama-mtmd-cli /usr/local/bin/llama-mtmd-cli
fi
find build -name 'lib*.so*' \( -type f -o -type l \) -exec sudo cp -a {} /usr/local/lib/ \;
echo "/usr/local/lib" | sudo tee /etc/ld.so.conf.d/llama-local.conf >/dev/null
sudo ldconfig

HELP_OUT="$(LD_LIBRARY_PATH="/usr/local/lib:${LD_LIBRARY_PATH:-}" /usr/local/bin/llama-server --help 2>&1 || true)"
if ! printf '%s\n' "$HELP_OUT" | grep -q -- "--mmproj"; then
    echo "ERROR: Installed llama-server does not list --mmproj!"
    echo "--- llama-server --help output (first 40 lines) ---"
    printf '%s\n' "$HELP_OUT" | head -n 40
    echo "--- ldd /usr/local/bin/llama-server ---"
    ldd /usr/local/bin/llama-server || true
    exit 1
fi
echo "Verified: /usr/local/bin/llama-server supports --mmproj."

# 8. Download SmolVLM-500M-Instruct Q8_0 + mmproj f16
echo ""
echo "=== Downloading SmolVLM-500M-Instruct into ${MODELS_DIR} ==="
mkdir -p "$MODELS_DIR"

if [ ! -f "$MODELS_DIR/$SMOL_MODEL_NAME" ]; then
    echo "Downloading $SMOL_MODEL_NAME (~437 MB)..."
    curl -fL --retry 3 -C - -o "$MODELS_DIR/$SMOL_MODEL_NAME.part" "$SMOL_MODEL_URL"
    mv "$MODELS_DIR/$SMOL_MODEL_NAME.part" "$MODELS_DIR/$SMOL_MODEL_NAME"
else
    echo "Already present: $MODELS_DIR/$SMOL_MODEL_NAME"
fi

if [ ! -f "$MODELS_DIR/$SMOL_MMPROJ_NAME" ]; then
    echo "Downloading $SMOL_MMPROJ_NAME (~199 MB)..."
    curl -fL --retry 3 -C - -o "$MODELS_DIR/$SMOL_MMPROJ_NAME.part" "$SMOL_MMPROJ_URL"
    mv "$MODELS_DIR/$SMOL_MMPROJ_NAME.part" "$MODELS_DIR/$SMOL_MMPROJ_NAME"
else
    echo "Already present: $MODELS_DIR/$SMOL_MMPROJ_NAME"
fi

echo ""
echo "============================================================"
echo " VLM setup complete!"
echo " Model:  $MODELS_DIR/$SMOL_MODEL_NAME"
echo " mmproj: $MODELS_DIR/$SMOL_MMPROJ_NAME"
echo " Next:   bash jetson-native/run.sh"
echo "============================================================"
