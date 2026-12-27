#!/bin/bash
# Build the on-device LoRA trainer (tx1-lora-train) and optional mmproj image
# embedder (tx1-img-embed) for the Jetson TX1.
# tx1-lora-train needs only g++ (build-essential); tx1-img-embed links against
# llama.cpp b5488 (built by setup_vlm.sh) when present.
# Usage: bash jetson-native/setup_lora_trainer.sh
set -u
# Without a terminal nobody can type a password. The agent uses the programs in lora/ then.
SUDO="sudo"; [ -t 0 ] || SUDO="sudo -n"

HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/lora/tx1_lora_train.cpp"
OUT="$HERE/lora/tx1-lora-train"

if [ ! -f "$SRC" ]; then
    echo "Missing $SRC"
    exit 1
fi

if ! command -v g++ >/dev/null 2>&1; then
    echo "g++ not found. Installing build-essential..."
    $SUDO apt-get update
    $SUDO apt-get install -y build-essential
fi

echo "Compiling tx1-lora-train..."
if ! g++ -O3 -march=native -ffast-math -std=c++11 -fopenmp -pthread -o "$OUT" "$SRC"; then
    echo "Retrying with portable flags..."
    if ! g++ -O3 -std=c++11 -fopenmp -pthread -o "$OUT" "$SRC"; then
        g++ -O3 -std=c++11 -pthread -o "$OUT" "$SRC" || { echo "Compile failed."; exit 1; }
    fi
fi
chmod +x "$OUT"
echo "Built $OUT"

echo "Installing /usr/local/bin/tx1-lora-train (sudo may ask for your password)..."
if $SUDO install -m 755 "$OUT" /usr/local/bin/tx1-lora-train; then
    echo "Installed /usr/local/bin/tx1-lora-train"
else
    echo "Could not install to /usr/local/bin; the agent will use $OUT directly."
fi

# Optional: build tx1-img-embed (mmproj visual embedding extractor for web image LoRA training)
EMB_SRC="$HERE/lora/tx1_img_embed.cpp"
EMB_OUT="$HERE/lora/tx1-img-embed"
LLAMA_DIR=""
for cand in "${LLAMA_BUILD_DIR:-}" "/mnt/ssd/build/llama-vlm-b5488" "$HOME/llama-vlm-b5488" "/tmp/lcpp"; do
    if [ -n "$cand" ] && [ -f "$cand/tools/mtmd/mtmd.h" ] && [ -f "$cand/include/llama.h" ]; then
        LLAMA_DIR="$cand"
        break
    fi
done

if [ -f "$EMB_SRC" ] && [ -n "$LLAMA_DIR" ]; then
    echo "Compiling tx1-img-embed using llama.cpp at $LLAMA_DIR..."
    LIB_FLAGS=""
    RPATH_FLAGS=""
    for ldir in "/usr/local/lib" "$LLAMA_DIR/build/bin" "$LLAMA_DIR/build/tools/mtmd"; do
        if [ -d "$ldir" ]; then
            LIB_FLAGS="$LIB_FLAGS -L$ldir"
            RPATH_FLAGS="$RPATH_FLAGS -Wl,-rpath,$ldir"
        fi
    done

    MTMD_OBJS=""
    if [ -f "/usr/local/lib/libmtmd_shared.so" ] || [ -f "$LLAMA_DIR/build/bin/libmtmd_shared.so" ]; then
        MTMD_OBJS="-lmtmd_shared"
    elif [ -f "$LLAMA_DIR/build/tools/mtmd/libmtmd_static.a" ]; then
        MTMD_OBJS="$LLAMA_DIR/build/tools/mtmd/libmtmd_static.a"
        if [ -f "$LLAMA_DIR/build/tools/mtmd/libmtmd_audio.a" ]; then
            MTMD_OBJS="$MTMD_OBJS $LLAMA_DIR/build/tools/mtmd/libmtmd_audio.a"
        fi
    elif [ -f "$LLAMA_DIR/build/tools/mtmd/CMakeFiles/mtmd.dir/mtmd.cpp.o" ]; then
        MTMD_OBJS="$LLAMA_DIR/build/tools/mtmd/CMakeFiles/mtmd.dir/mtmd.cpp.o $LLAMA_DIR/build/tools/mtmd/CMakeFiles/mtmd.dir/mtmd-helper.cpp.o $LLAMA_DIR/build/tools/mtmd/CMakeFiles/mtmd.dir/clip.cpp.o"
        if [ -f "$LLAMA_DIR/build/tools/mtmd/libmtmd_audio.a" ]; then
            MTMD_OBJS="$MTMD_OBJS $LLAMA_DIR/build/tools/mtmd/libmtmd_audio.a"
        fi
    fi

    if [ -n "$MTMD_OBJS" ]; then
        # shellcheck disable=SC2086
        if g++ -O2 -std=c++11             -I"$LLAMA_DIR/include"             -I"$LLAMA_DIR/ggml/include"             -I"$LLAMA_DIR/tools/mtmd"             -o "$EMB_OUT" "$EMB_SRC"             $MTMD_OBJS $LIB_FLAGS $RPATH_FLAGS             -lllama -lggml -lggml-base -lggml-cpu -lpthread -lm -ldl; then
            chmod +x "$EMB_OUT"
            echo "Built $EMB_OUT"
            # What it was built from: the agent builds again by itself when these files change
            cat "$SRC" "$EMB_SRC" | sha256sum | cut -d" " -f1 > "$HERE/lora/.built"
            if $SUDO install -m 755 "$EMB_OUT" /usr/local/bin/tx1-img-embed; then
                echo "Installed /usr/local/bin/tx1-img-embed"
            else
                echo "Could not install to /usr/local/bin; the agent will use $EMB_OUT directly."
            fi
        else
            echo "Note: tx1-img-embed build failed; web training will fall back to text-only."
        fi
    else
        echo "Note: libmtmd objects not found under $LLAMA_DIR/build; skipping tx1-img-embed (run setup_vlm.sh first for visual LoRA training)."
    fi
else
    echo "Note: llama.cpp b5488 source not found; skipping tx1-img-embed (text-only web training still works)."
fi

mkdir -p "${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/loras"
echo
echo "LoRA trainer ready. Restart the agent with: bash jetson-native/run.sh"
