#!/usr/bin/env bash
# Install offline speech to text (Vosk) for a USB microphone.
# Usage: bash jetson-native/setup_speech.sh
set -euo pipefail

NAME="vosk-model-small-en-us-0.15"
MODELS_DIR="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/models"

echo "=== 1/3: System packages ==="
sudo apt-get update
sudo apt-get install -y alsa-utils unzip curl python3-pip python3-cffi python3-requests
if ! id -nG | grep -qw audio; then
    sudo usermod -aG audio "$USER"
    echo "Added $USER to the audio group. Log out and back in before starting the agent."
fi

echo "=== 2/3: Vosk ==="
# Ubuntu 18.04's pip is too old for this package. 21.3.1 is the last one for Python 3.6.
python3 -m pip install --user --upgrade "pip>=21,<22"
python3 -m pip install --user cffi requests tqdm srt
# --no-deps leaves out websockets, which only its server needs.
python3 -m pip install --user --no-deps "vosk==0.3.45"
python3 -c "import vosk; print('Vosk works')"

echo "=== 3/3: English model (40 MB) ==="
mkdir -p "$MODELS_DIR"
if [ -f "$MODELS_DIR/$NAME/am/final.mdl" ]; then
    echo "Already there: $MODELS_DIR/$NAME"
else
    TMP="$(mktemp -d "$MODELS_DIR/.vosk.XXXXXX")"
    trap 'rm -rf "$TMP"' EXIT
    curl -fL --retry 3 -o "$TMP/model.zip" "https://alphacephei.com/vosk/models/$NAME.zip"
    unzip -q "$TMP/model.zip" -d "$TMP"
    rm -rf "${MODELS_DIR:?}/$NAME"
    mv "$TMP/$NAME" "$MODELS_DIR/$NAME"
fi

echo
echo "Done. Microphones found:"
arecord -l || true
echo "Restart the agent with: bash jetson-native/run.sh"
