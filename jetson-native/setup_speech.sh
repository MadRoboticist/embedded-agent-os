#!/usr/bin/env bash
# Install offline speech to text (Vosk) for a USB microphone.
# Usage: bash jetson-native/setup_speech.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

if [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ] && [ "$SUDO_USER" != root ]; then
    # Everything here belongs in the user's home. An earlier run with sudo left files of root there.
    HOME_DIR="$(getent passwd "$SUDO_USER" | cut -d: -f6)"
    for d in "$HOME_DIR/.local" "$HOME_DIR/.cache/pip"; do
        [ ! -d "$d" ] || find "$d" -xdev -user root -exec chown -h "$SUDO_USER:" {} +
    done
    echo "No sudo needed. Going on as $SUDO_USER."
    exec sudo -u "$SUDO_USER" -H AGENT_WEIGHTS_ROOT="${AGENT_WEIGHTS_ROOT:-$HOME_DIR/ssd-weights}" bash "$PWD/setup_speech.sh"
fi

NAME="vosk-model-small-en-us-0.15"
MODELS_DIR="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}/models"

echo "=== 1/3: System packages ==="
sudo apt-get update
sudo apt-get install -y alsa-utils unzip curl python3-pip python3-cffi python3-requests g++
if ! id -nG | grep -qw audio; then
    sudo usermod -aG audio "$(id -un)"
    echo "Added $(id -un) to the audio group. Log out and back in before starting the agent."
fi

echo "=== 2/3: Vosk ==="
if [ -d "$HOME/.local" ] && [ -n "$(find "$HOME/.local" -xdev -user root -print -quit)" ] && [ "$(id -u)" != 0 ]; then
    echo "Giving files that an earlier run with sudo left in ~/.local back to $(id -un)"
    sudo find "$HOME/.local" -xdev -user root -exec chown -h "$(id -un):" {} +
fi
export PATH="$HOME/.local/bin:$PATH"
LINE='export PATH="$HOME/.local/bin:$PATH"'
if ! grep -qsxF "$LINE" "$HOME/.bashrc"; then
    printf '\n%s\n' "$LINE" >> "$HOME/.bashrc"
    echo "Added ~/.local/bin to PATH in ~/.bashrc. New terminals have it."
fi
# Ubuntu 18.04's pip is too old for this package. 21.3.1 is the last one for Python 3.6.
python3 -m pip install --user --upgrade "pip>=21,<22"
python3 -m pip install --user cffi requests tqdm srt
# --no-deps leaves out websockets, which only its server needs.
python3 -m pip install --user --no-deps "vosk==0.3.45"
[ -d "$MODELS_DIR" ] || mkdir -p "$MODELS_DIR" 2>/dev/null || sudo install -d -o "$(id -un)" "$MODELS_DIR"
if [ ! -w "$MODELS_DIR" ]; then
    # Only the folder itself. The models in it stay as they are.
    echo "$MODELS_DIR belongs to $(stat -Lc %U "$MODELS_DIR"). Giving the folder to $(id -un)"
    sudo chown "$(id -un)" "$MODELS_DIR"
    sudo chmod u+rwx "$MODELS_DIR"
fi
if [ -d "$MODELS_DIR/$NAME" ] && [ ! -w "$MODELS_DIR/$NAME" ]; then
    sudo chown -R "$(id -un)" "$MODELS_DIR/$NAME"
fi
COMPAT="$MODELS_DIR/vosk_compat.so"
LIB="$(python3 -c "import importlib.util as u; print(u.find_spec('vosk').submodule_search_locations[0])")/libvosk.so"
rm -f "$COMPAT"
if ! (python3 -c "import ctypes, sys; ctypes.CDLL(sys.argv[1])" "$LIB"; exit $?) >/dev/null 2>&1; then
    echo "This system's C++ library lacks functions that Vosk needs. Adding them."
    g++ -std=c++11 -O2 -fPIC -shared -o "$COMPAT.tmp" vosk_compat.cpp
    mv "$COMPAT.tmp" "$COMPAT"
fi
if ! python3 -X faulthandler -c "import speech; speech.load_vosk(); print('Vosk works')"; then
    echo
    echo "=== Vosk still does not load. Send a photo of everything below ==="
    LOAD="import speech; speech.load_vosk()"
    file -L "$LIB" 2>/dev/null | cut -c1-200 || true
    echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-}  LD_PRELOAD=${LD_PRELOAD:-}"
    LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}" ldd "$LIB" || true
    dpkg-query -W libstdc++6 libc6 python3-cffi-backend || true
    if command -v gdb >/dev/null; then
        gdb -q -batch -ex run -ex "bt 15" -ex "x/i \$pc" --args python3 -c "$LOAD" 2>&1 | tail -25 || true
    else
        echo "For more detail: sudo apt-get install -y gdb   and run this again."
    fi
    exit 1
fi

echo "=== 3/3: English model (40 MB) ==="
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
