#!/usr/bin/env bash
# Start the agent in the background: it keeps running when the terminal or SSH session is closed.
#
#   bash jetson-native/run.sh                start
#   bash jetson-native/run.sh stop           stop (same as Exit in the web UI)
#   bash jetson-native/run.sh status         is it running, and where
#   bash jetson-native/run.sh log            follow what it prints (Ctrl-C only stops watching)
#   bash jetson-native/run.sh autostart on   start when the TX1 powers on (or: off)
#   bash jetson-native/run.sh --foreground   run in this terminal, Ctrl-C stops the agent
set -u

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA="${AGENT_WEIGHTS_ROOT:-$HOME/ssd-weights}"
MODELS_DIR="$DATA/models"
PID="$DATA/agent.pid"
LOG="$DATA/agent.log"
PORT="${AGENT_PORT:-8888}"
UNIT="${AGENT_UNIT:-/etc/systemd/system/twisty-agent.service}"
DOOR_UNIT="$(dirname "$UNIT")/twisty-door.service"

# The process id stays the same through an update, see start_agent.sh and update.py.
running() {
    P="$(cat "$PID" 2>/dev/null)"
    # After the power was cut the file is still there, and at the next power on this very script may get that number.
    [ -n "$P" ] && [ "$P" != "$$" ] && [ -r "/proc/$P/cmdline" ] || return 1
    CMD="$(tr '\0' ' ' < "/proc/$P/cmdline")"
    [[ "$CMD" == *run.sh* || "$CMD" == *start_agent.sh* || "$CMD" == *update.py* ]]
}
answers() { curl -fs -o /dev/null --max-time 3 "http://127.0.0.1:$PORT/api/update"; }
address() {
    local ip
    ip="$(hostname -I 2>/dev/null | awk '{print $1}')"
    echo "http://${ip:-127.0.0.1}:$PORT"
}

keep_log() {
    mkdir -p "$DATA"
    [ -f "$LOG" ] && mv -f "$LOG" "$LOG.old"
}

# Run as root. What an earlier start with sudo left behind belongs to root, and the serial port,
# microphone and camera need a group: without these an agent that runs as USER fails on them.
access() {
    local user="$1" home="$2" data="$3" group path link disk
    [ "$user" != root ] && id "$user" > /dev/null 2>&1 || return 0
    for group in dialout audio video; do
        getent group "$group" > /dev/null || continue
        id -nG "$user" | tr ' ' '\n' | grep -qx "$group" || usermod -aG "$group" "$user"
    done
    # The Wi-Fi settings on his page. Nothing else of the system.
    timeout 20 python3 "$SCRIPT_DIR/wifi.py" permit "$user" < /dev/null || true
    # His name in the network is the one on his page: ssh and the address of his page go by it.
    timeout 40 python3 "$SCRIPT_DIR/wifi.py" name "$home/.config/agent" < /dev/null || true
    # USB that went to sleep misses what is plugged in later. "authorized" is what the Reconnect button uses.
    for path in /sys/bus/usb/devices/usb*; do
        [ -e "$path/authorized" ] || continue
        echo on > "$path/power/control"
        echo on > "$(readlink -f "$path")/../power/control"
        chown "$user" "$path/authorized"
    done 2> /dev/null
    # Everything in his data folder is his, whoever made it and on whichever disk it is.
    if [ -d "$data" ]; then
        find "$data/" ! -user "$user" ! -name '*swapfile*' -exec chown -h "$user:" {} +
        find "$data/" -type d ! -perm -u+rwx -exec chmod u+rwx {} +
        disk="$(df --output=target "$data/" | tail -1)"
        [ "$disk" != / ] || disk="$home"
        find "$data/" -maxdepth 2 -type l | while IFS= read -r link; do      # folders of it that were moved elsewhere
            path="$(readlink -f "$link")"
            case "$path" in "$home"/*|"$disk"/*) [ ! -d "$path" ] || find "$path/" -xdev -user root ! -name '*swapfile*' -exec chown -h "$user:" {} + ;; esac
        done
    fi
    for path in "$(dirname "$SCRIPT_DIR")" "${ROBOT_BASE_REPO:-$(dirname "$(dirname "$SCRIPT_DIR")")/robot-base-controller}" "$home/.arduino15" "$home/.cache/arduino"; do
        [ ! -d "$path" ] || find "$path/" -xdev -user root ! -name '*swapfile*' -exec chown -h "$user:" {} +
    done
}

# Run as root once the agent has stopped. It left a word behind if the TX1 is to be restarted or switched off.
power() {
    local file="$1/power" what
    [ -f "$file" ] && [ ! -L "$file" ] || return 0
    what="$(find "$file" -mmin -3 -exec cat {} \;)"
    rm -f "$file"
    case "$what" in reboot|poweroff) systemctl --no-block "$what" ;; esac
}

# A systemd service that starts the agent as it runs now: same user, home and settings.
# "autostart_on refresh" brings an existing one up to date with this version, keeping its user and settings.
autostart_on() {
    local user home var val path unit paths="" envs="" own="" SUDO=""
    [ "$(id -u)" -eq 0 ] || SUDO=sudo
    [ -z "$SUDO" ] || [ -z "${1:-}" ] || SUDO="sudo -n"
    user="$(id -un)"; home="$HOME"
    if [ -n "${1:-}" ]; then
        own="$(sed -n 's/^Environment="\(.*\)"$/\1/p' "$UNIT" | sed 's/%%/%/g')"
        user="$(sed -n 's/^User=//p' "$UNIT" | head -1)"
        home="$(sed -n 's/^HOME=//p' <<< "$own" | head -1)"
        [ -n "$user" ] && [ -n "$home" ] || return 1
    elif running && [ -r "/proc/$P/environ" ]; then
        own="$(tr '\0' '\n' < "/proc/$P/environ")"
        user="$(stat -c %U "/proc/$P")"
        home="$(sed -n 's/^HOME=//p' <<< "$own" | head -1)"
    elif [ "$(id -u)" -eq 0 ] && [ -n "${SUDO_USER:-}" ]; then
        user="$SUDO_USER"; home="$(getent passwd "$user" | cut -d: -f6)"
    fi
    [ -n "$own" ] || own="$(env)"
    for var in PATH LANG AGENT_WEIGHTS_ROOT AGENT_PORT ROBOT_PORT ROBOT_BASE_REPO ROBOT_MAX_SPEED ROBOT_DIAL ROBOT_RECORD LIDAR_PORT LLAMA_SERVER; do
        val="$(sed -n "s/^$var=//p" <<< "$own" | head -1)"
        [ "$var" = LANG ] && case "$val" in *UTF-8|*utf8) ;; *) val=C.UTF-8 ;; esac
        [ -n "$val" ] && envs+="Environment=\"$var=${val//%/%%}\""$'\n'
    done
    # Wait for the SSD: folders that were moved there are links or bind mounts.
    val="$(sed -n 's/^AGENT_WEIGHTS_ROOT=//p' <<< "$own" | head -1)"
    for path in "$SCRIPT_DIR" "${val:-$home/ssd-weights}" "$home/.local"; do
        [ -e "$path" ] && paths+=" \"$(readlink -f "$path")\""
    done
    $SUDO bash "$SCRIPT_DIR/run.sh" access-only "$user" "$home" "${val:-$home/ssd-weights}"
    unit="$(cat <<EOF
# Written by jetson-native/run.sh autostart on
[Unit]
Description=Twisty, the TX1 agent
RequiresMountsFor=$paths
After=local-fs.target network.target nvargus-daemon.service
# He is reached through his page only, so he never gives up starting
StartLimitIntervalSec=0

[Service]
User=$user
Environment="HOME=$home"
${envs}WorkingDirectory=$(dirname "$SCRIPT_DIR")
# As root, because the swap file on the SSD is not switched on at boot by itself
ExecStartPre=-+/bin/bash -c 'swapon --show | grep -q swapfile || bash "$SCRIPT_DIR/setup_ssd_swap.sh"'
ExecStartPre=-+/bin/bash "$SCRIPT_DIR/run.sh" autostart refresh
ExecStart=/bin/bash "$SCRIPT_DIR/run.sh" --service
# As root: Restart TX1 and Shut down TX1 in the web UI need no password this way
ExecStopPost=-+/bin/bash "$SCRIPT_DIR/run.sh" power "${val:-$home/ssd-weights}"
# After a crash, also one for lack of memory. Not after Exit, stop or a shutdown
Restart=on-failure
RestartSec=20
SuccessExitStatus=130 143
TimeoutStartSec=600
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
EOF
)"
    door_on "${1:-}" "$user" "$home" "$envs" "$paths" || echo "Note: could not write $DOOR_UNIT. The agent opens the way to Robolink itself."
    [ -n "${1:-}" ] && [ "$unit" = "$(cat "$UNIT")" ] && return 0
    $SUDO tee "$UNIT.new" > /dev/null <<< "$unit" && $SUDO mv -f "$UNIT.new" "$UNIT" || return 1
    if [ -n "${1:-}" ]; then
        # At power on this runs before the agent. A reload would come in between, so that is done a little later.
        [ -n "$SUDO" ] || systemd-run --on-active=15 systemctl daemon-reload 2> /dev/null || systemctl daemon-reload || return 1
        [ -z "$SUDO" ] || $SUDO systemctl daemon-reload || return 1
        echo "The service that starts the agent at power on was brought up to date."
        return 0
    fi
    $SUDO systemctl daemon-reload && $SUDO systemctl enable "$(basename "$UNIT")" || return 1
    echo "The agent now starts when the TX1 powers on, as $user."
}
# The way in through Robolink, robolink_door.py, as a service of its own: whoever is connected there stays connected while the
# agent restarts, also after a crash. Used by autostart_on, with its SUDO. Never a reason not to start.
door_on() {
    local name unit
    name="$(basename "$DOOR_UNIT")"
    unit="$(cat <<EOF
# Written by jetson-native/run.sh autostart on
[Unit]
Description=Twisty, the way to him through Robolink
RequiresMountsFor=$5
After=local-fs.target network.target
# A version of him without it opens the way itself
ConditionPathExists=$SCRIPT_DIR/robolink_door.py
StartLimitIntervalSec=0

[Service]
User=$2
Environment="HOME=$3"
Environment="PYTHONUNBUFFERED=1"
${4}WorkingDirectory=$(dirname "$SCRIPT_DIR")
ExecStart=/usr/bin/env python3 "$SCRIPT_DIR/robolink_door.py"
# The tunnel stays when only this program breaks off. The next one takes it over
KillMode=process
Restart=on-failure
RestartSec=5

[Install]
WantedBy=multi-user.target
EOF
)"
    if [ "$unit" = "$(cat "$DOOR_UNIT" 2> /dev/null)" ]; then
        # He may have been stopped with Exit, which closes it too
        $SUDO systemctl --no-block start "$name" 2> /dev/null
        return 0
    fi
    $SUDO tee "$DOOR_UNIT.new" > /dev/null <<< "$unit" && $SUDO mv -f "$DOOR_UNIT.new" "$DOOR_UNIT" || return 1
    # At power on a reload would come in between, as in autostart_on
    if [ -n "$1" ] && [ -z "$SUDO" ] && systemd-run --on-active=15 /bin/sh -c "systemctl daemon-reload; systemctl enable $name; systemctl start $name" 2> /dev/null; then
        return 0
    fi
    $SUDO systemctl daemon-reload && $SUDO systemctl enable "$name" && $SUDO systemctl --no-block start "$name"
}
autostart_off() {
    local SUDO=""
    [ "$(id -u)" -eq 0 ] || SUDO=sudo
    if [ -f "$UNIT" ]; then
        $SUDO systemctl disable "$(basename "$UNIT")" || return 1
        $SUDO rm -f "$UNIT"
        # It goes on until the TX1 restarts
        [ ! -f "$DOOR_UNIT" ] || { $SUDO systemctl disable "$(basename "$DOOR_UNIT")"; $SUDO rm -f "$DOOR_UNIT"; }
        $SUDO systemctl daemon-reload
    fi
    echo "The agent no longer starts by itself."
}

prepare() {
    echo "=== 1/2: Checking SATA SSD swap ==="
    if swapon --show | grep -q swapfile; then
        echo "Swapfile already active, skipping."
    else
        bash "$SCRIPT_DIR/setup_ssd_swap.sh" || echo "Note: Swap setup skipped or needs SSD mount; continuing..."
    fi

    if ! ls "$MODELS_DIR"/SmolVLM-500M-Instruct-*.gguf >/dev/null 2>&1 || ! ls "$MODELS_DIR"/mmproj-SmolVLM-500M-Instruct-*.gguf >/dev/null 2>&1; then
        echo ""
        echo "Note: SmolVLM-500M is not installed yet — run 'bash jetson-native/setup_vlm.sh' once to enable local VLM + video overlays."
    fi

    echo ""
    echo "=== 2/2: Starting local agent ==="
}

case "${1:-start}" in
    access-only)            # used by autostart, as root
        access "$2" "$3" "$4"
        ;;
    access)                 # in the service file of an older version, as root
        autostart_on refresh
        ;;
    power)                  # in the service file, as root
        power "$2"
        ;;
    --service)              # started by systemd
        if running || answers; then echo "Already running."; exit 0; fi
        keep_log
        exec bash "$SCRIPT_DIR/run.sh" --foreground >> "$LOG" 2>&1
        ;;
    --foreground)
        mkdir -p "$DATA"
        export PYTHONUNBUFFERED=1       # so that the log is up to date
        echo $$ > "$PID"
        # Every start, also the one after an update, comes through here.
        if grep -qs "run.sh autostart on" "$UNIT"; then
            autostart_on refresh < /dev/null || echo "Note: could not bring $UNIT up to date (needs sudo without a password)."
        fi
        [ "${2:-}" = "--prepared" ] || prepare
        exec bash "$SCRIPT_DIR/start_agent.sh"
        ;;
    start)
        if running || answers; then
            echo "The agent is already running: $(address)"
            exit 0
        fi
        prepare             # here, because it may ask for your password
        keep_log
        setsid nohup bash "$SCRIPT_DIR/run.sh" --foreground --prepared < /dev/null >> "$LOG" 2>&1 &
        NEW=$!
        echo "Starting in the background. This can take a few minutes; you can close this window at any time."
        while ! answers; do
            if ! kill -0 "$NEW" 2>/dev/null; then
                echo "The agent did not start:"
                tail -n 30 "$LOG"
                exit 1
            fi
            sleep 1
        done
        echo "Running: $(address)"
        echo "It keeps running when you close this window. Stop it with Exit in the web UI or: bash jetson-native/run.sh stop"
        ;;
    stop)
        if ! running; then
            if answers; then
                echo "It was not started by this script. Use Exit in the web UI: $(address)"
                exit 1
            fi
            echo "The agent is not running."
            exit 0
        fi
        if [[ "$CMD" == *update.py* ]]; then
            echo "It is installing an update. Wait until that is done: $(address)"
            exit 1
        fi
        kill -TERM "$P"
        for _ in $(seq 1 45); do
            running || { echo "Stopped."; exit 0; }
            sleep 1
        done
        echo "It is still stopping. See: bash jetson-native/run.sh log"
        exit 1
        ;;
    status)
        if answers; then echo "Running: $(address)"
        elif running; then echo "Starting or stopping. See: bash jetson-native/run.sh log"
        else echo "Not running."; exit 1; fi
        ;;
    autostart)
        case "${2:-}" in
            on) autostart_on ;;
            refresh)
                # As root at power on: what was chosen under Memory in the web UI. Never a reason not to start.
                if [ "$(id -u)" -eq 0 ] && grep -qs "run.sh autostart on" "$UNIT"; then
                    DATA="$(sed -n 's/^Environment="AGENT_WEIGHTS_ROOT=\(.*\)"$/\1/p' "$UNIT" | sed 's/%%/%/g' | head -1)"
                    [ -n "$DATA" ] || DATA="$(sed -n 's/^Environment="HOME=\(.*\)"$/\1/p' "$UNIT" | sed 's/%%/%/g' | head -1)/ssd-weights"
                    timeout 120 python3 "$SCRIPT_DIR/memory_use.py" apply "$DATA" < /dev/null || true
                fi
                ! grep -qs "run.sh autostart on" "$UNIT" || autostart_on refresh ;;
            off) autostart_off ;;
            *) if [ -f "$UNIT" ]; then echo "on"; else echo "off"; fi ;;
        esac
        ;;
    log)
        tail -n 50 -F "$LOG"
        ;;
    *)
        sed -n '2,9p' "${BASH_SOURCE[0]}"
        exit 1
        ;;
esac
