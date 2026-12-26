#!/bin/bash
# Create and enable an 8 GB swapfile, preferring the 128 GB SATA SSD.
#
# Usage:
#   bash jetson-native/setup_ssd_swap.sh              # auto-pick target
#   bash jetson-native/setup_ssd_swap.sh /mnt/ssd      # use this directory
#
# Auto-pick: the mounted non-root filesystem with the most free space that has
# at least 16 GB free. Refuses any filesystem with less than 16 GB free.
set -uo pipefail

# The service that starts the agent runs this as root at power on, also the service file of an older version,
# which is brought up to date here: without root the agent can't do that itself.
[ "$(id -u)" -ne 0 ] || bash "$(dirname "$0")/run.sh" autostart refresh < /dev/null

SWAP_GB=8
MIN_FREE_GB=16
SWAP_NAME="tx1-agent-swapfile"

echo "=== Block devices (lsblk) ==="
lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT,LABEL 2>/dev/null || lsblk
echo
echo "=== Mounted filesystems (df -h) ==="
df -h
echo
echo "=== Current swap ==="
swapon --show 2>/dev/null || cat /proc/swaps
free -h
echo

WEIGHTS="$HOME/ssd-weights"
mkdir -p "$WEIGHTS"
echo "=== Where ~/ssd-weights lives ==="
df -h "$WEIGHTS"
WEIGHTS_SRC=$(df -P "$WEIGHTS" | awk 'NR==2 {print $1}')
echo "Source device for $WEIGHTS: $WEIGHTS_SRC"
echo

echo "=== SATA drives (/dev/sd*) ==="
if ls /dev/sd* >/dev/null 2>&1; then
    lsblk -o NAME,SIZE,TYPE,FSTYPE,MOUNTPOINT /dev/sd* 2>/dev/null || ls -l /dev/sd*
    for d in /dev/sd*[0-9] /dev/sd[a-z]; do
        [ -b "$d" ] || continue
        mp=$(lsblk -no MOUNTPOINT "$d" 2>/dev/null | head -n 1)
        if [ -z "$mp" ]; then
            echo "NOTE: $d exists but is not mounted. Mount it first if you want swap there."
        else
            echo "$d is mounted at $mp"
        fi
    done
else
    echo "No /dev/sd* devices found."
fi
echo

free_gb_of() {
    df -BG -P "$1" | awk 'NR==2 {gsub(/G/,"",$4); print $4}'
}

TARGET_DIR="${1:-}"
if [ -n "$TARGET_DIR" ]; then
    if [ ! -d "$TARGET_DIR" ]; then
        echo "Target directory does not exist: $TARGET_DIR"
        exit 1
    fi
    echo "Using requested target: $TARGET_DIR"
else
    echo "=== Auto-selecting target (largest free mounted non-root filesystem, >= ${MIN_FREE_GB} GB free) ==="
    best_dir=""
    best_free=-1
    # df output: Filesystem 1K-blocks Used Available Use% Mounted
    while read -r fs size used avail usep mount; do
        case "$fs" in
            Filesystem|tmpfs|devtmpfs|none|udev) continue ;;
        esac
        case "$mount" in
            /|/boot|/boot/*|/proc*|/sys*|/dev|/dev/*|/run|/run/*|/snap/*) continue ;;
        esac
        avail_gb=$(( avail / 1024 / 1024 ))
        echo "  candidate $mount ($fs): ${avail_gb} GB free"
        if [ "$avail_gb" -ge "$MIN_FREE_GB" ] && [ "$avail_gb" -gt "$best_free" ]; then
            best_free=$avail_gb
            best_dir="$mount"
        fi
    done < <(df -Pk)
    if [ -z "$best_dir" ]; then
        echo "No mounted non-root filesystem has at least ${MIN_FREE_GB} GB free."
        echo "If the SATA SSD is unmounted, mount it and rerun with its mount directory."
        echo "Nothing was changed."
        exit 1
    fi
    TARGET_DIR="$best_dir"
    echo "Selected: $TARGET_DIR (${best_free} GB free)"
fi
echo

FREE_GB=$(free_gb_of "$TARGET_DIR")
echo "Free space at $TARGET_DIR: ${FREE_GB} GB"
if [ "$FREE_GB" -lt "$MIN_FREE_GB" ]; then
    echo "Refusing: $TARGET_DIR has less than ${MIN_FREE_GB} GB free."
    exit 1
fi

FSTYPE=$(df -PT "$TARGET_DIR" | awk 'NR==2 {print $2}')
echo "Filesystem type at $TARGET_DIR: $FSTYPE"
case "$FSTYPE" in
    vfat|exfat|ntfs|fuseblk)
        echo "Refusing: $FSTYPE cannot hold a swapfile reliably. Use ext4."
        exit 1
        ;;
esac

SWAPFILE="$TARGET_DIR/$SWAP_NAME"
if [ ! -w "$TARGET_DIR" ]; then
    SWAPFILE="$TARGET_DIR/$SWAP_NAME"
    echo "Note: $TARGET_DIR is not writable by $USER; sudo will be used to create the file."
fi

if swapon --show=NAME --noheadings 2>/dev/null | grep -qx "$SWAPFILE"; then
    echo "Swapfile already active: $SWAPFILE"
    swapon --show
    exit 0
fi

SUDO=""
if [ "$(id -u)" -ne 0 ]; then
    SUDO="sudo"
fi

if [ -f "$SWAPFILE" ]; then
    echo "Existing file found, reusing: $SWAPFILE"
else
    echo "Creating ${SWAP_GB} GB swapfile at $SWAPFILE ..."
    if ! $SUDO fallocate -l "${SWAP_GB}G" "$SWAPFILE" 2>/dev/null; then
        echo "fallocate failed or unsupported here; using dd."
        $SUDO dd if=/dev/zero of="$SWAPFILE" bs=1M count=$(( SWAP_GB * 1024 )) status=progress
    fi
fi

$SUDO chmod 600 "$SWAPFILE"
if ! $SUDO mkswap "$SWAPFILE"; then
    echo "mkswap failed."
    exit 1
fi
if ! $SUDO swapon "$SWAPFILE"; then
    echo "swapon failed. On some filesystems a swapfile made with fallocate is rejected; retrying after dd rewrite."
    $SUDO dd if=/dev/zero of="$SWAPFILE" bs=1M count=$(( SWAP_GB * 1024 )) status=progress
    $SUDO chmod 600 "$SWAPFILE"
    $SUDO mkswap "$SWAPFILE"
    $SUDO swapon "$SWAPFILE" || { echo "swapon still failed."; exit 1; }
fi

echo
echo "=== Swap now ==="
swapon --show || cat /proc/swaps
free -h
echo
echo "To enable this swapfile automatically at boot, add this line to /etc/fstab:"
echo "$SWAPFILE none swap sw 0 0"
echo "(Not added automatically.)"
