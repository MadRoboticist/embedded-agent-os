#!/usr/bin/env python3
"""How full the drives of the TX1 are: its own memory (eMMC), the SSD, and what else is plugged in. Python 3.6 compatible. Test: test_terminal.py"""
import os

SYS, MOUNTS = "/sys/block", "/proc/mounts"


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, IOError, ValueError):
        return ""


def _kind(name):
    if name.startswith("mmcblk"):
        return "SD card" if _read(os.path.join(SYS, name, "device", "type")) == "SD" else "Built-in memory (eMMC)"
    if name.startswith("nvme"):
        return "SSD"
    if "/usb" in os.path.realpath(os.path.join(SYS, name)):
        return "USB drive"
    return "Hard disk" if _read(os.path.join(SYS, name, "queue", "rotational")) == "1" else "SSD"


def look(home=None):
    """[{name, kind, model, size, used, free, at, his}], bytes. free: what he can still write. his: his own data lies there."""
    out, by, data = [], {}, None
    try:
        data = os.stat(home).st_dev if home else None
    except OSError:
        pass
    names = sorted(os.listdir(SYS)) if os.path.isdir(SYS) else []
    names = [n for n in names if n.startswith(("mmcblk", "sd", "nvme", "vd")) and "boot" not in n and "rpmb" not in n and _read(os.path.join(SYS, n, "size")) not in ("", "0")]
    for n in names:
        d = {"name": n, "kind": _kind(n), "model": _read(os.path.join(SYS, n, "device", "model")), "size": int(_read(os.path.join(SYS, n, "size"))) * 512,
             "used": 0, "free": 0, "at": [], "his": False}
        by[n] = d
        out.append(d)
    root, seen = None, set()
    try:
        root = os.stat("/").st_dev
    except OSError:
        pass
    for line in _read(MOUNTS).splitlines():
        part = line.split()
        if len(part) < 2 or not (part[0].startswith("/dev/")):
            continue
        at = part[1].replace("\\040", " ")
        try:
            s, dev = os.statvfs(at), os.stat(at).st_dev
        except OSError:
            continue
        real = os.path.basename(os.path.realpath(part[0]))
        if real == "root" or dev == root:                   # /dev/root says nothing
            real = os.path.basename(os.path.realpath("/sys/dev/block/%d:%d" % (os.major(dev), os.minor(dev)))) or real
        d = next((by[n] for n in sorted(by, key=len, reverse=True) if real.startswith(n)), None)
        if d is None or dev in seen:                        # the same one at a second place: moved folders are mounted at their old path
            continue
        seen.add(dev)
        d["used"] += (s.f_blocks - s.f_bfree) * s.f_frsize
        d["free"] += s.f_bavail * s.f_frsize
        d["at"].append(at)
        d["his"] = d["his"] or dev == data
    return out
