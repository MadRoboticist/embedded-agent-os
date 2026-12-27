#!/usr/bin/env python3
"""What takes up memory on the TX1, and switching off what he doesn't need. Python 3.6, only the standard library.

Only programs of CATALOG can be switched off. Whatever else runs is shown and left alone. The agent has no root rights, so
it only writes down what the operator chose (system_off.json). "run.sh autostart refresh", which his service runs as root
when the TX1 powers on, carries it out: memory_use.py apply <data folder>. What was changed is kept in STATE, which only
root can write, and exactly that is put back.
The desktop goes only if the Wi-Fi works without someone logged in, and comes back by itself if there is no network.
Test: test_memory_use.py"""
import json
import os
import re
import subprocess
import sys
import time

PROC = os.environ.get("TWISTY_PROC", "/proc")
STATE = os.environ.get("TWISTY_SYSTEM_STATE", "/var/lib/twisty/system_off.json")
CONNECTIONS = os.environ.get("TWISTY_CONNECTIONS", "/etc/NetworkManager/system-connections")
UNIT = os.environ.get("AGENT_UNIT") or "/etc/systemd/system/twisty-agent.service"
NET_WAIT_S = 240

# id, name, units, what it is, what is lost without it, whether to suggest it
CATALOG = [
    ("desktop", "Desktop", ["display-manager.service", "gdm.service", "gdm3.service", "lightdm.service", "accounts-daemon.service", "colord.service", "rtkit-daemon.service", "upower.service", "geoclue.service", "switcheroo-control.service"],
     "The windows, menus and open programs on a screen plugged into the TX1.", "A screen on the TX1 shows only a text login. This page doesn't change.", True),
    ("agent_os", "Old Agent OS", ["agent-os.service", "agent-os-core.service", "agentos.service", "agentos-gui.service"],
     "An early version of this project that still starts by itself.", "Its old terminal view.", True),
    ("docker", "Docker", ["docker.service", "docker.socket", "containerd.service"], "Runs programs in containers. He uses none.", "Containers don't start until it is back on.", True),
    ("printing", "Printing", ["cups.service", "cups.socket", "cups.path", "cups-browsed.service"], "Looks for printers.", "The TX1 can't print.", True),
    ("modem", "Mobile modems", ["ModemManager.service"], "Handles mobile data modems. It also tries out serial ports, which can disturb the Arduino.", "A mobile data stick would not work.", True),
    ("crash", "Crash reports", ["whoopsie.service", "apport.service", "apport-autoreport.path", "kerneloops.service"], "Sends crash reports to Ubuntu.", "Nothing he uses.", True),
    ("snap", "Snap", ["snapd.service", "snapd.socket", "snapd.seeded.service"], "Ubuntu's app store packages.", "Programs installed as snaps may not start, Chromium for example.", True),
    ("bluetooth", "Bluetooth of the TX1", ["bluetooth.service"], "For Bluetooth devices on the TX1 itself. The Xbox controller doesn't use it, that goes through the ESP32.", "A Bluetooth keyboard, mouse or speaker on the TX1.", False),
    ("updates", "Automatic Ubuntu updates", ["unattended-upgrades.service", "apt-daily.timer", "apt-daily-upgrade.timer", "packagekit.service"], "Downloads and installs Ubuntu updates by itself.", "Security updates no longer install by themselves.", False),
]
IDS = [c[0] for c in CATALOG]
OF_UNIT = dict((u, c[0]) for c in CATALOG for u in c[2])
DESKTOP = re.compile(r"^(gnome-shell|gnome-session|Xorg|Xwayland|compiz|unity|lxsession|lxpanel|xfce4-session|openbox)")
NEEDED = {"NetworkManager.service": "Wi-Fi", "wpa_supplicant.service": "Wi-Fi", "systemd-resolved.service": "Network names", "networkd-dispatcher.service": "Network", "ssh.service": "SSH",
          "nvargus-daemon.service": "Board camera", "avahi-daemon.service": "Finding him by name", "dbus.service": "System messages", "systemd-journald.service": "System log", "rsyslog.service": "System log",
          "systemd-udevd.service": "Plugged-in devices", "systemd-logind.service": "Logins", "polkit.service": "Permissions", "haveged.service": "Random numbers", "nvphs.service": "Power control",
          "nvpmodel.service": "Power control", "systemd-timesyncd.service": "Clock", "udisks2.service": "Disks", "cron.service": "Scheduled tasks", "init.scope": "System start"}


def _data():
    return os.environ.get("AGENT_WEIGHTS_ROOT") or os.path.expanduser("~/ssd-weights")


def _wish(data=None):
    return os.path.join(data or _data(), "system_off.json")


def _json(path):
    try:
        with open(path) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, IOError, ValueError):
        return {}


def _save(path, what):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(what, f)
    os.replace(path + ".tmp", path)


def _said(*cmd):
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=20)
        return p.returncode, p.stdout.decode("utf-8", "replace").strip()
    except (OSError, subprocess.TimeoutExpired):
        return 1, ""


# ------------------------------------------------------------------- looking

def _processes():
    """[{pid, name, kb, swap, cgroup}]: memory of its own, so not the files that it shares with others."""
    out = []
    for pid in os.listdir(PROC):
        if not pid.isdigit():
            continue
        try:
            with open(os.path.join(PROC, pid, "status")) as f:
                s = dict(line.split(":", 1) for line in f if ":" in line)
            if "VmRSS" not in s:
                continue                    # the kernel's own
            kb = lambda k: int(s.get(k, "0").split()[0])
            with open(os.path.join(PROC, pid, "cgroup")) as f:
                groups = f.read().splitlines()
            path = next((g.split(":", 2)[2] for g in groups if ":name=systemd:" in g or g.startswith("0::")), "")
            out.append({"pid": int(pid), "name": s["Name"].strip(), "kb": kb("RssAnon") + kb("RssShmem") if "RssAnon" in s else kb("VmRSS"), "swap": kb("VmSwap"), "cgroup": path})
        except (OSError, IOError, ValueError, KeyError, IndexError):
            continue                        # it ended meanwhile
    return out


def _meminfo():
    with open(os.path.join(PROC, "meminfo")) as f:
        m = dict((k, int(v.split()[0])) for k, v in (line.split(":", 1) for line in f if ":" in line))
    return {"total": m["MemTotal"], "available": m.get("MemAvailable", 0), "swap_total": m.get("SwapTotal", 0), "swap_used": m.get("SwapTotal", 0) - m.get("SwapFree", 0)}


def _whose(p, mine, desktops):
    """("his" | "catalog" | "needed" | "other", id or name)"""
    parts = [x for x in p["cgroup"].split("/") if x]
    if mine and p["cgroup"] == mine:
        return "his", p["name"]
    unit = next((x for x in parts if x.endswith(".service") and not x.startswith("user@")), "")
    if parts[:1] == ["user.slice"]:
        user = parts[1] if len(parts) > 1 else ""
        session = next((x for x in parts if x.startswith("session-")), "")
        if session in desktops or (not session and user in desktops):
            return "catalog", "desktop"
        return "other", "Terminal or SSH session: " + p["name"]
    if unit in OF_UNIT:
        return "catalog", OF_UNIT[unit]
    if unit in NEEDED or "init.scope" in parts:
        return "needed", NEEDED.get(unit) or NEEDED["init.scope"]
    if "docker" in parts:
        return "other", "Docker container: " + p["name"]
    return "other", re.sub(r"\.service$", "", unit) or p["name"]


def network():
    """The connections in use, and why he would lose them without a logged-in user: ([uuid], reason or "")"""
    code, text = _said("nmcli", "-t", "-f", "UUID,TYPE", "connection", "show", "--active")
    rows = [r.split(":", 1) for r in text.splitlines() if ":" in r]
    wifi = [u for u, t in rows if "wireless" in t or t == "wifi"]
    wired = [u for u, t in rows if "ethernet" in t]
    if code or not wifi + wired:
        return [], "I can't tell whether the network works without the desktop."
    for u in wifi:
        code, text = _said("nmcli", "-t", "-f", "connection.permissions,802-11-wireless-security.psk-flags", "connection", "show", u)
        got = dict(r.split(":", 1) for r in text.splitlines() if ":" in r)
        if code or got.get("connection.permissions", "?").strip() not in ("", "--") or not re.match(r"(0|--|$)", got.get("802-11-wireless-security.psk-flags", "").strip()):
            return [], "The Wi-Fi password belongs to the user who is logged in on the desktop. Without the desktop he would be offline. " \
                       "On the TX1's screen open the settings of this Wi-Fi, choose \"Make available to other users\" and \"Store the password for all users\", then look here again."
    return wifi + wired, ""


def can_apply():
    try:
        with open(UNIT) as f:
            return "autostart refresh" in f.read()
    except (OSError, IOError):
        return False


def look(pid=None):
    procs = _processes()
    me = next((p for p in procs if p["pid"] == (pid or os.getpid())), None)
    mine = me["cgroup"] if me else ""
    desktops = set()
    for p in procs:
        if DESKTOP.match(p["name"]):
            parts = p["cgroup"].split("/")
            desktops.update(x for x in parts if x.startswith("session-") or re.match(r"user-\d+\.slice$", x))
    sums = {}
    for p in procs:
        row = sums.setdefault(_whose(p, mine, desktops), [0, 0, {}])
        row[0] += p["kb"]
        row[1] += p["swap"]
        row[2][p["name"]] = row[2].get(p["name"], 0) + p["kb"] + p["swap"]
    wish, state = _json(_wish()), _json(STATE)
    want, gone, sizes = wish.get("off") or [], state.get("done") or {}, wish.get("kb") or {}
    ready, items = can_apply(), []
    containers = any("docker" in p["cgroup"].split("/") for p in procs)
    for i, name, _units, what, loses, suggest in CATALOG:
        got = sums.get(("catalog", i))
        if not got and i not in gone and i not in want:
            continue
        kb = got[0] + got[1] if got else 0
        block = "" if ready else "He has to start by himself at power on first: Settings, updates, \"Start at power on\"."
        if i == "desktop" and ready and i not in gone:
            block = network()[1]
        if i == "docker" and containers:
            block = "A container is running in it."
        if i == "desktop" and mine.startswith("/user.slice"):
            block = "He was started from the desktop himself."
        items.append({"id": i, "name": name, "what": what, "loses": loses, "suggest": suggest and not block, "blocked": block, "kb": kb, "was": sizes.get(i, 0), "off": i in gone, "want": i in want,
                      "programs": [n for n, _ in sorted((got[2] if got else {}).items(), key=lambda v: -v[1])][:6]})
    items.sort(key=lambda r: -max(r["kb"], r["was"]))
    rest = lambda kind: sorted(([k[1], v[0] + v[1]] for k, v in sums.items() if k[0] == kind and v[0] + v[1] >= 2048), key=lambda r: -r[1])
    out = {"ok": True, "items": items, "his": rest("his"), "needed": rest("needed"), "other": rest("other")[:15], "note": state.get("note") or ""}
    out.update(_meminfo())
    return out


def choose(off):
    """Write down what is to be off from the next start of the TX1 on."""
    if not isinstance(off, list) or any(i not in IDS for i in off):
        return {"ok": False, "error": "He doesn't know that program."}
    now = look()
    rows = dict((r["id"], r) for r in now["items"])
    for i in off:
        if i in rows and rows[i]["blocked"] and not rows[i]["off"]:
            return {"ok": False, "error": "%s: %s" % (rows[i]["name"], rows[i]["blocked"])}
    wish = {"off": off, "at": time.time(), "kb": dict((i, (rows.get(i) or {}).get("kb") or (rows.get(i) or {}).get("was") or 0) for i in off)}
    if "desktop" in off:
        wish["network"] = network()[0]
    try:
        _save(_wish(), wish)
    except (OSError, IOError) as e:
        return {"ok": False, "error": "It could not be saved: %s" % e}
    return {"ok": True}


# ------------------------------------------------------------ as root, at power on

def _offline_without_user(uuids):
    """Looks at the files, because NetworkManager may not run yet."""
    found = 0
    try:
        for n in os.listdir(CONNECTIONS):
            with open(os.path.join(CONNECTIONS, n), errors="replace") as f:
                text = f.read()
            if any(re.search(r"(?m)^uuid=%s\s*$" % re.escape(str(u)), text) for u in uuids):
                found += 1
                if re.search(r"(?m)^permissions=[ \t]*[^\s]", text) or re.search(r"(?m)^psk-flags=[ \t]*[1-9]", text):
                    return True
    except (OSError, IOError):
        return True
    return not found


def _switch_off(i, units):
    """Returns what has to be done to undo it."""
    undo = []
    if i == "desktop":
        code, was = _said("systemctl", "get-default")
        if was != "graphical.target":
            was = ""
        else:
            _said("systemctl", "set-default", "multi-user.target")
        _said("systemctl", "--no-block", "stop", "display-manager.service")
        return [["default", was]]
    for u in units:
        _, how = _said("systemctl", "is-enabled", u)
        if how == "enabled":
            _said("systemctl", "disable", u)
            undo.append(["enable", u])
        elif how in ("static", "indirect"):         # something else starts it, so forbid it
            _said("systemctl", "mask", u)
            undo.append(["unmask", u])
        if how:
            _said("systemctl", "--no-block", "stop", u)
    return undo


def _switch_on(undo):
    for what, u in undo:
        if what == "default":
            if u:
                _said("systemctl", "set-default", u)
            _said("systemctl", "--no-block", "start", "display-manager.service")
        else:
            _said("systemctl", what, u)
            if what == "enable":
                _said("systemctl", "--no-block", "start", u)


def apply(data):
    wish, state = _json(_wish(data)), _json(STATE)
    if not wish or wish.get("at") == state.get("at"):
        return
    off = [i for i in wish.get("off") or [] if i in IDS]
    done, note = dict(state.get("done") or {}), ""
    if "desktop" in off and "desktop" not in done and _offline_without_user(wish.get("network") or []):
        off.remove("desktop")
        note = "The desktop stayed on, because the Wi-Fi would not work without it."
    for i in [i for i in list(done) if i not in off]:
        _switch_on(done.pop(i))
    fresh = [c for c in CATALOG if c[0] in off and c[0] not in done]
    for c in fresh:
        done[c[0]] = _switch_off(c[0], c[2])
        _save(STATE, {"at": None, "done": done, "note": note})      # in case the power goes now
    _save(STATE, {"at": wish.get("at"), "done": done, "note": note})
    os.chmod(STATE, 0o644)
    if any(c[0] == "desktop" for c in fresh):
        _said("systemd-run", "--on-active=%d" % NET_WAIT_S, sys.executable, os.path.abspath(__file__), "check-network")
    print("Switched off on the TX1: %s" % (", ".join(done) or "nothing"))


def check_network():
    """A few minutes after the desktop went: is he still on the network?"""
    code, text = _said("ip", "route", "show", "default")
    state = _json(STATE)
    if text or code or "desktop" not in (state.get("done") or {}):
        return
    _switch_on(state["done"].pop("desktop"))
    state["note"] = "The desktop is back on, because he had no network without it."
    _save(STATE, state)
    os.chmod(STATE, 0o644)


if __name__ == "__main__":
    if sys.argv[1:2] == ["apply"] and len(sys.argv) == 3:
        apply(sys.argv[2])
    elif sys.argv[1:] == ["check-network"]:
        check_network()
    else:
        print(json.dumps(look(), indent=1))
