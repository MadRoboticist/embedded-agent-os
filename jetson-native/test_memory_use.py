#!/usr/bin/env python3
"""memory_use.py against a made-up /proc, systemctl, nmcli and ip."""
import json
import os
import shutil
import subprocess
import sys
import tempfile

T, HERE = tempfile.mkdtemp(), os.path.dirname(os.path.abspath(__file__))
BIN, PROC, UNITS, NET = [os.path.join(T, d) for d in ("bin", "proc", "units", "net")]
for d in (BIN, PROC, UNITS, NET, T + "/data"):
    os.makedirs(d)
os.environ.update(TWISTY_PROC=PROC, TWISTY_SYSTEM_STATE=T + "/state/off.json", TWISTY_CONNECTIONS=NET, AGENT_UNIT=T + "/twisty.service", AGENT_WEIGHTS_ROOT=T + "/data", PATH=BIN + ":" + os.environ["PATH"], T=T)
import memory_use

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def write(path, text, mode=0o644):
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def said():
    try:
        with open(T + "/said") as f:
            out = f.read().splitlines()
        os.remove(T + "/said")
        return out
    except (OSError, IOError):
        return []


write(BIN + "/systemctl", """#!/bin/bash
case "$1" in
 is-enabled) cat "$T/units/$2" 2>/dev/null; exit 0 ;;
 get-default) cat "$T/default"; exit 0 ;;
 set-default) echo "$2" > "$T/default" ;;
 disable) echo disabled > "$T/units/$2" ;;
 enable) echo enabled > "$T/units/$2" ;;
esac
echo "$@" >> "$T/said"
""", 0o755)
write(BIN + "/systemd-run", '#!/bin/bash\necho "later $@" >> "$T/said"\n', 0o755)
write(BIN + "/nmcli", '#!/bin/bash\ncase "$*" in *--active) cat "$T/active" ;; *) cat "$T/perm" ;; esac\n', 0o755)
write(BIN + "/ip", '#!/bin/bash\ncat "$T/route"\n', 0o755)
write(PROC + "/meminfo", "MemTotal: 4059000 kB\nMemAvailable: 512000 kB\nSwapTotal: 8000000 kB\nSwapFree: 7000000 kB\n")


def proc(pid, name, mb, cgroup, swap=0):
    os.makedirs("%s/%d" % (PROC, pid))
    write("%s/%d/status" % (PROC, pid), "Name:\t%s\n" % name + ("VmRSS:\t%d kB\nRssAnon:\t%d kB\nRssFile:\t99999 kB\nRssShmem:\t0 kB\nVmSwap:\t%d kB\n" % (mb * 1024 + 99999, mb * 1024, swap * 1024) if mb else ""))
    write("%s/%d/cgroup" % (PROC, pid), "3:memory:/\n1:name=systemd:%s\n0::%s\n" % (cgroup, cgroup))


ME = "/system.slice/twisty-agent.service"
for p in [(2, "kthreadd", 0, "/"), (10, "python3", 300, ME), (11, "llama-server", 900, ME), (20, "gnome-shell", 200, "/user.slice/user-1000.slice/session-2.scope", 50),
          (21, "chromium", 150, "/user.slice/user-1000.slice/session-2.scope"), (22, "pulseaudio", 10, "/user.slice/user-1000.slice/user@1000.service/x.slice"), (23, "gdm3", 6, "/system.slice/gdm.service"),
          (30, "bash", 5, "/user.slice/user-1000.slice/session-7.scope"), (40, "dockerd", 60, "/system.slice/docker.service"), (41, "ModemManager", 8, "/system.slice/ModemManager.service"),
          (42, "NetworkManager", 12, "/system.slice/NetworkManager.service"), (43, "mystery", 77, "/system.slice/mystery.service"), (44, "bluetoothd", 4, "/system.slice/bluetooth.service")]:
    proc(*p)
for u, how in (("docker.service", "enabled"), ("docker.socket", "enabled"), ("containerd.service", "static"), ("ModemManager.service", "enabled"), ("bluetooth.service", "enabled")):
    write(UNITS + "/" + u, how + "\n")
write(T + "/default", "graphical.target\n")
write(T + "/active", "uu-1:802-11-wireless\nuu-9:bridge\n")
write(T + "/perm", "connection.permissions:user:someone\n802-11-wireless-security.psk-flags:1\n")
write(NET + "/Home", "[connection]\nid=Home\nuuid=uu-1\npermissions=user:someone:;\n")

m = memory_use.look(10)
r = dict((i["id"], i) for i in m["items"])
check("without the step at power on nothing can be switched off", all(i["blocked"] for i in m["items"]))
write(T + "/twisty.service", "ExecStartPre=run.sh autostart refresh\n# run.sh autostart on\nEnvironment=\"HOME=%s\"\nEnvironment=\"AGENT_WEIGHTS_ROOT=%s/data\"\n" % (T, T))
m = memory_use.look(10)
r = dict((i["id"], i) for i in m["items"])
check("only what runs is listed, the biggest first", [i["id"] for i in m["items"]] == ["desktop", "docker", "modem", "bluetooth"], [i["id"] for i in m["items"]])
check("the desktop with its programs, swap too, without shared files", r["desktop"]["kb"] == (200 + 50 + 150 + 10 + 6) * 1024 and r["desktop"]["programs"][0] == "gnome-shell", r["desktop"])
check("he himself, the system and the unknown are apart", m["his"][0] == ["llama-server", 900 * 1024] and ["Wi-Fi", 12 * 1024] in m["needed"] and [o[0] for o in m["other"]] == ["mystery", "Terminal or SSH session: bash"], (m["his"], m["other"]))
check("the Wi-Fi belongs to the desktop user: it stays", "Wi-Fi" in r["desktop"]["blocked"] and not r["desktop"]["suggest"] and not memory_use.choose(["desktop"])["ok"])
check("Bluetooth is only offered, not suggested", not r["bluetooth"]["suggest"] and r["modem"]["suggest"])
check("only from the list", not memory_use.choose(["ssh.service"])["ok"] and not memory_use.choose("desktop")["ok"] and not os.path.exists(T + "/data/system_off.json"))

# at power on
memory_use.apply(T + "/data")
check("nothing chosen, nothing done", said() == [])
check("chosen", memory_use.choose(["docker", "modem"])["ok"] and [i["want"] for i in memory_use.look(10)["items"]][1:3] == [True, True] and said() == [])
memory_use.apply(T + "/data")
s = said()
check("switched off, sockets too, and what others start is forbidden", "disable docker.socket" in s and "mask containerd.service" in s and "--no-block stop ModemManager.service" in s and not any("bluetooth" in x or "display" in x for x in s), s)
memory_use.apply(T + "/data")
check("once", said() == [])
write(T + "/data/system_off.json", json.dumps({"off": ["desktop", "docker", "modem", "ssh.service"], "at": 5, "network": ["uu-1"]}))
memory_use.apply(T + "/data")
check("as root it looks at the Wi-Fi itself", not any("default" in x or "ssh" in x for x in said()) and "stayed on" in memory_use.look(10)["note"])

write(T + "/perm", "connection.permissions:\n802-11-wireless-security.psk-flags:0\n")
write(NET + "/Home", "[connection]\nid=Home\nuuid=uu-1\npermissions=\n[wifi-security]\npsk=x\n")
check("Wi-Fi for all users: now it can go", memory_use.choose(["desktop", "docker"])["ok"])
memory_use.apply(T + "/data")
s = said()
check("the desktop is off and stays off", "set-default multi-user.target" in s and "--no-block stop display-manager.service" in s, s)
check("what was unticked is back", "enable ModemManager.service" in s and "--no-block start ModemManager.service" in s and not any("docker" in x for x in s), s)
check("he looks for the network later", any(x.startswith("later") and "check-network" in x for x in s), s)
check("its size is remembered", dict((i["id"], i["was"]) for i in memory_use.look(10)["items"])["desktop"] == 416 * 1024)
write(T + "/route", "default via 1.2.3.4\n")
memory_use.check_network()
check("network is there: it stays off", said() == [])
write(T + "/route", "")
memory_use.check_network()
s = said()
check("no network: the desktop comes back", "set-default graphical.target" in s and "--no-block start display-manager.service" in s and "back on" in memory_use.look(10)["note"], s)
memory_use.apply(T + "/data")
check("and is not switched off again by itself", said() == [])
memory_use.choose([])
memory_use.apply(T + "/data")
s = said()
check("everything back", "enable docker.service" in s and "unmask containerd.service" in s, s)

# through the service's own step
memory_use.choose(["modem"])
R = T + "/repo/jetson-native"
os.makedirs(R)
for f in ("run.sh", "memory_use.py"):
    shutil.copy(HERE + "/" + f, R)
env = dict((k, v) for k, v in os.environ.items() if k != "AGENT_WEIGHTS_ROOT")
if os.getuid() == 0:
    subprocess.call(["timeout", "30", "bash", R + "/run.sh", "autostart", "refresh"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    s = said()
    check("his service does it at power on, with the data folder of the service file", "disable ModemManager.service" in s, s)
shutil.rmtree(T, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
