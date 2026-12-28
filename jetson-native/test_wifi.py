#!/usr/bin/env python3
"""wifi.py against a made-up nmcli that behaves like NetworkManager as far as it is used."""
import json
import os
import stat
import subprocess
import sys
import tempfile
import time

T, HERE = tempfile.mkdtemp(), os.path.dirname(os.path.abspath(__file__))
os.makedirs(T + "/bin")
os.environ.update(TWISTY_ROUTES=T + "/route", TWISTY_POLKIT=T + "/polkit", TWISTY_GRANTED=T + "/granted", PATH=T + "/bin:" + os.environ["PATH"], NM=T + "/nm.json")
ROUTE = "Iface\tDestination\tGateway\tFlags\tRefCnt\tUse\tMetric\tMask\nwlan0\t00000000\t%s\t0003\t0\t0\t600\t00000000\t0\t0\t0\nwlan0\t0000A8C0\t00000000\t0001\t0\t0\t600\t00FFFFFF\t0\t0\t0\n"
with open(T + "/bin/nmcli", "w") as f:
    f.write("#!%s\n" % sys.executable + r'''
import json, os, sys, time
P, a = os.environ["NM"], sys.argv[1:]
d = json.load(open(P)); esc = lambda t: t.replace("\\", "\\\\").replace(":", "\\:")
def end(code=0, why=""):
    json.dump(d, open(P, "w")); sys.stderr.write(why); sys.exit(code)
fields = a[a.index("-f") + 1].split(",") if "-f" in a else []
cmd = [x for x in a if x not in ("-t",)]
if "-f" in cmd: i = cmd.index("-f"); del cmd[i:i + 2]
if "--wait" in cmd: i = cmd.index("--wait"); del cmd[i:i + 2]
d["log"].append(cmd)
if cmd == ["general", "permissions"]:
    print("org.freedesktop.NetworkManager.wifi.scan:yes\norg.freedesktop.NetworkManager.settings.modify.system:" + ("yes" if d["may"] else "auth")); end()
if cmd == ["device", "wifi", "list"]:
    for s in d["near"]: print(":".join(esc(str(x)) for x in s))
    end()
if cmd == ["device", "wifi", "rescan"]: end(1, "Error: Scanning not allowed immediately following previous scan.")
c = d["cons"]
if cmd[:2] == ["connection", "show"]:
    if len(cmd) == 2 or cmd[2] == "--active":
        for u, v in c.items():
            if len(cmd) == 2 or u == d["on"] or v.get("TYPE"): print(u + ":" + v.get("TYPE", "802-11-wireless"))
        end()
    for k in fields: print(k + ":" + c[cmd[2]].get(k, ""))
    end()
if not d["may"]: end(1, "Error: Failed to add connection: Insufficient privileges.")
def put(v, rest):
    for k, x in zip(rest[::2], rest[1::2]): v[k] = x
if cmd[:2] == ["connection", "add"]:
    i = cmd.index("--"); v = {"802-11-wireless.ssid": cmd[cmd.index("ssid") + 1], "802-11-wireless.mode": "infrastructure"}
    put(v, cmd[i + 1:]); c["u%d" % (len(c) + 1)] = v; end()
if cmd[:3] == ["connection", "modify", "uuid"]: put(c[cmd[3]], cmd[4:]); end()
if cmd[:3] == ["connection", "delete", "uuid"]: del c[cmd[3]]; end()
if cmd[:3] == ["connection", "up", "uuid"]:
    v = c[cmd[3]]; time.sleep(0.2)
    want = d["keys"].get(v["802-11-wireless.ssid"])
    d["on"] = ""; open(os.environ["TWISTY_ROUTES"], "w").write("")
    if want != v.get("802-11-wireless-security.psk", ""): end(4, "Error: Connection activation failed: Secrets were required, but not provided.")
    d["on"] = cmd[3]
    if want != "nowayout!": open(os.environ["TWISTY_ROUTES"], "w").write(d["route"] % ("0101A8C0" if cmd[3] == "u1" else "0100000A"))
    end()
end(2, "Error: what?")
''')
os.chmod(T + "/bin/nmcli", 0o755)


def nm(**new):
    with open(T + "/nm.json") as f:
        d = json.load(f)
    if new:
        d.update(new)
        with open(T + "/nm.json", "w") as f:
            json.dump(d, f)
    return d


SEC = "802-11-wireless-security"
home = {"802-11-wireless.ssid": "Home: 1", "802-11-wireless.mode": "infrastructure", SEC + ".key-mgmt": "wpa-psk", SEC + ".psk": "homehome", SEC + ".psk-flags": "1", "connection.permissions": "user:nvidia"}
with open(T + "/nm.json", "w") as f:
    json.dump({"may": False, "on": "u1", "route": ROUTE, "log": [], "cons": {"u1": home, "u2": {"TYPE": "bridge"}}, "keys": {"Home: 1": "homehome", "Shop": "shopshop", "Dead": "nowayout!"},
               "near": [["Home: 1", 80, "WPA2"], ["Home: 1", 30, "WPA2"], ["Shop", 55, "WPA1 WPA2"], ["", 90, "WPA2"], ["Office", 60, "WPA2 802.1X"], ["Cafe", 20, ""], ["Dead", 50, "WPA2"], ["New", 40, "WPA3"]]}, f)
with open(T + "/route", "w") as f:
    f.write(ROUTE % "0101A8C0")
import wifi

wifi.ROUTE_S = 1
good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def wait(test, s=8):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.05)
    return False


w = wifi.WIFI
con = lambda ssid: next((v for v in nm()["cons"].values() if v.get("802-11-wireless.ssid") == ssid), {})
uid = lambda ssid: next(n["id"] for n in w.state(True)["networks"] if n["ssid"] == ssid)

s = w.state()
check("what he knows", [(n["ssid"], n["active"], n["signal"], n["personal"]) for n in s["networks"]] == [("Home: 1", True, 80, True)], s)
check("what is in reach", [(n["ssid"], n["lock"]) for n in s["near"]] == [("Office", "other"), ("Shop", "key"), ("Dead", "key"), ("New", "other"), ("Cafe", "")], s["near"])
check("the way out", wifi.route() == ("wlan0", "192.168.1.1"), wifi.route())
check("not allowed yet: he says what to do", not s["can"] and s["restart"] and "Restart" in s["why"] and "Restart the TX1" in (w.act({"do": "save", "ssid": "Shop", "key": "shopshop"}) or ""))
nm(may=True)
open(T + "/granted", "w").write("twisty-wifi.pkla")
check("after the restart, not the same advice again", wifi.not_yet() != wifi.NOT_YET and "twisty-wifi.pkla" in wifi.not_yet())
os.remove(T + "/granted")
check("then he may", w.state(True)["can"])

for what, d in (("no name", {"ssid": ""}), ("a long name", {"ssid": "x" * 33}), ("a line break", {"ssid": "a\nb"}), ("a short key", {"ssid": "Shop", "key": "1234567"}), ("a strange key", {"ssid": "Shop", "key": "12345678\n"}),
                ("no key for a locked one", {"ssid": "Shop", "key": ""}), ("a user name needed", {"ssid": "Office", "key": "12345678"}), ("a key for an open one", {"ssid": "Cafe", "key": "12345678"}), ("nothing", {})):
    check("refused: " + what, w.act(dict(d, do="save")) and len(nm()["cons"]) == 2)
check("a network that is in reach", w.act({"do": "save", "ssid": "Shop", "key": "wrongkey"}) is None and con("Shop")[SEC + ".psk"] == "wrongkey" and con("Shop")["connection.permissions"] == "" and con("Shop")[SEC + ".psk-flags"] == "0", nm()["cons"])
check("one for later, with a strange name", w.act({"do": "save", "ssid": "--Far away's $(net)", "key": "abc defgh", "hidden": True}) is None and con("--Far away's $(net)").get("802-11-wireless.hidden") == "yes")
check("an open one", w.act({"do": "save", "ssid": "Cafe", "key": ""}) is None and SEC + ".psk" not in con("Cafe"))
check("saving disconnects nobody", nm()["on"] == "u1" and not any(c[:2] == ["connection", "up"] for c in nm()["log"]))
check("keys are never shown", "wrongkey" not in json.dumps(w.state(True)) and "wrongkey" not in w.note)
check("the key of the network he is on, typed again: it works without a login", w.act({"do": "save", "ssid": "Home: 1", "key": "homehome"}) is None and not w.state(True)["networks"][0]["personal"] and len([1 for v in nm()["cons"].values() if v.get("802-11-wireless.ssid") == "Home: 1"]) == 1)

moved = []
w.changed.append(lambda: moved.append(w.where()[0]))
w.start()
wait(lambda: moved)
check("not the one that is in use", "on this one" in w.act({"do": "forget", "id": "u1"}) and w.act({"do": "forget", "id": "nonsense"}))
check("nor to one that is not here", "not in reach" in (w.act({"do": "connect", "id": "u2"}) or "") or "doesn't know" in w.act({"do": "connect", "id": "u2"}))
check("a wrong key: he goes back", w.act({"do": "connect", "id": uid("Shop")}) is None and w.state()["busy"] and wait(lambda: not w.busy) and nm()["on"] == "u1" and "key is probably wrong" in w.note and "went back to Home: 1" in w.note, w.note)
check("one thing at a time", w.act({"do": "save", "ssid": "Shop", "key": "shopshop"}) is None and w.act({"do": "connect", "id": uid("Shop")}) is None and "Wait" in w.act({"do": "forget", "id": "u1"}))
check("the right key: he is there", wait(lambda: not w.busy) and w.note == "He is on Shop now." and w.state()["networks"][0]["ssid"] == "Shop", w.note)
check("the others hear that he moved", wait(lambda: moved and moved[-1] == "Shop"), moved)
w.act({"do": "save", "ssid": "Dead", "key": "nowayout!"})
check("a network that leads nowhere: he goes back", w.act({"do": "connect", "id": uid("Dead")}) is None and wait(lambda: not w.busy) and w.state()["networks"][0]["ssid"] == "Shop" and "no way out" in w.note, w.note)
check("forget", w.act({"do": "forget", "id": uid("Cafe")}) is None and not con("Cafe"))
check("look around", w.act({"do": "look"}) is None)
w.stop()

# ---- the permission, as root at power on
for d in ("/polkit/localauthority/50-local.d", "/polkit/rules.d"):
    os.makedirs(T + d)
check("nobody answers for his name: it isn't promised", wifi.by_name("Twisty") is None)
with open(T + "/bin/busctl", "w") as f:
    f.write("""#!/bin/bash
case "$*" in *GetHostName*) echo "s \\"$(cat %s/called)\\"";; *SetHostName*) echo "${@: -1}" > %s/called;; esac
""" % (T, T))
os.chmod(T + "/bin/busctl", 0o755)


def text(path, new=None):
    if new is not None:
        with open(T + path, "w") as f:
            f.write(new)
    with open(T + path) as f:
        return f.read()


def boot(robot):
    text("/home/map_share.json", json.dumps({"robot_id": robot, "password": "x"}))
    subprocess.check_call([sys.executable, os.path.join(HERE, "wifi.py"), "name", T + "/home"], stdout=subprocess.DEVNULL)
    return text("/called").strip(), text("/etc/hostname").strip()


os.makedirs(T + "/etc")
os.makedirs(T + "/home")
os.environ["TWISTY_ETC"] = T + "/etc"
text("/called", "ubuntu\n"), text("/etc/hostname", "ubuntu\n"), text("/etc/hosts", "127.0.0.1\tlocalhost\n127.0.1.1\tubuntu\n10.0.0.5\tprinter\n")
got = wifi.by_name("Twisty")
check("before the restart: the name of now, and the one to come", got and (got["host"], got["soon"]) == ("ubuntu.local", "twisty.local") and got["user"], got)
check("the computer takes his name", boot("Twisty") == ("twisty", "twisty"))
check("and knows it, the old one too until it restarts", text("/etc/hosts") == "127.0.0.1\tlocalhost\n10.0.0.5\tprinter\n127.0.1.1\ttwisty ubuntu\n", text("/etc/hosts"))
check("nothing more to come", wifi.by_name("Twisty")["soon"] == "")
check("another robot, another name", boot("Rover No. 2") == ("rover-no-2", "rover-no-2"))
check("no name, or none that a network takes: it stays", [boot(n) for n in ("", None, "localhost", "...", "\n")] == [("rover-no-2", "rover-no-2")] * 5)
check("nothing that isn't a name gets in there", boot("a b\n127.0.0.1 bank; $(reboot)")[1] == "a-b-127-0-0-1-bank-reboot" and "bank;" not in text("/etc/hosts"))
text("/called", "twisty-2")
check("two of one name: the one he really has", wifi.by_name("Twisty") == dict(wifi.by_name("x"), host="twisty-2.local", soon=""), wifi.by_name("Twisty"))
for user in ("root", "a;b", "nvidia"):
    subprocess.check_call([sys.executable, os.path.join(HERE, "wifi.py"), "permit", user])
with open(T + "/polkit/localauthority/50-local.d/twisty-wifi.pkla") as f:
    old = f.read()
with open(T + "/polkit/rules.d/50-twisty-wifi.rules") as f:
    new = f.read()
check("only this user, only Wi-Fi", "Identity=unix-user:nvidia\n" in old and '"nvidia"' in new and all(a.startswith("org.freedesktop.NetworkManager.") for a in old.split("Action=")[1].split("\n")[0].split(";")), old + new)
with open(T + "/granted") as f:
    said = f.read()
check("and it is noted what was done", said == "twisty-wifi.pkla; 50-twisty-wifi.rules", said)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
