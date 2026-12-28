#!/usr/bin/env python3
"""The Wi-Fi networks he knows: add, change, forget, connect. Settings card "Wi-Fi" on his page. Python 3.6, standard library.

NetworkManager keeps them (nmcli). He has no root rights: "run.sh autostart refresh", which his service runs as root when the
TX1 powers on, lets his user change these settings and nothing else ("wifi.py permit <user>").
Keys go in and never come out again: his page has no login at home. They are saved for the whole TX1, so they also work
when nobody is logged in on its screen.
Connecting to another one cuts everybody off for a moment, so it runs by itself, and if it doesn't work he goes back.
Test: test_wifi.py"""
import json
import os
import pwd
import re
import socket
import struct
import subprocess
import sys
import threading
import time

ROUTES = os.environ.get("TWISTY_ROUTES", "/proc/net/route")
ETC = os.environ.get("TWISTY_ETC", "/etc")
POLKIT = os.environ.get("TWISTY_POLKIT", "/etc/polkit-1")
ACTIONS = ["org.freedesktop.NetworkManager." + a for a in ("settings.modify.system", "settings.modify.own", "network-control", "enable-disable-wifi", "wifi.scan")]
TYPE, SEC = "802-11-wireless", "802-11-wireless-security"
UP_S, ROUTE_S, LOOK_S = 45, 15, 10.0
GRANTED = os.environ.get("TWISTY_GRANTED", "/run/twisty-wifi")      # what permit() did since power on
NOT_YET = "He may not change this yet. Restart the TX1 once, after that it works."


def not_yet():
    """Why he may not. After a restart that did not help, not the same advice again."""
    try:
        with open(GRANTED) as f:
            why = f.read().strip()
    except OSError:
        return NOT_YET
    return "He may not change this: he was given the right when the TX1 started, but the system still refuses. Tell Claude: \"%s\"." % (why or "granted")


class Problem(Exception):
    pass


def _nm(*args, **more):
    """Returns the output of nmcli. Raises Problem. Never prints what it was called with, there may be a key in it."""
    try:
        p = subprocess.run(("nmcli",) + args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=more.get("timeout", 20), env=dict(os.environ, LC_ALL="C.UTF-8", LANGUAGE="C"))
    except OSError:
        raise Problem("There is no NetworkManager on this computer.")
    except subprocess.TimeoutExpired:
        raise Problem("NetworkManager doesn't answer.")
    if p.returncode:
        why = " ".join(p.stderr.decode("utf-8", "replace").split())
        if re.search(r"not authorized|insufficient privileges|permission", why, re.I):
            raise Problem(not_yet())
        raise Problem(re.sub(r"^Error: ", "", why)[:200] or "NetworkManager refused that.")
    return p.stdout.decode("utf-8", "replace")


def _cells(line):
    """A line of nmcli -t: cells with : between them, and \\: for one inside."""
    return [re.sub(r"\\(.)", r"\1", c) for c in re.findall(r"(?:^|:)((?:\\.|[^:\\])*)", line)]


def route():
    """(device, gateway) of the way out, or None"""
    best = None
    try:
        with open(ROUTES) as f:
            for line in f.read().splitlines()[1:]:
                c = line.split()
                if len(c) > 7 and c[1] == "00000000" and int(c[3], 16) & 2 and (best is None or int(c[6]) < best[0]):
                    best = (int(c[6]), c[0], socket.inet_ntoa(struct.pack("<L", int(c[2], 16))))
    except (OSError, ValueError):
        return None
    return best and best[1:]


def address():
    """His own address in the network he is in. Sends nothing."""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("192.0.2.1", 9))
        return s.getsockname()[0]
    except OSError:
        return ""
    finally:
        s.close()


def allowed():
    try:
        for line in _nm("-t", "-f", "PERMISSION,VALUE", "general", "permissions").splitlines():
            if line.startswith(ACTIONS[0] + ":"):
                return line.endswith(":yes")
    except Problem:
        pass
    return False


def around():
    """{ssid: {signal, lock}} of the networks in reach. lock: "key", "" (open), or "other": a kind that he can't use"""
    out = {}
    for line in _nm("-t", "-f", "SSID,SIGNAL,SECURITY", "device", "wifi", "list").splitlines():
        c = _cells(line)
        if len(c) < 3 or not c[0]:
            continue
        kind = c[2].upper()
        lock = "other" if "802.1X" in kind or kind == "WPA3" else "key" if "WPA" in kind else "other" if "WEP" in kind else ""
        signal = int(c[1]) if c[1].isdigit() else 0
        if c[0] not in out or signal > out[c[0]]["signal"]:
            out[c[0]] = {"signal": signal, "lock": lock}
    return out


def saved():
    """[{id, ssid, key, personal, hidden, active}]. personal: works only while somebody is logged in on his screen."""
    active = set(c[0] for c in map(_cells, _nm("-t", "-f", "UUID,TYPE", "connection", "show", "--active").splitlines()) if len(c) > 1 and c[1] in (TYPE, "wifi"))
    out = []
    for line in _nm("-t", "-f", "UUID,TYPE", "connection", "show").splitlines():
        c = _cells(line)
        if len(c) < 2 or c[1] not in (TYPE, "wifi"):
            continue
        fields = ",".join((TYPE + ".ssid", TYPE + ".mode", TYPE + ".hidden", "connection.permissions", SEC + ".key-mgmt", SEC + ".psk-flags"))
        try:
            got = dict(r.split(":", 1) for r in _nm("-t", "-f", fields, "connection", "show", c[0]).splitlines() if ":" in r)
        except Problem:
            continue                                # it was just deleted
        get = lambda k: "" if (got.get(k) or "").strip() == "--" else (got.get(k) or "").strip()
        if get(TYPE + ".mode") not in ("", "infrastructure"):
            continue
        out.append({"id": c[0], "ssid": got.get(TYPE + ".ssid") or "", "key": get(SEC + ".key-mgmt"), "hidden": get(TYPE + ".hidden") == "yes", "active": c[0] in active,
                    "personal": bool(get("connection.permissions")) or (get(SEC + ".key-mgmt") == "wpa-psk" and not re.match(r"(0|$)", get(SEC + ".psk-flags")))})
    return sorted(out, key=lambda n: (not n["active"], n["ssid"].lower()))


def clean_ssid(ssid):
    ssid = ssid if isinstance(ssid, str) else ""
    if not 1 <= len(ssid.encode("utf-8", "replace")) <= 32 or re.search(r"[\x00-\x1f\x7f]", ssid):
        raise Problem("The name of a network has 1 to 32 characters.")
    return ssid


def clean_key(key):
    key = key if isinstance(key, str) else ""
    if key and not re.match(r"^([\x20-\x7e]{8,63}|[0-9a-fA-F]{64})\Z", key):
        raise Problem("A Wi-Fi key has 8 to 63 characters: letters, digits and the usual signs.")
    return key


class Wifi(object):
    def __init__(self):
        self.busy, self.note, self.changed = "", "", []        # changed: functions to call when he is in another network
        self._lock, self._stop, self._seen, self._seen_at, self._name = threading.RLock(), threading.Event(), None, -1e6, ""
        self.name, self._called = lambda: "", None         # name: what he is called on his page

    def start(self):
        t = threading.Thread(target=self._watch, name="wifi")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._stop.set()

    # ------------------------------------------------------------ what there is
    def state(self, fresh=False):
        with self._lock:
            if fresh or self._seen is None or time.monotonic() - self._seen_at > LOOK_S:
                try:
                    near, nets = around(), saved()
                    for n in nets:
                        n["signal"] = near.get(n["ssid"], {}).get("signal")
                    known = set(n["ssid"] for n in nets)
                    can = allowed()
                    self._seen = {"ok": True, "can": can, "why": "" if can else not_yet(), "restart": not can and not os.path.exists(GRANTED), "networks": nets, "near": sorted([dict(v, ssid=k) for k, v in near.items() if k not in known], key=lambda v: -v["signal"])[:30]}
                    self._name = next((n["ssid"] for n in nets if n["active"]), "")
                except Problem as e:
                    self._seen = {"ok": False, "error": str(e), "can": False, "networks": [], "near": []}
                self._called = by_name(self.name())
                self._seen_at = time.monotonic()
            way = route()
            return dict(self._seen, by_name=self._called, busy=self.busy, note=self.note, address=address() if way else "", cable=bool(way) and way[0].startswith(("eth", "en", "usb")))

    def where(self):
        """(name of the Wi-Fi, address), from what is known already"""
        return self._name, address() if route() else ""

    # ------------------------------------------------------------ changing it
    def act(self, data):
        """Returns None or what is wrong."""
        what = data.get("do")
        try:
            with self._lock:
                if self.busy:
                    return "Wait a moment. " + self.busy
                if what == "look":
                    try:
                        _nm("device", "wifi", "rescan")
                        time.sleep(4)
                    except Problem as e:
                        if str(e) == not_yet():
                            raise                   # otherwise: it has just looked by itself
                elif what == "save":
                    self._save(clean_ssid(data.get("ssid")), clean_key(data.get("key")), data.get("hidden") is True)
                elif what in ("forget", "connect"):
                    nets = saved()
                    n = next((n for n in nets if n["id"] == data.get("id")), None)
                    if n is None:
                        return "He doesn't know that network any more."
                    if what == "forget":
                        if n["active"]:
                            return "He is on this one now. Connect him to another one first."
                        _nm("connection", "delete", "uuid", n["id"])
                    else:
                        self._connect(n, next((o for o in nets if o["active"]), None))
                else:
                    return "He doesn't know what that means."
                self._seen = None
        except Problem as e:
            return str(e)
        return None

    def _save(self, ssid, key, hidden):
        kind = around().get(ssid, {}).get("lock")
        if kind == "other":
            raise Problem("This network asks for more than a key, or for a kind of key that he can't use.")
        if kind == "key" and not key:
            raise Problem("This network needs its key.")
        if kind == "" and key:
            raise Problem("This network is open. Leave the key empty.")
        old = [n for n in saved() if n["ssid"] == ssid]
        rest = ["connection.permissions", "", "connection.autoconnect", "yes", TYPE + ".hidden", "yes" if hidden or any(n["hidden"] for n in old) else "no"]
        if key:
            rest += [SEC + ".key-mgmt", "wpa-psk", SEC + ".psk", key, SEC + ".psk-flags", "0"]
        if old:
            if not key:
                raise Problem("He knows this network already. Type its new key.")
            if old[0]["key"] not in ("", "wpa-psk"):
                raise Problem("This network was set up in another way than with a key, so it is left alone.")
            _nm("connection", "modify", "uuid", old[0]["id"], *rest)
        else:
            _nm("connection", "add", "type", "wifi", "con-name", ssid, "ifname", "*", "ssid", ssid, "--", *rest)
        self.note = "Saved. He joins %s by himself when it is in reach and he has no other." % ssid

    def _connect(self, n, before):
        if not n["active"] and not n["hidden"] and n["ssid"] not in around():
            raise Problem("%s is not in reach here. He joins it by himself where it is." % n["ssid"])
        if not allowed():
            raise Problem(not_yet())
        self.busy, self.note = "He is changing to %s." % n["ssid"], ""
        t = threading.Thread(target=self._go, args=(n, before), name="wifi-change")
        t.daemon = True
        t.start()

    def _go(self, n, before):
        self._stop.wait(1.0)                        # so that the answer still gets out
        note = ""
        try:
            why = self._up(n)
            note = "He is on %s now." % n["ssid"]
            if why:
                note = "! He could not get onto %s: %s" % (n["ssid"], why)
                if before and before["id"] != n["id"]:
                    back = self._up(before)
                    note += " He went back to %s." % before["ssid"] if not back else " Going back to %s did not work at once either, he keeps trying." % before["ssid"]
        except Exception as e:
            note = "! It failed: %s" % str(e)[:100]
        finally:
            self.note, self.busy, self._seen_at = note, "", -1e6

    def _up(self, n):
        """Returns None or why it didn't work."""
        try:
            _nm("--wait", str(UP_S), "connection", "up", "uuid", n["id"], timeout=UP_S + 15)
        except Problem as e:
            return "the key is probably wrong." if re.search(r"[Ss]ecrets", str(e)) else str(e).rstrip(".") + "."
        end = time.monotonic() + ROUTE_S
        while time.monotonic() < end:
            if route():
                return None
            time.sleep(0.5)
        return "it gave him no way out."

    # ------------------------------------------------------------ being somewhere else
    def _watch(self):
        was = None
        while not self._stop.is_set():
            now = (route(), address()) if route() else None
            if now != was:
                self._seen_at = -1e6
                if now:
                    self.state(fresh=True)
                    for f in list(self.changed):
                        try:
                            f()
                        except Exception as e:
                            print("[wifi] %r" % e)
                was = now
            self._stop.wait(3.0)


WIFI = Wifi()


# ------------------------------------------------------------ as root, at power on

def _avahi(what, *more):
    """Asks the service that answers for his name in the network. None if it isn't there or refuses."""
    try:
        p = subprocess.run(["busctl", "--system", "--timeout=5", "call", "org.freedesktop.Avahi", "/", "org.freedesktop.Avahi.Server", what] + list(more),
                           stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=8)
        return p.stdout.decode("utf-8", "replace").strip() if p.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def host_of(name):
    """His name as a computer in a network has it: "Twisty 2" is twisty-2. Empty if nothing is left of it."""
    out = re.sub(r"[^a-z0-9]+", "-", str(name or "").lower()).strip("-")[:40].strip("-")
    return "" if out in ("localhost", "local") else out


def by_name(name=""):
    """How to reach him without knowing his address, in the same network: {"host": "name.local", "user", "soon"}, or None.
    name: what he is called on his page. soon: the host he gets from that at the next power on, if it is another one."""
    got = re.match(r'^s "([A-Za-z0-9-]+)"$', _avahi("GetHostName") or "")
    if not got:
        return None
    # Two with one name in a network: the second is announced as name-2
    now, want = got.group(1).lower(), host_of(name)
    try:
        return {"host": now + ".local", "user": pwd.getpwuid(os.getuid()).pw_name, "soon": want + ".local" if want and not re.match(r"^%s(-\d+)?$" % want, now) else ""}
    except KeyError:
        return None


def take_name(folder):
    """As root, at power on: the computer is called what he is called on his page, so ssh and his page follow when that changes."""
    try:
        with open(os.path.join(folder, "map_share.json"), encoding="utf-8") as f:
            want = host_of(json.load(f).get("robot_id"))
        if not want:
            return
        hosts, name = os.path.join(ETC, "hosts"), os.path.join(ETC, "hostname")
        with open(name) as f:
            had = f.read().strip()
        if had != want:
            with open(hosts, encoding="utf-8") as f:
                lines = f.read().rstrip("\n").split("\n")
            # Without its name in here sudo complains. The old one counts until the TX1 restarts
            lines = [l for l in lines if not re.match(r"127\.0\.1\.1\s", l)] + ["127.0.1.1\t%s %s" % (want, had) if had else "127.0.1.1\t" + want]
            for path, text in ((hosts, "\n".join(lines) + "\n"), (name, want + "\n")):
                with open(path + ".new", "w", encoding="utf-8") as f:
                    f.write(text)
                os.chmod(path + ".new", 0o644)
                os.replace(path + ".new", path)
        if _avahi("GetHostName") != 's "%s"' % want:
            _avahi("SetHostName", "s", want)
        print("His name in the network: %s.local" % want)
    except (OSError, ValueError, AttributeError) as e:
        print("Name in the network: %s" % e)


def permit(user):
    """Lets this user change Wi-Fi settings without a password. Both ways of saying it: Ubuntu 18.04 reads the first."""
    if not re.match(r"^[a-z_][a-z0-9_-]{0,31}\Z", user) or user == "root":
        return
    old = "[Twisty changes the Wi-Fi]\nIdentity=unix-user:%s\nAction=%s\nResultAny=yes\nResultInactive=yes\nResultActive=yes\n" % (user, ";".join(ACTIONS))
    new = "// Twisty changes the Wi-Fi\npolkit.addRule(function(action, subject) {\n  if (subject.user == \"%s\" && [%s].indexOf(action.id) >= 0) return polkit.Result.YES;\n});\n" % (user, ", ".join('"%s"' % a for a in ACTIONS))
    done = []
    for folder, name, text in ((os.path.join(POLKIT, "localauthority", "50-local.d"), "twisty-wifi.pkla", old), (os.path.join(POLKIT, "rules.d"), "50-twisty-wifi.rules", new)):
        path = os.path.join(folder, name)
        try:
            if not os.path.isdir(folder):
                continue
            if os.path.exists(path):
                with open(path) as f:
                    if f.read() == text:
                        done.append(name)
                        continue
            with open(path + ".new", "w") as f:
                f.write(text)
            os.chmod(path + ".new", 0o644)
            os.replace(path + ".new", path)
            done.append(name)
        except OSError as e:
            done.append(str(e))
            print("Wi-Fi permission: %s" % e)
    try:
        with open(GRANTED, "w") as f:
            f.write("; ".join(done) or "no polkit folder in %s" % POLKIT)
        os.chmod(GRANTED, 0o644)
    except OSError as e:
        print("Wi-Fi permission: %s" % e)


if __name__ == "__main__":
    if sys.argv[1:2] == ["permit"] and len(sys.argv) == 3:
        permit(sys.argv[2])
    elif sys.argv[1:2] == ["name"] and len(sys.argv) == 3:
        take_name(sys.argv[2])
