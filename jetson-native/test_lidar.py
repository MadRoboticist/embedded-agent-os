#!/usr/bin/env python3
"""The laser scanner against a stand-in that speaks its protocol. No hardware."""
import math
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
os.environ.pop("LIDAR_PORT", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import lidar

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def wait(test, timeout=6):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


def point(start, angle, dist, quality=15):
    """Five bytes, as in sl_lidar_cmd.h."""
    q6, q2 = int(round(angle * 64)), int(round(dist * 4000))
    return bytes([quality << 2 | (1 if start else 2), (q6 & 127) << 1 | 1, q6 >> 7, q2 & 255, q2 >> 8])


def room(angle):
    """A wall 2 m in front (0 degrees), 1 m to the right, 3 m behind, 4 m to the left."""
    s, c = math.sin(math.radians(angle)), math.cos(math.radians(angle))
    return min([2 / c] if c > 1e-9 else [3 / -c] if c < -1e-9 else [99]) if abs(s) < 1e-9 else min(
        (1 / s if s > 0 else 4 / -s), (2 / c if c > 1e-9 else 3 / -c if c < -1e-9 else 99))


TURN = b"".join(point(a == 0, a, room(a)) for a in range(360))
MADE = []


class Fake(object):
    silent = stall = False
    fault = 0

    def __init__(self, port):
        self.out, self.got, self.scanning, self.pwm, self.dtr, self.open, self.at = b"", [], False, 0, True, True, 0
        MADE.append(self)

    def reset_input_buffer(self):
        self.out = b""

    def write(self, data):
        self.got.append(data)
        if self.silent:
            return
        head = lambda size, kind, mode=0: b"\xa5\x5a" + (size | mode << 30).to_bytes(4, "little") + bytes([kind])
        code = data[1]
        if len(data) > 2:
            check_sum = 0
            for b in data:
                check_sum ^= b
            assert check_sum == 0 and data[2] == len(data) - 4, data
        if code == 0x50:
            self.out += head(20, 0x04) + bytes([0x28, 25, 1, 5]) + bytes(16)
        elif code == 0x52:
            self.out += head(3, 0x06) + bytes([self.fault, 7, 0])
        elif code == 0xFF:
            self.out += head(4, 0xFF) + b"\1\0\0\0"
        elif code == 0xF0:
            self.pwm = data[3] | data[4] << 8
        elif code == 0x20:
            self.out += head(5, 0x81, 1)
            self.scanning = True
        elif code == 0x25:
            self.scanning = False

    def read(self, n):
        if self.out:
            data, self.out = self.out[:n], self.out[n:]
            return data
        time.sleep(0.005)
        if not self.scanning or self.stall or not self.pwm:
            return b""
        data = (TURN + TURN)[self.at:self.at + n]
        self.at = (self.at + n) % len(TURN)
        return data

    def close(self):
        self.open = False


p = lidar.Points()
turns = p.feed(TURN) + p.feed(TURN[:700]) + p.feed(TURN[700:]) + p.feed(TURN[:5])
check("a turn arrives whole", len(turns) == 2 and len(turns[0]) == 360 and abs(turns[1][90][1] - 1) < 0.001 and turns[1][90][0] == 90, [len(t) for t in turns])
p = lidar.Points()
turns = p.feed(TURN[3:] + TURN[:333] + TURN[335:] + TURN * 2)
check("lost bytes cost a few points, not the scan", len(turns) >= 2 and len(turns[-1]) == 360 and all(len(t) > 330 for t in turns), [len(t) for t in turns])
check("no echo gives no point", all(d > 0 for t in lidar.Points().feed((point(True, 0, 0) + TURN[5:]) * 3) for _, d in t))

port = ["/dev/x"]
l = lidar.Lidar(Fake, lambda: port[0])
check("it starts out where it sits on him, on the cover behind the wheels", abs(l.set["ahead"] + 0.406) < 0.01 and abs(l.set["height"] - 0.457) < 0.01)
l.change({"ahead": 0.0})
l.start()
time.sleep(0.2)
check("off until switched on", not MADE and l.state()["on"] is False and l.state()["dots"] == [])
l.change({"on": True})
check("it scans", wait(lambda: l.state()["ok"]), l.state()["note"])
s, m = l.state(), MADE[-1]
near = lambda x, y: any(abs(a - x) < 0.03 and abs(b - y) < 0.03 for a, b, _ in l.state()["dots"])
check("model and motor", s["model"] == "A2M8, firmware 1.25" and m.pwm == 660 and m.dtr is False, (s["model"], m.pwm))
check("right is right and front is front", near(0, 2) and near(1, 0) and near(0, -3) and near(-4, 0), s["dots"][:5])
l.change({"turn": 90})
check("turned a quarter to the right", near(2, 0) and near(0, -1))
l.change({"turn": 0, "flip": True})
check("upside down", near(-1, 0) and near(4, 0) and near(0, 2))
l.change({"flip": False, "ahead": 0.4})
check("in front of the axle", near(0, 2.4) and near(1, 0.4))
check("nonsense is refused", l.change({"turn": "x"}) and l.change({"ahead": float("nan")}) and l.set["ahead"] == 0.4)
Fake.stall = True
check("silence is noticed, and no old points are shown", wait(lambda: "stopped sending" in l.note and l.state()["dots"] == [] and not m.open), l.note)
Fake.stall = False
check("and it comes back by itself", wait(lambda: l.state()["ok"]))
m = MADE[-1]
l.change({"on": False})
check("off stops laser and motor", wait(lambda: not m.open) and m.pwm == 0 and not m.scanning and m.dtr is True and wait(lambda: l.note == ""))
port[0] = None
l.change({"on": True})
check("not plugged in", wait(lambda: "not connected" in l.note))
Fake.silent, port[0] = True, "/dev/x"
l.change({})
check("something else on that port", wait(lambda: "does not answer" in l.note), l.note)
Fake.silent, Fake.fault = False, 2
l.change({})
check("a fault is told", wait(lambda: "code 7" in l.note), l.note)
Fake.fault = 0
l.change({})
wait(lambda: l.state()["ok"])
l.stop()
check("ends cleanly", not MADE[-1].open and MADE[-1].pwm == 0 and not l._thread.is_alive())
import json
for old, at in (({"on": True, "ahead": 0.0, "height": 0.6}, -0.406), ({"on": True, "ahead": 0.1, "height": 0.6}, 0.1)):
    kept = open(lidar.PATH).read()
    with open(lidar.PATH, "w") as f:
        json.dump(old, f)
    check("a place that was only the old default gives way, a chosen one doesn't", abs(lidar.Lidar(Fake, lambda: None).set["ahead"] - at) < 0.01)
    with open(lidar.PATH, "w") as f:
        f.write(kept)
l = lidar.Lidar(Fake, lambda: None)
check("settings are kept", l.set["on"] and l.set["ahead"] == 0.4)
glob_was, lidar.glob.glob = lidar.glob.glob, lambda p: ["/dev/b", "/dev/a"]
who_was, lidar._who = lidar._who, lambda p, again=False: False
try:
    lidar.find_port()
    check("two adapters: it does not guess", False)
except lidar.Problem as e:
    check("two adapters: it does not guess", "LIDAR_PORT" in str(e))
lidar.glob.glob, lidar._who = glob_was, who_was
usb = tempfile.mkdtemp()
def plug(name, vendor, product, *more):
    os.makedirs("/".join((usb, name) + more))
    for f, t in (("idVendor", vendor), ("idProduct", product)):
        with open("%s/%s/%s" % (usb, name, f), "w") as out:
            out.write(t + "\n")
plug("1-1", "2341", "0042")
check("other things on USB are not the scanner", lidar.adapters(usb) == (0, []))
plug("1-2", "10c4", "ea60")
check("seen, but without a driver", lidar.adapters(usb) == (1, []))
os.makedirs(usb + "/1-2/1-2:1.0/ttyUSB0")
check("seen, with its port", lidar.adapters(usb) == (1, ["/dev/ttyUSB0"]))
was, lidar.adapters = lidar.adapters, lambda: (1, [])
try:
    lidar.find_port()
    check("a missing driver is told", False)
except lidar.Problem as e:
    check("a missing driver is told", "driver" in str(e))
lidar.adapters = was
# the ESP32 has the same USB chip
import pty
import update
import usb_ports
import xbox_link
if lidar.serial is not None:
    def device(answers):
        """A port that answers like the scanner, or sends what an ESP32 sends."""
        master, slave = pty.openpty()

        def run():
            while True:
                try:
                    got = os.read(master, 100)
                    if answers is None:
                        if b"XB LIST*38" in got:
                            os.write(master, b'\x01\x80\nXBOX {"saved":["4416225EB2D4"],"on":"","mating":0,"one":1}\n')
                    elif not answers:
                        os.write(master, b"rst:0x1 (POWERON_RESET)\r\n{\"pad\":1}\r\n")
                    elif b"\xa5\x50" in got:
                        os.write(master, b"\xa5\x5a\x14\0\0\0\x04" + bytes(20))
                except OSError:
                    return
        import threading
        threading.Thread(target=run, daemon=True).start()
        return os.ttyname(slave), slave
    (scan, _k1), (esp, _k2) = device(True), device(False)
    check("asked, the scanner says who it is", lidar.is_scanner(scan))
    check("an ESP32 doesn't", not lidar.is_scanner(esp))
    times = []
    check("nobody is asked twice", lidar.is_scanner(scan, times.append) and not lidar.is_scanner(esp, times.append) and not times)
    plugged = []
    usb_ports.devices = lambda *a: [{"vendor": "10c4", "ports": [p]} for p in plugged]
    lidar.SCANNER = None
    plugged[:] = [scan]
    check("the scanner alone is not taken for the ESP32", xbox_link.find_port() is None)
    plugged[:] = [scan, esp]
    check("next to it the ESP32 is found", xbox_link.find_port() == esp)
    lidar.SCANNER = lidar.Lidar(Fake, lambda: None)
    lidar.SCANNER.set["on"] = True
    check("while the scanner is looked for, an ESP32 that was asked is still found", xbox_link.find_port() == esp)
    lidar._WHO.pop(os.path.realpath(esp))
    check("not before it was asked", xbox_link.find_port() is None and os.path.realpath(esp) not in lidar._WHO)
    lidar.SCANNER.port = scan
    check("but again when it runs", xbox_link.find_port() == esp)
    lidar.SCANNER = None
    # opening a port must not press the reset button of an ESP32 board: RTS without DTR
    lines, seen_lines = [1, 1], []

    class Board(lidar.serial.Serial):
        def _update_dtr_state(self):
            lines[0] = int(self._dtr_state)
            seen_lines.append(tuple(lines))

        def _update_rts_state(self):
            lines[1] = int(self._rts_state)
            seen_lines.append(tuple(lines))
    serial_was, lidar.serial.Serial = lidar.serial.Serial, Board
    for opener in (lidar.open_quietly, lambda p, *a: xbox_link.open_port(p)):
        lines[:] = [1, 1]
        opener(esp, 0.1, 0.5).close()
    lidar.serial.Serial = serial_was
    check("asking doesn't restart an ESP32", len(seen_lines) >= 6 and (0, 1) not in seen_lines and seen_lines[-1] == (0, 0), seen_lines)
    # one with his firmware says so, and is never opened again to be asked
    check("the question is one that his ESP32 takes", lidar.XB_LIST == xbox_link.command("XB LIST"))
    (pad, _k3) = device(None)
    lidar._WHO.clear()
    check("his ESP32 is known for good", not lidar.is_scanner(pad) and lidar._WHO[os.path.realpath(pad)][3] == lidar.ESP32)
    lidar._WHO[os.path.realpath(pad)] = lidar._WHO[os.path.realpath(pad)][:2] + (-1e9, lidar.ESP32)
    check("and not asked again", lidar._who(pad, times.append, again=True) is False and not times)
    lidar.SCANNER = lidar.Lidar(Fake, lambda: None)
    lidar.SCANNER.port = scan
    lidar._WHO.clear()
    check("while the scanner runs nobody is asked", not lidar._who(esp, times.append) and lidar._who(scan, times.append) and not times)
    lidar.SCANNER = None
    # the scanner's own search, with both, with only the ESP32, and with a scanner that is slow
    was, lidar.adapters, glob_was, lidar.glob.glob = lidar.adapters, lambda: (len(plugged), list(plugged)), lidar.glob.glob, lambda p: []
    check("with both plugged in the scanner is found", lidar.find_port() == scan)
    plugged[:] = [esp]
    asked, real_ask, clock = [], lidar._answers, [1000.0]
    lidar._answers, now_was = lambda p: asked.append(p) or False, lidar.time
    lidar.time = type("T", (), {"monotonic": staticmethod(lambda: clock[0]), "sleep": staticmethod(now_was.sleep)})
    lidar._WHO.clear()
    told = set()
    for _ in range(200):                # 10 minutes, a try every 3 seconds
        try:
            told.add(lidar.find_port())
        except lidar.Problem as e:
            told.add(str(e))
        clock[0] += 3.0
    check("an ESP32 alone is not used as the scanner, and seldom asked", len(told) == 1 and "ESP32" in told.pop() and 3 <= len(asked) <= 7, len(asked))
    n = len(asked)
    check("the search for the ESP32 doesn't ask more", xbox_link.find_port() == esp and len(asked) == n)
    lidar._WHO.clear()
    try:
        lidar.find_port()
    except lidar.Problem:
        pass
    lidar._answers = lambda p: True
    clock[0] += 11.0
    check("a slow scanner is found soon", lidar.find_port() == esp)
    lidar._WHO.clear()

    def refused(p):
        raise OSError(13, "Permission denied")
    lidar._answers = refused
    check("one that can't be asked is opened, which says why", lidar.find_port() == esp)
    lidar._answers, lidar.time, lidar.adapters, lidar.glob.glob = real_ask, now_was, was, glob_was
    lidar._WHO.clear()
    plugged[:] = [scan, esp]
    check("flashing: with both plugged in it gets the ESP32's port", update.esp32_port() == esp)
    plugged[:] = []
    real, update.shutil.which = update.subprocess.run, lambda *a, **k: "/x"
    update.BASE = os.path.dirname(lidar.PATH)
    os.makedirs(update.BASE + "/scripts", exist_ok=True)
    open(update.BASE + "/scripts/flash_esp32.sh", "w").close()
    for p, want in ((scan, "laser scanner, not the ESP32"), (esp, "")):
        update.subprocess.run = lambda *a, **k: type("R", (), {"stdout": p.encode() + b"\n"})
        why = update.esp32_blocked()
        check("flashing: %s" % (want or "the ESP32 may be"), want in why if want else why == "", why)
    update.subprocess.run = real

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
