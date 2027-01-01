#!/usr/bin/env python3
"""bag.py: everything on one clock, the drive as it is read for training, and a drive once more. No hardware."""
import array
import io
import json
import math
import os
import random
import sys
import tarfile
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="bag-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import bag
import drive_recorder as dr
import lidar
import robot_service
import vision_detector

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


now, on = [100.0], [True]
b = bag.Recorder(on=lambda: on[0], about=lambda: {"map": "home"}, pose=lambda: {"at": now[0], "pose": (1.0, now[0], 0.0), "odo": (0.0, now[0], 0.5), "by": "laser", "lost": False}, clock=lambda: now[0])
bag.BAG = b


def run(seconds, x=0, y=0, source="xbox"):
    for _ in range(int(round(seconds * 20))):
        now[0] += 0.05
        bag.put("cmd", now[0], {"x": 0, "y": 0, "dial": 3, "l_arm": 128, "r_arm": 128})
        bag.put("stat", now[0], {"connected": 1, "source": source, "x": x, "y": y, "dial": 3})
        bag.put("laser", now[0] - 0.01, {"turn": [(1.5, 2.25), (3.0, float("inf"))], "began": now[0] - 0.11, "number": 1})
        if bag.wants_depth(now[0]):
            bag.put("depth", now[0], {"w": 4, "h": 2}, np.arange(8, dtype=np.uint16).tobytes())
        b.step()


# ---- when it records
run(10)
check("nothing while he stands", not bag.names())
run(5, y=60)
check("it begins with the first move", len(bag.names()) == 1 and b.name)
run(3)
check("still on just after", b.name)
run(4)
check("and ends 5 s after the last", b.name is None)
one = bag.Bag(os.path.join(bag.BAGS, bag.names()[0]))
t = [r[0] for r in one.rows]
check("the 3 seconds before are in it", 2.8 < one.about["clock"] - t[0] < 3.2, one.about["clock"] - t[0])
check("in the order of time", t == sorted(t))
check("every reading of every kind is in it", one.about["lost"] == 0 and len(set(one.about["count"][k] for k in ("cmd", "stat", "laser"))) == 1 and one.about["count"]["cmd"] >= 255, one.about["count"])
check("a turn of the scanner comes back as it was", one.turn(one.of("laser")[1][5]) == [(1.5, 2.25), (3.0, float("inf"))])
check("a picture of distances, too, twice a second", one.depth(one.of("depth")[1][3]).tolist() == [[0, 1, 2, 3], [4, 5, 6, 7]] and 23 <= len(one.of("depth")[0]) <= 28, len(one.of("depth")[0]))
check("where he was, and how he was set", len(one.of("pose")[0]) > 200 and one.about["map"] == "home" and one.about["boot"] == bag.boot())
for how, x in (("on his own", {"x": 0, "y": 40}), ("an arm", {"x": 0, "y": 0, "l_arm": 200})):
    check("it also begins for " + how, bag.moves("cmd", x))
check("a stick that rests off center is no move", not bag.moves("stat", {"x": 4, "y": -3, "source": "xbox", "rh": 130, "rv": 126}) and bag.moves("stat", {"x": 0, "y": 0, "source": "xbox", "rh": 0, "rv": 128}))
on[0] = False
run(2, y=60)
check("turned off: nothing", len(bag.names()) == 1 and not b._new and not b._ring)
on[0] = True
for i in range(bag.WAITS + 10):
    b.put("imu", 1.0, {})
check("a slow SSD: the oldest are dropped, and it is counted", b.lost == 10 and len(b._new) == bag.WAITS)
b._new.clear()

# ---- the page
out = io.BytesIO()
bag.send(bag.names()[0], out)
out.seek(0)
check("a download holds it all", sorted(os.path.basename(m.name) for m in tarfile.open(fileobj=out)) == ["about.json", "bag.bin", "bag.jsonl"])
check("the list for the page", bag.listed()[0]["seconds"] > 9 and not bag.listed()[0]["now"], bag.listed())
was, bag.MAX_MB = bag.MAX_MB, 0
b._make_room()
check("the oldest go when it is full", not bag.names())
bag.MAX_MB = was

# ---- pictures of his own drives cost little
pic = [0]


def frame():
    pic[0] += 1
    return vision_detector.Shot(pic[0], np.zeros((480, 640, 3), np.uint8), now[0] - 0.08, 0.02)


b.cameras = {"main": frame, "back": lambda: None}
run(10, y=50, source="usb")
b._shut()
b.cameras = {}
own = bag.Bag(os.path.join(bag.BAGS, bag.names()[-1]))
at, pics = own.of("pic")
check("his own drives have pictures, at most 5 a second, with the time when they were taken", 5 < len(at) <= 52 and own.blob(pics[0])[:2] == b"\xff\xd8" and all(abs((x * 20) - round(x * 20) - 0.4) < 0.02 for x in at), (len(at), at[:3]))


# ---- a person's drive, as training reads it. He turns 90 degrees a second, and each sensor is late in its own way
class Late(object):
    def __init__(self, late):
        self.late = late

    def __call__(self, *a):
        j = vision_detector.Jpeg(("%s" % (now[0] - self.late)).encode())
        j.at = now[0] - self.late
        return j


b._moved = -1e9
hand = lambda t: int(round(50 * math.sin(t)))
rec = dr.DriveRecorder(lambda: {"by": "xbox", "x": hand(now[0]), "y": 60, "dial": 3, "left": 0.0, "right": 0.0}, Late(0.13))
os.makedirs(dr.LESSONS)
rec.cameras = {"front": Late(0.02)}
rec.sensors = lambda: {"odo": [0.0, 0.0, now[0] * 1.57], "scan": [now[0] - 0.3], "spin": 90.0, "ages": {"scan": 0.3, "spin": 0.0}}
b.pose = lambda: {"at": now[0], "pose": (0, 0, 0), "odo": (0.0, 0.0, now[0] * 1.57), "by": "laser"}
for i in range(20 * 8):
    now[0] += 0.05
    bag.put("stat", now[0], {"connected": 1, "source": "xbox", "x": hand(now[0]), "y": 60, "dial": 3})
    if i % 4 == 0:
        rec._tick(now[0])
    b.step()
path = rec._path
check("the drive is being recorded", path is not None, rec.note)
rec._close()
clock = json.load(open(os.path.join(path, "clock.json")))
raw, rows = dr._rows(path, "log.jsonl"), dr.read_log(path)
began = clock["began"]


def off(rows, late=False):
    """How far the turn, the stick and the scan of each row are from the moment of its picture."""
    got = []
    for r in rows[3:-3]:
        t = float(open(os.path.join(path, r["frame"])).read())
        got.append((abs(r["odo"][2] / 1.57 - t), abs(r["x"] - 50 * math.sin(t)), abs(r["scan"][0] - t)))
    return [max(c) for c in zip(*got)]


b._shut()
check("as it was written, they are up to 130 ms apart", off(raw)[0] > 0.12, off(raw))
check("for training, the place and the stick are those of the picture", off(rows)[0] < 0.005 and off(rows)[1] < 3.2, off(rows))
check("and the scan is the nearest one", off(rows)[2] <= 0.11, off(rows))
check("the picture's own time is the row's", all(abs(r["t"] + began - float(open(os.path.join(path, r["frame"])).read())) < 0.002 for r in rows))
check("times only go up, and no row is lost", len(rows) == len(raw) and all(p["t"] < q["t"] for p, q in zip(rows, rows[1:])))
check("it is worked out once", os.path.exists(os.path.join(path, "synced.jsonl")) and dr.read_log(path) == rows)
os.remove(os.path.join(path, "synced.jsonl"))
keep, bag.BAGS = bag.BAGS, "/nowhere"
find, bag.find = bag.find, lambda *a: []
alone = dr.read_log(path)
bag.BAGS, bag.find = keep, find
check("without the full recording it is still better than before", off(alone)[0] < 0.01 and off(alone)[1] < 3.5, off(alone))
os.remove(os.path.join(path, "synced.jsonl"))
os.remove(os.path.join(path, "clock.json"))
check("older drives are read as before", dr.read_log(path) == raw)
of_it = [n for n in bag.names() if os.path.basename(path) in bag._about(os.path.join(bag.BAGS, n)).get("drives", ())]
check("the full recording knows its drive", len(of_it) == 1, of_it)
bag.forget([os.path.basename(path)])
check("a deleted drive takes it along", of_it[0] not in bag.names() and bag.names())

# ---- what the wheels are told goes in as it is sent
bag.BAG = b = bag.Recorder()


class Base(object):
    ser, status_time, wake, pad, imu = object(), 0.0, None, None, []

    def __init__(self):
        self.sent = []

    def poll_status(self):
        self.status_time = time.monotonic()
        self.imu = [(self.status_time - 0.001, {"ok": False, "other": False})]
        return {"fw": 4, "autonomy": 1, "connected": 1, "source": "usb", "x": 0, "y": 0, "dial": 7}

    def send_drive(self, x, y, **args):
        self.sent.append((time.monotonic(), x, y))
        return True

    def send_arm_down(self, down):
        self.sent.append((time.monotonic(), "down", down))

    def __getattr__(self, name):
        return lambda *a, **k: None


svc = robot_service.RobotService(base_factory=None, find_port=lambda: None)
svc._base = Base()
for i in range(5):
    svc._step()
got = [q for q in b._new if q[1] == "cmd" and "x" in q[2]]
sent = [q for q in svc._base.sent if q[1] != "down"]
check("every command, just before it is sent", len(got) == len(sent) >= 4 and all(0 <= s[0] - g[0] < 0.02 and s[1:] == (g[2]["x"], g[2]["y"]) for s, g in zip(sent, got)), (len(got), len(sent)))
check("every status and every line of the motion sensor", [sum(q[1] == k for q in b._new) for k in ("stat", "imu")] == [5, 5])

# ---- a drive once more: a room, he turns on the spot
box = [(-2.0, -1.5), (3.0, -1.5), (3.0, 2.5), (-2.0, 2.5)]


def scan(a, rnd):
    """A turn of a scanner in the middle of him when he has turned by a to the right."""
    out = []
    for d in range(0, 360):
        w, best = math.radians(d) + a, 99.0
        s, c = math.sin(w), math.cos(w)
        for (x1, y1), (x2, y2) in zip(box, box[1:] + box[:1]):
            dx, dy = x2 - x1, y2 - y1
            den = s * dy - c * dx
            if abs(den) > 1e-9:
                k, u = (x1 * dy - y1 * dx) / den, (x1 * c - y1 * s) / den
                if k > 0 and 0 <= u <= 1:
                    best = min(best, k)
        out.append((float(d), best + rnd.gauss(0, 0.004)))
    return out


bag.BAG = b = bag.Recorder(clock=lambda: now[0], pose=lambda: None)
b.about = lambda: {"lidar": dict(lidar.DEFAULTS, on=True, ahead=0.0)}
rnd, a = random.Random(3), 0.0
for i in range(100):
    now[0] += 0.1
    turning = 20 <= i < 80
    a += 0.03 if turning else 0.0
    bag.put("stat", now[0] - 0.05, {"connected": 1, "source": "xbox", "x": 40 if turning else 0, "y": 0, "dial": 3})
    bag.put("laser", now[0], {"turn": scan(a, rnd), "began": now[0] - 0.1, "number": i})
    b.step()
b._shut()
last = bag.Bag(os.path.join(bag.BAGS, bag.names()[-1]))
way = [p for _, p in bag.again(last) if p]
turned = math.degrees(way[-1][2] - way[0][2]) if way else None
check("the laser scanner finds the turn anew from the recording", way and abs(turned - math.degrees(60 * 0.03)) < 4, (turned, len(way)))
said = bag.words(last)
check("and it is told in words", "again:" in said and "laser" in said, said)

# ---- a small copy, for sending it from a phone
import zipfile
bag.BAG = b = bag.Recorder(clock=lambda: now[0], pose=lambda: {"at": now[0], "pose": (0, 0, 0), "odo": (0, 0, 0), "by": ""})
b.cameras = dict((k, lambda: vision_detector.Shot(int(now[0] * 20), noise, now[0] - 0.08, 0.02)) for k in ("main", "front"))
noise = np.random.RandomState(1).randint(0, 255, (480, 640, 3), np.uint8)
flat = (np.arange(480 * 640).reshape(480, 640) % 640 + 900).astype(np.uint16)
for i in range(200):
    now[0] += 0.05
    bag.put("cmd", now[0], {"x": 20, "y": 0})
    bag.put("laser", now[0], {"turn": [(d + 0.5, 1.234 + d / 1000.0) for d in range(360)], "number": i})
    if bag.wants_depth(now[0]):
        bag.put("depth", now[0], {"w": 640, "h": 480, "lens": (380.0, 380.0, 320.0, 240.0)}, flat.tobytes())
    b.step()
b._shut()
name = bag.names()[-1]
big = bag.Bag(os.path.join(bag.BAGS, name))
was = bag._size(big.path)
s = bag.Shrink(name, part_mb=0.5)
s.run()
check("a small copy is made in parts", not s.error and len(s.parts) >= 2 and not s.busy, s.state())
to = os.path.join(TMP, "sent")
for p in s.parts:
    zipfile.ZipFile(os.path.join(bag.SMALL, p["file"])).extractall(to)
less = bag.Bag(os.path.join(to, name))
check("all numbers are in it, to the same moment", all(less.of(k)[0] == big.of(k)[0] for k in ("cmd", "laser", "pose")) and less.of("cmd")[1] == big.of("cmd")[1])
p, q = np.array(big.turn(big.of("laser")[1][50])), np.array(less.turn(less.of("laser")[1][50]))
check("the laser scanner's turns to half a millimetre", p.shape == q.shape and np.abs(p - q).max() < 0.0085 and np.abs(p[:, 1] - q[:, 1]).max() < 0.00051, np.abs(p - q).max(0))
d = less.of("depth")[1]
check("all pictures of distances, every second pixel, and the lens that belongs to it", len(d) == len(big.of("depth")[0]) >= 19 and (less.depth(d[0]) == flat[::2, ::2]).all() and d[0]["lens"] == [190.0, 190.0, 160.0, 120.0], len(d))
shots = lambda g, cam: [t for t, v in zip(*g.of("pic")) if v["cam"] == cam]
near = lambda g, t: min(abs(t - p) for p in shots(g, "front"))
check("for each of them the nearest picture of the camera ahead, at its own time", all(near(less, t) == near(big, t) for t in big.of("depth")[0]) and less.blob(less.of("pic")[1][-1])[:2] == b"\xff\xd8")
check("and one of the others every 2 seconds", 2 <= len(shots(less, "main")) <= 6 and len(shots(big, "main")) > len(shots(less, "main")), (len(shots(less, "main")), len(shots(big, "main"))))
check("the recording itself is as it was", bag._size(big.path) == was and sum(p["mb"] for p in s.parts) < was / 1048576.0 / 2, (was, s.parts))
bag.SHRINK = s
check("only what is there can be fetched", bag.part(s.parts[0]["file"]) and not bag.part("../bags") and bag.shrink("../x"))
bag.BAG = None

# ---- what it costs those who measure and drive
bag.BAG = b = bag.Recorder().start()
turn = [(d * 0.8, 2.0) for d in range(450)]
took = []
for i in range(3000):
    t0 = time.perf_counter()
    bag.put("laser", 0.0, {"turn": turn, "number": i})
    took.append(time.perf_counter() - t0)
took.sort()
check("a reading costs them less than 0.1 ms", took[int(len(took) * 0.99)] < 1e-4, took[-5:])
b.stop()
check("it ends when he is shut down", not b._thread.is_alive())

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
