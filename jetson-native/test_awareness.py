#!/usr/bin/env python3
"""His map: python3 jetson-native/test_awareness.py"""
import json
import math
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awareness as aw
import simulator as sm

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    if not ok:
        print("FAIL %s %s" % (name, detail))


now, wheels, real, asked, reply = [1000.0], [(0, 0, 0)], [0.0, 0.0, 0.0], [], [None]
SHAPE = 0.75


def pixel(x, y, z):
    """Where a real point shows up in his picture, in percent. Worked out from the angles, apart from the code under test."""
    ahead = sm.camera_ahead()
    dx, dy = x - real[0] - ahead * math.sin(real[2]), y - real[1] - ahead * math.cos(real[2])
    right, forward = dx * math.cos(real[2]) - dy * math.sin(real[2]), dx * math.sin(real[2]) + dy * math.cos(real[2])
    below, tilt = sm.size("camera") - z, math.radians(sm.size("tilt"))
    deep = forward * math.cos(tilt) + below * math.sin(tilt)
    down = below * math.cos(tilt) - forward * math.sin(tilt)
    half = math.tan(math.radians(sm.size("fov") / 2))
    return 50 + 50 * right / deep / half, 50 + 50 * down / deep / half / SHAPE, deep


def shown(name, x, y, w, h, said=1.0):
    """A thing whose front side is w wide at x, y, facing him, as an API would mark it. said: how wrong its distances are."""
    a = math.atan2(x - real[0], y - real[1])
    p = [pixel(x + s * w / 2 * math.cos(a), y - s * w / 2 * math.sin(a), z) for s in (-1, 1) for z in (0, h)]
    if min(q[2] for q in p) < 0.2:
        return None
    box = [min(q[0] for q in p), min(q[1] for q in p), max(q[0] for q in p), max(q[1] for q in p)]
    if box[2] < 5 or box[0] > 95 or box[1] > 90 or box[3] < 5:
        return None
    box = [max(0, box[0]), max(0, box[1]), min(100, box[2]), min(100, box[3])]
    return {"name": name, "box": box, "on_floor": True, "distance_ft": math.hypot(x - real[0], y - real[1]) / sm.FOOT * said, "depth_ft": 1, "sure": 0.9}


def ask(provider, system, text, jpeg):
    asked.append((provider, text, jpeg))
    if isinstance(reply[0], Exception):
        raise reply[0]
    return reply[0]


jpg = b"\xff\xd8\xff\xe0\x00\x04ab\xff\xc0\x00\x11\x08" + bytes(bytearray([1, 128, 2, 0, 3])) + b"\x01\x22\x00\x02\x11\x01\x03\x11\x01"
check("the shape of a picture", aw.jpeg_shape(jpg) == 0.75 and aw.jpeg_shape(b"x") == 0.75, aw.jpeg_shape(jpg))
boxes = [[]]
m = aw.Awareness(lambda: jpg, lambda: wheels[0], lambda: boxes[0], ask, lambda: now[0])


def look(*things, **more):
    reply[0] = {"things": [t for t in things if t], "walls": more.get("walls", [])}
    r = m.look(more.get("provider"))
    end = time.time() + 5
    while m.busy and time.time() < end:
        time.sleep(0.005)
    return r


def run(seconds, w):
    """The wheels turn, and the real robot does the same but not quite."""
    wheels[0] = w
    for _ in range(int(round(seconds / 0.1))):
        now[0] += 0.1
        m.tick()
    wheels[0] = (0, 0, 0)
    for _ in range(20):                 # they come to rest
        now[0] += 0.1
        m.tick()


def get(name):
    t = [t for t in m.state()["things"] if t["name"] == name]
    return t[0] if t else None


def near(t, x, y, d=0.35):
    return t is not None and math.hypot(t["x"] - x, t["y"] - y) < d


m.tick()
check("he starts with an empty map and asks nobody", not m.state()["things"] and not asked and m.summary() == "")
check("says so", "empty" in m.chat("what's around you?"))

# ---- looking
r = look(shown("the couch", -0.8, 2.5, 1.8, 0.8), shown("box", 0.9, 2.0, 0.5, 0.5), provider="gemini")
check("the chosen API is asked once", r["ok"] and len(asked) == 1 and asked[0][0] == "gemini", asked)
couch, box = get("couch"), get("box")
check("things stand where they are", near(couch, -0.8, 2.5, 0.45) and near(box, 0.9, 2.0), (couch, box))
check("sizes too", couch and abs(couch["w"] - 1.8) < 0.4 and abs(couch["h"] - 0.8) < 0.2 and abs(box["w"] - 0.5) < 0.12, (couch, box))
check("one look is not certain", couch["sure"] < 0.7 and couch["told"] == [])
sure, err = couch["sure"], couch["err"]
for _ in range(8):
    look(shown("sofa", -0.8, 2.5, 1.8, 0.8), shown("box", 0.9, 2.0, 0.5, 0.5))
check("a sofa is a couch, not a second one", len(m.state()["things"]) == 2, m.state()["things"])
check("looking again from the same place makes him hardly surer", get("couch")["sure"] < 0.8 and get("couch")["err"] >= err - 1e-6, (sure, get("couch")))
check("names he uses are suggested to the API", "couch" in asked[-1][1], asked[-1])
check("what is ahead, and not behind", any("couch" in t for t in m.toward(0)) and not m.toward(180), (m.toward(0), m.toward(180)))
check("the summary", "couch" in m.summary() and "feet" in m.summary() and "left" in m.summary(), m.summary())

# ---- corrections win
box = get("box")
check("moving a thing", m.correct({"action": "set", "id": box["id"], "x": 1.2, "y": 2.2}) is None and near(get("box"), 1.2, 2.2, 0.01) and get("box")["told"] == ["place"])
look(shown("sofa", -0.8, 2.5, 1.8, 0.8), shown("box", 0.9, 2.0, 0.5, 0.5))
check("what he sees doesn't undo that", near(get("box"), 1.2, 2.2, 0.01), get("box"))
check("renaming", m.correct({"action": "set", "id": box["id"], "name": "The Toolbox"}) is None and get("toolbox")["told"] == ["name", "place"])
check("nonsense is refused", m.correct({"action": "set", "id": box["id"], "w": "wide"}) and m.correct({"action": "set", "id": box["id"], "w": float("nan")}) and m.correct({"action": "set", "id": 999, "x": 1, "y": 1})
      and m.correct({"action": "dance"}) and m.correct({"action": "add", "name": " "}))
look(shown("ghost chair", 0.2, 2.6, 0.5, 0.9))
g = get("ghost chair")
check("something that isn't there can go", g and m.correct({"action": "gone", "id": g["id"]}) is None and get("ghost chair") is None)
look(shown("chair", 0.2, 2.6, 0.5, 0.9))
check("and is not believed there again", get("chair") is None, get("chair"))
m.correct({"action": "add", "name": "chair", "x": 0.2, "y": 2.6})
check("until he is told that it is", near(get("chair"), 0.2, 2.6, 0.01))
m.correct({"action": "clear"})
check("starting over", not m.state()["things"])

# ---- things that are no longer there
look(shown("couch", -0.6, 2.5, 1.8, 0.8), shown("lamp", 0.9, 2.5, 0.3, 1.2))
for _ in range(5):
    look(shown("couch", -0.6, 2.5, 1.8, 0.8))
check("what he no longer sees fades away", get("lamp") is None and get("couch"), m.state()["things"])
look(shown("couch", -0.6, 2.5, 1.8, 0.8), shown("person", 0.8, 2.2, 0.5, 1.7))
check("people are on the map", get("person"))
now[0] += 60
m.tick()
check("for a moment", get("person") is None)

# ---- following his wheels
m.motion.opens = 0.0             # without a brake, see test_motion.py
m.correct({"action": "clear"})
run(2, (100, 0, 7))
p = m.state()
check("driving moves him", abs(p["y"] - 2 * sm.size("speed") * sm.pace(7)) < 0.15 and abs(p["x"]) < 1e-6, p)
check("and makes him less sure where he is", p["err"] > 0.3)
run(1, (0, 100, 7))
turned = math.radians(90 * sm.pace(7))
check("a turn to the right", abs(m.state()["heading"] - turned) < 0.1, m.state()["heading"])
run(1, (4, -5, 14))
check("a resting joystick is no driving", abs(m.state()["heading"] - turned) < 0.1)
before = m.state()
run(2, (60, 0, 0))
check("speed setting 0 is his slowest, and he moves on the map", 0.05 < math.hypot(m.state()["x"] - before["x"], m.state()["y"] - before["y"]) < 0.8)

# ---- a told thing tells him where he is
m.correct({"action": "clear"})
m.correct({"action": "add", "name": "door", "x": 0.6, "y": 5.0, "w": 0.9, "h": 2.0, "l": 0.08})
m.correct({"action": "add", "name": "couch", "x": -1.0, "y": 4.0, "w": 1.8, "h": 0.8, "l": 0.08})
run(1.5, (50, 0, 7))
real[:] = [0.35, m.state()["y"] + 0.3, 0.12]              # his wheels slipped
off = lambda: math.hypot(m.state()["x"] - real[0], m.state()["y"] - real[1]) + abs(m.state()["heading"] - real[2])
was = off()
for _ in range(4):
    look(shown("door", 0.6, 5.0, 0.9, 2.0), shown("couch", -1.0, 4.0, 1.8, 0.8))
check("known things put him right", off() < was * 0.55, (was, off()))
check("and stay where they are", near(get("door"), 0.6, 5.0, 0.01) and near(get("couch"), -1.0, 4.0, 0.01))
m.correct({"action": "pose", "x": 1.0, "y": 1.0, "h": 0.5})
check("he can be put in his place", [m.state()[k] for k in ("x", "y", "heading")] == [1.0, 1.0, 0.5])

# ---- corrections teach him how an API's distances are off
m.correct({"action": "clear"})
real[:] = [0, 0, 0]
for i in range(4):
    high = dict(shown("shelf", 0, 3.0, 0.8, 0.5, said=2.0), on_floor=False)       # the floor can't be seen, only the guess counts
    high["box"] = [40, 20, 60, 40]
    look(high)
    t = get("shelf")
    first = t["distance"] if i == 0 else first
    m.correct({"action": "set", "id": t["id"], "x": 0, "y": 3.0 + t["l"] / 2})
    m.correct({"action": "clear"})
high["box"] = [40, 20, 60, 40]
look(high)
check("distances get better with corrections", abs(get("shelf")["distance"] - 3.0) < 0.6 < abs(first - 3.0), (first, get("shelf")["distance"]))

# ---- walls
m.correct({"action": "clear"})
m.m["ratios"] = []
line = {"from": list(pixel(-1.0, 3.0, 0)[:2]), "to": list(pixel(1.0, 3.0, 0)[:2])}
look(walls=[line])
look(walls=[line, {"from": [0, 10], "to": [100, 10]}, {"from": "x"}])
w = m.state()["walls"]
check("a wall, once", len(w) == 1 and abs(w[0]["y1"] - 3) < 0.05 and abs(w[0]["y2"] - 3) < 0.05 and abs(abs(w[0]["x2"] - w[0]["x1"]) - 2) < 0.1, w)

# ---- in words
look(shown("table", 0.0, 2.0, 1.0, 0.7), walls=[line])
check("where is it", "ahead" in m.chat("Twisty, where is the table?") and "6 feet" in m.chat("where's the table"), m.chat("where's the table"))
check("an unknown thing is left to others", m.chat("where is Kansas") is None and m.chat("where are you") is None)
check("a new name", "desk" in (m.chat("no, that's not a table, it's a desk") or "") and get("desk") and not get("table"), m.state()["things"])
check("a distance", "4 feet" in (m.chat("the desk is 4 feet away") or "") and abs(get("desk")["distance"] - 4 * sm.FOOT) < 0.02, get("desk"))
check("a side", "left" in (m.chat("The desk is 5 feet away on your left.") or "") and get("desk")["bearing"] < -1.4, get("desk"))
check("something new", "box" in (m.chat("there is a box three feet ahead") or "") and abs(get("box")["distance"] - 3 * sm.FOOT) < 0.02)
check("something gone", "off my map" in (m.chat("there is no box") or "") and not get("box"))
check("all of it", "desk" in m.chat("what's around you"))
for t in ("drive forward 3 feet", "turn left", "what do you see", "hello", "there is a storm coming", "stop", "the desk", "how are you", "the weather is 5 feet of snow", "that's not right, try again", "", None):
    check("not about the map: %r" % (t,), m.chat(t) is None, m.chat(t))

import robot_language
rows = [g for g in robot_language.HELP if g["title"] == "What is on his map"][0]["rows"]
for name, kind in (("couch", 0.5), ("table", -0.5), ("chair", 0.0)):
    m.correct({"action": "add", "name": name, "distance": 2.0, "bearing": kind})
check("everything in the help works", not [r[0] for r in rows if m.chat(r[0]) is None], [r[0] for r in rows])
check("and none of it moves him", not [r[0] for r in rows if robot_language.parse(r[0])])

# ---- when it goes wrong
n = len(m.state()["things"])
for r in (RuntimeError("no API key yet"), {"things": "none"}, {"things": [None, 5, {"name": "x"}, {"name": "cup", "box": [1, 2, 3]}, {"name": "cup", "box": ["a", 1, 2, 3]}, {"box": [1, 2, 30, 40]}], "walls": 7}, {}):
    reply[0] = r
    m.look()
    while m.busy:
        time.sleep(0.005)
check("a bad answer changes nothing", len(m.state()["things"]) == n and "failed" in m.state()["note"], m.state())
wheels[0] = (50, 0, 5)
n = len(asked)
check("no look while he moves", not m.look()["ok"] and len(asked) == n)
wheels[0] = (0, 0, 0)
grab, m.grab = m.grab, lambda: None
check("no look without a picture", not m.look()["ok"] and len(asked) == n)
m.grab = grab

# ---- he never looks by himself
reply[0] = {"things": []}
run(1, (100, 0, 10))
now[0] += 30
for _ in range(50):
    now[0] += 0.1
    m.tick()
check("he never asks an API by himself", len(asked) == n)
m.m["auto"] = True                      # as an older version may have saved it
for _ in range(300):
    now[0] += 0.1
    m.tick()
check("not even with the old setting", len(asked) == n and m.correct({"action": "auto", "on": True}) and "auto" not in m.state())

# ---- the detector
m.correct({"action": "clear"})
real[:] = [0, 0, 0]
b = shown("chair", 0.3, 2.2, 0.5, 0.9)["box"]
boxes[0] = [{"label": "chair", "conf": 0.8, "box": [b[0], b[1], b[2] - b[0], b[3] - b[1]]}]
for _ in range(100):
    now[0] += 0.1
    m.tick()
c = get("chair")
check("the detector fills the map for free", near(c, 0.3, 2.2, 0.5) and c["by"] == "detector" and c["sure"] < 0.6 and len(asked) == n, c)
boxes[0] = []

# ---- kept, and practiced in
m.correct({"action": "add", "name": "crate", "x": 0.0, "y": 1.5, "w": 1.0, "l": 0.3, "h": 0.6, "turn": 0.0})
m.stop()
m2 = aw.Awareness(clock=lambda: now[0])
check("the map survives a restart", [t["name"] for t in m2.state()["things"]] == [t["name"] for t in m.state()["things"]] and m2.state()["things"])
with open(aw.PATH, "w") as f:
    f.write("[1, 2]")
check("a broken file doesn't matter", aw.Awareness().state()["ok"])
# ---- the camera says how he moved
sees = [None]
now[0] += 5
m3 = aw.Awareness(None, lambda: wheels[0], None, None, lambda: now[0], seen=lambda: sees[0])
m3.correct({"action": "clear"})
m3.tick()


def go3(n, told, seen):
    wheels[0], sees[0] = told, seen
    for _ in range(n):
        now[0] += 0.1
        m3.tick()
    wheels[0], sees[0] = (0, 0, 0), None
    return m3.state()


s3 = go3(10, (100, 0, 14), (0.0, 0.05, 0.0, True))
check("the camera is believed over the wheels", abs(s3["y"] - 0.5) < 0.05 and s3["by"] == "camera", s3)
s3 = go3(10, (0, 100, 14), (0.0, 0.0, math.pi / 20, True))
s3 = go3(10, (0, 0, 0), (0.0, 0.03, 0.0, True))
check("in the direction he faces, also when nobody told the wheels", abs(s3["x"] - 0.3) < 0.03 and abs(s3["y"] - 0.5) < 0.1, s3)
was = s3["x"]
s3 = go3(10, (100, 0, 14), (0.0, 0.0, 0.0, False))
check("without floor in view the wheels give the distance", s3["x"] - was > 1.0 and s3["by"] == "wheels", s3)
m3.correct({"action": "watch", "on": False})
go3(30, (0, 0, 0), None)
was = m3.state()["x"]
s3 = go3(10, (0, 0, 0), (0.0, 0.05, 0.0, True))
check("and it can be switched off", abs(s3["x"] - was) < 0.001 and not s3["watch"])

clock = [0.0]
s = sm.Simulator(lambda: clock[0])
s.known = m.for_simulator
r = s.request({"action": "world", "to": "known"})
check("the simulator can use it", r["world"] == "known" and "the crate" in [t["name"] for t in r["things"]] and r["y"] == m.state()["y"], r["things"])
s.request({"action": "say", "text": "drive forward at speed 10 for 5 seconds"})
for _ in range(60):
    clock[0] += 0.1
    r = s.request()
check("he bumps into what is on it", "the crate" in r["note"] and r["y"] < 1.5, (r["note"], r["y"]))
check("and back to the room", s.request({"action": "world", "to": "room"})["world"] == "room" and "the couch" in [t["name"] for t in s.request()["things"]])
json.dumps(m.state())
size = len(json.dumps(m.m["things"][0]))
check("a full map stays small", size * aw.MAX_THINGS < 60000, size)
# An empty battery: he is told to drive, stands, and no camera sees how far he goes
class Known(object):
    views = [1]


b = aw.Awareness(lambda: jpg, lambda: (0, 0, 0), lambda: [], ask, lambda: now[0])
b.seen, b.stitch = (lambda: None), Known()
b.unsure = False
gone = sum(b._believed(0.0, 0.18, False)[1] for _ in range(160))
check("told to drive 28 m while nothing sees it, he doesn't go off his map", 5.5 < gone <= 6.0, gone)
check("he looks for his place then, and keeps why", b.unsure and "stopped counting" in b.m["leaps"][-1]["how"], b.m.get("leaps"))
check("what is seen counts", b._believed(0.0, 0.2, True) == (0.0, 0.2) and b._believed(0.0, 0.2, False) == (0.0, 0.2))
b.seen = None
check("without cameras the wheels are all there is", sum(b._believed(0.0, 0.18, False)[1] for _ in range(160)) > 28)

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
