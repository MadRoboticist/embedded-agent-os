#!/usr/bin/env python3
"""What is close around him: from made-up measurements, and with OpenCV from pictures of a made-up room, ahead and behind."""
import math
import os
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awareness as aw
import near
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


now = [1000.0]
n = near.Near(lambda: now[0])
half, front, back = n._box()
EYE = (0.05, 1.1)
side = lambda i, laser=(): n.around(laser)[i]
grid = lambda r0, r1, f0, f1, up=0.0, step=0.1: [(r0 + i * step, f0 + k * step, up, 0.01) for i in range(int((r1 - r0) / step) + 1) for k in range(int((f1 - f0) / step) + 1)]
check("nothing seen: nothing claimed", all(a["state"] == "unknown" for a in n.around()))
n.add(grid(-0.5, 0.5, front, front + 2.0), EYE)
check("floor seen ahead is free that far, the rest stays unknown", side(0)["state"] == "free" and 1.5 < side(0)["gap"] <= 2.1 and side(4)["state"] == "unknown" and side(2)["state"] == "unknown", n.around())
now[0] += 1
n.add([(0.1, front + 1.0, 0.4, 0.01)], EYE)
check("one point alone is not believed", side(0)["state"] == "free", side(0))
n.add([(0.12, front + 1.02, 0.5, 0.01), (0.1, front + 1.0, 0.3, 0.01)], EYE)
check("more are: something stands there", side(0)["state"] == "thing" and abs(side(0)["gap"] - 1.0) < 0.2, side(0))
n.add([(0.0, front + 0.5, 2.3, 0.01)] * 5 + [(0.0, front + 0.5, 0.05, 0.01)] * 5, EYE)
check("what hangs above him and what is flat doesn't count", side(0)["gap"] > 0.8, side(0))
n.moved(0, 0, math.pi / 2)
check("he turns right: it is on his left now", side(6)["state"] == "thing" and side(0)["state"] != "thing", n.around())
n.moved(0, 0, -math.pi / 2)
n.moved(0, 0.5, 0)
check("he drives closer", abs(side(0)["gap"] - 0.5) < 0.2, side(0))
check("where he drove the floor is free, nothing stands in him", all(n.gap(r, f) > 0 for r, f, _ in n.things()) and any(n.gap(r, f) == 0 for r, f in [n._from((c[0] + .5) * .2, (c[1] + .5) * .2) for c in n.free]))
now[0] += 1
for _ in range(8):
    now[0] += 0.1
    n.add(grid(-0.2, 0.4, front + 0.8, front + 1.2), EYE)
check("it was taken away: he sees the floor behind it", side(0)["state"] == "free", side(0))
check("the laser counts too", side(4, [(0.0, -back - 0.7)])["state"] == "thing" and abs(side(4, [(0.0, -back - 0.7)])["gap"] - 0.7) < 0.01)
n.add([(0.0, front + 0.9, 0.4, 0.01)] * 3, EYE)
now[0] += near.STANDS_S + 1
check("after a while he doesn't claim it any more", side(0)["state"] != "thing")
now[0] += near.FREE_S
check("nor that the floor is free", all(a["state"] == "unknown" for a in n.around()))

# for finding a way: only as large as it was measured. A post to each side of a passage, in the worst corners of their squares
for wide in (0.75, 0.86):
    q = near.Near(lambda: now[0])
    for x in (-wide / 2, wide / 2):
        q.add([(x, front + 1.0 + k * 0.01, 0.4, 0.0) for k in range(5)], EYE)
    gap = min(abs(r) - w for r, f, w, _ in q.spots())
    check("a passage of %d cm stays that wide" % round(wide * 100), 0 <= wide / 2 - gap < 0.03, gap)
q = near.Near(lambda: now[0])
q.add([(0.40, front + 1.0 + k * 0.01, 0.4, 0.0) for k in range(5)] + [(-0.9, front + 1.0, 0.4, 0.0)] * 5, EYE)
import drive_to
sharp = lambda well: set(round(r, 1) for r, f, w in drive_to.sharper(q.spots(), well))
check("the laser knows better where the same thing is, and says nothing about others", sharp([(0.47, front + 1.0)]) == {-0.9} and sharp([]) == {0.4, -0.9} and sharp([(0.47, front + 1.3)]) == {0.4, -0.9}, sharp([]))
k = (front + 0.85) / (front + 1.0)
check("on the same line of sight the distance may be off", sharp([(0.40 * k, front + 0.8)]) == {-0.9}, sharp([(0.40 * k, front + 0.8)]))
q.add([(0.40, front + 1.02, 0.4, 0.0)] * 5, EYE, through=True)
check("but the depth camera measures as well as that", 0.4 in sharp([(0.47, front + 1.0)]))
q = near.Near(lambda: now[0])
q.moved(0, 0, 0.3)
wall = [(-1.0 + 0.02 * k, front + 1.03, 0.4, 0.0) for k in range(100)]
q.add(wall, EYE)
far = max(min(math.hypot(r - x, f - y) - w for x, y, w, _ in q.spots()) for r, f, _, _ in wall)
check("no part of a wall is left out", far < 0.05, far)
q.add([(0.0, front + 2.0, 0.4, 0.0)], EYE)
check("one point alone is no spot either", not any(f > front + 1.6 for r, f, w, _ in q.spots()))

# in the map
m = aw.Awareness(clock=lambda: now[0])
check("asked, he says that he doesn't know", "I don't know" in m.chat("is it clear behind you?") and "while I drive" in m.chat("is there anything to your left?"), m.chat("is it clear behind you?"))
check("a plain question for the camera stays one", m.chat("what is in front of you?") is None and m.chat("what do you see?") is None and m.chat("where are you?") is None)
m.near.add(grid(-0.5, 0.5, -back - 1.6, -back - 0.1), (-0.1, 0.8))
m.near.add([(0.0, front + 0.9, 0.4, 0.01)] * 3, EYE)
check("clear behind", "behind me for 5 feet" in m.chat("Twisty, is it clear behind you?"), m.chat("is it clear behind you?"))
check("something ahead", "something" in m.chat("is there anything in front of you?") and "ahead" in m.chat("is the way clear?"), m.chat("is the way clear?"))
m.correct({"action": "add", "name": "box", "x": 0.0, "y": front + 1.1})
check("with its name from the map", "There is a box" in m.chat("is there anything ahead?"), m.chat("is there anything ahead?"))
check("and around him all of it", all(w in m.chat("what is around you?") for w in ("From my map: box", "Close to me", "The floor is clear", "not seen")), m.chat("what is around you?"))
pic = [b"x"]
m.back = lambda: pic[0]
check("with a camera behind, 'what is behind you' is for the camera", m.chat("what is behind you?") is None and m.chat("is it clear behind you?") is not None)
pic[0] = None
check("without its picture he goes by what he measured", "behind me for" in m.chat("what's behind you"))
check("the page gets it", len(m.state()["near"]["free"]) > 20 and m.state()["near"]["stands"] and "box" in m.state()["close_words"])
# a thing seen by the camera that looks backward
simulator._get()
view = simulator.mount(True)
m = aw.Awareness(clock=lambda: now[0])
m.correct({"action": "clear"})
m._see([{"name": "chair", "box": [80, 40, 99, 96], "on_floor": True, "sure": 0.9}], [], 0.75, "look", True, view)
t = m.m["things"][0]
check("the right of its picture is his left, behind him", t["x"] < -0.2 and t["y"] < -0.8 and "behind" in m.words(t) and "left" in m.words(t), (t, m.words(t)))
m._see([], [], 0.75, "look", True)
check("a look ahead doesn't miss what is behind", m.m["things"] and m.m["things"][0]["missed"] == 0)
m._see([], [], 0.75, "look", True, view)
check("a look back does", m.m["things"][0]["missed"] == 1, m.m["things"])
asked = []
m = aw.Awareness(grab=lambda: b"front", ask=lambda p, s, t, j: asked.append(j) or {"things": []}, back=lambda: b"back", clock=lambda: now[0])
for _ in range(1):
    m.look()
    import time
    while m.busy:
        time.sleep(0.01)
check("one request with a picture of each camera", asked == [[b"front", b"back"]], asked)
f, b = (0.0, 0.1, 0.02, True), (0.02, 0.12, 0.04, True)
check("two cameras, one move", aw.one_move(f, None) == f and aw.one_move(None, b) == b and aw.one_move(None, None) is None and
      [round(v, 3) for v in aw.one_move(f, b)[:3]] == [0.01, 0.11, 0.03] and aw.one_move(f[:3] + (False,), b)[1] == 0.12)

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = None
    print("SKIPPED the pictures: needs numpy and OpenCV")
if cv2 is not None:
    import eyes
    import test_eyes as room

    class World(object):
        """Both cameras in the room of test_eyes.py, through the same code as on the robot."""
        def __init__(self, x, y, h):
            self.at = x, y, h
            self.front, self.behind = eyes.Eyes(None, None), eyes.Eyes(None, None, True)
            self.near = near.Near()
            self.seen = [0, 0]
            self.look()

        def look(self):
            x, y, h = self.at
            self.front.see(room.picture(x, y, h, arm=False))
            self.behind.see(room.picture(x, y, h, arm=False, mount=simulator.mount(True)))

        def go(self, way, turn):
            x, y, h = self.at
            self.at = x + way * math.sin(h + turn / 2), y + way * math.cos(h + turn / 2), h + turn
            self.look()
            a, b = self.front.take(), self.behind.take()
            self.seen = [self.seen[0] + bool(a), self.seen[1] + bool(b)]
            got = aw.one_move(a, b)
            if got:
                self.near.moved(*got[:3])
            for e in (self.front, self.behind):
                v = simulator.mount(e.back)
                self.near.add(e.places(), (-v["ahead"] if v["back"] else v["ahead"], v["camera"]))

        def wrong(self):
            """What is claimed to stand where nothing is, or free where something is, by more than a square and a bit"""
            x, y, h = self.at
            off = []
            for r, f, top in self.near.things():
                X, Y = x + r * math.cos(h) + f * math.sin(h), y - r * math.sin(h) + f * math.cos(h)
                d = min([max(a - X, X - b, c - Y, Y - d) for a, b, c, d, _ in room.BOXES] + [X - room.ROOM[0], room.ROOM[1] - X, Y - room.ROOM[2], room.ROOM[3] - Y])
                if d > 0.3:
                    off.append((round(X, 1), round(Y, 1), round(d, 2)))
            for r, f in self.near.picture()["free"]:
                X, Y = x + r * math.cos(h) + f * math.sin(h), y - r * math.sin(h) + f * math.cos(h)
                if any(a + 0.2 < X < b - 0.2 and c + 0.2 < Y < d - 0.2 for a, b, c, d, _ in room.BOXES):
                    off.append(("free", round(X, 1), round(Y, 1)))
            return off

    w = World(0.0, -0.9, 0.0)
    for _ in range(40):
        w.go(0.05, 0.0)
    true_gap = 3.2 - w.at[1] - front
    a = w.near.around()
    check("both cameras follow the drive", w.seen[0] >= 38 and w.seen[1] >= 32 and abs(w.near.y - 2.0) < 0.06 and abs(w.near.x) < 0.04 and abs(w.near.h) < 0.03, (w.seen, w.near.x, w.near.y, w.near.h))
    check("the box ahead, at its true distance", a[0]["state"] == "thing" and abs(a[0]["gap"] - true_gap) < 0.25, (a[0], true_gap))
    check("the couch on his left", a[6]["state"] == "thing" or a[5]["state"] == "thing" or a[7]["state"] == "thing", a)
    check("the wall behind him, at its true distance", a[4]["state"] == "thing" and abs(a[4]["gap"] - (w.at[1] - back - room.ROOM[2])) < 0.4, (a[4], w.at[1] - back - room.ROOM[2]))
    things = len(w.near.things())
    check("hardly anything is made up", things > 12 and len(w.wrong()) <= 0.05 * things, (things, w.wrong()))
    for _ in range(24):
        w.go(-0.05, math.radians(1.0))
    things = len(w.near.things())
    check("backward and around too", len(w.wrong()) <= 0.08 * things, (things, w.wrong()))
    check("and he still knows where he is", abs(w.near.h - math.radians(24)) < 0.05, w.near.h)

# What is right in front of him, too close for a camera to see
n = near.Near(lambda: 5.0)
front = {"back": False, "fov": 60, "tilt": 15, "camera": 1.14, "ahead": 0.05}
n.viewed(front)
check("a camera that looks ahead doesn't see the floor at his feet", not n.knows() and n.looked)
n.moved(0.0, 1.0, 0.0)
check("after driving there he has seen it before", n.knows() and not n.knows(True))
n = near.Near(lambda: 5.0)
n.swept((0.0, -0.35, 0.44), [(0.02 * i - 1.0, 2.0, 0.44) for i in range(100)])
check("a beam that went over it counts", n.knows())
n = near.Near(lambda: 5.0)
n.swept((0.0, -0.35, 0.44), [(0.02 * i - 1.0, 2.0, 1.4) for i in range(100)])
check("not one that climbs over his head", not n.knows(far=1.5))
n = near.Near(lambda: 5.0)
n.swept((0.0, -0.35, 0.44), [(0.02 * i - 1.0, 0.7, 0.44) for i in range(100)])
check("nor what is behind the thing that it hit", not n.knows())

# A scanner 11 inches up and tipped 8 degrees down toward his back, and a box of 6 inches behind him: from close by the beam passes over it
import math
import lidar
high, down = 0.28, math.sin(math.radians(8))
eye = 0.0, -0.35, high


def sweep(n, box):
    """One turn of it, to 4 m behind him. box: how far behind the scanner, or None if there is none."""
    things, floor = [], []
    for i in range(-40, 41):
        a = i * 0.02
        far = box / math.cos(a) if box else 99.0
        if box and abs(far * math.sin(a)) < 0.2 and high - far * down < 0.15:
            things.append((far * math.sin(a), eye[1] - far * math.cos(a), high - far * down))
        else:
            floor.append((high / down * math.sin(a), eye[1] - high / down * math.cos(a), 0.0))
    n.swept(eye, things, floor)
    return len(things)


n = near.Near(lambda: 5.0)
check("he sees it from some way off", sweep(n, 1.3) and sweep(n, 1.3) and len(n.spots()) > 1, len(n.spots()))
n.moved(0.0, -0.5, 0.0)
check("close to it the beam passes over it, and he still knows", not sweep(n, 0.8) and not sweep(n, 0.8) and any(abs(f + 0.35 + 0.8) < 0.05 for _, f, _, _ in n.spots()) and n.things(), n.spots())
n.moved(0.0, 0.5, 0.0)
for i in range(4):
    sweep(n, None)
check("somebody took it away: the beam goes down through where it was", not n.spots(), n.spots())
sweep(n, 1.3)
check("hit once is not enough", not n.spots())

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
