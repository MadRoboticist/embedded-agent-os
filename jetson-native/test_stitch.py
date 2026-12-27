#!/usr/bin/env python3
"""Stitching pictures of a made-up room (test_eyes.py) while his count of the moves drifts."""
import math
import os
import sys
import tempfile
import time

import test_eyes as room
import cv2
import numpy as np
import simulator
import stitch


def furnish():
    """Surfaces with prints, spots and edges, and no part that repeats."""
    rnd = np.random.RandomState(5)

    def rich(n, base, wide=2048):
        o = np.full((2048, wide), base, np.float32)
        for _ in range(int(n * 2 * wide / 1024)):
            c, g, k = (int(rnd.randint(0, wide)), int(rnd.randint(0, 2048))), int(rnd.randint(30, 230)), rnd.randint(3)
            if k == 0:
                cv2.circle(o, c, int(rnd.randint(2, 14)), g, -1)
            elif k == 1:
                cv2.rectangle(o, c, (c[0] + int(rnd.randint(4, 40)), c[1] + int(rnd.randint(4, 40))), g, -1)
            else:
                cv2.line(o, c, (c[0] + int(rnd.randint(-30, 30)), c[1] + int(rnd.randint(-30, 30))), g, 2)
        return cv2.GaussianBlur(o, (3, 3), 0)
    room.FLOOR, room.WALL, room.BOX, room.APART = rich(1400, 130), rich(900, 170, 8192), rich(1500, 110), 10.0


def seen(x, y, h):
    return cv2.cvtColor(room.picture(x, y, h), cv2.COLOR_GRAY2BGR)


LAP = [(0.1, 0)] * 8 + [(0, .15)] * 11 + [(0.1, 0)] * 4 + [(0, .15)] * 10 + [(0.1, 0)] * 14 + [(0, .15)] * 10 + [(.1, 0)] * 6 + [(0, .15)] * 11 + [(0.1, 0)] * 8


def drive(s, steps, begin=(0.0, 0.0, 0.0), drift=0.04, belief=None):
    """Returns (true pose of each view by its id, where he is, where he believes to be, where he would believe to be without the views)."""
    at, b = begin, begin if belief is None else belief
    raw, true = b, {}
    for way, turn in [(0, 0)] + steps:
        at = stitch.add(at, (way * math.sin(turn / 2), way * math.cos(turn / 2), turn))
        w, t = way * (1 + drift), turn * (1 + drift)
        step = (w * math.sin(t / 2), w * math.cos(t / 2), t)
        b, raw = stitch.add(b, step), stitch.add(raw, step)
        if s.near_views(b):
            continue
        img = seen(*at)
        v = s.look(img, False)
        b = s.keep(v, b, img)
        true[v.n] = at
    return true, at, b, raw


def errors(s, true):
    return [math.hypot(v.pose[0] - true[v.n][0], v.pose[1] - true[v.n][1]) for v in s.views if v.n in true]


def to_surface(p):
    """How far a point is from the nearest real surface."""
    x, y, z = p
    d = [abs(z), abs(x - room.ROOM[0]), abs(x - room.ROOM[1]), abs(y - room.ROOM[2]), abs(y - room.ROOM[3])]
    for a, b, c, e, top in room.BOXES:
        d.append(math.sqrt(max(a - x, 0, x - b) ** 2 + max(c - y, 0, y - e) ** 2 + max(z - top, 0) ** 2))
    return min(d)


if __name__ == "__main__":
    good = bad = 0

    def check(name, ok, detail=""):
        global good, bad
        good, bad = good + bool(ok), bad + (not ok)
        print("PASS" if ok else "FAIL", name, detail)

    furnish()
    a, b = (1.0, 2.0, 0.7), (-0.5, 0.3, -2.0)
    check("there and back", np.allclose(stitch.add(a, stitch.sub(a, b)), b))
    folder = tempfile.mkdtemp()
    s = stitch.Stitch(folder=folder)
    true, at, b, raw = drive(s, LAP)
    e = errors(s, true)
    check("a lap is put together", np.mean(e) < 0.04 and max(e) < 0.1, "views %d, off by %.3f m, at most %.3f" % (len(e), np.mean(e), max(e)))
    # five laps' worth of drift, forgotten
    true2, at, b2, raw = drive(s, LAP[:20], begin=(0, 0, 0), belief=(0.18, -0.12, 0.08), drift=0.0)
    v = s.look(seen(0.1, 0.3, 0.05), False)
    got = s.place(v, (0.3, 0.15, 0.15), 0.3, 0.2)
    check("back where he has been he finds his place", got and math.hypot(got[0][0] - 0.1, got[0][1] - 0.3) < 0.04 and abs(got[0][2] - 0.05) < 0.02, got)
    found = []
    for q in ((0.15, 0.4, 0.1), (-0.15, 0.75, 0.25), (0.1, 0.9, 1.2), (0.7, 0.9, 1.75), (0.0, 0.2, 0.3), (-0.3, 1.5, 3.0)):
        v = s.look(seen(*q), False)
        got = s.find(v)
        found.append(got and (round(math.hypot(got[0][0] - q[0], got[0][1] - q[1]), 3), round(abs(stitch.turned(got[0][2] - q[2])), 3), got[1]))
    v = s.look(seen(0.15, 0.4, 0.1), False)
    check("and without any idea where he is", sum(f is not None for f in found) >= 3 and all(f is None or f[0] < 0.12 and f[1] < 0.06 for f in found), found)
    old = room.WALL, room.FLOOR, room.BOX
    room.WALL, room.FLOOR, room.BOX = room.WALL[:, ::-1].copy(), room.FLOOR[::-1].copy(), room.BOX[::-1].copy()
    lies = [s.find(s.look(seen(*q), False)) for q in ((0, 0, 0), (0.5, 1, 1.5), (0, 1, 3.0), (0, 0.5, -1.2))]
    room.WALL, room.FLOOR, room.BOX = old
    check("another room is not taken for this one", not any(lies), lies)
    dark = s.look(np.zeros((480, 640, 3), np.uint8), False)
    check("a dark picture tells nothing", s.find(dark) is None and s.place(dark, (0, 0, 0)) is None)
    pts = np.array(s.cloud()[1]).reshape(-1, 4)[:, :3] / 100.0
    d = [to_surface(p) for p in pts]
    check("measured points lie on something", len(d) > 30 and np.median(d) < 0.09, "%d points, off by %.3f, 90%% by less than %.3f" % (len(d), np.median(d), np.percentile(d, 90)))
    import relief
    for v in s.views:           # as if it were known that all of it is floor
        v.deep = np.zeros((relief.KEPT, relief.KEPT), np.float16)
        v.shape = type("Flat", (), {"floor": np.ones((relief.KEPT, relief.KEPT), bool)})
    keep, s.shape_of = s.shape_of, lambda v: v.shape
    pic = s.picture()
    s.shape_of = keep
    for v in s.views:
        v.deep = v.shape = v.flat = None
    img = cv2.imdecode(np.frombuffer(pic[1], np.uint8), cv2.IMREAD_GRAYSCALE).astype(float)
    hits = []
    for x in np.arange(-0.6, 0.8, 0.1):             # free floor, against what is really painted on it
        for y in np.arange(1.0, 2.6, 0.1):
            c, r = int((x - pic[2]["x"]) / pic[2]["w"] * img.shape[1]), int((y - pic[2]["y"]) / pic[2]["l"] * img.shape[0])
            if img[r, c] > 20:
                hits.append((img[r - 1:r + 2, c - 1:c + 2].mean(), room.look(room.FLOOR, np.array([x + i * 0.02 for i in (-1, 0, 1)]), np.array([y] * 3)).mean()))
    like = np.corrcoef(np.array(hits).T)[0, 1]
    check("the floor picture shows the real floor in its place", len(hits) > 100 and like > 0.6, "%d spots, alike %.2f" % (len(hits), like))
    s.save()
    again = stitch.Stitch(folder=folder)
    check("kept", len(again.views) == len(s.views) and len(again.links) == len(s.links) and again.find(v) is not None and again.poses() == s.poses())
    size = sum(os.path.getsize(os.path.join(folder, f)) for f in os.listdir(folder))
    print("     %d kB for %d views" % (size / 1024, len(s.views)))
    with open(os.path.join(folder, "%d.npz" % s.views[2].n), "wb") as f:
        f.write(b"broken")
    check("one broken file costs one view", len(stitch.Stitch(folder=folder).views) == len(s.views) - 1)
    # how the camera sits
    base = simulator.mount()
    w = stitch.Stitch(lambda back=False: dict(base, tilt=base["tilt"] - 2, fov=base["fov"] + 4), tempfile.mkdtemp())
    drive(w, LAP)
    got = w.calibrate()
    check("he says nothing wrong about how the camera sits", got is None or abs(got["tilt"] - base["tilt"]) < 1.6 and abs(got["fov"] - base["fov"]) < 2.6, (base["tilt"], base["fov"], got, w.tried))
    got = s.calibrate()
    check("and leaves it alone when it is right", got is None or abs(got["tilt"] - base["tilt"]) + abs(got["fov"] - base["fov"]) < 2.5, got)
    stitch.MOST = 12
    s._thin()
    check("a view is dropped, the rest hangs together", len(s.views) == len(true) + len([1 for n in true2 if n not in true]) - 1 and max(errors(s, true)) < 0.12)
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
