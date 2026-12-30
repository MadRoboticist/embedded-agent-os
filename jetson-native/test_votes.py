#!/usr/bin/env python3
"""votes.py, and that lidar.py goes by it."""
import math
import sys
import time

import numpy as np

import lidar
import simulator
import votes

FAILED = [0, 0]


def check(name, ok, more=""):
    FAILED[not ok] += 1
    print("%s %s %s" % ("ok   " if ok else "FAIL ", name, "" if ok else more))


SITS = dict(lidar.DEFAULTS, on=True)


def turn(pose, things=(), room=3.0, noise=0.01, rnd=np.random.RandomState(1)):
    """Points (right, forward) of one turn, in a square room, with round things (x, y, radius) in it."""
    eye = votes._to(pose, np.array([[SITS["right"], SITS["ahead"]]]))[0]
    a = np.arange(360) * math.pi / 180
    d = np.stack([np.sin(a), np.cos(a)], 1)
    far = np.minimum(np.where(d[:, 0] > 0, room - eye[0], room + eye[0]) / np.maximum(np.abs(d[:, 0]), 1e-9), np.where(d[:, 1] > 0, room - eye[1], room + eye[1]) / np.maximum(np.abs(d[:, 1]), 1e-9))
    for x, y, r in things:
        m = d.dot([x - eye[0], y - eye[1]])
        off = (x - eye[0]) ** 2 + (y - eye[1]) ** 2 - m ** 2
        far = np.where((m > 0) & (off < r * r), np.minimum(far, m - np.sqrt(np.maximum(0, r * r - off))), far)
    far = far + rnd.normal(0, noise, 360)
    return votes._from(pose, eye + d * far[:, None])


def beams(p, up=0.45):
    return np.column_stack([p, np.full(len(p), up), np.ones(len(p))])


# ---- one turn and the ones before it
a, b = turn((0, 0, 0)), turn((0, 0, 0))
dust = b.copy()
dust[[40, 41, 200]] = [[0.8, 1.0], [0.82, 1.0], [-0.3, -1.6]]
got = votes.twice(dust, (0, 0, 0), [(a, (0, 0, 0))])
check("dust that only this turn hit is left out", not got[[40, 41, 200]].any() and got.sum() == 357, got.sum())
check("nothing before it: all is believed", votes.twice(dust, (0, 0, 0), []).all())
leg = [(1.0, 1.4, 0.02)]
p, q = (0.0, 0.0, 0.0), (0.05, 0.05, 0.12)
a, b = turn(p, leg), turn(q, leg)
at = np.hypot(*(votes._to(q, b) - [1.0, 1.4]).T) < 0.08
check("a chair leg stays, also while he turns", at.any() and votes.twice(b, q, [(a, p)])[at].all(), at.sum())
late = (0.02, 0.02, 0.05)                       # his own count comes a little late
check("also when his count of the turn lags behind", votes.twice(b, late, [(a, p)])[at].all())
check("when too little fits, all is believed", votes.twice(turn((0, 0, 0), room=5.0), p, [(a, p)]).all())

# ---- the scanner itself
s = lidar.Lidar(lambda port: None, lambda: None)
s.set = dict(SITS)
flat = [(d, 2.0) for d in range(0, 360, 2)]
one = [(d, 1.0) if d == 90 else (d, r) for d, r in flat]
with s._lock:
    s._turn, s._at, s._n, s._then, s._before = one, time.monotonic(), 5, (0, 0, 0), [(flat, time.monotonic(), (0, 0, 0))]
far = [math.hypot(x - SITS["right"], y - SITS["ahead"]) for x, y in s.dots()]
check("a stray hit is no obstacle for him", far and min(far) > 1.9, far and min(far))
check("but the beams are all there", len(s.beams()) == 180, len(s.beams()))
with s._lock:
    s._n, s._before = 6, [(one, time.monotonic(), (0, 0, 0))]
far = [math.hypot(x - SITS["right"], y - SITS["ahead"]) for x, y in s.dots()]
check("hit again, it is one", far and abs(min(far) - 1.0) < 0.01, far and min(far))


# ---- what the page shows
def near_to(v, x, y, r=0.2):
    c = (np.array(v.picture()["cubes"]).reshape(-1, 3) + 0.5) * votes.CELL
    return int((np.hypot(c[:, 0] - x, c[:, 1] - y) < r).sum()) if len(c) else 0


v, box = votes.Votes(), [(1.5, 0.5, 0.15)]
for i in range(6):
    v.feed(beams(turn((0, 0, 0), box)), SITS, (0, 0, 0), "m", (0, 0, 0))
check("from one place, however often, it is one look", not v.picture()["cubes"])
path = [(0.0, 0.1 * i, 0.0) for i in range(1, 7)]
for i, h in enumerate(path):
    b = turn(h, box)
    if i == 3:
        b[100:104] = votes._from(h, np.array([[1.0, -1.0]] * 4))
    v.feed(beams(b), SITS, h, "m", h)
check("a wall and a box show after some looks", near_to(v, 1.4, 0.5) and near_to(v, 3.0, 0.5) and near_to(v, 0, 3.0), v.picture()["cubes"][:30])
check("what was hit once doesn't", not near_to(v, 1.0, -1.0))
for i in range(8):
    v.feed(beams(turn(path[-1])), SITS, path[-1], "m", path[-1])
check("it goes when the beams pass where it was", not near_to(v, 1.4, 0.5) and near_to(v, 3.0, 0.5))
n = v.version
v.feed(beams(turn(path[-1])), SITS, path[-1], "m", path[-1])
check("nothing new, nothing to send", v.version - n <= 1)
v.feed(beams(turn((1.0, 0, 0))), SITS, (1.0, 0, 0), "m", path[-1])
w = votes.Votes()
w.feed(beams(turn((0, 0, 0), box)), SITS, (0, 0, 0), "m", (0, 0, 0), (), [(1.35, 0.45, 0.6)])
check("what his cameras measure there, too, needs no more looks", near_to(w, 1.4, 0.5, 0.25) and not near_to(w, 3.0, 0.5))
check("the map put right: he begins anew", not v.picture()["cubes"])

v = votes.Votes()
for i in range(20):                             # something of his own that goes along, half a meter from him
    h = (0.0, 0.08 * i - 0.8, 0.1 * i)
    b = turn(h)
    b[70:75] = [[simulator.shape()[2] + 0.5, 0.02 * k] for k in range(5)]
    v.feed(beams(b), SITS, h, "m", h)
c = (np.array(v.picture()["cubes"]).reshape(-1, 3) + 0.5) * votes.CELL
inside = int((np.abs(c[:, :2]).max(1) < 2.6).sum())
check("what goes along with him leaves nothing behind", inside <= 2 and len(c) > 60, (inside, len(c)))

v = votes.Votes()
for i in range(12):                             # a beam that was thought to be level meets the floor
    h = (0.0, 0.0, 0.1 * i)
    v.feed(np.column_stack([turn(h), np.full(360, 0.15), np.ones(360)]), SITS, h, "m", h)
check("far away and just above the floor, it may be the floor", not v.picture()["cubes"])

t = time.time()
many = votes.Votes()
for i in range(20):
    h = (0.0, 0.08 * i - 0.8, 0.05 * i)
    many.feed(beams(turn(h, box)), SITS, h, "m", h, [(x * 0.2, y * 0.2) for x in range(-15, 15) for y in range(-15, 15)])
ms = (time.time() - t) / 20 * 1000
check("it takes little time (%.0f ms)" % ms, ms < 60)
import tempfile
home = tempfile.mkdtemp()
many.home = lambda: home
many.save()
again = votes.Votes()
again.home = lambda: home
again.feed(beams(turn(h, box)), SITS, h, "m", (0.0, 0.0, 0.0))
was, now = [set(map(tuple, np.array(q.picture()["cubes"]).reshape(-1, 3).tolist())) for q in (many, again)]
check("after a restart they are still there", len(was) > 20 and len(was & now) > 0.9 * len(was), (len(was), len(was & now)))
for i in range(8):
    p = (0.0, 0.08 * i - 0.2, 0.05 * i)
    again.feed(beams(turn(p)), SITS, p, "m", p)
check("but what is gone by now doesn't stay", near_to(many, 1.4, 0.5, 0.25) and not near_to(again, 1.4, 0.5, 0.25))
print("RESULT %d passed, %d failed" % tuple(FAILED))
sys.exit(1 if FAILED[1] else 0)
