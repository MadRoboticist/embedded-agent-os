#!/usr/bin/env python3
"""Drives in made-up rooms, as lessons for goals.py: which stick gets him to a place when things stand in the way.

Real drives are few, and they have to teach two things at once: how his chair answers the stick, and how one goes around what the laser
scanner sees. The second is the same in any room, so it can be practiced where the truth is known and nothing gets hurt. planner.py
finds the way there and drives it.

His real chair isn't known well enough to copy. So each made-up one is a little different: faster or slower, later to answer, pulling to
one side. Then nothing about one chair can be learned here, and that has to come from the real drives. A made-up picture looks
nothing like a real one, so there are none.

These lessons are kept apart from the real ones. Whether they help is decided on real drives only, see goals.Model.
Python 3.6 compatible. Test: test_goals.py"""
import math
import random

import goals
import lidar
import planner
import simulator

DT = 0.1
SITS = {"turn": 0.0, "ahead": -0.35, "right": 0.0, "height": 0.44, "flip": False, "tilt": 12.0, "lean": 0.0}


def _room(rnd):
    w, l = rnd.uniform(4.5, 9.0), rnd.uniform(4.5, 9.0)
    room = (-w / 2, w / 2, -l / 2, l / 2)
    walls = [{"x": 0.0, "y": s * (l / 2 + 0.05), "w": w, "l": 0.1, "turn": 0.0} for s in (-1, 1)] + [{"x": s * (w / 2 + 0.05), "y": 0.0, "w": 0.1, "l": l, "turn": 0.0} for s in (-1, 1)]
    things = []
    for _ in range(rnd.randint(4, 11)):
        a, b = rnd.uniform(0.1, 1.6), rnd.uniform(0.1, 0.9)
        t = {"x": rnd.uniform(-w / 2, w / 2), "y": rnd.uniform(-l / 2, l / 2), "w": a, "l": b, "turn": rnd.uniform(0, math.pi)}
        if math.hypot(t["x"], t["y"]) > 1.0 + max(a, b) / 2:
            things.append(t)
    return room, walls + things


def _cast(eye, ways, things):
    """How far it is from there in each direction (radians) until something stands there."""
    import numpy as np
    dx, dy, far = np.sin(ways), np.cos(ways), np.full(len(ways), 99.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        for t in things:
            c, s = math.cos(t["turn"]), math.sin(t["turn"])
            ex, ey = eye[0] - t["x"], eye[1] - t["y"]
            near, out = np.full(len(ways), -99.0), np.full(len(ways), 99.0)
            for o, d, half in ((ex * c - ey * s, dx * c - dy * s, t["w"] / 2), (ex * s + ey * c, dx * s + dy * c, t["l"] / 2)):
                d = np.where(np.abs(d) < 1e-9, 1e-9, d)
                a, b = (-half - o) / d, (half - o) / d
                near, out = np.maximum(near, np.minimum(a, b)), np.minimum(out, np.maximum(a, b))
            far = np.where((near <= out) & (near > 0), np.minimum(far, near), far)
    return far


def _seen(p, q, ok):
    import numpy as np
    p, q = p[ok], q[ok]
    every, out = 360 // goals.SCAN, np.zeros(goals.SCAN)
    k, d = (((np.degrees(np.arctan2(p, q)) + every / 2.0) % 360) // every).astype(int), np.round(100 * np.hypot(p, q))
    for i, v in zip(k, d):
        if not out[i] or v < out[i]:
            out[i] = v
    return out


def deep(things, pose, rnd):
    """The same of the depth camera on his head, which looks ahead and not so far."""
    import numpy as np
    a = np.radians(np.arange(-38, 38, 3) + rnd.uniform(0, 3))
    x, y, h = pose
    eye = x + 0.3 * math.sin(h), y + 0.3 * math.cos(h)
    far = _cast(eye, a + h, things) * rnd.uniform(0.98, 1.02)
    return _seen(far * np.sin(a), far * np.cos(a) + 0.3, (far > 0.3) & (far < 4.0))


def scan(things, pose, rnd):
    """What drive_recorder.py keeps of a turn of the scanner: the nearest in each tenth of a right angle or so, in cm from his axle, 0 for nothing."""
    import numpy as np
    a = np.radians(np.arange(0, 360, 2.0))
    post = np.abs((a + math.pi) % (2 * math.pi) - math.pi) < 0.54       # his seat post
    x, y, h = pose
    eye = x + SITS["ahead"] * math.sin(h), y + SITS["ahead"] * math.cos(h)
    far = _cast(eye, a + h, things) * rnd.uniform(0.99, 1.01)
    ok = ~post & (far < lidar.FAR_M)
    return _seen(far * np.sin(a), far * np.cos(a) + SITS["ahead"], ok)


def chair(rnd):
    return {"speed": rnd.uniform(0.6, 1.2), "turn": rnd.uniform(0.6, 1.2), "late": rnd.uniform(0.1, 0.6), "pull": rnd.gauss(0, 0.05), "slip": rnd.uniform(0.0, 0.15)}


def drive(rnd, his=None, seconds=40.0, sloppy=0.08):
    """One drive in one room to a few places, as goals.lessons() gives it. his: how the chair answers, see chair(). None if there was no way."""
    import numpy as np
    his, (room, things) = his or chair(rnd), _room(rnd)
    shape, dial = simulator.shape(), simulator.pace(rnd.choice([0, 0, 1, 2, 3, 5, 7, 10]))
    top, turn = simulator.size("speed") * dial, math.radians(simulator.size("turn")) * dial
    x = y = v = w = 0.0
    h, way, log, eager, off = rnd.uniform(-3.1, 3.1), None, [], rnd.uniform(0.5, 1.0), [0.0, 0.0]
    for i in range(int(seconds / DT)):
        if way is None:
            for _ in range(4):
                goal = rnd.uniform(room[0], room[1]), rnd.uniform(room[2], room[3])
                got = planner.route([q + 0.05 for q in shape], things, (x, y, h), None, goal, 0.5) if math.hypot(goal[0] - x, goal[1] - y) > 1.0 else {"why": ""}
                if "why" not in got:
                    way, wait = got, rnd.randint(0, 12)
                    break
            else:
                break
        want = (0.0, 0.0) if wait > 0 else planner.follow(way, (x, y, h), top, turn)
        wait -= 1
        if want is None:
            way, want = None, (0.0, 0.0)
        off = [0.9 * o + rnd.gauss(0, sloppy * 0.4) for o in off]       # nobody holds a stick quite still
        s = [max(-1.0, min(1.0, q * eager + (o if q else 0.0))) for q, o in zip(want, off)]
        log.append((x, y, h, s[0], s[1], w))
        k = min(1.0, DT / his["late"])
        v += k * (s[0] * top * his["speed"] - v)
        w += k * ((s[1] + his["pull"] * abs(s[0])) * turn * his["turn"] - w)
        go = v * (1 - his["slip"] * abs(s[1]))
        x, y, h = x + go * DT * math.sin(h + w * DT / 2), y + go * DT * math.cos(h + w * DT / 2), h + w * DT
        me = planner.corners(x, y, h, *shape)
        if any(planner.overlap(me, planner.corners(t["x"], t["y"], t["turn"], t["l"] / 2, t["l"] / 2, t["w"] / 2)) for t in things):
            break                               # that is no example. What led there goes, too
    n, out = int(max(goals.AHEAD_S) / DT), []
    for i in range(0, len(log) - 2 * n, int(goals.EVERY_S / DT)):
        x, y, h = log[i][:3]
        row = {"scan": scan(things, (x, y, h), rnd).tolist(), "deep": deep(things, (x, y, h), rnd).tolist(), "spin": math.degrees(log[i][5]), "rolls": float(abs(log[i][3]) + abs(log[i][4]) > 0.05), "t": i * DT}
        stick = np.mean([q[3:5] for q in log[i:i + 10]], 0)
        for secs in goals.AHEAD_S:
            to = log[i + int(secs / DT)]
            dx, dy = to[0] - x, to[1] - y
            there = dx * math.cos(h) - dy * math.sin(h), dx * math.sin(h) + dy * math.cos(h), planner.turned(to[2] - h)
            if goals.tells(there, stick if np.hypot(*stick) >= goals.MOVES else None):
                out.append(dict(goals.moment(row, there, secs, {}), dial=dial, stick=stick, row=i))
    return goals.grids(out) if out else None


def drives(n, seed=0, stop=lambda: False, his=None):
    """So many drives. None if stopped."""
    rnd, out = random.Random(seed), []
    while len(out) < n:
        if stop():
            return None
        got = drive(rnd, his)
        if got is not None:
            out.append(got)
    return out
