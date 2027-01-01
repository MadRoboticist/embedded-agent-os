#!/usr/bin/env python3
"""quick.c comes to the same as numpy in along.py, and without a compiler numpy goes on alone."""
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="quick-test-")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import along
import quick
import walls

bad, good = [], 0


def check(name, ok, *more):
    global good
    good += bool(ok)
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  " + repr(more)[:400]))
    if not ok:
        bad.append(name)


def drive(seed, speed):
    """What along.py says on the same drive between clutter: [(when, metres, known, speeds)], and ms for each turn."""
    rng, w, way, out, ms = np.random.RandomState(seed), along.Along(), 0.0, [], []
    things = np.stack([rng.uniform(-3, 3, 90), rng.uniform(-4, 9, 90)], 1)
    for k in range(70):
        way += speed(k * 0.15) * 0.15
        p = things - [0.0, way]
        p = p[np.hypot(p[:, 0], p[:, 1]) < 4] + rng.normal(0, 0.01, (int((np.hypot(p[:, 0], p[:, 1]) < 4).sum()), 2))
        t = time.time()
        got = w.feed(k * 0.15, p, 0.0, speed(k * 0.15))
        ms.append((time.time() - t) * 1000)
        if got:
            out.append(got + (w.speed(),))
    return out, float(np.median(ms))


def look(seed, n=90):
    """Rows of walls._together(): what he saw around him, some of it at the edge of the map or beyond."""
    rng = np.random.RandomState(seed)
    a, far = rng.uniform(0, 6.3, n), rng.uniform(0.6, 7, n)
    return np.column_stack([np.sin(a) * far, np.cos(a) * far, rng.uniform(-0.1, 2.8, n), np.zeros(n), np.full(n, -0.35)]).astype(np.float32)


def draws():
    """The whole map after many looks from different places."""
    hit, high = np.zeros((walls.N, walls.N), np.uint8), np.zeros((walls.N, walls.N), np.uint8)
    for k in range(60):
        walls._draw(hit, high, look(k % 7).tobytes(), (0.02 * k, 0.03 * k, 0.05 * k) if k % 10 else (19.0, -19.5, 0.4), 0.305)
    return hit, high


def places():
    """Where he is on a map of walls, for several guesses: [(place, share, points, rows)]"""
    rng, side = np.random.RandomState(4), 2 * walls.ROOM
    raw = np.stack([rng.uniform(0, 358, 400), rng.uniform(1, 6.5, 400)], 1).astype(np.float32).tobytes()
    s, shape = {"turn": 0.0, "ahead": 0.0, "right": 0.0, "height": 1.0, "flip": False, "tilt": 0.0, "lean": 0.0}, (0.55, 0.45, 0.33)
    rows = [(raw, (0.0, 0.0, 0.0), 0.0, 0.1)]
    hit, high = np.zeros((walls.N, walls.N), np.uint8), np.zeros((walls.N, walls.N), np.uint8)
    for _ in range(4):
        walls._draw(hit, high, walls._together(rows, s, shape, walls.CELL).astype(np.float32).tobytes(), (0.5, -0.3, 0.4), 1.0)
    a = walls.MID - walls.ROOM
    cut = walls._packed(hit[a:a + side, a:a + side])[0]
    return [walls.here(rows, s, shape, cut, [], side, (a, a), (0.5 + x, -0.3 + y, 0.4 + h), wide) for x, y, h, wide in
            ((0, 0, 0, False), (0.13, -0.08, 0.03, False), (-0.2, 0.15, -0.05, False), (0.6, -0.5, 0.04, True))]


keep, which = quick._lib, quick.shutil.which
quick.shutil.which = lambda name: None
check("without a compiler there is none", quick.build() is None and quick.LIB() is None)
quick._begun = True
rng = np.random.RandomState(1)
a, b, ways = rng.uniform(-3, 3, (61, 2)), rng.uniform(-3, 3, (48, 2)), np.arange(-40, 41) * 0.02
speeds = [(1, lambda t: 0.3), (2, lambda t: 0.0), (3, lambda t: -0.2), (4, lambda t: 0.5 * np.sin(t)), (5, lambda t: 0.9)]
slow, by_numpy = along.curve(a, b, 0.2, ways), [drive(*s) for s in speeds]
map_, at = draws(), places()
check("and numpy does it", len(slow) == 81 and len(by_numpy[0][0]) > 50)
quick.shutil.which = which
if which("gcc") is None and which("cc") is None:
    print("SKIP  there is no compiler here")
else:
    check("it is built", quick.build() is not None and os.listdir(quick.DIR) == [os.path.basename(quick.path())], os.listdir(quick.DIR))
    fast = along.curve(a, b, 0.2, ways)
    check("two turns fit as well", np.abs(fast - slow).max() < 1e-5, np.abs(fast - slow).max())
    by_c = [drive(*s) for s in speeds]
    off = [max(abs(p[1] - q[1]) for p, q in zip(x[0], y[0])) for x, y in zip(by_c, by_numpy)]
    check("the same way on every drive, to a millimetre", max(off) < 0.001 and all(len(x[0]) == len(y[0]) for x, y in zip(by_c, by_numpy)), off)
    check("as sure of it", all(p[2] == q[2] for x, y in zip(by_c, by_numpy) for p, q in zip(x[0], y[0])))
    check("and as fast", max(abs(p[3] - q[3]) for x, y in zip(by_c, by_numpy) for p, q in zip(x[0], y[0])) < 0.011)
    t = draws()
    check("the map of the walls is the same in every cell", all((p == q).all() for p, q in zip(t, map_)) and (t[0] > 0).sum() > 300, [(p != q).sum() for p, q in zip(t, map_)], (t[0] > 0).sum())
    check("and again: nothing is left over from before", all((p == q).all() for p, q in zip(draws(), map_)))
    off = [max(abs(a - b) for a, b in zip(p[0], q[0])) + abs(p[1] - q[1]) for p, q in zip(places(), at)]
    check("the same place on it", max(off) < 1e-4, off)
    check("which is the right one", max(abs(a - b) for p in at for a, b in zip(p[0], (0.5, -0.3, 0.4))) < 0.03, [p[:2] for p in at])
    n, c = [np.median([d[1] for d in k]) for k in (by_numpy, by_c)]
    print("ms for each turn: numpy %.1f, C %.1f" % (n, c))
    check("in much less time", c < 0.5 * n, n, c)
    t = time.time()
    quick._lib = None
    check("the next time it is only loaded", quick.build() is not None and time.time() - t < 0.5)
    os.remove(quick.path())
    quick._lib, quick._begun = None, False
    check("nobody waits while it is built", quick.LIB() is None)
    while quick.LIB() is None and time.time() - t < 60:
        time.sleep(0.05)
    check("and then it is there", quick.LIB() is not None)

print("RESULT %d passed, %d failed" % (good, len(bad)))
sys.exit(1 if bad else 0)
