#!/usr/bin/env python3
"""Test of along.py: how far he goes, by a tipped scanner that sees little but the floor line behind him and clutter beside him."""
import math
import sys
import time

import numpy as np

import along
import apart
import fusion
import lidar
import scans

bad, good = [], 0


def check(name, ok, *more):
    global good
    good += bool(ok)
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  " + repr(more)[:400]))
    if not ok:
        bad.append(name)


S = {"on": True, "turn": -178.7, "ahead": -0.35, "right": 0.0, "height": 0.305, "flip": False, "tilt": 8.3, "lean": -0.6}
SHAPE = (0.55, 0.45, 0.33)
rng = np.random.RandomState(3)
# clutter along both sides of a lane, each thing with a height of its own
THINGS = [(side * (1.3 + 0.9 * rng.rand()), y + 0.3 * rng.rand(), 0.08 + 0.1 * rng.rand(), 0.3 + 1.2 * rng.rand()) for side in (-1, 1) for y in np.arange(-4, 11, 0.55)]


def turn_at(x, y, h, things=THINGS, noise=0.01):
    """What the scanner measures from there: [(degrees, metres)], the floor too."""
    (rx, ry, rz), (_, fy, fz) = lidar.axes(S)
    out = []
    for deg in np.arange(0, 360, 2.2):
        a = math.radians(deg + S["turn"])
        u, v = math.sin(a), math.cos(a)
        dx, dy, dz = u * rx, u * ry + v * fy, u * rz + v * fz
        best = S["height"] / -dz if dz < -0.02 else 9.0
        gx, gy = dx * math.cos(h) + dy * math.sin(h), dy * math.cos(h) - dx * math.sin(h)
        ox, oy = x + S["ahead"] * math.sin(h), y + S["ahead"] * math.cos(h)
        for tx, ty, r, high in things:
            b = (tx - ox) * gx + (ty - oy) * gy
            d2 = (tx - ox) ** 2 + (ty - oy) ** 2
            l2 = gx * gx + gy * gy
            m = d2 - b * b / l2
            if b > 0 and m < r * r:
                f = (b / math.sqrt(l2) - math.sqrt(r * r - m)) / math.sqrt(l2)
                if 0.1 < f < best and S["height"] + f * dz < high:
                    best = f
        if best < 7.0:
            out.append((deg, best + noise * rng.randn()))
    return out


def drive(speed, seconds, turn=lambda t: 0.0, things=THINGS, every=0.2, missing=()):
    """What comes out: [(when, metres, known)], and the truth: when -> metres."""
    w, x, y, h, way, t, truth, out = along.Along(), 0.0, 0.0, 0.0, 0.0, 0.0, [(0.0, 0.0)], []
    while t < seconds:
        for _ in range(10):
            v, r = speed(t), turn(t)
            h += r * every / 10
            x, y, way, t = x + math.sin(h) * v * every / 10, y + math.cos(h) * v * every / 10, way + v * every / 10, t + every / 10
            truth.append((t, way))
        if any(a < t < b for a, b in missing):
            continue
        got = w.feed(t, along.points(turn_at(x, y, h, things), S, SHAPE, 0.0, 0.0, 0.0), h, 0.0)
        if got:
            out.append(got)
    k = np.array(truth)
    return out, lambda at: float(np.interp(at, k[:, 0], k[:, 1])), w


begun = time.time()
out, true, w = drive(lambda t: 0.0 if t < 2 else min(0.3, 0.1 * (t - 2)), 14)
off = [m - true(t) for t, m, _ in out]
check("3 m between clutter, with the floor behind him in view: right to a twentieth", true(out[-1][0]) > 2.7 and abs(off[-1]) < 0.05 * true(out[-1][0]), off[-1], true(out[-1][0]))
check("and all along the way", max(abs(v) for v in off) < 0.15, max(off), min(off))
check("he says that he knows it", np.mean([k for _, _, k in out[5:]]) > 0.8, np.mean([k for _, _, k in out[5:]]))
p = [along.points(turn_at(0, 0, 0), S, SHAPE, 0.1, 0.0, 0.0), along.points(turn_at(0, 0, 0, []), S, SHAPE, 0.1, 0.0, 0.0)]
check("the floor itself isn't among what he goes by", len(p[0]) >= 30 and len(p[1]) < 5, len(p[0]), len(p[1]))
out, true, w = drive(lambda t: 0.0, 4)
check("he stands", abs(out[-1][1]) < 0.03, out[-1])
out, true, w = drive(lambda t: -0.15, 6)
check("backward", abs(out[-1][1] - true(out[-1][0])) < 0.08, out[-1], true(out[-1][0]))
out, true, w = drive(lambda t: 0.25, 8, lambda t: 0.15)
check("in a curve it is the way along the curve", abs(out[-1][1] - true(out[-1][0])) < 0.15, out[-1], true(out[-1][0]))
out, true, w = drive(lambda t: 0.25, 8, missing=[(3, 5)])
check("two seconds without the scanner: it says that a part is missing", w.breaks == 1 and [t for t, _, _ in out if 3.3 < t < 4.5] == [], w.breaks)
lane = [(side * 1.6, y, 0.1, 2.0) for side in (-1, 1) for y in np.arange(-6, 14, 0.12)]
out, true, w = drive(lambda t: 0.25, 5, things=lane)
said = [None]
f, went, k = fusion.Fusion([fusion.Tap("along", lambda: said[0])]), 0.0, 0
for i in range(1, 50):
    while k < len(out) and out[k][0] + 0.6 <= 0.1 * i:
        said[0], k = (out[k][0], (0.0, out[k][1], 0.0), out[k][2], 0), k + 1
    went += f.tick(0.1 * i, [(0.1, (0.25, 0.0), 0.3, True, (0.25, 0.0))])[0][1]
check("between two smooth walls he seems to stand. While he is told to drive that isn't believed", out[-1][1] < 0.3 and went > 0.9, out[-1], went)
print("%.0f s" % (time.time() - begun))


# ---- beside all else
class Felt(object):
    rate, breaks = 0.0, 0

    def counted(self, at):
        return self.breaks, 0.0


class Here(object):
    gone = False

    def ask(self, name, *args):
        if self.gone:
            raise apart.Gone("not yet")
        return apart.JOBS[name](*args)


now = [100.0]
b = along.Beside(Felt(), Here(), clock=lambda: now[0])
tap, way, y = fusion.Tap("along", b.count), 0.0, 0.0


def go(n, v, told=True):
    global y, way
    for _ in range(n):
        now[0], y = now[0] + 0.2, y + 0.2 * v
        b.put(now[0], turn_at(0, y, 0), S, SHAPE, 0.0, v, told)
        b.step()
        got = tap.new()
        way += got[2] if got and got[1] is not None else 0.0


check("nobody counts before it tells", b.count() is None)
go(25, 0.25)
check("fusion.py gets how far he went", abs(way - (y - 0.45 * 0.25)) < 0.12 and b.count()[2], way, y)
now[0] += 2.0
check("it is silent: it doesn't count any more", b.count() is None)
go(10, 0.0, False)
at = b.count()[1][1]
go(15, 0.0, False)
check("he stands and is told nothing: not a millimetre by the noise", abs(b.count()[1][1] - at) < 0.001, b.count()[1][1] - at)
was = b.count()[3]
b.gyro.breaks = 1
go(8, 0.0)
check("the motion sensor was gone: what it told before doesn't go on", b.count()[3] != was, was, b.count())
b.apart.gone, n = True, b.count()
go(3, 0.2)
check("without the other program it says nothing new, and nobody waits", b.count() is None or b.count() == n)
p = apart.Apart()
b.apart, t = p, time.time()
b._got = None
while time.time() - t < 40 and b.count() is None:
    go(1, 0.2)
    time.sleep(0.02)
check("and in a program of its own it works as here", b.count() is not None)
p.close()
print("RESULT %d passed, %d failed" % (good, len(bad)))
sys.exit(1 if bad else 0)
