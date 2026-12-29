"""A made-up laser scanner in a room of straight walls, for the tests."""
import math

import numpy as np

import scans


def box(x0, x1, y0, y1):
    return [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]


def scan(pose, walls, s, own=(), noise=0.008, n=400, rnd=np.random.RandomState(3), moves=(0, 0, 0), period=0.1, ceiling=2.6):
    """[(degrees, metres)] as the scanner gives them. s may say how it is tipped ("tilt", "lean"): then it sees the floor and the ceiling too. moves: his speed while it turns, and pose is how he stands at the end."""
    seg = np.array(walls, float)
    his = np.array(own, float).reshape(-1, 2, 2)
    out = []
    for i in range(n):
        deg = 360.0 * i / n
        ago = (1 - i / float(n)) * period
        at = scans.add(pose, tuple(-m * ago for m in moves))
        a = math.radians((-deg if s["flip"] else deg) + s["turn"])
        t, l = math.radians(s.get("tilt", 0)), math.radians(s.get("lean", 0))       # down toward the back, down to his right
        r_, f_, z_ = math.sin(a) * math.cos(l), math.sin(a) * math.sin(l) * math.sin(t) + math.cos(a) * math.cos(t), math.cos(a) * math.sin(t) - math.sin(a) * math.sin(l) * math.cos(t)
        a, level = math.atan2(r_, f_), math.hypot(r_, f_)
        eye = scans.where(at, np.array([[s["right"], s["ahead"]]]))[0]
        best = 99.0 if abs(z_) < 1e-6 else (s["height"] / -z_ if z_ < 0 else (ceiling - s["height"]) / z_) * level     # what stands there may be nearer
        if z_ < -1e-6:
            best *= 1 + s.get("bend", 0) * max(0.0, r_)     # a floor that slopes away on his right
        for lines, e, h in ((seg, eye, at[2] + a), (his, (s["right"], s["ahead"]), a)):
            if not len(lines):
                continue
            d = np.array([math.sin(h), math.cos(h)])
            p, q = lines[:, 0] - e, lines[:, 1] - lines[:, 0]
            den = d[0] * q[:, 1] - d[1] * q[:, 0]
            den = np.where(abs(den) < 1e-9, 1e-9, den)
            t, u = (p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]) / den, (p[:, 0] * d[1] - p[:, 1] * d[0]) / den
            hit = t[(t > 0.15) & (u >= 0) & (u <= 1)]
            if len(hit):
                best = min(best, hit.min())
        best /= level
        if best < 12 and rnd.rand() > 0.03:
            out.append((deg, max(0.15, best * (1 + noise * 0.4 * rnd.randn()) + noise * rnd.randn())))
    return out
