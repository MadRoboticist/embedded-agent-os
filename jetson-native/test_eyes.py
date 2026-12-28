#!/usr/bin/env python3
"""Measuring his movement from pictures of a made-up room, drawn from the angles, apart from the code under test."""
import math
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIPPED: needs numpy and OpenCV")
    sys.exit(0)
import eyes
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


rnd = np.random.RandomState(3)
SIZE = simulator.sizes()
AHEAD = simulator.camera_ahead()
HIGH, TILT, FOV = SIZE["camera"], math.radians(SIZE["tilt"]), math.radians(SIZE["fov"])
W, H = 640, 480


def pattern(rough):
    """A surface with blotches of several sizes, 5 mm to a pixel, 5 m across, repeating."""
    out = np.zeros((1024, 1024), np.float32)
    for size, much in ((8, 25), (32, 25), (128, rough), (256, rough)):
        out += much * cv2.resize(rnd.rand(size, size).astype(np.float32) - 0.5, (1024, 1024), interpolation=cv2.INTER_LINEAR)
    return out + 120


FLOOR, WALL, BOX = pattern(60), pattern(35), pattern(70)
# x from, to, y from, to, top: a couch, a table on the right, a box
BOXES = [(-2.4, -1.5, 0.5, 2.4, 0.8), (1.3, 2.4, 1.2, 1.9, 0.75), (-0.4, 0.1, 3.2, 3.6, 0.5)]
ROOM = (-2.6, 2.6, -2.2, 4.4)
APART = 0.0                     # metres between the parts of the pattern on two walls
ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)


def rays(tilt, fov):
    f = W / 2 / math.tan(fov / 2)
    a, b = (xs - W / 2) / f, (ys - H / 2) / f
    return a, math.cos(tilt) - b * math.sin(tilt), -math.sin(tilt) - b * math.cos(tilt)


RAYS = rays(TILT, FOV)


def look(tex, u, v):
    return tex[(v * 200).astype(int) % tex.shape[0], (u * 200).astype(int) % tex.shape[1]]


def picture(x, y, h, arm=True, light=1.0, person=None, mount=None):
    """What he sees with the middle of his axle at x, y, facing h clockwise from +y."""
    (RIGHT, FORWARD, UP), HIGH, AHEAD = RAYS, globals()["HIGH"], globals()["AHEAD"]
    if mount:
        (RIGHT, FORWARD, UP), HIGH, AHEAD = rays(math.radians(mount["tilt"]), math.radians(mount["fov"])), mount["camera"], mount["ahead"]
        h += math.pi if mount["back"] else 0
    dx, dy = RIGHT * math.cos(h) + FORWARD * math.sin(h), -RIGHT * math.sin(h) + FORWARD * math.cos(h)
    cx, cy = x + AHEAD * math.sin(h), y + AHEAD * math.cos(h)
    far, img = np.full((H, W), 1e9, np.float32), np.zeros((H, W), np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        def put(t, ok, tex, u, v, dim):
            hit = ok & (t > 0.05) & (t < far)
            far[hit] = t[hit]
            img[hit] = look(tex, u[hit], v[hit]) * dim
        t = -HIGH / UP
        put(t, UP < 0, FLOOR, cx + dx * t, cy + dy * t, 1.0)
        for k, (edge, d, c) in enumerate(((ROOM[0], dx, cx), (ROOM[1], dx, cx), (ROOM[2], dy, cy), (ROOM[3], dy, cy))):
            t = (edge - c) / d
            put(t, t > 0, WALL, cx + dx * t + cy + dy * t + k * APART, HIGH + UP * t, 0.9)
        for n, (x0, x1, y0, y1, top) in enumerate(BOXES + ([person] if person else [])):
            for edge, d, c, d2, c2, lo, hi in ((x0, dx, cx, dy, cy, y0, y1), (x1, dx, cx, dy, cy, y0, y1), (y0, dy, cy, dx, cx, x0, x1), (y1, dy, cy, dx, cx, x0, x1)):
                t = (edge - c) / d
                along, z = c2 + d2 * t, HIGH + UP * t
                put(t, (along > lo) & (along < hi) & (z > 0) & (z < top), BOX, along - lo + n, z, 0.8)
            t = (top - HIGH) / UP
            put(t, (cx + dx * t > x0) & (cx + dx * t < x1) & (cy + dy * t > y0) & (cy + dy * t < y1), BOX, cx + dx * t - x0, cy + dy * t - y0 + n, 1.1)
    if arm:         # his own arm is always in the same place
        img[:, 20:90] = BOX[:H, 20:90] * 1.3
    img = img * light + rnd.normal(0, 3, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


def drive(steps, m=None, begin=(0.0, 0.0, 0.0), **kw):
    """steps: (forward meters, turn radians) per picture. Returns what was seen and what was true, from the begin."""
    m = m or eyes.Moves()
    x, y, h = begin
    seen, spent = 0, []
    m.feed(picture(x, y, h, **kw))
    x0, y0, h0 = m.x, m.y, m.h
    for way, turn in steps:
        x, y, h = x + way * math.sin(h + turn / 2), y + way * math.cos(h + turn / 2), h + turn
        img = picture(x, y, h, **kw)
        t = time.time()
        seen += m.feed(img)
        spent.append(time.time() - t)
    return (m.x - x0, m.y - y0, m.h - h0), (x - begin[0], y - begin[1], h - begin[2]), seen / float(len(steps)), 1000 * sum(spent) / len(spent), m


def close(name, steps, far=0.05, angle=2.0, least=0.95, **kw):
    s, r, part, ms, m = drive(steps, **kw)
    off = math.hypot(s[0] - r[0], s[1] - r[1])
    check(name, off < far and abs(s[2] - r[2]) < math.radians(angle) and part >= least,
          "true %.2f %.2f %.1f\u00b0, seen %.2f %.2f %.1f\u00b0, known %d%%, %.0f ms" % (r[0], r[1], math.degrees(r[2]), s[0], s[1], math.degrees(s[2]), part * 100, ms))
    return m


if __name__ == "__main__":
    if os.environ.get("SHOW"):
        cv2.imwrite(os.environ["SHOW"], picture(0, 0, 0))
    close("standing still adds nothing", [(0, 0)] * 25, far=0.003, angle=0.1)
    close("1.5 m forward", [(0.05, 0)] * 30)
    close("as slowly as he can", [(0.02, 0)] * 40)
    for begin, step in (((0.5, 0.5, 0.8), 0.02), ((0.5, 0.5, 0.8), 0.05), ((-0.5, 0.2, -0.8), 0.02), ((0.0, 0.4, 0.75), 0.02)):
        m, (x, y, h), known, seen = eyes.Moves(), begin, 0.0, 0.0
        m.feed(picture(x, y, h))
        for _ in range(int(0.4 / step)):
            x, y, was = x + step * math.sin(h), y + step * math.cos(h), (m.x, m.y)
            if m.feed(picture(x, y, h)) and m.good_way:
                known, seen = known + step, seen + math.hypot(m.x - was[0], m.y - was[1])
        check("furniture right in front of him never makes the way longer", seen < known * 1.15 + 0.03, (begin, step, "known for %.2f m, seen %.2f m" % (known, seen)))
    m = close("a quarter turn on the spot", [(0, math.radians(3))] * 30)
    check("his own arm is recognized as his", m.stuck is not None and (m.stuck > 6).sum() >= 4)
    close("backward", [(-0.05, 0)] * 24)
    close("left, and quicker", [(0, math.radians(-6))] * 15)
    close("a curve", [(0.05, math.radians(1.5))] * 30)
    close("all the way around", [(0, math.radians(5))] * 72, far=0.1, angle=5)
    close("out, around and back", [(0.05, 0)] * 24 + [(0, math.radians(6))] * 30 + [(0.05, 0)] * 24, far=0.1, angle=4)
    close("dim light", [(0.05, math.radians(1))] * 20, light=0.45)
    close("someone in the picture who stands", [(0.04, 0)] * 25, person=(-1.0, -0.6, 2.2, 2.5, 1.7))
    # the person walks past while he stands, then while he turns
    m = eyes.Moves()
    for i in range(30):
        m.feed(picture(0, 0, 0, person=(-1.5 + i * 0.1, -1.0 + i * 0.1, 1.8, 2.1, 1.7)))
    check("someone walks past while he stands", math.hypot(m.x, m.y) < 0.05 and abs(m.h) < 0.03, (round(m.x, 3), round(m.y, 3), round(math.degrees(m.h), 2)))
    m = eyes.Moves()
    for i in range(30):
        m.feed(picture(0, 0, i * 0.05, person=(-1.5 + i * 0.1, -1.0 + i * 0.1, 1.8, 2.1, 1.7)))
    check("and while he turns", math.hypot(m.x, m.y) < 0.06 and abs(m.h - 29 * 0.05) < 0.04, (round(m.x, 3), round(m.y, 3), round(m.h, 3)))
    # too little to see, or too quick: it must say so and not make something up
    m = eyes.Moves()
    known = [m.feed(np.full((480, 640), 128, np.uint8)) for _ in range(5)]
    check("a blank wall: not known", not any(known) and (m.x, m.y, m.h) == (0, 0, 0))
    m = eyes.Moves()
    pics = [picture(0, 0, i * 0.9) for i in range(4)]
    known = [m.feed(p) for p in pics]
    check("far too quick: not known", not any(known) and abs(m.h) < 0.01, (known, m.h))
    # close to the table there is hardly any floor: the distance is not claimed to be seen
    m = eyes.Moves()
    x = y = h = 0.0
    wrong = []
    for i in range(34):
        x, y, h = x + 0.05 * math.sin(h + 0.013), y + 0.05 * math.cos(h + 0.013), h + 0.026
        was = (m.x, m.y)
        if m.feed(picture(x, y, h)) and m.good_way and abs(math.hypot(m.x - was[0], m.y - was[1]) - 0.05) > 0.015:
            wrong.append(i)
    check("in front of the table no wrong distance is claimed", len(wrong) <= 1 and abs(m.h - h) < 0.05, (wrong, m.h - h))

    # a dim garage, and exposures so long that a turn smears every picture
    def smeared(h, dim):
        parts = [picture(0, 0, h + math.radians(2.5) * k / 3.0, arm=False).astype(np.float32) for k in range(3)]
        return np.clip(sum(parts) / 3.0 * dim + rnd.normal(0, 1.5, parts[0].shape), 0, 255).astype(np.uint8)

    for dim in (0.35, 0.15):
        m = eyes.Moves()
        m.feed(smeared(0, dim))
        got = sum(m.feed(smeared(math.radians(4 * i), dim)) for i in range(1, 11))
        check("turning in dim light, %d%% as bright" % (dim * 100), got >= 9 and abs(math.degrees(m.h) - 40) < 3, (got, math.degrees(m.h)))

    # his own arm fills much of the picture. It never moves in it, and must not say that he stands
    big = np.random.RandomState(5).randint(0, 255, (60, 80), np.uint8)

    def armed(img, part, side):
        t = cv2.resize(big, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = img.copy()
        if side:
            out[:, :int(img.shape[1] * part)] = t[:, :int(img.shape[1] * part)]
        else:
            out[int(img.shape[0] * (1 - part)):] = t[int(img.shape[0] * (1 - part)):]
        return out

    def drive(part, side, way, turn, n=40, really=True):
        """(way as the map takes it: from the camera, or from the wheels where it can't tell, turn)"""
        m, x, y, h, far, was, by = eyes.Moves(), 0.0, -1.6, 0.0, 0.0, (0.0, 0.0), 0
        for i in range(n):
            m.feed(armed(picture(x, y, h), part, side))
            far += m.y - was[0] if m.good_way else way if i else 0
            by += 0 if m.good else turn if i else 0
            was = m.y, m.h
            if really:
                x, y, h = x + way * math.sin(h), y + way * math.cos(h), h + turn
        return far, m.h + by
    for part, side in ((0.45, False), (0.6, False), (0.5, True)):
        a, b = drive(part, side, 0.02, 0.0), drive(part, side, 0.0, 0.02)
        check("an arm over %d%% of the picture: he still sees that he drives and turns" % (part * 100), abs(a[0] - 0.78) < 0.12 and abs(a[1]) < 0.06 and abs(b[1] - 0.78) < 0.12, (a, b))
    a = drive(0.45, False, 0.02, 0.0, 20, False)
    check("and when the wheels don't turn, that he stands", abs(a[0]) < 0.03 and abs(a[1]) < 0.01, a)

    # through the thread, as the map uses it
    now = [-1, picture(0, 0, 0), True]
    e = eyes.Eyes(lambda: (now[0], now[1]), lambda: now[2])
    e.start()
    got = [0.0, 0.0, 0.0]
    for i in range(16):
        p = cv2.cvtColor(picture(0, i * 0.04, 0), cv2.COLOR_GRAY2BGR)
        now[0], now[1] = i, p
        time.sleep(0.05)
        t = e.take()
        if t:
            got = [got[k] + t[k] for k in range(3)]
    check("the map gets it in steps", abs(got[1] - 0.6) < 0.06 and abs(got[0]) < 0.02, got)
    now[2] = False
    time.sleep(1.3)
    check("it rests when he stands", e.m.key is None and e.take() is None)
    e.stop()
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
