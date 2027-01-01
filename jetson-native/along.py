#!/usr/bin/env python3
"""How far he goes, by the laser scanner, when what it sees is thin.

His scanner is tipped. Behind him its beam ends on the floor, and that line goes along with him. What is left are some 50 points on the clutter beside him.
scans.py lays one turn over the one before it, in all three directions at once. With so little that fits badly, every fourth time not at all, and it came out at
half of the way: 2.6 m of 4.84 by the tape. But he is a wheelchair base. His axle goes only where he looks, and how far he turns the motion sensor feels. So only
one number is open, how far he went, and he weighs 300 lb: his speed changes slowly. So here each turn is compared with several of the last 1.3 seconds, for every
way that he may have gone in between, and the speeds are looked for that fit all of these together. The same drive comes out at 4.9 m.

Python 3.6, numpy. Test: test_along.py"""
import collections
import math
import threading
import time

import numpy as np

import quick
from apart import Gone

STEP_M, FASTEST = 0.02, 1.2         # ways that are tried; and metres a second
NEAR_S, FAR_S, EACH = 0.2, 1.3, 7   # he is compared with so many of the turns between so long ago
TOL_M = 0.07                        # so close, two points may be the same thing
RESTS_S = 0.45                      # between two looks while he stands
KNOT_S, WINDOW_S = 0.5, 3.0         # his speed is open at each of these moments; older ones than that stay as they are
STEADY = 0.1                        # how much it counts against a speed that it isn't the one before
LAG_S = 0.45                        # so late it tells: a moment later it knows better
FEWEST = 20                         # points, to be of use
CLEAR = 0.035                       # so much better than any other way must it fit, or it isn't known. Beside smooth walls he seems to stand, because what he sees of
                                    # them ends where the floor begins: fusion.Proof doesn't believe that while he is told to drive


def curve(a, b, turn, d):
    """How well b lies on a, for each way d that he may have gone in between, on an arc. a, b: points from the axle; turn: radians to the right."""
    c, s = math.cos(turn), math.sin(turn)
    q = np.stack([b[:, 0] * c + b[:, 1] * s, b[:, 1] * c - b[:, 0] * s], 1).astype(np.float32)
    go = np.outer(d, [math.sin(turn / 2), math.cos(turn / 2)]).astype(np.float32)
    got = quick.curve(a, q, go, -0.5 / TOL_M ** 2)
    if got is not None:
        return got
    m = ((q[None, :, None] + go[:, None, None] - a[None, None].astype(np.float32)) ** 2).sum(3)     # [way, of b, of a]
    k = -0.5 / TOL_M ** 2
    return (np.exp(k * m.min(2)).sum(1) + np.exp(k * m.min(1)).sum(1)) / (len(a) + len(b))


class Along(object):
    """feed() -> (when, metres ahead in all until then, whether that is known) or None."""

    def __init__(self):
        self.breaks = 0                                 # how often a part is missing
        self.clear()

    def clear(self):
        self.turns = collections.deque(maxlen=40)       # (when, points, heading)
        self.pairs = []                                 # (from, to, first way, curve)
        self.knots, self.speeds, self.base = [], [], 0.0        # moments, the speed from each to the next, the way until the first of them
        self.why = ""

    def _way(self, t, knots=None, speeds=None):
        k, v = np.array(self.knots if knots is None else knots), np.array(self.speeds if speeds is None else speeds)
        return self.base + np.interp(t, k, np.r_[0.0, np.cumsum(v * np.diff(k))])

    def speed(self):
        return float(self.speeds[-1]) if self.speeds else 0.0

    def feed(self, at, points, heading, guess=0.0):
        """points: (right, ahead) from the axle, without the floor and himself, all as at the end of the turn. heading: radians to the right in all.
        guess: metres a second that the wheels should give."""
        points = np.asarray(points, float).reshape(-1, 2)
        if self.turns and not 0 < at - self.turns[-1][0] < 1.0:
            self.base = float(self._way(self.turns[-1][0])) if self.speeds else self.base
            self.turns.clear()                          # nobody knows what was in between
            self.pairs.clear()
            self.knots, self.speeds = [], []
            self.breaks += 1
        if len(points) < FEWEST:
            return None
        old = [q for q in self.turns if NEAR_S <= at - q[0] <= FAR_S]
        if len(old) > EACH:
            old = [old[int(round(i))] for i in np.linspace(0, len(old) - 1, EACH)]
        for t, p, h in old:
            most = FASTEST * (at - t) + 0.06
            d = np.arange(-int(most / STEP_M), int(most / STEP_M) + 2) * STEP_M
            self.pairs.append((t, at, d[0], curve(p, points, heading - h, d)))
        self.turns.append((at, points, heading))
        if not self.knots:
            self.knots = [at]
            return None
        while self.knots[-1] < at:                      # the last one may lie ahead
            self.knots.append(self.knots[-1] + KNOT_S)
            self.speeds.append(self.speeds[-1] if self.speeds else 0.0)
        while len(self.knots) > 2 and self.knots[1] < at - WINDOW_S:
            self.base += self.speeds[0] * (self.knots[1] - self.knots[0])
            self.knots, self.speeds = self.knots[1:], self.speeds[1:]
        self.pairs = [p for p in self.pairs if p[0] >= self.knots[0]]
        if len(self.pairs) < 4:
            return None
        self._solve(guess)
        t = max(at - LAG_S, self.knots[0])
        return t, float(self._way(t)), self._clear(t)

    def _solve(self, guess):
        a, b, lo = [np.array([p[i] for p in self.pairs]) for i in range(3)]
        n = max(len(p[3]) for p in self.pairs) + 1
        c = np.zeros((len(a), n))
        for i, p in enumerate(self.pairs):
            c[i, :len(p[3])] = p[3]
        row, k = np.arange(len(a)), np.array(self.knots)
        # how long he had each of these speeds between the two turns
        part = np.clip(np.minimum(b[:, None], k[None, 1:]) - np.maximum(a[:, None], k[None, :-1]), 0.0, None)

        def good(v):
            x = np.clip((part.dot(v) - lo) / STEP_M, 0.0, n - 1.001)
            f = x.astype(int)
            w = x - f
            return (c[row, f] * (1 - w) + c[row, f + 1] * w).mean() - STEADY * (np.diff(v) ** 2).sum() / KNOT_S
        self._good, self._part, self._c, self._lo = good, part, c, lo
        best = None
        was = np.array(self.speeds)
        for start in (was, np.r_[was[:-3], np.full(min(3, len(was)), guess)], np.r_[was[:-3], np.zeros(min(3, len(was)))]):
            v, g = quick.climb(c, part, lo, STEP_M, STEADY / KNOT_S, start) or self._climb(good, start)
            if best is None or g > best[0] + 1e-6:
                best = g, v
        self.speeds, self.score = list(best[1]), best[0]

    @staticmethod
    def _climb(good, start):
        """From there in smaller and smaller steps to what fits best. quick.c does the same."""
        v, g = start.copy(), good(start)
        for step in (0.16, 0.08, 0.04, 0.02, 0.01):
            for _ in range(2):
                for i in range(len(v)):
                    for s in (step, -step):
                        w = v.copy()
                        w[i] += s
                        h = good(w)
                        if h > g:
                            v, g = w, h
        return v, g

    def _clear(self, t):
        """Whether another speed would fit nearly as well: then it isn't known, as along a bare wall."""
        v = np.array(self.speeds)
        now = self._good(v)
        other = []
        for off in (-0.3, -0.2, -0.12, 0.12, 0.2, 0.3):
            w = v.copy()
            w[-4:] += off
            other.append(self._good(w))
        self.gain = now - max(other)
        return self.gain > CLEAR


# ------------------------------------------------------------- what the other program does, see apart.py

def points(turn, s, shape, period, ahead, spin, with_up=False):
    """A turn as it was measured: [(degrees, metres)] -> places (right, ahead) from the axle, as if all had been measured at its end, without the floor and
    himself. ahead, spin: how fast he went and turned. with_up: how high above the floor each was measured, too, as a third column."""
    import lidar
    q = np.asarray(turn, float).reshape(-1, 2)
    a = np.radians((-q[:, 0] if s["flip"] else q[:, 0]) + s["turn"])
    (rx, ry, rz), (_, fy, fz) = lidar.axes(s)
    u, v, high = q[:, 1] * np.sin(a), q[:, 1] * np.cos(a), s.get("height", 0.45)
    up = u * rz + v * fz + high
    p = np.stack([u * rx + s["right"], u * ry + v * fy + s["ahead"]], 1)
    ago = (1.0 - q[:, 0] / 360.0) * period
    c, n = np.cos(-spin * ago), np.sin(-spin * ago)
    p = np.stack([p[:, 0] * c + p[:, 1] * n, p[:, 1] * c - p[:, 0] * n - ahead * ago], 1)
    front, back, side = shape
    out = (np.abs(p[:, 0]) > side + 0.03) | (p[:, 1] < -back - 0.03) | (p[:, 1] > front + 0.03)
    ok = out & (up > lidar.lowest(q[:, 1], up, high)) & (up < lidar.CEILING_M)
    return np.column_stack([p, up])[ok] if with_up else p[ok]


_here = Along()


def work(afresh, at, turn, s, shape, period, heading, spin, guess):
    """-> (when, metres, whether known, how often interrupted, metres a second now) or None."""
    if afresh:
        _here.__init__()
    got = _here.feed(at, points(np.frombuffer(turn, np.float32), s, shape, period, _here.speed(), spin), heading, guess)
    return None if got is None else got + (_here.breaks, _here.speed())


# ------------------------------------------------------------- beside all else

class Beside(object):
    """Takes the turns that scans.Rider goes by, and has them worked out in a program of its own. count() is for fusion.Tap."""
    LATE_S = 1.2

    def __init__(self, gyro, apart, clock=time.monotonic):
        self.gyro, self.apart, self._clock = gyro, apart, clock
        self._lock, self._wake, self._quit = threading.Lock(), threading.Event(), False
        self._last = -99.0
        self._next, self._afresh, self._lost, self._gyro_breaks = None, True, 0, None
        self._got, self._rest, self._off = None, 0.0, 0.0
        self.ms, self.sure = 0.0, [0, 0]

    def start(self):
        t = threading.Thread(target=self._run, name="along")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._quit = True
        self._wake.set()

    def put(self, at, turn, s, shape, period, guess, told):
        """guess: metres a second by the wheels. told: whether he is told to move. Only the newest turn waits."""
        self._next = at, turn, s, shape, period, guess, told
        self._wake.set()

    def _run(self):
        while not self._quit:
            self._wake.wait(1.0)
            self._wake.clear()
            try:
                self.step()
            except Exception as e:
                print("[along] %r" % e)
                self._afresh = True
                time.sleep(1.0)

    def step(self):
        job, self._next = self._next, None
        if job is None:
            return
        at, turn, s, shape, period, guess, told = job
        if not told and self._rest > 20 and 0.0 <= at - self._last < RESTS_S and abs(getattr(self.gyro, "rate", 0.0) or 0.0) < 0.02:
            return                                      # he stands: it took a whole core of the TX1 all day
        self._last = at
        felt = self.gyro.counted(at)
        if felt is None:
            self._afresh = True
            return
        if felt[0] != self._gyro_breaks:                # nobody knows how far he has turned meanwhile
            self._gyro_breaks, self._afresh = felt[0], True
        begun = self._clock()
        afresh, self._afresh = self._afresh, False
        try:
            got = self.apart.ask("along", afresh, at, np.asarray(turn, np.float32).tobytes(), s, shape, period, felt[1], float(getattr(self.gyro, "rate", 0.0) or 0.0), guess)
        except Gone:
            self._afresh = True                         # never here: it would take seconds beside the other threads
            return
        self.ms = 0.9 * self.ms + 100.0 * (self._clock() - begun)
        if afresh:
            self._lost, self._was = self._lost + 1, None
        if got is None:
            return
        when, way, sure, breaks, speed = got
        self.sure[not sure] += 1
        self._rest = 0.0 if told or abs(speed) > 0.04 else self._rest + 1
        if self._rest > 5 and self._was is not None:    # he stands and nobody tells him anything else: then he doesn't creep along by the noise
            self._off -= way - self._was
        self._was = way
        with self._lock:
            self._got = when, (0.0, way + self._off, 0.0), bool(sure), (self._lost, breaks)

    _was = None

    def state(self):
        """For the log."""
        got = self._got
        return {"ms": round(self.ms), "metres": round(got[1][1], 2) if got else None, "turns": sum(self.sure), "unsure": self.sure[1], "afresh": self._lost}

    def count(self):
        """(when, (0, metres ahead in all, 0), whether that is known, how often it was interrupted), or None."""
        with self._lock:
            return self._got if self._got is not None and self._clock() - self._got[0] < self.LATE_S else None
