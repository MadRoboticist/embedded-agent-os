#!/usr/bin/env python3
"""How he moved and where he is, by the laser scanner (lidar.py). A turn of the scanner is a slice of the room in true size, so laying one
over the other says how far he turned and went, to about a centimetre and a fraction of a degree, in the dark and before a plain wall too.

  match()   lays one scan over another: a rough search first where little is known, then every point to the surface beside it. A match counts
            only if most of what both can see fits, and if neither looks right through what the other one saw
  Rider     follows him from turn to turn, always against the same scan until he has gone on a bit, so that errors don't add up at a stop.
            It has take() and waiting() like eyes.Eyes, and awareness.py puts it in their place while the scanner measures
  Own       what turns along with him is a part of him, or hangs on him, and is left out
  Heading   a scanner that sits turned on him otherwise than was said shows when he drives: he seems to go sideways. That is put right

stitch.py keeps the scan of the moment with every photo and links photos by it. What the scanner says about the way between two photos
counts more than what the photos say. Where it can't tell (a long plain corridor, open country), the cameras and wheels carry on.

Places are (right, forward) and poses (x, y, h clockwise) as in stitch.py. Python 3.6. Test: test_scans.py
"""
import base64
import collections
import math
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

import apart
import lidar
import motion
import simulator
import votes

add = motion.add
BINS = 180                      # directions, for what is seen how far away
MOST, FEW = 360, 170            # points of a scan that are kept; of those that are laid over another one
LEAST = 45                      # so many that both can see
FEWER = 24                      # the same from one scan to the next, where it is known what to expect: tipped, half of the turn only shows the floor
LOST = 3                        # so many scans in a row that don't fit the one before: then it doesn't follow him
FIT_M = 0.07                    # that close to a surface fits
SHARE, THROUGH = 0.62, 0.12     # so much must fit; so much may be where the other one saw nothing in the way (people walk about)
THROUGH_M = 0.35
CELL, HALF = 0.06, 9.0          # the rough search: metres
FAR_M = 4.0                     # from one place to another whose scans are compared
NOISE_M = 0.02                  # of one point
WEAK_M = 0.06                   # a way that is known no better than this in some direction isn't known
KEY_M, KEY_H = 0.3, 0.35        # so far from the scan that he is followed by: a new one
STALE_S = 0.6
REST_M, REST_H = 0.008, 0.005   # less than this is no move, as long as nobody told him to
EXACT = 0.012, 0.010            # so far off at most, of the way and the turn
IDLE_S = 0.35
LEAP_M = 0.12                       # metres: more than that and what he can drive meanwhile is no move of his
COAST_S = 1.5                       # so long after the last push ahead or back he may still roll
SLIDE_M = 0.3, 0.1                  # metres, and for each radian that he turns: so far he may get while he isn't told to go anywhere
FAIR_H, FAIR = 0.35, 0.12        # after so many radians the two are compared as a whole, and by so much of it they may differ
ODD_H, DOUBT_S = 0.035, 30.0    # radians that it and the motion sensor may differ between two turns; how long it isn't believed


def turned(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def sub(a, b):
    """The pose b, as seen from a."""
    c, s, dx, dy = math.cos(a[2]), math.sin(a[2]), b[0] - a[0], b[1] - a[1]
    return dx * c - dy * s, dx * s + dy * c, turned(b[2] - a[2])


def where(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + p[:, 0] * c + p[:, 1] * s, pose[1] - p[:, 0] * s + p[:, 1] * c], 1)


_NEARS = collections.deque()


class Scan(object):
    """One turn of the scanner: pts (right, forward) from the axle, eye: where the scanner is, sits: how it was said to sit then."""
    __slots__ = ("pts", "eye", "sits", "_polar", "_whole", "_flat", "_near")

    def __init__(self, pts, eye, sits=(0.0, False)):
        pts = np.asarray(pts, np.float32).reshape(-1, 2)
        if len(pts) > MOST:
            pts = pts[np.linspace(0, len(pts) - 1, MOST).astype(int)]
        self.pts, self.eye, self.sits = pts, (float(eye[0]), float(eye[1])), (float(sits[0]), bool(sits[1]))
        self._polar = self._whole = self._flat = self._near = None

    def seen_from(self, pose):
        """The same, from another place: pose is that place as seen from here."""
        back = sub(pose, (0.0, 0.0, 0.0))
        return Scan(where(back, self.pts), where(back, np.array([self.eye]))[0], self.sits)

    def bins(self, p):
        """(direction, distance) of places, from the scanner."""
        x, y = p[:, 0] - self.eye[0], p[:, 1] - self.eye[1]
        return ((np.arctan2(x, y) / (2 * math.pi) + 1.0) * BINS).astype(int) % BINS, np.hypot(x, y)

    def polar(self):
        """How far he could see in each direction, 0 where nothing came back."""
        if self._polar is None:
            b, r = self.bins(self.pts)
            out = np.full(BINS, 99.0)
            np.minimum.at(out, b, r)
            self._polar = np.where(out > 90, 0.0, out)
        return self._polar

    def whole(self):
        """The same, but a direction or two between points counts as seen, too: with 130 points a turn, every third one would have none."""
        if self._whole is None:
            out = self.polar().copy()
            for k in (1, 1):
                a, b = np.roll(out, k), np.roll(out, -k)
                out = np.where(out > 0, out, np.where((a > 0) & (b > 0), np.minimum(a, b), np.maximum(a, b)))
            gone = self.polar() <= 0                # only between two points, not into what he really didn't see
            left, right = [np.max([np.roll(self.polar(), i * s) > 0 for i in (1, 2, 3)], 0) for s in (1, -1)]
            self._whole = np.where(gone & ~(left & right), 0.0, out)
        return self._whole

    def flat(self):
        """For each point what is known about its surface, as 2 x 2 weights: across a wall much, along it next to nothing."""
        if self._flat is None:
            n, k = len(self.pts), 3
            idx = (np.arange(n)[:, None] + np.arange(-k, k + 1)[None]) % max(1, n)
            q = self.pts[idx] - self.pts[:, None]
            r = np.hypot(self.pts[:, 0] - self.eye[0], self.pts[:, 1] - self.eye[1])
            w = (np.hypot(q[..., 0], q[..., 1]) < 0.08 + 0.09 * r[:, None]).astype(float)
            mean = (q * w[..., None]).sum(1) / w.sum(1)[:, None]
            q = (q - mean[:, None]) * w[..., None]
            c = np.einsum("nki,nkj->nij", q, q) / w.sum(1)[:, None, None]
            big, small = [0.5 * (c[:, 0, 0] + c[:, 1, 1]) + s * np.sqrt(0.25 * (c[:, 0, 0] - c[:, 1, 1]) ** 2 + c[:, 0, 1] ** 2) for s in (1, -1)]
            a = 0.5 * np.arctan2(2 * c[:, 0, 1], c[:, 0, 0] - c[:, 1, 1])       # along it
            nx, ny = -np.sin(a), np.cos(a)
            wall = (w.sum(1) >= 3) & (small < 0.02 ** 2 + 0.03 * big) & (big > 0.02 ** 2)
            out = np.zeros((n, 2, 2))
            out[:, 0, 0], out[:, 1, 1], out[:, 0, 1] = nx * nx, ny * ny, nx * ny
            out[:, 1, 0] = out[:, 0, 1]
            out[wall] += np.eye(2) * 0.001
            close = w.sum(1) >= 3                       # a single point far away may lie anywhere on what it hit
            out[~wall & close], out[~wall & ~close] = np.eye(2) * 0.25, np.eye(2) * 0.002
            self._flat = out
        return self._flat

    def near(self):
        """How close each spot is to something that he saw, 1 at it, for the rough search."""
        got = self._near
        if got is None:
            n = int(2 * HALF / CELL)
            at = ((self.pts - np.array(self.eye) + HALF) / CELL).astype(int)
            at = at[(at > 2).all(1) & (at < n - 3).all(1)]
            got = np.zeros((n, n), np.float32)
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    v = math.exp(-0.5 * (dx * dx + dy * dy) * (CELL / 0.08) ** 2)
                    np.maximum.at(got, (at[:, 1] + dy, at[:, 0] + dx), v)
            self._near = got
            _NEARS.append(self)             # 350 kB each, and a map has hundreds of scans: only the last few keep theirs
            while len(_NEARS) > 8:
                _NEARS.popleft()._near = None
        return got


def _few(p, n=FEW):
    return p[np.linspace(0, len(p) - 1, n).astype(int)] if len(p) > n else p


def _search(a, b, guess, way, turn):
    """The pose around the guess where b lies best over a, or None if two different ones are about as good."""
    near, p, best = a.near(), _few(b.pts, 90), []
    n = len(near)
    step = 0.12 if way > 0.12 else 0.06
    k = int(math.ceil(way / step))
    shift = np.arange(-k, k + 1) * step
    gx, gy = [g.ravel() for g in np.meshgrid(shift, shift)]
    m = max(1, int(math.ceil(turn / 0.045)))
    for i in range(-m, m + 1):
        h = guess[2] + i * turn / m
        q = where((guess[0] - a.eye[0] + HALF, guess[1] - a.eye[1] + HALF, h), p)
        x = np.clip(((q[None, :, 0] + gx[:, None]) / CELL).astype(int), 0, n - 1)
        y = np.clip(((q[None, :, 1] + gy[:, None]) / CELL).astype(int), 0, n - 1)
        s = near[y, x].mean(1)
        j = int(s.argmax())
        best.append((float(s[j]), guess[0] + gx[j], guess[1] + gy[j], h))
    top = max(best)
    if any(s > 0.92 * top[0] and (math.hypot(x - top[1], y - top[2]) > 0.5 or abs(h - top[3]) > 0.3) for s, x, y, h in best):
        return None
    return top[1:]


def match(a, b, guess, way=0.1, turn=0.08, least=LEAST):
    """(pose of b from a, information, how much of it fits) or None. way, turn: how far off the guess may be."""
    if a is None or b is None or len(a.pts) < least or len(b.pts) < least:
        return None
    if way > 0.2 or turn > 0.12:
        guess = _search(a, b, guess, min(1.5, way), min(1.2, turn))
        if guess is None:
            return None
        gate = 0.25
    else:
        gate = max(0.2, 1.5 * way)
    pose, p, flat = np.array(guess, float), _few(b.pts).astype(float), a.flat()
    size = (a.pts ** 2).sum(1)
    for i in range(14):
        q = where(pose, p)
        d = size[None] - 2 * q.dot(a.pts.T) + (q ** 2).sum(1)[:, None]
        j = d.argmin(1)
        ok = d[np.arange(len(q)), j] < gate * gate
        if ok.sum() < least // 2:
            return None
        e, w = q[ok] - a.pts[j[ok]], flat[j[ok]]
        off = np.einsum("ni,nij,nj->n", e, w, e)
        w = w / (1.0 + off / (0.6 * FIT_M) ** 2)[:, None, None]
        jac = np.zeros((len(e), 2, 3))
        jac[:, 0, 0] = jac[:, 1, 1] = 1.0
        jac[:, 0, 2], jac[:, 1, 2] = q[ok, 1] - pose[1], -(q[ok, 0] - pose[0])
        h = np.einsum("nki,nkl,nlj->ij", jac, w, jac)
        step = np.linalg.solve(h + np.eye(3) * 1e-3, -np.einsum("nki,nkl,nl->i", jac, w, e))
        pose += np.clip(step, -0.3, 0.3)
        small = max(abs(step[0]), abs(step[1])) < 0.001 and abs(step[2]) < 0.0005
        if small and gate <= 0.1:
            break
        gate = max(0.1, gate * (0.5 if small else 0.75))
    fits = _fits(a, b, pose, least)
    if fits is None:
        return None
    # Points beside each other are off alike, so there is less in them than it seems
    cov = np.linalg.inv(h / NOISE_M ** 2 + np.eye(3) * 1e-3) * 8 + np.diag([0.008 ** 2, 0.008 ** 2, 0.003 ** 2])
    return (float(pose[0]), float(pose[1]), turned(float(pose[2]))), np.linalg.inv(cov), fits


def _fits(a, b, pose, few=LEAST):
    """How much of what each of them can see of the other fits, or None if that is too little."""
    least = 1.0
    for one, two, p in ((a, b, pose), (b, a, sub(pose, (0.0, 0.0, 0.0)))):
        q = where(p, two.pts.astype(float))
        k, r = one.bins(q)
        sees = one.whole()
        near = np.stack([sees[(k + i) % BINS] for i in (-1, 0, 1)])
        known = (near > 0).all(0)
        low, high = near.min(0), near.max(0)
        hidden = r > high + 0.15                        # behind something: he can't tell
        d = ((q[:, None] - one.pts[None]) ** 2).sum(2).min(1)
        close = d < np.maximum(FIT_M, 0.03 * r) ** 2
        see = known & (~hidden | close) & (r < HALF)
        if see.sum() < few:
            return None
        through = (r < low - THROUGH_M) & known & ~close
        share = close[see].mean()
        if share < SHARE or through.sum() > THROUGH * see.sum():
            return None
        least = min(least, float(share))
    return least


def lay(key, old, scan, guess, before):
    """How the scan lies from the key or else, if what he sees has changed a lot since, from the older one: (what match() says or None, whether it is from
    the older one). guess, before: what is expected from each of them."""
    res = match(key, scan, guess, 0.12, 0.1, FEWER) or match(key, scan, guess, 0.45, 0.5)
    if res is None and old is not None:
        res = match(old, scan, before, 0.45, 0.4)
        return res, res is not None
    return res, False


def held(info):
    """How far off the way may be in the direction that is known least, and the turn."""
    c = np.linalg.inv(info)
    return math.sqrt(max(np.linalg.eigvalsh(c[:2, :2])[1], 0)), math.sqrt(c[2, 2])


class Own(object):
    """What stays where it is while he turns belongs to him: his arms, a cable, a trailer."""

    def __init__(self):
        self.rows, self.mask, self.far = collections.deque(maxlen=6), np.zeros(BINS, bool), np.zeros(BINS)

    def feed(self, scan, h):
        if self.rows and abs(h - self.rows[-1][0]) < 0.28:
            return
        self.rows.append((h, scan.polar()))
        if len(self.rows) < 6 or np.ptp([r[0] for r in self.rows]) < 1.3:
            return
        r = np.stack([r[1] for r in self.rows])
        self.mask = (r > 0).all(0) & (np.ptp(r, 0) < 0.05) & (r[-1] < 2.5)
        self.far = np.median(r, 0)

    def without(self, scan):
        if not self.mask.any():
            return scan
        k, r = scan.bins(scan.pts)
        his = np.zeros(len(k), bool)
        for i in (-1, 0, 1):
            his |= self.mask[(k + i) % BINS] & (np.abs(r - self.far[(k + i) % BINS]) < 0.1)
        return Scan(scan.pts[~his], scan.eye, scan.sits) if his.any() else scan


class Floor(object):
    """Whether the scanner is tipped as was said. Where its beam goes down, the floor ends it: whatever stands there may be nearer, but nothing is ever
    farther, wherever he stands. So over many looks from other places the farthest that it saw in each direction lies on one plane.
    In 1/distance that plane is a plain sine over the direction, and a floor that slopes by a degree is off by the same little everywhere: with
    distances, a tilt of 5 degrees went unnoticed, as its floor lies 5 metres away and moves by a metre with each degree.
    What tells it from the walls: from another side he sees through where the floor seemed to stand, through a wall never.
    feed() -> (tilt, lean) in degrees if it is otherwise, or None. It works with what the scanner measured, before anything is made of it."""
    LOOKS, STEP, WAY_S = 36, 0.2, 2.0   # so many are kept; one for so many radians, or for so many seconds of driving
    FIRST, EACH = 7, 2                 # looks for the first answer, and between two
    FINE, TOP = 0.01, 0.66              # steps of the sine of how far it goes down, and the most of it
    AGAIN = 5                           # so often in a row it must say the same. Twice, if much of what goes down ends there and nothing rivals it
    RIVAL = 0.35                        # how good a plane may be that goes down elsewhere. A real floor has hardly one: 0.04 to 0.34. But while he turns fast, or his
                                        # place is a hand's breadth off, walls seem to be seen through all around, and then many planes fit nearly alike
    NEAR, OVER = 0.02, 0.035            # that close to it is the floor; and so much beyond it can't be

    apart = None                            # apart.Apart(): another program does the long part

    def __init__(self):
        self.clear()

    def clear(self):
        self.rows, self.poses = [collections.deque(maxlen=self.LOOKS) for _ in range(2)]
        self.spun, self.at, self.new, self.said, self.turned = 0.0, None, 0, None, 0.0
        self.times = 0                      # how often in a row it said the same

    @staticmethod
    def _row(turn, s):
        """How far it measured in each direction from him, 0 where nothing came back."""
        q = np.array(turn, float).reshape(-1, 2)
        a = np.radians((-q[:, 0] if s["flip"] else q[:, 0]) + s["turn"])
        out = np.full(BINS, 99.0)
        np.minimum.at(out, (a / (2 * math.pi) * BINS).astype(int) % BINS, q[:, 1])
        return np.where(out > 90, 0.0, out)

    def feed(self, turn, s, told, at, felt, feels, stands=(0.0, 0.0, 0.0)):
        dt, self.at = min(0.5, at - self.at) if self.at is not None else 0.0, at
        x, y = told[:2] if told else (0, 0)
        if abs(x) < 1 and abs(y) < 1:
            return None
        # How far he has turned: by the motion sensor, else as the scans say, or as he slowly does at least
        by_scans, self.turned = abs(stands[2] - self.turned), stands[2]
        self.spun += (abs(felt) if felt is not None else 0.0 if feels or abs(y) < 1 else max(0.1 * dt, min(by_scans, 1.0 * dt))) + (self.STEP * dt / self.WAY_S if abs(x) >= 1 else 0.0)
        if self.rows and self.spun < self.STEP:
            return None
        row, self.spun = self._row(turn, s), 0.0
        if self.rows:
            both = (row > 0) & (self.rows[-1] > 0)
            if both.sum() < LEAST or (abs(row - self.rows[-1]) > 0.1 + 0.03 * row)[both].mean() < 0.2:      # nothing moves by: he stands
                return None
        self.rows.append(row)
        self.poses.append(stands)
        self.new += 1
        if len(self.rows) < self.FIRST or self.new < self.EACH:
            return None
        self.new = 0
        height, said = s.get("height", 0.45), self.said
        (_, _, rz), (_, _, fz) = lidar.axes({"tilt": s.get("tilt", 0.0), "lean": s.get("lean", 0.0)})
        was = -rz, -fz
        asked = np.stack(self.rows), list(self.poses), height, (s.get("right", 0.0), s.get("ahead", 0.0)), was
        if self.apart is None:
            got, self.why = looked_down(*asked)
        else:
            try:
                got, self.why = self.apart.ask("tipped", *asked)
            except apart.Gone:
                return None                     # the next look comes soon. Never here: beside two busy threads it took 10 to 20 s, and meanwhile nobody saw how far he went
        self.said = got if got is not None and math.hypot(got[0] - was[0], got[1] - was[1]) > (0.03 if len(self.rows) > 0.8 * self.LOOKS else 0.05) else None      # a little otherwise isn't worth what he forgets then
        if self.said is None or said is None or math.hypot(got[0] - said[0], got[1] - said[1]) > 0.03:
            self.times = 1
            return None
        # Said a few times in a row, it is believed as long as nobody has said how it is tipped. Nobody tips a scanner that sits fast on him while he drives, though.
        # In a full garage a row of things lies on such a plane, too, and each time that is believed walls come where the floor is. So then it is
        # only believed when it is said again and again, and when he sees through where the floor would be, or much more of the floor lies there
        self.times += 1
        clear = bool(self.why) and self.why[0] > 0.3 and self.why[4] < 0.15 * self.why[3]
        if math.hypot(*was) > 0.03:
            rows = np.stack(self.rows)
            old, new = self._cut(rows, height, was), self._cut(rows, height, got)
            if self.times < (4 if old[1] > 0.1 else 8) or old[1] <= 0.1 and new[0] < 2.0 * old[0] or new[1] > 0.5 * max(old[1], 0.1):
                return None
        elif self.times < (2 if clear else self.AGAIN):
            return None
        return lidar.tipped(math.atan2(got[0], got[1]), math.hypot(*got))

    def _cut(self, rows, height, plane):
        """(share of all looks to where it goes down that end at this floor, share that goes on below it, how many looks that are)."""
        a = (np.arange(BINS) + 0.5) * 2 * math.pi / BINS
        down = np.sin(a) * plane[0] + np.cos(a) * plane[1]
        with np.errstate(divide="ignore"):
            u = np.where(rows > 0.5, height / rows, np.nan)[:, down > 0.05] - down[down > 0.05]
        known = ~np.isnan(u)
        n = max(1, int(known.sum()))
        with np.errstate(invalid="ignore"):
            return float((abs(u) < self.NEAR).sum()) / n, float((u < -self.OVER).sum()) / n, int(known.sum())

    @staticmethod
    def passed(rows, poses, eye):
        """Which of all that ended a beam another look has seen through."""
        a, out = (np.arange(BINS) + 0.5) * 2 * math.pi / BINS, np.zeros(rows.shape, bool)
        at = np.stack([rows * np.sin(a) + eye[0], rows * np.cos(a) + eye[1]], 2)
        free = np.min([np.roll(rows, i, 1) for i in (-1, 0, 1)], 0)
        for i, p in enumerate(poses):
            q = where(p, at[i])
            for j, o in enumerate(poses):
                if i != j:
                    d = where(sub(o, (0.0, 0.0, 0.0)), q) - np.array(eye)
                    far = np.hypot(d[:, 0], d[:, 1])
                    out[i] |= free[j][(np.arctan2(d[:, 0], d[:, 1]) / (2 * math.pi) * BINS).astype(int) % BINS] > 1.06 * far + 0.25
        return out & (rows > 0)

    def plane(self, rows, height, passed):
        """How far down the beam goes to his right and ahead (sines), by where the floor cuts it off, or None if that doesn't show."""
        n = int(self.TOP / self.FINE)
        with np.errstate(divide="ignore"):
            u = np.where(rows > 0.5, height / rows, 9.0)
        k = (u / self.FINE).astype(int)
        hist = np.zeros((BINS, n + 8))
        look, way = np.nonzero(k < n)
        np.add.at(hist, (way, k[look, way]), 1.0)
        some = np.zeros_like(hist)
        look, way = np.nonzero((k < n) & passed)
        np.add.at(some, (way, k[look, way]), 1.0)
        total, loose = [np.concatenate([np.zeros((BINS, 1)), np.cumsum(v, 1)], 1) for v in (hist, some)]       # [direction, i]: looks with less than i
        every = hist.sum(1) + 1e-9
        a = (np.arange(BINS) + 0.5) * 2 * math.pi / BINS
        g = np.arange(-n + 6, n - 5, 2) * self.FINE
        r, f = [v.ravel() for v in np.meshgrid(g, g)]
        steep = np.hypot(r, f)
        r, f, steep = [v[(steep > 0.06) & (steep < self.TOP - 0.05)] for v in (r, f, steep)]
        near, over = int(round(self.NEAR / self.FINE)), int(round(self.OVER / self.FINE))
        hits, past, seen, wide = [np.zeros(len(r)) for _ in range(4)]
        for d in range(BINS):
            down = r * math.sin(a[d]) + f * math.cos(a[d])
            i = np.clip(np.round(down / self.FINE).astype(int), 0, n)
            t, there = total[d], down > 0.05
            at = loose[d][np.minimum(i + near, n)] - loose[d][np.maximum(i - near, 0)]
            hits += np.where(there, at, 0.0)
            past += np.where(there, t[np.maximum(i - over, 0)], 0.0)
            seen += np.where(there, every[d], 0.0)
            wide += there & (at > 0.1 * len(rows))
        score = (hits - 3 * past) / np.sqrt(seen + 1.0)
        best = int(score.argmax())
        b, turn = math.atan2(r[best], f[best]), np.arctan2(r, f)
        other = np.cos(turn - b) < 0.5
        rival = float(score[other].max()) if other.any() else 0.0
        share = hits[best] / seen[best]
        self.why = round(float(share), 2), round(float(past[best] / seen[best]), 2), int(wide[best]), round(float(score[best]), 1), round(rival, 1)
        if share < 0.08 or past[best] > 0.08 * seen[best] or wide[best] < 12 or rival > self.RIVAL * score[best]:
            return None
        p = np.array([r[best], f[best]])
        for _ in range(3):                                  # as exactly as all that lies on it says
            off = u - (np.sin(a) * p[0] + np.cos(a) * p[1])[None]
            ok = passed & (abs(off) < self.NEAR) & ((np.sin(a) * p[0] + np.cos(a) * p[1]) > 0.04)[None]
            way = np.nonzero(ok)[1]
            if len(way) < 30:
                return None
            p = p + np.linalg.lstsq(np.stack([np.sin(a[way]), np.cos(a[way])], 1), off[ok], rcond=-1)[0]
        return float(p[0]), float(p[1])

    why = ()


def looked_down(rows, poses, height, eye, was):
    """(the plane on which so many looks end, or None; why), for Floor."""
    f = Floor()
    got = f.plane(rows, height, f.passed(rows, poses, eye))
    if got is None and f._cut(rows, height, was)[1] > 0.3:          # it sees through where the floor would be
        got = 0.0, 0.0
    return got, f.why


class Heading(object):
    """Whether the scanner sits turned on him as was said. feed() says by how much it is off (radians to the right), or None."""

    def __init__(self):
        self.clear()

    def clear(self):
        self.x = self.y = self.way = self.wrong = 0.0
        self.poses = []

    def feed(self, went, told, pose, eye):
        """went: (right, forward, turn) since the last time, told: (x, y) of the stick, all of that time."""
        x, y = told if told else (0, 0)
        if abs(x) > 6 and abs(y) < 0.35 * abs(x):               # straight on: the axle can only go where he looks
            self.poses = []
            d = math.hypot(went[0], went[1])
            if abs(went[2]) < 0.12 and d > 0.02:
                s = 1 if x > 0 else -1
                self.x, self.y, self.way = 0.98 * self.x + s * went[0], 0.98 * self.y + s * went[1], 0.98 * self.way + d
            if self.way > 1.0 and math.hypot(self.x, self.y) > 0.93 * self.way:
                off = math.atan2(self.x, self.y)
                if abs(off) > math.radians(4):
                    return off
        elif abs(y) > 0 and abs(x) < 3:                         # on the spot: the axle stays, the scanner goes around it
            self.wrong = max(0.0, self.wrong + (-1 if went[2] * y > 0 else 1) * abs(went[2]))
            self.poses = (self.poses + [pose])[-40:]
            r, p = math.hypot(*eye), np.array(self.poses[2:], float)        # not the first ones: he may still have been rolling
            if r > 0.25 and len(p) >= 6 and np.ptp(np.unwrap(p[:, 2])) > 1.2:
                # The place on him that stays where it is through all of this
                c, s, one, no = np.cos(p[:, 2]), np.sin(p[:, 2]), np.ones(len(p)), np.zeros(len(p))
                a = np.concatenate([np.stack([c, s, -one, no], 1), np.stack([-s, c, no, -one], 1)])
                b = -np.concatenate([p[:, 0], p[:, 1]])
                got = np.linalg.lstsq(a, b, rcond=-1)[0]
                if math.sqrt(((a.dot(got) - b) ** 2).mean()) > 0.02:        # none does, so he slid or rolled
                    return None
                v, w = got[:2] - np.array(eye), -np.array(eye)
                off = turned(math.atan2(v[0], v[1]) - math.atan2(w[0], w[1]))
                if abs(math.hypot(*v) - r) < 0.25 * r and abs(off) > math.radians(25):
                    return off
        else:
            self.poses = []
        return None


class Rider(object):
    """Follows him by the scanner. turn() -> (number, when it was complete, [(degrees, metres)]) of the newest turn, or None."""

    def __init__(self, turn, setting, told=lambda: None, clock=time.monotonic, changed=None, gyro=None):
        """gyro: gyro.Gyro. It says how far he turned since the last scan, and learns from this how large its degrees are."""
        self._turn, self._setting, self._told, self._clock = turn, setting, told, clock
        self.gyro = gyro
        self.apart = None                                       # apart.Apart: works it out where nothing holds it up
        self.changed = changed or (lambda new, text: None)      # the scanner sits otherwise than was said
        self._lock, self._stop = threading.RLock(), threading.Event()
        self._number, self._when = None, 0.0
        self.clean = self._last = None                          # the newest without noise; the newest and how he stood
        self.scan, self.at = None, -99.0                        # the newest, and when
        self.pose, self.speed = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
        self._key, self._key_pose, self._way = None, self.pose, True
        self._taken, self._taken_at, self._new = self.pose, -99.0, False
        self._log = collections.deque(maxlen=60)                # (when, pose)
        self._until = None                                      # up to when the others told how he moved since the last take(), see told()
        self.breaks, self._breaks, self.good = 0, 0, False
        self.own, self.heading, self.floor, self._sits = Own(), Heading(), Floor(), None
        self._last_key = None
        self.total = 0.0                                        # radians to the right that he has turned in all
        self.seen, self.unfair = 0.0, 0                         # radians in all by itself alone, which the motion sensor is compared with
        self._sum, self._spin = [0.0, 0.0], 0.0
        self.tips = 0                                           # how often it was found to be tipped otherwise
        self.odd, self._sums, self._doubt = 0, [0.0] * 4, None  # how often the motion sensor contradicted it; what it and the cameras saw; until when it isn't believed
        self.busy_ms, self.share = 0.0, 0.0
        self._slid = False
        self.leaps = 0                                          # how often it was not believed because his wheels can't have done that
        self.why = collections.Counter()                        # how each turn of the scanner came out while he was told to drive
        self.box = collections.deque(maxlen=2500)               # those turns as they were measured, for finding out why it lost him, see rides()
        self._went_at, self._rests = -99.0, None                # when he was last told to go ahead or back; (pose, turned in all) when that had ended

    def start(self):
        t = threading.Thread(target=self._run, name="scans")
        t.daemon = True
        t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(0.02):
            try:
                if self.step():
                    self._stop.wait(min(0.15, 1.5 * self.busy_ms / 1000.0))     # at most two fifths of a core
            except Exception as e:
                print("[scans] %r" % e)
                self._lose()
                self._stop.wait(2)

    # ------------------------------------------------------------- a turn of the scanner

    def _take_scan(self, turn, period, s):
        """Points from the axle, as if all had been measured at the end of the turn."""
        q = np.array(turn, float).reshape(-1, 2)
        a = np.radians((-q[:, 0] if s["flip"] else q[:, 0]) + s["turn"])
        (rx, ry, rz), (_, fy, fz) = lidar.axes(s)
        u, v = q[:, 1] * np.sin(a), q[:, 1] * np.cos(a)
        up = u * rz + v * fz + s.get("height", 0.45)            # tipped, it also sees the floor and the ceiling. Those lines go where he goes
        p = np.stack([u * rx + s["right"], u * ry + v * fy + s["ahead"]], 1)
        ago = (1.0 - q[:, 0] / 360.0) * period
        vx, vy, w = self.speed
        if abs(w) > 0.02 or math.hypot(vx, vy) > 0.02:
            h = -w * ago                                        # how he stood then, from how he stands now
            c, n = np.cos(h), np.sin(h)
            p = np.stack([-vx * ago + p[:, 0] * c + p[:, 1] * n, -vy * ago - p[:, 0] * n + p[:, 1] * c], 1)
        front, back, side = simulator.shape()
        out = (np.abs(p[:, 0]) > side + 0.03) | (p[:, 1] < -back - 0.03) | (p[:, 1] > front + 0.03)
        return Scan(p[out & (up > lidar.lowest(q[:, 1], up, s.get("height", 0.45))) & (up < lidar.CEILING_M)], (s["right"], s["ahead"]), (s["turn"], s["flip"]))

    def _lose(self):
        with self._lock:
            self._key, self.good, self.speed = None, False, (0.0, 0.0, 0.0)
            self.breaks += 1
        if self.gyro is not None:
            self.gyro.compare(0.0, None)

    def step(self):
        """True if it had to look closely."""
        self._did = None
        n, breaks = self._number, self.breaks
        out = self._step()
        if self._did is not None and self._number != n:
            got, told, felt, since = self._did
            how = self._how if self.breaks != breaks else "follows" if self.good else "begins"
            self.why[how] += 1
            q = np.array(got[2], float).reshape(-1, 2)
            self.box.append((got[0], got[1], np.stack([q[:, 0] * 64, q[:, 1] * 1000], 1).clip(0, 65535).astype(np.uint16).tobytes(), tuple(told[:3]), felt, since, how, self.pose))
        return out

    def rides(self):
        """What the scanner measured on his last drives, for the file of a map: [[number, when, base64 of (degrees * 64, millimetres), told, felt, seconds
        since the turn before that fitted, how it came out, his place as this one counts it]]"""
        return [[n, round(at, 3), base64.b64encode(raw).decode(), list(told), felt, round(since, 3), how, [round(v, 4) for v in pose]] for n, at, raw, told, felt, since, how, pose in list(self.box)]

    _did, _how = None, "lost"
    along = None                            # along.Beside
    walls = None                            # walls.Walls

    def _step(self):
        got = self._turn()
        now = self._clock()
        if got is None or got[0] == self._number or len(got[2]) < LEAST:
            if self._key is not None and now - self.at > STALE_S:
                self._lose()
            return False
        told = self._told()
        pushed = bool(told and max(abs(told[0]), abs(told[1])) > 0)
        if not pushed and self.good and max(abs(v) for v in self.speed) < 0.02 and got[1] - self.at < IDLE_S:
            return False                                        # he stands: now and then is enough
        begun = time.monotonic()
        dt = got[1] - self._when
        period = dt / max(1, got[0] - self._number) if self._number is not None and 0 < dt < 2.0 else 0.1
        self._number, self._when = got[0], got[1]
        self._spin = self.speed[2] or (self._spin if pushed else 0.0)
        s = dict(self._setting())
        sits = tuple(s.get(k) for k in ("turn", "ahead", "right", "flip", "height", "tilt", "lean"))
        if sits != self._sits:
            self._sits, self.own = sits, Own()
            self.heading.clear()
            self.floor.clear()
            self._lose()
        felt = self.gyro.turned(self.at, got[1]) if self.gyro is not None and self.at > 0 and 0 < got[1] - self.at < 1.0 else None
        if pushed:
            self._did, self._how = (got, told, felt, got[1] - self.at), "lost"
        if felt is not None:                                    # so he may also turn quickly or start with a jerk
            self.speed = self.speed[:2] + (felt / (got[1] - self.at),)
        elif self._key is None and pushed and 0 < got[1] - self.at < 1.0:
            self.speed = 0.0, 0.0, self._spin                   # lost for a moment: he still turns, and this scan is as skewed by that as the others
        self.floor.apart = self.apart
        if self.walls is not None:                              # the map that it draws, and his place on it
            self.walls.put(got[1], got[2], s, simulator.shape(), min(0.25, period), float(getattr(self.gyro, "rate", 0.0) or 0.0))
        if self.along is not None:                              # how far he goes is worked out otherwise, too, see along.py
            x, _, dial = (tuple(told) + (0, 0, 0))[:3] if told else (0, 0, 0)
            self.along.put(got[1], got[2], s, simulator.shape(), min(0.25, period), x / 100.0 * simulator.pace(dial) * simulator.size("speed"), pushed)
        new = self.floor.feed(got[2], s, told, got[1], felt, self.gyro is not None and self.gyro.live(), self.pose[:2] + (self.total,))
        if new is not None:
            self._tip(s, *new)
            return True
        whole = self._take_scan(got[2], min(0.25, period), s)
        scan = self.own.without(whole)
        if len(scan.pts) < FEWER:
            self._how = "few points"
            self._lose()
            return False
        since = got[1] - self.at
        with self._lock:
            key, base = self._key, self._key_pose
        if key is None:
            if since < 1.0:
                self._bridge(felt, since)
            self._begin(scan, got[1])
            return False
        k = min(since, 0.5)
        guess = add(sub(base, self.pose), tuple(v * k for v in self.speed[:2]) + (self.speed[2] * k if felt is None else felt,))
        old, at = self._last_key or (None, base)
        before = sub(at, add(base, guess))
        try:
            if self.apart is None:
                raise apart.Gone()
            res, older = self.apart.ask("lay", apart.packed(key), apart.packed(old), apart.packed(scan), guess, before)
        except apart.Gone:
            res, older = lay(key, old, scan, guess, before)
        if older:
            key, base = old, at
        if res is None:
            self._how = "nothing fits"
            self._lose()
            self._bridge(felt, since)
            self._begin(scan, got[1])
            return False
        pose = add(base, res[0])
        pose = pose[0], pose[1], self.pose[2] + turned(pose[2] - self.pose[2])
        went = sub(self.pose, pose)
        if felt is not None and abs(went[2] - felt) > ODD_H + 0.06 * abs(felt) * (1 + 1 / max(since, 0.05)):
            # The shape of the room fits somewhere else, too. A turn that the motion sensor didn't feel wasn't one
            self.odd += 1
            self._how = "not as felt"
            self.seen += went[2]
            with self._lock:
                self.breaks += 1
                self.speed = (0.0, 0.0, 0.0)
            self._bridge(felt, since)
            self.gyro.compare(got[1], self.seen)                # if it is the one that is wrong, that shows after a while
            self._begin(scan, got[1])
            return False
        go = self._goes(told, got[1])
        if math.hypot(went[0], went[1]) > LEAP_M + (2.0 if go else 0.3) * since:
            # In an open place a wall looks the same from everywhere along it, and people walk about. He himself doesn't leap
            self.leaps += 1
            self._how = "leap"
            with self._lock:
                self.breaks += 1
                self.speed = (0.0, 0.0, 0.0)
            self._bridge(felt, since)
            self._begin(scan, got[1])
            return False
        if felt is not None and not self._fair(felt, went[2]):
            self._begin(scan, got[1])
            return False
        off, _ = held(res[1])
        slid = self._slides(pose, go)
        with self._lock:
            if since > 0:
                self.speed = tuple(v / since for v in went) if max(math.hypot(went[0], went[1]), abs(went[2])) > 0.003 else (0.0, 0.0, 0.0)
            self.total += went[2]
            self.seen += went[2]
            self.pose, self.scan, self.at, self.share = pose, scan, got[1], res[2]
            self._way, self.good, self._new, self._misses = off < WEAK_M, True, True, 0
            self._slid = slid
            self._log.append((got[1], pose))
            # For the map only what an earlier scan hit, too
            old, self._last = self._last, (scan, pose)
            self.clean = Scan(scan.pts[votes.twice(scan.pts, pose, [(old[0].pts, old[1])])], scan.eye, scan.sits) if old else scan
        self.own.feed(whole, pose[2])
        if self.gyro is not None:
            self.gyro.compare(got[1], self.seen)
        d = sub(self._mark[1], pose)
        still = told and self._mark[0] and all(a * b >= 0 for a, b in zip(told[:2], self._mark[0]))
        if not still:
            self._mark = (told[:2] if told else None), pose
        elif math.hypot(d[0], d[1]) > 0.08 or abs(d[2]) > 0.1:
            wrong = self.heading.feed(d, told[:2], pose, scan.eye) if self._way else None
            self._mark = told[:2], pose
            if self.heading.wrong > 0.9:
                self._put_right(s, None)
                return True
            if wrong is not None:
                self._put_right(s, wrong)
                return True
        d = sub(base, pose)
        if math.hypot(d[0], d[1]) > KEY_M or abs(d[2]) > KEY_H or res[2] < SHARE + 0.08:
            with self._lock:
                self._last_key, self._key, self._key_pose = (key, base), scan, pose
        self.busy_ms += 0.1 * ((time.monotonic() - begun) * 1000 - self.busy_ms)
        return True

    def _bridge(self, felt, since):
        """It lost its hold for a moment. He went on turning meanwhile: as the motion sensor felt, else as fast as he did until then. Left out,
        a slow round with many such moments came out a fifth too short."""
        with self._lock:
            self.total += felt if felt is not None else self._spin * since if since < 1.0 else 0.0

    def _fair(self, felt, saw):
        """Whether it has seen him turn as far as he felt, over a longer piece. From one scan to the next a line that goes along with him, like the floor,
        holds it back only a little. False: it is fooled, and what it missed is put right."""
        self._sum = [a + b for a, b in zip(self._sum, (felt, saw))]
        a, b = self._sum
        if max(abs(a), abs(b)) < FAIR_H:
            return True
        self._sum = [0.0, 0.0]
        if abs(a - b) < FAIR * max(abs(a), abs(b)):
            return True
        self.unfair += 1
        self._how = "turned less than felt"
        self.seen += saw
        with self._lock:
            self.total += a - b + saw
            self.breaks += 1
            self.speed = (0.0, 0.0, 0.0)
        self.gyro.compare(self._when, self.seen)
        return False

    def _goes(self, told, now):
        """Whether his wheels may take him somewhere: he is told to go ahead or back, or was a moment ago, or that is unknown."""
        if told is None or abs(told[0]) > 6:
            self._went_at = now
        return now - self._went_at < COAST_S

    def _slides(self, pose, go):
        """He turns on the spot or stands, and yet the scanner has taken him away from there. Then the way that it tells isn't his."""
        if go or self._rests is None:
            self._rests = pose, pose[2]
            return False
        d = sub(self._rests[0], pose)
        return math.hypot(d[0], d[1]) > SLIDE_M[0] + SLIDE_M[1] * abs(pose[2] - self._rests[1])

    _mark = (None, (0.0, 0.0, 0.0))

    def _begin(self, scan, at):
        with self._lock:
            self._key, self._key_pose, self._last_key = scan, self.pose, None
            self._misses += 1
            self.scan, self.at, self.good, self._way, self._last, self.clean = scan, at, True, True, None, None
            self._mark = None, self.pose
            self._log.append((at, self.pose))

    def _put_right(self, s, wrong):
        """The scanner sits otherwise than was said. wrong: radians that it is turned too far to the right, None: it is upside down."""
        self.heading.clear()
        if wrong is None:
            new = {"flip": not s["flip"]}
            text = "The laser scanner sees him turn the other way than he does, so it sits upside down%s. He has put that right." % ("" if new["flip"] else " no longer")
        else:
            new = {"turn": round(turned(math.radians(s["turn"]) - wrong) * 180 / math.pi, 1)}
            text = "By how he moves, the front of the laser scanner is turned to the right by %g\u00b0, not %g\u00b0. He has put that right." % (new["turn"], s["turn"])
        print("[scans] " + text)
        self._lose()
        self.changed(new, text)

    def _tip(self, s, tilt, lean):
        """The scanner is tipped otherwise than was said."""
        def words(tilt, lean):
            out = ["%g\u00b0 down toward his %s" % (abs(v), side) for v, side in ((tilt, "back" if tilt > 0 else "front"), (lean, "right" if lean > 0 else "left")) if abs(v) >= 0.5]
            return " and ".join(out) or "level"
        new = {"tilt": round(tilt, 1), "lean": round(lean, 1)}
        text = "The laser scanner %s, not %s. He has put that right%s" % (
            "sits " + words(**new) if words(**new) == "level" else "is tipped " + words(**new), words(s.get("tilt", 0.0), s.get("lean", 0.0)),
            ", and no longer takes the line where it hits the floor for a wall." if words(**new) != "level" else ".")
        print("[scans] " + text)
        self.tips += 1
        self.floor.clear()
        self._lose()
        self.changed(new, text)

    # ------------------------------------------------------------- for awareness.py

    def contradicts(self, mine, seen):
        """mine: what take() said. seen: the same by the cameras, or None. True while the scanner says that he stands though he is told to
        move and the cameras see him do so. Then it measures something that goes with him, or the floor."""
        told = self._told()
        if not told or max(abs(told[0]), abs(told[1])) <= 6:
            self._sums = [0.0] * 4
        elif seen is not None:
            s = self._sums = [0.97 * v for v in self._sums]
            if seen[3] and mine[3]:
                s[0], s[1] = s[0] + math.hypot(mine[0], mine[1]), s[1] + math.hypot(seen[0], seen[1])
            s[2], s[3] = s[2] + abs(mine[2]), s[3] + abs(seen[2])
            if s[1] > 0.25 and s[0] < 0.35 * s[1] or s[3] > 0.35 and s[2] < 0.35 * s[3]:
                self._sums, self._doubt = [0.0] * 4, self._clock() + DOUBT_S
                print("[scans] the laser scanner says that he stands, the cameras see him move: not used for %d s" % DOUBT_S)
        return self.doubted()

    def judge(self, laser, deep, felt):
        """What the scanner, the depth camera and the motion sensor have counted since the last call: (metres, radians) of the first two, or None, and
        radians. When the others agree that he moves while the scanner stands, whoever drives him, it looks at something that goes along with him."""
        s = self._tally = [0.985 * v for v in self._tally]
        if self._owes and (deep is None or deep[0] > 0.0 or felt):      # it has been fooled: first it must follow him again for a while
            fits = (deep is None or abs(laser[0] - deep[0]) < 0.5 * deep[0] + 0.02) and (felt is None or abs(laser[1] - abs(felt)) < 0.5 * abs(felt) + 0.01)
            self._owes = max(0.0, self._owes - laser[0] - laser[1]) if fits else 0.5
        if deep is not None:
            s[0], s[1] = s[0] + laser[0], s[1] + deep[0]
        if felt is not None:
            s[2], s[3] = s[2] + laser[1], s[3] + abs(felt)
        if s[1] > 0.2 and s[0] < 0.35 * s[1] or s[3] > 0.2 and s[2] < 0.35 * s[3]:
            print("[scans] the laser scanner says that he stands. %s: not used for a while" % (
                "The depth camera has seen him go %.2f m" % s[1] if s[1] > 0.2 and s[0] < 0.35 * s[1] else "The motion sensor felt him turn by %.0f degrees" % math.degrees(s[3])))
            self.fool()
        return self.doubted()

    def fool(self):
        """It is wrong: it says that he stands, and he moves. Again and again: then it is asked less and less often."""
        self.fooled += 1
        self._owes = 0.5                        # metres and radians
        self._tally, self._doubt = [0.0] * 4, self._clock() + min(20, self.fooled) * DOUBT_S

    def behind(self):
        """The others have lately counted more than the scanner, but not so much yet that it must be wrong."""
        s = self._tally
        return s[1] > 0.025 and s[0] < 0.35 * s[1] or s[3] > 0.025 and s[2] < 0.35 * s[3]

    _tally, fooled, _owes = [0.0] * 4, 0, 0.0
    _misses = 0                             # scans in a row that fit nothing before them

    def doubted(self):
        return self._doubt is not None and self._clock() < self._doubt

    def live(self):
        """Whether it follows him now."""
        with self._lock:
            return self.good and self._misses < LOST and not self.doubted() and self._clock() - self.at < STALE_S

    def waiting(self):
        """Nothing new since the last take(), but the next turn will tell what happened since then."""
        with self._lock:
            return self.live() and not self._new and self.breaks == self._breaks and self._clock() - self.at < 0.3

    def take(self):
        """(right, forward, turn, whether the way was seen, how exact that is) since the last call, from his place then. None while it isn't known."""
        with self._lock:
            whole, live = self.breaks == self._breaks, self.live()
            fresh = self._new
            self._breaks, self._new = self.breaks, False
            begin, self._until = self._begins(), None
            if not whole or not live:
                self._taken = self.pose
                return None                     # a part of it wasn't seen
            self._taken = begin
            told = self._told()
            d = sub(self._taken, self.pose)
            if not (told and max(abs(told[0]), abs(told[1])) > 0) and math.hypot(d[0], d[1]) < REST_M and abs(d[2]) < REST_H:
                return 0.0, 0.0, 0.0, True, EXACT
            if not fresh:
                return None                     # too late with the next one. That isn't the same as that he stands
            way = self._way and not self._slid
            if told and abs(told[0]) > 6 and abs(told[0]) > 2 * abs(told[1]) and math.hypot(d[0], d[1]) > 0.01:
                # He can't go sideways, or the other way than he is told: then it isn't known yet how the scanner sits
                way = way and d[1] * told[0] > 0 and abs(d[0]) < d[1] * (1 if told[0] > 0 else -1)
            self._taken = self.pose
            return d + (way, EXACT)

    def told(self, until):
        """The last take() was not used, others told how he moved until then. So the next one must not tell that again."""
        with self._lock:
            self._until = until

    def _begins(self):
        """His place from which the next take() counts."""
        at = None if self._until is None else self._where(self._until)
        return self._taken if at is None else at

    def _where(self, at):
        """How he stood at that time, or None."""
        log = list(self._log)
        if not log or at < log[0][0] - 0.2:
            return None
        for (t0, p), (t1, q) in zip(log[-2::-1], log[:0:-1]):
            if t0 <= at <= t1:
                k = (at - t0) / (t1 - t0) if t1 > t0 else 0.0
                d = sub(p, q)
                return add(p, (d[0] * k, d[1] * k, d[2] * k))
        if at < log[0][0]:
            return log[0][1]
        k = min(0.3, at - log[-1][0])
        return add(log[-1][1], tuple(v * k for v in self.speed))

    def rel(self, at):
        """How he stood at that time, from his place at the last take(), or None."""
        with self._lock:
            then = self._where(at) if self.live() else None
            return None if then is None else sub(self._begins(), then)

    def count(self):
        """(when, his place as this one counts it, whether the way is known, how often it was interrupted), or None, for fusion.py."""
        with self._lock:
            return (self.at, self.pose, self._way and not self._slid, self.breaks) if self.live() else None

    def view(self):
        """(the newest scan, how he stood then, from his place at the last take()), or None."""
        with self._lock:
            return (self.clean or self.scan, sub(self._begins(), self.pose)) if self.live() and self.scan is not None and not self.behind() and not self._owes else None

    def rate(self):
        """Degrees a second to the right."""
        return math.degrees(self.speed[2])

    def state(self):
        return {"follows": self.live(), "doubted": self.doubted(), "odd": self.odd, "fits": round(100 * self.share), "ms": round(self.busy_ms), "fooled": self.fooled, "why": dict(self.why)}


def of_scanner():
    """turn() for Rider."""
    s = lidar.SCANNER
    return s.newest() if s is not None and s.set["on"] else None
