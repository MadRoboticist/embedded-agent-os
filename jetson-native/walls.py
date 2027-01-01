#!/usr/bin/env python3
"""
His place on the map that his laser scanner has drawn so far, and that map.

Going by his moves alone (along.py, the motion sensor) he is off by a few inches after a round through the garage, and by more after the next. So twice a
second what the scanner saw in the last 2 seconds is laid on all that it has seen before, and he is moved a part of the way to where it fits best. What he
sees now goes onto the same map. Photos lie where he stood by it (stitch.Stitch.fixed), so they no longer pull each other about, and a garage door that
looks like the one at the other end can't put him there.

If he is lost, or was carried while he was off, the last 6 seconds are laid on the whole map in every direction. Only a place that fits well, and clearly
better than every other one, counts. Until then he says that he doesn't know.

What he has drawn in the last seconds is as far off as he is now, and would only tell him that he is right. So it counts less than what was there before,
and goes onto the map for good a little later.

The scanner is tipped, so what it draws is no slice at one height. What stands shows all the same, and looks the same when he comes back.

All the work is done in a program of its own (apart.py): numpy beside his busy threads would take seconds. Python 3.6 compatible. Test: test_walls.py
"""
import math
import os
import threading
import time
import zlib

import numpy as np

from apart import Gone
import performance
import scheduler
import quick
import stitch

CELL = 0.05
N = 800                             # cells across: 40 m, and the map begins in the middle
MID = N // 2
EVERY_S, RESTING_S = 0.5, 4.0
APART_S = 0.18                      # every second turn is enough, and costs half
WINDOW_S, WHOLE_S = 2.0, 6.0        # so much of what he saw is laid on the map: where he should be, and anywhere
ROOM = 180                          # cells on each side of him that matter: what the scanner reaches
SEARCH = ((0.1, 1.0, 0.3, 4.0), (0.05, 0.5, 0.1, 1.0), (0.02, 0.25, 0.04, 0.5))        # step, step in degrees, how far, how many degrees
WIDE = 0.8                          # how far instead, if he isn't sure of his place
FITS, AGREES, FAILS = 0.45, 0.6, 0.35       # share of what he sees that is on the map there: to go by it, to know his place again by it, and too little
FOUND, CLEARLY, MANY = 0.55, 0.1, 120       # the same for a place anywhere: share, so much better than any other place, points
PART = 0.3                          # of the way that he is moved at once, if that happens every half second
FRESH, AT_ONCE, LESS = 24, 8, 0.6   # so many of the newest drawings aren't on the map yet; so many go onto it at once; what they count beside the older ones
AGAIN_S = 10.0                      # between two looks over the whole map, while he believes to know his place
LONG_S = 12.0                       # so long it may take to draw the map, or to look for him anywhere on it, on a busy TX1. Given up, it would begin anew 20 s later
KNOWN = 800                         # cells that a map needs before he can be found on it
SURE_S = 12.0
CAP = 12                            # what was seen more often than that isn't surer: it must be able to go
THROUGH = 0.3                       # so far before what it hit the scanner has surely seen through
FILE = "walls.npz"


# ------------------------------------------------------------- the work, in the other program

def _put(p, pose):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([p[:, 0] * c + p[:, 1] * s + pose[0], p[:, 1] * c - p[:, 0] * s + pose[1]], 1)


def _together(turns, s, shape, cell):
    """What some turns of the scanner saw, as rows of: place from where he is now, height, and where the scanner was. turns: [(float32 degrees and metres,
    his place then from here, turn rate, seconds)]"""
    import along
    got = []
    for raw, rel, spin, period in turns:
        q = along.points(np.frombuffer(raw, np.float32), s, shape, period, 0.0, spin, True)
        eye = _put(np.array([[s["right"], s["ahead"]]]), rel)
        got.append(np.column_stack([_put(q[:, :2], rel), q[:, 2], np.repeat(eye, len(q), 0)]))
    p = np.concatenate(got) if got else np.zeros((0, 5))
    return p[np.unique((p[:, :2] / cell).round().astype(int), axis=0, return_index=True)[1]] if len(p) else p


def _near(hit):
    """(1 where something was seen, and less beside it; the same, but most in the middle of it)"""
    import cv2
    hit = np.minimum(hit, 4).astype(np.float32)
    return np.stack([np.minimum(1.0, cv2.GaussianBlur(hit, (0, 0), 1.6)), np.minimum(1.0, cv2.GaussianBlur(hit, (0, 0), 1.0) / 2.4)])


def _cells(w, n, corner):
    ij = (w / CELL + MID - np.asarray(corner) + 0.5).astype(int)
    return ij, ((ij >= 0) & (ij < n)).all(1)


def _draw(hit, high, raw, pose, tall):
    """Puts what he saw on the whole map. hit: how often something was seen in a cell. high: how high up at most, cm. raw: rows of _together() as float32.
    pose: his place then. tall: how high the scanner is. What it sees through where it stood, no higher up than it was seen before, isn't there any more:
    somebody has walked on."""
    import cv2
    p = np.frombuffer(raw, np.float32).reshape(-1, 5).astype(float)
    if not len(p) or quick.draw(hit, high, np.frombuffer(raw, np.float32).reshape(-1, 5), pose, tall, CELL, THROUGH, CAP):
        return
    w, eye = _put(p[:, :2], pose), _put(p[:, 3:5], pose)
    far = np.hypot(*(w - eye).T)
    at = np.arange(0.3, 7.0, CELL)
    ray, k = np.nonzero(at[None, :] < far[:, None] - THROUGH)
    part = at[k] / far[ray]
    ij, ok = _cells(eye[ray] + part[:, None] * (w - eye)[ray], N, (0, 0))
    up = 100 * (tall + part * (p[ray, 2] - tall))
    ij, up = ij[ok], up[ok]
    low = np.full((N, N), 999.0, np.float32)
    order = np.argsort(-up)
    low[ij[order, 1], ij[order, 0]] = up[order]                 # the lowest one counts
    ij, ok = _cells(w, N, (0, 0))
    ij, up = ij[ok], 100 * p[ok, 2]
    new = np.zeros((N, N), np.uint8)
    new[ij[:, 1], ij[:, 0]] = 1
    gone = (hit > 0) & (low <= high + 5.0) & (cv2.dilate(new, np.ones((7, 7), np.uint8)) == 0)          # along a wall it sees past it by a hair
    hit[gone] -= 1
    new = np.unique(ij, axis=0)
    hit[new[:, 1], new[:, 0]] = np.minimum(hit[new[:, 1], new[:, 0]], CAP - 1) + 1
    np.maximum.at(high, (ij[:, 1], ij[:, 0]), up.clip(0, 250).astype(np.uint8))
    high[hit == 0] = 0


def _packed(*grids):
    return tuple(zlib.compress(g.tobytes(), 1) for g in grids)


def _unpacked(n, *raws):
    return [np.frombuffer(zlib.decompress(r), np.uint8).reshape(n, n).copy() for r in raws]


def lay(raw, high, drawn, tall):
    """Puts drawn, [(rows, place)], on the map. -> (both grids, how many cells are known, [x, y, height] of what stands, cm as int16)"""
    hit, high = _unpacked(N, raw, high)
    for rows, pose in drawn:
        _draw(hit, high, rows, pose, tall)
    j, i = np.nonzero(hit >= 3)
    there = np.stack([(i - MID) * CELL * 100, (j - MID) * CELL * 100, high[j, i]], 1).round().astype(np.int16)
    return _packed(hit, high) + (int((hit >= 2).sum()), there.tobytes())


def here(turns, s, shape, raw, drawn, n, corner, guess, wide):
    """Where he is, near guess. raw: n x n cells of the map from corner on; drawn: what was seen just now and isn't on it yet. -> (place, share that fits
    there, points, the rows of _together() as float32)"""
    p = _together(turns, s, shape, CELL)
    rows, p = p.astype(np.float32).tobytes(), p[:, :2]
    hit, new = _unpacked(n, raw)[0], np.zeros((n, n), np.uint8)
    for q, pose in drawn:
        ij, ok = _cells(_put(np.frombuffer(q, np.float32).reshape(-1, 5)[:, :2].astype(float), pose), n, corner)
        new.ravel()[np.unique(ij[ok, 1] * n + ij[ok, 0])] += 1
    if len(p) < 40 or (hit >= 2).sum() + (new >= 2).sum() < 150:
        return tuple(guess), None, len(p), rows
    old, new = _near(hit), _near(new)
    score, near, best, at = np.maximum(old, LESS * new).sum(0).ravel(), np.maximum(old[0], new[0]).ravel(), None, tuple(guess)
    for step, turn, far, most in SEARCH:
        if wide and step == SEARCH[0][0]:
            far = WIDE
        shifts = np.arange(-far, far + 1e-6, step)
        got = quick.fit(score.reshape(n, n), near.reshape(n, n), CELL, MID, corner, p, at, guess, shifts, at[2] + np.radians(np.arange(-most, most + 1e-6, turn)), 0.1 if wide else 1.0)
        if got is not None:
            at, best = got[0], (got[2], got[0], got[1])
            continue
        sx, sy = [q.ravel() for q in np.meshgrid(shifts, shifts)]
        c, best = at, None
        for a in np.arange(-most, most + 1e-6, turn):
            h = c[2] + math.radians(a)
            w = _put(p, (c[0], c[1], h))
            i = ((w[None, :, 0] + sx[:, None]) / CELL + MID - corner[0] + 0.5).astype(int).clip(0, n - 1)
            j = ((w[None, :, 1] + sy[:, None]) / CELL + MID - corner[1] + 0.5).astype(int).clip(0, n - 1)
            hold = (0.1 if wide else 1.0) * (1.3 * ((c[0] + sx - guess[0]) ** 2 + (c[1] + sy - guess[1]) ** 2) + 0.003 * math.degrees(h - guess[2]) ** 2)
            good = score[j * n + i].mean(1) - hold
            k = int(np.argmax(good))
            if best is None or good[k] > best[0]:
                best = float(good[k]), (float(c[0] + sx[k]), float(c[1] + sy[k]), float(h)), float(near[j[k] * n + i[k]].mean())
        at = best[1]
    return at, best[2], len(p), rows


def anywhere(turns, s, shape, raw):
    """Where on the whole map he is. -> (place, share that fits, share at the best other place, points)"""
    import cv2
    p, hit = _together(turns, s, shape, 2 * CELL)[:, :2], _unpacked(N, raw)[0]
    if len(p) < 40:
        return None
    near = np.minimum(1.0, 3.0 * cv2.GaussianBlur((hit >= 3).astype(np.float32), (0, 0), 1.6))
    half = cv2.resize(near, (N // 2, N // 2), interpolation=cv2.INTER_AREA)
    rows, cols = np.nonzero(half.max(1) > 0)[0], np.nonzero(half.max(0) > 0)[0]
    if not len(rows):
        return None
    y0, x0 = max(0, rows[0] - 20), max(0, cols[0] - 20)
    half = half[y0:rows[-1] + 21, x0:cols[-1] + 21]
    reach = int(np.hypot(p[:, 0], p[:, 1]).max() / (2 * CELL)) + 2          # so nothing wraps around into the map
    tall, wide = [2 * cv2.getOptimalDFTSize((k + reach + 1) // 2) for k in half.shape]
    full, out, turned = np.zeros((tall, wide), np.float32), [], {}
    full[:half.shape[0], :half.shape[1]] = half
    F = cv2.dft(full, nonzeroRows=half.shape[0])
    for deg in range(0, 360, 3):
        if deg < 180:
            q = (_put(p, (0.0, 0.0, math.radians(deg))) / (2 * CELL)).round().astype(int)
            k = np.zeros((tall, wide), np.float32)
            np.add.at(k, (q[:, 1] % tall, q[:, 0] % wide), 1.0 / len(q))
            turned[deg] = cv2.dft(k)
        # Turned by half a turn more, each point is on the other side of him: that is the same with its sign changed
        r = cv2.idft(cv2.mulSpectrums(F, turned[deg % 180], 0, conjB=deg < 180), flags=cv2.DFT_SCALE, nonzeroRows=half.shape[0])[:half.shape[0], :half.shape[1]]
        m = np.unravel_index(int(r.argmax()), r.shape)
        out.append((float(r[m]), (m[1] + x0) * 2 * CELL - MID * CELL + CELL / 2, (m[0] + y0) * 2 * CELL - MID * CELL + CELL / 2, deg))
    out.sort(reverse=True)
    b = out[0]
    other = next((o[0] for o in out if math.hypot(o[1] - b[1], o[2] - b[2]) > 0.6 or abs((o[3] - b[3] + 180) % 360 - 180) > 12), 0.0)
    return (b[1], b[2], stitch.turned(math.radians(b[3]))), b[0], other, len(p)


def work(what, *args):
    return {"here": here, "anywhere": anywhere, "lay": lay}[what](*args)


# ------------------------------------------------------------- the map, and him on it

class Walls(object):
    """him: awareness.Awareness. live: () -> whether the scanner measures."""

    def __init__(self, him, apart, clock=time.monotonic):
        self.him, self.apart, self._clock = him, apart, clock
        self._lock, self._wake, self._quit = threading.Lock(), threading.Event(), False
        self._turns, self._of = [], None                # [[when, turn, turn rate, seconds, his moves added up then]]; the map that this belongs to
        self._next, self._fit, self._bad, self._laid, self._saved, self._shown = 0.0, None, 0, 0, 0.0, 0.0
        self._empty()
        self.ms, self.waits, self.count = 0.0, 0.0, {"fits": 0, "new": 0, "not": 0, "found": 0, "far": 0.0, "gone": 0, "moving_s": 0.0, "moving": 0}
        self._pause, self._looked, self._seen = 3.0, None, None         # _seen: the newest turn of the last look

    def _empty(self):
        self.hit, self.high, self._good, self._changed = np.zeros((N, N), np.uint8), np.zeros((N, N), np.uint8), -99.0, False
        self._there = np.zeros((0, 3))                  # what stands: x, y and how high it was seen, metres
        self._new, self._searched, self._put = [], -99.0, 0.0          # [(what he saw, see _together(); his place then)]
        self._fit, self._bad, self._laid, self._cells = None, 0, 0, 0

    def start(self):
        t = threading.Thread(target=self._run, name="walls")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._quit = True
        self._wake.set()
        self.save()

    def sure(self):
        """Whether he goes by this map now. Then photos don't tell where he is.
        Only while what the scanner sees fits the map: a look that fits badly still counts as a look, and before, that kept photos from
        telling where he is while the scanner itself didn't know. Photos taken then went on the map where he believed he was, as a second copy."""
        return (self._clock() - self._good < SURE_S and self.him.placed() and self._mine()
                and (self._fit is None or self._fit >= FITS))

    def _mine(self):
        st = self.him.stitch
        return st is not None and self._of is not None and self._of[0] == st.folder and self._of[1] is st.key

    def state(self):
        """For the log."""
        return dict(self.count, moving_s=round(self.count["moving_s"]), far=round(self.count["far"], 2), ms=round(self.ms), waits=round(self.waits), cells=self._cells, fit=None if self._fit is None else round(self._fit, 2))

    # ---- from the scanner

    def put(self, at, turn, s, shape, period, spin):
        if self._turns and 0.0 <= at - self._turns[-1][0] < APART_S:
            return
        with self._lock:
            self._turns = [t for t in self._turns if at - t[0] < WHOLE_S and t[0] < at] + [[at, np.asarray(turn, np.float32).tobytes(), spin, period, None]]
            self._sits = dict(s), shape
        self._wake.set()

    def _run(self):
        while not self._quit:
            self._wake.wait(1.0)
            self._wake.clear()
            try:
                self.step()
            except Exception as e:
                print("[walls] %r" % e)
                time.sleep(1.0)

    def step(self):
        now, him = self._clock(), self.him
        if now < self._next or him.stitch is None:
            return
        duty = scheduler.knob("draw_duty")
        if duty is not None:
            if duty <= 0.02:
                self._next = now + 1.0
                return
            self._next = now + max(EVERY_S - 0.1, (EVERY_S - 0.1) / max(0.05, duty))
        else:
            self._next = now + EVERY_S - 0.1                # the next turn after that
        if not self._mine():
            self._open()
        with self._lock:
            turns = list(self._turns)
        if len(turns) < 3 or now - turns[-1][0] > 1.0:
            return
        asked = time.time()
        late = [t for t in turns if t[4] is None or now - t[0] < 2.5]           # his moves are told a little late, and then known for 3 s only
        odos, odo, pose, err, until = him.moves_at([t[0] for t in late])
        for t, o in zip(late, odos):
            t[4] = o if t[0] <= until + 0.02 else None
        turns = [t for t in turns if t[4] is not None]          # the newest may have to wait until his moves are counted. Else they would count twice
        if len(turns) < 3 or turns[-1][0] == self._seen:
            self._next = now
            return
        self._seen = turns[-1][0]
        last = turns[-1][4]
        rows = [(t[1], stitch.sub(last, t[4]), t[2], t[3]) for t in turns if turns[-1][0] - t[0] < WINDOW_S]
        moved = max(max(abs(r[1][0]), abs(r[1][1]), 0.3 * abs(r[1][2])) for r in rows)
        s, shape = self._sits
        known, begun = self._cells >= KNOWN, time.time()
        try:
            if known and (not him.placed() or self._bad >= 6 and now - self._searched > AGAIN_S):
                self._searched = now
                if self._again(turns, last, s, shape):
                    return
                self._bad = 0                           # new to him, or too little to tell
                if not him.placed():
                    self._next = now + 2.0
                    return
            if not him.placed():
                return                                  # a map without this one, from before: photos have to tell
            guess = stitch.add(pose, stitch.sub(odo, last))
            x, y = [int(g / CELL + MID) for g in guess[:2]]
            a, b = [max(0, min(N - 2 * ROOM, k - ROOM)) for k in (x, y)]
            raw = _packed(self.hit[b:b + 2 * ROOM, a:a + 2 * ROOM])[0]
            at, fit, many, p = self.apart.ask("walls", "here", rows, s, shape, raw, self._new, 2 * ROOM, (a, b), guess, err > 0.35 or self._bad > 2)
        except Gone:
            self.count["gone"] += 1
            return
        self.ms, self.waits = 0.9 * self.ms + 100.0 * (time.time() - begun), 0.9 * self.waits + 100.0 * (begun - asked)
        looked = time.time()
        if not self._mine() or not him.placed():
            return
        self._fit, self._good = fit, now
        if moved > 0.03:                                # how often he looks while he drives: twice a second it should be
            if self._looked is not None and now - self._looked < 60.0:
                self.count["moving_s"], self.count["moving"] = self.count["moving_s"] + now - self._looked, self.count["moving"] + 1
            self._looked = now
        else:
            self._looked = None
        if fit is not None and fit >= FITS:
            d = at[0] - guess[0], at[1] - guess[1], stitch.turned(at[2] - guess[2])
            part = 1.0 if self._bad > 2 and fit >= AGREES else 1.0 - (1.0 - PART) ** (min(3.0, max(EVERY_S, now - self._put)) / EVERY_S)
            self._put = now
            new = tuple(g + part * k for g, k in zip(guess, d))
            self.count["fits"] += 1
            self.count["far"] += math.hypot(d[0], d[1]) * part
            self._bad = 0
            him.by_walls(guess, new, 0.04)
        else:
            new = guess
            self.count["new" if fit is None or not known else "not"] += 1
            self._bad = self._bad + 1 if fit is not None and fit < FAILS and known and moved > 0.03 else self._bad
        self._laid = 0 if moved > 0.03 else self._laid + 1
        if him.m["mapping"] and self._laid <= 4 and self._bad < 3:
            self._new.append((p, new))
            self._changed = True
            if len(self._new) >= FRESH + AT_ONCE:
                got = self._with(self._new[:AT_ONCE])
                if got is not None and self._mine():
                    (self.hit, self.high, self._cells, _), self._new = got, self._new[AT_ONCE:]
        if self._laid > 4:
            self._next = now + RESTING_S
        if now - self._shown > self._pause and self._changed:
            begun = time.time()
            self._shown, got = now, self._with(self._new)
            self._pause = max(3.0, 8 * (time.time() - begun))           # only for the eye: knowing where he is comes first
            if got is not None and self._mine():
                self._there = got[3]
                him.stitch.show_walls(self.places())
        if now - self._saved > 30.0:
            self.save()
        performance.took("walls", (begun - asked, looked - begun, time.time() - looked))

    def _with(self, new):
        """[the map, how high, cells that are known, what stands] with that on it, worked out in the other program. None without it."""
        try:
            raw, high, cells, there = self.apart.ask("walls", "lay", *(_packed(self.hit, self.high) + (new, self._sits[0].get("height", 0.45))), most_s=LONG_S)
        except Gone:
            return None
        return _unpacked(N, raw, high) + [cells, np.frombuffer(there, np.int16).reshape(-1, 3) / 100.0]

    def _again(self, turns, last, s, shape):
        """He doesn't know where he is, or what he sees doesn't fit there any more: does it anywhere on the map?"""
        him = self.him
        rows = [(t[1], stitch.sub(last, t[4]), t[2], t[3]) for t in turns]
        got = self._with(self._new) if self._new else [self.hit]
        got = self.apart.ask("walls", "anywhere", rows, s, shape, _packed(got[0])[0], most_s=LONG_S) if got is not None else None
        if got is None or not self._mine():
            return False
        at, fit, other, many = got
        if many < MANY or fit < FOUND or fit - other < CLEARLY:
            return False
        was = stitch.add(him._pose(), stitch.sub(him.odo, last))
        far = math.hypot(at[0] - was[0], at[1] - was[1])
        print("[walls] he found his place by the walls: %.0f %% of what he sees fits there, %.0f %% at the next best place. That is %.2f m and %.0f degrees from where he thought he was" % (
            100 * fit, 100 * other, far, math.degrees(abs(stitch.turned(at[2] - was[2])))))
        self.count["found"] += 1
        self._bad, self._new = 0, []                    # those were drawn from a wrong place
        him.by_walls(was, at, 0.1, True)
        return True

    # ---- to be kept and shown

    def places(self):
        """n x 3: where something stands and how high up it was seen, metres on the map."""
        return self._there

    def _open(self):
        st = self.him.stitch
        self.save()
        of = (st.folder, st.key)
        with self._lock:
            self._empty()
            self._turns = []
        path = os.path.join(of[0], FILE)
        if st.views and os.path.exists(path):
            try:
                with np.load(path, allow_pickle=False) as z:
                    hit, high = z["hit"], z["high"]
                if hit.shape == high.shape == (N, N) and hit.dtype == high.dtype == np.uint8:
                    self.hit, self.high, self._cells = hit.copy(), high.copy(), int((hit >= 2).sum())
                    j, i = np.nonzero(hit >= 3)
                    self._there = np.stack([(i - MID) * CELL, (j - MID) * CELL, high[j, i] / 100.0], 1)
            except Exception as e:
                print("[walls] could not be read: %r" % e)
        self._of = of
        st.show_walls(self.places())

    def save(self):
        self._saved = self._clock()
        if not self._changed or not self._mine() or not os.path.isdir(self._of[0]):
            return
        got = (self._with(self._new) if self._new else None) or (self.hit, self.high)
        hit, high, self._changed = got[0], got[1], False
        path = os.path.join(self._of[0], FILE)
        with open(path + ".tmp", "wb") as f:
            np.savez_compressed(f, hit=hit, high=high)
        os.replace(path + ".tmp", path)
