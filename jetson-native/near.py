"""What is close around him: where the floor was seen to be free, where something stands, and what he has not seen.

It needs no names and no trained model, so it works on anything with some pattern on it, indoors or out. It is
filled with places measured by the cameras while he drives (eyes.py), by the laser scanner if there is one, and by what his floor
camera sees standing on the floor ahead (floor_cam.py).
It keeps its own count of his position, because corrections of the big map must not shift what is next to him.
Only what was measured is claimed: a part nobody looked at is "not seen", never "free".
Python 3.6 compatible, no other packages needed. Metres; right and forward from the middle of the big wheels' axle.
"""
import math
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

import simulator

CELL = 0.2
REACH_M = 4.0               # what is farther away is not kept
LOW_M, HIGH_M = 0.08, 0.15  # lower than the first is floor; he fits under what hangs this much above his cap
STANDS_S, FREE_S = 300.0, 600.0     # then it may have changed and he doesn't know any more
BEAM_M = 0.85               # a beam of the laser this low or lower tells whether something stands there
EXACT_M = 0.02              # so exact is a measured place at best
SAME_M = 0.15               # a place measured from pictures is off by so much easily, one by the laser scanner by a centimetre
LOW_CELL = 0.1              # squares of what the laser scanner hit low down
SAME_LOOK_M = 0.15          # what the floor camera sees so close to where it saw something before is that thing
BARE_M = 0.1                # and so close to a piece of bare floor nothing stands
KEEPS_S = 120.0             # so long it is remembered where the camera can't see it: right ahead of his front the picture ends
LOW_TOP = 0.15              # how high it is shown, for nobody measured that
LAYER = 0.3                 # a sight that passes at one height says nothing about what stands lower or higher in the same square
SIDES = ("ahead", "ahead to the right", "on the right", "behind me to the right", "behind me", "behind me to the left", "on the left", "ahead to the left")


class Near(object):
    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.RLock()
        self.clear()

    def clear(self):
        with self._lock:
            self.x = self.y = self.h = 0.0
            self._parts = {}                    # cell -> [least x, most x, least y, most y, whether it was measured well] of what stands in it
            self.low = {}                       # square of LOW_CELL -> [how often, height, when, x, y], see swept()
            self.ahead = []                     # what the floor camera sees: [x, y, radius, how often, when], see saw()
            self._levels = {}                   # cell -> {which LAYER: [how sure, height of its top]}
            self.stands, self.free = {}, {}     # cell -> [how sure, height of its top, when], cell -> when
            self.looked, self._viewed = {}, {}  # cell -> when a camera or the laser last looked there, and what stood there would have been noticed

    def _box(self):
        """His outline: (half the width, to the front, to the back)"""
        front, back, half = simulator.shape()
        return half, front, back

    def _at(self, r, f):
        c, s = math.cos(self.h), math.sin(self.h)
        return self.x + r * c + f * s, self.y - r * s + f * c

    def _from(self, x, y):
        c, s, dx, dy = math.cos(self.h), math.sin(self.h), x - self.x, y - self.y
        return dx * c - dy * s, dx * s + dy * c

    @staticmethod
    def _cell(x, y):
        return int(math.floor(x / CELL)), int(math.floor(y / CELL))

    def gap(self, r, f, box=None):
        """From his outline to a place, 0 inside of it."""
        half, front, back = box or self._box()
        return math.hypot(max(0.0, abs(r) - half), max(0.0, f - front, -back - f))

    def side(self, r, f, box=None):
        """Which of the SIDES a place is on. Straight ahead and behind is the lane that he would drive in."""
        half, front, back = box or self._box()
        if abs(r) <= half + 0.1:
            return 0 if f > (front - back) / 2 else 4
        if -back < f < front:
            return 2 if r > 0 else 6
        a = math.atan2(abs(r) - half, f - front if f >= front else f + back)
        n = 1 if a < 3 * math.pi / 8 else 2 if a < 5 * math.pi / 8 else 3
        return n if r > 0 else 8 - n

    # ------------------------------------------------------------- what comes in

    def moved(self, side, way, turn, middle=False):
        """He moved: given from where he stood, or with middle=True along the middle of the turn."""
        with self._lock:
            a = self.h + (turn / 2 if middle else 0.0)
            self.x += way * math.sin(a) + side * math.cos(a)
            self.y += way * math.cos(a) - side * math.sin(a)
            self.h += turn
            now = self._clock()
            half, front, back = self._box()
            # where he is standing nothing else stands
            n, m = max(1, int(half * 2 / CELL)), max(1, int((front + back) / CELL))
            for i in range(n + 1):
                for k in range(m + 1):
                    c = self._cell(*self._at(-half + 2 * half * i / n, -back + (front + back) * k / m))
                    self.free[c] = now
                    self._drop(c)
            self.ahead = [v for v in self.ahead if not self._under(v, half, front, back)]

    def _under(self, v, half, front, back):
        r, f = self._from(v[0], v[1])
        return abs(r) < half - 0.05 and 0.05 - back < f < front - 0.05

    def _drop(self, c):
        self.stands.pop(c, None)
        self._levels.pop(c, None)
        self._parts.pop(c, None)

    def _sum(self, c, now):
        """All layers of a square together."""
        some = self._levels[c].values()
        self.stands[c] = [min(6.0, sum(v[0] for v in some)), max(v[1] for v in some), now]

    def add(self, places, eye, tall=None, through=False):
        """places: [(right, forward, up, error of up)], eye: (forward, up, right) of the camera that measured them.
        through: it measures so well that the view of what stands there also tells that nothing stands before it."""
        with self._lock:
            now, top = self._clock(), (tall or simulator.size("height")) + HIGH_M
            here = self._at(eye[2] if len(eye) > 2 else 0.0, eye[0])
            floor, sights, box = [], [], self._box()
            for r, f, up, err in places:
                if not 0.05 < self.gap(r, f, box) <= REACH_M or up > top:
                    continue
                at = self._at(r, f)
                c = self._cell(*at)
                if up > LOW_M + 2 * err:
                    level = self._levels.setdefault(c, {}).setdefault(int(up / LAYER), [0.0, 0.0])
                    level[0], level[1] = min(6.0, level[0] + 1.0), max(level[1], up)
                    self._sum(c, now)
                    p, e = self._parts.get(c), max(EXACT_M, min(CELL / 2, err))
                    if p is None or through and not p[4]:
                        p = self._parts[c] = [at[0], at[0], at[1], at[1], through]
                    if through or not p[4]:             # the rough one has nothing to say where a better one has measured
                        p[:4] = min(p[0], at[0] - e), max(p[1], at[0] + e), min(p[2], at[1] - e), max(p[3], at[1] + e)
                    if through:
                        sights.append((at[0], at[1], up))
                elif abs(up) < LOW_M and err < 0.05:
                    floor.append(at)
                    self.free[c] = now
            if self.low:
                self._seen_through((here[0], here[1], eye[1]), [(x, y, 0.0) for x, y in floor])
            for q, z in self._passed(here, [(x, y, 0.0) for x, y in floor] + sights, eye[1], now):
                # the line of sight went through here above the floor: what was believed to stand in it is gone
                s = self.stands.get(q)
                if s and s[2] < now and z < s[1] - 0.15:
                    levels = self._levels[q]
                    for n in [n for n, v in sorted(levels.items(), reverse=True) if min(n * LAYER, v[1] - 0.22) <= z < ((n + 1) * LAYER if n + 1 in levels else v[1] - 0.15)]:
                        levels[n][0] -= 0.5
                        if levels[n][0] <= 0:       # gone, and with it what stood on it
                            while levels.pop(n, None):
                                n += 1
                    if levels:
                        self._sum(q, s[2])
                    else:
                        self._drop(q)

    def _passed(self, here, ends, high, now):
        """The lines of sight from here, high up, to these ends (x, y, up): [(square that one passes where something stands, how high it is there)]. What
        was measured now, or is lower than the line, isn't among it. Step by step in Python this took a busy TX1 half a second."""
        old = [(c, s[1] - 0.15) for c, s in self.stands.items() if s[2] < now]
        if not ends or not old:
            return []
        e, cells = np.array(ends, float), np.array([c for c, _ in old])
        low, size = cells.min(0), np.ptp(cells, axis=0) + 1
        top = np.full(size, -np.inf)
        top[cells[:, 0] - low[0], cells[:, 1] - low[1]] = [t for _, t in old]
        far = np.array([math.hypot(x - here[0], y - here[1]) for x, y, _ in ends])[:, None]
        n = np.arange(int(far.max() / (CELL / 2)) + 1)[None, :]
        k = 1 - n * CELL / 2 / np.maximum(far, 0.01)
        i = np.floor((here[0] + (e[:, :1] - here[0]) * k) / CELL).astype(int) - low[0]
        j = np.floor((here[1] + (e[:, 1:2] - here[1]) * k) / CELL).astype(int) - low[1]
        z = high * (1 - k) + e[:, 2:] * k
        ok = (n >= np.where(e[:, 2:] != 0, 3, 0)) & (n <= (far / (CELL / 2)).astype(int)) & (i >= 0) & (j >= 0) & (i < size[0]) & (j < size[1])
        ok &= z < top[np.where(ok, i, 0), np.where(ok, j, 0)]
        return list(zip(zip((i[ok] + low[0]).tolist(), (j[ok] + low[1]).tolist()), z[ok].tolist()))

    @staticmethod
    def _down(view):
        """How steeply (radians) the lowest part of its picture looks down that is good enough."""
        return math.radians(view["tilt"]) + math.atan(0.75 * math.tan(math.radians(view["fov"]) / 2)) * 0.9

    def blind(self, view):
        """How far (m) from his outline a camera begins to see the floor, None if it doesn't."""
        half, front, behind = self._box()
        down = self._down(view)
        return None if down < 0.05 else max(0.0, view["camera"] / math.tan(min(1.5, down)) + view["ahead"] - (behind if view["back"] else front))

    def viewed(self, view, far=3.0):
        """A camera that works looked at the floor: all of it that is in its picture, up to what stands there. Whether the floor was bare
        doesn't matter here. What is too close to him for a camera to see isn't among it."""
        with self._lock:
            now, back = self._clock(), bool(view["back"])
            was = self._viewed.get(back)
            if was and now - was[3] < FREE_S / 2 and math.hypot(self.x - was[0], self.y - was[1]) < 0.05 and abs(self.h - was[2]) < 0.05:
                return
            self._viewed[back] = self.x, self.y, self.h, now
            half, sign = math.radians(view["fov"]) / 2, -1 if back else 1
            down = self._down(view)
            if down < 0.05:
                return
            begin, yaw = view["camera"] / math.tan(min(1.5, down)), math.radians(view.get("yaw") or 0.0)
            n = int(half * 0.9 / 0.06)
            for i in range(-n, n + 1):
                a, d = yaw + i * 0.06, begin
                while d < far:
                    c = self._cell(*self._at(sign * ((view.get("side") or 0.0) + d * math.sin(a)), sign * (view["ahead"] + d * math.cos(a))))
                    if c in self.stands:
                        break
                    self.looked[c] = now
                    d += CELL / 2

    def _seen_through(self, a, ends):
        """Something looked from a to all these ends, places (x, y, up). What is remembered as low and would have been in the way has one less each,
        whatever the number of beams: one that just clears its top must not wipe it out while he passes that spot."""
        if not self.low or not len(ends):
            return
        cells = list(self.low)
        v = np.array([self.low[c][1:2] + self.low[c][3:5] for c in cells], float)
        to, d = np.array(ends, float) - np.array(a, float), v[:, 1:] - np.array(a[:2], float)
        far = np.maximum(np.hypot(to[:, 0], to[:, 1]), 0.01)
        along = (d[:, :1] * to[None, :, 0] + d[:, 1:] * to[None, :, 1]) / far
        across = np.abs(d[:, :1] * to[None, :, 1] - d[:, 1:] * to[None, :, 0]) / far
        hit = (across < LOW_CELL / 4) & (along > 0) & (along < far - 0.15) & (a[2] + to[None, :, 2] * along / far <= v[:, :1] + 0.005)
        for c in [c for c, h in zip(cells, hit.any(1)) if h]:
            self.low[c][0] -= 1
            if self.low[c][0] <= 0:
                del self.low[c]

    def saw(self, spots, bare, stands=False):
        """One picture of the floor camera, see floor_cam.py. spots: [(right, forward, radius)] where something stands on the floor, bare: [(right, forward)]
        of the floor in it where nothing does. stands: he hasn't been told to move since the picture before. Then what is no longer seen is gone, also
        at the edge of the picture. Else it may only have left the picture, and he is about to run into it."""
        with self._lock:
            now, left, new = self._clock(), list(self.ahead), []
            for r, f, q in spots:
                x, y = self._at(r, f)
                was = min(left, key=lambda v: math.hypot(v[0] - x, v[1] - y)) if left else None
                if was is not None and math.hypot(was[0] - x, was[1] - y) < SAME_LOOK_M:
                    left = [v for v in left if v is not was]
                    was[:] = (was[0] + x) / 2, (was[1] + y) / 2, q, min(5, was[3] + 1), now
                else:
                    new.append([x, y, q, 1, now])
            floor = [self._at(r, f) for r, f in bare]
            for v in left:
                if stands or any(math.hypot(v[0] - x, v[1] - y) < BARE_M for x, y in floor):
                    v[3] -= 1
            self.ahead = [v for v in self.ahead if v[3] > 0 and now - v[4] < KEEPS_S and math.hypot(v[0] - self.x, v[1] - self.y) < REACH_M] + new

    def seen_ahead(self, box=None):
        """[(right, forward, radius)] of what the floor camera saw, more than once."""
        with self._lock:
            box, now = box or self._box(), self._clock()
            out = [self._from(v[0], v[1]) + (v[2],) for v in self.ahead if v[3] >= 2 and now - v[4] < KEEPS_S]
        return [p for p in out if self.gap(p[0], p[1], box) > 0]

    def swept(self, eye, points, floor=()):
        """The beam of the laser scanner went from eye (right, forward, up) to these places (right, forward, up), and to these on the floor. Where it
        passes higher than BEAM_M it says too little about what stands on the floor.
        He carries it tipped, so on one side it finds low things some way off, and passes over them once he is close. Those he has to remember."""
        with self._lock:
            now = self._clock()
            if self.low:
                self._seen_through(self._at(eye[0], eye[1]) + (eye[2],), [self._at(r, f) + (up,) for r, f, up in list(points) + list(floor)])
            box, new = self._box(), {}
            for r, f, up in points:
                if up < eye[2] - 0.02 and 0.05 < self.gap(r, f, box) <= REACH_M:
                    x, y = self._at(r, f)
                    new.setdefault((int(x // LOW_CELL), int(y // LOW_CELL)), []).append((up, x, y))
            for c, hits in new.items() if np is not None else ():
                up, x, y = max(hits)
                was = self.low.get(c, (0, 0.0))
                self.low[c] = [min(4, was[0] + 1), max(was[1], up), now, x, y]
            for r, f, up in list(points[::2]) + list(floor[::4]):
                far = math.hypot(r - eye[0], f - eye[1])
                for i in range(1, int(min(far - 0.15, 3.0) / (CELL / 2))):
                    k = i * CELL / 2 / far
                    if eye[2] + (up - eye[2]) * k <= BEAM_M:
                        self.looked[self._cell(*self._at(eye[0] + (r - eye[0]) * k, eye[1] + (f - eye[1]) * k))] = now

    def knows(self, back=False, far=0.5):
        """Whether anything has looked at the floor right in front of him, or behind him, that he would drive onto next. A corner may be missing."""
        with self._lock:
            half, front, behind = self._box()
            sign, end = (-1, behind) if back else (1, front)
            now, d, missing = self._clock(), CELL / 2, 0
            while d < far:
                for r in (-half * 0.8, 0.0, half * 0.8):
                    c = self._cell(*self._at(r, sign * (end + d)))
                    if now - max(self.free.get(c, -1e9), self.looked.get(c, -1e9)) > FREE_S:
                        missing += 1
                d += CELL / 2
            return missing <= 2

    def _forget(self):
        now = self._clock()
        for what, keep, when in ((self.stands, STANDS_S, lambda v: v[2]), (self.free, FREE_S, lambda v: v), (self.looked, FREE_S, lambda v: v)):
            for c in [c for c, v in what.items() if now - when(v) > keep or math.hypot((c[0] + 0.5) * CELL - self.x, (c[1] + 0.5) * CELL - self.y) > REACH_M + 1.5]:
                del what[c]
                if what is self.stands:
                    self._levels.pop(c, None)
                    self._parts.pop(c, None)
        for c in [c for c, v in self.low.items() if now - v[2] > STANDS_S or math.hypot(v[3] - self.x, v[4] - self.y) > REACH_M + 1.5]:
            del self.low[c]

    # ------------------------------------------------------------- what he makes of it

    def _low_ones(self, box):
        """[(right, forward, top)] of what the laser scanner has hit low down, more than once."""
        out = [self._from(v[3], v[4]) + (v[1],) for v in self.low.values() if v[0] >= 2]
        return [p for p in out if self.gap(p[0], p[1], box) > 0]

    def _believed(self, c):
        """One or two points alone are not believed: edges in front of each other can look like one."""
        i, k = c
        return self.stands[c][0] + sum(self.stands[n][0] for n in ((i + a, k + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b) if n in self.stands) >= 3

    def spots(self):
        """[(right, forward, radius, whether it was measured well)]: round spots that cover what was measured to stand there. For finding a way,
        where a whole square for one point would close every narrow passage. Not well: from pictures alone, see drive_to.sharper()."""
        with self._lock:
            self._forget()
            out, box = [], self._box()
            for c in self.stands:
                if self._believed(c):
                    i, k = c
                    x0, x1, y0, y1, well = self._parts.get(c) or (i * CELL, (i + 1) * CELL, k * CELL, (k + 1) * CELL, False)
                    wide, long_ = x1 - x0, y1 - y0
                    radius, rest = min(wide, long_) / 2, abs(wide - long_)
                    n = int(math.ceil(rest / CELL * 2 - 0.01))          # one beside the other along the longer side, 10 cm apart at most
                    for m in range(n + 1):
                        off = rest * (m / float(n) - 0.5) if n else 0.0
                        r, f = self._from((x0 + x1) / 2 + (off if wide > long_ else 0.0), (y0 + y1) / 2 + (0.0 if wide > long_ else off))
                        if self.gap(r, f, box) > 0:
                            out.append((r, f, radius, well))
            return out + [(r, f, EXACT_M, True) for r, f, _ in self._low_ones(box)] + [p + (True,) for p in self.seen_ahead(box)]

    def things(self, laser=()):
        """[(right, forward, top or None)] of what stands there."""
        with self._lock:
            self._forget()
            out, box = [], self._box()
            for (i, k), v in self.stands.items():
                if self._believed((i, k)):
                    r, f = self._from((i + 0.5) * CELL, (k + 0.5) * CELL)
                    if self.gap(r, f, box) > 0:          # else it is himself, or what is attached to him
                        out.append((r, f, v[1]))
            return out + self._low_ones(box) + [(r, f, LOW_TOP) for r, f, _ in self.seen_ahead(box)] + [(r, f, None) for r, f in laser if 0.05 < self.gap(r, f, box) <= REACH_M]

    def around(self, laser=()):
        """For each of the eight SIDES: {"side", "state": "thing" | "free" | "unknown", "gap", "right", "forward"}.
        gap is from his outline: to the thing, or how far the floor is known to be free."""
        with self._lock:
            things, free, x, y, h = self.things(laser), set(self.free), self.x, self.y, self.h
        # Without the lock, and each part of the floor only once: the page asks twice a second, and he has to notice his moves meanwhile
        box = half, front, back = self._box()
        hits, rings = [[] for _ in SIDES], [{} for _ in SIDES]
        for r, f, top in things:
            hits[self.side(r, f, box)].append((max(0.0, self.gap(r, f, box) - (CELL / 2 if top is not None else 0)), r, f))
        cells, (ci, ck), c, s = int((REACH_M + 1.2) / CELL), self._cell(x, y), math.cos(h), math.sin(h)
        for i in range(ci - cells, ci + cells + 1):
            dx = (i + 0.5) * CELL - x
            for k in range(ck - cells, ck + cells + 1):
                dy = (k + 0.5) * CELL - y
                r, f = dx * c - dy * s, dx * s + dy * c
                a, b = abs(r) - half, f - front if f > front else -back - f
                g = math.hypot(a if a > 0 else 0.0, b if b > 0 else 0.0)
                if 0 < g < REACH_M:
                    ring = rings[self.side(r, f, box)].setdefault(int(g / 0.4), [0, 0])
                    ring[0] += 1
                    ring[1] += (i, k) in free
        out = []
        for side, hit, ring in zip(SIDES, hits, rings):
            far = 0
            while far in ring and ring[far][1] >= 0.35 * ring[far][0]:
                far += 1
            if hit:
                g, r, f = min(hit)
                out.append({"side": side, "state": "thing", "gap": round(g, 2), "right": round(r, 2), "forward": round(f, 2)})
            else:
                out.append({"side": side, "state": "free" if far else "unknown", "gap": round(far * 0.4, 2) if far else None})
        return out

    def picture(self):
        """For the page: free floor [[right, forward]] and standing things [[right, forward, top]]."""
        with self._lock:
            stands = [[round(r, 2), round(f, 2), round(top, 2)] for r, f, top in self.things()]
            free, box = [], self._box()
            for c in self.free:
                r, f = self._from((c[0] + 0.5) * CELL, (c[1] + 0.5) * CELL)
                if c not in self.stands and self.gap(r, f, box) <= REACH_M:
                    free.append([round(r, 2), round(f, 2)])
            return {"stands": stands, "free": free, "turn": round(self.h % (2 * math.pi), 3), "cell": CELL}
