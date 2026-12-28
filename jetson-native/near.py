"""What is close around him: where the floor was seen to be free, where something stands, and what he has not seen.

It needs no names and no trained model, so it works on anything with some pattern on it, indoors or out. It is
filled with places measured by the cameras while he drives (eyes.py), and by the laser scanner if there is one.
It keeps its own count of his position, because corrections of the big map must not shift what is next to him.
Only what was measured is claimed: a part nobody looked at is "not seen", never "free".
Python 3.6 compatible, no other packages needed. Metres; right and forward from the middle of the big wheels' axle.
"""
import math
import threading
import time

import simulator

CELL = 0.2
REACH_M = 4.0               # what is farther away is not kept
LOW_M, HIGH_M = 0.08, 0.15  # lower than the first is floor; he fits under what hangs this much above his cap
STANDS_S, FREE_S = 300.0, 600.0     # then it may have changed and he doesn't know any more
SIDES = ("ahead", "ahead to the right", "on the right", "behind me to the right", "behind me", "behind me to the left", "on the left", "ahead to the left")


class Near(object):
    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.RLock()
        self.clear()

    def clear(self):
        with self._lock:
            self.x = self.y = self.h = 0.0
            self.stands, self.free = {}, {}     # cell -> [how sure, height of its top, when], cell -> when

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
                    self.stands.pop(c, None)

    def add(self, places, eye, tall=None):
        """places: [(right, forward, up, error of up)], eye: (forward, up, right) of the camera that measured them."""
        with self._lock:
            now, top = self._clock(), (tall or simulator.size("height")) + HIGH_M
            here = self._at(eye[2] if len(eye) > 2 else 0.0, eye[0])
            floor, box = [], self._box()
            for r, f, up, err in places:
                if not 0.05 < self.gap(r, f, box) <= REACH_M or up > top:
                    continue
                at = self._at(r, f)
                c = self._cell(*at)
                if up > LOW_M + 2 * err:
                    old = self.stands.get(c) or [0.0, 0.0, 0.0]
                    self.stands[c] = [min(6.0, old[0] + 1.0), max(old[1], up), now]
                elif abs(up) < LOW_M and err < 0.05:
                    floor.append(at)
            for x, y in floor:
                c = self._cell(x, y)
                self.free[c] = now
                # the line of sight went through here above the floor: what was believed to stand in it is gone
                far = math.hypot(x - here[0], y - here[1])
                for i in range(int(far / (CELL / 2)) + 1):
                    k = 1 - i * CELL / 2 / max(far, 0.01)
                    q = self._cell(here[0] + (x - here[0]) * k, here[1] + (y - here[1]) * k)
                    s = self.stands.get(q)
                    if s and s[2] < now and eye[1] * (1 - k) < s[1] - 0.15:
                        s[0] -= 0.5
                        if s[0] <= 0:
                            del self.stands[q]

    def _forget(self):
        now = self._clock()
        for what, keep, when in ((self.stands, STANDS_S, lambda v: v[2]), (self.free, FREE_S, lambda v: v)):
            for c in [c for c, v in what.items() if now - when(v) > keep or math.hypot((c[0] + 0.5) * CELL - self.x, (c[1] + 0.5) * CELL - self.y) > REACH_M + 1.5]:
                del what[c]

    # ------------------------------------------------------------- what he makes of it

    def things(self, laser=()):
        """[(right, forward, top or None)] of what stands there. One or two points alone are not believed: edges in front of each other can look like one."""
        with self._lock:
            self._forget()
            out, box = [], self._box()
            for (i, k), v in self.stands.items():
                if v[0] + sum(self.stands[n][0] for n in ((i + a, k + b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b) if n in self.stands) >= 3:
                    r, f = self._from((i + 0.5) * CELL, (k + 0.5) * CELL)
                    if self.gap(r, f, box) > 0:          # else it is himself, or what is attached to him
                        out.append((r, f, v[1]))
            return out + [(r, f, None) for r, f in laser if 0.05 < self.gap(r, f, box) <= REACH_M]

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
