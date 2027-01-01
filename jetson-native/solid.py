#!/usr/bin/env python3
"""What stands on his whole map, by measuring only: what the laser scanner hit and what his cameras measured when each photo was taken.

near.py knows what is close to him now, and forgets it after some minutes. This is for all of the map, and for as long as the photos are kept.
It is worked out anew when photos come or the map is put right, so it always lies where the photos lie. No names, no API, no trained model.

What stands somewhere can go again. A place counts as empty when later scans went through it more often than any hit it. A scan tells that only
for the height of its beam, so a low box under the beam stays until his cameras see the floor there. And where he stood himself, nothing stood:
what was measured there before, or from that very spot, was himself, was placed wrong, or is gone.
Python 3.6 compatible. Metres, on his map. Test: test_solid.py
"""
import math
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

import lidar
import apart
import near
import simulator
import stitch

CELL = 0.1
LEAST_M = 0.02              # radius of a single measured point, for planner.py: that is how exact the laser scanner and his place are
FAR_M = 6.0                 # a hit farther away than this is too rough
SEEN_M = 3.5                # and what the cameras measured from farther than this
LOW_M = 0.15                # lower than this and it may be the floor, measured a little wrong
FEW = 3                     # points of the cameras close together, before they are believed
ALONE_M = 2.0               # what only one photo's points tell counts up to here
AGAIN_S = 3.0
LOOKS, LOOK_M = 3, 4.0      # so many later photos from this near, and what one sensor measured only once before them is not believed
# The beam goes under or through these while he would not. But they have legs, and among many looks one of those would have been hit
HOLLOW = ("table", "desk", "chair", "bench", "stool", "shelf", "rack", "ladder", "cycle", "bike", "cart", "trailer", "tripod")
MANY = 4


def heights(p, s):
    """How high above the floor the scanner measured places (right, forward) from his axle."""
    (rx, ry, rz), (_, fy, fz) = lidar.axes(s)
    u = (p[:, 0] - s["right"]) / rx
    return s["height"] + u * rz + (p[:, 1] - s["ahead"] - u * ry) / fy * fz


def spots(p, least=LEAST_M):
    """What was measured, as round spots that cover it: [(x, y, radius)]. For p, places (x, y), a row each.
    A whole square of CELL for it would make every door up to 20 cm narrower than it is. So of the places in one square there are two spots at
    most, at the ends of the line that they lie along, as thick as they are scattered across it. What lies between the two is less than CELL,
    and planner.MARGIN is more than a corner of his could get in there."""
    p = np.asarray(p, float).reshape(-1, 2)
    if not len(p):
        return np.zeros((0, 3))
    cells, which, n = np.unique(np.floor(p / CELL).astype(int), axis=0, return_inverse=True, return_counts=True)
    which = which.ravel()
    mean = np.column_stack([np.bincount(which, p[:, k]) / n for k in (0, 1)])
    q = p - mean[which]
    a, b, c = [np.bincount(which, v) for v in (q[:, 0] ** 2, q[:, 1] ** 2, q[:, 0] * q[:, 1])]
    turn = 0.5 * np.arctan2(2 * c, a - b)                   # along the line
    along = np.column_stack([np.cos(turn), np.sin(turn)])
    u, v = (q * along[which]).sum(1), q[:, 1] * along[which, 0] - q[:, 0] * along[which, 1]
    lo, hi, left, right = [np.zeros(len(cells)) for _ in range(4)]
    for out, x, how in ((lo, u, np.minimum), (hi, u, np.maximum), (left, v, np.minimum), (right, v, np.maximum)):
        how.at(out, which, x)
    r = np.maximum(least, (right - left) / 2 + least / 2)
    middle = mean + np.column_stack([-along[:, 1], along[:, 0]]) * ((left + right) / 2)[:, None]
    two = hi - lo > least
    ends = [middle + along * np.where(two, e, (lo + hi) / 2)[:, None] for e in (lo, hi)]
    r = np.where(two, r, np.maximum(r, (hi - lo) / 2 + least / 2))
    return np.concatenate([np.column_stack([ends[0], r]), np.column_stack([ends[1], r])[two]])


class Seen(object):
    """What is asked of a photo here, to be sent to the other program."""
    __slots__ = ("n", "pose", "back", "cam", "scan", "stood", "cloud")

    def __init__(self, v):
        for k in self.__slots__:
            setattr(self, k, getattr(v, k, None))


RESULT = "cells", "_spots", "_well", "cubes", "_floor"
_last = []              # in the other program: [its number, Solid]


def apart_make(number, views, body, things):
    """In the other program, see apart.py: (all of RESULT, what is left of these things)."""
    s = Solid()
    s.body = body
    s._make(views)
    _last[:] = [number, s]
    return dict((k, getattr(s, k)) for k in RESULT), [s._rest(t) for t in things]


def apart_rest(number, things):
    if not _last or _last[0] != number:
        return "gone"
    return [_last[1]._rest(t) for t in things]


class Solid(object):
    """Whoever asks what is there gets what was worked out last, at once, also while it is worked out anew. On the robot that took many seconds beside his
    other threads, and everybody waited for it, also the look around that he drives by."""

    def __init__(self, sits=None):
        self._sits = sits or (lambda: lidar.SCANNER.set if lidar.SCANNER is not None else lidar.DEFAULTS)
        self._lock, self._making = threading.Lock(), threading.Lock()
        self.apart = None               # apart.Apart: does it in a program of its own
        self.body, self._number, self._views, self.took = None, 0, None, 0.0
        self.clear()

    def clear(self):
        self._map, self._key, self._at = None, None, -99.0
        self.cells = np.zeros((0, 3)) if np is not None else []     # x, y and how high it is at least
        self._spots = np.zeros((0, 3)) if np is not None else []    # what was measured in those, see spots()
        self._well = 0                                              # so many of them, the first ones, by the laser scanner or a depth camera
        self.cubes = np.zeros((0, 3), int) if np is not None else []        # the same for looking at, see _stack()
        self._rays, self._floor = [], set()
        self._left = {}                                             # what is left of things whose place was guessed, see rest()
        self._views, self._number = None, self._number + 1          # not worked out here, so _rays is empty: from these photos
        # Never the same number twice, also after a restart: the page only asks for the cubes when it has changed. After "Start over" it was 1 again,
        # as before, and what stood on the old map stayed on the page
        self.version = getattr(self, "version", int(time.time())) + 1

    def _built(self):
        """What of him counts for it."""
        return {"sits": dict((k, v) for k, v in self._sits().items() if k != "on"), "height": simulator.size("height"), "shape": tuple(simulator.shape()),
                "mounts": (simulator.mount(), simulator.mount(True))}

    def update(self, st, now=None):
        """Work it out anew if the map has changed. Returns whether it has. If somebody else is at it already, nobody waits, unless there is nothing yet."""
        began = time.monotonic()
        now = began if now is None else now
        if st is None:
            with self._lock:
                if self._key is not None:
                    self.clear()
            return False
        if not self._making.acquire(self._map is not st.key):
            return False
        try:
            if now - self._at < AGAIN_S:
                return False
            body = self._built()
            with st.lock:
                views = list(st.views)
                map_, key = st.key, (repr(sorted((k, repr(v)) for k, v in body.items())),) + tuple((v.n, round(v.pose[0], 2), round(v.pose[1], 2), round(v.pose[2], 2), len(v.cloud)) for v in views)
            if key == self._key and map_ is self._map:
                self._at = now
                return False
            with self._lock:
                if map_ is not self._map:
                    self.clear()                # what stood on the other one doesn't stand here
                number, things = self._number, [t for t, _ in self._left.values()]
            off = st.unplaced()
            views = [Seen(v) for v in views if v.n not in off]
            fresh, left = Solid(self._sits), []
            fresh.body = body
            got, _views = None, None
            if self.apart is not None and len(views) > FEW:
                try:
                    got, left = self.apart.ask("solid", number + 1, views, body, things, most_s=30.0)
                    _views = views
                except apart.Gone:
                    pass
            if got is None:
                fresh._make(views)
                got, left = dict((k, getattr(fresh, k)) for k in RESULT), []
            with self._lock:
                self.took = time.monotonic() - began
                self._at = now + self.took
                if number != self._number:
                    return False                # emptied meanwhile
                for k, v in got.items():
                    setattr(self, k, v)
                self.body, self._rays, self._views, self._number = body, fresh._rays, _views, number + 1
                self._left = dict((self._which(t), (t, l)) for t, l in zip(things, left))
                self._map, self._key, self.version = map_, key, self.version + 1
            return True
        finally:
            self._making.release()

    @staticmethod
    def _which(t):
        return tuple([t["name"]] + [round(float(t.get(k) or 0.0), 3) for k in ("x", "y", "z", "w", "l", "h", "turn")])

    def _make(self, views):
        self.body = self.body or self._built()
        s, top = self.body["sits"], self.body["height"] + 0.15
        hits, seen, floor, self._rays, stood, bare = [], [], [], [], [], []
        for order, v in enumerate(views):
            sign = -1.0 if v.back else 1.0                  # a view of the back camera faces backward
            if v.scan is not None and len(v.scan.pts):
                p = v.scan.pts.astype(float)
                up = heights(p * sign, s)
                far = np.hypot(p[:, 0] - v.scan.eye[0], p[:, 1] - v.scan.eye[1])
                ok = (far < FAR_M) & (up > lidar.lowest(far, up, s["height"])) & (up < top)
                q = stitch.where(v.pose, p)
                hits.append(np.column_stack([q[ok], up[ok], np.full(int(ok.sum()), order)]))
                eye = stitch.where(v.pose, np.array([v.scan.eye]))[0]
                r, z = v.scan.polar(), s["height"]
                # How the beam climbs, by direction in his own frame
                (rx, ry, rz), (_, fy, fz) = lidar.axes(s)
                self._rays.append((eye, v.pose, r, sign, (z, rz, fz, rx, ry, fy), order, v.scan))
            if v.stood is not None and len(v.stood):
                q, z = stitch.where(v.pose, v.stood[:, :2] / 100.0), v.stood[:, 2] / 100.0
                for keep, ok in ((stood, z > 0), (bare, z == 0)):
                    keep.append(np.column_stack([q[ok], z[ok], np.full(int(ok.sum()), order)]))
            c = v.cloud
            if c is not None and len(c):
                c = c[(np.abs(c[:, 3:] - np.array(stitch.LASER)).max(1) > 2) & (np.hypot(c[:, 0], c[:, 1]) < SEEN_M)]
                q = stitch.where(v.pose, c[:, :2]) if len(c) else np.zeros((0, 2))
                tall = (c[:, 2] > LOW_M) & (c[:, 2] < top)
                seen.append(np.column_stack([q[tall], c[tall, 2], np.full(int(tall.sum()), order), np.hypot(c[tall, 0], c[tall, 1])]))
                floor.append(q[np.abs(c[:, 2]) < 0.06])
        under = self._under(views)
        for some in (hits, stood, seen):
            for i, p in enumerate(some):
                if len(p):
                    some[i] = p[[o > under.get(k, -1) for k, o in zip(map(tuple, np.floor(p[:, :2] / CELL).astype(int).tolist()), p[:, 3].tolist())]]
        out = {}
        floor = np.concatenate(floor) if floor else np.zeros((0, 2))
        ground = {}
        for k in map(tuple, np.floor(floor / CELL).astype(int)):
            ground[k] = ground.get(k, 0) + 1
        if stood:
            self._deep(np.concatenate(stood), np.concatenate(bare), out, ground)
        if hits:
            h = np.concatenate(hits)
            cells, which, n = np.unique(np.floor(h[:, :2] / CELL).astype(int), axis=0, return_inverse=True, return_counts=True)
            which = which.ravel()
            high, deep, last = np.zeros(len(cells)), np.full(len(cells), 9.0), np.zeros(len(cells))
            np.minimum.at(deep, which, h[:, 2])
            np.maximum.at(high, which, h[:, 2])
            np.maximum.at(last, which, h[:, 3])
            views_ = np.bincount(np.unique(np.column_stack([which, h[:, 3].astype(int)]), axis=0)[:, 0], minlength=len(cells))
            through = self._through((cells + 0.5) * CELL, deep - 0.12, high + 0.12, last)
            stay = through <= views_                        # seen through afterwards more often than it was hit: it is gone
            many = {}
            for k, m in zip(map(tuple, cells), n):
                many[k] = int(m)
            for k, z, ok in zip(map(tuple, cells), high, stay):
                if not ok or sum(many.get((k[0] + a, k[1] + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1)) < 2:
                    continue
                out[k] = max(out.get(k, 0.0), float(z))
        if seen:
            q = np.concatenate(seen)
            if len(q):
                cells, which, n = np.unique(np.floor(q[:, :2] / CELL).astype(int), axis=0, return_inverse=True, return_counts=True)
                which = which.ravel()
                high = np.zeros(len(cells))
                np.maximum.at(high, which, q[:, 2])
                many = dict(zip(map(tuple, cells), map(int, n)))
                close = np.full(len(cells), 99.0)
                np.minimum.at(close, which, q[:, 4])
                close, by = dict(zip(map(tuple, cells), close)), {}
                for i, o in set(zip(which.tolist(), q[:, 3].astype(int).tolist())):
                    by.setdefault(tuple(cells[i]), set()).add(o)
                through = self._through((cells + 0.5) * CELL, np.full(len(cells), LOW_M), high, np.full(len(cells), -1))
                for k, z, t in zip(map(tuple, cells), high, through):
                    around = sum(many.get((k[0] + a, k[1] + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1))
                    # From farther away one photo's points may all be wrong together: a second one has to say so, too
                    if close[k] > ALONE_M and len(set(o for a in (-1, 0, 1) for b in (-1, 0, 1) for o in by.get((k[0] + a, k[1] + b), ()))) < 2:
                        continue
                    if around >= FEW and t < 2 and sum(ground.get((k[0] + a, k[1] + b), 0) for a in (-1, 0, 1) for b in (-1, 0, 1)) < around:
                        out[k] = max(out.get(k, 0.0), float(z))
        self._vote(views, (hits, stood, seen), out)
        self._floor = set(k for k in ground if k not in out)
        self.cubes = self._stack(hits, stood, seen, out)
        some = []
        for which in (hits + stood, seen):
            p = np.concatenate([p[:, :2] for p in which] or [np.zeros((0, 2))])
            some.append(spots(p[[k in out for k in map(tuple, np.floor(p / CELL).astype(int).tolist())]] if len(p) else p))
        well, rough = some
        if len(well) and len(rough):            # what the pictures show so close to what was measured well is the same surface, measured worse
            rough = rough[(np.hypot(rough[:, None, 0] - well[None, :, 0], rough[:, None, 1] - well[None, :, 1]) - well[None, :, 2]).min(1) > near.SAME_M]
        self._spots, self._well = np.concatenate([well, rough]), len(well)
        self.cells = np.array([[(k[0] + 0.5) * CELL, (k[1] + 0.5) * CELL, z] for k, z in sorted(out.items())]).reshape(-1, 3)

    def _vote(self, views, sensors, out):
        """Takes out what a single sensor measured a single time, where he had the chance to measure it again. Another sensor at the same moment is
        a second vote, and so is the same one from another photo. What is new stays until he has looked there again: a photo of the other side of
        the room says nothing about it."""
        by, high = {}, {}
        for kind, some in enumerate(sensors):
            for p in some:
                if len(p):
                    for k in set(map(tuple, np.column_stack([np.floor(p[:, :2] / CELL), p[:, 3]]).astype(int).tolist())):
                        by.setdefault(k[:2], set()).add((kind, k[2]))
                    if kind == 0:
                        high.update(zip(map(tuple, np.floor(p[:, :2] / CELL).astype(int).tolist()), p[:, 2].tolist()))
        for k in list(out):
            said = set(o for a in (-1, 0, 1) for b in (-1, 0, 1) for o in by.get((k[0] + a, k[1] + b), ()))
            if len(said) == 1:
                (kind, order), = said
                p = np.array([[(k[0] + 0.5) * CELL, (k[1] + 0.5) * CELL]])
                if (self._passed(p, high.get(k, 0.3), order) if kind == 0 else sum(self._looks(v, p[0], kind) for v in views[order + 1:])) >= LOOKS:
                    del out[k]

    def _looks(self, v, p, kind):
        """Whether the camera of this photo looked at a place, by the same sensor as before (1: the depth camera)."""
        x, y = p[0] - v.pose[0], p[1] - v.pose[1]
        if kind == 1 and v.stood is None or not 1.0 < math.hypot(x, y) < LOOK_M:
            return False                                    # right in front of him he looks over it
        cam = v.cam or self.body["mounts"][bool(v.back)]
        off = math.atan2(x, y) - v.pose[2] - math.radians(cam.get("yaw") or 0.0)
        return abs((off + math.pi) % (2 * math.pi) - math.pi) < 0.4 * math.radians(cam["fov"])

    def _passed(self, p, high, after):
        """How many later scans reached as far as this place, at about this height."""
        n = 0
        for eye, pose, r, sign, (z, rz, fz, rx, ry, fy), order, scan in self._rays:
            if order <= after:
                continue
            q = stitch.where(stitch.sub(pose, (0.0, 0.0, 0.0)), p)
            b, d = scan.bins(q)
            u = (q[0, 0] - scan.eye[0]) * sign / rx
            up = z + u * rz + ((q[0, 1] - scan.eye[1]) * sign - u * ry) / fy * fz
            n += bool(d[0] < LOOK_M and (r[b[0]] == 0 or r[b[0]] > d[0] - 0.25) and abs(up - high) < 0.3)
        return n

    def _under(self, views):
        """Where he stood himself when photos were taken: {cell: the last of those photos}."""
        front, back, side = self.body["shape"]
        a, b = np.meshgrid(np.arange(-side - 0.03, side + 0.04, CELL / 3), np.arange(-back - 0.03, front + 0.04, CELL / 3))
        p, out = np.column_stack([a.ravel(), b.ravel()]), {}
        for order, v in enumerate(views):
            for k in set(map(tuple, np.floor(stitch.where(v.pose, -p if v.back else p) / CELL).astype(int).tolist())):
                out[k] = order
        return out

    @staticmethod
    def _stack(hits, stood, seen, out):
        """For looking at: [(i, j, k)] of the cubes, CELL wide, in which something was really measured, where out says that something stands. What
        was measured again and again falls into the same cube, so they grow together to walls and things."""
        if not out:
            return np.zeros((0, 3), int)
        q = np.concatenate([p[:, :3] for p in hits + stood + seen if len(p)] + [np.array([(k[0] + 0.5) * CELL, (k[1] + 0.5) * CELL, z]).reshape(1, 3) for k, z in out.items()])
        q = np.floor(np.column_stack([q[:, :2], np.maximum(q[:, 2] - 0.001, 0.0)]) / CELL).astype(int)
        cubes = np.unique(q, axis=0)
        return cubes[[(i, j) in out for i, j in cubes[:, :2].tolist()]]

    def _deep(self, h, bare, out, ground):
        """What a depth camera saw stand (x, y, top, which photo), and where it saw bare floor. One place is in one photo at most once or twice."""
        free = {}
        for k, o in set(zip(map(tuple, np.floor(bare[:, :2] / CELL).astype(int).tolist()), bare[:, 3].astype(int).tolist())):
            free.setdefault(k, []).append(o)
            ground[k] = ground.get(k, 0) + 2
        if not len(h):
            return
        cells, which = np.unique(np.floor(h[:, :2] / CELL).astype(int), axis=0, return_inverse=True)
        which, high, last, low = which.ravel(), np.zeros(len(cells)), np.zeros(len(cells)), np.full(len(cells), 9.0)
        np.maximum.at(high, which, h[:, 2])
        np.minimum.at(low, which, h[:, 2])                  # of the lowest that was seen there: a beam above that says nothing about it
        np.maximum.at(last, which, h[:, 3])
        looks = np.bincount(np.unique(np.column_stack([which, h[:, 3].astype(int)]), axis=0)[:, 0], minlength=len(cells))
        through = self._through((cells + 0.5) * CELL, np.full(len(cells), LOW_M), low, last)
        there = set(map(tuple, cells))
        for k, z, l, n, t in zip(map(tuple, cells), high, last, looks, through):
            gone = t + sum(o > l for o in free.get(k, ()))          # later photos that show nothing there
            if gone <= n and sum((k[0] + a, k[1] + b) in there for a in (-1, 0, 1) for b in (-1, 0, 1)) >= 2:
                out[k] = float(z)

    def _through(self, p, low, high, after):
        """How many scans taken later than after went through each place, with the beam between low and high."""
        out = np.zeros(len(p))
        for eye, pose, r, sign, (z, rz, fz, rx, ry, fy), order, scan in self._rays:
            back = stitch.sub(pose, (0.0, 0.0, 0.0))
            q = stitch.where(back, p)                       # from the place of that photo
            b, d = scan.bins(q)
            free = np.where(r[b] > 0, r[b], 0.0)
            for k in (-1, 1):                               # beside it, too: along a wall one beam goes far and the next one doesn't
                free = np.minimum(free, r[(b + k) % len(r)])
            u = (q[:, 0] - scan.eye[0]) * sign / rx
            up = z + u * rz + ((q[:, 1] - scan.eye[1]) * sign - u * ry) / fy * fz
            out += (free > d + 0.25) & (up > low) & (up < high) & (after < order)
        return out

    def free(self, p, low, high, looks=1):
        """For places [(x, y)]: whether it was measured that nothing between low and high above the floor stands there."""
        p = np.asarray(p, float).reshape(-1, 2)
        n = len(p)
        with self._lock:
            got = self._through(p, np.full(n, low), np.full(n, high), np.full(n, -1)) >= looks
            keys = np.floor(p / CELL).astype(int)
            if looks == 1:
                got |= np.array([sum((k[0] + a, k[1] + b) in self._floor for a in (-1, 0, 1) for b in (-1, 0, 1)) >= 2 for k in keys], bool).reshape(-1)
            if len(self.cells):
                got &= np.hypot(p[:, None, 0] - self.cells[None, :, 0], p[:, None, 1] - self.cells[None, :, 1]).min(1) > 0.1
        return got

    def things(self):
        """As things for planner.py."""
        with self._lock:
            some, well = self._spots.tolist(), self._well
        return [{"name": "something", "x": x, "y": y, "z": 0.0, "w": 2 * r, "l": 2 * r, "h": 1.0, "turn": 0.0, "dot": True, "well": i < well} for i, (x, y, r) in enumerate(some)]

    def picture(self):
        """For the page: x, y and height in centimetres, one after the other, and the cubes: which one along x, y and up."""
        with self._lock:
            return {"v": self.version, "cell": CELL, "at": [int(round(100 * float(q))) for c in self.cells for q in c], "cubes": self.cubes.ravel().tolist()}

    def rest_of(self, t):
        """A thing whose size and place are guessed: only those parts of it that nothing measured speaks against, as things for planner.py."""
        return self.rest([t])[0]

    def rest(self, things):
        """The same for several, a list for each. What was found out about one holds until the map changes."""
        with self._lock:
            number, views = self._number, self._views
            known = dict((k, l) for k, (_, l) in self._left.items())
        ask = [t for t in things if self._which(t) not in known]
        if ask:
            got = None
            if views is not None:
                try:
                    got = self.apart.ask("solid_rest", number, ask, most_s=10.0)
                except apart.Gone:
                    pass
                if got in (None, "gone"):               # that program is another one by now: do it here
                    fresh = Solid(self._sits)
                    fresh.body = self.body
                    fresh._make(views)
                    with self._lock:
                        if number == self._number:
                            self._rays, self._views = fresh._rays, None
                    got = [fresh._rest(t) for t in ask]
            else:
                got = [self._rest(t) for t in ask]
            with self._lock:
                if number == self._number:
                    if len(self._left) > 500:
                        self._left = {}
                    self._left.update((self._which(t), (t, l)) for t, l in zip(ask, got))
            known.update((self._which(t), l) for t, l in zip(ask, got))
        return [[dict(t, **dict((k, p[k]) for k in ("x", "y", "w", "l"))) for p in known[self._which(t)]] for t in things]

    def _rest(self, t, cell=0.2):
        n, m = max(1, int(math.ceil(t["w"] / cell))), max(1, int(math.ceil(t["l"] / cell)))
        a, b = np.meshgrid((np.arange(n) + 0.5) / n * t["w"] - t["w"] / 2, (np.arange(m) + 0.5) / m * t["l"] - t["l"] / 2)
        p = stitch.where((t["x"], t["y"], t.get("turn", 0.0)), np.column_stack([a.ravel(), b.ravel()]))
        z = t.get("z", 0.0)
        if any(k in t["name"] for k in HOLLOW):
            with self._lock:
                c = self.cells
            q = stitch.where(stitch.sub((t["x"], t["y"], t.get("turn", 0.0)), (0.0, 0.0, 0.0)), c[:, :2]) if len(c) else np.zeros((0, 2))
            there = ((np.abs(q[:, 0]) < t["w"] / 2 + 0.2) & (np.abs(q[:, 1]) < t["l"] / 2 + 0.2)).any()
            return [t] if there or self.free(p, z + 0.05, z + max(0.1, t["h"] - 0.05), MANY).mean() < 0.8 else []
        gone = self.free(p, z + 0.05, z + max(0.1, t["h"] - 0.05))
        if gone.mean() > 0.6:                               # most of it isn't there: then the rest was guessed wrong too
            return []
        return [dict(t, x=float(x), y=float(y), w=t["w"] / n, l=t["l"] / m) for (x, y), g in zip(p, gone) if not g]

    def fit(self, t, eye):
        """Where a thing really stands by what was measured close to where it was believed: (x, y, w, l, turn) or None. eye: from where it was seen."""
        with self._lock:
            c = self.cells
        if len(c) < 4:
            return None
        grow = 0.25 + min(0.5, t.get("err", 0.3))
        q = stitch.where(stitch.sub((t["x"], t["y"], t.get("turn", 0.0)), (0.0, 0.0, 0.0)), c[:, :2])
        near = (np.abs(q[:, 0]) < t["w"] / 2 + grow) & (np.abs(q[:, 1]) < t["l"] / 2 + grow)
        # What hangs together, with all that belongs to it: a wall goes on and on, and is not what was meant
        most, p = 1.5 * max(t["w"], t["l"]) + 0.4, c[:, :2]
        left, lumps = np.ones(len(p), bool), []
        for i in np.nonzero(near)[0]:
            if not left[i]:
                continue
            left[i], todo, lump = False, [i], [i]
            while todo:
                k = todo.pop()
                more = np.nonzero(left & (np.hypot(p[:, 0] - p[k, 0], p[:, 1] - p[k, 1]) < 0.25))[0]
                left[more] = False
                todo += list(more)
                lump += list(more)
            if len(lump) >= 4 and np.ptp(p[lump], 0).max() <= most:
                lumps.append((int(near[lump].sum()), lump))
        if not lumps:
            return None
        p = p[max(lumps, key=lambda l: l[0])[1]]
        found = None
        for a in np.radians(np.arange(0, 90, 5)):           # the box on whose edges they lie best: only two of its sides were seen
            r, f = np.array((math.cos(a), -math.sin(a))), np.array((math.sin(a), math.cos(a)))
            u, v = p.dot(r), p.dot(f)
            w, l = np.ptp(u) + CELL, np.ptp(v) + CELL
            off = np.min([u - u.min(), u.max() - u, v - v.min(), v.max() - v], 0).mean()
            if found is None or off < found[0]:
                found = off, a, w, l, (u.max() + u.min()) / 2, (v.max() + v.min()) / 2, r, f
        _, a, w, l, u, v, r, f = found
        if max(w, l) > most:
            return None                                     # that is a wall, or two things
        at = u * r + v * f
        if w < l:                                           # its broad side is the one that he saw
            w, l, a, r, f = l, w, a + math.pi / 2, f, -r
        deep = min(t["l"], t["w"], 1.0)
        if l < deep:                                        # he sees its near side only: the rest is behind that
            away = 1.0 if (at - np.array(eye[:2])).dot(f) > 0 else -1.0
            at, l = at + f * away * (deep - l) / 2, deep
        return float(at[0]), float(at[1]), float(w), float(l), float(math.atan2(f[0], f[1]))
