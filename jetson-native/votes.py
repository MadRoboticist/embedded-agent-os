#!/usr/bin/env python3
"""A point only counts when several sensors have hit it, or one of them several times: dust, sunlight, the edge of a thing before another one and parts of
himself give points in the air where nothing is.

twice(): of one turn of the scanner, the points that an earlier turn hit, too. That takes a tenth of a second, and is for all that he does by them.
Votes: for looking at, where something stands as far as his scanner told lately. A place has to be hit from several places he stood at, or by his cameras, too, and each beam
that passes through it takes a vote away. What is his own goes along with him, and never gets the votes. What stays on the map is in solid.py.
Python 3.6 compatible. Metres; right and forward from his axle, or on his map. Test: test_votes.py
"""
import math
import os
import threading
import zipfile

try:
    import numpy as np
except ImportError:
    np = None

import simulator

SAME_M, SAME_PART = 0.10, 0.03      # two turns hit the same thing when they are this close, and this part of how far away it is
MOST = 0.6                          # fewer than this were hit before: then it isn't noise. He moved otherwise than was believed
CELL = 0.1
SEEN, MAX = 3, 6                    # votes that it takes, and the most there are
MOVED_M, MOVED_H = 0.07, math.radians(4)        # from so far away it is another look
FAR_M = 6.0
OWN_M = 0.3                         # right beside him it is mostly his own arm, or somebody who has left
MAYBE_FLOOR = 0.04                  # so much height a metre away may come from a scanner that is tipped a little otherwise than believed
KEEP = 6000


def _to(pose, p):
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.column_stack([pose[0] + p[:, 0] * c + p[:, 1] * s, pose[1] - p[:, 0] * s + p[:, 1] * c])


def _from(pose, p):
    c, s, d = math.cos(pose[2]), math.sin(pose[2]), p - np.array(pose[:2])
    return np.column_stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c])


def twice(p, pose, before):
    """p: points (right, forward) of this turn, pose: how he stood then. before: [(points, pose)] of earlier turns. Which of p were hit before.
    All of them if there is nothing to compare with, or if too little fits: better a point too many than an obstacle too few."""
    yes = np.zeros(len(p), bool)
    if not len(p) or not any(len(q) for q, _ in before):
        return ~yes
    at, far = _to(pose, p), np.hypot(p[:, 0], p[:, 1])
    for q, stood in before:
        if len(q):
            q = _to(stood, q)
            near = SAME_M + far * (SAME_PART + min(0.5, abs(pose[2] - stood[2])))
            yes |= (np.hypot(at[:, None, 0] - q[None, :, 0], at[:, None, 1] - q[None, :, 1]) < near[:, None]).any(1)
    return yes if yes.mean() >= MOST else np.ones(len(p), bool)


class Votes(object):
    def __init__(self):
        self._lock, self.version = threading.Lock(), 0
        self.home = lambda: None                # the folder of the map, where they outlast a restart
        self._empty()

    def _empty(self):
        self._cells, self._votes, self._look = np.zeros((0, 3), int), np.zeros(0, int), np.zeros(0, int)
        self._key = self._pose = self._stood = self._how = None
        self._looks, self._shown = 0, np.zeros((0, 3), int)

    def clear(self):
        with self._lock:
            if self._key is not None or len(self._cells):
                self._empty()
                self.version += 1

    def feed(self, beams, sits, pose, key, odo=None, bare=(), also=()):
        """beams: (right, forward, up, whether it is a thing) of a whole turn, also those that end on the floor. sits: as in lidar.py. pose: on
        the map with this key. odo: his place by his own count, which no correction of the map moves. bare: floor (right, forward) that was seen bare.
        also: (right, forward, top) of what his cameras measured to stand there."""
        import lidar
        import solid
        b = np.asarray(beams, float).reshape(-1, 4)
        how = tuple(sits.get(k) for k in ("turn", "ahead", "right", "height", "flip", "tilt", "lean"))
        with self._lock:
            if key != self._key or self._leapt(pose, odo) or self._how not in (None, how):      # it sits otherwise than was thought: all of it was wrong
                other = key != self._key
                self._empty()
                self._key = key
                if other:
                    self._load()
            self._pose, self._how = (tuple(pose), tuple(odo) if odo is not None else None), how
            if not len(b):
                return
            if self._stood is None or math.hypot(pose[0] - self._stood[0], pose[1] - self._stood[1]) > MOVED_M or abs(self._turn(pose[2] - self._stood[2])) > MOVED_H:
                self._stood, self._looks = tuple(pose), self._looks + 1
            eye = np.array([sits["right"], sits["ahead"]])
            far = np.hypot(b[:, 0] - eye[0], b[:, 1] - eye[1])
            ok = (b[:, 3] > 0) & (far < FAR_M) & (b[:, 2] > lidar.FLOOR_M + MAYBE_FLOOR * far)
            hit = np.floor(np.column_stack([_to(pose, b[ok, :2]), b[ok, 2]]) / CELL).astype(int)
            self._count(set(map(tuple, hit.tolist())))
            if len(also):                               # another sensor says so, too
                q = np.asarray(also, float).reshape(-1, 3)
                at, tops = np.floor(_to(pose, q[:, :2]) / (2 * CELL)).astype(int).tolist(), q[:, 2].tolist()
                seen = {}
                for k, top in zip(map(tuple, at), tops):
                    seen[k] = max(seen.get(k, 0.0), top)
                now = set(map(tuple, hit.tolist()))
                for i, (x, y, z) in enumerate(self._cells.tolist()):
                    if (x, y, z) in now and z * CELL < seen.get((x // 2, y // 2), -1.0) + CELL:
                        self._votes[i] = max(self._votes[i], SEEN)
            # Which places the beams went through: at the height of the beam there, and with some room to what it hit
            mid = (self._cells + 0.5) * CELL
            at = _from(pose, mid[:, :2])
            bins = np.full(180, 99.0)                   # of two degrees: so none is empty only because the beams are a little uneven
            which = lambda x, y: np.floor(np.degrees(np.arctan2(x, y)) / 2).astype(int)
            np.minimum.at(bins, which(b[:, 0] - eye[0], b[:, 1] - eye[1]) % 180, far)
            bins[bins > 98.0] = 0.0                     # nothing came back from there, and that tells nothing
            a, r = which(at[:, 0] - eye[0], at[:, 1] - eye[1]), np.hypot(at[:, 0] - eye[0], at[:, 1] - eye[1])
            free = np.minimum(np.minimum(bins[(a - 1) % 180], bins[a % 180]), bins[(a + 1) % 180])
            through = (free > r + 0.25) & (np.abs(solid.heights(at, sits) - mid[:, 2]) < CELL)
            self._votes[through] -= 1
            if len(bare) and len(mid):
                floor = set(map(tuple, np.floor(_to(pose, np.asarray(bare, float)[:, :2]) / (2 * CELL)).astype(int).tolist()))
                low = np.array([z < 0.4 and (x // 2, y // 2) in floor for (x, y, _), z in zip(self._cells.tolist(), mid[:, 2].tolist())], bool)
                self._votes[low] -= 1
            front, back, half = simulator.shape()
            out = np.maximum(np.abs(at[:, 0]) - half, np.maximum(at[:, 1] - front, -back - at[:, 1]))
            stay = (self._votes > 0) & (out > OWN_M)
            if stay.sum() > KEEP:
                stay &= r <= np.sort(r[stay])[KEEP - 1]
            self._cells, self._votes, self._look = self._cells[stay], self._votes[stay], self._look[stay]
            shown = self._believed()
            if shown.shape != self._shown.shape or (shown != self._shown).any():
                self._shown = shown
                self.version += 1

    def save(self):
        """Into the folder of the map. What isn't there any more next time loses its votes soon, as the beams pass through it."""
        with self._lock:
            home, cells, votes, key = self.home(), self._cells, self._votes, self._key
        if key is None or not home or not os.path.isdir(home):
            return
        path = os.path.join(home, "cubes.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez(f, cells=cells, votes=votes, cell=CELL)
        os.replace(path + ".tmp", path)

    def _load(self):
        try:
            with np.load(os.path.join(self.home() or "", "cubes.npz"), allow_pickle=False) as z:
                cells, votes = z["cells"].astype(int).reshape(-1, 3), z["votes"].astype(int)
                if abs(float(z["cell"]) - CELL) > 1e-6 or len(cells) != len(votes):
                    return
        except (OSError, IOError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return
        self._cells, self._votes, self._look = cells, votes, np.full(len(votes), -1)

    @staticmethod
    def _turn(a):
        return (a + math.pi) % (2 * math.pi) - math.pi

    def _leapt(self, pose, odo):
        """The map was put right, or he turned out to be elsewhere on it: what he saw until then lies in the wrong place now."""
        if self._pose is None or odo is None or self._pose[1] is None:
            return False
        (x, y, h), was = self._pose
        a, b = math.hypot(pose[0] - x, pose[1] - y), math.hypot(odo[0] - was[0], odo[1] - was[1])
        return abs(a - b) > 0.3 or abs(self._turn(pose[2] - h - odo[2] + was[2])) > 0.15

    def _count(self, hit):
        new = []
        have = dict((tuple(c), i) for i, c in enumerate(self._cells.tolist()))
        for k in hit:
            i = have.get(k)
            if i is None:
                new.append(k)
            elif self._look[i] != self._looks:
                self._look[i], self._votes[i] = self._looks, min(MAX, self._votes[i] + 1)
        if new:
            self._cells = np.concatenate([self._cells, np.array(new, int)])
            self._votes = np.concatenate([self._votes, np.ones(len(new), int)])
            self._look = np.concatenate([self._look, np.full(len(new), self._looks)])

    def _believed(self):
        """Those with enough votes that have something beside them, too. A single cube in the air is nothing."""
        sure = self._cells[self._votes >= SEEN]
        some = set(map(tuple, self._cells[self._votes >= 2].tolist()))
        beside = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if a or b or c]
        keep = sorted(k for k in map(tuple, sure.tolist()) if any((k[0] + a, k[1] + b, k[2] + c) in some for a, b, c in beside))
        return np.array(keep, int).reshape(-1, 3)

    def picture(self):
        """For the page: which cube along x, y and up, one after the other."""
        with self._lock:
            return {"v": self.version, "cell": CELL, "cubes": self._shown.ravel().tolist()}
