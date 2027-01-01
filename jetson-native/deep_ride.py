#!/usr/bin/env python3
"""How he moves by what the RealSense measures: each picture of distances is laid over an earlier one (stitch.by_shape).

A witness of its own. The laser scanner is fooled by what goes along with him, and the floor camera sees nothing to go by on bare concrete, or only
himself: then both say that he stands. This one needs neither details nor light, only something that stands in front of him. Along a bare wall it
can't tell how far he went, and says so. Python 3.6, OpenCV 4.1.1. Test: test_deep_ride.py"""
import collections
import math
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

import apart
import stitch
from motion import add

EVERY_S = 0.25                  # so often it looks while he moves. More would cost the TX1 too much
STALE_S = 1.2
LOOK_S = 2.5                    # working on one picture for longer than this: then the others tell
KEY_M, KEY_H = 0.3, 0.25        # moved so far from the picture that he compares with: he takes a new one
WEAK_M = 0.06                   # how far ahead he went is known no better than this: then it isn't known
CHANGED = 0.006                 # of the distance: so much must change for a new look when nobody told him to move
SHARE = 0.03                    # how exact it is: of the way


_shapes = []


def _st():
    if not _shapes:
        _shapes.append(stitch.Stitch(folder="/nonexistent"))    # only for what it knows about shapes
    return _shapes[0]


def view(raw, lens, mount):
    """The picture of distances as something that by_shape() can lay over another one, or None."""
    import depth
    v = stitch.View()
    v.back, v.cam, v.size, v.at = False, dict(mount, known=True, own=stitch.UP), (360, 480), np.zeros((0, 2), np.float32)
    q = depth.points(raw, lens, depth.PHOTO_M, depth.fine(raw.shape[1])).dot(depth.axes(mount)) + np.array(depth.eye(mount))
    _st().measured(v, q)
    return v if v.far is not None else None


def laid(key, v, rel, felt):
    """How v lies from the key: (pose, information, "depth") or None. felt: whether the motion sensor told how far he turned."""
    return _st().by_shape(key, v, rel, 0.12, 0.02 if felt else 0.08) or _st().by_shape(key, v, rel, 0.3, 0.04 if felt else 0.15)


class DeepRider(object):
    """source() -> (picture, lens, how the camera sits, when), or None. gyro: gyro.Gyro. moving(): whether he is told to go somewhere."""

    def __init__(self, source, gyro=None, moving=lambda: False, clock=time.monotonic):
        self.source, self.gyro, self.moving, self._clock = source, gyro, moving, clock
        self.apart, self._number = None, 0                      # apart.Apart: works it out where nothing holds it up
        self._lock, self._stop = threading.RLock(), threading.Event()
        self._key, self._key_pose, self._thumb, self._sits = None, (0.0, 0.0, 0.0), None, None
        self.pose, self.at, self.speed, self.way = (0.0, 0.0, 0.0), -99.0, (0.0, 0.0, 0.0), False
        self._log = collections.deque(maxlen=60)                # (when, pose, whether the way until then is known)
        self._since = None                                      # from when on the next take() counts
        self.path = [0.0, 0.0]                                  # metres and radians in all, for comparing
        self.breaks, self.looks, self.ms = 0, 0, 0.0
        self.why = collections.Counter()                        # how each look came out while he was told to go
        self._look = None                                       # since when it works on a picture. That takes the TX1 half a second and more

    def start(self):
        t = threading.Thread(target=self._run, name="deep ride")
        t.daemon = True
        t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        while not self._stop.wait(0.04):
            try:
                if self.step():
                    self._stop.wait(min(0.4, 2.0 * self.ms / 1000.0))       # at most a third of a core
            except Exception as e:
                print("[deep ride] %r" % e)
                self._lose()
                self._stop.wait(5)

    def _lose(self):
        with self._lock:
            self._key, self._thumb, self._since, self.speed = None, None, None, (0.0, 0.0, 0.0)
            self._log.clear()
            self.breaks += 1

    def _view(self, raw, lens, mount):
        """The picture, or its number where the other program has it. None if it is no use."""
        if self.apart is not None:
            try:
                self._number += 1
                return self._number if self.apart.ask("look", self._number, raw, lens, mount) else None
            except apart.Gone:
                pass
        return view(raw, lens, mount)

    def _laid(self, v, rel, felt):
        """As laid(), or "gone": the two aren't in the same place, so there is nothing to compare."""
        if isinstance(v, int) != isinstance(self._key, int):
            return "gone"
        if not isinstance(v, int):
            return laid(self._key, v, rel, felt)
        try:
            return self.apart.ask("compare", self._key, v, rel, felt)
        except apart.Gone:
            return "gone"

    @staticmethod
    def _small(raw):
        """What it measures on average in each part of the picture, for each single point is rough. 0 where a part of it is unknown."""
        h, w = raw.shape[0] // 24 * 24, raw.shape[1] // 24 * 24
        a = raw[:h:3, :w:3].astype(np.float32).reshape(h // 24, 8, w // 24, 8)
        return np.where((a > 0).sum((1, 3)) >= 32, a.sum((1, 3)) / np.maximum((a > 0).sum((1, 3)), 1), 0.0)

    def step(self):
        """True if it had to look closely."""
        got = self.source()
        now = self._clock()
        if got is None:
            if self._key is not None and now - self.at > STALE_S:
                self._lose()
            return False
        raw, lens, mount, at = got
        if at - self.at < EVERY_S:
            return False
        sits = tuple(round(float(mount.get(k) or 0.0), 1 if k in ("tilt", "lean") else 2) for k in ("camera", "tilt", "lean", "yaw", "ahead", "side"))
        if self._sits is None or self._key is None or max(abs(a - b) for a, b in zip(sits, self._sits)) > 0.3:
            if self._key is not None:
                self._lose()
            self._sits = sits
        thumb = self._small(raw)
        if self._key is not None and not self.moving() and abs(self.gyro.rate if self.gyro is not None and self.gyro.live() else 0.0) < 0.01 and max(abs(v) for v in self.speed) < 0.02:
            both = (thumb > 0) & (self._thumb > 0)
            if both.sum() > 40 and np.median(np.abs(thumb - self._thumb)[both] / self._thumb[both]) < CHANGED:
                self._note(at, self.pose, True)                 # nothing has changed: he stands
                return False
        with self._lock:
            self._look = now
        try:
            return self._compare(raw, lens, mount, at, thumb)
        finally:
            with self._lock:
                self._look = None

    def _compare(self, raw, lens, mount, at, thumb):
        begun = time.monotonic()
        v = self._view(raw, lens, mount)
        if v is None:
            self._came("sees nothing")
            self._lose()
            return True
        if self._key is None:
            with self._lock:
                self._key, self._key_pose, self._thumb = v, self.pose, thumb
                self._note(at, self.pose, True)
            return True
        dt = at - self.at
        felt = self.gyro.turned(self.at, at) if self.gyro is not None else None
        k = min(dt, 0.6)
        guess = add(self.pose, (self.speed[0] * k, self.speed[1] * k, felt if felt is not None else self.speed[2] * k))
        rel = stitch.sub(self._key_pose, guess)
        res = self._laid(v, rel, felt is not None)
        if res == "gone":
            self._lose()
            return True
        self.looks += 1
        self.ms += 0.2 * ((time.monotonic() - begun) * 1000 - self.ms)
        sure = False
        if res is not None:
            res, sure = self._on_wheels(stitch.sub(self._key_pose, self.pose), res)
        pose = add(self._key_pose, res) if res else None
        went = stitch.sub(self.pose, pose) if res else None
        self._came("nothing fits, %s" % ("turn felt" if felt is not None else "turn unknown") if res is None else "leap" if math.hypot(went[0], went[1]) > 0.1 + 1.8 * dt else "follows" if sure else "way unknown")
        if res is None or math.hypot(went[0], went[1]) > 0.1 + 1.8 * dt:
            self._lose()
            return True
        pose = pose[0], pose[1], self.pose[2] + went[2]
        with self._lock:
            quiet = math.hypot(went[0], went[1]) < 0.012 and abs(went[2]) < 0.006
            self.speed = (0.0, 0.0, 0.0) if quiet else tuple(q / dt for q in went)
            self.path = [self.path[0] + (0.0 if quiet or not sure else math.hypot(went[0], went[1])), self.path[1] + (0.0 if quiet else abs(went[2]))]
            # Standing, he doesn't tremble about: his place stays until it is clearly another one
            self._note(at, self.pose if quiet and not self.moving() else pose, sure)
            d = stitch.sub(self._key_pose, pose)
            if math.hypot(d[0], d[1]) > KEY_M or abs(d[2]) > KEY_H:
                self._key, self._key_pose, self._thumb = v, pose, thumb
        return True

    def _came(self, how):
        if self.moving():
            self.why[how] += 1

    @staticmethod
    def _on_wheels(last, res):
        """(pose, whether it is known how far ahead or back he went). He drives on wheels, so he goes to no side. A wall ahead tells how far he went, but
        not whether he slid along it: his wheels do."""
        p, info = np.array(res[0]), np.array(res[1])
        h = (last[2] + p[2]) / 2.0
        ahead, side = np.array((math.sin(h), math.cos(h))), np.array((math.cos(h), -math.sin(h)))
        way = p[:2] - np.array(last[:2])
        hold = np.zeros((3, 3))
        slip = 0.004 + 0.05 * abs(way.dot(ahead)) + 0.03 * abs(p[2] - last[2])
        hold[:2, :2] = np.outer(side, side) / slip ** 2
        there = np.array((last[0], last[1], p[2])) + np.append(ahead * way.dot(ahead), 0.0)       # as far as he went, and straight
        now = p + np.linalg.solve(info + hold, hold.dot(there - p))
        far = math.sqrt(max(0.0, ahead.dot(np.linalg.inv(info + hold + np.diag([0.0, 0.0, 0.03 ** -2]))[:2, :2]).dot(ahead)))
        return (float(now[0]), float(now[1]), float(now[2])), far < WEAK_M

    def _note(self, at, pose, sure):
        with self._lock:
            self.pose, self.at, self.way = pose, at, sure
            self._log.append((at, pose, sure))

    # ------------------------------------------------------------- for awareness.by_all()

    def live(self):
        with self._lock:
            return self._key is not None and (self._clock() - self.at < STALE_S + self.ms / 1000.0 or self._looks())

    def _looks(self):
        """Whether the answer about a newer picture is on its way. Whoever doesn't wait for it counts that time without it, and it would come too late every time."""
        return self._look is not None and self._clock() - self._look < LOOK_S

    def waiting(self):
        """Nothing new since what was told last, but soon."""
        with self._lock:
            return self.live() and self._since is not None and self.at <= self._since + 1e-6 and (self._looks() or self._clock() - self.at < 2.5 * EVERY_S + 1.5 * self.ms / 1000.0)

    def mark(self, at):
        """Others have told how he moved until then."""
        with self._lock:
            self._since = at

    def take(self):
        """(right, forward, turn, whether the way is known) since the last take() or mark(), or None while there is nothing new or it was interrupted."""
        with self._lock:
            since = self._since
            if not self.live():
                self._since = None
                return None
            if since is None:
                self._since = self.at
                return None
            if self.at <= since:
                return None
            was = self._where(since)
            self._since = self.at
            if was is None:
                return None
            sure = all(s for t, _, s in self._log if t > since)
            return stitch.sub(was, self.pose)[:2] + (self.pose[2] - was[2], sure)

    def rel(self, at):
        """How he stood at that time, from his place at the last take() or mark(), or None."""
        with self._lock:
            begun = self._where(self._since) if self.live() and self._since is not None else None
            if begun is None or at > self.at + STALE_S or at < self._log[0][0] - 0.05:
                return None
            k = max(0.0, at - self.at)
            return stitch.sub(begun, add(self._where(min(at, self.at)), tuple(v * k for v in self.speed)))

    def _where(self, at):
        log = list(self._log)
        if not log or at < log[0][0] - 0.05:
            return None
        for (t0, p, _), (t1, q, _) in zip(log[-2::-1], log[:0:-1]):
            if t0 <= at <= t1:
                k, d = (at - t0) / max(t1 - t0, 1e-6), stitch.sub(p, q)
                return add(p, (d[0] * k, d[1] * k, (q[2] - p[2]) * k))
        return log[0][1]

    def count(self):
        """As scans.Rider.count()."""
        with self._lock:
            return (self.at, self.pose, self.way, self.breaks) if self.live() else None

    def state(self):
        return {"live": self.live(), "breaks": self.breaks, "looks": self.looks, "why": dict(self.why), "ms": int(self.ms), "path": [round(v, 2) for v in self.path]}
