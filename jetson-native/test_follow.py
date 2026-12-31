#!/usr/bin/env python3
"""follow.py: he drives after made-up people who walk, turn, stop, cross and vanish. His wheels, brake, eyes and the room are made up, the clock runs
fast. Who is who is told by the real people_track.py, what stands around him is kept by the real near.py. Run: python3 jetson-native/test_follow.py"""
import math
import multiprocessing
import os
import sys
import tempfile
import threading
import time
import types

os.environ.setdefault("AGENT_WEIGHTS_ROOT", tempfile.mkdtemp())
import numpy as np

import follow
import near
import people_track as pt
import planner
import simulator
import stitch

FOOT = follow.FOOT
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, detail if not ok else ""))
    sys.stdout.flush()


def clothes(*c):
    out = []
    for k in c:
        h = np.full(30, 0.002)
        h[k] = 1.0
        out.append(h / h.sum())
    return tuple(out)


RED, BLUE, GREEN = clothes(2, 20), clothes(8, 25), clothes(14, 28)


class Walker(object):
    """way: [(second, x, y)], straight between them; None in place of x: not there."""

    def __init__(self, way, dress=RED):
        self.way, self.dress = way, dress

    def at(self, t):
        for a, b in zip(self.way, self.way[1:]):
            if a[0] <= t < b[0]:
                if a[1] is None or b[1] is None:
                    return None if a[1] is None else a[1:]
                k = (t - a[0]) / float(b[0] - a[0])
                return a[1] + k * (b[1] - a[1]), a[2] + k * (b[2] - a[2])
        return self.way[-1][1:] if self.way[-1][1] is not None else None


class Room(object):
    """All that is made up. walls: [(x0, y0, x1, y1)], boxes that stand there."""

    def __init__(self, people, walls=(), seed=0, late=0.35, every=0.35, sense=0.0, floor=False, deep=True, frozen=False):
        self.t, self.people, self.walls, self.rnd = 0.0, people, walls, np.random.RandomState(seed)
        self.floor, self.deep, self.floor_at, self.frozen = floor, deep, 1000.0, frozen       # frozen: nothing measures how far he goes
        self.floor_cam = types.SimpleNamespace(on=lambda: self.floor, age=lambda: 1000.0 + self.t - self.floor_at, note="", nearest=None)
        self.sense, self.queue = sense, []              # so many seconds late is what the depth camera measured
        self.x = self.y = self.h = self.v = self.w = 0.0
        self.told, self.until, self.rest, self.pushed, self.late, self.every = (0, 0), 0.0, 9.0, 0.0, late, every
        self.token, self.ended, self.says, self.asked, self.stuck, self.blindfold = None, "", [], [], False, False
        clock = lambda: 1000.0 + self.t
        self.near = near.Near(clock)
        self._lock, self.taps, self.felt, self.moves = threading.RLock(), None, None, None
        self.m, self.stitch = {"pose": {"err": 0.0}}, None
        self.odo, self.laser = (0.0, 0.0, 0.0), self._laser
        self.steering = types.SimpleNamespace(way=0.0, turn=0.0, turned=lambda: self.steering.turn, gaps_now=lambda: False)
        self.pictures, self.rows, self.closest, self.touched, self.least = [], [], 99.0, False, 99.0
        self.f = pt.Follow(self._see, lambda text, q: self.asked.append((text, q)) or ["c", "m"], lambda *a: None, self.says.append, lambda n: None, clock=clock, asleep=lambda: False)
        self.c = follow.Chase(lambda: self, lambda: self, lambda: self.f, self.says.append, clock=clock)
        self.c._begin = lambda token: None                      # its threads are run by go()
        self.f.driver = self.c
        self.watch = types.SimpleNamespace(rolls=lambda: None if self.blindfold or self.frozen else abs(self.v) > 0.04, words=lambda: "", seen={}, sign=1)
        self.now = {"at": clock(), "odo": self.odo}
        if frozen:
            self.felt = types.SimpleNamespace(rolls=lambda: abs(self.v) + abs(self.w) > 0.04)

    # the wheelbase
    def why_blocked(self):
        return self.ended or None

    def begin_way(self, says):
        self.token = object()
        return {"ok": True, "token": self.token}

    def steer(self, token, forward, turn, dial=None, life=0.4):
        if token is not self.token or self.ended:
            return False
        self.told, self.until = (forward, turn), self.t + life
        return True

    def end_way(self, token):
        self.token, self.told = None, (0, 0)

    def why_ended(self, token):
        return self.ended

    # what he sees
    def standing(self):
        return [(p, p.at(self.t)) for p in self.people if p.at(self.t) is not None]

    def _hidden(self, a, b, but=None):
        """Whether a wall or somebody is between."""
        for k in np.linspace(0.05, 0.97, 40):
            x, y = a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k
            if any(w[0] < x < w[2] and w[1] < y < w[3] for w in self.walls) or any(p is not but and math.hypot(q[0] - x, q[1] - y) < 0.2 for p, q in self.standing()):
                return True
        return False

    def _see(self, now):
        me, out = (self.x, self.y, self.h), []
        for p, q in self.standing():
            r, f = stitch.sub(me, q + (0.0,))[:2]
            a = math.atan2(r, f)
            if f > 0.6 and math.hypot(r, f) < 7 and abs(a) < 0.58 and not self._hidden(me, q, p) and self.rnd.rand() > 0.05:
                e = 0.03 + 0.01 * f * f
                x = 320 + 460 * math.tan(a)
                out.append(pt.Look([x - 100 / f, 50, 200 / f, 250], (r + self.rnd.normal(0, 0.03), f + self.rnd.normal(0, e)), 0.06 + 0.02 * f * f, "depth camera", p.dress,
                                   pic=np.zeros((20, 10, 3), np.uint8)))
        self.pictures.append((self.t + self.late, out, self.odo))
        ready = [q for q in self.pictures if q[0] <= self.t]
        self.pictures = [q for q in self.pictures if q[0] > self.t]
        return (int(self.t * 100), np.zeros((36, 64, 3), np.uint8)) + ready[-1][1:] if ready else None

    def _places(self, wide, far):
        """What a sensor hits: [(right, forward)]"""
        me, out = (self.x, self.y, self.h), []
        some = [(q[0] - 0.18, q[1] - 0.18, q[0] + 0.18, q[1] + 0.18) for _, q in self.standing()] + list(self.walls)
        for a in np.arange(-wide, wide, 0.05):
            dx, dy, best = math.sin(self.h + a), math.cos(self.h + a), far
            for x0, y0, x1, y1 in some:
                with np.errstate(divide="ignore"):
                    tx = sorted(((x0 - me[0]) / (dx or 1e-9), (x1 - me[0]) / (dx or 1e-9)))
                    ty = sorted(((y0 - me[1]) / (dy or 1e-9), (y1 - me[1]) / (dy or 1e-9)))
                lo, hi = max(tx[0], ty[0]), min(tx[1], ty[1])
                if 0 < lo < hi:
                    best = min(best, lo)
            out.append((best * math.sin(a), best * math.cos(a), best < far))
        return out

    def _laser(self):
        return [(r, f) for r, f, hit in self._places(math.pi, 6.0) if hit and abs(math.atan2(r, f)) > 0.8]       # his own body hides what is ahead

    def _look_down(self):
        """The floor camera, for near.py: where something meets the floor, from 0.25 to 2.5 m ahead of his front, 0.3 s ago."""
        front, spots, bare = simulator.shape()[0], [], []
        for r, f, hit in self._places(0.5, 5.0):
            far = math.hypot(r, f)
            for k in np.arange(0.1, 1.0, 0.03):
                if front + 0.25 < f * k < front + 2.5 and k * far < far - 0.05:
                    bare.append((r * k, f * k))
            if hit and f < front + 2.5:
                spots.append((r, max(f, front + 0.19), 0.05))
        self.near.saw(spots, bare, abs(self.v) + abs(self.w) < 0.01)
        self.floor_at = 1000.0 + self.t

    def _measure(self):
        """The depth camera, for near.py."""
        if not self.deep:
            return
        self.queue.append((self.t + self.sense, self._places(0.55, 4.5), self.odo))
        while self.queue and self.queue[0][0] <= self.t:
            _, got, then = self.queue.pop(0)
            rel = stitch.sub(self.odo, then)
            got = [stitch.add(rel, (r, f, 0.0))[:2] + (hit,) for r, f, hit in got]
            self.near.add([(r, f, z, 0.02) for r, f, hit in got if hit for z in (0.4, 0.45, 0.9)], (0.1, 1.1), through=True)
            self.near.add([(r * k, f * k, 0.0, 0.01) for r, f, _ in got for k in np.arange(0.2, 0.95, 0.06)], (0.1, 1.1), through=True)

    # time goes on
    def _roll(self, dt):
        ahead, side = self.told if self.t < self.until else (0, 0)
        if not ahead and not side:
            self.pushed, self.rest = 0.0, self.rest + dt if abs(self.v) + abs(self.w) < 0.03 else 0.0
        elif self.rest > 0.5:
            self.pushed += dt / simulator.opens_s(100 * ahead, 100 * side, 0)
            if self.pushed > 1.0:
                self.rest = 0.0
            else:
                ahead = side = 0
        if self.stuck:
            ahead = side = 0
        k = min(1.0, dt / 0.25)
        self.v += (ahead * 0.2 * simulator.size("speed") * 0.92 - self.v) * k
        self.w += (side * 0.2 * math.radians(simulator.size("turn")) * 0.95 + 0.03 * self.v - self.w) * k
        self.x, self.y, self.h = stitch.add((self.x, self.y, self.h), (0.0, self.v * dt, self.w * dt))
        way = 0.0 if self.frozen else self.v * dt
        self.near.moved(0.0, way, self.w * dt)
        self.steering.way, self.steering.turn = self.steering.way + way, self.steering.turn + self.w * dt
        self.odo = stitch.add(self.odo, (0.0, way, self.w * dt))
        self.now = {"at": 1000 + self.t, "odo": self.odo}

    def gap(self, q):
        f, b, s = simulator.shape()
        r, a = stitch.sub((self.x, self.y, self.h), (q[0], q[1], 0.0))[:2]
        return math.hypot(max(0, abs(r) - s), max(0, a - f, -b - a))

    def go(self, seconds, each=None):
        end, rounds = self.t + seconds, int(round(self.t / 0.05))
        while self.t < end:
            rounds += 1
            self._roll(0.05)
            self.t = rounds * 0.05
            if rounds % int(self.every / 0.05) == 0:
                self.f.tick()
            if rounds % 8 == 0:
                self._measure()
            if self.floor and rounds % 10 == 0:
                self._look_down()
            if self.c.state and rounds % 6 == 0:
                self.c._look_once()
                self.says += self.c._say
                self.c._say = []
            if self.c.state and rounds % 2 == 0:
                why = self.c._step(self.c._token, self.watch)
                if why is not None:
                    self.c._thread, self.c._last = threading.current_thread(), None
                    self.c.stop(why)
                    self.f.end(why)
                    self.says.append(why)
            me = planner.corners(self.x, self.y, self.h, *simulator.shape())
            if any(planner.overlap(me, planner.corners((a + c) / 2.0, (b + d) / 2.0, 0, (d - b) / 2.0, (d - b) / 2.0, (c - a) / 2.0)) for a, b, c, d in self.walls):
                self.touched = True
            if abs(self.v) > 0.05:
                self.least = min([self.least] + [self.gap(q) - 0.18 for _, q in self.standing()])
            self.rows.append((self.t, self.x, self.y, self.h, self.v))
            if each:
                each(self)
        return self

    def start(self, words="follow me"):
        self.f.chat(words)
        while not self.f.open and self.t < 12:
            self.go(0.5)
        self.said = self.f.chat("yes")
        return self

    def far(self, k=0):
        q = self.people[k].at(self.t)
        return math.hypot(*stitch.sub((self.x, self.y, self.h), q + (0.0,))[:2]) - simulator.shape()[0]


def straight(seed):
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (27, 0, 7.2), (99, 0, 7.2)])], seed=seed).start()
    a.go(40)
    return a.far(), a.least, a.f.on, a.v, a.said, a.says


def corner(seed):
    """Down a hall 5 feet wide, and to the right"""
    walls = [(-1.0, -1.5, -0.8, 6.0), (0.8, -1.5, 1.0, 4.2), (-1.0, 6.0, 6.0, 6.2), (1.0, 4.0, 6.0, 4.2)]
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (21, 0, 5.1), (39, 3.6, 5.1), (99, 3.6, 5.1)])], walls, seed=seed).start()
    a.go(55)
    return a.far(), a.least, a.touched, a.f.on, a.says


def crossing(seed):
    """Somebody steps between them, somebody else walks past"""
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (30, 0, 7.0), (99, 0, 7.0)]), Walker([(0, None, 0), (14, None, 0), (14.05, -2.2, 3.4), (18, 2.2, 3.4), (18.05, None, 0), (99, None, 0)], BLUE)], seed=seed).start()
    a.go(45)
    return a.far(), a.least, a.f.on, a.f.track is not None and pt.differ(a.f.track.clothes, RED) < 0.2, a.says


def alone(seed):
    """The one he follows leaves, somebody else stays"""
    a = Room([Walker([(0, 0, 2.2), (9, 0, 2.6), (12, 4.5, 3.0), (12.05, None, 0), (99, None, 0)]), Walker([(0, None, 0), (10, None, 0), (10.05, 0.5, 5.5), (99, 0.5, 5.5)], BLUE)], seed=seed).start()
    a.go(5)
    x = [0.0]
    a.go(30, lambda r: x.append(math.hypot(r.x, r.y)))
    return max(x), a.h, a.says


def away(seed):
    """Suddenly gone, nobody there: how far he still rolls"""
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (17, 0, 5.5), (17.05, None, 0), (99, None, 0)])], seed=seed).start()
    a.go(17 - a.t)
    y, moving = a.y, a.v
    a.go(20)
    return a.y - y, moving, a.v


def steps_in(seed):
    """Somebody comes from the side and stays right in front of him, while all that he sees is 0.8 s late"""
    at = 17.5 + 0.3 * (seed % 6)
    a = Room([Walker([(0, 0, 2.2), (12, 0, 2.2), (30, 0, 6.5), (99, 0, 6.5)]), Walker([(0, None, 0), (at, None, 0), (at + 0.05, 1.5, 2.9), (at + 1.5, 0.1, 2.9), (99, 0.1, 2.9)], BLUE)], seed=seed, late=0.8, every=0.8, sense=0.8).start()
    a.go(at + 1.15 - a.t)
    y = a.y
    a.go(20)
    return a.y - y, a.least, a.v


def concrete(seed, frozen=False):
    """Bare concrete: neither the depth camera nor the picture's changes tell anything of what is ahead, only his floor camera. The floor shows feet, too"""
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (27, 0, 7.2), (99, 0, 7.2)])], seed=seed, floor=True, deep=False, frozen=frozen).start()
    a.go(40)
    b = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (25, 0, 7.0), (99, 0, 7.0)])], [(-0.5, 2.9, 0.5, 3.3)], seed=seed, floor=True, deep=False, frozen=frozen).start()
    b._hidden = lambda *k: False
    b.go(25)
    c = Room([Walker([(0, 0, 2.2), (12, 0, 2.2), (30, 0, 6.5), (99, 0, 6.5)]), Walker([(0, None, 0), (17.5, None, 0), (17.55, 1.5, 2.9), (19, 0.1, 2.9), (99, 0.1, 2.9)], BLUE)], seed=seed, floor=True, deep=False, frozen=frozen).start()
    c.go(30)
    if frozen:
        d = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (20, 0, 4.6), (40, 3.0, 6.5), (99, 3.0, 6.5)])], seed=seed, floor=True, deep=False, frozen=True).start()
        d.go(50)
        return a.far(), a.least, a.says, 2.9 - b.y - simulator.shape()[0], b.touched, c.least, d.far(), d.says
    return a.far(), a.least, a.says, 2.9 - b.y - simulator.shape()[0], b.touched, c.least


def unmeasured(seed):
    return concrete(seed, True)


def slow(seed):
    a = Room([Walker([(0, 0, 2.2), (13, 0, 2.2), (38, 0, 6.0), (99, 0, 6.0)])], seed=seed, late=0.8, every=1.0).start()
    a.go(60)
    return a.far(), a.least, a.f.on, a.says


def many(what, n=12):
    pool = multiprocessing.Pool(min(4, multiprocessing.cpu_count()))
    try:
        return pool.map(what, range(n))
    finally:
        pool.close()


if __name__ == "__main__":
    got = many(straight)
    check("somebody walks 16 feet straight on: he comes along and stops 5 feet behind, 12 of 12", all(1.15 < g[0] < 1.95 and g[2] and abs(g[3]) < 0.02 for g in got), [(round(g[0], 2), g[2], g[3], g[5]) for g in got])
    check("he says how far behind he stays", "5 feet behind" in got[0][4] and "stop" in got[0][4], got[0][4])
    got = many(corner, 24)
    check("around a corner in a hall 5 feet wide: he keeps up, 24 of 24", all(1.1 < g[0] < 2.2 and g[3] and not g[4] for g in got), [(round(g[0], 2),) + g[3:] for g in got])
    check("and touches no wall", not any(g[2] for g in got))
    got = many(crossing)
    check("somebody steps between them: never closer than 2.5 feet while he moves", min(g[1] for g in got) > 2.5 * FOOT, [round(g[1], 2) for g in got])
    check("then he goes on after the right one", all(g[2] and g[3] and g[0] < 2.2 for g in got), [(round(g[0], 2),) + g[2:] for g in got])
    got = many(alone)
    check("they leave to the right while somebody else stands there: he looks to the right, and never drives to the other one", all(g[0] < 1.2 and g[1] > 0.5 for g in got), got)
    check("he says that he lost them", all(any("lost sight" in s for s in g[2]) for g in got), got[0][2])
    got = many(away)
    check("suddenly gone: he stands within 2.5 feet", all(g[0] < 0.75 and abs(g[2]) < 0.01 for g in got) and max(g[1] for g in got) > 0.15, got)

    a = Room([Walker([(0, 0, 2.4), (99, 0, 2.4)])])
    said = a.f.chat("follow me at 8 feet")
    a.go(5)
    said = a.f.chat("yes")
    check("\"follow me at 8 feet\"", "8 feet behind" in said and abs(a.c.keep - 8 * FOOT) < 0.01, said)
    a.go(5)
    check("nearer than that he stays where he is, and doesn't back up", abs(a.y) < 0.02 and a.f.state()["keeps"] == 8.0, a.y)
    said = a.f.chat("come a little closer")
    check("\"a little closer\"", "6 feet" in said and abs(a.c.keep - 6 * FOOT) < 0.01, said)
    said = a.f.chat("stay 2 feet behind me")
    check("closer than 4 feet he doesn't come", "4 feet" in said and "closer" in said and abs(a.c.keep - 4 * FOOT) < 0.01, said)
    a.go(12)
    check("and he stands there at 4 feet", 0.95 < a.far() < 1.6, a.far())
    said = a.f.chat("stay 30 feet back")
    check("nor farther away than 12", "12 feet" in said, said)
    check("moves for others are not for him", all(a.f.chat(s) is None for s in ("drive forward 3 feet", "the wall is 8 feet high", "how tall is 6 feet", "move 3 feet back")) and a.f.on)
    check("\"who are you following\" tells his distance", "behind" in a.f.chat("who are you following"), a.f.chat("who are you following"))
    said = a.f.chat("stop following me")
    check("\"stop following me\": the drive is over", not a.c.drives() and a.token is None and not a.f.on, said)

    a = Room([Walker([(0, 0, 2.2), (6, 0, 2.2), (9, 0, 2.0), (14, 0, 0.9), (99, 0, 0.9)])]).start()
    a.go(15)
    check("they come up to him: he stands", abs(a.y) < 0.05, a.y)
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (15, 1.8, 1.8), (99, 1.8, 1.8)])]).start()
    a.go(18)
    check("they walk around him: he turns to them where he stands", math.hypot(a.x, a.y) < 0.7 and abs(math.atan2(1.8 - a.x, 1.8 - a.y) - a.h) < 0.35, (a.x, a.y, a.h))
    got = many(steps_in)
    check("somebody steps in front of him while his eyes are 0.8 s late: he stands within 2.5 feet, and stays", max(g[0] for g in got) < 0.75 and min(g[1] for g in got) > FOOT and all(abs(g[2]) < 0.01 for g in got), got)
    got = many(concrete, 8)
    check("on bare concrete, by his floor camera: he comes along, and nobody's feet hold him up", all(1.15 < g[0] < 1.95 and not g[2] for g in got), [(round(g[0], 2), g[2]) for g in got])
    check("he stops in front of a box there", all(0.3 < g[3] < 1.2 and not g[4] for g in got), [round(g[3], 2) for g in got])
    check("and for somebody who steps in front of him", min(g[5] for g in got) > FOOT, [round(g[5], 2) for g in got])
    got = many(unmeasured, 8)
    check("and nothing measures how far he goes: he comes along by what he sees of them", all(1.0 < g[0] < 1.95 and not g[2] for g in got), [(round(g[0], 2), g[2]) for g in got])
    check("also when they walk off to a side", all(1.0 < g[6] < 2.2 and not g[7] for g in got), [(round(g[6], 2), g[7]) for g in got])
    check("he stops in front of a box then, too", all(0.25 < g[3] < 1.3 and not g[4] for g in got), [round(g[3], 2) for g in got])
    check("and for somebody who steps in front of him then", min(g[5] for g in got) > FOOT, [round(g[5], 2) for g in got])
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (27, 0, 6.0), (99, 0, 6.0)])], floor=True).start()
    a.go(5)
    a._look_down, y = lambda: None, a.y
    a.go(15)
    check("no picture of the floor: he stands and says so", a.v < 0.01 and a.y - y < 0.9 and any("can't see the floor" in s for s in a.says) and a.f.on, (a.y - y, a.says))
    del a._look_down
    a.go(20)
    check("it is back: he goes on", a.far() < 1.95, a.far())
    got = many(slow, 8)
    check("a busy computer that looks once a second and tells it 0.8 s late: he comes along all the same, in bits", all(g[0] < 2.2 and g[1] > 3 * FOOT and g[2] for g in got), got)
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (12, 0, 7.0), (99, 0, 7.0)])], [(-0.5, 2.6, 0.5, 3.0)]).start()
    a.people[0].at = lambda t, was=a.people[0].at: was(t)
    a._hidden = lambda *k: False                                # low: he sees over it
    a.go(20)
    check("a box in the way: he stops in front of it", not a.touched and a.y + simulator.shape()[0] < 2.6 - 0.4, a.y)
    check("and says so", any("can't come along" in s for s in a.says), a.says)
    check("fast walkers are asked to wait", any("Wait for me" in s for s in a.says), a.says)
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (30, 0, 7.0), (99, 0, 7.0)])]).start()
    a.go(8)
    a.ended = "The E-stop is on."
    a.go(1)
    check("the E-stop: he stops following and says why", not a.f.on and not a.c.drives() and any("E-stop" in s for s in a.says), a.says)
    a.ended = ""
    a.go(10)
    check("and doesn't start again by himself", a.token is None and a.v < 0.01)
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (30, 0, 7.0), (99, 0, 7.0)])])
    a.ended = "I don't have control."
    a.start()
    check("without control he only watches, and says why", "only watch" in a.said and "control" in a.said and a.f.on and a.token is None, a.said)
    a = Room([Walker([(0, 0, 2.2), (99, 0, 2.2)])])
    a.f.chat("keep an eye on me"); a.go(5); said = a.f.chat("yes")
    check("\"keep an eye on me\": he only watches", "only watch" in said and a.token is None, said)
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (20, 0, 4.5), (99, 0, 4.5)])]).start()
    a.stuck = True
    a.go(35)
    check("wheels that don't turn: he gives up", not a.f.on and any("don't move" in s for s in a.says), a.says)
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (20, 0, 7.0), (99, 0, 7.0)])]).start()
    a.blindfold = True
    a.go(25)
    check("nothing tells how he moves: he gives up soon", not a.f.on and a.y < 1.6, (a.y, a.says))
    a = Room([Walker([(0, 0, 2.2), (7, 0, 2.2), (20, 0, 7.0), (99, 0, 7.0)])]).start()
    a.go(6)
    a.f.tick = lambda: None
    y = a.y
    a.go(6)
    check("no new pictures: he stands", a.v < 0.01 and a.y - y < 0.7, a.y - y)

    # with its real threads
    a = Room([Walker([(0, 0, 3.0), (99, 0, 3.0)])])
    said, on = [], [True]
    a.c = follow.Chase(lambda: a, lambda: a, lambda: a.f, said.append)
    a.f = types.SimpleNamespace(on=True, now=None, end=lambda why: said.append("ended: " + why))
    steers, a.steer = [], lambda token, f, t, dial=None, life=0.4: token is a.token and on[0] and (steers.append((time.monotonic(), f)) or True)
    a.taps = lambda: []
    why = a.c.begin()
    end = time.monotonic() + 1.5
    while time.monotonic() < end:
        now = time.monotonic()
        a.now = {"at": now, "odo": (0.0, 0.0, 0.0)}
        a.f.now = {"at": now, "place": (0.0, 3.5), "speed": (0.0, 0.0), "last": now, "sure": True, "id": 1, "others": []}
        time.sleep(0.05)
    check("in real time he steers about ten times a second", why is None and len([s for s in steers if s[1] > 0]) > 8, (why, len(steers)))
    on[0], a.ended = False, "The Stop button."
    time.sleep(0.4)
    check("ended from outside: following ends, once", said.count("ended: Stopped. The Stop button.") == 1 and len([s for s in said if "any more" in s]) == 1 and not a.c.drives(), said)
    print("\n%d passed, %d failed" % (results.count(True), results.count(False)))
    sys.exit(0 if all(results) else 1)
