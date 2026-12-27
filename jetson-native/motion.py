#!/usr/bin/env python3
"""
How he moved, from everything that tells: what the wheels were told, and what the cameras saw (eyes.py).

  - What a command does to him is learned, from the seconds that the cameras saw well: how fast he really goes for how much
    stick at which speed setting, forward and backward apart, and that he may not move at all below a certain push.
    Turning, and pulling to one side, come from steering.py, which learns those.
  - In every step both answers are put together, each counting by how exact it has proven. Where the cameras can't tell
    the distance (no floor in view) or nothing at all, the learned wheels carry on.
  - How exact each of them is, his map decides: when landmarks show him where he really is, both are compared with that.

So the more he drives, the better he knows himself, the better the photos start out on the map, and that corrects him again.
Python 3.6 compatible. Test: test_motion.py
"""
import json
import math
import os

import simulator

PATH = os.path.join(simulator.ROOT, "motion.json")
TAU_S = 0.3                     # the wheels follow the stick this slowly
FADE, PRIOR = 0.99, 0.3         # what is left of a second's weight after each newer one; how strongly the normal behavior is believed
SPAN_S = 1.0
LEAST_PUSH = 0.02               # of full stick at full speed: less doesn't count as a command
WHEELS, CAMERAS = (0.20, 0.25), (0.06, 0.04)    # how far off at first: of the way, of the turn
BOUNDS = ((0.08, 0.7), (0.02, 0.4))
REFEREE_M, REFEREE_TURN = 0.4, 0.35             # moved so much since landmarks were last seen: worth comparing


def add(p, d):
    """Pose p, then d as seen from there: (right, forward, clockwise)."""
    c, s = math.cos(p[2]), math.sin(p[2])
    return p[0] + d[0] * c + d[1] * s, p[1] - d[0] * s + d[1] * c, p[2] + d[2]


class Motion(object):
    def __init__(self, steering, path=PATH):
        self.steering, self.path = steering, path
        self.fits = dict((k, {"s": [0.0] * 5, "n": 0}) for k in ("forward", "backward"))    # sums of uu, u, 1, uv, v
        self.off = {"wheels": list(WHEELS), "cameras": list(CAMERAS)}
        self.compared = 0
        self.v = self.w = 0.0           # how he should be moving now
        self._second = None
        self.open, self._wait = (0.0, 0.0, 0.0), 0.0    # where the wheels have carried him since the cameras last told something
        self.path_wheels = self.path_seen = self.path_both = (0.0, 0.0, 0.0)
        self.steps, self.unseen = 0, [0, 0]
        try:
            with open(path) as f:
                got = json.load(f)
            for k in self.fits:
                s, n = [float(a) for a in got["fits"][k]["s"]], int(got["fits"][k]["n"])
                if len(s) == 5 and all(math.isfinite(a) for a in s):
                    self.fits[k] = {"s": s, "n": n}
            for k, (lo, hi) in zip(("wheels", "cameras"), BOUNDS):
                self.off[k] = [min(hi, max(lo, float(a))) for a in got["off"][k]][:2]
            self.compared = int(got["compared"])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            self.off = {"wheels": list(WHEELS), "cameras": list(CAMERAS)}

    def save(self):
        try:
            with open(self.path + ".tmp", "w") as f:
                json.dump({"fits": self.fits, "off": self.off, "compared": self.compared}, f)
            os.replace(self.path + ".tmp", self.path)
        except OSError as e:
            print("[motion] not saved: %s" % e)

    # ------------------------------------------------------------- what a command does

    def _fit(self, k):
        """(metres a second at full stick and speed, what is lost of it before he moves at all)"""
        uu, u, one, uv, v = self.fits[k]["s"]
        full = simulator.size("speed")
        a, b, d = uu + PRIOR, u, one + PRIOR
        e, f = uv + PRIOR * full, v
        det = a * d - b * b
        return (e * d - b * f) / det, (a * f - b * e) / det

    def speed(self, x):
        """Metres a second for this push: stick forward times speed setting, -1..1."""
        if abs(x) < LEAST_PUSH:
            return 0.0
        gain, start = self._fit("forward" if x > 0 else "backward")
        return math.copysign(min(1.5 * simulator.size("speed"), max(0.0, gain * abs(x) + start)), x)

    def turning(self, x, y):
        """Radians a second to the right."""
        way = "forward" if x >= 0 else "backward"
        if abs(x) >= LEAST_PUSH and self.steering.knows(x):
            gain, pull = self.steering._fit(self.steering.ways[way])
            return gain * y + pull * x
        return math.radians(simulator.size("turn")) * y

    # ------------------------------------------------------------- one step

    def step(self, told, seen, dt, waiting=False):
        """told: (x, y, dial) or None. seen: (right, forward, turn, whether forward was seen) or None, since it was last not waiting.
        waiting: the cameras will tell with the next picture. Until then the wheels carry on, and that picture corrects all of it.
        Returns (right, forward, turn, how far that may be off: way and turn, whether the cameras saw the way)."""
        x = y = 0.0
        if told:
            dial = told[2] / float(simulator.MAX_DIAL)
            x, y = [a / 100.0 * dial if abs(a) > 6 else 0.0 for a in told[:2]]
        k = 1.0 - math.exp(-dt / TAU_S) if dt > 0 else 0.0
        v0, w0 = self.v, self.w
        self.v += (self.speed(x) - self.v) * k
        self.w += (self.turning(x, y) - self.w) * k
        if not x and not y and abs(self.v) < 0.01 and abs(self.w) < 0.01:
            self.v = self.w = 0.0
        way, turn = (v0 + self.v) / 2 * dt, (w0 + self.w) / 2 * dt
        now = way * math.sin(turn / 2), way * math.cos(turn / 2), turn
        before, self.open = self.open, add(self.open, now)
        self._wait += dt
        self.path_wheels = add(self.path_wheels, now)
        if waiting:
            self.path_seen, self.path_both = add(self.path_seen, now), add(self.path_both, now)
            return now + (0.0, 0.0, False)
        # From here on it is about all that happened since the cameras last told something
        wheels, dt = self.open, self._wait
        self.open, self._wait = (0.0, 0.0, 0.0), 0.0
        way, turn = wheels[1], wheels[2]
        (ww, wt), (cw, ct) = self.off["wheels"], self.off["cameras"]
        most, spin = max(abs(way), abs(seen[1]) if seen else 0), max(abs(turn), abs(seen[2]) if seen else 0)
        sw, st = ww * most + 0.02 * spin + 1e-4, wt * spin + 0.05 * most + 1e-4       # of the wheels
        side, ahead, about = wheels
        by_camera = bool(seen and seen[3])
        if seen:
            s = ct * (abs(seen[2]) + 0.2 * spin) + 0.02 * most + 1e-4       # standing still is what they see best
            g = st * st / (st * st + s * s)
            about, st = turn + g * (seen[2] - turn), st * s / math.hypot(st, s)
            if by_camera:
                s = cw * (abs(seen[1]) + 0.2 * most) + 0.02 * spin + 1e-4
                g = sw * sw / (sw * sw + s * s)
                side, ahead, sw = side + g * (seen[0] - side), ahead + g * (seen[1] - ahead), sw * s / math.hypot(sw, s)
            else:
                c, s = math.cos((about - turn) / 2), math.sin((about - turn) / 2)
                side, ahead = side * c + ahead * s, ahead * c - side * s
        self._learn(x, way, seen, dt, y)
        # What is left to do from where the wheels have carried him in the meantime
        rest = self._from(before, (side, ahead, about))
        if told or seen or way or turn:
            self.path_seen = add(self.path_seen, self._from(before, (seen[0] if by_camera else side, seen[1] if by_camera else ahead, seen[2] if seen else turn)))
            self.path_both = add(self.path_both, rest)
            self.steps += 1
            self.unseen[0] += not by_camera
            self.unseen[1] += not seen
        return rest + (sw, st, by_camera)

    @staticmethod
    def _from(a, b):
        """b as seen from a."""
        d = add((0.0, 0.0, -a[2]), (b[0] - a[0], b[1] - a[1], 0.0))
        return d[0], d[1], b[2] - a[2]

    def _learn(self, x, way, seen, dt, y):
        """A second of steady pushing whose way the cameras saw is a lesson."""
        s = self._second
        if abs(x) < LEAST_PUSH or not (seen and seen[3]) or s and x * s[0] < 0 or dt <= 0:
            self._second = None
            return
        if s is None:
            s = self._second = [x, 0.0, 0.0, 0.0, -TAU_S * 2]       # push, and since then: time, push x time, way; first it has to settle
        s[4] += dt
        if s[4] <= 0:
            return
        s[1], s[2], s[3] = s[1] + dt, s[2] + abs(x) * dt, s[3] + seen[1]
        if s[1] < SPAN_S:
            return
        self._second = [x, 0.0, 0.0, 0.0, 0.0]
        u, v = s[2] / s[1], s[3] / s[1] * (1 if s[0] > 0 else -1)
        if v < 0.02:
            return                      # stuck, or too little push to move: the camera says so in every step anyway
        fit = self.fits["forward" if s[0] > 0 else "backward"]
        guess = abs(self.speed(s[0]))
        v = max(guess - 0.4, min(guess + 0.4, v))      # one odd second must not decide
        fit["s"] = [FADE * a + b for a, b in zip(fit["s"], (u * u, u, 1.0, u * v, v))]
        fit["n"] += 1
        if fit["n"] % 20 == 0:
            self.save()

    # ------------------------------------------------------------- the referee

    def paths(self):
        """All his moves added up: by the wheels, by the cameras, both; steps; steps in which the way and the turn weren't seen."""
        return self.path_wheels, self.path_seen, self.path_both, self.steps, tuple(self.unseen)

    def judge(self, truth, was, now, err, herr):
        """truth: how he moved between two moments, by landmarks, as (right, forward, turn), and how exact that is. was, now: paths() then.
        True if it was enough to compare."""
        steps, missing = now[3] - was[3], [b - a for a, b in zip(was[4], now[4])]
        way, spin = math.hypot(truth[0], truth[1]), abs(now[2][2] - was[2][2])
        if steps < 1 or way < REFEREE_M and spin < REFEREE_TURN:
            return False
        did = self._from(was[2], now[2])
        if math.hypot(did[0] - truth[0], did[1] - truth[1]) > 0.5 + 0.5 * way or abs((did[2] - truth[2] + math.pi) % (2 * math.pi) - math.pi) > 0.5 + 0.3 * spin:
            return True                 # somebody carried him, or put him right on the page: that says nothing about his senses
        paths = [self._from(a, b) for a, b in zip(was[:2], now[:2])]
        for name, p, (lo, hi), missed in (("wheels", paths[0], BOUNDS[0], (0, 0)), ("cameras", paths[1], BOUNDS[1], missing)):
            off = self.off[name]
            wrong = abs((p[2] - truth[2] + math.pi) % (2 * math.pi) - math.pi)
            for i, (much, is_, least) in enumerate(((way, math.hypot(p[0] - truth[0], p[1] - truth[1]) if spin < 1.0 else None, REFEREE_M), (spin, wrong, REFEREE_TURN))):
                if is_ is None or much < least or missed[i] > 0.15 * steps:
                    continue
                share = min(1.0, max(0.0, is_ - (err, herr)[i]) / much)
                off[i] = min(hi, max(lo, math.sqrt(0.9 * off[i] ** 2 + 0.1 * share ** 2)))
        self.compared += 1
        if self.compared % 10 == 0:
            self.save()
        return True

    def status(self):
        full = simulator.size("speed")
        out = {"compared": self.compared, "seconds": self.fits["forward"]["n"] + self.fits["backward"]["n"], "wheels": [round(a, 3) for a in self.off["wheels"]], "cameras": [round(a, 3) for a in self.off["cameras"]]}
        out["speed"] = round(self.speed(1.0) / full, 2) if self.fits["forward"]["n"] >= 5 else None
        return out
