#!/usr/bin/env python3
"""
How he moved, from everything that tells: what the wheels were told, and what the cameras saw (eyes.py).

  - What a command does to him is learned, from the seconds that the cameras saw well: how fast he really goes for how much
    stick at which speed setting, forward and backward apart, and that he may not move at all below a certain push.
    Turning, and pulling to one side, come from steering.py, which learns those.
  - At a stop his brake closes, and it takes a moment to open again before he moves. How long is learned as well, and what the
    stick does at each speed setting, going and turning.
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
LEAST_PUSH = 0.012              # of full stick at full speed: less doesn't count as a command
BRAKE_S = 0.5                   # after so long at a stop the brake is closed again
SHUT_S = 2.0                    # after so long it is for certain, and he learns how long it takes to open
OPENS = 2.0, 4.0                # seconds that it takes to open: at first, and at most. See BRAKE.md
SAME = 2.0                      # speed settings that are so close tell something about each other
WHEELS, CAMERAS = (0.20, 0.25), (0.06, 0.04)    # how far off at first: of the way, of the turn
BOUNDS = ((0.08, 0.7), (0.02, 0.4))
BRAKED = 2                      # what was learned about the brake before this was measured by who could not see him start
TAUGHT = 2                      # lessons about his speed from before the laser scanner could follow him said that he hardly moves: they are not used
ODD_LESSON = 0.35, 3.0          # as a share of the normal speed. Less or more is a mistake of who saw it
BELIEVED, SURE_PUSH = (0.5, 2.0), 15        # what he learned may make him so much slower or faster, no more, if the stick is out so many percent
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
        self.opens = OPENS[0]
        self.gears = dict((k, [[0.0, 0.0] for _ in range(simulator.MAX_DIAL + 1)]) for k in ("go", "turn"))    # for each speed setting: how sure, how much more than expected (logarithm)
        self._rest, self._pushed, self._late = 9.0, 0.0, None      # seconds at a stop; since the stick was pushed; None: nothing to learn about the brake now
        self._spin = None
        self.creep = None               # while creep.py or around.py turns him very slowly: how fast that is by the pictures, radians a second
        self.compared = 0
        self.v = self.w = 0.0           # how he should be moving now
        self.aim = (0.0, 0.0), 1.0, False       # what he is told now, in metres and radians a second, how much of the difference to that the last step took away, and whether that is known
        self._second = None
        self.open, self._wait = (0.0, 0.0, 0.0), 0.0    # where the wheels have carried him since the cameras last told something
        self.path_wheels = self.path_seen = self.path_both = (0.0, 0.0, 0.0)
        self.steps, self.unseen = 0, [0, 0]
        try:
            with open(path) as f:
                got = json.load(f)
            taught = got.get("taught") == TAUGHT
            for k in self.fits if taught and got.get("slowest") == simulator.SLOWEST else ():      # older ones took speed 0 for standing still
                s, n = [float(a) for a in got["fits"][k]["s"]], int(got["fits"][k]["n"])
                if len(s) == 5 and all(math.isfinite(a) for a in s):
                    self.fits[k] = {"s": s, "n": n}
            for k, (lo, hi) in zip(("wheels", "cameras"), BOUNDS):
                self.off[k] = [min(hi, max(lo, float(a))) for a in got["off"][k]][:2]
            self.compared = int(got["compared"])
            if got.get("slowest") == simulator.SLOWEST and "gears" in got:
                self.opens = min(OPENS[1], max(0.0, float(got["opens"]))) if got.get("braked") == BRAKED else OPENS[0]
                gears = dict((k, [[min(30.0, max(0.0, float(a))), min(1.6, max(-1.6, float(b)))] for a, b in got["gears"][k]]) for k in self.gears)
                if all(len(g) == simulator.MAX_DIAL + 1 for g in gears.values()):
                    self.gears = gears if taught else dict(self.gears, turn=gears["turn"])
        except (OSError, ValueError, KeyError, TypeError, IndexError):
            self.off = {"wheels": list(WHEELS), "cameras": list(CAMERAS)}

    def save(self):
        try:
            with open(self.path + ".tmp", "w") as f:
                json.dump({"taught": TAUGHT, "braked": BRAKED, "slowest": simulator.SLOWEST, "fits": self.fits, "off": self.off, "compared": self.compared, "opens": self.opens, "gears": self.gears}, f)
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

    def pushed(self, x, told):
        """Metres a second for this stick at this speed setting. A stick that is clearly pushed never means standing still, whatever he has learned."""
        v = self.speed(x) * self.gear("go", told[2])
        if told and abs(told[0]) >= SURE_PUSH:
            usual = simulator.size("speed") * abs(x)
            v = math.copysign(min(BELIEVED[1] * usual, max(BELIEVED[0] * usual, abs(v))), x)
        return v

    def gear(self, kind, dial):
        """How much faster than expected he is at this speed setting, as a factor. Settings close by count too."""
        w = s = 0.0
        for d, (n, off) in enumerate(self.gears[kind]):
            k = n * math.exp(-0.5 * ((d - dial) / SAME) ** 2)
            w, s = w + k, s + k * off
        return math.exp(s / (w + 2.0))

    def _lesson(self, kind, dial, really, expected):
        g = self.gears[kind][int(max(0, min(simulator.MAX_DIAL, dial)))]
        off = max(-1.6, min(1.6, math.log(max(0.05, really) / max(0.01, expected))))
        g[0] = min(30.0, g[0] + 1.0)
        g[1] += (off - g[1]) / g[0]

    def _brake(self, pushed, moved, dt, waiting=False, gone=0.0, rate=0.0, quick=1.0):
        """The part of this step in which the brake is open. moved: whether the cameras saw him move, None if they can't tell.
        gone: how far, and rate: how fast he will be in the end. The picture that shows it comes later than the brake opened.
        quick: how much sooner it opens than with half of the stick at the slowest setting, for which the time is kept."""
        if not pushed:
            self._pushed, self._late = 0.0, None
            still = abs(self.v) < 0.03 and abs(self.w) < 0.05
            self._rest = self._rest + dt if still else 0.0
            return 1.0
        if self.creep is not None:          # he is pushed too little to move at first: that says nothing about the brake
            self._rest, self._pushed, self._late = 0.0, self._pushed + dt, None
            return 1.0
        if self._rest >= BRAKE_S:
            if self._pushed == 0.0 and self._rest >= SHUT_S:
                self._late = True
            self._pushed += dt * quick
            if moved is None and not waiting:
                self._late = None           # it may have opened unseen
            elif moved and self._late:
                ago = 0.0
                while ago * quick < self._pushed and rate * (ago - TAU_S * (1.0 - math.exp(-ago / TAU_S))) < gone:
                    ago += 0.02
                self.opens += 0.3 * (max(0.0, min(OPENS[1], self._pushed - ago * quick)) - self.opens)
                self._late = None
                self._rest = 0.0
                return 1.0
            if self._pushed <= self.opens:
                return 0.0
            part = min(1.0, (self._pushed - self.opens) / (dt * quick)) if dt > 0 else 1.0
            if self._late is None or self._pushed > OPENS[1] + 0.5:
                self._rest = 0.0
            return part
        self._rest = 0.0
        return 1.0

    def turning(self, x, y):
        """Radians a second to the right."""
        way = "forward" if x >= 0 else "backward"
        if self.creep is not None and y:
            return math.copysign(self.creep, y)
        if abs(x) >= LEAST_PUSH and self.steering.knows(x):
            gain, pull = self.steering._fit(self.steering.ways[way])
            return gain * y + pull * x
        return math.radians(simulator.size("turn")) * y

    # ------------------------------------------------------------- one step

    def step(self, told, seen, dt, waiting=False):
        """told: (x, y, dial) or None. seen: (right, forward, turn, whether forward was seen) or None, since it was last not waiting. If a
        fifth says how exact that is, as shares of the way and the turn, it comes from the laser scanner (scans.py). With None for the way
        only the turn is measured so, by the motion sensor (gyro.py), and the way is from the cameras.
        waiting: the cameras will tell with the next picture. Until then the wheels carry on, and that picture corrects all of it.
        Returns (right, forward, turn, how far that may be off: way and turn, whether the cameras saw the way)."""
        x = y = 0.0
        if told:
            dial = simulator.pace(told[2])
            x, y = [a / 100.0 * dial if abs(a) > (6 if self.creep is None else 0) else 0.0 for a in told[:2]]
        moved = None if waiting or not seen else bool(abs(seen[2]) > 0.006 or seen[3] and abs(seen[1]) > 0.006)
        about = self.gear("turn", told[2]) if (x or y) and self.creep is None else 1.0
        push = 0.0 if not x else self.pushed(x, told) if self.creep is None else self.speed(x)
        gone, rate = 0.0, 1.0
        if moved:
            gone, rate = (abs(seen[1]), abs(push)) if x and seen[3] else (abs(seen[2]), abs(self.turning(x, y) * about))
        dt_all, dt = dt, dt * self._brake(bool(x or y), moved, dt, waiting, gone, rate, max(OPENS[0] / OPENS[1], 2.0 / simulator.opens_s(*told)) if x or y else 1.0)
        k = 1.0 - math.exp(-dt / TAU_S) if dt > 0 else 0.0
        v0, w0 = self.v, self.w
        self.aim = (push, self.turning(x, y) * about if x or y else 0.0), k, bool(told)
        self.v += (push - self.v) * k
        self.w += (self.turning(x, y) * about - self.w) * k
        if not x and not y and abs(self.v) < 0.01 and abs(self.w) < 0.01:
            self.v = self.w = 0.0
        way, turn = (v0 + self.v) / 2 * dt, (w0 + self.w) / 2 * dt
        now = way * math.sin(turn / 2), way * math.cos(turn / 2), turn
        before, self.open = self.open, add(self.open, now)
        dt = dt_all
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
        exact = seen[4] if seen and len(seen) > 4 else None
        laser = bool(exact and exact[0] is not None)
        felt = bool(exact and not laser)
        if exact:
            cw, ct = exact if laser else (cw, exact[1])
        most, spin = max(abs(way), abs(seen[1]) if seen else 0), max(abs(turn), abs(seen[2]) if seen else 0)
        sw, st = ww * most + 0.02 * spin + 1e-4, wt * spin + 0.05 * most + 1e-4       # of the wheels
        side, ahead, about = wheels
        by_camera = bool(seen and seen[3])
        if laser:                       # it has made sure already that all fits
            if abs(seen[2]) > 0.2 + 3.0 * dt or math.hypot(seen[0], seen[1]) > 0.2 + 2.0 * dt:
                seen, by_camera, laser = None, False, False
        elif felt and abs(seen[2]) > 0.2 + 6.0 * dt:
            seen, by_camera, felt = None, False, False
        elif seen and not felt and (told and self._too_far(seen[2], turn, 0.15) or abs(seen[2]) > 0.1 + 2.5 * dt):
            seen, by_camera = None, False
        elif by_camera and (told and self._too_far(seen[1], way, 0.08) or abs(seen[1]) > 0.1 + 1.5 * dt):
            by_camera = False               # one odd pair of pictures must not throw him across the room
        if self.creep is not None:
            st = max(st, 0.5 * spin)            # so slowly, what the stick does says next to nothing
        if seen:
            s = ct * (abs(seen[2]) + 0.2 * spin) + (0.004 if laser or felt else 0.02) * most + 1e-4       # standing still is what they see best
            g = st * st / (st * st + s * s)
            about, st = turn + g * (seen[2] - turn), st * s / math.hypot(st, s)
            if by_camera:
                s = cw * (abs(seen[1]) + 0.2 * most) + (0.005 if laser else 0.02) * spin + 1e-4
                g = sw * sw / (sw * sw + s * s)
                side, ahead, sw = side + g * (seen[0] - side), ahead + g * (seen[1] - ahead), sw * s / math.hypot(sw, s)
            else:
                c, s = math.cos((about - turn) / 2), math.sin((about - turn) / 2)
                side, ahead = side * c + ahead * s, ahead * c - side * s
        self._learn(x, way, seen, dt, y, told)
        # What is left to do from where the wheels have carried him in the meantime
        rest = self._from(before, (side, ahead, about))
        if told or seen or way or turn:
            self.path_seen = add(self.path_seen, self._from(before, (seen[0] if by_camera else side, seen[1] if by_camera else ahead, seen[2] if seen else turn)))
            self.path_both = add(self.path_both, rest)
            self.steps += 1
            self.unseen[0] += not by_camera or laser        # by the cameras, that is
            self.unseen[1] += not seen or laser or felt
        return rest + (sw, st, by_camera)

    @staticmethod
    def _too_far(seen, wheels, slack):
        """More than the wheels can have done. Less is possible: they slip, or he is stuck."""
        return abs(seen) > slack + 2.5 * abs(wheels) or seen * wheels < 0 and abs(seen) > slack + 0.5 * abs(wheels)

    @staticmethod
    def _from(a, b):
        """b as seen from a."""
        d = add((0.0, 0.0, -a[2]), (b[0] - a[0], b[1] - a[1], 0.0))
        return d[0], d[1], b[2] - a[2]

    def _learn(self, x, way, seen, dt, y, told):
        """A second of steady pushing whose way the cameras saw is a lesson."""
        t = self._spin
        if self.creep is not None or not seen or dt <= 0 or abs(y) < LEAST_PUSH or abs(x) >= LEAST_PUSH or t and (t[0] != told[2] or y * t[1] < 0):
            self._spin = None               # only turning on the spot
        elif t is None:
            self._spin = [told[2], y, -self.opens - 2 * TAU_S, 0.0, 0.0]        # setting, stick, time after it has settled, turned, expected
        else:
            t[2] += dt
            if t[2] > 0:
                t[3], t[4] = t[3] + seen[2], t[4] + self.turning(0.0, y) * dt
                if t[2] >= SPAN_S:
                    if t[3] * t[4] > 0 and abs(t[3]) > 0.02:
                        self._lesson("turn", t[0], abs(t[3]), abs(t[4]))
                    self._spin = [told[2], y, 0.0, 0.0, 0.0]
        s = self._second
        if abs(x) < LEAST_PUSH or not (seen and seen[3]) or s and x * s[0] < 0 or dt <= 0:
            self._second = None
            return
        if s is None:
            s = self._second = [x, 0.0, 0.0, 0.0, -TAU_S * 2 - self.opens]       # push, and since then: time, push x time, way; first it has to settle
        s[4] += dt
        if s[4] <= 0:
            return
        s[1], s[2], s[3] = s[1] + dt, s[2] + abs(x) * dt, s[3] + seen[1]
        if s[1] < SPAN_S:
            return
        self._second = [x, 0.0, 0.0, 0.0, 0.0]
        u, v = s[2] / s[1], s[3] / s[1] * (1 if s[0] > 0 else -1)
        usual = simulator.size("speed") * u
        if v < 0.02 or not ODD_LESSON[0] * usual <= v <= ODD_LESSON[1] * usual:
            return                      # stuck, or too little push to move, or who saw it is wrong: that must not teach him that he stands
        fit = self.fits["forward" if s[0] > 0 else "backward"]
        guess = abs(self.speed(s[0]))
        if fit["n"] >= 5 and guess > 0.02:          # what all settings have in common comes first
            self._lesson("go", told[2], v, guess)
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
        out["opens"] = round(self.opens, 2)
        out["speed"] = round(self.speed(1.0) / full, 2) if self.fits["forward"]["n"] >= 5 else None
        return out
