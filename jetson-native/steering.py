#!/usr/bin/env python3
"""
What the stick really does to him. Unequal motors, a dragging caster or something caught in a wheel make him pull to one side.

Whoever drives, the stick is compared with how the cameras see him move, a second at a time. Forward and backward each have
    turning speed = gain * stick sideways + pull * stick forward
and old seconds slowly count less, so it follows when something changes. Two things use it:
  - driving himself he adds the opposite of the pull, and robot_service keeps him on course while he drives straight
  - a person who holds the stick a little to the right to go straight teaches "straight", not "right" (drive_recorder)
What a person does with the stick is never changed. Seconds in which he slips or is stuck don't count. The correction is
small at most (MOST), and there is none before LEAST seconds were measured. Python 3.6 compatible.
"""
import collections
import json
import math
import os
import time

import simulator

PATH = os.path.join(simulator.ROOT, "steering.json")
SPAN_S = 1.0            # one measurement
LAG_S = 0.35            # the wheels follow the stick this much later
PUSHED = 0.15           # of the stick, at least, all the time
FADE = 0.99             # what is left of a second's weight after each newer one
PRIOR = 0.2             # how strongly the normal behavior is believed at first
LEAST = 10              # seconds before it is used
MOST = 0.3              # of the forward stick
FRESH_S = 0.5


class Steering(object):
    def __init__(self, path=PATH):
        self.path = path
        self.way = self.turn = 0.0      # all he was seen to move and turn, in metres and radians
        self.gaps = [0, 0]              # how often that could not be seen
        self.at = None                  # when the turn was last seen
        self._way_seen = False
        self._log, self._last, self._saved = collections.deque(maxlen=60), None, 0.0
        self.ways = dict((k, {"s": [0.0] * 5, "n": 0}) for k in ("forward", "backward"))      # sums of yy, xy, xx, yw, xw
        self.slips = 0
        try:
            with open(path) as f:
                got = json.load(f)
            for k, v in self.ways.items() if got.get("slowest") == simulator.SLOWEST else ():      # older ones took speed 0 for standing still
                s, n = [float(a) for a in got[k]["s"]], int(got[k]["n"])
                if len(s) == 5 and all(math.isfinite(a) for a in s):
                    v.update(s=s, n=n)
        except (OSError, ValueError, KeyError, TypeError):
            pass

    def tick(self, now, told, seen):
        """told: (x, y, dial) at the wheels or None. seen: eyes.Eyes.take(). Called about ten times a second."""
        if seen is None:
            self.gaps = [self.gaps[0] + 1, self.gaps[1] + 1]
            self._way_seen = False
        else:
            self.turn, self.at, self._way_seen = self.turn + seen[2], time.monotonic(), bool(seen[3])
            if seen[3]:
                self.way += seen[1]
            else:
                self.gaps = [self.gaps[0] + 1, self.gaps[1]]
        if self._last is not None and not 0 <= now - self._last < 0.5 or told is None:
            self._log.clear()
        self._last = now
        if told is not None:
            self._log.append((now, told[0] / 100.0, told[1] / 100.0, simulator.pace(told[2]), self.way, self.turn, self.gaps[0]))
            self._measure(now)

    def _measure(self, now):
        log = list(self._log)
        seen = [r for r in log if r[0] >= now - SPAN_S - 0.05]
        if log[0][0] > now - SPAN_S - LAG_S or len(seen) < 5:
            return
        stick = [r for r in log if r[0] >= now - SPAN_S - LAG_S - 0.05]
        if min(abs(r[1]) for r in stick) < PUSHED or min(r[1] for r in stick) * max(r[1] for r in stick) < 0:
            return
        if seen[-1][6] - seen[0][6] > len(seen) // 5:
            return
        cause = [r for r in stick if r[0] <= now - LAG_S + 0.05]
        x, y = [sum(r[k] * r[3] for r in cause) / len(cause) for k in (1, 2)]
        took = seen[-1][0] - seen[0][0]
        v, w = (seen[-1][4] - seen[0][4]) / took, (seen[-1][5] - seen[0][5]) / took
        self._log.clear()                       # each moment counts once
        if not x:
            return
        if v * x <= 0 or abs(v) < 0.25 * abs(x) * simulator.size("speed"):
            self.slips += 1
            return
        way = self.ways["forward" if x > 0 else "backward"]
        g, p = self._fit(way)
        w = max(-0.5, min(0.5, w - g * y - p * x)) + g * y + p * x      # one odd second must not decide
        way["s"] = [FADE * a + b for a, b in zip(way["s"], (y * y, x * y, x * x, y * w, x * w))]
        way["n"] += 1
        if now - self._saved > 30 or now < self._saved:
            self._saved = now
            self.save()

    def save(self):
        try:
            with open(self.path + ".tmp", "w") as f:
                json.dump(dict(self.ways, slowest=simulator.SLOWEST), f)
            os.replace(self.path + ".tmp", self.path)
        except OSError as e:
            print("[steering] not saved: %s" % e)

    @staticmethod
    def _fit(way):
        """(gain, pull) in radians a second at full stick and speed setting 14."""
        yy, xy, xx, yw, xw = way["s"]
        normal = math.radians(simulator.size("turn"))
        a, b, d = yy + PRIOR, xy, xx + PRIOR
        e, f = yw + PRIOR * normal, xw
        det = a * d - b * b
        return (e * d - b * f) / det, (a * f - b * e) / det

    def knows(self, forward):
        """Whether enough was seen of driving this way, and the stick turns him the way it should."""
        way = self.ways["forward" if forward > 0 else "backward"]
        return way["n"] >= LEAST and self._fit(way)[0] > 0.3 * math.radians(simulator.size("turn"))

    def pull(self, forward):
        """How far to the right (left: negative) he goes by himself, as a part of the forward stick."""
        if not forward or not self.knows(forward):
            return 0.0
        g, p = self._fit(self.ways["forward" if forward > 0 else "backward"])
        return max(-MOST, min(MOST, p / g))

    def gaps_now(self):
        """Whether the last thing that measured him couldn't tell how far he went."""
        return not self._way_seen

    def turned(self):
        """All he was seen to turn so far, clockwise. None if the camera doesn't show it now."""
        return self.turn if self.at is not None and time.monotonic() - self.at < FRESH_S else None

    def status(self):
        out = {}
        for k, x in (("forward", 1.0), ("backward", -1.0)):
            out[k] = {"seconds": self.ways[k]["n"], "pull": round(self.pull(x) * x, 3) if self.knows(x) else None}
        return out
