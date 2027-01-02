#!/usr/bin/env python3
"""Smoother driving to a tapped spot. Used by drive_to.py only, never by what stops him.

On his drives to a tapped spot (January 1, 2027) the turn he wanted flipped between full left and full right
(+45% and -45%) every second or two, 8 to 15 times a minute, and he switched between turning on the spot and
driving 3 to 6 times a drive. Three things here make that gentler:
  - aim: while he drives he steers toward a point LOOK_M ahead on his way (pure pursuit), not at the next corner.
    A small error gives a small turn, so he doesn't swing past the line and back
  - hold: once he turns one way he keeps that way until the other way is asked for HOLD_S in a row, unless it is
    asked for strongly (FLIP). Short flips to the other side become no turn instead
  - slew: the stick he gives grows no faster than RISE a second. Shrinking, resting and changing sides are given at once
Besides that, when what he knows of his place or of what is around him gets old, he eases off from EASE_FROM of
the limit on, instead of driving on fully until he has to let go at the limit.

Nothing here delays a stop: drive_to lets go of the stick (let_go) and ends without asking this, and a command of
(0, 0) passes through unchanged and resets it. The collision checks see the command after it is smoothed.

Settings, read again at every drive: DRIVE_SMOOTH=0 turns all of it off, and DRIVE_SMOOTH_AIM, DRIVE_SMOOTH_HOLD,
DRIVE_SMOOTH_SLEW and DRIVE_SMOOTH_EASE=0 turn off one part. Python 3.6 compatible. Test: test_smooth.py
"""
import math
import os

LOOK_M = 0.45           # he aims at a point so far ahead on his way, at least
LOOK_MOST_M = 0.8
GAIN = 1.6              # turn asked for each radian he is off toward that point
MOST_TURN = 0.45        # the most turn while he drives, as drive_to limits it anyway
STRAIGHT = 0.04         # less turn than this is none
HOLD_S = 0.6            # the other way must be asked for so long before he turns that way
FLIP = 0.3              # unless it is asked for at least so much
RISE = 0.9              # of the stick a second, when it grows
EASE_FROM = 0.6         # of the age limit: from here he eases off
EASE_LEAST = 0.4        # to so much of what he wanted, at the limit


def _on(name):
    return os.environ.get(name, "1").strip().lower() not in ("0", "false", "off", "no")


def settings():
    every = _on("DRIVE_SMOOTH")
    return dict((k, every and _on("DRIVE_SMOOTH_" + k.upper())) for k in ("aim", "hold", "slew", "ease"))


def _turned(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def aim(points, pose, back_ok=False):
    """The turn, -MOST_TURN..MOST_TURN, toward a point LOOK_M ahead along the way. None if there is none, or if he
    would drive backward to it: then what planner.follow says counts."""
    if not points:
        return None
    x, y, h = pose
    first = points[0]
    if first[2] and not back_ok:
        return None
    look = min(LOOK_MOST_M, max(LOOK_M, LOOK_M))
    target, gone, at = None, 0.0, (x, y)
    for p in points:
        if p[2] != first[2]:
            break
        d = math.hypot(p[0] - at[0], p[1] - at[1])
        if gone + d >= look:
            k = (look - gone) / d if d > 1e-6 else 1.0
            target = (at[0] + (p[0] - at[0]) * k, at[1] + (p[1] - at[1]) * k)
            break
        gone += d
        at = (p[0], p[1])
    if target is None:
        target = at
        if math.hypot(target[0] - x, target[1] - y) < 0.05:
            return None
    want = math.atan2(target[0] - x, target[1] - y) + (math.pi if first[2] else 0.0)
    off = _turned(want - h)
    if abs(off) > 1.2:                  # far off: turning on the spot is planner.follow's decision
        return None
    turn = max(-MOST_TURN, min(MOST_TURN, GAIN * off * 0.5))
    return 0.0 if abs(turn) < STRAIGHT else turn


class Smoother(object):
    def __init__(self, on=None):
        self.on = settings() if on is None else on
        self.sign, self.other_since = 0, None
        self.gave, self.at = (0.0, 0.0), None

    def reset(self):
        self.sign, self.other_since = 0, None
        self.gave, self.at = (0.0, 0.0), None

    def want(self, now, forward, side, points=None, pose=None):
        """(forward, side) as planner.follow asks for them, made gentler."""
        if self.on.get("aim") and forward and points is not None and pose is not None:
            got = aim(points, pose)
            if got is not None:
                side = got if forward > 0 else -got
        if self.on.get("hold"):
            side = self._hold(now, side, bool(forward))
        return forward, side

    def _hold(self, now, side, driving):
        s = int(side > STRAIGHT) - int(side < -STRAIGHT)
        if s == 0:
            self.other_since = None
            return side
        if self.sign == 0 or s == self.sign or not driving:
            self.sign, self.other_since = s, None
            return side
        if abs(side) >= FLIP:
            self.sign, self.other_since = s, None
            return side
        if self.other_since is None:
            self.other_since = now
        if now - self.other_since >= HOLD_S:
            self.sign, self.other_since = s, None
            return side
        return 0.0

    def ease(self, forward, side, ages):
        """ages: [(age, limit)] of his place and of what is around him. Older than EASE_FROM of a limit, he asks for less."""
        if not self.on.get("ease"):
            return forward, side
        k = 1.0
        for age, limit in ages:
            if age is None or limit <= 0:
                continue
            part = age / limit
            if part > EASE_FROM:
                k = min(k, max(EASE_LEAST, 1.0 - (1.0 - EASE_LEAST) * (part - EASE_FROM) / (1.0 - EASE_FROM)))
        return forward * k, side * k if not forward else side

    def gave_stick(self, now, forward, turn):
        """The stick after the speed control, limited in how fast it grows. It never holds a stick that is asked to shrink,
        to rest or to change sides: that is given at once, so slowing and stopping are never delayed."""
        if not self.on.get("slew") or (not forward and not turn):
            self.gave, self.at = (forward, turn), now
            return forward, turn
        dt = 0.1 if self.at is None else min(0.3, max(0.0, now - self.at))
        self.at = now
        out = []
        for was, asked in zip(self.gave, (forward, turn)):
            grows = was * asked >= 0 and abs(asked) > abs(was)
            step = RISE * dt
            if grows and abs(asked - was) > step:
                out.append(was + math.copysign(step, asked - was))
            else:
                out.append(asked)
        self.gave = tuple(out)
        return self.gave


class Score(object):
    """How jerky one drive was: from the stick he gave, ten times a second."""

    def __init__(self):
        self.rows = []
        self.stops = 0

    def add(self, now, forward, turn):
        self.rows.append((now, forward, turn))

    def stopped(self):
        self.stops += 1

    def words(self):
        rows = self.rows
        if len(rows) < 3:
            return None
        secs = max(1.0, rows[-1][0] - rows[0][0])
        turns = [r[2] for r in rows if abs(r[2]) >= 0.05]
        flips = sum(1 for a, b in zip(turns, turns[1:]) if a * b < 0)
        change = sum(abs(b[1] - a[1]) + abs(b[2] - a[2]) for a, b in zip(rows, rows[1:]))
        rest = sum(1 for a, b in zip(rows, rows[1:]) if (a[1] or a[2]) and not (b[1] or b[2]))
        return ("smoothness: the turn changed sides %.0f times a minute, the stick changed by %.0f%% a second on average, "
                "the stick went to rest %d times, he let go %d time(s), over %.0f s" % (
                    60.0 * flips / secs, 100.0 * change / secs, rest, self.stops, secs))
