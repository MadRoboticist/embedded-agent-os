#!/usr/bin/env python3
"""Keeps him at the speed that was asked for, going and turning. drive_to.py asks ten times a second.

The same stick moves him fast on smooth concrete, slowly over a cable, and not at all while a caster turns round. So the stick is what
should do it (forward), plus a share of what is missing now (P), plus what has been missing for a while (I). There is no D: he is
seen late and a little roughly, and tried with that it made him swing more, not less.

A wheelchair base brakes whenever it stands, and the stick must be held for two seconds and more until that brake is open and he rolls (see
BRAKE.md). So from a stop the stick begins low and winds up slowly, without a gap: when the brake opens he rolls slower than he is meant to, and
gets faster from there. It goes above what the speed takes only when he still stands after OPEN_S. All of it is slow on purpose: to reach his
speed late does no harm, to overshoot does, for his eyes are late.

Going and turning are apart. Turning is measured by the motion sensor, twenty times a second. Going is measured by the laser scanner or
the cameras, five to fifteen times a second. While nothing measures it, the stick stays what it should be and nothing is added up.
Python 3.6 compatible, no other packages needed. Test: test_pid.py
"""
import collections
import math

SPAN_S = 0.9                # the speed is measured over so long: a busy TX1 has news only two or three times a second
LEAST_S = 0.25
OLD_S = 1.0                 # no news for so long: he stands, or nobody measures it
P, I = 0.15, 0.3            # shares of the full stick for being off by full speed, at once and for each second. More swings when he sees it 0.8 s late
MOST = 2.5                  # so many times the usual stick at most, on a rough floor
START_S = 0.8               # then he gets going: that is no being held up
OPEN_S = 6.0                # from a stop: so long never more than BELOW of what the speed takes. His brake opens meanwhile
BELOW = 0.85
LOW = 0.5                   # and so much of it at least
STANDS = 0.12               # less than this part of the speed asked for is standing
STOPS_S = 1.0               # and after so long of it his brake is closed again
CLIMBS = 0.05               # of the stick, for each second that he stands
EASES = 0.8                 # if it took more than the speed itself, so much of it is left once he moves


def gear(ahead, across, pace, top):
    """(forward, turn, speed setting) for a push that may be more than the whole stick at setting 0: the lowest setting that gives it. pace: simulator.pace"""
    size = max(abs(ahead), abs(across))
    dial = next((d for d in range(top + 1) if size * pace(0) <= pace(d) + 1e-9), top)
    k = pace(0) / pace(dial)
    return max(-1.0, min(1.0, ahead * k)), max(-1.0, min(1.0, across * k)), dial


class Speed(object):
    """One of the two."""

    def __init__(self):
        self.rows, self.sum, self.asked, self.at, self.since = collections.deque(), 0.0, 0.0, None, None
        self.rolls, self.stood, self.push = False, None, 0.0    # whether he was seen to get going; since when he stands again; the last answer
        self.base = 0.0                 # where he begins at least when he came to a stop although he was pushed
        self.fast = None                # how fast he is, a second, None if that isn't known

    def rest(self):
        self.rows.clear()
        self.sum, self.asked, self.at, self.since, self.fast = 0.0, 0.0, None, None, None
        self.rolls, self.stood, self.push, self.base = False, None, 0.0, 0.0

    def begins(self, now):
        """His brake is open already, for he comes out of another move: no start is needed."""
        self.rest()
        self.rolls, self.since = True, now

    def saw(self, now, total):
        """total: all that he was measured to go, or turn."""
        rows = self.rows
        if rows and now - rows[-1][0] > 2.0:
            rows.clear()
        if not rows or total != rows[-1][1] or now - rows[-1][0] > OLD_S:
            rows.append((now, total))
        while len(rows) > 2 and now - rows[1][0] >= SPAN_S:
            rows.popleft()
        took = rows[-1][0] - rows[0][0]
        self.fast = (rows[-1][1] - rows[0][1]) / took if took >= LEAST_S else None

    def stick(self, now, want, full, known=True, least=0.0, start=0.0, limit=1.0, cap=1.0, starts=True):
        """The stick for this speed, -limit..limit. want: the part of full (a second) that is asked for. known: whether what was seen counts.
        start: where he begins from a stop. limit: more than 1 allows a higher speed setting, see gear(). cap: the most once he rolls.
        starts: whether this one has to open his brake. Else the other one does, and this only steers."""
        dt = 0.0 if self.at is None else min(0.3, max(0.0, now - self.at))
        self.at = now
        if abs(want) < 0.005 or full <= 0:
            self.sum, self.asked, self.since = 0.0, 0.0, None
            self.rolls, self.stood, self.push, self.base = False, None, 0.0, 0.0
            return 0.0
        if want * self.asked < 0:
            self.sum, self.since, self.rolls, self.stood, self.base = 0.0, None, False, None, 0.0        # the other way is another matter
        if self.since is None:
            self.since = now
        # What is asked for now shows a moment later. Else each start would count as being held up
        self.asked += (want - self.asked) * min(1.0, dt / 0.4)
        size, sign = abs(want), 1.0 if want > 0 else -1.0
        floor = min(1.0, max(least, size * LOW))
        seen = known and self.fast is not None
        stands = seen and self.fast * sign < STANDS * size * full
        if starts:
            self.stood = None if not stands else self.stood if self.stood is not None else now
            if self.rolls and stands and now - self.stood > STOPS_S:
                self.rolls, self.since, self.base = False, now, abs(self.push)      # on from where the stick is
            elif not self.rolls and seen and not stands:
                self.rolls, self.since = True, now
                self.sum = min(abs(self.push), max(size, EASES * abs(self.push))) - size         # on from there, without a jump
            if not self.rolls:
                out = max(least, min(size, max(start, self.base))) + CLIMBS * (now - self.since)
                if not stands or now - self.since < OPEN_S:
                    out = min(out, max(BELOW * size, least, self.base))
                out = min(limit, out)
                if self.push * sign > 0 and stands and now - self.since >= OPEN_S:
                    out = min(out, abs(self.push) + CLIMBS * max(dt, 0.01) * 2)         # no step up when that time is over
                self.push = sign * out
                return self.push
        top = max(floor, min(1.0, cap, max(least, size * MOST)))
        out = size + self.sum
        if seen:
            off = (self.asked - self.fast / full) * sign
            if off < 0 or now - self.since > START_S:
                out += P * off
            # Not while the stick can't do more, or everything would come out at once when he gets free
            if (off < 0 or now - self.since > START_S) and not (out >= top and off > 0 or out <= floor and off < 0):
                self.sum = max(LOW * size - size, min((MOST - 1.0) * size + least, self.sum + I * off * dt))
        self.push = sign * max(floor, min(top, out))
        return self.push
