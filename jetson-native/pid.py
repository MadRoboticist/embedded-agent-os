#!/usr/bin/env python3
"""Keeps him at the speed that was asked for, going and turning. drive_to.py asks ten times a second.

The same stick moves him fast on smooth concrete, slowly over a cable, and not at all while a caster turns round. So the stick is what
should do it (forward), plus a share of what is missing now (P), plus what has been missing for a while (I). There is no D: he answers
the stick a third of a second late, and what measures him is a little rough, so D would mostly push against noise.

Going and turning are apart. Turning is measured by the motion sensor, twenty times a second. Going is measured by the laser scanner or
the cameras, five to fifteen times a second. While nothing measures it, the stick stays what it should be and nothing is added up.
When he doesn't move at all, the stick grows steadily until he does, whatever was asked for: how much it takes to get him going depends on
the floor, the casters and his battery. Once he moves he needs less. It may grow past 1.0, the whole stick: gear() makes a higher speed setting of that.
Python 3.6 compatible, no other packages needed. Test: test_pid.py
"""
import collections
import math

SPAN_S = 0.45               # the speed is measured over so long
LEAST_S = 0.25
OLD_S = 0.35                # no news for so long: nobody measures it
P, I = 0.35, 1.2            # shares of the full stick for being off by full speed, at once and for each second
MOST = 2.5                  # so many times the usual stick at most, on a rough floor
START_S = 0.8               # his brake opens and he gets going: that is no being held up
BLIND_S = 2.0               # the same while nothing tells whether he moves: mostly the cameras see it a little later
LOW = 0.5                   # and so much of it at least
STANDS = 0.12               # less than this part of the speed asked for is standing
GROWS = 0.5                 # of the stick, for each second that he stands
EASES = 0.7                 # and so much of it is left once he moves
UNSEEN = 1.0                # not more than this while nothing tells whether he moves


def gear(ahead, across, pace, top):
    """(forward, turn, speed setting) for a push that may be more than the whole stick at setting 0: the lowest setting that gives it. pace: simulator.pace"""
    size = max(abs(ahead), abs(across))
    dial = next((d for d in range(top + 1) if size * pace(0) <= pace(d) + 1e-9), top)
    k = pace(0) / pace(dial)
    return max(-1.0, min(1.0, ahead * k)), max(-1.0, min(1.0, across * k)), dial


class Speed(object):
    """One of the two."""

    def __init__(self, took=0.0):
        self.took = took                # what it took to get him going the last times: then he needn't begin from nothing
        self.rows, self.sum, self.asked, self.at, self.since = collections.deque(), 0.0, 0.0, None, None
        self.stood, self.reach, self.push = None, 0.0, 0.0      # since when he stands; what it took to get him going; the last answer
        self.fast = None                # how fast he is, a second, None if that isn't known

    def rest(self):
        self.rows.clear()
        self.sum, self.asked, self.at, self.since, self.fast = 0.0, 0.0, None, None, None
        self.stood, self.reach, self.push = None, 0.0, 0.0

    def saw(self, now, total):
        """total: all that he was measured to go, or turn."""
        rows = self.rows
        if rows and now - rows[-1][0] > 1.0:
            rows.clear()
        if not rows or total != rows[-1][1] or now - rows[-1][0] > OLD_S:
            rows.append((now, total))
        while len(rows) > 2 and now - rows[1][0] >= SPAN_S:
            rows.popleft()
        took = rows[-1][0] - rows[0][0]
        self.fast = (rows[-1][1] - rows[0][1]) / took if took >= LEAST_S else None

    def stick(self, now, want, full, known=True, least=0.0, limit=1.0, still=None, starts=True):
        """The stick for this speed, -limit..limit. want: the part of full (a second) that is asked for. known: whether what was seen counts.
        limit: more than 1 allows a higher speed setting, see gear(). still: whether he stands by the shaking of his wheels, None if that can't tell.
        starts: whether this one has to get him going. Else the other one does, and this only steers."""
        dt = 0.0 if self.at is None else min(0.3, max(0.0, now - self.at))
        self.at = now
        if abs(want) < 0.005 or full <= 0:
            self.sum, self.asked, self.since = 0.0, 0.0, None
            self.stood, self.reach, self.push = None, 0.0, 0.0
            return 0.0
        if want * self.asked < 0:
            self.sum, self.since, self.stood, self.reach = 0.0, None, None, 0.0        # the other way is another matter
        if self.since is None:
            self.since = now
        # What is asked for now shows a moment later. Else each start would count as being held up
        self.asked += (want - self.asked) * min(1.0, dt / 0.4)
        size, sign = abs(want), 1.0 if want > 0 else -1.0
        floor = min(1.0, max(least, size * LOW))
        seen = known and self.fast is not None
        stands = self.fast * sign < STANDS * size * full if seen else still is not False
        if starts and stands and now - self.since > (START_S if seen or still else BLIND_S):
            if self.stood is None:
                self.stood, self.reach = now, max(self.reach, 0.8 * self.took)
            most = max(least, limit if seen or still else min(limit, UNSEEN))
            self.reach = max(self.reach, min(most, max(abs(self.push), floor) + GROWS * dt))
            self.reach = min(self.reach, most)
            self.sum = max(self.sum, self.reach - size)
            self.push = sign * max(floor, min(most, size + self.sum))
            return self.push
        if self.stood is not None:              # there he goes
            self.stood = None
            if seen or still is False:
                self.took = abs(self.push) if not self.took else (self.took + abs(self.push)) / 2.0
            self.sum = max(0.0, EASES * abs(self.push) - size)
        top = max(self.reach, min(1.0, max(least, size * MOST)))
        out = size + self.sum
        if known and self.fast is not None:
            off = (self.asked - self.fast / full) * sign
            if off < 0 or now - self.since > START_S:
                out += P * off
            # Not while the stick can't do more, or everything would come out at once when he gets free
            if (off < 0 or now - self.since > START_S) and not (out >= top and off > 0 or out <= floor and off < 0):
                self.sum = max(LOW * size - size, min(max((MOST - 1.0) * size + least, self.reach - size), self.sum + I * off * dt))
        self.push = sign * max(floor, min(top, out))
        return self.push
