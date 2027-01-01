#!/usr/bin/env python3
"""
Where he is by all that tells how he moves, together: an extended Kalman filter over the wheels, the laser scanner, the depth camera, both
driving cameras and the motion sensor.

  - It keeps how far he has gone and turned, how fast he does, and how much stronger or weaker his wheels are than expected (which is what makes it
    an extended one). What the wheels are told carries it on, and everything measured puts it right, each counting by how exact it is.
  - Every sensor counts from a place of its own and drifts off slowly. That difference is part of the state, so none has to be right from the start,
    one may pause and come back, and what two of them say is not counted as if it were one.
  - Pictures come late, those of the depth camera by half a second and more. Each measurement goes in at the moment it was taken, and all since then
    is worked out again.
  - What doesn't fit at all is left out. And whoever says that he stands while he is told to drive must have shown before that it sees him move
    (Proof): a camera above bare concrete is always very sure that he stands.
  - Whoever sees only a part of a move, or too much, is no better: a scanner that follows the line where it meets the floor tells three quarters of it,
    each time so little less that nothing seems odd. So they are compared with each other over longer pieces (Pairs), and who disagrees with
    the others isn't counted until it agrees again. What it said in the last seconds is taken back.

It only tells the map where he is. It has no say in how he drives.
Python 3.6 compatible. Test: test_fusion.py
"""
import collections
import math
import threading

import numpy as np

import motion

KEEP_S = 3.0                    # a measurement that comes later than that is no use
GATE = 4.0                      # so many times as far off as it should be: left out
LASTS_S = 1.5                   # what was measured so long ago still says that he is seen
STEP_S = 0.25                   # nothing is carried on by more at once
SENSORS = "laser", "along", "depth", "cameras", "back", "gyro"
#                    way: noise in m, share it drifts; turn: noise in radians, share
EXACT = {"laser": (0.012, 0.02, 0.004, 0.015), "along": (0.025, 0.03, None, None), "depth": (0.02, 0.03, 0.006, 0.03), "cameras": (0.012, 0.06, 0.01, 0.04),
         "back": (0.012, 0.06, 0.01, 0.04), "gyro": (None, None, 0.003, 0.01)}

HELD_H, HELD_FADE = 0.1, 1.0     # radians that all together may differ from what the motion sensor has felt; and the turn after which a difference counts a third
LATER = "laser", "along", "depth"        # those measure the way: once they are seen to follow him, what they said right before counts, too


class Proof(object):
    """Who may say that he stands while he is told to move. want: how far he should have moved in the time that this one tells about."""
    def __init__(self, least, seen, fade, patience, share=0.35):
        self.least, self.seen, self.fade, self.patience, self.share = least, seen, fade, patience, share
        self.did, self.want, self.alone, self.free = [dict((k, 0.0) for k in SENSORS) for _ in range(4)]
        self.proven, self.moved = dict((k, False) for k in SENSORS), {}
        self.said = {}                          # when each of them told anything

    def step(self, who, did, want, at, rolls):
        """True if it may be believed. rolls: whether he shakes as he does on his wheels, None if that can't tell."""
        self.said[who] = at
        if abs(want) < 1e-4:
            self.free[who] = 0.95 * self.free[who] + did        # somebody pushes him: that is seen just as well
            if abs(self.free[who]) > 2 * self.seen:
                self.proven[who], self.alone[who] = True, 0.0
            return self.proven[who]
        self.free[who] = 0.0
        k, way = math.exp(-abs(want) / self.fade), 1 if want > 0 else -1
        self.did[who], self.want[who] = self.did[who] * k + did * way, self.want[who] * k + abs(want)
        if self.did[who] >= max(self.seen, self.share * self.want[who]):
            self.proven[who], self.alone[who], self.moved[who] = True, 0.0, at
        elif self.want[who] >= self.least:
            self.alone[who] += abs(want)
            others = [o for o, t in self.moved.items() if o != who and at - t < 1.0 and not self.alone[o]] if self.alone[who] > self.least else []
            same = [o for o in self.did if o != who and self.proven[o] and self.alone[o] > 0]
            if self.proven[who] and (others or rolls or self.alone[who] > self.patience * (3 if same else 1)):
                self.proven[who] = False
        return self.proven[who] or self._all_stand(at, rolls)

    def _all_stand(self, at, rolls):
        """Nobody sees him move, though he should have long ago, and he doesn't shake as he does on his wheels: then he does stand, also if none of them has shown yet that it
        can see him move, as after a start. One alone may be fooled, and the floor camera and the laser scanner by the same bare floor."""
        now = [k for k in self.did if k != "gyro" and at - self.said.get(k, -99.0) < 1.0]
        if rolls or any(at - t < 1.0 for t in self.moved.values()):
            return False
        stand = [k for k in now if self.want[k] >= self.least and self.did[k] < max(self.seen, self.share * self.want[k])]
        return len(stand) == len(now) and len(stand) >= (2 if "depth" in stand else 3)

    def begin(self):
        """He is told to move the other way, or after a rest: what was before says nothing about this."""
        for d in (self.did, self.want, self.alone):
            for k in d:
                d[k] = 0.0
        self.moved, self.said = {}, {}


class Pairs(object):
    """Compares what two sensors saw of the same moments, for the way (0) or the turn (1), and says who must be wrong."""
    ORDER = "along", "depth", "back", "cameras", "laser", "gyro"         # the slowest first: the others are asked about its moments
    LEAST, FADE = (0.15, 0.4), (0.4, 1.0)                       # metres and radians: from so much on it tells something; and what it forgets by
    PART, BIT = {"cameras": 0.15, "back": 0.15}, (0.04, 0.02)     # how much of it they may differ: a camera guesses the distance
    WAIT_S, LONELY_S = 1.2, 20.0

    def __init__(self, c):
        self.c, self.sums, self.open, self.bad, self.news = c, {}, [], set(), {}
        self.logs = dict((k, collections.deque(maxlen=120)) for k in SENSORS)

    def heard(self, name, was, at, did):
        """This one moved by did since was. was None: nobody knows since when."""
        log = self.logs[name]
        if was is None or not log or abs(log[-1][0] - was) > 1e-6:
            log.clear()
            log.append((was if was is not None else at, 0.0))
        if was is None:
            return
        log.append((at, log[-1][1] + did))
        self.open += [(name, other, was, at, did) for other in self.ORDER[self.ORDER.index(name) + 1:]]

    def _between(self, name, a, b):
        """What this one has counted between two moments, None if it didn't watch all of it, False if that isn't known yet."""
        log = self.logs[name]
        if not log or log[0][0] > a + 1e-6:
            return None
        if log[-1][0] < b - 1e-6:
            return False
        out, (t0, v0) = [], log[0]
        for t, v in log:
            while len(out) < 2 and t >= (a, b)[len(out)] - 1e-6:
                x = (a, b)[len(out)]
                out.append(v if t <= t0 else v0 + (v - v0) * min(1.0, max(0.0, (x - t0) / (t - t0))))
            t0, v0 = t, v
        return out[1] - out[0]

    def judge(self, now, wheels):
        """wheels(a, b): how far they should have taken him. Returns those who are wrong and weren't before."""
        keep = []
        for name, other, was, at, did in self.open:
            its = self._between(other, was, at)
            if its is False and now - at < self.WAIT_S:
                keep.append((name, other, was, at, did))
            if its is None or its is False:
                continue
            s = self.sums.setdefault((name, other), [0.0, 0.0, 0.0, 1.0])
            k = math.exp(-max(abs(did), abs(its)) / self.FADE[self.c])
            w = wheels(was, at)                             # left and right must not make up for each other
            s[3] = s[3] if abs(w) < 1e-4 else 1.0 if w > 0 else -1.0
            s[:3] = [v * k + d * s[3] for v, d in zip(s, (did, its, w))]
            self.news[name] = self.news[other] = now
        self.open = keep
        fits, not_ = {}, []
        for (a, b), (x, y, w, _) in self.sums.items():
            far = max(abs(x), abs(y))
            part = 0.07 if b == "gyro" else max(self.PART.get(a, 0.1), self.PART.get(b, 0.1))
            if abs(x - y) > part * far + self.BIT[self.c]:
                if far >= self.LEAST[self.c]:
                    not_.append((a, b, x, y, w))
            elif far >= 0.6 * self.LEAST[self.c]:
                fits.setdefault(a, set()).add(b)
                fits.setdefault(b, set()).add(a)
        bad = set()
        for a, b, x, y, w in not_:
            na, nb = len(fits.get(a, ())), len(fits.get(b, ()))
            if b == "gyro":                     # that one feels his turns: nothing in view fools it
                bad.add(a)
            elif na != nb:
                bad.add(a if na < nb else b)
            elif min(abs(x - w), abs(y - w)) < 0.15 * abs(w) and max(abs(x - w), abs(y - w)) > 0.3 * abs(w):
                bad.add(a if abs(x - w) > abs(y - w) else b)
            else:                               # what is wrong mostly goes along with him, and so it sees less
                bad.add(a if abs(x) < abs(y) else b)
        # It counts again once it agrees with somebody, or when there is nobody left to compare it with
        bad |= set(k for k in self.bad if not fits.get(k, set()) - self.bad and now - self.news.get(k, -99.0) < self.LONELY_S)
        new, self.bad = bad - self.bad, bad
        return new


class Channel(object):
    """One Kalman filter: how far, how fast, the logarithm of how much stronger the wheels are, and where each sensor counts from."""
    N = 3 + len(SENSORS)

    def __init__(self, rough, still, unknown, drift):
        self.rough, self.still, self.unknown, self.drift = rough, still, unknown, drift     # how much his speed may change by itself: as a share of what he is told, at a stop, and if nobody knows what he is told
        self.x, self.P = np.zeros(self.N), np.zeros((self.N, self.N))
        self.P[1, 1], self.P[2, 2] = 0.01 ** 2, 0.2 ** 2
        self.odd = 0.0                          # whether what is measured is off to the same side again and again: then something pushes or holds him

    def predict(self, dt, aim, k, known, young):
        x, F = self.x, np.eye(self.N)
        push = aim * math.exp(x[2])
        v = x[1] + (push - x[1]) * k
        F[1, 1], F[1, 2] = 1 - k, push * k
        F[0, 1], F[0, 2] = dt * (2 - k) / 2, dt * push * k / 2
        x[0] += (x[1] + v) / 2 * dt
        x[1] = v
        P = F.dot(self.P).dot(F.T)
        P[1, 1] += (self.rough * abs(aim) * (3 if young else 1) + (self.still if known else self.unknown)
                    + self.unknown * min(1.5, max(0.0, abs(self.odd) - 0.7))) ** 2 * dt
        if aim:
            P[2, 2] = min(0.5 ** 2, P[2, 2] + 0.03 ** 2 * dt)
        elif known:                             # how he rolls to a stop, or is pushed, says next to nothing about how strong his wheels are
            P[2, :] *= 0.3
            P[:, 2] *= 0.3
            P[2, 2] /= 0.09
        gone = abs(v) * dt
        for i, s in enumerate(self.drift):
            P[3 + i, 3 + i] += s * s * gone + 1e-9
        self.P = P

    def _row(self, i, lag):
        """What sensor i should count now: a measurement a little older than this moment is behind by what he did since."""
        h = np.zeros(self.N)
        h[0], h[1], h[3 + i] = 1.0, -lag, 1.0
        return h

    def begin(self, i, z, r, lag):
        """From here on that sensor counts: only where from is new."""
        h = self._row(i, lag)
        h[3 + i] = 0.0
        self.x[3 + i] = z - h.dot(self.x)
        self.P[3 + i, :] = self.P[:, 3 + i] = 0.0
        c = -self.P.dot(h)
        self.P[3 + i, :] = self.P[:, 3 + i] = c
        self.P[3 + i, 3 + i] = h.dot(self.P).dot(h) + r * r

    def update(self, i, z, r, lag, force=False):
        """False if that can't be: then nothing changes."""
        h = self._row(i, lag)
        off, p = z - h.dot(self.x), self.P.dot(h)
        s = h.dot(p) + r * r
        if off * off > GATE * GATE * s:
            if not force:
                return False
            u = np.zeros(self.N)                # it says so again: then he does move otherwise than thought, and has gone farther because he is faster
            u[0], u[1] = off, off / max(2 * lag, 0.3)
            self.P = self.P + np.outer(u, u)
            p = self.P.dot(h)
            s = h.dot(p) + r * r
        self.odd = 0.8 * self.odd + 0.2 * max(-GATE, min(GATE, off / math.sqrt(s)))
        self.x = self.x + p * (off / s)
        self.x[2] = min(0.9, max(-0.9, self.x[2]))
        P = self.P - np.outer(p, p) / s
        self.P = (P + P.T) / 2
        return True

    def keep(self):
        return self.x.copy(), self.P.copy(), self.odd

    def back(self, kept):
        self.x, self.P, self.odd = kept[0].copy(), kept[1].copy(), kept[2]


class Tap(object):
    """Counts how far one sensor has seen him go and turn. read() -> (when, (right, forward, turn) from where it began, whether the way is known, how
    often it was interrupted), or None."""
    def __init__(self, name, read):
        self.name, self.read, self.i = name, read, SENSORS.index(name)
        self.last, self.way, self.turn, self.breaks = None, 0.0, 0.0, None

    def new(self):
        """(when, when the last one was or None if it was interrupted, metres ahead since then, to the right, radians, whether the way is known), or None."""
        got = self.read()
        if got is None:
            self.last = None
            return None
        at, pose, sure, breaks = got
        was, self.last = self.last, (at, tuple(pose), breaks)
        if was is not None and at <= was[0] and breaks == was[2]:
            self.last = was
            return None
        if was is None or was[2] != breaks or at - was[0] > KEEP_S and self.name != "laser":
            return at, None, 0.0, 0.0, 0.0, sure
        dx, dy, turn = pose[0] - was[1][0], pose[1] - was[1][1], pose[2] - was[1][2]
        h = was[1][2] + turn / 2
        ahead, side = dx * math.sin(h) + dy * math.cos(h), dx * math.cos(h) - dy * math.sin(h)
        self.way, self.turn = self.way + ahead, self.turn + turn
        return at, was[0], ahead, side, turn, sure


class Node(object):
    __slots__ = ("t", "dt", "aim", "k", "known", "young", "v", "w", "marks", "kept", "pose", "sides")


class Fusion(object):
    """taps: [Tap]. rolls() -> whether he shakes as he does on his wheels, or None."""
    def __init__(self, taps, rolls=lambda: None, exact=lambda name: None):
        self.taps, self.rolls, self.exact = taps, rolls, exact
        self._lock = threading.RLock()
        self.go = Channel(0.3, 0.03, 0.4, [EXACT[k][1] or 0.0 for k in SENSORS])
        self.turn = Channel(0.5, 0.05, 0.8, [EXACT[k][3] or 0.0 for k in SENSORS])
        self.nodes = collections.deque()
        self.base = self._node(None)
        self.out = (0.0, 0.0, 0.0)              # his place as it was told last
        self.on = [dict((k, False) for k in SENSORS) for _ in range(2)]         # who is counted now, for the way and for the turn
        self.no = [dict((k, 0) for k in SENSORS) for _ in range(2)]             # how often in a row it didn't fit
        self.used = [{}, {}]                    # when each was counted last
        self.left_out = dict((k, 0) for k in SENSORS)
        self.proof = Proof(0.12, 0.04, 0.4, 0.5), Proof(0.12, 0.03, 0.4, 0.4)
        self.pairs = Pairs(0), Pairs(1)
        self.fooled = dict((k, 0) for k in SENSORS)             # how often the others have shown one to be wrong
        self._aim, self._turned_to, self._since = (0.0, 0.0), 0.0, 0.0
        self.odd = {}
        self.held = 0                           # how often the motion sensor has put his direction right, see _hold()
        self._felt = None                       # (its breaks, what it had counted then), and how far what was told differs from it since
        self._beside = 0.0
        self.late = dict((k, []) for k in LATER)    # what each said while it wasn't believed yet: (when, what it counted)

    def _node(self, t):
        n = Node()
        n.t, n.dt, n.aim, n.k, n.known, n.young, n.v, n.w, n.marks, n.sides = t, 0.0, (0.0, 0.0), 1.0, True, False, 0.0, 0.0, [], {}
        n.kept, n.pose = (self.go.keep(), self.turn.keep()), (0.0, 0.0, 0.0)
        return n

    # ------------------------------------------------------------- one step

    def tick(self, now, parts):
        """parts: [(seconds, (metres a second, radians a second) that he is told, how much of the difference to that is gone by the end, whether it is known
        what he is told, the speeds that the wheels alone would have by now)], up to now. Returns (right, forward, turn) since the last answer, how far
        that may be off: way and turn, whether he was seen to go so far, and who told most of it."""
        with self._lock:
            t = now - sum(p[0] for p in parts)
            if self.base.t is None:
                self.base.t = t
            first = None
            for dt, aim, k, known, wheels in parts:
                t += dt
                if dt <= 0:
                    continue
                if any(abs(a - b) > 0.3 * max(abs(a), abs(b)) + 1e-6 for a, b in zip(aim, self._aim)):
                    if aim[0] * self._aim[0] <= 0 and aim[0]:
                        self.proof[0].begin()
                    if aim[1] * self._aim[1] <= 0 and aim[1]:
                        self.proof[1].begin()
                    self._aim, self._since = aim, t - dt
                n = self._node(t)
                n.dt, n.aim, n.k, n.known, n.young, (n.v, n.w) = min(dt, STEP_S), aim, k, known, t - self._since < 1.0, wheels
                self.nodes.append(n)
                first = first if first is not None else len(self.nodes) - 1
            for tap in self.taps:
                i = self._heard(tap, now)
                first = i if first is None or i is not None and i < first else first
            for c, p in enumerate(self.pairs):
                for name in p.judge(now, lambda a, b: self._by_wheels(c, a, b)):
                    self.fooled[name] += 1
                    self.on[c][name] = False
                    for i, n in enumerate(self.nodes):          # what it has said lately, too
                        some = [m for m in n.marks if not (m[0] == c and m[6] == name)]
                        if len(some) != len(n.marks):
                            n.marks, first = some, i if first is None else min(first, i)
                        if c == 0:
                            n.sides.pop(name, None)
            if first is not None:
                self._again(first)
            while len(self.nodes) > 1 and self.nodes[0].t < now - KEEP_S:
                self.base = self.nodes.popleft()
            return self._hold(now, self._answer(now))

    def _heard(self, tap, now):
        """Something new from one sensor. Returns the first step that has to be worked out again."""
        got, name = tap.new(), tap.name
        if got is None:
            if tap.last is None:
                self.on[0][name] = self.on[1][name] = False
            return None
        at, was, ahead, side, turn, sure = got
        last = self.nodes[-1] if self.nodes else self.base
        if at < now - KEEP_S + 0.2 or not self.nodes:
            if at < now - KEEP_S + 0.2 and max(abs(last.aim[0]), abs(last.aim[1])) > 0:
                self.on[0][name] = self.on[1][name] = False
            return None
        i = next((i for i, n in enumerate(self.nodes) if n.t >= at - 1e-6), len(self.nodes) - 1)
        node, early = self.nodes[i], None
        for c, (did, z) in enumerate(((ahead, tap.way), (turn, tap.turn))):
            noise = EXACT[name][2 * c]
            if noise is None:
                continue
            late = self.late.get(name) if c == 0 else None
            if late is not None and (was is None or not sure):
                late[:] = []
            if c == 0 and not sure:
                self.on[0][name] = False
                continue
            self.pairs[c].heard(name, was, at, did)
            fine = True
            if was is not None and name != "gyro":      # that one feels it: nothing in view can fool it
                want = self._expected(c, name, was, at)
                fine = self.proof[c].step(name, did, want, at, self.rolls() if c == 0 else None)
            fine = fine or max(abs(node.aim[c]), abs(last.aim[c])) < 0.001 and abs((node.v, node.w)[c]) < (0.02, 0.04)[c]
            if not fine or name in self.pairs[c].bad:
                self.on[c][name] = False
                if late is not None:
                    late[:] = [m for m in late if m[0] > at - KEEP_S] + [(at, z)] if not fine and name not in self.pairs[c].bad else []
                continue
            if late and self.proof[0].moved.get(name) != at:
                late[:] = []                    # it is believed because he rests. That doesn't show that it can see him roll
            if late:
                # It has said that he stands, and nobody believed it. Now it is seen that it does follow him: so he did stand, his brake was still opening
                back = self._later(tap.i, name, noise, late)
                early, self.on[0][name] = back if early is None else min(early, back), True
                late[:] = []
            node.marks.append([c, tap.i, z, noise, node.t - at, was is None or not self.on[c][name], name, 0])
            self.on[c][name] = True
            self.used[c][name] = at
            if c == 0 and name == "laser" and was is not None:
                # His wheels don't go sideways. Only somebody who pushes him can do that
                most = 0.15 * abs(ahead) + 0.03 * abs(turn) if last.known and max(abs(last.aim[0]), abs(last.aim[1])) > 0.001 else 1.0
                node.sides[name] = max(-most, min(most, side))
        return early if early is not None else i if node.marks else None

    def _later(self, i, name, noise, late):
        """Puts in what that sensor has said before. Returns the first step that it is about."""
        first, k = None, 0
        for at, z in late:
            while k < len(self.nodes) - 1 and self.nodes[k].t < at - 1e-6:
                k += 1
            self.nodes[k].marks.append([0, i, z, noise, self.nodes[k].t - at, first is None, name, 0])
            first = k if first is None else first
        return first

    def _expected(self, c, name, since, until):
        """How far he should have gone or turned meanwhile: by the wheels, and the turn by the motion sensor if that is there."""
        if c == 1 and name != "gyro":
            tap = next((q for q in self.taps if q.name == "gyro"), None)
            got = tap.between(since, until) if tap is not None and hasattr(tap, "between") else None
            if got is not None:
                return got
        return self._by_wheels(c, since, until)

    def _by_wheels(self, c, since, until):
        out = 0.0
        for n in self.nodes:
            if n.t > since and n.t - n.dt < until and n.known:
                out += (n.v, n.w)[c] * (min(n.t, until) - max(n.t - n.dt, since))
        return out

    def _again(self, first):
        """Everything from that step on."""
        was = self.nodes[first - 1] if first > 0 else self.base
        self.go.back(was.kept[0])
        self.turn.back(was.kept[1])
        x, y, h = was.pose
        for n in list(self.nodes)[first:]:
            d0, h0 = self.go.x[0], self.turn.x[0]
            self.go.predict(n.dt, n.aim[0], n.k, n.known, n.young)
            self.turn.predict(n.dt, n.aim[1], n.k, n.known, n.young)
            for m in n.marks:
                c, i, z, r, lag, begins, name, state = m
                f = (self.go, self.turn)[c]
                if begins:
                    f.begin(i, z, r, lag)
                elif state == 2 or not f.update(i, z, r, lag, state == 1):
                    if state == 0:                  # the first time: decided once
                        self.no[c][name] += 1
                        self.left_out[name] += 1
                        m[7] = 1 if self.no[c][name] >= 2 else 2
                        if m[7] == 1:
                            f.update(i, z, r, lag, True)
                            self.no[c][name] = 0
                    if m[7] == 2:
                        f.begin(i, z, r, lag)       # it goes on from there
                elif state == 0:
                    self.no[c][name] = 0
                    m[7] = 3                        # it fitted: it stays in, whatever comes later
            way, turn = self.go.x[0] - d0, self.turn.x[0] - h0
            x, y, h = motion.add((x, y, h), (math.sin(turn / 2) * way + sum(n.sides.values()), math.cos(turn / 2) * way, turn))
            n.pose, n.kept = (x, y, h), (self.go.keep(), self.turn.keep())

    def _gyro(self):
        return next((q for q in self.taps if q.name == "gyro" and hasattr(q, "counted")), None)

    def _hold(self, now, got):
        """A turn that the motion sensor didn't feel wasn't one, and what it felt he has turned: also when this program came too late to count it (then
        what was measured meanwhile is lost), or when the shape of the room fitted turned away and nothing else told. Only small differences are left
        to the others: they know better how much it drifts."""
        tap = self._gyro()
        felt = tap.counted(now) if tap is not None else None
        if felt is None or self._felt is None or felt[0] != self._felt[0]:
            self._felt, self._beside = felt, 0.0
            return got
        d, off, hoff = got[0], got[1], got[2]
        went, self._felt = felt[1] - self._felt[1], felt
        self._beside = self._beside * math.exp(-abs(went) / HELD_FADE) + d[2] - went
        if abs(self._beside) <= HELD_H:
            return got
        right, self._beside = self._beside, 0.0
        self.held += 1
        share = (self.exact("gyro") or EXACT["gyro"][2:])[1] or EXACT["gyro"][3]
        return ((d[0], d[1], d[2] - right), off, share * abs(d[2] - right) + 0.02) + tuple(got[3:])

    def _share(self, c, now, wheels):
        """How much of a move may be wrong, by all that count now together."""
        got = [self.exact(k)[c] if self.exact(k) else EXACT[k][2 * c + 1] for k, on in self.on[c].items() if on and now - self.used[c].get(k, -99.0) < LASTS_S]
        return 1.0 / math.sqrt(sum(1.0 / max(0.005, s) ** 2 for s in got) + 1.0 / wheels ** 2)

    wheels = (0.2, 0.25)                        # how far off they are by themselves

    def _answer(self, now):
        here, last = (self.nodes[-1] if self.nodes else self.base).pose, self.nodes[-1] if self.nodes else self.base
        d = motion.Motion._from(self.out, here)
        fresh = [[k for k in SENSORS if self.on[c][k] and now - self.used[c].get(k, -99.0) < LASTS_S] for c in (0, 1)]
        by = next((k for k in ("along", "laser", "depth", "cameras", "back") if k in fresh[0]), None) or ("gyro" if fresh[1] else "wheels")
        by = "camera" if by in ("cameras", "back") else "laser" if by == "along" else by
        saw = bool(fresh[0])
        if not last.aim[0] and not last.aim[1] and math.hypot(d[0], d[1]) < 0.004 and abs(d[2]) < 0.004:
            return (0.0, 0.0, 0.0), 0.0, 0.0, saw, by       # standing, he doesn't tremble about. It isn't lost
        self.out = here
        way, turn = math.hypot(d[0], d[1]), abs(d[2])
        return d, self._share(0, now, self.wheels[0]) * way + 0.01 * turn, self._share(1, now, self.wheels[1]) * turn + 0.005 * way, saw, by

    # ------------------------------------------------------------- for those who want to know

    def rel(self, at):
        """How he stood at that time, from the place that was told last, or None."""
        with self._lock:
            got, tap = self._rel(at), self._gyro()
            felt = tap.between(at, self.nodes[-1].t) if got is not None and tap is not None and self.nodes and at < self.nodes[-1].t else None
            return got if felt is None or abs(got[2] + felt) <= HELD_H / 2 else (got[0], got[1], -felt)

    def until(self):
        """The moment up to which his moves are counted."""
        with self._lock:
            return self.nodes[-1].t if self.nodes else float("inf")

    def _rel(self, at):
        with self._lock:
            if self.base.t is None or at < self.base.t - 0.05:
                return None
            was = self.base
            for n in self.nodes:
                if n.t >= at:
                    k, d = (at - was.t) / max(1e-6, n.t - was.t), motion.Motion._from(was.pose, n.pose)
                    k = min(1.0, max(0.0, k))
                    return motion.Motion._from(self.out, motion.add(was.pose, (d[0] * k, d[1] * k, d[2] * k)))
                was = n
            return motion.Motion._from(self.out, was.pose)

    def doubts(self, name):
        """Whether the others show that this one is wrong now."""
        return name in self.pairs[0].bad or name in self.pairs[1].bad

    def speeds(self):
        """Metres and radians a second now."""
        with self._lock:
            return float(self.go.x[1]), float(self.turn.x[1])

    def state(self):
        with self._lock:
            now = self.nodes[-1].t if self.nodes else 0.0
            return {"way": [k for k in SENSORS if self.on[0][k] and now - self.used[0].get(k, -99.0) < LASTS_S],
                    "turn": [k for k in SENSORS if self.on[1][k] and now - self.used[1].get(k, -99.0) < LASTS_S],
                    "speed": [round(float(self.go.x[1]), 3), round(float(self.turn.x[1]), 3)], "wheels": [round(math.exp(f.x[2]), 2) for f in (self.go, self.turn)],
                    "wrong": sorted(self.pairs[0].bad | self.pairs[1].bad), "fooled": dict((k, v) for k, v in self.fooled.items() if v), "left_out": dict((k, v) for k, v in self.left_out.items() if v)}


class GyroTap(Tap):
    def __init__(self, gyro):
        Tap.__init__(self, "gyro", gyro.count)
        self.between, self.counted = gyro.turned, gyro.counted
