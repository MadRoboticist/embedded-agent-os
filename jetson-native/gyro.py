#!/usr/bin/env python3
"""
How he turns, by the motion sensor (GY-521) that the Mega reads. See "Motion sensor" in the README of robot-base-controller.

It sees neither light nor walls and slips on no floor, so it tells in the dark and between two pictures. But it only knows how fast he turns, and
that a little wrong: at rest it says something other than zero, and that drifts. So
  - whenever he stands, what it says then is his new zero. Standing is: nobody drives him, and what it says stays the same.
  - which way is up it feels by gravity while he stands. So it may be mounted in any direction.
  - by how much its degrees are too large or small (up to 3%) it learns from the laser scanner, which measures against the walls.
The laser scanner comes first in all (awareness.by_all), then the depth camera with this for the turn, then this with the other cameras. It doesn't tell how far he went.
But rolling wheels shake him, and its accelerometer feels that (Shake). So it is a witness that he moves when another sensor says that he stands.
Python 3.6 compatible. Test: test_gyro.py
"""
import collections
import json
import math
import os
import threading
import time

import simulator

PATH = os.path.join(simulator.ROOT, "gyro.json")
DEGREE, G = 65.5, 8192.0        # what one degree a second and the weight of things are in its numbers
STALE_S = 0.35                  # longer without a line: it is gone
BREAK_S = 0.5                   # a hole between two lines that a loaded TX1 may make. The sums carry over it
REST_S = 1.5                    # after nobody drives him any more, he has come to rest
STILL_S = 2.0                   # and so long it must say the same
STEADY = 0.6                    # degrees a second that it may differ in that time
ZERO, SHIFT = 25.0, 0.6         # degrees a second: more is no zero; and more than that away from the last one is a slow turn, unless it lasts
LASTS_S = 30.0
QUIET = 0.3                     # degrees a second at rest that are none
LESSON = 2.0                    # radians to compare with the laser scanner
ROUGH, FINE = 0.03, 0.006       # share of the turn that it may be off, before and after that
OPENS_S = 2.8                   # his brake is open for certain after so long, see BRAKE.md
SHAKE_N = 16                    # lines that tell how much he shakes: 0.8 s
SHAKE_LESSONS = 200             # lines at rest and as many driving, until it says anything
SHAKE_TIMES = 2.0               # so many times more must he shake when he drives
SURE = 0.04                     # its maker promises 3%: the laser scanner doesn't talk it into more
ODD = 0.1                       # more than so much wrong is another fault: the two don't agree


def _wrap(v):
    """The difference of two sums that go round at 2^32."""
    return (v + 2 ** 31) % 2 ** 32 - 2 ** 31


class Shake(object):
    """Whether he rolls, by how he shakes. How much that is at rest and on wheels he learns by himself, and until the two are clearly apart it says nothing.
    His arms shake him too, so it only counts while he is told to drive. And no shaking doesn't mean that he stands: he may roll slowly on a smooth floor."""

    def __init__(self, path):
        self.path, self.level, self.lessons, self._last, self._rows, self._since, self._saved = path, {}, {True: 0, False: 0}, None, collections.deque(maxlen=SHAKE_N), None, 0
        try:
            with open(path) as f:
                got = json.load(f)
            self.level = {True: [float(v) for v in got["driving"][:2]], False: [float(v) for v in got["resting"][:2]]}
            self.lessons = {True: int(got["driving"][2]), False: int(got["resting"][2])}
        except (OSError, IOError, ValueError, KeyError, TypeError, IndexError):
            self.level, self.lessons = {}, {True: 0, False: 0}

    def lose(self):
        self._last = self._since = None
        self._rows.clear()

    def feed(self, when, rates, acc, driven):
        last, self._last = self._last, (rates, acc)
        if last is None:
            return
        self._rows.append((sum((a - b) ** 2 for a, b in zip(acc, last[1])), sum((a - b) ** 2 for a, b in zip(rates, last[0]))))
        if self._since is None or self._since[0] != driven:
            self._since = driven, when
        now = self.now()
        if now is None or when - self._since[1] < (OPENS_S if driven else REST_S + 0.7):
            return                              # the brake, and coming to rest
        self.lessons[driven] += 1
        was, k = self.level.get(driven), max(0.01, 1.0 / self.lessons[driven])
        # Rather the quiet moments of both: somebody may push him while nobody drives, and he should be believed when he creeps, too
        self.level[driven] = now if was is None else [math.exp(math.log(w) + (k if n > w else min(1.0, 3 * k)) * (math.log(n) - math.log(w))) for w, n in zip(was, now)]
        if sum(self.lessons.values()) - self._saved > 2000:
            self._saved = sum(self.lessons.values())
            try:
                with open(self.path + ".tmp", "w") as f:
                    json.dump(dict((name, self.level.get(d, [0, 0]) + [self.lessons[d]]) for name, d in (("driving", True), ("resting", False)) if d in self.level), f)
                os.replace(self.path + ".tmp", self.path)
            except (OSError, IOError) as e:
                print("[gyro] not saved: %s" % e)

    def now(self):
        """How much the push and the turning change from line to line."""
        return [math.sqrt(max(sum(r[i] for r in self._rows) / len(self._rows), 1e-6)) for i in (0, 1)] if len(self._rows) == SHAKE_N else None

    def apart(self):
        """(which of the two tells it better, how many times more he shakes when he drives)"""
        if min(self.lessons.values()) < SHAKE_LESSONS:
            return 0, 0.0
        return max(((i, self.level[True][i] / self.level[False][i]) for i in (0, 1)), key=lambda q: q[1])

    def rolls(self):
        """True while he shakes as he does on his wheels, else False, or None if it can't tell."""
        i, times = self.apart()
        now = self.now()
        return None if times < SHAKE_TIMES or now is None else now[i] > math.sqrt(self.level[True][i] * self.level[False][i])


class Gyro(object):
    def __init__(self, path=PATH, clock=time.monotonic):
        self.path, self._clock = path, clock
        self._lock = threading.RLock()
        self.total, self.breaks = 0.0, 0        # radians to the right in all; how often a part of it is missing
        self.zero, self.up, self.tilt = None, None, None
        self.scale, self.lessons, self.rounds, self._odd = 1.0, 0, 0, 0
        self.rate = 0.0                         # radians a second to the right
        self._last, self._at, self._heard, self.why = None, -99.0, None, ""
        self._shift = None                      # its clock against ours
        self._driven = -99.0
        self._rest = collections.deque()        # (when, seconds, degrees on each axis, acceleration) while nobody drives him
        self._off_since = None
        self._log = collections.deque(maxlen=80)        # (when, total)
        self._mark = None
        self._lesson = None
        self.shake = Shake(os.path.splitext(path)[0] + "_shake.json")
        try:
            with open(path) as f:
                got = json.load(f)
            rounds = int(got.get("rounds", 0))
            if abs(float(got["scale"]) - 1.0) <= (ODD if rounds else SURE):
                self.scale, self.lessons, self.rounds = float(got["scale"]), int(got["lessons"]), rounds
        except (OSError, IOError, ValueError, KeyError, TypeError):
            pass

    # ------------------------------------------------------------- what the Mega sends

    def feed(self, d, at, driven):
        """d: one IMU line. at: when it was read. driven: whether anything moves his wheels, whoever does it."""
        with self._lock:
            self._heard = at
            if driven:
                self._driven = at
            if not d["ok"]:
                self.why = "other" if d["other"] else "none"
                if self._last is not None:
                    self._lose()
                return
            self.why = ""
            last, self._last = self._last, d
            gap = (d["ms"] - last["ms"]) / 1000.0 if last else 0.0
            if last is None or d["cut"] != last["cut"] or gap <= 0 or gap > BREAK_S:
                self._lose()
                self._last, self._shift = d, at - d["ms"] / 1000.0
                self._at = at
                self._log.append((at, self.total))
                return
            # The line that came through fastest tells how the clocks differ. They may drift apart a little.
            self._shift = min(at - d["ms"] / 1000.0, self._shift + 0.006 * gap)
            when = max(self._at, d["ms"] / 1000.0 + self._shift)
            went = [_wrap(a - b) / 1000.0 / DEGREE for a, b in zip(d["g"], last["g"])]
            self._stand(when, gap, went, d["a"])
            self.shake.feed(when, [w / gap for w in went], d["a"], bool(driven))
            if self.zero is not None and self.up is not None:
                # Seen from above, a turn to the left counts up
                turn = -sum((w - z * gap) * u for w, z, u in zip(went, self.zero, self.up))
                if when - self._driven > REST_S and abs(turn) < QUIET * gap:
                    turn = 0.0
                turn = math.radians(turn) * self.scale
                self.total += turn
                self.rate = turn / gap
            self._at = when
            self._log.append((when, self.total))

    def _lose(self):
        self.breaks += 1
        self.shake.lose()
        self._last, self._lesson, self.rate = None, None, 0.0
        self._rest.clear()
        self._log.clear()

    def _stand(self, when, gap, went, acc):
        if when - self._driven < REST_S:
            self._rest.clear()
            self._off_since = None
            return
        self._rest.append((when, gap, went, acc))
        while when - self._rest[0][0] > STILL_S + 0.1:
            self._rest.popleft()
        if when - self._rest[0][0] < STILL_S - 0.1:
            return
        # Quarters of that time, so that the noise of a single line doesn't count
        rows, n = list(self._rest), 4
        parts = [rows[k * len(rows) // n:(k + 1) * len(rows) // n] for k in range(n)]
        if not all(parts):
            return
        rates = [[sum(r[2][i] for r in p) / sum(r[1] for r in p) for i in range(3)] for p in parts]
        if any(max(r[i] for r in rates) - min(r[i] for r in rates) > STEADY for i in range(3)):
            return
        zero = [sum(r[2][i] for r in rows) / sum(r[1] for r in rows) for i in range(3)]
        acc = [sum(r[3][i] for r in rows) / float(len(rows)) for i in range(3)]
        weight = math.sqrt(sum(a * a for a in acc))
        if max(abs(z) for z in zero) > ZERO or not 0.8 * G < weight < 1.2 * G:
            return
        if self.zero is not None and max(abs(a - b) for a, b in zip(zero, self.zero)) > SHIFT:
            self._off_since = when if self._off_since is None else self._off_since
            if when - self._off_since < LASTS_S:
                return                          # somebody turns him slowly by hand
        self._off_since = None
        self.zero = zero if self.zero is None else [a + 0.1 * (b - a) if abs(b - a) < SHIFT else b for a, b in zip(self.zero, zero)]
        self.up = [a / weight for a in acc]

    # ------------------------------------------------------------- for those who want to know

    def live(self):
        with self._lock:
            return self.zero is not None and self._last is not None and self._odd < 3 and self._clock() - self._at < STALE_S

    def exact(self):
        """The share of a turn that it may be off."""
        return FINE if self.lessons else ROUGH

    def _then(self, at):
        log = self._log
        if not log or at < log[0][0] - 0.1:
            return None
        if at >= log[-1][0]:
            return log[-1][1] + self.rate * min(0.15, at - log[-1][0])
        for (t0, a), (t1, b) in zip(list(log)[-2::-1], list(log)[:0:-1]):
            if t0 <= at:
                return a + (b - a) * (at - t0) / (t1 - t0) if t1 > t0 else b
        return log[0][1]

    def turned(self, since, until):
        """Radians to the right between two moments, or None if it doesn't know. Only the last seconds."""
        with self._lock:
            if not self.live():
                return None
            a, b = self._then(since), self._then(until)
            return None if a is None or b is None else b - a

    def mark(self, at):
        """From here on take() counts: someone else told all until then."""
        with self._lock:
            total = self._then(at) if self.live() else None
            self._mark = None if total is None else (self.breaks, total)

    def take(self, at):
        """Radians to the right since the last take() or mark(), until at. None if a part of it is missing."""
        with self._lock:
            was = self._mark
            self.mark(at)
            return None if was is None or self._mark is None or was[0] != self.breaks else self._mark[1] - was[1]

    def rel(self, at):
        """How far to the right he stood at that moment, from where take() or mark() last counted to, or None."""
        with self._lock:
            then = self._then(at) if self.live() and self._mark is not None and self._mark[0] == self.breaks else None
            return None if then is None else then - self._mark[1]

    def counted(self, at):
        """(how often a part is missing, radians to the right in all until then), or None."""
        with self._lock:
            total = self._then(at) if self.live() else None
            return None if total is None else (self.breaks, total)

    def count(self):
        """As scans.Rider.count(). It feels only the turn."""
        with self._lock:
            return (self._at, (0.0, 0.0, self.total), False, self.breaks) if self.live() else None

    def counts_at(self):
        """When it measured what it told last."""
        with self._lock:
            return self._at

    def rolls(self):
        """Whether he shakes as he does on his wheels, or None if it can't tell."""
        with self._lock:
            return self.shake.rolls() if self._last is not None and self._clock() - self._at < STALE_S else None

    def compare(self, at, turned):
        """turned: radians to the right in all by the laser scanner at that moment, None when it has lost him."""
        with self._lock:
            own = self._then(at) if turned is not None and self.zero is not None and self._last is not None and self._clock() - self._at < STALE_S else None
            if own is None:
                self._lesson = None
                return
            if self._lesson is None:
                self._lesson = own, turned
                return
            mine, his = own - self._lesson[0], turned - self._lesson[1]
            if abs(his) < LESSON:
                return
            self._lesson = own, turned
            ratio = his / mine if abs(mine) > 0.05 else 0.0
            new = self.scale * ratio
            if 0.0 <= ratio < 1.0 - SURE or abs(ratio - 1.0) <= ODD and abs(new - 1.0) > SURE:
                return                          # it can't feel a turn that wasn't, but a scanner that sees the floor or himself tells too little
            if abs(ratio - 1.0) > ODD:
                self._odd = min(6, self._odd + 1)
                print("[gyro] the laser scanner says %.1f degrees, the motion sensor %.1f" % (math.degrees(his), math.degrees(mine)))
                return
            self._odd = 0
            self.lessons += 1
            self.scale += (new - self.scale) / min(10, self.lessons)
            self._save()

    def round(self, really, counted):
        """Once around, he saw again what he saw at first: the best lesson there is. Radians."""
        with self._lock:
            new = self.scale * really / counted if counted else 0.0
            if abs(new - 1.0) > ODD:
                print("[gyro] by the photos he turned %.1f degrees, by the motion sensor %.1f" % (math.degrees(really), math.degrees(counted)))
                return
            if self.lessons and abs(new - self.scale) < 0.015:
                return                          # the photos are right to a degree or two. A scanner that never lost him is more exact than that
            self.scale = new if not self.rounds else self.scale + (new - self.scale) / min(5, self.rounds + 1)
            self.rounds, self.lessons, self._odd = self.rounds + 1, max(10, self.lessons + 1), 0
            self._save()

    def _save(self):
        try:
            with open(self.path + ".tmp", "w") as f:
                json.dump({"scale": round(self.scale, 5), "lessons": self.lessons, "rounds": self.rounds}, f)
            os.replace(self.path + ".tmp", self.path)
        except (OSError, IOError) as e:
            print("[gyro] not saved: %s" % e)

    def state(self):
        with self._lock:
            now = self._clock()
            heard = self._heard is not None and now - self._heard < 5.0
            if not heard:
                note = "Nothing from it. It needs a GY-521 on pins 20 and 21 of the Mega, and the Mega's firmware 13 or newer"
            elif self.why:
                note = "Something else answers on its wires" if self.why == "other" else "The Mega doesn't find it. Check its four wires"
            elif self._odd >= 3:
                note = "Not used: it doesn't agree with the laser scanner. Is it screwed on firmly?"
            elif self.zero is None:
                note = "Works. He must stand still for a few seconds so that it finds its zero"
            else:
                lean = math.degrees(math.acos(max(-1.0, min(1.0, max(abs(u) for u in self.up)))))
                note = "Works \u00b7 mounted within %d\u00b0 of level \u00b7 %s" % (math.ceil(lean), "measured by the photos of a round" if self.rounds else "compared with the laser scanner" if self.lessons else "not yet compared with the laser scanner, so it may be 3% off")
            return {"live": self.live(), "note": note, "rate": round(math.degrees(self.rate), 1), "scale": round(self.scale, 4), "lessons": self.lessons,
                    "shakes": round(self.shake.apart()[1], 1), "rolls": self.rolls()}


GYRO = Gyro()
