#!/usr/bin/env python3
"""python3 test_gyro.py"""
import math
import os
import random
import sys
import tempfile

os.environ["AGENT_WEIGHT_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "external", "overlay", "opt", "agent", "hardware"))
import awareness
import creep
import gyro
import motion
import robot_base

random.seed(3)
good = bad = 0


def check(name, ok, *more):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, " ".join(str(m) for m in more) if more else ""))


class Bot(object):
    """A made-up sensor in any direction, that is wrong in its zero and its size, on a Mega with another clock."""

    def __init__(self, up=(0, 0, 1), zero=(-3.1, 1.2, 2.4), size=1.02, g=None):
        n = math.sqrt(sum(u * u for u in up))
        self.up, self.zero, self.size = [u / n for u in up], list(zero), size
        self.t, self.ms, self.cut, self.sums, self.deg = 100.0, 4000.0, 0, [2.0 ** 32 - 5000, 0.0, 0.0], 0.0
        self.g = g or gyro.Gyro(path=os.path.join(tempfile.mkdtemp(), "g.json"), clock=lambda: self.t)
        self.also = lambda: None

    def go(self, seconds, rate=0.0, driven=None, send=True):
        for _ in range(int(round(seconds / 0.05))):
            self.t, self.ms = self.t + 0.05, self.ms + 50.15
            self.deg += rate * 0.05
            for i in range(3):
                w = (-rate * self.up[i] * self.size + self.zero[i]) * gyro.DEGREE + random.gauss(0, 3)
                self.sums[i] = (self.sums[i] + w * 50.0) % 2 ** 32
            if send:
                line = 'IMU {"ok":1,"ms":%d,"cut":%d,"g":[%d,%d,%d],"a":[%d,%d,%d]}' % (
                    (int(self.ms), self.cut) + tuple(int(gyro._wrap(s)) for s in self.sums) + tuple(int(u * 8192 + random.gauss(0, 30)) for u in self.up))
                self.g.feed(robot_base.parse_imu_line(line.encode()), self.t + random.choice((0.0, 0.01, 0.05)), rate != 0 if driven is None else driven)
            self.also()

    def said(self):
        return math.degrees(self.g.total)


b = Bot()
check("before he has stood still it says nothing", not b.g.live() and b.g.turned(b.t - 1, b.t) is None and "stand still" in b.g.state()["note"] or b.g._heard is None)
b.go(3)
check("after that it knows its zero", b.g.live() and max(abs(p - q) for p, q in zip(b.g.zero, b.zero)) < 0.1, [round(z, 2) for z in b.g.zero])
b.go(600)
check("standing for ten minutes is no turn", b.said() == 0.0, b.said())
b.go(36, 10)
check("a turn to the right, off by the size of its degrees only", 360 < b.said() < 372, round(b.said(), 1))
was = b.said()
b.go(3)
b.go(72, -5)
check("and back", abs((b.said() - was) + 367) < 3, round(b.said() - was, 1))
for up in ((0, 0, -1), (1, 0, 0), (0.1, -1, 0.3)):
    c = Bot(up)
    c.go(3)
    c.go(18, 10)
    check("mounted in direction %s" % (up,), abs(c.said() - 183.6) < 2, round(c.said(), 1))

c = Bot()
c.go(3)
c.zero[2] += 0.4
c.go(20)
z = c.said()
c.go(18, 10)
check("a zero that has drifted is found again at rest", abs(c.said() - z - 183.6) < 2 and abs(c.g.zero[2] - c.zero[2]) < 0.1, round(c.said() - z, 1))
c.go(3)
z = c.said()
c.go(8, 3, driven=False)
check("pushed around slowly by hand is a turn, not a new zero", abs(c.said() - z - 24.5) < 2, round(c.said() - z, 1))

c = Bot()
c.go(3)
c.go(2, 10)
n, z = c.g.breaks, c.said()
c.go(0.3, 10, send=False)
c.go(1, 10)
check("lines lost on a busy TX1 lose nothing", c.g.breaks == n and abs(c.said() - z - 13.3) < 0.7, round(c.said() - z, 2))
c.cut += 1
c.go(0.5, 10)
check("a part that the Mega missed is told", c.g.breaks == n + 1 and c.g.live())
c.g.mark(c.t)
c.go(1, 10)
first = c.g.take(c.t)
check("since the last question", abs(math.degrees(first) - 10.2) < 1.2, round(math.degrees(first), 2))
c.cut += 1
c.go(1, 10)
check("and not if a part is missing", c.g.take(c.t) is None)
c.go(1, 10, send=False)
check("silent: not used", not c.g.live())
c.ms, c.sums = 100.0, [0.0, 0.0, 0.0]
c.go(1, 10)
check("a restarted Mega begins anew", c.g.live() and abs(math.degrees(c.g.rate)) < 12)
c.g.feed({"ok": False, "other": False}, c.t, False)
check("a loose wire is told", not c.g.live() and "four wires" in c.g.state()["note"])

c = Bot(size=1.025)
c.also = lambda: c.g.compare(c.t, math.radians(c.deg))
c.go(3)
c.go(60, 10)
c.go(3)
z = c.said()
c.go(36, 10)
check("from the laser scanner it learns how large its degrees are", abs(c.said() - z - 360) < 1.5 and c.g.exact() == gyro.FINE, round(c.said() - z, 2), c.g.scale)
check("and keeps that", gyro.Gyro(path=c.g.path).scale == round(c.g.scale, 5))
c.also = lambda: c.g.compare(c.t, -math.radians(c.deg))
c.go(80, 10)
check("if the two don't agree at all it isn't used", not c.g.live() and "agree" in c.g.state()["note"])
c.also = lambda: c.g.compare(c.t, math.radians(c.deg))
c.go(40, 10)
check("until they do", c.g.live())

c = Bot(size=1.0)
c.also = lambda: c.g.compare(c.t, 0.6 * math.radians(c.deg))
c.go(3)
c.go(80, 10)
check("a scanner that tells too little, because it sees the floor, doesn't talk it out of its turn", c.g.live() and c.g.scale == 1.0 and c.g._odd == 0, (c.g.scale, c.g._odd))
c.also = lambda: c.g.compare(c.t, 0.93 * math.radians(c.deg))
c.go(80, 10)
check("nor a little of it", c.g.scale == 1.0, c.g.scale)
c.g.round(math.radians(366), math.radians(360))
check("a round that the photos closed is its best lesson, and is kept", abs(c.g.scale - 366 / 360.) < 1e-6 and c.g.exact() == gyro.FINE and abs(gyro.Gyro(path=c.g.path).scale - c.g.scale) < 1e-4, c.g.scale)
c.g.round(math.radians(360), math.radians(290))
check("nonsense is not", abs(c.g.scale - 366 / 360.) < 1e-6, c.g.scale)

for line in ('IMU {"ok":1,"ms":1', 'IMU {"ok":1,"ms":5,"cut":0,"g":[1,2],"a":[1,2,3]}', 'IMU []', 'STAT {"fw":13}', 'IMU {"ok":1}'):
    check("no such line: %s" % line, robot_base.parse_imu_line(line) is None)


# ---- with the others
class Rider(object):
    total, breaks, at, on = 0.0, 0, 0.0, False

    contradicts = staticmethod(lambda mine, seen: False)

    def live(self):
        return self.on

    def take(self):
        return (0.0, 0.1, 0.2, True, (0.01, 0.002)) if self.on else None

    def told(self, until):
        pass

    def judge(self, laser, deep, felt):
        return False

    def waiting(self):
        return False


class Eye(object):
    got, when = None, 0.0

    def take(self):
        return self.got

    def newest(self):
        return (None, self.when, None)

    def waiting(self):
        return False


c = Bot(size=1.0)
r, e = Rider(), Eye()
seen, _ = awareness.by_all(r, [e], c.g, lambda: c.t)
c.go(3)
seen()
c.go(1, 10)
got = seen()
check("in the dark it tells the turn, and not the way", abs(math.degrees(got[2]) - 10) < 1 and got[3] is False and got[4] == (None, gyro.ROUGH), got)
c.go(1, 10)
e.got, e.when = (0.01, 0.3, 0.5, True), c.t
got = seen()
check("the way from the cameras, the turn from it", got[:2] == (0.01, 0.3) and got[3] and abs(math.degrees(got[2]) - 10) < 1, got)
c.go(1, 10)
check("where he stood when an older picture was taken", abs(math.degrees(c.g.rel(c.t - 0.5)) - 5) < 0.7)
r.on, r.at = True, c.t
check("the laser scanner comes first", seen()[4] == (0.01, 0.002))
c.go(1, 10)
r.on, e.got = False, None
check("and it goes on from there", abs(math.degrees(seen()[2]) - 10) < 1)


class Steering(object):
    ways = {}

    def knows(self, x):
        return False


m = motion.Motion(Steering(), os.path.join(tempfile.mkdtemp(), "m.json"))
turn = way = 0.0
for _ in range(100):
    p = m.step((0, 50, 7), (0.0, 0.0, 0.004, False, (None, 0.006)), 0.1)
    turn += p[2]
check("told to turn and hardly turning: he believes the sensor", abs(turn - 0.4) < 0.05, round(turn, 3))
m = motion.Motion(Steering(), os.path.join(tempfile.mkdtemp(), "m.json"))
for _ in range(50):
    p = m.step((50, 0, 7), (0.0, 0.03, 0.0, True, (None, 0.006)), 0.1)
    way += p[1]
check("the way still comes from the cameras", 1.1 < way < 1.9 and p[5], round(way, 2))
p = m.step((50, 0, 7), (0.0, 9.0, 0.0, True, (None, 0.006)), 0.1)
check("and one odd picture still doesn't throw him across the room", p[1] < 0.3, p[1])

c = Bot(size=1.0)
s = creep.Senses([], None, lambda: c.t, c.g)
c.also = s.feed
c.go(3)
c.go(36, 10)
check("a round in the dark", abs(s.total - 360) < 5 and not s.blind and s.by == "gyro", round(s.total, 1))
r = Rider()
s = creep.Senses([], r, lambda: c.t, c.g)


def both():
    r.total, r.on = math.radians(c.deg), int(c.t) % 4 < 2
    s.feed()


c.also, z = both, c.deg
c.go(36, 10)
check("a laser scanner that loses him again and again", abs(s.total - (c.deg - z)) < 6, round(s.total, 1))
# ------------------------------------------------------------- how he shakes
rnd = __import__("random").Random(3)


def shaken(sh, t, secs, driven, size):
    for _ in range(int(secs * 20)):
        t += 0.05
        sh.feed(t, [rnd.gauss(0, 0.1) for _ in range(3)], [rnd.gauss(0, size) for _ in range(3)], driven)
    return t


folder = tempfile.mkdtemp()
sh = gyro.Shake(os.path.join(folder, "s.json"))
t = shaken(sh, 0.0, 30, False, 40)
check("he doesn't know yet how driving feels", sh.rolls() is None)
for _ in range(8):
    t = shaken(sh, t, 5, True, 150)
    t = shaken(sh, t, 5, False, 40)
check("standing", sh.rolls() is False, sh.level)
t = shaken(sh, t, 1, True, 150)
check("he feels within a second that he rolls", sh.rolls() is True)
t = shaken(sh, t, 60, False, 150)
t = shaken(sh, t, 5, False, 40)
check("pushed about for a minute: he still knows how standing feels", sh.rolls() is False and sh.apart()[1] > 2, sh.apart())
for _ in range(20):
    t = shaken(sh, t, 5, True, 150)
    t = shaken(sh, t, 5, False, 40)
check("kept over a restart", gyro.Shake(sh.path).rolls() is None and gyro.Shake(sh.path).apart()[1] > 2)
same = gyro.Shake(os.path.join(folder, "t.json"))
for _ in range(8):
    t = shaken(same, t, 5, True, 45)
    t = shaken(same, t, 5, False, 40)
check("on a floor so smooth that he can't feel it he says nothing", same.rolls() is None, same.apart())


class Felt(object):
    """Feels only that he shakes."""
    def live(self): return False
    def rolls(self): return True
    def mark(self, at): pass
    def take(self, at): return None
    def exact(self): return 0.03


class Still(object):
    back, t = False, 0.0
    def __init__(self, sees): self.sees, self.at, self.fooled = sees, 0.0, 0
    def take(self): return ((0.0, 0.0, 0.0, True) + self.more) if self.sees and not self.fooled else None
    def told(self, at): pass
    def newest(self): return None
    def waiting(self): return False
    def live(self): return self.sees and not self.fooled
    def fool(self): self.fooled += 1
    def contradicts(self, a, b): return False
    def judge(self, *a): return False
    def behind(self): return False
    more = ((0.01, 0.01),)


class Look(Still):
    more = ()


for name, one, two, stands in (("only the scanner", True, False, False), ("only the cameras", False, True, False), ("both of them", True, True, False)):      # above bare floor and with a scanner that sees itself both do. Who has seen him move before is believed: test_hand_drive.py
    now = [0.0]
    r, e = Still(one), Look(two)
    see, _ = awareness.by_all(r, [e], Felt(), lambda: now[0], told=lambda: (30, 0, 0))
    for _ in range(25):
        now[0] += 0.1
        got = see()
    check("%s say that he stands while he shakes and is told to drive: %s" % (name, "they are right" if stands else "not believed"), bool(got and got[3]) == stands, got)


print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(bool(bad))
