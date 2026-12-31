#!/usr/bin/env python3
"""The filter, with a made-up drive of which all is known: python3 test_fusion.py"""
import math
import os
import random
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = os.environ["AGENT_CONFIG_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fusion
import motion

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


class Sensor(object):
    """every, late: seconds. noise: of the way and turn. scale: how much of it it sees. stands: always says that nothing moves."""
    def __init__(self, name, every, late, noise, drift=(0.0, 0.0), scale=1.0, stands=False, way=True, dead=lambda t: False):
        self.name, self.every, self.late, self.noise, self.drift, self.scale, self.stands, self.way, self.dead = name, every, late, noise, drift, scale, stands, way, dead
        self.now, self.pose, self.queue, self.shot, self.breaks, self.got = 0.0, (0.0, 0.0, 0.0), [], -99.0, 0, None
        self.true = (0.0, 0.0, 0.0)

    def feed(self, t, true, rnd):
        if self.dead(t):
            self.queue, self.got, self.true = [], None, true
            self.breaks += 1
            return
        if t - self.shot >= self.every - 1e-6:
            d = motion.Motion._from(self.true, true)
            self.shot, self.true = t, true
            k = 0.0 if self.stands else self.scale
            self.pose = motion.add(self.pose, (0.0, d[1] * k * (1 + self.drift[0]), d[2] * (0.0 if self.stands else 1.0 + self.drift[1])))
            p = self.pose
            self.queue.append((t + self.late, (t, (p[0] + rnd.gauss(0, self.noise[0]), p[1] + rnd.gauss(0, self.noise[0]), p[2] + rnd.gauss(0, self.noise[1])), self.way, self.breaks)))
        while self.queue and self.queue[0][0] <= t:
            self.got = self.queue.pop(0)[1]

    def read(self):
        return self.got


def drive(sensors, wheel=1.0, secs=40, told=True, seed=1, pushed=0.0, stuck=lambda t: False, tick=0.1, rolls=None):
    """Returns (how far off at the end in m, in radians, the largest on the way, the fusion, how far he went)."""
    rnd, t, true, v, w = random.Random(seed), 0.0, (0.0, 0.0, 0.0), 0.0, 0.0
    f = fusion.Fusion([fusion.Tap(s.name, s.read) for s in sensors], lambda: rolls)
    at, most, went, mv, mw, n = (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, 0.0, 0
    while t < secs:
        t = round(t + 0.02, 4)
        n += 1
        phase = t % 12.0
        aim = (0.0, 0.0) if phase < 1.5 or t > secs - 2 else (0.15, 0.0) if phase < 6 else (0.12, 0.25) if phase < 9 else (0.0, -0.3)
        k = 1 - math.exp(-0.02 / 0.3)
        real = (0.0, 0.0) if stuck(t) else (aim[0] * wheel + pushed, aim[1] * wheel)
        v, w = v + (real[0] - v) * k, w + (real[1] - w) * k
        true = motion.add(true, (0.0, v * 0.02, w * 0.02))
        went += abs(v) * 0.02
        for s in sensors:
            s.feed(t, true, rnd)
        if n % int(tick / 0.02) == 0:
            k = 1 - math.exp(-tick / 0.3)
            a = aim if told else (0.0, 0.0)
            mv, mw = mv + (a[0] - mv) * k, mw + (a[1] - mw) * k
            d = f.tick(t, [(tick, a, k, told, (mv, mw))])
            at = motion.add(at, d[0])
            e = motion.Motion._from(true, at)
            most = max(most, math.hypot(e[0], e[1]))
    e = motion.Motion._from(true, at)
    return math.hypot(e[0], e[1]), abs(e[2]), most, f, went


def laser(**k): return Sensor("laser", 0.1, 0.12, (0.008, 0.003), **k)
def deep(**k): return Sensor("depth", 0.5, 0.6, (0.015, 0.006), **k)
def floor(**k): return Sensor("cameras", 0.1, 0.08, (0.006, 0.006), **k)
def gyro(**k): return Sensor("gyro", 0.05, 0.02, (0.0, 0.001), way=False, **k)


def mean(make, **k):
    r = [drive(make(), seed=s, **k) for s in range(4)]
    return tuple(sum(q[i] for q in r) / len(r) for i in range(3)) + (r[0][3], r[0][4])


class Part(Sensor):
    """Sees only a share of the way and of the turn, or too much."""
    def feed(self, t, true, rnd):
        if t - self.shot >= self.every - 1e-6:
            d = motion.Motion._from(self.true, true)
            self.true = motion.add(self.true, (0.0, 0.0, 0.0))
            self.turned = getattr(self, "turned", 0.0) + d[2] * (self.scale[1] - 1)
            keep, self.scale, self.drift = self.scale, 1.0, (self.scale[0] - 1, self.scale[1] - 1)
            Sensor.feed(self, t, true, rnd)
            self.scale = keep
            return
        Sensor.feed(self, t, true, rnd)


show = lambda r: "%.3f m, %.1f degrees, at most %.3f of %.1f m" % (r[0], math.degrees(r[1]), r[2], r[4])
r = mean(lambda: [], wheel=1.0)
check("the wheels alone carry him", r[0] < 0.1, show(r))
r = mean(lambda: [laser(), deep(), floor(), gyro()], wheel=0.7)
check("all together, though the wheels are weaker than thought", r[0] < 0.04 and r[1] < 0.015 and r[2] < 0.08, show(r))
check("and it finds out how weak", 0.6 < r[3].state()["wheels"][0] < 0.8, r[3].state())
check("nobody is left out who is right", sum(r[3].left_out.values()) <= 3, r[3].left_out)
for name, make in (("without the laser", lambda: [deep(), floor(), gyro()]), ("without depth", lambda: [laser(), floor(), gyro()]), ("only the slow depth camera", lambda: [deep()]),
                   ("only the floor camera", lambda: [floor()]), ("without the motion sensor", lambda: [laser(), deep(), floor()])):
    r = mean(make, wheel=0.7)
    check(name, r[0] < 0.08 and r[1] < 0.04 and r[2] < 0.16, show(r))
r = mean(lambda: [gyro()], wheel=1.0)
check("only wheels and motion sensor", r[0] < 0.1 and r[1] < 0.02, show(r))
r = mean(lambda: [floor(stands=True), gyro()])
check("a camera above bare concrete that says he stands doesn't hold him", r[0] < 0.15 and r[2] < 0.25, show(r))
r = mean(lambda: [laser(stands=True), floor(stands=True), gyro()])
check("nor two of them", r[0] < 0.15 and r[1] < 0.03, show(r))
slow = lambda t: t % 12 < 2.5                   # the brake takes a second to open, and the stick is out already
r = mean(lambda: [laser(), gyro()], stuck=slow, secs=11)
check("he stands for a second before he rolls: that is not counted as way", r[0] < 0.06, show(r))
r = mean(lambda: [laser(stands=True), gyro()])
check("a scanner that never sees him roll still doesn't hold him", r[0] < 0.15, show(r))
r = mean(lambda: [laser(scale=0.2), deep(), gyro()], wheel=0.8)
check("nor a scanner that sees a fifth of it, and the depth camera counts", r[0] < 0.1, show(r))
r = mean(lambda: [laser(stands=True), deep(), floor(), gyro()], wheel=0.7)
check("one wrong of four", r[0] < 0.06 and r[1] < 0.02, show(r))
r = mean(lambda: [laser(dead=lambda t: 10 < t < 16 or t > 30), deep(dead=lambda t: 14 < t < 25), gyro()], wheel=0.8)
check("they may pause and come back", r[0] < 0.15 and r[1] < 0.02, show(r))
r = mean(lambda: [laser(), deep(), gyro()], told=False)
check("nobody knows what the wheels are told", r[0] < 0.05 and r[1] < 0.02 and r[2] < 0.1, show(r))
r = drive([laser(), floor(), gyro()], secs=12, stuck=lambda t: t > 4)
check("his wheels are stuck, and those who have seen him move say so", r[0] < 0.15, show(r))
r = drive([laser(), deep(), gyro()], secs=6, pushed=0.15)
check("somebody pushes him along", r[2] < 0.15, show(r))
one = mean(lambda: [floor(drift=(0.05, 0.03))], wheel=0.7)
two = mean(lambda: [floor(drift=(0.05, 0.03)), laser(), gyro()], wheel=0.7)
check("exact ones count more than rough ones", two[0] < 0.5 * one[0], (show(one), show(two)))

for a, b in ((.5, 1), (.7, .7), (.8, .85)):
    bad_ = lambda: Part("laser", 0.1, 0.12, (0.008, 0.003), scale=(a, b))
    r = mean(lambda: [bad_(), deep(), floor(), gyro()], wheel=0.8)
    check("a scanner that sees %.1f of the way and %.2f of the turn doesn't hold him back" % (a, b), r[0] < 0.15 and r[1] < 0.03 and r[3].doubts("laser"), (show(r), r[3].state()))
    r = mean(lambda: [bad_(), deep(), gyro()], wheel=0.8)
    check("nor with only the depth camera to tell", r[0] < 0.2 and r[1] < 0.03, show(r))
r = mean(lambda: [laser(), deep(), floor(), gyro()], wheel=0.8)
check("nobody who is right is taken for wrong", not any(r[3].fooled.values()), r[3].fooled)

# A picture of a while ago: where was he then?
s = [laser(), gyro()]
r = drive(s, secs=5)
f = r[3]
check("he knows where he was a second ago", abs(f.rel(4.0)[1]) < 0.02 and 0.1 < -f.rel(2.5)[1] < 0.6 and f.rel(0.5) is None, (f.rel(4.0), f.rel(2.5), f.rel(0.5)))
f = drive([laser(), deep(), floor(), gyro()], secs=20)[3]
a = f.out
for i in range(30):
    d = f.tick(20.0 + i * 0.1 + 0.1, [(0.1, (0.0, 0.0), 0.28, True, (0.0, 0.0))])
check("standing, he doesn't tremble", motion.Motion._from(a, f.out)[1] < 0.01 and d[0] == (0.0, 0.0, 0.0), (a, f.out))
t = time.time()
f = drive([laser(), deep(), floor(), gyro()], secs=40)[3]
ms = (time.time() - t) / 400 * 1000
check("quick enough: %.1f ms a step here" % ms, ms < 12, ms)

class Felt(object):
    """A motion sensor as gyro.py: it goes on counting while the rest of the program is held up."""
    def __init__(self):
        self.log = [(0.0, 0.0)]

    def _then(self, t):
        return self.log[max(0, min(int(round(t / 0.02)), len(self.log) - 1))][1]

    def count(self): return self.log[-1][0], (0.0, 0.0, self.log[-1][1]), False, 0
    def turned(self, a, b): return self._then(b) - self._then(a)
    def counted(self, t): return 0, self._then(t)


def rounds(seed, held, leap=0.0, scanner=True, wheels=0.4):
    """He turns by 25 degrees and rests, again and again. held: the program is held up for so many seconds each time he begins; leap: how far the scanner
    leaps once; wheels: what they are thought to do of what they do. The largest error."""
    rnd, felt, s, t, true, w, mw = random.Random(seed), Felt(), laser(), 0.0, (0.0, 0.0, 0.0), 0.0, 0.0
    f = fusion.Fusion(([fusion.Tap("laser", s.read)] if scanner else []) + [fusion.GyroTap(felt)])
    at, due, parts, worst, back = (0.0, 0.0, 0.0), 0.1, [], 0.0, 0.0
    while t < 60:
        t = round(t + 0.02, 4)
        aim = 0.22 if t % 8 > 6 else 0.0
        w += (aim - w) * 0.08
        true = motion.add(true, (0.0, 0.0, w * 0.02))
        felt.log.append((t, true[2] + rnd.gauss(0, 0.001)))
        if leap and abs(t - 30.0) < 0.01:
            s.pose = motion.add(s.pose, (0.0, 0.0, leap))
        s.feed(t, true, rnd)
        parts.append(aim * wheels)
        if t >= due:
            steps = []
            for i in range(0, len(parts), 5):
                q = parts[i:i + 5]
                k = 1 - math.exp(-0.02 * len(q) / 0.3)
                mw += (q[-1] - mw) * k
                steps.append((0.02 * len(q), (0.0, q[-1]), k, True, (0.0, mw)))
            parts, was = [], at
            at = motion.add(at, f.tick(t, steps)[0])
            worst = max(worst, abs(motion.Motion._from(true, at)[2]))
            rel = f.rel(t - 0.3)
            if rel is not None and t > 1:
                back = max(back, abs(rel[2] + felt.turned(t - 0.3, t)))
            due = t + (held if held and 5.8 < t % 8 < 5.95 else 0.1)
    return math.degrees(worst), math.degrees(back), f.held, math.degrees(abs(motion.Motion._from(true, at)[2]))


r = [rounds(k, 0) for k in range(3)]
check("with a motion sensor that is asked: nothing to put right while all goes well", max(q[0] for q in r) < 2 and not any(q[2] for q in r), r)
r = [rounds(k, 4.6, 0, scanner) for k in range(2) for scanner in (True, False)]
check("the computer is held up for seconds while he turns: what he felt meanwhile counts", r and max(q[1] for q in r) < 8 and max(q[3] for q in r) < 8, r)
r = [rounds(k, 0, a) for k, a in enumerate((-2.0, -0.9, 0.9))]
check("the shape of the room fits turned away: he doesn't turn with it, and a photo of that moment isn't put there either", max(q[0] for q in r) < 7 and max(q[1] for q in r) < 7, r)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(bool(bad))
