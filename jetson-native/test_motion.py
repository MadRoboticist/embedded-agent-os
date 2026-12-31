#!/usr/bin/env python3
"""Putting the wheels and the cameras together, with a robot whose body is not what the settings say. python3 test_motion.py"""
import math
import os
import random
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import motion
import simulator
import steering

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


class Body(object):
    """Really: 70% as fast as the settings say, nothing below a certain push, and he pulls to the right."""

    def __init__(self, seed=1):
        self.v = self.w = 0.0
        self.at, self.rnd = (0.0, 0.0, 0.0), random.Random(seed)

    def go(self, told, dt=0.1):
        x, y, d = told[0] / 100.0 * simulator.pace(told[2]), told[1] / 100.0 * simulator.pace(told[2]), dt / 0.3
        full = simulator.size("speed")
        v = math.copysign(max(0.0, 0.75 * full * abs(x) - 0.04), x) if x else 0.0
        self.v += (v - self.v) * (1 - math.exp(-d))
        self.w += (math.radians(simulator.size("turn")) * (0.9 * y + 0.06 * x) - self.w) * (1 - math.exp(-d))
        way, turn = self.v * dt, self.w * dt
        step = way * math.sin(turn / 2), way * math.cos(turn / 2), turn
        self.at = motion.add(self.at, step)
        return step

    def eyes(self, step, scale=1.0, noise=0.03):
        return step[0], step[1] * scale * (1 + self.rnd.gauss(0, noise)), step[2] * (1 + self.rnd.gauss(0, noise)), True


def part(b, truth):
    return motion.add((0.0, 0.0, -b[2]), (truth[0] - b[0], truth[1] - b[1], 0.0))[:2] + (truth[2] - b[2],)


def drive(m, body, plan, see=lambda i, s: None, referee=False, start=0):
    """Returns (where he thinks he is, where he is), both from where he set off."""
    zero, here = body.at, (0.0, 0.0, 0.0)
    last, was, t = body.at, m.paths(), start
    for told, steps in plan:
        for i in range(steps):
            step = body.go(told)
            s = see(t, step)
            m.steering.tick(t * 0.1, told, s)
            got = m.step(told, s, 0.1)
            here = motion.add(here, got[:3])
            t += 1
            if referee and t % 12 == 0 and m.judge(part(last, body.at), was, m.paths(), 0.02, 0.01):
                last, was = body.at, m.paths()
    return here, part(zero, body.at), t


def off(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


ROUND = [((80, 0, 4), 40), ((0, 0, 4), 10), ((0, 70, 4), 25), ((0, 0, 4), 10), ((60, 20, 6), 40), ((0, 0, 4), 10), ((-70, 0, 4), 40), ((0, 0, 4), 10)]
m, body = motion.Motion(steering.Steering()), Body()
m.opens = 0.0                                # this one has no brake
a, b, _ = drive(m, body, ROUND)
first = off(a, b)
check("at first the wheels alone are far off", first > 0.4, "%.2f m" % first)
t = 0
for _ in range(8):
    a, b, t = drive(m, body, ROUND, lambda i, s: body.eyes(s), True, t)
check("with the cameras he knows where he is", off(a, b) < 0.12 and abs(a[2] - b[2]) < 0.06, (a, b))
at2, at6 = [m.speed(0.8 * simulator.pace(d)) / (0.75 * simulator.size("speed") * 0.8 * simulator.pace(d) - 0.04) for d in (4, 6)]
check("he has learned how fast he really goes", abs(at2 - 1) < 0.15 and abs(at6 - 1) < 0.15, (at2, at6, m.status()))
a, b, t = drive(m, body, ROUND, start=t)
check("so in the dark the wheels alone take him much closer", off(a, b) < 0.4 * first, "%.2f m instead of %.2f" % (off(a, b), first))
check("landmarks showed that the wheels are better than thought at first", m.compared > 10 and m.off["wheels"][0] < 0.25, m.off)

# cameras that measure wrong lose their say
m2, body = motion.Motion(m.steering, path=os.path.join(tempfile.mkdtemp(), "m")), Body(2)
m2.fits, m2.opens = m.fits, 0.0              # this one has no brake
before, _, t2 = drive(m2, body, ROUND[:2], lambda i, s: body.eyes(s, 0.5))
weigh = m2.off["cameras"][0]
true = m.fits
for _ in range(6):
    m2.fits = dict((k, dict(v)) for k, v in true.items())
    m2.gears = dict((k, [[0.0, 0.0] for _ in g]) for k, g in m2.gears.items())
    a, b, t2 = drive(m2, body, ROUND, lambda i, s: body.eyes(s, 0.5), True, t2)
check("cameras that see half of the way count less in time", m2.off["cameras"][0] > 3 * weigh and m2.off["cameras"][0] > m2.off["wheels"][0], m2.off)

# stuck: told to drive, and the cameras see that nothing happens
m3 = motion.Motion(steering.Steering(), path=os.path.join(tempfile.mkdtemp(), "m"))
x = 0.0
for i in range(40):
    x += m3.step((80, 0, 6), (0.0, 0.0, 0.0, True), 0.1)[1]
check("stuck wheels hardly take him anywhere on the map", x < 0.15 and m3.fits["forward"]["n"] == 0, "%.2f m, told %.2f" % (x, m3.speed(0.8 * simulator.pace(6)) * 4))
# without floor in view the turn is seen, the way comes from the wheels
got = [m3.step((80, 0, 6), (0.0, 0.0, 0.02, False), 0.1) for _ in range(20)][-1]
check("no floor in view: the turn from the cameras, the way from the wheels", got[1] > 0.02 and abs(got[2] - 0.02) < 0.003 and not got[5] and got[3] > 5 * 0.06 * 0.02, got)
m.save()
again = motion.Motion(steering.Steering())
check("it is kept", again.fits == m.fits and again.compared == m.compared)
# ---- his brake, and what the stick does at each speed setting
class Braked(object):
    """Really: the brake opens after 1.2 s at half of the stick, sooner with more, and closes after half a second at a stop. Setting 0 is half as fast as expected, 6 is faster."""
    gears = {0: 0.5, 6: 1.3}

    def __init__(self):
        self.v = self.w = self.push = 0.0
        self.rest, self.at = 9.0, (0.0, 0.0, 0.0)

    def go(self, told, dt=0.1):
        x, y = [a / 100.0 * simulator.pace(told[2]) * self.gears[told[2]] for a in told[:2]]
        if not told[0] and not told[1]:
            self.rest, self.push = self.rest + dt if abs(self.v) < 0.03 and abs(self.w) < 0.05 else 0.0, 0.0
        else:
            self.push += dt * 2.0 / simulator.opens_s(*told)
            if self.rest >= 0.5 and self.push <= 1.2:
                x = y = 0.0
            else:
                self.rest = 0.0
        k = 1 - math.exp(-dt / 0.3)
        self.v += (x * simulator.size("speed") - self.v) * k
        self.w += (y * math.radians(simulator.size("turn")) - self.w) * k
        way, turn = self.v * dt, self.w * dt
        step = way * math.sin(turn / 2), way * math.cos(turn / 2), turn
        self.at = motion.add(self.at, step)
        return step


def off_by(m, plan):
    """How far off he is afterwards when his cameras see nothing: (part of the way, degrees)"""
    body, here = Braked(), (0.0, 0.0, 0.0)
    for told, n in plan:
        for _ in range(n):
            body.go(told)
            here = motion.add(here, m.step(told, None, 0.1)[:3])
    return math.hypot(here[0] - body.at[0], here[1] - body.at[1]), abs(math.degrees(here[2] - body.at[2]))


m = motion.Motion(steering.Steering(path="/nonexistent/s"), path=os.path.join(tempfile.mkdtemp(), "m.json"))
taps = [((0, 0, 0), 25), ((60, 0, 0), 12), ((0, 0, 0), 25), ((0, 80, 0), 12), ((0, 0, 6), 25), ((0, 80, 6), 12), ((0, 0, 6), 25), ((60, 0, 6), 12), ((0, 0, 0), 5)]
before = off_by(m, taps)
body = Braked()
for _ in range(4):
    for d in (0, 6):
        for told, n in (((60, 0, d), 45), ((0, 0, d), 40), ((0, 80, d), 45), ((0, 0, d), 40)):
            for i in range(n):
                s = body.go(told)
                see = i % 3 == 0            # a picture every 0.3 s
                part_ = s if i == 0 else motion.add(part_, s) if not new else s
                new = see
                m.step(told, part_ + (True,) if see else None, 0.1, not see)
m.save()
after = off_by(m, taps)
check("he learns how long his brake takes to open", 0.75 < m.opens < 1.6, m.opens)
check("and what the stick does at each speed setting", m.gear("turn", 0) < 0.75 < 1.1 < m.gear("turn", 6) and m.gear("go", 0) < m.gear("go", 6), [round(m.gear(k, d), 2) for k in ("go", "turn") for d in (0, 6)])
check("so he is closer to the truth when his cameras can't tell", after[0] < 0.5 * before[0] and after[1] < 0.5 * before[1], (before, after))
m2 = motion.Motion(m.steering, path=m.path)
check("he remembers it", abs(m2.opens - m.opens) < 1e-6 and abs(m2.gear("turn", 3) - m.gear("turn", 3)) < 1e-6)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
