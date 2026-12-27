#!/usr/bin/env python3
"""Test for steering.py and how robot_service uses it. python3 test_steering.py"""
import math
import os
import random
import sys
import tempfile
import time

T = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = T
import robot_language as rl
import robot_service as rs
import simulator
import steering

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


FULL, SPIN = simulator.size("speed"), math.radians(simulator.size("turn"))


class Body(object):
    """A chair with unequal motors: it follows the stick late, and pulls to one side."""
    def __init__(self, pull=0.0, gain=1.0, back=None, seed=1):
        self.pull, self.gain, self.back, self.v, self.w, self.h, self.x = pull, gain, pull if back is None else back, 0.0, 0.0, 0.0, 0.0
        self.rnd = random.Random(seed)

    def step(self, dt, x, y, dial):
        x, y = x / 100.0 * dial / 14.0, y / 100.0 * dial / 14.0
        k = min(1.0, dt / 0.25)
        self.v += k * (x * FULL * self.gain - self.v)
        self.w += k * (y + x * (self.pull if x > 0 else self.back)) * SPIN - k * self.w
        way, turn = self.v * dt, self.w * dt
        self.h += turn
        self.x += way * math.sin(self.h)
        return 0.0, way + self.rnd.gauss(0, 0.002), turn + self.rnd.gauss(0, 0.004), True


def drive(feel, body, seconds, stick, dial=6, now=0.0, seen=lambda s: s):
    for i in range(int(seconds * 10)):
        x, y = stick(now)
        feel.tick(now, (x, y, dial), seen(body.step(0.1, x, y, dial)))
        now += 0.1
    return now


person = lambda t: (70 + 20 * math.sin(t / 3.0), 25 * math.sin(t))
for pull in (0.12, -0.2, 0.0):
    f = steering.Steering(T + "/a%s.json" % pull)
    drive(f, Body(pull), 5, person)
    early = f.pull(50)
    drive(f, Body(pull), 60, person, now=100.0)
    check("a pull of %s is found from ordinary driving" % pull, early == 0.0 and abs(f.pull(50) - pull) < 0.04 and f.pull(-50) == 0.0, (early, f.pull(50), f.ways))
f = steering.Steering(T + "/b.json")
now = drive(f, Body(0.15), 60, person)
drive(f, Body(0.0), 240, person, now=now)
check("it follows when he is repaired", abs(f.pull(50)) < 0.05, f.pull(50))
f.save()
check("and is kept on the SSD", abs(steering.Steering(T + "/b.json").pull(50) - f.pull(50)) < 1e-6)
open(T + "/c.json", "w").write("{\"forward\": 3")
check("a broken file does no harm", steering.Steering(T + "/c.json").pull(50) == 0.0)
f = steering.Steering(T + "/d.json")
drive(f, Body(0.2, gain=0.05), 60, person)
check("slipping or stuck teaches nothing", f.ways["forward"]["n"] == 0 and f.slips > 20, (f.ways, f.slips))
f = steering.Steering(T + "/e.json")
drive(f, Body(0.2), 60, person, seen=lambda s: None)
check("nor does what no camera saw", f.ways["forward"]["n"] == 0 and f.turned() is None)
f = steering.Steering(T + "/g.json")
drive(f, Body(0.9), 90, person)
check("a correction is small at most", f.pull(50) == steering.MOST, f.pull(50))
f = steering.Steering(T + "/h.json")
turned = lambda s: (s[0], s[1], -s[2], s[3])
drive(f, Body(0.1), 60, lambda t: (-70, 30 * math.sin(t)), seen=turned)
check("backward, where the stick turns him the other way: no correction", f.ways["backward"]["n"] > 20 and not f.knows(-1) and f.pull(-50) == 0.0, f.ways)

# ---- driving himself
clock = [1000.0]
steering.time = type("t", (), {"monotonic": staticmethod(lambda: clock[0])})


def course(pull, feel, words="drive forward", dial=6, seconds=8.0, blind=False, agent=True, back=None, late=3):
    """Run a plan the way robot_service does. Returns (heading at the end, most stick to the side)."""
    svc, body, most = rs.RobotService(base_factory=lambda *a, **k: None, find_port=lambda: None), Body(pull, back=back), 0
    svc.steering, step = feel, rl.parse(words)["steps"][0]
    if agent:
        svc._plan_step = step
    waiting = []
    for i in range(int(seconds * 20)):
        x, y = svc._steady(int(step["forward"] * 100), int(step["turn"] * 100), dial)
        most = max(most, abs(y))
        waiting.append(body.step(0.05, x, y, dial))
        if len(waiting) > late * 2 and i % 2:             # the camera is a few pictures late
            a, b = waiting.pop(0), waiting.pop(0)
            feel.tick(clock[0], (x, y, dial), None if blind else (0.0, a[1] + b[1], a[2] + b[2], True))
        clock[0] += 0.05
    return math.degrees(body.h), most


new = lambda n=[0]: (n.__setitem__(0, n[0] + 1), steering.Steering(T + "/n%d.json" % n[0]))[1]
off = course(0.15, new(), agent=False)[0]
check("a person who pushes straight ahead gets exactly that, pull and all", off > 20 and course(0.15, new(), agent=False)[1] == 0, off)
for dial in (3, 6, 14):
    for pull in (0.15, -0.15):
        h, most = course(pull, new(), dial=dial)
        check("he keeps straight against a pull of %s at speed %d, never seen before" % (pull, dial), abs(h) < (12 if dial == 14 else 10) and most <= 30, (h, most))
knows = steering.Steering(T + "/k.json")
drive(knows, Body(0.15), 60, person, now=clock[0])
h, most = course(0.15, knows)
check("and better once he knows himself", abs(h) < 4, (h, most))
h, most = course(0.15, knows, blind=True)
check("also when the cameras can't tell", abs(h) < 10 and most <= 20, (h, most))
check("a pull that is too much for him: the correction stays small", course(0.9, new())[1] <= 30)
h, most = course(0.0, new(), "drive forward bearing left")
check("a curve stays a curve", h < -40 and most == 40, (h, most))
check("backward is left alone until he knows how the stick turns him there", course(0.0, new(), "back up", back=0.15)[1] == 0)
check("turning on the spot is left alone", rs.RobotService(base_factory=lambda *a, **k: None, find_port=lambda: None)._steady(0, 50, 6) == (0, 50))
svc = rs.RobotService(base_factory=lambda *a, **k: None, find_port=lambda: None)
svc.max_speed, svc.steering, svc._trip = 40, knows, "t"
check("never above his speed limit", svc._steady(40, -39, 6) == (40, -40), svc._steady(40, -39, 6))
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
