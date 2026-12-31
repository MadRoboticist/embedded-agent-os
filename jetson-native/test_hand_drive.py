#!/usr/bin/env python3
"""A person drives him: the map must follow, also when the main camera looks at bare floor that never changes."""
import math
import os
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = os.environ["AGENT_CONFIG_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np

import agent_server
import awareness
import drive_recorder as dr
import gyro
import lidar
import scans
from test_scans_room import box, scan

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def jpg(v):
    img = np.full((240, 320), 120, np.uint8)
    img[:, max(0, v):max(0, v) + 90] = 240
    return cv2.imencode(".jpg", img)[1].tobytes()


def watched(ahead):
    """rec.still after three seconds of pushing, with bare floor in the main camera."""
    rec = dr.DriveRecorder(lambda: None, lambda: None)
    rec.ahead = ahead
    for i in range(21):
        now = i * 0.2
        rec._recent.append((dict(x=80, y=0, at=now), jpg(0)))
        if i % 5 == 0:
            rec._watch_view(now)
    return rec


n = [0]


def moving():
    n[0] += 30
    return jpg(n[0])


check("only one camera, and its view stays: he doesn't move", watched(lambda: None).still)
check("the floor stays, but the view ahead changes: he moves", not watched(moving).still)
check("both stay", watched(lambda: jpg(0)).still)
check("the camera ahead gives nothing: then nobody knows", not watched(lambda: "").still)


class Map(object):
    by = "wheels"


dr.RECORDER, awareness.MAP = watched(lambda: jpg(0)), Map()
live, rolls = gyro.GYRO.live, gyro.GYRO.rolls
check("he is told to move, and nothing says that he does", agent_server._wheels_idle())
gyro.GYRO.live, gyro.GYRO.rolls = lambda: True, lambda: True
check("the motion sensor feels that he rolls: that counts", not agent_server._wheels_idle())
gyro.GYRO.rolls, gyro.GYRO.rate = lambda: False, 0.2
check("or that he turns", not agent_server._wheels_idle())
gyro.GYRO.rate = 0.0
check("it feels nothing either", agent_server._wheels_idle())
Map.by = "depth"
check("another sense follows him", not agent_server._wheels_idle())
gyro.GYRO.live, gyro.GYRO.rolls = live, rolls

# An error in one step must not stop the counting for seconds
now = [100.0]
m = awareness.Awareness(None, lambda: (30, 0, 0), None, None, clock=lambda: now[0])
calls = []


def tick():
    calls.append(1)
    if len(calls) > 3:
        m._stop.set()
    raise ValueError("odd")


import time
m.tick, t = tick, time.time()
m._run()
check("after an error he goes on at once", len(calls) == 4 and time.time() - t < 3.0 and m.trouble["times"] == 4, (len(calls), m.trouble))

# Tipped toward his back, half of what the scanner sees is floor that goes with him, and few directions are left
WALLS = box(-3, 3, -4.5, 4.5) + box(-2.9, -2.2, -2, 1.5) + box(2.3, 2.9, -3.5, -1.2) + box(1.6, 2.2, 1.2, 1.8)
s = dict(lidar.DEFAULTS, turn=0.0, tilt=12.3, lean=2.2)
at, clock, last = [0.0, 0.0, 0.0], [100.0], [None]
r = scans.Rider(lambda: last[0], lambda: s, lambda: (15, 0, 0), lambda: clock[0], lambda new, text: None)
went = (0.0, 0.0, 0.0)
for i in range(60):
    clock[0] += 0.1
    at[:] = scans.add(at, (0.0, 0.015, 0.0))
    turn = scan(tuple(at), WALLS, s)
    last[0] = i, clock[0], turn[::max(1, len(turn) // 130)]
    r.step()
    got = r.take()
    went = scans.add(went, got[:3]) if got else went
check("a tipped scanner with few points still follows him", abs(went[1] - 0.9) < 0.08 and r.breaks <= 2, (went, r.breaks, len(r.scan.pts)))
hits = scans.match
scans.match = lambda *k, **w: None
for i in range(60, 70):
    clock[0] += 0.1
    last[0] = i, clock[0], turn
    r.step()
check("and doesn't claim to if no scan fits the one before", not r.live())
scans.match = hits

# What he learned while a sensor was fooled must not tell him that a pushed stick at speed 0 is standing still
import json
import motion
import simulator
import steering
path = os.path.join(tempfile.mkdtemp(), "motion.json")
F, G = {"s": [13.95, 28.17, 76.48, 5.02, 10.14], "n": 144}, [[0.0, 0.0] for _ in range(simulator.MAX_DIAL + 1)]
old = {"slowest": simulator.SLOWEST, "fits": {"forward": F, "backward": F}, "off": {"wheels": [.2, .25], "cameras": [.06, .04]}, "compared": 1, "opens": .3, "gears": {"go": G, "turn": G}}


def told(m, x, dial, n=100, seen=None):          # 10 s: close to the least that moves him his brake takes long to open, see BRAKE.md
    return sum(m.step((x, 0, dial), seen, 0.1)[1] for _ in range(n))


for taught in (1, motion.TAUGHT):
    with open(path, "w") as f:
        json.dump(dict(old, taught=taught), f)
    m = motion.Motion(steering.Steering(path + "s"), path)
    check("25% at speed 0 moves him, with lessons of " + ("before" if taught == 1 else "now"), 0.15 < told(m, 25, 0) < 0.9 and -0.9 < told(m, -25, 0) < -0.05)
m = motion.Motion(steering.Steering(path + "s"), path + "none")
usual = m.speed(simulator.pace(5))
told(m, 100, 5, 100, (0.0, usual * 0.1 * 0.15, 0.0, True, (0.03, 0.02)))
check("he doesn't learn from one who says that he crawls", m.fits["forward"]["n"] == 0, m.fits)


def trusted(said, secs=6.0, rolls=False, t=None, start=0.0):
    t = t or awareness.Trust()
    e = simulator.size("speed") * simulator.pace(0) * 0.35 * 0.1
    for i in range(int(secs * 10)):
        t.step((35, 0, 0), start + i * 0.1, dict((k, None if v is None else v * e) for k, v in said.items()), rolls)
    return t


one = {"laser": None, "depth": None, "cameras": 0.0}
check("a camera that never saw him move can't say that he stands", not trusted(one).sees("cameras"))
check("nor can the laser", not trusted(dict(one, laser=0.02)).sees("laser"))
check("nor one alone when he doesn't shake: he may roll slowly on a smooth floor", not trusted(dict(one, cameras=None, laser=0.0)).sees("laser"))
check("nor laser and depth camera while he shakes as he does on his wheels", not trusted(dict(one, laser=0.0, depth=0.0), rolls=True).sees("laser"))
check("but both, and no shaking: his brake is still closed", trusted(dict(one, laser=0.0, depth=0.0)).sees("laser"))
t = trusted(dict(one, laser=1.0), 1.0)
check("who sees him move in the first second is believed at once", t.sees("laser"))
t = trusted(dict(one, cameras=1.0))
check("one that sees him move counts", t.sees("cameras"))
check("and then it is believed that he is stuck", trusted(one, 2.0, t=t, start=6.0).sees("cameras"))
check("but not for long, if nobody else says so", not trusted(one, 8.0, t=t, start=8.0).sees("cameras"))
t = trusted(dict(one, laser=1.0, depth=1.0))
check("laser and depth camera together are believed for longer", trusted(dict(one, laser=0.0, depth=0.0), 8.0, t=t, start=6.0).sees("laser"))
t.step((0, 0, 0), 20.0, one, False)
check("while nobody drives him, all may say that he stands", t.sees("cameras") and t.sees("depth"))

class Depth(object):
    """The depth camera, on his way back. Its path has no direction."""
    path, way, breaks, at = [0.0, 0.0], True, 0, 0.0
    def live(self): return True
    def waiting(self): return False
    def mark(self, at): pass
    def take(self): return 0.0, -self.last, 0.0, True


class None_(object):
    at = -99.0
    take = told = lambda self, *a: None
    live = waiting = behind = contradicts = judge = lambda self, *a: False


d, now, went = Depth(), [0.0], 0.0
see, _ = awareness.by_all(None_(), [], None, lambda: now[0], d, lambda: (-35, 0, 0))
for i in range(60):
    now[0], d.last = now[0] + 0.1, 0.0126
    d.path = [d.path[0] + d.last, 0.0]
    got = see()
    went += got[1] if got and got[3] else 0.0
check("backward the depth camera counts as well", went < -0.5 and see.trust.sees("depth"), went)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
