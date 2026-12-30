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
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
