#!/usr/bin/env python3
"""Finding the camera's tilt from driving, in the made-up room of test_eyes.py. The pictures are drawn with one tilt, and he believes another."""
import math
import sys

import test_eyes as room
import test_stitch as ts
import cv2
import numpy as np
import level
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


def drive(tilt, steps, fov=60.0, shake=0.0, begin=(0.0, -1.6, 0.0)):
    m, l = dict(simulator.mount(), tilt=tilt, fov=fov), level.Level()
    x, y, h = begin
    rnd = np.random.RandomState(1)
    for way, turn in steps:
        x, y, h = x + way * math.sin(h), y + way * math.cos(h), h + turn
        l.feed(room.picture(x, y, h, mount=dict(m, tilt=tilt + rnd.normal(0, shake))), fov)
    return l


if __name__ == "__main__":
    ts.furnish()
    there = ([(0.04, 0.0)] * 60 + [(-0.04, 0.0)] * 60) * 2
    for tilt in (4, 15, 28):
        got = drive(tilt, there).result()
        check("tilt %d is found" % tilt, got and abs(got[0] - tilt) < 1.2, got)
    got = drive(37, there, fov=43.0).result()        # his floor camera: all that came out steeper than 37 was thrown away, so he took 33 for right
    check("tilt 37 is found by a camera that sees only the floor", got and abs(got[0] - 37) < 1.5, got)
    got = drive(4, there, shake=0.25)
    check("also when he shakes", got.result() and abs(got.result()[0] - 4) < 2, (got.result(), len(got.all)))
    got = drive(8, ([(0.04, 0.012)] * 60 + [(-0.04, -0.012)] * 60) * 2)
    check("a curve doesn't lead him astray", got.result() is None or abs(got.result()[0] - 8) < 1.6, (got.result(), len(got.all)))
    got = drive(8, [(0.0, 0.05)] * 90)
    check("turning on the spot tells nothing", got.result() is None, got.all[:5])
    l = level.Level()
    for _ in range(30):
        l.feed(np.zeros((360, 480), np.uint8), 60)
    check("nor does the dark", l.result() is None)
    # he takes it over by himself
    import awareness

    class Eye(object):
        back, measure_level = False, True

        def __init__(self, tilt):
            self.level = level.Level()
            self.level.all = [tilt + d for d in (-1, 0, 1)] * 10
    m, e, b = awareness.Awareness(), Eye(4.1), Eye(simulator.size("back_tilt") + 1)
    b.back = True
    done = m.check_level((e, b))
    check("he uses it, and says so", done and simulator.size("tilt") == 4.0 and "4\u00b0, not 15\u00b0" in m.note and simulator.mount()["tilt"] == 4.0, m.note)
    e.level.all = [4.4] * 30
    check("once it is right he leaves it alone", not m.check_level((e, b)) and not e.measure_level and not b.measure_level and simulator.size("tilt") == 4.0 and simulator.size("back_tilt") == 0)
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
