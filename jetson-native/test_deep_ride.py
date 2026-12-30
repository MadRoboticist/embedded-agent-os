#!/usr/bin/env python3
"""How he moves by the pictures of distances alone, and how his senses watch each other."""
import math
import os
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import cv2
    import numpy as np
except ImportError:
    print("OpenCV is not installed: nothing tested")
    sys.exit(0)
import depth
import relief
import stitch
import virtual

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


rnd = np.random.RandomState(4)
world = virtual.World(tempfile.mkdtemp())
world.things_there = [{"name": "the compressor", "x": 1.0, "y": 3.6, "z": 0.0, "w": 0.7, "l": 0.5, "h": 0.6, "turn": 0.3},
                      {"name": "a cart", "x": 3.2, "y": 3.9, "z": 0.0, "w": 0.6, "l": 0.8, "h": 0.9, "turn": -0.4}]
world.room = 0.0, 4.4, 0.0, 5.2
scene = virtual.Scene(world)
SITS = {"back": False, "camera": 1.14, "ahead": 0.08, "side": 0.0, "tilt": 12.0, "yaw": 0.0, "lean": 0.0, "fov": 62.0, "known": True, "own": "up"}
SIZE = 480, 270                 # what it gives on USB 2
LENS = depth.usual_lens(*SIZE)


def raw(pose, bare=0.007):
    """The picture of distances from there."""
    s, (w, h) = depth.fine(SIZE[0]), SIZE
    out = np.zeros((h, w), np.uint16)
    v, u = [a.ravel() for a in np.meshgrid(np.arange(s // 2, h, s), np.concatenate([[x, x + 2] for x in range(s // 2, w - 2, s)]), indexing="ij")]
    cam = np.column_stack([(u - LENS[2]) / LENS[0], (v - LENS[3]) / LENS[1], np.ones(len(u))])
    size = np.linalg.norm(cam, axis=1)
    c, si = math.cos(pose[2]), math.sin(pose[2])
    turn = np.array(((c, -si, 0.0), (si, c, 0.0), (0.0, 0.0, 1.0)))
    r, f, up = depth.eye(SITS)
    z = world.cast((pose[0] + r * c + f * si, pose[1] - r * si + f * c, up), (cam / size[:, None]).dot(depth.axes(SITS)).dot(turn)) / size
    noise = np.repeat(rnd.normal(0, bare, len(z) // 2 + 1), 2)[:len(z)]
    out[v, u] = np.where((z > 0.28) & (z < 9), (z + noise * z * z) * 1000, 0)
    for k in range(1, s // 2 + 1):          # the pixels between those
        out[s // 2 - k::s], out[s // 2 + k::s] = [out[s // 2::s][:len(out[a::s])] for a in (s // 2 - k, s // 2 + k)]
    return out


import awareness
import deep_ride


class Gyro(object):
    """Knows the turn, 1% wrong."""
    rate = 0.0

    def __init__(self):
        self.log, self.total, self.breaks = [], 0.0, 0

    def live(self):
        return True

    def turned(self, a, b):
        h = lambda t: min(self.log, key=lambda l: abs(l[0] - t))[1]
        return 1.01 * (h(b) - h(a))


class Way(object):
    """Drives him along and takes pictures."""

    def __init__(self, at, gyro=True):
        self.t, self.at, self.gyro, self.new, self.told = 10.0, at, Gyro() if gyro else None, None, True
        self.r = deep_ride.DeepRider(lambda: self.new, self.gyro, lambda: self.told, lambda: self.t)
        self.go(0.0, 0.0, 0.3)
        self.r.take()

    def go(self, way, turn, secs, see=True):
        n = max(1, int(round(secs / 0.2)))
        for _ in range(n):
            self.at = stitch.add(self.at, (0.0, way / n, turn / n))
            self.t += secs / n
            if self.gyro:
                self.gyro.log.append((self.t, self.at[2]))
            if see:
                self.new = raw(self.at), LENS, SITS, self.t
                self.r.step()


def drive(at, legs, gyro=True):
    w = Way(at, gyro)
    first, went, unsure = w.at, (0.0, 0.0, 0.0), 0
    for way, turn, secs in legs:
        w.go(way, turn, secs)
        got = w.r.take()
        if got is None or not got[3]:
            unsure += 1
        if got is not None:
            went = stitch.add(went, got[:3])
    w.go(0.0, 0.0, 0.6)
    got = w.r.take()
    went = stitch.add(went, got[:3]) if got else went
    d = stitch.sub(stitch.sub(first, w.at), went)
    return math.hypot(d[0], d[1]), math.degrees(abs(d[2])), unsure, w.r


for name, at, legs in (("ahead", (2.2, 0.9, 0.0), [(0.08, 0, 0.4)] * 14), ("back", (2.2, 2.0, 0.1), [(-0.08, 0, 0.4)] * 12), ("on the spot", (2.0, 1.4, 0.0), [(0, 0.12, 0.4)] * 14),
                       ("in a bow", (1.6, 1.0, 0.0), [(0.06, 0.05, 0.4)] * 14), ("very slowly", (2.2, 1.0, 0.0), [(0.012, 0, 0.4)] * 16)):
    for gyro in (True, False):
        off, turn, unsure, r = drive(at, legs, gyro)
        print("     %s%s: %.1f cm and %.1f degrees off, unsure %d of %d, lost %d times" % (name, "" if gyro else " without the motion sensor", 100 * off, turn, unsure, len(legs), r.breaks))
        check("%s he knows how he went%s" % (name, "" if gyro else ", also without the motion sensor"), off < 0.08 and turn < 3 and unsure <= 2 and not r.breaks, (off, turn, unsure, r.breaks))
# beside a long bare wall, with nothing ahead: he can't know, and must not say that he does
things, room = world.things_there, world.room
world.things_there, world.room = [], (0.0, 2.4, 0.0, 60.0)
off, turn, unsure, r = drive((1.2, 5.0, 0.0), [(0.08, 0, 0.4)] * 10)
check("in a bare corridor he knows that he doesn't know", unsure >= 9, (off, unsure))
world.things_there, world.room = things, room
w = Way((2.2, 1.0, 0.0))
w.told = False
looks = w.r.looks
w.go(0.0, 0.0, 6.0)
check("while he stands it costs hardly anything", w.r.looks - looks <= 2 and w.r.take()[:3] == (0.0, 0.0, 0.0), w.r.looks - looks)
w.go(0.3, 0.0, 3.0)
got = w.r.take()
check("somebody pushes him: he feels that, too", got and abs(got[1] - 0.3) < 0.03, got)
w.go(0.5, 0.0, 2.5, False)
check("no pictures: he says nothing", not w.r.live() and w.r.take() is None)
w.go(0.0, 0.0, 0.6)
check("and doesn't make up what he missed", w.r.take() in (None, (0.0, 0.0, 0.0, True)), w.r.take())


import scans


class Laser(scans.Rider):
    """Sees only what goes along with him."""

    def __init__(self, way):
        self._clock, self._told, self._sums, self._doubt, self.w, self.on = lambda: way.t, lambda: None, [0.0] * 4, None, way, True

    at = property(lambda self: self.w.t, lambda self, v: None)

    def take(self):
        return (0.0, 0.0, 0.0, True, (0.01, 0.002)) if self.on and not self.doubted() else None

    def told(self, at):
        pass

    def live(self):
        return self.on and not self.doubted()

    def waiting(self):
        return False


class Floor(object):
    """The camera that sees bare concrete and his own front edge: sure that he stands."""
    back = False

    def __init__(self, way):
        self.w = way

    def take(self):
        return 0.0, 0.0, 0.0, True

    def newest(self):
        return None, self.w.t, None

    def waiting(self):
        return False


for name, laser in (("a laser scanner that only sees himself", True), ("a floor camera that only sees himself", False)):
    w = Way((2.2, 0.9, 0.0))
    ride = Laser(w)
    ride.on = laser
    seen, waits = awareness.by_all(ride, [Floor(w)], None, lambda: w.t, w.r)
    first, went, ways = w.at, (0.0, 0.0, 0.0), 0.0
    for k in range(60):
        w.go(0.02, 0.0, 0.2)
        if not waits():
            got = seen()
            went = stitch.add(went, got[:3]) if got else went
    d = stitch.sub(first, w.at)
    check("%s doesn't keep him in his old place" % name, abs(went[1] - d[1]) < 0.06, (went, d))
    if laser:
        check("and it is known who was wrong", ride.fooled >= 1 and seen.sums["laser"][0] < 0.01 < 1.0 < seen.sums["depth"][0], seen.sums)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
