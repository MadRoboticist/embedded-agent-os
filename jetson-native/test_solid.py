#!/usr/bin/env python3
"""solid.py against a made-up room of which every wall and box is known: is what stands there found, is nothing found that isn't, does he
plan around it, and do wrongly placed named things give way. Run: python3 test_solid.py"""
import math
import os
import random
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import numpy as np

import lidar
import planner
import scans
import simulator
import solid
import stitch
import virtual

SITS = {"on": True, "turn": 172.0, "ahead": -0.349, "right": 0.0, "height": 0.438, "flip": False, "tilt": 12.3, "lean": 2.2}
fails, passed = [], [0]


def check(name, ok, more=""):
    print("%-4s %s %s" % ("ok" if ok else "FAIL", name, more))
    if ok:
        passed[0] += 1
    else:
        fails.append(name)


def thing(name, x, y, w, l, h, turn=0.0, **more):
    return dict({"name": name, "x": x, "y": y, "z": 0.0, "w": w, "l": l, "h": h, "turn": turn}, **more)


class Room(virtual.World):
    def __init__(self, things):
        self.room, self.stuff = (-3.5, 3.5, -3.0, 3.6), things

    def things(self):
        return self.stuff


rnd = np.random.RandomState(1)


def scan(room, pose):
    """What his scanner measures there, with its errors, and its own seat post in the way."""
    s, (x, y, h) = SITS, pose
    right, front = lidar.axes(s)
    a = np.radians(np.arange(400) * 0.9)
    d = np.sin(a)[:, None] * np.array(right) + np.cos(a)[:, None] * np.array(front)
    c, k = math.cos(h), math.sin(h)
    rays = np.stack([d[:, 0] * c + d[:, 1] * k, -d[:, 0] * k + d[:, 1] * c, d[:, 2]], 1)
    far = room.cast((x + s["ahead"] * k, y + s["ahead"] * c, s["height"]), rays)
    far = far * (1 + rnd.normal(0, 0.003, 400)) + rnd.normal(0, 0.006, 400)
    far[(d[:, 1] > 0.15) & (np.abs(d[:, 0]) < d[:, 1] * 0.6)] = 0.0
    p = d * far[:, None] + np.array([0.0, s["ahead"], s["height"]])
    ok = (far > 0.15) & (far < lidar.FAR_M) & (p[:, 2] > lidar.FLOOR_M) & (p[:, 2] < lidar.CEILING_M)
    return scans.Scan(p[ok, :2], (0.0, s["ahead"]), (s["turn"], False))


class Map(object):
    """As much of stitch.Stitch as solid.py asks for."""
    def __init__(self):
        self.lock, self.views, self.key = threading.RLock(), [], object()

    def unplaced(self):
        return set()

    def photo(self, room, pose, cloud=()):
        v = stitch.View()
        v.n, v.back, v.pose = len(self.views), len(self.views) % 2 == 1, tuple(pose)
        got = scan(room, pose)
        if v.back:
            v.pose = stitch.add(pose, (0, 0, math.pi))
            got = got.seen_from((0.0, 0.0, math.pi))
        v.scan, v.cloud = got, np.array(cloud, float).reshape(-1, 6)
        self.views.append(v)

    def round(self, room, x, y, n=16):
        for i in range(n):
            self.photo(room, (x + rnd.normal(0, 0.01), y + rnd.normal(0, 0.01), i * 2 * math.pi / n + rnd.normal(0, 0.005)))


def made(m):
    s = solid.Solid(lambda: SITS)
    s.update(m, 0.0)
    return s


def off(s, stuff, room=(-3.5, 3.5, -3.0, 3.6)):
    """How far each measured cell is from the nearest real surface."""
    c = s.cells
    wall = np.min([c[:, 0] - room[0], room[1] - c[:, 0], c[:, 1] - room[2], room[3] - c[:, 1]], 0)
    return np.minimum(np.abs(wall), [min([99.0] + [planner.away(x, y, t) for t in stuff]) for x, y, _ in c])


def found(s, t):
    return min([99.0] + [planner.away(x, y, t) for x, y, _ in s.cells])


if __name__ == "__main__":
    couch, shelf, post, box = thing("couch", -1.5, 2.4, 1.6, 0.8, 0.8, 0.4), thing("cabinet", 2.6, 0.5, 0.6, 1.2, 1.5), thing("post", 0.2, 1.5, 0.12, 0.12, 1.6), thing("low box", 1.4, -2.0, 0.5, 0.4, 0.07)
    stuff = [couch, shelf, post, box]
    room, m = Room(stuff), Map()
    m.round(room, 0.0, 0.0)
    m.round(room, -2.0, -1.2)
    t0 = time.time()
    s = made(m)
    took = time.time() - t0
    d = off(s, stuff)
    check("what the laser can see is found", all(found(s, t) < 0.06 for t in (couch, shelf, post)), "%d cells" % len(s.cells))
    check("and nothing stands where nothing is", d.max() < 0.2 and np.percentile(d, 95) < 0.1, "worst %.2f m, 95%% within %.2f m" % (d.max(), np.percentile(d, 95)))
    check("quickly", took < 1.0, "%.2f s" % took)
    check("a box lower than the beam is not made up by it", found(s, box) > 0.2)

    # What the cameras measured roughly in front of a wall that the laser hit is that wall. Farther from it, it is a thing of its own
    m8 = Map()
    m8.round(room, 0.0, 0.0)
    for _ in range(3):
        m8.photo(room, (0.0, 0.0, 0.0), [(x, 3.5, 0.8, 90, 90, 90) for x in (0.9, 0.93, 0.96, 1.0)] + [(x, 2.6, 0.3, 90, 90, 90) for x in (0.9, 0.93, 0.96, 1.0)])
    t8 = made(m8).things()
    near_ = lambda x, y, r: any(math.hypot(t["x"] - x, t["y"] - y) < r for t in t8)
    check("for finding a way the laser decides where a wall is", near_(0.95, 3.6, 0.05) and not near_(0.95, 3.5, 0.06) and near_(0.95, 2.6, 0.06))

    # The cameras see that one
    top = [(box["x"] + a, box["y"] + b, 0.2, 150, 150, 150) for a in (-0.2, -0.1, 0.0, 0.1, 0.2) for b in (-0.15, -0.05, 0.05, 0.15)]
    m.photo(room, (0.0, 0.0, 0.0), top)
    check("from far away only when a second photo says so", found(made(m), box) > 0.2)
    m.photo(room, (0.0, 0.0, 0.0), [(-q[0], -q[1]) + q[2:] for q in top])      # by the camera behind, which looks the other way
    m.photo(room, (0.0, 0.0, 0.0), top)
    s = made(m)
    check("what the cameras measured under the beam counts", found(s, box) < 0.1)
    m.photo(room, (0.0, 0.0, 0.0), [(1.4, 1.2, 0.5, 9, 9, 9)])
    check("one lone point of them doesn't", min(np.hypot(made(m).cells[:, 0] - 1.4, made(m).cells[:, 1] - 1.2)) > 0.3)

    # Planning: the post stands in the straight way
    shape = simulator.shape()
    cells = s.things()
    t0 = time.time()
    got = planner.route(shape, cells, (0.2, -0.6, 0.0), None, (0.2, 2.7))
    took = time.time() - t0
    check("he finds a way past what was measured", "points" in got, got.get("why", ""))
    space, at, clear = planner.Space([v - planner.MARGIN for v in shape], stuff, (9, 9, 0)), (0.2, -0.6), True
    for x, y, back in got.get("points", []):
        clear = clear and space.drives(at[0], at[1], x, y, math.atan2(x - at[0], y - at[1]) + (math.pi if back else 0))
        at = x, y
    check("and it is clear of what really stands there", clear and "points" in got, "%.1f s, %d corners" % (took, len(got.get("points", []))))
    check("he doesn't plan into the couch", "why" in planner.route(shape, cells, (0.0, 0.0, 0.0), None, (-1.5, 2.1)))

    # Named things whose place was guessed
    ghost = thing("the box", 0.5, 0.9, 0.7, 0.6, 0.8, 0.3, err=0.4, told=[])
    check("a thing that isn't there is no obstacle", s.rest_of(ghost) == [])
    check("one that is there stays", len(s.rest_of(dict(shelf, name="the cabinet"))) > 0)
    table = dict(ghost, name="the table")
    once = Map()
    once.photo(room, (0.0, 0.0, -0.9))
    check("but the beam may pass under a table: one look is not enough", made(once).rest_of(ghost) == [] and made(once).rest_of(table) == [table])
    check("many looks would have hit a leg", s.rest_of(dict(table, x=1.1, y=0.2)) == [])
    behind = thing("the crate", 2.6, 3.3, 0.4, 0.4, 0.4, err=0.4)
    far = thing("the crate", 5.0, 5.0, 0.4, 0.4, 0.4)
    check("where he hasn't measured, it stays", len(s.rest_of(far)) == 4)
    wrong = dict(couch, x=-1.2, y=2.75, turn=0.0, w=1.3, err=0.4)
    fit = s.fit(wrong, (0.0, 0.0, 0.0))
    check("a couch placed 46 cm wrong moves to where it was measured", fit is not None and math.hypot(fit[0] - couch["x"], fit[1] - couch["y"]) < 0.12, fit and "%.2f m off now" % math.hypot(fit[0] - couch["x"], fit[1] - couch["y"]))
    check("a thing with nothing near it isn't moved", s.fit(ghost, (0, 0, 0)) is None)

    # What was carried away
    m2 = Map()
    m2.round(room, 0.0, 0.0)
    gone = [shelf, post, box]
    s2 = solid.Solid(lambda: SITS)
    s2.update(m2, 0.0)
    before = found(s2, couch)
    check("asked again at once it doesn't work it out anew", s2.update(m2, 1.0) is False and s2.update(m2, 9.0) is False)
    m2.round(Room(gone), 0.1, 0.0)
    m2.round(Room(gone), 0.0, 0.1)
    check("more photos: anew", s2.update(m2, 20.0) is True)
    left = sum(planner.away(x, y, couch) < 0.05 for x, y, _ in s2.cells)
    check("what was carried away goes from the map", before < 0.06 and left <= 2, "%d cells left" % left)
    check("another map begins empty", s2.update(None) is False and len(s2.things()) == 0)

    # A robot without a laser: the cameras alone
    m3 = Map()
    m3.photo(room, (0, 0, 0), top)
    m3.photo(room, (0, 0, 0), [(-q[0], -q[1]) + q[2:] for q in top])
    m3.views[0].scan = m3.views[1].scan = None
    s3 = made(m3)
    check("without a laser the cameras' points are used", found(s3, box) < 0.1 and s3.rest_of(ghost) != [])

    m4 = Map()
    m4.round(room, 0.0, 0.0)
    s4 = made(m4)
    cubes, on = s4.cubes.tolist(), set((int(math.floor(x / solid.CELL)), int(math.floor(y / solid.CELL))) for x, y, _ in s4.cells)
    check("the cubes: each once, only where something stands, and there everywhere", len(cubes) == len(set(map(tuple, cubes))) and set((i, j) for i, j, _ in cubes) == on and min(c[2] for c in cubes) >= 0, (len(cubes), len(on)))
    m4.round(room, 0.05, 0.0)
    more = made(m4)
    check("measured again they fall together", len(more.cubes) < 1.6 * len(cubes), (len(cubes), len(more.cubes)))

    # His own arms in the pictures, and what is on the map where he stands now
    m5 = Map()
    m5.round(room, 0.0, 0.0)
    clean = len(made(m5).cells)
    front, back, side = simulator.shape()
    for v in m5.views[-3:]:
        own = np.array([[r, f, z] for r in (-0.15, 0.0, 0.1) for f in (-0.2, -0.1, 0.1) for z in (0.4, 0.5, 0.6)]) * (100, 100, 100)
        v.stood = own if v.stood is None else np.concatenate([v.stood, own])
    s5 = made(m5)
    on_him = [c for c in s5.cells if abs(c[0]) < side - 0.1 and abs(c[1]) < min(front, back) - 0.1]
    check("what he measured on himself is not on the map", not on_him and len(s5.cells) >= clean, (len(on_him), clean, len(s5.cells)))
    later = m5.views[-1]
    m5.photo(room, (0.0, -1.5, 0.0), [])
    m5.views[-1].stood = np.array([[r, 150 + f, 50] for r in (-5, 5, 15) for f in (-5, 5, 15)], float)
    check("but what came there after he left is", len([c for c in made(m5).cells if abs(c[0]) < 0.2 and abs(c[1]) < 0.2]) > 0)

    m6 = Map()
    m6.round(room, 0.0, 0.0)
    was = m6.views[4]
    was.stood = np.array([[r, 120 + f, 50] for r in (-5, 5, 15) for f in (-5, 5, 15)], float)
    at = stitch.where(was.pose, np.array([[0.05, 1.25]]))[0]
    there = lambda: len([c for c in made(m6).cells if math.hypot(c[0] - at[0], c[1] - at[1]) < 0.15])
    check("what one sensor saw in one photo only, and none of the later ones, is noise", there() == 0, there())
    m6.views[9].stood = np.column_stack([stitch.where(stitch.sub(m6.views[9].pose, (0.0, 0.0, 0.0)), stitch.where(was.pose, was.stood[:, :2] / 100.0)) * 100, was.stood[:, 2]])
    check("seen a second time, it stands there", there() > 0)

    def seen_once(others):
        """A compressor in one photo of the depth camera, then photos to these sides."""
        m = Map()
        for h in [0.0] + others:
            v = stitch.View()
            v.n, v.back, v.pose, v.cloud = len(m.views), False, (0.0, 0.0, h), np.zeros((0, 6))
            v.stood = np.array([[200, 200, 0], [210, 200, 0]], float)       # some floor somewhere
            m.views.append(v)
        m.views[0].stood = np.array([[r, 200 + f, 50] for r in (-5, 5, 15) for f in (-5, 5, 15)], float)
        return len(made(m).cells)
    check("seen once, then he looked elsewhere: it still stands there", seen_once([1.5, 2.5, 3.5, 4.5]) > 0)
    check("seen once, then he looked there again and again without seeing it: it was noise", seen_once([0.0, 0.1, -0.1, 0.05]) == 0)

    st = stitch.Stitch(folder=tempfile.mkdtemp())
    v = stitch.View()
    v.n, v.back, v.pose, v.scan = 1, False, (0.0, 0.0, 0.0), object()
    v.cloud = np.array([[0.0, 1.0, 0.3, 200, 180, 90], [0.0, 2.0, 0.3] + list(stitch.LASER)], float)
    st.views.append(v)
    st.save = lambda all_=False: None
    st.forget_scans()
    check("the scanner was tipped otherwise than was said: its points go, those of the photo stay", v.scan is None and len(v.cloud) == 1 and v.cloud[0, 1] == 1.0, v.cloud)

    # The same in a program of its own
    import apart
    here, there = made(m2), solid.Solid(lambda: SITS)
    there.apart = apart.Apart()
    for _ in range(300):
        try:
            there.apart.ask("solid_rest", 0, [])
            break
        except apart.Gone:
            time.sleep(0.1)
    there._make = None                      # nothing may be done here
    there.update(m2, 0.0)
    some = [ghost, table, far]
    check("in a program of its own it is the same", len(here.cells) and np.array_equal(here.cells, there.cells) and here.things() == there.things() and np.array_equal(here.cubes, there.cubes))
    check("and what is left of named things too", here.rest(some) == there.rest(some) and there.rest_of(far) == here.rest_of(far))
    was, ask, v = len(there.things()), there.apart.ask, there.version
    m2.round(room, 0.2, 0.0)
    inside, go = threading.Event(), threading.Event()
    there.apart.ask = lambda *a, **k: inside.set() or go.wait(20) and ask(*a, **k)
    t = threading.Thread(target=lambda: there.update(m2, 50.0))
    t.start()
    inside.wait(20)
    t0 = time.monotonic()
    check("while it is worked out anew, whoever asks gets the last at once", there.update(m2, 60.0) is False and len(there.things()) == was and time.monotonic() - t0 < 0.5)
    go.set()
    t.join(30)
    check("and then the new", there.version == v + 1)

    # "Start over" on a map that was worked out only once
    once, m3 = solid.Solid(lambda: SITS), Map()
    m3.round(room, 0.0, 0.0)
    once.update(m3, 0.0)
    v, had = once.version, len(once.cubes)
    m3.views, m3.key = [], object()
    once.update(m3, 50.0)
    check("started over: nothing stands there, and the page is told", had and not len(once.cubes) and once.version != v, (had, len(once.cubes), v, once.version))

    print("\n%d passed, %d failed" % (passed[0], len(fails)))
    sys.exit(1 if fails else 0)
