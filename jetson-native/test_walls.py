#!/usr/bin/env python3
"""Test of walls.py: a garage with a door at each end, a tipped scanner, and moves that are a little wrong."""
import math
import os
import shutil
import sys
import tempfile
import threading
import time

ROOT = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = ROOT
import numpy as np

import apart
import stitch
import walls

bad, good = [], 0


def check(name, ok, *more):
    global good
    good += bool(ok)
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  " + repr(more)[:400]))
    if not ok:
        bad.append(name)


S = {"on": True, "turn": 0.0, "ahead": 0.0, "right": 0.0, "height": 1.0, "flip": False, "tilt": 0.0, "lean": 0.0}
SHAPE = (0.55, 0.45, 0.33)
rng = np.random.RandomState(5)
W, L = 7.0, 11.0                    # the same wall at both ends, as with two garage doors
BOXES = [(-3.2, 1.5, 0.9, 1.2), (-3.0, 5.5, 0.6, 1.9), (2.6, 3.0, 0.8, 0.7), (2.9, 6.5, 0.5, 1.5), (-2.5, 9.0, 0.7, 0.5), (2.4, 9.6, 0.9, 0.6)]


def turn_at(pose):
    a = np.radians(np.arange(0, 360, 1.5))
    d = np.stack([np.sin(a + pose[2]), np.cos(a + pose[2])], 1)
    far = np.full(len(a), 99.0)
    for x0, y0, x1, y1 in [(-W / 2, 0, W / 2, L)] + [(x - w / 2, y - h / 2, x + w / 2, y + h / 2) for x, y, w, h in BOXES]:
        for k, v in ((0, x0), (0, x1), (1, y0), (1, y1)):
            with np.errstate(all="ignore"):
                t = (v - pose[k]) / d[:, k]
                o = pose[1 - k] + t * d[:, 1 - k]
            lo, hi = ((y0, y1) if k == 0 else (x0, x1))
            ok = (t > 0.05) & (o >= lo) & (o <= hi)
            far = np.where(ok & (t < far), t, far)
    ok = far < 7.0
    return np.stack([np.degrees(a)[ok], far[ok] + 0.01 * rng.randn(ok.sum())], 1)


class Him(object):
    """What walls.py needs of awareness.Awareness."""
    def __init__(self, st):
        self.stitch, self._lock, self.known = st, threading.RLock(), True
        self.m = {"pose": {"x": 0.0, "y": 0.0, "h": 0.0, "err": 0.05, "herr": 0.02}, "mapping": True}
        self.odo, self.past, self.found = (0.0, 0.0, 0.0), [], 0

    def placed(self):
        return self.known

    def _pose(self):
        p = self.m["pose"]
        return p["x"], p["y"], p["h"]

    def odo_at(self, at):
        return min(self.past, key=lambda q: abs(q[0] - at))[1]

    def moves_at(self, whens):
        with self._lock:
            return [self.odo_at(at) for at in whens], self.odo, self._pose(), self.m["pose"]["err"], self.until

    until = float("inf")

    def by_walls(self, was, is_, err, found=False):
        x, y, h = stitch.add(is_, stitch.sub(was, self._pose()))
        self.m["pose"].update(x=x, y=y, h=h)
        if found:
            self.known, self.found = True, self.found + 1

    def goes(self, at, d):
        self.odo = stitch.add(self.odo, d)
        x, y, h = stitch.add(self._pose(), d)
        self.m["pose"].update(x=x, y=y, h=h)
        self.past = self.past[-100:] + [(at, self.odo)]


class Here(object):
    gone = False

    def ask(self, name, *args, **k):
        if self.gone:
            raise apart.Gone("not yet")
        return apart.JOBS[name](*args)


now, START = [100.0], (0.0, 2.0, 0.0)           # the map begins where he stands first
WAY = [(0.0, 2.0), (0.8, 5.0), (1.0, 8.0), (-0.5, 9.0), (-1.2, 7.0), (-0.8, 4.0), (0.0, 2.0)]


def truth():
    """A round: (place, direction) ten times a second."""
    out, h = [START] * 30, 0.0
    for (ax, ay), (bx, by) in zip(WAY, WAY[1:]):
        to = math.atan2(bx - ax, by - ay)
        for k in range(15):
            out.append((ax, ay, h + stitch.turned(to - h) * (k + 1) / 15.0))
        h += stitch.turned(to - h)
        n = int(math.hypot(bx - ax, by - ay) / 0.04)
        out += [(ax + (bx - ax) * k / n, ay + (by - ay) * k / n, h) for k in range(1, n + 1)]
    return out + [WAY[-1] + (h + stitch.turned(-h) * (k + 1) / 15.0,) for k in range(15)] + [START] * 30


def round_(him, w, way, wrong=(1.05, 0.02), jump=None):
    """Drives it. wrong: so much too far he counts, and so much he counts too much while he turns. Returns how far off he was, each time."""
    off, last = [], way[0]
    for n, at in enumerate(way):
        now[0] += 0.1
        d = stitch.sub(last, at)
        last = at
        him.goes(now[0], (d[0] * wrong[0], d[1] * wrong[0], d[2] * (1 + wrong[1])))
        if jump and n == jump[0]:
            x, y, h = stitch.add(him._pose(), jump[1])
            him.m["pose"].update(x=x, y=y, h=h)
        w.put(now[0], turn_at(at), S, SHAPE, 0.1, 0.0)
        w.step()
        t, p = stitch.sub(START, at), him._pose()
        off.append((math.hypot(t[0] - p[0], t[1] - p[1]), abs(stitch.turned(t[2] - p[2]))))
    return np.array(off)


folder = os.path.join(ROOT, "maps", "one")
st = stitch.Stitch(folder=folder)
os.makedirs(folder, exist_ok=True)
him = Him(st)
w = walls.Walls(him, Here(), clock=lambda: now[0])
check("nobody goes by a map that isn't there", not w.sure())
way = truth()
off = round_(him, w, way)
check("it says that it knows his place", w.sure() and w.count["fits"] > 20, w.state())
alone = Him(st)
idle = walls.Walls(alone, Here(), clock=lambda: -1.0)
blind = round_(alone, idle, way)
check("by his moves alone he is off after the round", blind[-1][0] > 0.15, blind[-1])
check("by the walls he isn't", off[-20:, 0].mean() < 0.06 and off[-1][1] < 0.02, off[-1])
check("nor on the way, and he doesn't jump", off[:, 0].max() < 0.35 and np.abs(np.diff(off[:, 0])).max() < 0.12, off[:, 0].max(), np.abs(np.diff(off[:, 0])).max())
off = round_(him, w, way, jump=(60, (0.3, 0.25, 0.06)))
check("a foot off: he is put right within seconds", off[60][0] > 0.3 and off[100:, 0].max() < 0.2 and off[-1][0] < 0.06, off[60], off[100:, 0].max(), off[-1])
p = w.places()
real = stitch.where(stitch.sub(START, (0.0, 0.0, 0.0)), np.array([[-W / 2, 3.3], [W / 2, 5.0], [0.0, L], [0.0, 0.0]]))
check("the walls of both ends and both sides are on it", all(np.hypot(*(p[:, :2] - q).T).min() < 0.2 for q in real), [float(np.hypot(*(p[:, :2] - q).T).min()) for q in real])
cells = w._cells
for _ in range(100):
    round_(him, w, [way[-1]])
check("while he stands it doesn't grow on and on", w._laid > 4 and w._cells - cells < 0.06 * cells, w._cells - cells, cells)

there = stitch.where(stitch.sub(START, (0.0, 0.0, 0.0)), np.array([[1.9, 6.0]]))
n = lambda: int((np.hypot(*(w.places()[:, :2] - there).T) < 0.3).sum())
BOXES.append((1.9, 6.0, 0.3, 0.3))
round_(him, w, way)
seen = n()
BOXES.pop()
round_(him, w, way)
round_(him, w, way)
check("somebody who stood there is on the map, and gone from it after he has walked away", seen >= 3 and n() == 0, seen, n())


def view(n, pose):
    v = stitch.View()
    v.n, v.pose, v.back, v.size, v.jpeg = n, pose, False, (640, 480), b"x"
    v.at, v.what, v.spot, v.sure = np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8), np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
    v.hidden, v.cloud = np.zeros(0, bool), np.zeros((0, 6), np.float32)
    return v


# ---- photos lie where he stood
st.views = [view(1, (0.0, 0.0, 0.0)), view(2, (0.0, 1.0, 0.0)), view(3, (0.0, 2.2, 0.0))]
st.links = [(1, 2, (0.0, 3.0, 0.0), np.eye(3) * 400.0, "landmarks"), (2, 3, (0.0, 1.0, 0.0), np.eye(3) * 400.0, "landmarks")]
st.hold(1, (0.0, 0.0, 0.0))
st.hold(2, (0.0, 1.0, 0.0))
st.solve()
at = st.poses()
check("photos that the scanner has placed don't move, others go along with them", at[2] == (0.0, 1.0, 0.0) and abs(at[3][1] - 2.0) < 0.02, at)
check("most of them are held", st.holds())
st.hold(3, (0.0, 2.1, 0.0))
st.views[1].pose = (5.0, 5.0, 1.0)
st.solve()
check("what moves one of them is undone", st.poses()[2] == (0.0, 1.0, 0.0), st.poses())
version = st.points_version
st.show_walls(p)
check("the walls are drawn", st.points_version != version and len(st.cloud()[1]) >= 4 * min(len(p), stitch.SHOW), len(st.cloud()[1]))

# ---- off and on again
st.save()
w.save()
for v in st.views:
    st._write(v.n, st._arrays(v))
    with open(os.path.join(folder, "%d.jpg" % v.n), "wb") as f:
        f.write(v.jpeg)
st2 = stitch.Stitch(folder=folder)
check("the photos are still held after a start", len(st2.views) == 3 and st2.holds(), len(st2.views))
for name, k in (("in the middle of the way", 150), ("near the other door", 190)):
    him2 = Him(st2)
    him2.known = False
    w2 = walls.Walls(him2, Here(), clock=lambda: now[0])
    off = round_(him2, w2, way[k:k + 70])
    check("he was carried while he was off, %s: he finds himself" % name, him2.found == 1 and off[-1][0] < 0.2 and off[-1][1] < 0.05, him2.found, off[-1], w2.state())
him2 = Him(st2)
him2.known = False
boxes, BOXES[:] = list(BOXES), [(0.5, 3.4, 2.0, 0.3), (-1.9, 4.0, 0.3, 3.0), (1.9, 1.0, 0.3, 3.0), (-1.0, 0.7, 1.0, 0.3)]
w2 = walls.Walls(him2, Here(), clock=lambda: now[0])
cells = w2.hit.copy()
round_(him2, w2, [(0.0, 2.0, 0.1)] * 60)
check("somewhere that isn't on the map: he says that he doesn't know, and draws nothing", him2.found == 0 and not w2.sure() and (w2.hit >= 1).sum() <= max(1, (w2.hit >= 1).sum()) and not w2._changed, him2.found)
BOXES[:] = boxes

# ---- what goes wrong
him.known, h = True, Here()
w.apart, h.gone = h, True
n = dict(w.count)
round_(him, w, way[:20])
check("without the other program nothing happens, and nobody waits", w.count == dict(n, gone=w.count["gone"]) and w.count["gone"] > n["gone"], n, w.count)
st.clear()
h.gone = False
round_(him, w, way[:1])
check("a new map begins empty", (w.hit >= 2).sum() == 0 and len(w._new) < 2 and not os.path.exists(os.path.join(folder, walls.FILE)))
p = apart.Apart()
w.apart, t, n = p, time.time(), w.count["new"] + w.count["fits"]
while time.time() - t < 40 and w.count["new"] + w.count["fits"] < n + 3:
    round_(him, w, [way[0]] * 5)
    time.sleep(0.02)
check("and in a program of its own it works as here", w.count["new"] + w.count["fits"] >= n + 3, w.state())
p.close()

# ---- while awareness.py holds its lock nearly all the time, as on the busy robot
import awareness

m = awareness.Awareness()
m.stitch, m.m["mapping"], m.m["lost"], m.unsure = him.stitch, True, False, False
w3, done, seen = walls.Walls(m, None), [False], [START]
HOLDS_S, went = 0.45, [(0.0, m.odo)]


class Slow(Here):
    def ask(self, name, *args, **k):
        time.sleep(0.12)                            # as on the robot
        return Here.ask(self, name, *args)


def then(at):
    with m._lock:
        time.sleep(0.01)                            # so long he may wait there until Python lets him go on
        return next((o for t, o in reversed(went) if t <= at), went[0][1])


m.odo_at, w3.apart = then, Slow()


def steps():
    while not done[0]:
        with m._lock:
            m._settle_walls()
            time.sleep(HOLDS_S)
            d = (0.0, 0.2 * HOLDS_S, 0.0) if seen[0][1] < 8.5 else (0.0, 0.0, 0.0)
            m.odo, seen[0] = stitch.add(m.odo, d), stitch.add(seen[0], d)
            m.m["pose"].update(zip("xyh", stitch.add(m._pose(), d)))
            went.append((time.monotonic(), m.odo))
        time.sleep(0.1)


t = threading.Thread(target=steps)
t.start()
begun, each = time.monotonic(), []
while time.monotonic() - begun < 12.0:
    w3.put(time.monotonic(), turn_at(seen[0]), S, SHAPE, 0.1, 0.0)
    a = time.monotonic()
    w3.step()
    each.append(time.monotonic() - a)
    time.sleep(0.2)
done[0] = True
t.join()
looks = w3.count["new"] + w3.count["fits"]
print("looks in 12 s: %d, the longest step %.2f s" % (looks, max(each)))
check("a look waits for one step of his at most, not for one after the other", looks >= 12 and max(each) < 2 * HOLDS_S, looks, max(each), w3.state())
m.by_walls(m._pose(), stitch.add(m._pose(), (0.2, 0.0, 0.0)), 0.04)
x = m._pose()
m._lock.acquire()
t = threading.Thread(target=lambda: m.by_walls(x, stitch.add(x, (0.2, 0.0, 0.0)), 0.04))
t.start()
t.join(5)
check("what it found is left there without waiting", not t.is_alive() and m._pose() == x and len(m._owed) == 1)
m._lock.release()
p = m.moves_at([])[2]
check("and counted once, before anybody asks where he is", abs(math.hypot(p[0] - x[0], p[1] - x[1]) - 0.2) < 1e-6 and not m._owed and m.moves_at([])[2] == p, x, p)

# ---- looking at what is around him takes long. Nobody waits for that
slow, counts = awareness.Awareness(), []
slow.places = lambda: time.sleep(0.6) or []
slow.depth = lambda: time.sleep(0.6)
count = slow._count
slow._count = lambda: counts.append(time.monotonic()) or count()
t = threading.Thread(target=slow.tick)
t.start()
time.sleep(0.2)
a, longest = time.monotonic(), 0.0
while t.is_alive():
    b = time.monotonic()
    slow.moves_at([])
    longest = max(longest, time.monotonic() - b)
    time.sleep(0.01)
t.join()
check("his place can be asked for while he looks around", longest < 0.2 and time.monotonic() - a > 0.8, longest)
check("and his moves are counted in between", len(counts) >= 2, counts)

# ---- but who drives by what is around him never gets it half told
import drive_to

half, near_, told = awareness.Awareness(), [], []
view = {"back": False, "ahead": 0.3, "camera": 1.0, "side": 0.0, "tilt": 15, "fov": 60}
half.places = lambda: [([(0.0, 1.5, 0.5, 0.0)] * 4, view)]                 # one camera sees something there
half.depth = lambda: "deep"                                                 # a better one sees that it isn't so: worked out before _telling,
half._prepare_distances = lambda deep, now: deep
half._apply_distances = lambda ready: time.sleep(0.5) or half.near.clear()  # and told under it, slowly here
half.stitch = None
d = drive_to.DriveTo(lambda: None, lambda: half) if hasattr(drive_to, "DriveTo") else drive_to.start(lambda: None, lambda: half)
t = threading.Thread(target=half.tick)
t.start()
time.sleep(0.2)
between = len(half.near.spots())
b = time.monotonic()
half.moves_at([])
quick_ = time.monotonic() - b
got = d._close_now()
t.join()
check("half told there is something", between > 0, between)
check("he drives by it only when all is told, and his place can be had meanwhile", not got[0] and time.monotonic() - b > 0.15 and quick_ < 0.1, got[0], quick_)

# ---- a turn of the scanner from after the last count waits for the next: where he stood then isn't known yet
him4 = Him(him.stitch)
w4, looked = walls.Walls(him4, Here(), clock=lambda: now[0]), []
w4.apart.ask = lambda *a, **k: (looked.append(1) if a[1] == "here" else None) or Here.ask(w4.apart, *a)
round_(him4, w4, [START] * 15)
n, him4.until = len(looked), now[0]
round_(him4, w4, [START] * 12)
held = len(looked) - n
him4.until = float("inf")
round_(him4, w4, [START] * 15)
check("a turn from after the last count waits for the next", held <= 1 and len(looked) > n + held, n, held, len(looked))
shutil.rmtree(ROOT, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, len(bad)))
sys.exit(1 if bad else 0)
