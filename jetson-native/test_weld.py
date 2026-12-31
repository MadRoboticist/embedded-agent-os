#!/usr/bin/env python3
"""Test of weld.py: photos from different spots join the pieces of a map that fell apart."""
import math
import os
import sys
import tempfile
import threading
import time
import types

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import apart
import scans
import spots
import stitch
import weld

good = bad = 0


def check(name, ok, *more):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else repr(more)[:400], flush=True)


UP = {"camera": 1.1, "tilt": 3.0, "fov": 55.0, "ahead": 0.0, "side": 0.0, "yaw": 0.0, "lean": 0.0, "bend": 0.0}
rnd = np.random.RandomState(3)
# A room of 8 x 10 m with things along the walls, and details on all of them
WALLS = [(-4, -4, 4, -4), (4, -4, 4, 6), (4, 6, -4, 6), (-4, 6, -4, -4), (-4, 1, -2.9, 1), (-2.9, 1, -2.9, 2.4), (4, -1, 3, -1), (3, -1, 3, -2), (1.0, 6, 1.0, 5.2), (1.0, 5.2, 2.2, 5.2), (-2, -4, -2, -3.2), (-2, -3.2, -.8, -3.2)]
spots_ = []
for x1, y1, x2, y2 in WALLS:
    n = int(90 * math.hypot(x2 - x1, y2 - y1))
    k = rnd.uniform(0, 1, n)
    off = rnd.uniform(-.25, .25, (n, 2))
    spots_.append(np.stack([x1 + k * (x2 - x1) + off[:, 0], y1 + k * (y2 - y1) + off[:, 1], rnd.uniform(0.0, 2.3, n)], 1))
POINTS = np.concatenate(spots_)
CODES = rnd.randint(0, 256, (len(POINTS), 32)).astype(np.uint8)


def photo(st, at, scan=True):
    """What the camera would see from there."""
    v = stitch.View()
    v.back, v.cam, v.size = False, dict(UP, back=False, own=stitch.UP), (360, 480)
    lens = st._lens(v)
    q = np.concatenate([stitch.where(stitch.sub(at, (0.0, 0.0, 0.0)), POINTS[:, :2]), POINTS[:, 2:]], 1)
    p, front = lens.pixels(q)
    ok = np.nonzero(front & (p[:, 0] > 2) & (p[:, 1] > 2) & (p[:, 0] < 478) & (p[:, 1] < 358))[0]
    v.at, v.what = (p[ok] + rnd.normal(0, 0.4, (len(ok), 2))).astype(np.float32), CODES[ok]
    if scan:
        out = []
        for a in np.arange(140) * 2 * math.pi / 140:
            dx, dy, best = math.sin(a + at[2]), math.cos(a + at[2]), 99.0
            for x1, y1, x2, y2 in WALLS:
                ex, ey = x2 - x1, y2 - y1
                den = dx * ey - dy * ex
                if abs(den) > 1e-9:
                    t, u = ((x1 - at[0]) * ey - (y1 - at[1]) * ex) / den, ((x1 - at[0]) * dy - (y1 - at[1]) * dx) / den
                    best = t if t > 0.1 and 0 <= u <= 1 and t < best else best
            out.append((math.sin(a) * best, math.cos(a) * best))
        v.scan = scans.Scan(np.array(out) + rnd.normal(0, 0.01, (len(out), 2)), (0.0, 0.0))
    v.n = stitch.new_id()
    return v


def garage(places, wrong, scan=True):
    """A map from these spots. On it each of them lies where wrong puts it, and only a guess from the stick holds them together."""
    st = stitch.Stitch(mount=lambda back: dict(UP, back=back), folder=tempfile.mkdtemp())
    st.save = lambda *a: None
    true, last = {}, None
    for k, (x, y, h) in enumerate(places):
        first = None
        for turn in np.arange(0, 360, 30.0):
            at = x, y, stitch.turned(h + math.radians(turn))
            v = photo(st, at, scan)
            v.pose = stitch.add(wrong[k], stitch.sub((x, y, 0.0), at))
            true[v.n] = at
            if first is None:
                first = v
                if last is not None:
                    st.links.append((last.n, v.n, stitch.sub(last.pose, v.pose), np.diag([3.0, 3.0, 5.0]), "moves"))
            else:
                st.links.append((last.n, v.n, (0.0, 0.0, stitch.turned(v.pose[2] - last.pose[2])), np.diag([625.0, 625.0, 5000.0]), "landmarks"))
            st.views.append(v)
            last = v
    return st, true


def off(st, true):
    """How far off the photos lie beside the first one: (metres, degrees) at most."""
    a, out = st.views[0], [0.0, 0.0]
    for v in st.views[1:]:
        p, q = stitch.sub(a.pose, v.pose), stitch.sub(true[a.n], true[v.n])
        out = max(out[0], math.hypot(p[0] - q[0], p[1] - q[1])), max(out[1], math.degrees(abs(stitch.turned(p[2] - q[2]))))
    return out


def join(st, other=None):
    """All steps at once, here."""
    class Here(object):
        def ask(self, name, *args, **k):
            return apart.JOBS[name](*args)
    w = weld.Welder(other or Here())
    for _ in range(500):
        got = w.step(st)
        if got != "more":
            return w, got
    return w, "never done"


SPOTS = [(0.0, 0.0, 0.0), (-1.7, 0.6, 0.4), (0.8, 2.6, -0.5)]
WRONG = [(0.0, 0.0, 0.0), (-2.2, -1.3, 1.2), (3.5, -2.0, -1.4)]
st, true = garage(SPOTS, WRONG)
a, b = [weld.Photo(st, v) for v in (st.views[0], st.views[24])]
near = min((v for v in st.views[24:]), key=lambda v: abs(stitch.turned(true[v.n][2])))
p = weld.pair(a, weld.Photo(st, near))
want = stitch.sub(true[a.n], true[near.n])
check("two photos tell the turn and the direction", p and abs(p["turn"] - want[2]) < 0.01 and abs(stitch.turned(p["way"] - math.atan2(want[0], want[1]))) < 0.05, p, want)
check("photos of different things tell nothing", weld.pair(a, weld.Photo(st, min(st.views[24:], key=lambda v: -abs(stitch.turned(true[v.n][2] - true[a.n][2]))))) is None)

before = off(st, true)
w, got = join(st)
check("the pieces are tied", isinstance(got, dict) and got["tied"] >= 2, got)
check("they belong elsewhere than they lie", before[0] > 2 and before[1] > 60, before)
check("the map takes it over", weld.put(st, got))
now = off(st, true)
check("now each of them lies where it belongs", now[0] < 0.12 and now[1] < 1.5, before, now)
st.solve()
check("and stays there when the map is fitted together again", off(st, true)[0] < 0.12, off(st, true))
again = next(q for q in (w.step(st) for _ in range(50)) if q != "more")
if again is not None:
    was = st.poses()
    weld.put(st, again)
    check("comparing once more moves nothing", all(math.hypot(p[0] - was[n][0], p[1] - was[n][1]) < 0.03 for n, p in st.poses().items()))
    again = next(q for q in (w.step(st) for _ in range(50)) if q != "more")
check("then there is nothing more to do", again is None, again)

st, true = garage(SPOTS, SPOTS)
w, got = join(st)
weld.put(st, got)
check("a map that is right stays right", off(st, true)[0] < 0.10 and off(st, true)[1] < 1.5, off(st, true))

st, true = garage(SPOTS[:2], WRONG[:2], scan=False)
w, got = join(st)
if isinstance(got, dict):
    weld.put(st, got)
check("without the laser scanner at least the directions are right", off(st, true)[1] < 1.5, off(st, true))

# Something that looks alike in two places: one photo pair says something else than all the others
st, true = garage(SPOTS, SPOTS)
photos = [weld.Photo(st, v) for v in st.views]
spot = weld.spots(st)
pairs = [(x.n, y.n, weld.pair(x, y)) for i, y in enumerate(photos) for x in photos[:i] if spot[x.n] != spot[y.n]]
pairs = [q for q in pairs if q[2]]
lie = dict(turn=2.0, way=1.0, far=None, n=40, of=50, s=(0.01, 0.02))
got = weld.lay(photos, spot, st.links, pairs + [(photos[1].n, photos[14].n, lie)])
weld.put(st, got)
check("one pair that lies is outvoted", off(st, true)[0] < 0.12 and not got["fits"][-1], off(st, true))
got = weld.lay(photos, spot, st.links, [(photos[1].n, photos[14].n, dict(lie))])
check("and by itself it ties nothing", got is None, got and got["tied"])

# On Dave's map a wrong turn on one spot had put a garage door there twice: his cameras saw him turn, his count of it was 50 degrees off
st, true = garage(SPOTS[:2], SPOTS[:2])
for v in st.views:
    v.pose = true[v.n]
for v in st.views[18:]:
    v.pose = (v.pose[0], v.pose[1], stitch.turned(v.pose[2] + 0.9))
at = st.poses()
st.links = [(a, b, stitch.sub(at[a], at[b]), i, how) for a, b, p, i, how in st.links]
before = off(st, true)
w, got = join(st)
check("a wrong turn on one spot is found and put right", isinstance(got, dict) and weld.put(st, got) and before[1] > 45 and off(st, true)[1] < 2.0, before, off(st, true), got and got["agree"])

# Two photos lie where they don't belong. He looked there again, and again, and nothing of it was there
st, true = garage([(0.0, 0.0, 0.0), (0.05, 0.0, 0.1), (0.0, 0.05, 0.05)], [(0.0, 0.0, 0.0)] * 3)
for v in st.views:
    v.pose = true[v.n]
st.links = [(a, b, stitch.sub(true[a], true[b]), i * 30 if how == "moves" else i, how) for a, b, p, i, how in st.links]
odd = []
for h in (0.05, 0.5):
    v = photo(st, (0.8, 2.6, h + 1.5))
    v.pose = (0.0, 0.0, h)
    odd.append(v.n)
    st.links.append((st.views[-1].n, v.n, stitch.sub(st.views[-1].pose, v.pose), np.diag([3.0, 3.0, 5.0]), "moves"))
    st.views.append(v)
alone = photo(st, (0.8, 2.6, 0.0))
alone.pose = (2.5, 2.6, 0.0)                    # nobody looked here again: that proves nothing
st.links.append((st.views[-1].n, alone.n, stitch.sub(st.views[-1].pose, alone.pose), np.diag([3.0, 3.0, 5.0]), "moves"))
st.views.append(alone)
photos = [weld.Photo(st, v) for v in st.views]
pairs = [(a.n, b.n, weld.pair(a, b)) for i, b in enumerate(photos[:36]) for a in photos[:i] if abs(stitch.turned(a.pose[2] - b.pose[2])) < 0.7]
spins = [(a, b, weld.spin(*[next(p for p in photos if p.n == n) for n in (a, b)])) for a, b in weld.turned_here(photos[:36])]
got = weld.spare(photos, [s for s in spins if s[2]], [p for p in pairs if p[2]])
check("what isn't there when he looks again comes off, the rest stays", sorted(got["unseen"]) == sorted(odd), len(got["unseen"]))
st.take_out(set(got["unseen"]), True)
check("he still knows where the others lie", len(st.views) == 37 and len(spots.shown(st.views, st.links)) >= 36 and set(n for l in st.links for n in l[:2]) == set(v.n for v in st.views), len(spots.shown(st.views, st.links)))
inner = st.views[5].n
st.take_out({inner}, True)
check("one out of the middle leaves no gap", len(spots.shown(st.views, st.links)) >= 35, len(spots.shown(st.views, st.links)))

# In the other program, and a photo that comes meanwhile
other = apart.Apart(nice=5)
st, true = garage(SPOTS[:2], WRONG[:2])
end, w, got = time.monotonic() + 60, weld.Welder(other), None
while time.monotonic() < end and not isinstance(got, dict):
    got = w.step(st)
    time.sleep(0.05 if got == "more" else 0.2)
check("the other program does the same", isinstance(got, dict) and weld.put(st, got) and off(st, true)[1] < 1.5, got)
st, true = garage(SPOTS[:2], WRONG[:2])
w, got = join(st)
v = photo(st, (SPOTS[1][0], SPOTS[1][1], 0.1))      # he added a photo meanwhile, as he believes he stands: beside the last one
last = st.views[-1]
true[v.n] = (SPOTS[1][0], SPOTS[1][1], 0.1)
v.pose = stitch.add(last.pose, stitch.sub(true[last.n], true[v.n]))
st.links.append((last.n, v.n, stitch.sub(last.pose, v.pose), np.diag([625.0, 625.0, 5000.0]), "landmarks"))
st.views.append(v)
check("he added a photo meanwhile: it goes along with the one before it", weld.put(st, got) and off(st, true)[1] < 1.5 and any(v.n in l[:2] for l in st.links), off(st, true))
st.take_out({st.views[3].n})
check("he took one off meanwhile: the result is not taken over", weld.put(st, got) is False)
other.close()
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
