#!/usr/bin/env python3
"""Photos that hang together with nothing on the map: which of them are shown, and the second try to find their place. In a made-up room whose
pictures and distances are both worked out."""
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
SIZE = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (848, 480)       # 480 270 is what it gives on USB 2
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
    return out


def points(pose):
    return depth.points(raw(pose), LENS, depth.PHOTO_M, depth.fine(SIZE[0])).dot(depth.axes(SITS)) + np.array(depth.eye(SITS))


def photo(st, pose, deep=True, plain=False):
    img = scene.picture(SITS, pose)
    if plain:
        img = cv2.add(np.full_like(img, 140), rnd.randint(0, 6, img.shape).astype(np.uint8))
    v = st.look(img, False, cam=dict(SITS))
    if deep:
        st.measured(v, points(pose), img)
    return v, img


import spots

REAL = {}
SURE = np.diag([0.02 ** -2, 0.02 ** -2, 0.01 ** -2])


def turn(st, at, n, believed, first=0.0, of=None):
    """n photos of a turn on the spot at a real place, put on the map around another one."""
    out = []
    for k in range(n):
        real = (at[0], at[1], at[2] + first + 0.35 * k)
        v, _ = photo(st, real)
        v.n, v.pose = stitch.new_id(), stitch.add(believed, stitch.sub(at, real))
        REAL[v.n] = real
        if out:
            st.links.append((out[-1].n, v.n, stitch.sub(REAL[out[-1].n], real), SURE, "landmarks"))
        st.views.append(v)
        out.append(v)
    return out


def loose(a, b, way, turn_):
    return a.n, b.n, stitch.sub(a.pose, b.pose), np.diag([way ** -2, way ** -2, turn_ ** -2]), "moves"


st = stitch.Stitch(mount=lambda back=False: dict(SITS, known=True), folder=tempfile.mkdtemp())
A = turn(st, (2.2, 1.2, 0.0), 16, (0.0, 0.0, 0.0))
B = turn(st, (1.7, 1.9, 0.3), 6, (1.6, -0.9, 0.8))
st.links.append(loose(A[-1], B[0], 1.5, 0.5))
C = turn(st, (2.6, 1.5, 0.0), 4, (0.4, 0.3, 0.0))
st.links.append(loose(B[-1], C[0], 1.5, 0.5))
off = st.unplaced()
check("a new turn doesn't make the map disappear", not off & set(v.n for v in A) and not off & set(v.n for v in C), len(off))
check("what may lie anywhere isn't drawn", off == set(v.n for v in B), len(off))
near = st.links + [loose(A[-1], B[0], 0.3, 0.05)]
check("what is known to a foot is", len(spots.shown(st.views, near)) == len(st.views))
far = st.links + [loose(A[-1], B[0], 0.45, 0.05), loose(B[-1], C[0], 0.45, 0.05)]
check("nor does it reach on from one to the next", len(spots.shown(st.views[:-4] + C[:3] + [A[0]], far)) == len(A) + len(B))

tried = []
while True:
    got = spots.second_try(st, tried=tried)
    if got is None:
        break
    tried.append(got[0])
    st.links += got[1]
    st.solve()
wrong = []
for G in (B, C):
    d = [stitch.sub(stitch.sub(A[0].pose, v.pose), stitch.sub(REAL[A[0].n], REAL[v.n])) for v in G]
    wrong.append((max(math.hypot(p[0], p[1]) for p in d), max(abs(stitch.turned(p[2])) for p in d)))
print("     off by %s" % ", ".join("%.0f cm %.1f deg" % (100 * w, math.degrees(h)) for w, h in wrong))
check("the second try puts them where they belong", max(w[0] for w in wrong) < 0.12 and max(w[1] for w in wrong) < 0.05, wrong)
check("then all are shown", not st.unplaced())
check("and it has nothing left to do", spots.second_try(st, tried=tried) is None)

# another room must not be tied to this one, however much he tries
other = virtual.World(tempfile.mkdtemp())
other.things_there = [{"name": "a shelf", "x": 0.4, "y": 2.0, "z": 0.0, "w": 0.4, "l": 1.4, "h": 1.7, "turn": 0.0}, {"name": "a bed", "x": 3.0, "y": 4.4, "z": 0.0, "w": 1.6, "l": 1.9, "h": 0.5, "turn": 0.1}]
other.room = 0.0, 5.6, 0.0, 6.0
world, scene = other, virtual.Scene(other)
D = turn(st, (2.8, 2.0, 0.0), 8, (0.5, 0.5, 0.2))
st.links.append(loose(C[-1], D[0], 2.0, 0.8))
got = spots.second_try(st, tried=tried)
check("photos of another room are not tied to this one", got is not None and got[1] == [], got and [(l[2], l[4]) for l in got[1]])
check("a person who wants him ends it", spots.second_try(st, lambda: True)[1] is None)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
