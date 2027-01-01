#!/usr/bin/env python3
"""The depth camera's distances in the photos of his map: their shape, their details, and how photos are laid together by them. In a made-up room
whose pictures and distances are both worked out, so it is known where everything really is."""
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


def truth(v, pose):
    """How far everything really is in the squares of v.far."""
    lens = stitch.Lens(SITS, v.size[1], v.size[0])
    n = stitch.FAR_N
    j, i = np.mgrid[0:n, 0:n]
    rays = lens.rays(np.stack([(i.ravel() + 0.5) * lens.w / n, (j.ravel() + 0.5) * lens.h / n], 1).astype(float))
    size, eye = np.linalg.norm(rays, axis=1), lens.eye(pose)
    d = np.concatenate([stitch.where((0.0, 0.0, pose[2]), rays[:, :2]), rays[:, 2:]], 1) / size[:, None]
    return (world.cast(eye, d) / size).reshape(n, n)


st = stitch.Stitch(folder=tempfile.mkdtemp())
at = (2.2, 1.2, 0.0)
v, img = photo(st, at)
real, far = truth(v, at), v.far / 1000.0
ok = far > 0
off = np.abs(far[ok] - real[ok]) / real[ok]
check("most of the photo has a measured distance", ok[real < 5].mean() > 0.7, ok[real < 5].mean())
check("and it is right", np.median(off) < 0.016 and (off < 0.08).mean() > 0.93, (np.median(off), (off < 0.08).mean()))
known = v.sure > 0
spots, lens = v.spot[known], st._lens(v)
eye = lens.eye()
d = spots - eye
size = np.linalg.norm(d, axis=1)
there = world.cast(np.concatenate([stitch.where(at, eye[None, :2])[0], eye[2:]]), np.concatenate([stitch.where((0, 0, at[2]), d[:, :2]), d[:, 2:]], 1) / size[:, None])
check("its details have their place from a single photo", known.sum() > 60 and np.median(np.abs(there - size)) < 0.06, (known.sum(), len(v.at), np.median(np.abs(there - size))))

# the shape, without the network, and with one whose answer is bent
s = st.shape_of(v)
big = cv2.resize(real.astype(np.float32), (relief.KEPT, relief.KEPT), interpolation=cv2.INTER_NEAREST)
check("it has a shape before the network has looked at it", s is not None and np.nanmedian(np.abs(s.z - big) / big) < 0.02)
j, i = np.mgrid[0:relief.KEPT, 0:relief.KEPT] / float(relief.KEPT)
v.deep = ((1 / big * (1 + 0.35 * (i - 0.5)) - 0.28) / 0.9 * 1000).astype(np.float32)
v.shape = None
with_, v.shape = st.shape_of(v), None
hide, v.far = v.far, None
v.sure[:] = 0
without = st.shape_of(v)
v.far, v.shape = hide, None
err = lambda s: float(np.nanmean(np.abs(s.z - big) / big)) if s is not None else 9.0
check("with the network's answer it is complete, and still right", np.isfinite(with_.z).mean() > 0.95 and err(with_) < 0.03, (np.isfinite(with_.z).mean(), err(with_)))
check("which the network alone is not", err(without) > 2 * err(with_), (err(without), err(with_)))
cut = hide.copy()
cut[20:40, 20:40] = 0
v.far, v.shape = cut, None
v.sure[:] = 0
s = st.shape_of(v)
m = np.zeros((relief.KEPT, relief.KEPT), bool)
m[42:78, 42:78] = True
check("a hole in it is filled so that it fits its surroundings", np.nanmedian(np.abs(s.z - big)[m] / big[m]) < 0.06, np.nanmedian(np.abs(s.z - big)[m] / big[m]))
v.far, v.shape, v.deep = hide, None, None
st._place_details(v)


# two photos
def wrong(got, a, b):
    d = stitch.sub(got[0], stitch.sub(a, b))
    return math.hypot(d[0], d[1]), abs(d[2])


moves = [((2.2, 1.2, 0.0), (2.35, 1.5, 0.12)), ((2.2, 1.2, 0.0), (2.2, 1.2, 0.25)), ((1.6, 1.4, -0.2), (1.9, 1.7, -0.05)), ((2.6, 1.0, 0.3), (2.4, 1.35, 0.1))]
marks, bare = [[], []], []
for a, b in moves:
    guess = stitch.add(stitch.sub(a, b), (rnd.normal(0, 0.05), rnd.normal(0, 0.05), rnd.normal(0, 0.03)))
    for deep in (False, True):
        va, vb = photo(st, a, deep)[0], photo(st, b, deep)[0]
        got = st.by_landmarks(va, vb, guess)
        marks[deep].append(wrong(got, a, b) if got else (9.0, 9.0))
    pa, pb = photo(st, a, True, True)[0], photo(st, b, True, True)[0]
    check("photos of plain gray have nothing to go by", st.by_landmarks(pa, pb, guess) is None)
    got = st.by_shape(pa, pb, guess)
    # Only in the directions that it says it knows: along the far wall it can't
    size, ways = np.linalg.eigh(np.linalg.inv(got[1])[:2, :2]) if got else ([1.0], np.eye(2))
    d = np.array(stitch.sub(got[0], stitch.sub(a, b))) if got else np.full(3, 9.0)
    bare.append((max([abs(ways[:, k].dot(d[:2])) for k in range(len(size)) if size[k] < 0.35 ** 2] or [9.0]), abs(d[2])))
print("     by details without distances: %s, with: %s" % tuple([", ".join("%.0f cm" % (100 * w[0]) for w in m) for m in marks]))
print("     by the shape alone: %s" % ", ".join("%.1f cm %.2f deg" % (100 * w[0], math.degrees(w[1])) for w in bare))
check("details with measured distances tell how far he went", max(w[0] for w in marks[1]) < 0.05 and max(w[1] for w in marks[1]) < 0.02, marks[1])
check("without them they tell less", sum(w[0] for w in marks[0]) > sum(w[0] for w in marks[1]), marks[0])
check("the shape alone does, too, where there is nothing to see", max(w[0] for w in bare) < 0.04 and max(w[1] for w in bare) < 0.04, bare)

# where it must not say too much
a, b = (2.2, 1.2, 0.0), (0.9, 1.2, -2.4)
check("photos of different places don't fit", st.by_shape(photo(st, a)[0], photo(st, b)[0], (0.1, 0.1, 0.05)) is None)
things, world.things_there = world.things_there, []
a, b = (2.2, 2.2, 0.0), (2.0, 2.3, 0.0)
world.room = -20.0, 20.0, 0.0, 5.2
va, vb = photo(st, a, True, True)[0], photo(st, b, True, True)[0]
got = st.by_shape(va, vb, (0.0, 0.0, 0.03))
cov = np.linalg.inv(got[1]) if got else None
check("along a plain wall it knows how far away that is, and says that it doesn't know how far along", got and abs(got[0][1] - 0.1) < 0.03 and cov[1, 1] < 0.03 ** 2 and cov[0, 0] > 0.2 ** 2,
      got and (got[0], np.sqrt(np.diag(cov))))
world.things_there, world.room = things, (0.0, 4.4, 0.0, 5.2)

# a map of them, begun with places that are off
for deep in (False, True):
    m = stitch.Stitch(folder=tempfile.mkdtemp())
    said, real_, now = (2.2, 1.2, 0.0), [], (2.2, 1.2, 0.0)
    for k in range(7):
        new = (2.2 + 0.12 * k, 1.2 + 0.1 * k, 0.06 * k)
        said = stitch.add(said, stitch.add(stitch.sub(now, new), (rnd.normal(0, 0.03), 0.02, 0.02) if k else (0, 0, 0)))
        now = new
        v, img = photo(m, new, deep, k % 2 == 1)            # every other one shows nothing but plain gray
        said = m.keep(v, said, img, 0.05 + 0.04 * k, 0.02 + 0.02 * k)
        real_.append(new)
    off = max(math.hypot(v.pose[0] - r[0], v.pose[1] - r[1]) for v, r in zip(m.views, real_))
    print("     a map of 7 photos, %s distances: %.0f cm off at most, %s" % ("with" if deep else "without", 100 * off, sorted(set(l[4] for l in m.links))))
    if deep:
        check("a map of photos lies where they were taken", off < 0.07, off)
        n = stitch.Stitch(folder=m.folder)
        m.save()
        n = stitch.Stitch(folder=m.folder)
        check("and is so when it is loaded again", len(n.views) == 7 and all((a.far == b.far).all() for a, b in zip(m.views, n.views)) and any(l[4] == "depth" for l in n.links))
        check("a photo's distances need little room", all(len(cv2.imencode(".png", v.far)[1]) < 12000 for v in m.views))
# the way a photo takes in him: it keeps the picture of distances, also in the map's folder and in the file of it
if len(sys.argv) < 3:
    import io
    import zipfile
    import awareness
    cams, got = {"pose": (2.2, 1.2, 0.0)}, {}
    s = depth.fine(SIZE[0])

    def full(pose):
        """raw() only measures the pixels that points() looks at. This is a picture without gaps, as the camera gives it."""
        z = raw(pose)[s // 2::s, s // 2::s]
        return np.repeat(np.repeat(z, s, 0), s, 1)[:SIZE[1], :SIZE[0]]
    eye = depth.Depth(lambda: None, lambda which: SITS)
    eye.floor, eye._typed = (SITS["camera"], SITS["tilt"], SITS["lean"]), [False] + [round(float(SITS.get(k) or 0.0), 3) for k in ("camera", "tilt", "lean", "yaw", "ahead", "side")]
    at = [100.0]
    m = awareness.Awareness(shots=lambda: [(scene.picture(SITS, cams["pose"]), (0.0, 0.0, 0.0), None, False, dict(SITS))], clock=lambda: at[0])
    m.depth, m.shape = eye.take, eye.shape
    m.map_action({"do": "new", "name": "x"})
    for _ in range(30):
        at[0] += 0.3
        eye.take_in(full(cams["pose"]), LENS, SITS)
        m.tick()
        m.stitch_now()
        if m.stitch.views:
            break
    w = m.stitch.views[0] if m.stitch.views else None
    check("a photo that he takes keeps what the depth camera saw", w is not None and w.range is not None and w.far is not None, (len(m.stitch.views), w and w.far is not None))
    if w is not None and w.range is not None:
        q, ok = depth.kept(*w.range)
        k = points(cams["pose"])
        off = np.array([(q[ok] - a)[np.linalg.norm(q[ok] - a, axis=1).argmin()] for a in k[::41]])
        check("at its place", np.abs(np.median(off, 0)).max() < 0.02, np.median(off, 0))
        m.stitch.save(True)
        r = stitch.Stitch(folder=m.stitch.folder).views[0].range
        check("and after a restart", r is not None and (np.asarray(r[0]) == np.asarray(w.range[0])).all() and np.allclose(r[1], w.range[1]))
        z = zipfile.ZipFile(io.BytesIO(m.stitch.raw({})))
        check("and it is in the map file", "%d.depth.png" % w.n in z.namelist() and "%d.depth.json" % w.n in z.namelist())
if len(sys.argv) < 3:
    import subprocess
    check("the same with the small picture that it gives on USB 2", subprocess.call([sys.executable, "-W", "ignore", os.path.abspath(__file__), "480", "270"]) == 0)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
