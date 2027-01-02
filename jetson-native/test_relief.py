#!/usr/bin/env python3
"""The shape of photos: a made-up room (test_eyes.py) of which every distance is known, and a network that knows as much as the real one does."""
import math
import os
import struct
import sys
import tempfile
import threading
import time
import zipfile
import io

import test_eyes as room
import test_stitch as ts
import cv2
import numpy as np
import maps
import relief
import simulator
import stitch

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


def depth(x, y, h, w=128, t=128):
    """Distance along the camera's axis to what is really there."""
    m = simulator.mount()
    lens = stitch.Lens(m, 480, 360)
    v, u = np.mgrid[0:t, 0:w]
    r = lens.rays(np.stack([(u.ravel() + 0.5) * 480.0 / w, (v.ravel() + 0.5) * 360.0 / t], 1))
    d = np.stack([r[:, 0] * math.cos(h) + r[:, 1] * math.sin(h), -r[:, 0] * math.sin(h) + r[:, 1] * math.cos(h), r[:, 2]], 1)
    eye = np.array([x + m["ahead"] * math.sin(h), y + m["ahead"] * math.cos(h), m["camera"]])
    with np.errstate(divide="ignore", invalid="ignore"):
        far = np.where(d[:, 2] < 0, -eye[2] / d[:, 2], 1e9)
        for k, edge in ((0, room.ROOM[0]), (0, room.ROOM[1]), (1, room.ROOM[2]), (1, room.ROOM[3])):
            q = (edge - eye[k]) / d[:, k]
            far = np.where(q > 0, np.minimum(far, q), far)
        for a, b, c, e, top in room.BOXES:
            lo, hi = (np.array([a, c, 0.0]) - eye) / d, (np.array([b, e, top]) - eye) / d
            near, end = np.minimum(lo, hi).max(1), np.maximum(lo, hi).min(1)
            far = np.where((near < end) & (near > 0), np.minimum(far, near), far)
    return far.reshape(t, w)


rnd = np.random.RandomState(4)


def answer(z, wrong=0.05):
    """What the network would say: no scale, a little blurred, and wrong in places."""
    bend = cv2.resize(rnd.normal(0, wrong, (5, 5)).astype(np.float32), z.shape[::-1], interpolation=cv2.INTER_CUBIC)
    a, b = rnd.uniform(0.6, 1.3), rnd.uniform(0.1, 0.45)
    return (cv2.GaussianBlur((1000 * (1 / z - b) / a).astype(np.float32), (0, 0), 0.8) * np.exp(bend)).astype(np.float16)


if __name__ == "__main__":
    ts.furnish()
    lens = stitch.Lens(simulator.mount(), 480, 360)
    err, right, found = [], [], []
    for pose in ((0, 0, 0), (0.3, 1.0, 0.6), (0, 0.5, -1.2), (0.5, 0.5, 2.5)):
        z = depth(*pose)
        s = relief.fit(answer(z), lens, np.zeros((0, 3)))
        if s is None:
            err.append(1.0)
            continue
        up = lens.high + lens.rays(relief._centers(lens)).reshape(128, 128, 3)[..., 2] * z
        ok = np.isfinite(s.z) & (z < 5)
        err.append(float(np.median(np.abs(s.z - z)[ok] / z[ok])))
        right.append((s.floor & (up < 0.1)).sum() / float(max(1, s.floor.sum())))
        found.append((s.floor & (up < 0.02) & ok).sum() / float(max(1, ((up < 0.02) & ok).sum())))
    check("the floor alone gives the distances", max(err) < 0.12, np.round(err, 3))
    check("what stands is not called floor, and floor is", min(right) > 0.85 and min(found) > 0.75, (np.round(right, 2), np.round(found, 2)))
    wall = np.full((128, 128), 1.2, np.float32) + np.linspace(0, 0.3, 128)
    check("a wall right before him has no floor: he says that he doesn't know", relief.fit(answer(wall), lens, np.zeros((0, 3))) is None)
    u, v = rnd.randint(5, 123, 40), rnd.randint(5, 123, 40)
    marks = np.stack([(u + 0.5) * 480 / 128, (v + 0.5) * 360 / 128, wall[v, u]], 1)
    s = relief.fit(answer(wall), lens, marks)
    check("unless some of it was measured", s is not None and np.median(np.abs(s.z - wall) / wall) < 0.06 and s.floor.mean() < 0.1, s and (np.nanmedian(s.z), s.floor.mean()))
    check("an answer that means nothing gives nothing", relief.fit(np.zeros((128, 128), np.float16), lens, marks) is None and relief.fit(np.full((128, 128), np.nan, np.float16), lens, marks) is None)

    folder = tempfile.mkdtemp()
    st = stitch.Stitch(folder=folder)
    true, at, b, raw = ts.drive(st, ts.LAP)

    def outside():
        """How much of the floor on the picture lies where a wall or a thing is in the way, in square metres, and how much is right."""
        _, jpg, r = st.picture()
        g = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_GRAYSCALE) > 18
        y, x = np.nonzero(g)
        x, y = r["x"] + (x + 0.5) * r["w"] / g.shape[1], r["y"] + (y + 0.5) * r["l"] / g.shape[0]
        no = (x < room.ROOM[0] - 0.15) | (x > room.ROOM[1] + 0.15) | (y < room.ROOM[2] - 0.15) | (y > room.ROOM[3] + 0.15)
        for a, b, c, d, _ in room.BOXES:
            no |= (x > a + 0.1) & (x < b - 0.1) & (y > c + 0.1) & (y < d - 0.1)
        cell = r["w"] * r["l"] / g.size
        return no.sum() * cell, (~no).sum() * cell
    for w in st.views:
        w.deep = np.asarray(answer(depth(*true[w.n])))
    st._canvas, st._jpeg = None, (None, None, None)
    st.version += 1
    # one photo is darker than the others
    dark = st.views[3]
    img = st._picture(dark)
    dark.jpeg = cv2.imencode(".jpg", (img * 0.6).astype(np.uint8))[1].tobytes()
    t = time.time()
    got = relief.build(st)
    took = time.time() - t
    n, m = struct.unpack("<II", got["mesh"][:8])
    c = np.frombuffer(got["mesh"], "<i2", n * 5, 8).reshape(-1, 5)
    f = np.frombuffer(got["mesh"], "<u4", m * 3, 8 + (n * 10 + 3) // 4 * 4).reshape(-1, 3)
    check("the file of the surfaces is whole", n == got["corners"] and f.max() < n and len(got["mesh"]) == 8 + (n * 10 + 3) // 4 * 4 + m * 12 and c[:, 3:].min() >= 0 and c[:, 3:].max() <= 16384, (n, m))
    off = np.array([ts.to_surface(p) for p in c[:, :3] / 100.0])
    check("they are where walls and things are", np.median(off) < 0.08 and np.percentile(off, 90) < 0.3, "%.3f, 90%% %.3f, %d corners of %d photos in %.1f s" % (np.median(off), np.percentile(off, 90), n, len(st.views), took))
    p = c[:, :3][f] / 100.0
    area = np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum() / 2
    check("each place is shown about once", area < 45, "%.0f square metres; the walls and things have about 40" % area)
    tones = got["tones"]
    rest = np.median([t[1] for k, t in tones.items() if k != dark.n])
    check("a darker photo is brought up to the others", 1.25 < tones[dark.n][1] / rest < 1.9, tones[dark.n][1] / rest)
    st.set_seen(tones, got["wrong"])
    no, yes = outside()
    check("the floor ends at the walls and things", no < 0.2 * yes and yes > 20, "%.2f square metres wrong at their foot, %.1f right. As if all were floor it was 36" % (no, yes))
    img = cv2.imdecode(np.frombuffer(got["sheet"], np.uint8), cv2.IMREAD_COLOR)
    check("the photos are on one sheet", img.shape[1] == relief.SHEET and img.shape[0] in (256, 512, 1024, 2048) and img.max() > 100, img.shape)
    check("it can be stopped", relief.build(st, lambda: True) is None)

    # One wall around the open floor, not a sheet for each photo
    def parts(got):
        n, m = struct.unpack("<II", got["mesh"][:8])
        c = np.frombuffer(got["mesh"], "<i2", n * 5, 8).reshape(-1, 5)[:, :3]
        f = np.frombuffer(got["mesh"], "<u4", m * 3, 8 + (n * 10 + 3) // 4 * 4).reshape(-1, 3)
        _, same = np.unique(c, axis=0, return_inverse=True)
        up = np.arange(same.max() + 1)
        for a, b in np.concatenate([same[f][:, [0, 1]], same[f][:, [1, 2]]]):
            while up[a] != a:
                a = up[a]
            while up[b] != b:
                b = up[b]
            up[max(a, b)] = min(a, b)
        for k in range(len(up)):
            up[k] = up[up[k]]
        size = np.bincount(up[same[f[:, 0]]])
        return size, c[f] / 100.0
    size, p = parts(got)
    check("the walls hang together", size.max() > 0.6 * size.sum() and (size > 20).sum() < 8, sorted(size[size > 0])[::-1][:8])
    out, mid = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p.mean(1)
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]
    stood = np.array([v.pose[:2] for v in st.views])
    near = stood[np.hypot(mid[:, None, 0] - stood[None, :, 0], mid[:, None, 1] - stood[None, :, 1]).argmin(1)]
    check("and one sees them from where he was", ((near - mid[:, :2]) * out[:, :2]).sum(1).__gt__(0).mean() > 0.9 and abs(out[:, 2]).max() < 0.05)
    shown = np.unique(c[:, :2] // 20, axis=0) * 0.2 + 0.1
    last = set(v.n for v in st.views[-4:])
    again_ = relief.build(st, only=last, beside=set(v.n for v in st.views[:6]), known=shown)
    alone_ = relief.build(st, only=last, beside=set(v.n for v in st.views[:6]))
    check("what is shown already is not drawn a second time by the newest photos", again_["corners"] < 0.25 * alone_["corners"], (again_["corners"], alone_["corners"]))
    allv = st.views
    st.views = allv[:1]
    one = relief.build(st)
    st.views = allv
    o = np.array([ts.to_surface(q) for q in parts(one)[1][:, 0]]) if one["mesh"] else np.array([9.0])
    check("one photo is enough for a first piece of wall", np.median(o) < 0.3, (one["corners"], round(float(np.median(o)), 2)))

    # What his laser map has drawn says where the walls are
    x0, x1, y0, y1 = room.ROOM
    edge = [(x, y) for x in np.arange(x0, x1, 0.05) for y in (y0, y1)] + [(x, y) for y in np.arange(y0, y1, 0.05) for x in (x0, x1)]
    for a, b, c_, d, _ in room.BOXES:
        edge += [(x, y) for x in np.arange(a, b, 0.05) for y in (c_, d)] + [(x, y) for y in np.arange(c_, d, 0.05) for x in (a, b)]
    edge = np.array(edge)
    edge = edge[rnd.rand(len(edge)) < 0.6] + rnd.normal(0, 0.02, (len(edge), 2))[:1]
    st.show_walls(np.column_stack([edge, np.full(len(edge), 0.3)]))
    got = relief.build(relief.Pack(st))
    size, q = parts(got)
    out = np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0])
    much = np.linalg.norm(out, axis=1)
    o = np.array([ts.to_surface(s) for s in q.mean(1)])
    turn = np.degrees(np.arctan2(out[:, 1], out[:, 0])) % 90
    square = much[np.minimum(turn, 90 - turn) < 3].sum() / much.sum()
    check("with his laser map the walls stand where it has them", np.median(o) < 0.06 and np.percentile(o, 90) < 0.2, "%.3f, 90%% %.3f" % (np.median(o), np.percentile(o, 90)))
    check("and they are straight and square to each other", square > 0.8, "%.0f %%" % (100 * square))
    alone = (np.abs(q.mean(1)[:, 0] + 0.15) < 0.5) & (np.abs(q.mean(1)[:, 1] - 3.4) < 0.45)
    check("a small thing that stands by itself is no pillar", not alone.any() or q[alone][:, :, 2].max() < 1.3, alone.sum())
    allv = st.views
    st.views = allv[:3]
    few = relief.build(relief.Pack(st))
    st.views = allv
    check("three photos and the laser map are enough to begin", few["mesh"] and few["corners"] > 200, few["corners"])
    down, asked, old_ = st.views[2], [], relief._photos
    down.cam, down.shape = dict(simulator.mount(), tilt=40.0), None
    relief._photos = lambda points, quads, pieces, *a, **k: asked.append([p.n for p in pieces]) or old_(points, quads, pieces, *a, **k)
    relief.build(relief.Pack(st))
    relief._photos, down.cam, down.shape = old_, None, None
    check("photos of a camera that looks at the floor are not put up on the walls", asked and down.n not in asked[0] and len(asked[0]) > len(st.views) / 2, asked and len(asked[0]))
    fold = np.array([(x, 0.25 * (x // 0.5 % 2)) for x in np.arange(0, 4, 0.02)] + [(4.0 - 0.02 * k, 3.0) for k in range(200)])
    half_ = np.arange(len(fold)) >= 200
    check("where the laser has measured nothing a wall is not folded", len(relief._corners(fold, 1.0, half_)) < 8 < len(relief._corners(fold, 1.0, ~half_)), (
        len(relief._corners(fold, 1.0, half_)), len(relief._corners(fold, 1.0, ~half_))))
    mark = relief.Relief._mark(st, st.views)[0]
    st.show_walls(np.repeat(st._walls, 3, 0))
    check("much more on the laser map asks for new walls", relief.Relief._mark(st, st.views)[0] != mark)
    st.show_walls(np.zeros((0, 3)))

    # One photo alone can't tell small and close from large and far away. Its neighbours can
    def surface(keep=None):
        got = relief.build(st)
        n = struct.unpack("<I", got["mesh"][:4])[0]
        q = np.frombuffer(got["mesh"], "<i2", n * 5, 8).reshape(-1, 5)[:, :3] / 100.0
        return got, np.array([ts.to_surface(p) for p in q])
    base = float((off > 0.3).mean())
    for k, f in ((5, 0.45), (9, 1.9)):
        v = st.views[k]
        s = st.shape_of(v)
        small = relief.Shape()
        small.z, small.floor, small.firm = s.z * f, np.zeros_like(s.floor), s.firm
        v.shape = v.shape[0], small
        got, now = surface()
        check("a photo that hangs in the air at %.2f times its size goes where the others see it" % f, (now > 0.3).mean() < base + 0.01 and v.n in got["wrong"], "%.3f of the corners are off, %.3f before" % ((now > 0.3).mean(), base))
        v.shape = v.shape[0], s
    v, was = st.views[5], st.views[5].deep
    v.shape, v.deep = (v.shape[0], small), np.asarray(rnd.permutation(np.asarray(was).ravel()).reshape(was.shape))
    small.z = np.where(np.isfinite(st.shape_of(st.views[4]).z), 0.7, np.nan).astype(np.float32) + np.linspace(0, 0.2, 128, dtype=np.float32)
    got, now = surface()
    check("nor does one whose distances are nonsense do any harm", (now > 0.3).mean() < base + 0.01, "%.3f" % (now > 0.3).mean())
    v.deep = was

    st.save(True)
    again = stitch.Stitch(folder=folder)
    check("he keeps what the network said", all(v.deep is not None for v in again.views))
    blob = maps.pack(st, [], [], {"id": "abcdefgh", "name": "x", "made": 0, "changed": 0, "by": ""}, None)
    names = [a for name in zipfile.ZipFile(io.BytesIO(blob)).namelist() if name.endswith(".npz") for a in zipfile.ZipFile(io.BytesIO(zipfile.ZipFile(io.BytesIO(blob)).read(name))).namelist()]
    check("shapes and photos stay on him", names and not any("deep" in a or "jp" in a for a in names), sorted(set(names)))

    # in the background
    class Fake(object):
        note, asked = "", 0

        def near(self, img):
            self.asked += 1
            return next(v.deep0 for v in views if v.img is img)

        def rest(self):
            pass
    keep = dict((v.n, v.deep) for v in again.views)
    for v in again.views:
        v.deep = v.shape = v.flat = None
    order = []
    pic = again._picture
    again._picture = lambda v: order.append(v.n) or pic(v)
    net = relief.NET
    relief.NET = Fake()
    relief.NET.near = lambda img: keep[order[-1]]
    r = relief.Relief()
    check("first nothing is there", r.state(again)["v"] is None and r.state(again)["todo"] == len(again.views))
    steps = 0
    while r.step(again, lambda: False) and steps < 200:
        steps += 1
        r.at = 0.0
    s = r.state(again)
    check("then photo by photo, and the whole", s["todo"] == 0 and s["v"] and r.files["whole"][0] and r.files["whole"][1] and steps < 90, (s, steps))
    check("and no work for nothing", not r.step(again, lambda: False))
    # after a restart: the same map from the folder again
    made, was = [], relief.apart
    relief.apart = lambda *k: made.append(1) or was(*k)
    again.save()
    new, r2 = stitch.Stitch(folder=again.folder), relief.Relief()
    r2.state(new)
    for _ in range(4):
        r2.at = -99.0
        r2.step(new, lambda: False)
    check("after a restart the surfaces are there at once, and are not worked out again", r2.files.get("whole") == r.files["whole"] and not made and len(new.views) == len(again.views), (len(made), list(r2.files)))
    new.views[0].pose = stitch.add(new.views[0].pose, (0.3, 0.0, 0.0))
    new.version += 1
    r2.at = -99.0
    r2.step(new, lambda: False)
    check("but they are when a photo lies elsewhere", len(made) == 1, made)
    with open(os.path.join(new.folder, "whole.npz"), "wb") as f:
        f.write(b"PK broken")
    r3 = relief.Relief()
    r3.state(new)
    r3.at = -99.0
    r3.step(new, lambda: False)
    check("a broken file: from the photos again", len(made) > 1 and r3.files.get("whole"), made)
    shown_, tries = r3.files["whole"], []
    relief.apart = lambda *k: tries.append(r3.state(new)["busy"])            # takes too long, or its process dies
    new.views[0].pose = stitch.add(new.views[0].pose, (0.3, 0.0, 0.0))
    new.version += 1
    for _ in range(3):
        r3.state(new)
        r3.step(new, lambda: False)
        r3.at = min(r3.at, time.monotonic() - 5) if not tries else r3.at
    check("if it goes wrong, what was there stays, and it waits before the next try", r3.files.get("whole") == shown_ and len(tries) == 1 and r3.at > time.monotonic() + 30, (len(tries), r3.at - time.monotonic()))
    check("the page hears that the walls are being drawn, and when that is over", tries[:1] == [len(new.views)] and r3.state(new)["busy"] == 0, tries)
    relief.apart = was
    r3.at = -99.0
    r3.state(new)
    r3.step(new, lambda: False)
    check("the next try shows the new ones", r3.files["whole"] != shown_)
    r.asked = -1e9
    again.version += 1
    check("nor while nobody looks", not r.step(again, lambda: False))
    again.clear(False)
    check("another map doesn't show the old one", r.state(again)["v"] is None)
    # while a person drives him: what is new shows at once, the whole follows
    live = stitch.Stitch(folder=tempfile.mkdtemp())
    r, seen_, at, b = relief.Relief(), [], (0.0, 0.0, 0.0), (0.0, 0.0, 0.0)
    where_ = {}
    relief.NET.near = lambda img: answer(depth(*where_[order[-1]]))
    pic2 = live._picture
    live._picture = lambda v: order.append(v.n) or pic2(v)
    slow = 0.0
    for way, turn in ts.LAP[:40]:
        at = stitch.add(at, (way * math.sin(turn / 2), way * math.cos(turn / 2), turn))
        b = at
        if not live.near_views(b):
            img = ts.seen(*at)
            v = live.look(img, False)
            live.keep(v, b, img)
            where_[v.n] = at
        s = r.state(live)
        t = time.time()
        r.step(live, lambda: False, False)
        r.step(live, lambda: False, False)
        slow = max(slow, time.time() - t)
        seen_.append((len(live.views), bool(s["v"]), bool(s["fresh"])))
    first = [i for i, q in enumerate(seen_) if q[2]]
    check("while he is driven, the place grows on the page", first and first[0] < 3 and all(q[1] or q[2] for q in seen_[first[0]:]) and seen_[-1][0] > 8, (first[:1], seen_[-1], "%.2f s" % slow))
    r.at = 0.0
    for _ in range(12):
        r.state(live)
        r.step(live, lambda: False, True)
        r.at = 0.0
    s = r.state(live)
    check("and when he stands it becomes one", s["v"] and not s["fresh"] and not s["todo"], s)
    relief.NET = net
    import subprocess
    g = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "test_relief_gate.py")],
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, universal_newlines=True)
    for line in g.stdout.splitlines():
        if line.startswith("FAIL") or "Traceback" in line:
            print(line)
    check("relief runs only when idle, with memory to spare, for new pictures", g.returncode == 0,
          "" if g.returncode == 0 else g.stdout)
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.stdout.flush()
    sys.exit(1 if bad else 0)
