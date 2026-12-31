#!/usr/bin/env python3
"""The maps that he keeps, and the file that robots exchange them in.

Each map is a folder maps/<id>/ with its views (stitch.py), his beliefs about it (awareness.py), how things in it look
(sight.py) and info.json. The one he is using is open; the others rest until he recognizes the place or somebody opens them.

THE FILE (.rmap), version 1. A zip with
  map.json    {"format": "robomap", "version": 1, "id", "name", "made", "changed", "by",
               "views":  [{"id", "pose": [x, y, h], "camera": {"height", "tilt", "fov", "ahead", "side", "yaw"}, "size": [height, width]}],
               "links":  [{"from", "to", "pose": [x, y, h] of "to" as seen from "from", "info": 9 numbers, row by row, "kind"}],
               "things": [{"name", "x", "y", "z", "w", "l", "h", "turn", "err", "sure", "told": [...]}],
               "walls":  [{"x1", "y1", "x2", "y2"}],
               "floor":  {"x", "y", "w", "l"}}
  floor.jpg   the floor from above, covering "floor"; its first row is the lowest y; black was not seen
  v/<id>.npz  numpy arrays of a view, without pickles:
                at     uint16 n x 2   where a landmark is in the picture, in 1/16 pixel
                what   uint8  n x 32  its ORB descriptor
                spot   int16  n x 3   its place in mm from the floor under the axle: right, forward, up
                sure   uint8  n       how often that place was measured, 0: it is not known
                xyz    int16  m x 3   other points measured from there, in mm;  bgr  uint8 m x 3  their color
                floor  uint8          JPEG of the floor from above, 2.5 cm a pixel, rows from the axle forward, 176 x 176;
                seen   uint8          which of its pixels were seen, bits, zlib
Metres, radians and degrees for tilt and fov. x right, y forward, h 0 along y and growing clockwise, from above. The pose of a
view is that of the floor under the turning axle, facing the way that the camera looks. "height" is that of the camera,
"ahead" how far it is before the axle, "side" how far to the right of his middle as it looks (0 if missing). View ids are random, so the same view has the same id in all copies and two copies are
put together by adding what is missing. There are no photos in it: they stay on the robot that took them.
Python 3.6. Test: test_maps.py
"""
import hashlib
import io
import json
import math
import os
import re
import shutil
import time
import uuid
import zipfile

import depth
import simulator
import stitch

try:
    import cv2
    import numpy as np
except ImportError:
    np = None

ROOT = os.path.join(simulator.ROOT, "maps")
FORMAT, VERSION = "robomap", 1
BEST = 260                      # landmarks of a view that are passed on
MAX_FILE = 25 * 1024 * 1024
MAX_WHOLE = 120 * 1024 * 1024
THING = ("name", "x", "y", "z", "w", "l", "h", "turn", "err", "sure", "told")
KEEP = 15                       # maps that came from others and rest here, before the oldest goes


def good_id(i):
    return bool(re.match(r"^[0-9a-f]{32}$", str(i or "")))


def folder(i):
    if not good_id(i):
        raise ValueError("That is not a map.")
    return os.path.join(ROOT, i)


def _write(path, data):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def _read(path):
    try:
        with open(path, encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, IOError, ValueError):
        return {}


def new(name=""):
    i = uuid.uuid4().hex
    os.makedirs(folder(i))
    change(i, name=name, made=time.time(), changed=time.time())
    return i


def info(i):
    return _read(os.path.join(folder(i), "info.json"))


def change(i, **what):
    if not os.path.isdir(folder(i)):
        os.makedirs(folder(i))
    got = dict(info(i), **what)
    _write(os.path.join(folder(i), "info.json"), got)
    return got


def beliefs(i, data=None):
    path = os.path.join(folder(i), "beliefs.json")
    if data is None:
        return _read(path)
    _write(path, data)


def by_hand(i):
    """{"things", "walls"} that somebody placed on this map by eye, from its photos. Only for practice in the simulator: he measured none of it, on the map
    it would lie beside what he did measure, and a few sightings later he would take his place from it."""
    d = _read(os.path.join(folder(i), "by_hand.json"))
    return {"things": d.get("things") or [], "walls": d.get("walls") or []}


def set_apart(i, m):
    """Takes what was placed by eye off the beliefs m of a map that came from a file. True if there was any. Nothing that he measures is known exactly so well."""
    shared = [t for t in m.get("things") or [] if t.get("by") == "shared" and t.get("told") == ["name"]]
    if len(shared) < 3 or not any(t["err"] == 0.4 or t["sure"] == 0.6 for t in shared):      # some may have been moved to where something was measured since
        return False
    ids, k, walls = [t["id"] for t in shared], max(t["id"] for t in shared) + 1, []
    for w in sorted(m.get("walls") or [], key=lambda w: w["id"]):
        if w["id"] == k:                        # they got the numbers after the things, see from_photos()
            walls, k = walls + [w], k + 1
    had = by_hand(i)
    _write(os.path.join(folder(i), "by_hand.json"), {"things": had["things"] + shared, "walls": had["walls"] + walls})
    m["things"] = [t for t in m["things"] if t["id"] not in ids]
    m["walls"] = [w for w in m["walls"] if w not in walls]
    return True


def every():
    """All maps, the last used first: [{"id", "name", "changed", "used", "views", "things", "shared"}]"""
    out = []
    for i in os.listdir(ROOT) if os.path.isdir(ROOT) else []:
        if good_id(i) and os.path.exists(os.path.join(ROOT, i, "info.json")):
            d = info(i)
            out.append({"id": i, "name": d.get("name") or "", "changed": d.get("changed") or 0, "used": d.get("used") or d.get("changed") or 0,
                        "views": d.get("views") or 0, "things": d.get("things") or 0, "rev": d.get("rev"), "from": d.get("from") or ""})
    return sorted(out, key=lambda m: -m["used"])


def remove(i):
    shutil.rmtree(folder(i))


def clean_name(name):
    return re.sub(r"\s+", " ", str(name or "")).strip()[:60]


def forgotten(why):
    """Ids of maps that are not here any more. "removed": by a person, so they aren't fetched again. "joined": to another one, and the app has to know."""
    return [i for i in _read(os.path.join(ROOT, why + ".json")).get("ids") or [] if good_id(i)]


def forget(i, why, yes=True):
    ids = [j for j in forgotten(why) if j != i]
    _write(os.path.join(ROOT, why + ".json"), {"ids": (ids + [i] if yes else ids)[-500:]})


def signature(i, world):
    """Changes when there is something on the map that other robots don't have yet. How sure he is of a thing doesn't count."""
    if world.m["map"] == i:
        things, walls, views = world.m["things"], world.m["walls"], [v.n for v in world.stitch.views]
    else:
        b, views = beliefs(i), [v.get("n") for v in _read(os.path.join(folder(i), "views.json")).get("views") or []]
        things, walls = b.get("things") or [], b.get("walls") or []
    r = lambda v: int(round(v / 0.25))
    data = [sorted(views), sorted([t["name"], r(t["x"]), r(t["y"]), sorted(t["told"])] for t in things if passed_on(t)), len(walls)]
    return hashlib.md5(json.dumps(data).encode("utf-8")).hexdigest()


def passed_on(t):
    return t["sure"] >= 0.3 or bool(t["told"])


def tidy(using, most=KEEP):
    """Maps that only came from others can be fetched again, so only the last used ones are kept."""
    for m in [m for m in every() if m["from"] and m["id"] != using][most:]:
        remove(m["id"])


# ----------------------------------------------------------------- the file

def _cam(c):
    return {"height": round(c["camera"], 4), "tilt": round(c["tilt"], 3), "fov": round(c["fov"], 3), "ahead": round(c["ahead"], 4), "side": round(c.get("side") or 0.0, 4), "yaw": round(c.get("yaw") or 0.0, 3), "lean": round(c.get("lean") or 0.0, 3), "bend": round(c.get("bend") or 0.0, 5)}


def _moved_floor(move, picture):
    """The picture of the floor as (JPEG, what it covers) in the frame that move leads to."""
    box, img = picture[2], cv2.imdecode(np.frombuffer(picture[1], np.uint8), cv2.IMREAD_COLOR)
    h, w = img.shape[:2]
    cell, c, s = box["w"] / w, math.cos(move[2]), math.sin(move[2])
    at = lambda x, y: (move[0] + x * c + y * s, move[1] - x * s + y * c)
    ends = [at(box["x"] + a, box["y"] + b) for a in (0, box["w"]) for b in (0, box["l"])]
    x0, y0 = min(e[0] for e in ends), min(e[1] for e in ends)
    wide, long_ = [int(math.ceil((max(e[k] for e in ends) - o) / cell)) for k, o in ((0, x0), (1, y0))]
    ox, oy = at(box["x"], box["y"])
    turned = cv2.warpAffine(img, np.float32([[c, s, (ox - x0) / cell], [-s, c, (oy - y0) / cell]]), (wide, long_), flags=cv2.INTER_AREA)
    return cv2.imencode(".jpg", turned, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes(), dict((k, round(float(v), 3)) for k, v in (("x", x0), ("y", y0), ("w", wide * cell), ("l", long_ * cell)))


def frame_of(blob):
    """({view: pose}, what the floor picture covers, that picture or None) of a map file: the frame that all robots share."""
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        d = json.loads(z.read("map.json").decode("utf-8"))
        return dict((v["id"], v["pose"]) for v in d["views"]), d.get("floor"), z.read("floor.jpg") if d.get("floor") else None


def app_frame(i, blob=None):
    """The poses of the views as they are in the app's catalog, or None. With blob: remember them from that file."""
    path = os.path.join(folder(i), "app_frame.json")
    if blob is not None:
        _write(path, {"views": [[n] + list(p) for n, p in frame_of(blob)[0].items()]})
        return None
    got = _read(path).get("views")
    return dict((v[0], tuple(v[1:])) for v in got) if got else None


def pack(st, things, walls, head, move=None):
    """The file with the map of a Stitch. head: {"id", "name", "made", "changed", "by"}. move: where his origin is in the frame that
    the file is to have. Things and walls are moved in place."""
    if move is not None:
        shift(move, [], things, walls)
    with st.lock:
        views, links = list(st.views), list(st.links)
    data = dict(head, format=FORMAT, version=VERSION, views=[], links=[], things=[], walls=[])
    out = io.BytesIO()
    r = lambda v: round(float(v), 4)
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for v in views:
            data["views"].append({"id": v.n, "pose": [r(p) for p in (stitch.add(move, v.pose) if move else v.pose)], "camera": _cam(v.cam or st.mount(v.back)), "size": [int(s) for s in v.size]})
            pick = np.sort(np.argsort(-v.sure.astype(int), kind="mergesort")[:BEST])
            spot = np.nan_to_num(v.spot[pick]) * 1000
            cloud = v.cloud[-stitch.POINTS:]
            ground = v.ground if v.jpeg is None else stitch.pack_floor(*stitch.flat(st._picture(v), st._lens(v), v.hidden, v.stuck, st._stands(v)))
            f = io.BytesIO()
            np.savez(f, at=(v.at[pick] * 16).round().astype(np.uint16), what=v.what[pick], spot=spot.clip(-32000, 32000).round().astype(np.int16), sure=v.sure[pick],
                     xyz=(cloud[:, :3] * 1000).clip(-32000, 32000).round().astype(np.int16), bgr=cloud[:, 3:].clip(0, 255).round().astype(np.uint8),
                     floor=np.frombuffer(ground[0], np.uint8), seen=np.frombuffer(ground[1], np.uint8),
                     **dict(dict(zip(("scan", "scan_at"), stitch.pack_scan(v.scan))) if v.scan is not None else {}, **({"stood": v.stood} if v.stood is not None else {})))
            z.writestr("v/%d.npz" % v.n, f.getvalue())
        for a, b, p, i, kind in links:
            data["links"].append({"from": a, "to": b, "pose": [r(q) for q in p], "info": [float("%.4g" % q) for q in np.asarray(i).ravel()], "kind": kind})
        data["things"] = [dict((k, r(t[k]) if isinstance(t[k], float) else t[k]) for k in THING) for t in things]
        data["walls"] = [dict((k, r(w[k])) for k in ("x1", "y1", "x2", "y2")) for w in walls]
        pic = st.picture()
        if pic:
            jpeg, data["floor"] = _moved_floor(move, pic) if move else pic[1:]
            z.writestr("floor.jpg", jpeg)
        z.writestr("map.json", json.dumps(data))
    return out.getvalue()


def _num(v, most=1e4):
    v = float(v)
    if not abs(v) <= most:                  # also refuses nan
        raise ValueError("a number is out of range")
    return v


def unpack(blob):
    """(head, views, links, things, walls) of a file. It may come from anywhere, so nothing in it is taken for granted. Raises ValueError."""
    if len(blob) > MAX_FILE:
        raise ValueError("The map is too big.")
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as z:
            if sum(i.file_size for i in z.infolist()) > MAX_WHOLE:
                raise ValueError("The map is too big.")
            data = json.loads(z.read("map.json").decode("utf-8"))
            if data.get("format") != FORMAT:
                raise ValueError("That is not a map.")
            if data.get("version") != VERSION:
                raise ValueError("The map is of a newer kind. Update me first.")
            if not good_id(data.get("id")) or len(data["views"]) > 2 * stitch.MOST:
                raise ValueError("The map is damaged.")
            views = []
            for d in data["views"]:
                v = stitch.View()
                v.n, v.pose, v.back = int(d["id"]), tuple(_num(p) for p in d["pose"]), False
                if v.n < 0 or len(v.pose) != 3:
                    raise ValueError("The map is damaged.")
                c, v.size = d["camera"], tuple(int(_num(s, 4000)) for s in d["size"])
                v.cam = {"camera": _num(c["height"], 5), "tilt": _num(c["tilt"], 90), "fov": _num(c["fov"], 179), "ahead": _num(c["ahead"], 5), "side": _num(c.get("side") or 0.0, 5), "yaw": _num(c.get("yaw") or 0.0, 180), "lean": _num(c.get("lean") or 0.0, 90), "bend": _num(c.get("bend") or 0.0, 1), "back": False}
                if v.cam["fov"] < 5 or v.cam["camera"] < 0.02 or min(v.size) < 50 or len(v.size) != 2:
                    raise ValueError("The map is damaged.")
                with z.open("v/%d.npz" % v.n) as f:
                    with np.load(io.BytesIO(f.read()), allow_pickle=False) as a:
                        g = dict((k, a[k]) for k in ("at", "what", "spot", "sure", "xyz", "bgr", "floor", "seen"))
                        if "stood" in a.files:
                            v.stood = a["stood"]
                            if not depth.good(v.stood):
                                raise ValueError("The map is damaged.")
                        if "scan" in a.files and "scan_at" in a.files:          # older robots don't send it
                            s, e = a["scan"], a["scan_at"]
                            if s.dtype != np.int16 or e.dtype != np.int16 or s.ndim != 2 or s.shape[1] != 2 or len(s) > 4000 or e.shape != (4,):
                                raise ValueError("The map is damaged.")
                            v.scan = stitch.unpack_scan(s, e)
                n, m = len(g["at"]), len(g["xyz"])
                want = {"at": ((n, 2), np.uint16), "what": ((n, 32), np.uint8), "spot": ((n, 3), np.int16), "sure": ((n,), np.uint8), "xyz": ((m, 3), np.int16), "bgr": ((m, 3), np.uint8)}
                if n > 5000 or m > 20000 or any(g[k].shape != s or g[k].dtype != t for k, (s, t) in want.items()):
                    raise ValueError("The map is damaged.")
                v.at, v.what, v.sure = (g["at"] / 16.0).astype(np.float32), g["what"], g["sure"]
                v.spot = (g["spot"] / 1000.0).astype(np.float32)
                v.spot[v.sure == 0] = np.nan
                v.cloud = np.concatenate([g["xyz"] / 1000.0, g["bgr"]], 1).astype(np.float32)
                v.hidden, v.ground, v.named = np.full(stitch.BINS, 99.0, np.float32), (g["floor"].tobytes(), g["seen"].tobytes()), True
                if stitch.unpack_floor(v.ground)[0].shape != (stitch.ROWS, stitch.COLS, 3):
                    raise ValueError("The map is damaged.")
                views.append(v)
            links = [(int(l["from"]), int(l["to"]), tuple(_num(p) for p in l["pose"]), np.array([_num(i, 1e9) for i in l["info"]]).reshape(3, 3), str(l["kind"])[:12]) for l in data["links"][:20000]]
            things = []
            for t in data.get("things", [])[:200]:
                t = dict((k, t[k]) for k in THING)
                t["name"], t["told"] = re.sub(r"[^a-z0-9 '-]", "", str(t["name"]).lower())[:40], [k for k in ("name", "place", "size") if k in t["told"]]
                for k in THING[1:-1]:
                    t[k] = _num(t[k])
                if t["name"]:
                    things.append(t)
            walls = [dict((k, _num(w[k])) for k in ("x1", "y1", "x2", "y2")) for w in data.get("walls", [])[:100]]
            head = {"id": data["id"], "name": str(data.get("name") or "")[:60], "made": _num(data.get("made") or 0, 1e11), "changed": _num(data.get("changed") or 0, 1e11), "by": str(data.get("by") or "")[:60]}
            return head, views, links, things, walls
    except ValueError:
        raise
    except Exception as e:
        raise ValueError("The map is damaged (%s)." % str(e)[:80])


def shift(pose, view_poses, things, walls):
    """Everything as seen from another frame: pose is where the old origin is in the new one."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    at = lambda x, y: (pose[0] + x * c + y * s, pose[1] - x * s + y * c)
    for t in things:
        t["x"], t["y"] = at(t["x"], t["y"])
        t["turn"] += pose[2]
    for w in walls:
        w["x1"], w["y1"] = at(w["x1"], w["y1"])
        w["x2"], w["y2"] = at(w["x2"], w["y2"])
    return [stitch.add(pose, p) for p in view_poses]


def between(mine, theirs):
    """Where the origin of another copy is in this one, from the views that both have, or None."""
    both = [n for n in theirs if n in mine]
    if not both:
        return None
    got = []
    for n in both:
        h = stitch.turned(mine[n][2] - theirs[n][2])
        got.append((h, n))
    h = math.atan2(sum(math.sin(a) for a, _ in got), sum(math.cos(a) for a, _ in got))
    c, s = math.cos(h), math.sin(h)
    x = sum(mine[n][0] - (theirs[n][0] * c + theirs[n][1] * s) for n in both) / len(both)
    y = sum(mine[n][1] - (-theirs[n][0] * s + theirs[n][1] * c) for n in both) / len(both)
    return x, y, h


def add_things(mine, theirs, same, next_id, now):
    """Put the things of another copy to his. What a person said counts more than what anybody saw. Returns the next free id."""
    for t in theirs:
        hits = [o for o in mine if same(o["name"], t["name"]) and math.hypot(o["x"] - t["x"], o["y"] - t["y"]) < 0.4 + max(o["w"], t["w"]) / 2]
        if hits:
            o = min(hits, key=lambda o: math.hypot(o["x"] - t["x"], o["y"] - t["y"]))
            if len(t["told"]) > len(o["told"]) or (not o["told"] and t["err"] < o["err"]):
                o.update(t)
            continue
        mine.append(dict(t, id=next_id, by="shared", count=1, missed=0, seen=now))
        next_id += 1
    return next_id


def load(i, mount=simulator.mount):
    """A map that rests, as a Stitch."""
    return stitch.Stitch(mount, folder(i))


def store(head, views, links, things, walls, came_from="", rev=None):
    """Keep a map that came as a file and is not here yet."""
    os.makedirs(folder(head["id"]))
    st = load(head["id"])
    st.join(views, links)
    st.save(True)
    now = time.time()
    mine = []
    n = add_things(mine, things, lambda a, b: False, 1, now)
    beliefs(head["id"], {"pose": {"x": 0.0, "y": 0.0, "h": 0.0, "err": 5.0, "herr": 3.0}, "things": mine, "next": n + len(walls),
                         "walls": [dict(w, id=n + k, count=1) for k, w in enumerate(walls)], "wrong": []})
    change(head["id"], name=head["name"], used=now, made=head["made"], changed=head["changed"], views=len(views), things=len(things), rev=rev, **{"from": came_from})


MAX_PHOTOS = 160 * 1024 * 1024  # of a file with the photos of a map
MAX_PHOTO = 1024 * 1024


def from_photos(path, name="", mount=simulator.mount, say=lambda n, of: None):
    """A new map from the file that "Save the photos of this map" writes (stitch.raw()): that of another robot, one kept from before, or one that was laid
    out on a stronger computer. Nothing in it is taken for granted. say(photos done, of how many): it takes a while. Returns its id. Raises ValueError."""
    i = None
    try:
        with zipfile.ZipFile(path) as z:
            sizes = dict((e.filename, e.file_size) for e in z.infolist())
            if sum(sizes.values()) > MAX_WHOLE + MAX_PHOTOS or sizes.get("views.json", 1 << 30) > 32 << 20:
                raise ValueError("The map is too big.")
            read = lambda n: json.loads(z.read(n).decode("utf-8")) if sizes.get(n, 1 << 30) < 4 << 20 else None
            data = json.loads(z.read("views.json").decode("utf-8"))
            told = read("things.json") if "things.json" in sizes else {}
            if not 0 < len(data["views"]) <= stitch.MOST:
                raise ValueError("There are no photos in it, or too many.")
            i = new()
            st = load(i, mount)
            for k, d in enumerate(data["views"]):
                n, back = int(d["n"]), bool(d["back"])
                if n < 0 or len(d["pose"]) != 3 or not 0 < sizes.get("%d.jpg" % n, 0) < MAX_PHOTO:
                    raise ValueError("A photo is missing.")
                jpeg, cam = z.read("%d.jpg" % n), None
                img = stitch.cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1)
                if img is None or max(img.shape[:2]) > 2000 or min(img.shape[:2]) < 50:
                    raise ValueError("A photo is damaged.")
                if d.get("cam"):
                    cam = dict((q, _num(d["cam"].get(q) or 0.0, 180)) for q in ("camera", "tilt", "fov", "ahead", "side", "yaw", "lean", "bend"))
                    if cam["fov"] < 5 or not 0.02 < cam["camera"] < 5:
                        raise ValueError("The map is damaged.")
                    cam.update(back=back, own=stitch.UP)
                v = st.look(img, back, cam=cam)
                v.n, v.pose, v.jpeg, v.flat = n, tuple(_num(p) for p in d["pose"]), jpeg, None
                if "%d.scan.json" % n in sizes:
                    s = read("%d.scan.json" % n)
                    pts, at = np.array(s["mm"], np.int16).reshape(-1, 2), np.array(s["at"], np.int16)
                    if len(pts) <= 4000 and at.shape == (4,):
                        v.scan = stitch.unpack_scan(pts, at)
                st.views.append(v)
                with open(os.path.join(st.folder, "%d.jpg" % n), "wb") as f:
                    f.write(jpeg)
                say(k + 1, len(data["views"]))
            here = set(v.n for v in st.views)
            if len(here) != len(st.views):
                raise ValueError("The map is damaged.")
            for a, b, p, info, kind in data["links"][:20000]:
                if a in here and b in here and a != b:
                    st.links.append((int(a), int(b), tuple(_num(q) for q in p), np.array([_num(q, 1e9) for q in np.ravel(info)]).reshape(3, 3), str(kind)[:12]))
            st.save(True)
            things = []
            for t in (told.get("things") or [])[:200]:
                t = dict(dict((q, _num(t[q])) for q in THING[1:-1]), name=re.sub(r"[^a-z0-9 '-]", "", str(t["name"]).lower())[:40], told=[q for q in ("name", "place", "size") if q in t["told"]])
                if t["name"]:
                    things.append(t)
            walls = [dict((q, _num(w[q])) for q in ("x1", "y1", "x2", "y2")) for w in (told.get("walls") or [])[:100]]
    except ValueError:
        if i:
            remove(i)
        raise
    except Exception as e:                      # whatever a damaged file may lead to
        if i:
            remove(i)
        raise ValueError("That is not a file with the photos of a map (%s)." % str(e)[:80])
    mine, now = [], time.time()
    n = add_things(mine, things, lambda a, b: False, 1, now)
    data = {"pose": {"x": 0.0, "y": 0.0, "h": 0.0, "err": 5.0, "herr": 3.0}, "things": mine, "next": n + len(walls),
            "walls": [dict(w, id=n + k, count=1) for k, w in enumerate(walls)], "wrong": []}
    set_apart(i, data)
    beliefs(i, data)
    change(i, name=clean_name(told.get("name") or name) or "From a file", made=now, changed=now, views=len(st.views), things=len(data["things"]))
    return i


_RESTING = {}


def search(v, using=None, least=stitch.SURE):
    """Which of the resting maps shows what this view shows: (id, pose in it, how many landmarks agree) or None."""
    best = None
    for m in every():
        if m["id"] == using or not m["views"]:
            continue
        path = os.path.join(folder(m["id"]), "views.json")
        key = m["id"], os.path.getmtime(path) if os.path.exists(path) else 0
        if key not in _RESTING:
            if len(_RESTING) >= 4:              # memory is short
                _RESTING.clear()
            _RESTING[key] = load(m["id"])
        got = _RESTING[key].find(v)
        if got and got[1] >= least and (best is None or got[1] > best[2]):
            best = (m["id"], got[0], got[1])
    return best
