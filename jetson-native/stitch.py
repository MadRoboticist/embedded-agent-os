#!/usr/bin/env python3
"""What his cameras saw, stitched into one map, and his place in it.

While he drives, some of the pictures are kept ("views"), each with the place it was taken from. A view gives:
  floor      the part of the picture that shows floor, laid flat as if seen from above
  landmarks  small details (ORB points), with their place in 3D when it is known: measured from two views, or on the floor
  points     what eyes.py measured beside the way, and the dots of the laser scanner
Two views of the same spot must agree: their floors must look the same where they overlap, and landmarks must be where the
other view saw them. Every such pair is a link, "from there to here it is so far and so much turned". solve() finds the
places of all views that bend all links as little as possible (least squares on a pose graph). So a mistake that has added
up is spread over the way when he comes back to a place that he knows, instead of being drawn into the map.

The same measure, how badly pairs of views fit, tells how the camera really sits: calibrate() looks for the tilt and the
angle of view with which all pairs fit best. Its height can't be found that way, it only makes everything bigger or smaller.

Poses are (x, y, h) as in awareness.py. Kept in the folder stitch/. Python 3.6. Test: test_stitch.py
"""
import json
import math
import os
import threading
import zipfile
import zlib

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import eyes
import relief
import scans
import simulator

FOLDER = os.path.join(simulator.ROOT, "stitch")
WIDTH = 480
CELL = 0.025                    # metres for each point of the stitched floor
FAR, SIDE = 4.4, 2.2            # floor farther away than this, or more to the side, is not used
APART_M, APART_H = 0.35, 0.45   # so much from every other view: worth a new one
MOST = 550                      # views
DETAILS = 700
SMEARED = 150                   # fewer landmarks while he moves: the photo is smeared, and he takes another one
PLENTY, ALIKE = 120, 32         # landmarks in a view: enough that he would know the place again; so many in common: the same place
ROOM = 2.5                      # metres to what he sees, where nobody measured it
GUESSED = 0.15                  # metres: how far off a place is that rests on landmarks which weren't measured yet
SLACK = 0.12, 0.1               # metres and radians: landmarks may correct him by this and four times what he may be off. More is a wrong match
ACROSS = 1e-4                   # metres: marks a link between his two cameras at one spot
AGREE = 16                      # landmarks that must fit when he knows about where he is
SURE = 24                       # and when he has no idea
LASER = 60, 60, 230         # the color that awareness.py gives points of the laser among those of a photo
FAR_N = 64                      # squares of a photo, across and down, for which a depth camera's distances are kept
POINTS = 400                    # of a view
SHOW = 7000                     # points sent to the page
EARLY_M = 1.8                   # floor of a view is shown this far until its depth is known
BINS = 72                       # directions, for what hides the floor behind it


def on():
    return cv2 is not None


def turned(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def turned_all(a):
    """The same for many of them."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def add(a, b):
    """The pose b, given as seen from a, on the map."""
    c, s = math.cos(a[2]), math.sin(a[2])
    return a[0] + b[0] * c + b[1] * s, a[1] - b[0] * s + b[1] * c, turned(a[2] + b[2])


def sub(a, b):
    """The pose b of the map, as seen from a."""
    c, s, dx, dy = math.cos(a[2]), math.sin(a[2]), b[0] - a[0], b[1] - a[1]
    return dx * c - dy * s, dx * s + dy * c, turned(b[2] - a[2])


def where(pose, p):
    """Places [(right, forward)] seen from a pose, on the map."""
    c, s = math.cos(pose[2]), math.sin(pose[2])
    return np.stack([pose[0] + p[:, 0] * c + p[:, 1] * s, pose[1] - p[:, 0] * s + p[:, 1] * c], 1)


def where3(pose, p):
    """The same with heights: [(right, forward, up)]."""
    return np.concatenate([where(pose, p[:, :2]), p[:, 2:3]], 1)


class Lens(object):
    """How a camera sits. Places are (right, forward, up) from the floor under the axle, in the direction that it looks."""

    def __init__(self, mount, w, h):
        self.f = w / 2.0 / math.tan(math.radians(mount["fov"]) / 2)
        t = math.radians(mount["tilt"])
        self.ct, self.st, self.high, self.ahead, self.w, self.h = math.cos(t), math.sin(t), mount["camera"], mount["ahead"], w, h
        self.side = float(mount.get("side") or 0.0)     # it sits this far to the right of his middle, in the direction that it looks
        yaw = math.radians(mount.get("yaw") or 0.0)     # it looks this much to the right of where it should
        self.cy, self.sy, self.yaw = math.cos(yaw), math.sin(yaw), yaw
        lean, self.bend = math.radians(mount.get("lean") or 0.0), float(mount.get("bend") or 0.0)
        self.cl, self.sl = math.cos(lean), math.sin(lean)
        self.key = (round(yaw, 4), round(lean, 4), round(self.bend, 4), round(mount["fov"], 3), round(mount["tilt"], 3), round(mount["camera"], 3), round(mount["ahead"], 3), round(self.side, 3), w, h)

    def rays(self, p):
        a, b = (p[:, 0] - self.w / 2.0) / self.f, (p[:, 1] - self.h / 2.0) / self.f
        if self.bend:                           # a point at r from the middle is seen at r * (1 + bend * r * r)
            seen = np.hypot(a, b)
            r = seen.copy()
            for _ in range(8):
                r = np.clip(r - (r * (1 + self.bend * r * r) - seen) / np.maximum(1 + 3 * self.bend * r * r, 0.1), 0, 3)
            k = np.where(seen > 1e-9, r / np.maximum(seen, 1e-9), 1.0)
            a, b = a * k, b * k
        a, b = a * self.cl - b * self.sl, a * self.sl + b * self.cl
        f = self.ct - b * self.st
        return np.stack([a * self.cy + f * self.sy, f * self.cy - a * self.sy, -self.st - b * self.ct], 1)

    def depth(self, q):
        """How far places are from the camera, along the way it looks."""
        return ((q[:, 0] - self.side) * self.sy + (q[:, 1] - self.ahead) * self.cy) * self.ct - (q[:, 2] - self.high) * self.st

    def pixels(self, q):
        """(places in the picture, whether they are in front of the camera)"""
        r, f, u = q[:, 0] - self.side, q[:, 1] - self.ahead, q[:, 2] - self.high
        r, f = r * self.cy - f * self.sy, r * self.sy + f * self.cy
        z = f * self.ct - u * self.st
        d = np.maximum(z, 0.05)
        a, b, ok = r / d, (-f * self.st - u * self.ct) / d, z > 0.1
        a, b = a * self.cl + b * self.sl, -a * self.sl + b * self.cl
        if self.bend:
            rr = a * a + b * b
            ok &= 1 + 3 * self.bend * rr > 0.05         # beyond that the rule folds back into the picture
            a, b = a * (1 + self.bend * rr), b * (1 + self.bend * rr)
        return np.stack([a * self.f + self.w / 2.0, b * self.f + self.h / 2.0], 1), ok

    def eye(self, pose=(0.0, 0.0, 0.0)):
        """Where the camera is when he stands there."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        return np.array([pose[0] + self.side * c + self.ahead * s, pose[1] - self.side * s + self.ahead * c, self.high])

    def floor(self, p):
        """Where these points of the picture are if they are on the floor; nan where they can't be."""
        d = self.rays(p)
        ok = d[:, 2] < -0.05
        k = np.where(ok, self.high / np.where(ok, -d[:, 2], 1.0), np.nan)
        out = np.stack([d[:, 0] * k + self.side, d[:, 1] * k + self.ahead, np.zeros(len(p))], 1)
        out[~ok | (out[:, 1] > FAR + 1.5)] = np.nan
        return out


ROWS, COLS = int(FAR / CELL), int(2 * SIDE / CELL)


def flat(img, lens, hidden, stuck=None, stands=None):
    """The floor in a picture as seen from above: (picture ROWS x COLS, how good each point is, 0 = not seen).
    Row 0 is at the axle, the last one FAR ahead. hidden: distance of the first thing for each of BINS directions.
    stands: what is no floor, as a small picture. It is known for each point then, so hidden is not needed."""
    at = _flat_at(lens)
    x, y, good = at["x"], at["y"], at["good"].copy()
    out = cv2.remap(img, x, y, cv2.INTER_LINEAR)
    if stands is None:
        good[at["far"] > np.asarray(hidden, np.float32)[at["bin"]]] = 0
    else:
        big = cv2.resize(cv2.dilate(stands.astype(np.float32), np.ones((3, 3), np.uint8)), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
        good[cv2.remap(big, x, y, cv2.INTER_LINEAR) > 0.4] = 0
    if stuck is not None:                       # his own arms
        big = cv2.resize(stuck.astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
        good[cv2.remap(big, x, y, cv2.INTER_NEAREST) > 0] = 0
    return out, good


_FLAT = {}


def _flat_at(lens):
    got = _FLAT.get(lens.key)
    if got is None:
        f, r = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
        f, r = (f + 0.5) * CELL, (r + 0.5) * CELL - SIDE
        p, front = lens.pixels(np.stack([r.ravel(), f.ravel(), np.zeros(f.size, np.float32)], 1))
        p = p.astype(np.float32).reshape(ROWS, COLS, 2)
        far = np.hypot(r, f)
        ok = front.reshape(ROWS, COLS) & (p[..., 0] > 3) & (p[..., 1] > 3) & (p[..., 0] < lens.w - 4) & (p[..., 1] < lens.h - 4) & (far < FAR)
        if len(_FLAT) > 6:
            _FLAT.clear()
        got = _FLAT[lens.key] = {"x": p[..., 0].copy(), "y": p[..., 1].copy(), "good": np.where(ok, 1.0 / (0.3 + far * far), 0).astype(np.float32), "far": far,
                                 "bin": ((np.arctan2(r, f) + math.pi) / (2 * math.pi) * BINS).astype(int) % BINS}
    return got


def shadows(things):
    """For flat(): things [(right, forward)] that stand on the floor."""
    out = np.full(BINS, 99.0, np.float32)
    for r, f in things:
        d, a = math.hypot(r, f), math.atan2(r, f)
        half = math.atan2(0.15, max(0.15, d))
        for k in range(int(math.floor((a - half + math.pi) / (2 * math.pi) * BINS)), int(math.floor((a + half + math.pi) / (2 * math.pi) * BINS)) + 1):
            out[k % BINS] = min(out[k % BINS], d - 0.15)
    return out


def _inside(good):
    """0 at the edge of what was seen, 1 a hand's width into it: no picture ends with a hard line on another."""
    ok = np.pad((good > 0).astype(np.uint8), 1, "constant")
    return np.clip(cv2.distanceTransform(ok, cv2.DIST_L2, 3)[1:-1, 1:-1] * CELL / 0.15, 0.02, 1).astype(np.float32)


def _smooth(img, good, size):
    """Smaller by size, and only what is well inside of the seen part."""
    ok = (good > 0).astype(np.float32)
    g = cv2.GaussianBlur(img.astype(np.float32) * ok, (0, 0), 0.6 * size)
    n = cv2.GaussianBlur(ok, (0, 0), 0.6 * size)
    return g / np.maximum(n, 1e-3), (cv2.erode(ok, np.ones((3, 3), np.uint8), iterations=size) > 0) & (n > 0.8)


def fit_floors(a, b, guess):
    """Shift and turn the flat floor b until it looks like the floor a, starting from the guess, the pose of b as seen from a.
    Gauss-Newton on the difference of the brightness, first coarse, then fine.
    (pose, information 3x3, likeness -1..1, square metres that overlap) or None."""
    pose = np.array(guess, float)
    out = None
    for size in (8, 4, 2):
        (ia, oa), (ib, ob) = _smooth(a[0], a[1], size), _smooth(b[0], b[1], size)
        gx, gy = cv2.Sobel(ia, cv2.CV_32F, 1, 0, ksize=3) / 8 / CELL, cv2.Sobel(ia, cv2.CV_32F, 0, 1, ksize=3) / 8 / CELL
        rows, cols = np.nonzero(ob[::size, ::size])
        rows, cols = rows * size, cols * size
        r, f = (cols + 0.5) * CELL - SIDE, (rows + 0.5) * CELL
        vb = ib[rows, cols]
        last = None
        for _ in range(12):
            c, s = math.cos(pose[2]), math.sin(pose[2])
            x, y = pose[0] + r * c + f * s, pose[1] - r * s + f * c
            u, v = ((x + SIDE) / CELL - 0.5).astype(np.float32), (y / CELL - 0.5).astype(np.float32)
            inside = (u > 1) & (v > 1) & (u < COLS - 2) & (v < ROWS - 2)
            ok = inside & oa[np.clip(v, 0, ROWS - 1).astype(int), np.clip(u, 0, COLS - 1).astype(int)]
            area = ok.sum() * (size * CELL) ** 2
            if ok.sum() < 40 or area < 0.35:
                return None
            at = u[ok].reshape(-1, 1), v[ok].reshape(-1, 1)
            va, dx, dy = [cv2.remap(m, at[0], at[1], cv2.INTER_LINEAR).ravel() for m in (ia, gx, gy)]
            w = vb[ok]
            sa, sb = va.std(), w.std()
            if sa < 0.5 or sb < 0.5:
                return None                         # a plain floor tells nothing
            k = sa / sb                             # the camera may have changed its exposure
            e = (va - va.mean()) - (w - w.mean()) * k
            noise = max(1.0, 1.48 * float(np.median(np.abs(e))))
            weight = np.minimum(1.0, 1.5 * noise / np.maximum(np.abs(e), 1e-6))
            # what a turn changes: x by f c - r s, y by -r c - f s
            j = np.stack([dx, dy, dx * (f[ok] * c - r[ok] * s) - dy * (r[ok] * c + f[ok] * s)], 1)
            j -= j.mean(0)
            h = (j * weight[:, None]).T.dot(j)
            info = h / noise ** 2
            if np.linalg.eigvalsh(info)[0] < 1e-3:
                return None
            step = np.linalg.solve(h + np.diag(np.diag(h)) * 1e-3, -(j * weight[:, None]).T.dot(e))
            big = max(abs(step[0]), abs(step[1])) / 0.15, abs(step[2]) / 0.1
            pose += step / max(1.0, max(big))
            if max(abs(step[0]), abs(step[1])) < 0.0015 and abs(step[2]) < 0.0007:
                break
        like = float(((va - va.mean()) * (w - w.mean())).mean() / (sa * sb))
        out = (tuple(float(p) for p in pose), info, like, area)
        if like < 0.2:
            return None
    return out


UP = "up"                       # the camera that looks ahead at faces, beside the one in front


def which(v):
    """Which of his cameras took a view: False the one in front, True the one behind, UP the face camera."""
    return UP if v.cam and v.cam.get("own") == UP else v.back


class View(object):
    """cam: how the camera sits, for a view that another robot gave, and for one of his face camera ("own": UP), as it was measured then.
    None: it is of one of the two others, and simulator.mount() tells.
    ground: its flat floor as (JPEG, packed mask), for one that came without its picture."""
    __slots__ = ("n", "pose", "held", "back", "jpeg", "size", "at", "what", "spot", "sure", "hidden", "stuck", "cloud", "named", "flat", "cam", "ground", "deep", "shape", "odo", "scan", "stood", "far", "range")

    def __init__(self):
        self.n, self.jpeg, self.stuck, self.flat, self.cam, self.ground, self.named = 0, None, None, None, None, None, False
        self.odo = None
        self.held = False                       # whether walls.py told where it was taken, see Stitch.hold()
        self.stood = None                       # what a depth camera saw stand and free then, as depth.pack()
        self.far = None                         # how far away the depth camera measured what is in the picture: FAR_N x FAR_N, millimetres along the way it looks, 0 = not measured
        self.range = None                       # the depth camera's picture of that moment, as depth.keep() made it
        self.scan = None                        # scans.Scan of that moment, from its place
        self.deep, self.shape = None, None      # what relief.py says about it: the bare answer, and (what it was made with, the distances)

    def as_dict(self):
        return {"n": self.n, "pose": list(self.pose), "back": self.back, "size": list(self.size), "named": self.named, "cam": self.cam, "held": self.held}


def new_id():
    """Unlike that of any view of any robot, so that maps can be put together."""
    return int.from_bytes(os.urandom(6), "big")


def pack_floor(img, good):
    ok = good > 0
    img = img.copy()
    img[~ok] = 0
    return cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])[1].tobytes(), zlib.compress(np.packbits(ok).tobytes(), 9)


def unpack_floor(ground):
    img = cv2.imdecode(np.frombuffer(ground[0], np.uint8), cv2.IMREAD_COLOR)
    ok = np.unpackbits(np.frombuffer(zlib.decompress(ground[1]), np.uint8))[:ROWS * COLS].reshape(ROWS, COLS) > 0
    f, r = np.mgrid[0:ROWS, 0:COLS].astype(np.float32)
    far = np.hypot((r + 0.5) * CELL - SIDE, (f + 0.5) * CELL)
    return img, np.where(ok, 1.0 / (0.3 + far * far), 0).astype(np.float32)


def pack_scan(s):
    """A turn of the laser scanner as two arrays of whole numbers: places in mm, and where the scanner was and sat (mm, tenths of a degree)."""
    return (s.pts * 1000).clip(-32000, 32000).round().astype(np.int16), np.array([s.eye[0] * 1000, s.eye[1] * 1000, s.sits[0] * 10, s.sits[1]]).clip(-32000, 32000).round().astype(np.int16)


def unpack_scan(pts, at):
    return scans.Scan(pts / 1000.0, (at[0] / 1000.0, at[1] / 1000.0), (at[2] / 10.0, bool(at[3])))


def small(img):
    """A picture as wide as he uses it."""
    if img.shape[1] == WIDTH:
        return img
    return cv2.resize(img, (WIDTH, int(round(img.shape[0] * float(WIDTH) / img.shape[1]))), interpolation=cv2.INTER_AREA)


def details(gray, stuck=None):
    mask = None
    if stuck is not None:
        mask = np.where(cv2.resize(stuck.astype(np.uint8), (gray.shape[1], gray.shape[0]), interpolation=cv2.INTER_NEAREST) > 0, 0, 255).astype(np.uint8)
    for least in (10, 5, 3):        # in a dim room, or when a turn smears the picture, details are faint. They compare the same way
        at, what = cv2.ORB_create(nfeatures=DETAILS, fastThreshold=least).detectAndCompute(gray, mask)
        if len(at) >= DETAILS // 2:
            break
    if what is None:
        return np.zeros((0, 2), np.float32), np.zeros((0, 32), np.uint8)
    return np.array([p.pt for p in at], np.float32).reshape(-1, 2), what


def same(a, b, better=0.8, most=60):
    """Pairs (index in a, index in b) of details that look alike, each the best for the other."""
    if len(a) < 2 or len(b) < 2:
        return np.zeros((0, 2), int)
    m = cv2.BFMatcher(cv2.NORM_HAMMING)
    there = [g[0] for g in m.knnMatch(a, b, k=2) if len(g) == 2 and g[0].distance < better * g[1].distance and g[0].distance < most]
    back = dict((g.queryIdx, g.trainIdx) for g in m.match(b, a))
    return np.array([(g.queryIdx, g.trainIdx) for g in there if back.get(g.trainIdx) == g.queryIdx], int).reshape(-1, 2)


class Stitch(object):
    def __init__(self, mount=simulator.mount, folder=None):
        self.mount, self.folder = mount, folder or FOLDER
        self.lock = threading.RLock()       # the lists; slow work is done without it
        self.clear(False)
        if on():
            self._load()

    def clear(self, files=True):
        with self.lock:
            self.views, self.links = [], []
            self.pairs = 0                  # of views that calibrate() has not seen yet
            self.version, self.points_version = getattr(self, "version", 0) + 1, getattr(self, "points_version", 0) + 1
            self._canvas, self._jpeg, self._dots, self._drawn = None, (None, None, None), (None, None), {}
            self.key, self.tones, self.wrong, self._early = object(), {}, {}, 0     # another one for each map; brightness of the views; how many were drawn before their depth was known
            self._unplaced = None, set()
            self.misfit = None              # how far the links are off on the whole, metres
            self.last = {}                  # camera -> its newest view
            self.fixed = {}                 # number of a view -> its place by walls.py. Nothing else moves it
            self._walls = np.zeros((0, 3))  # what the laser scanner has drawn, see walls.Walls.places()
            if files and os.path.isdir(self.folder):
                for name in os.listdir(self.folder):
                    if name in ("views.json", "restitch.json", "walls.npz", "whole.npz", "cubes.npz", "floor.npz") or name.endswith((".npz", ".jpg")) and name.split(".")[0].isdigit():
                        os.remove(os.path.join(self.folder, name))

    # ------------------------------------------------------------- the folder

    def open(self, folder, got=None):
        """Go on with the map in another folder. got: what read() said about it, so that nobody has to wait for that."""
        got = self.read(folder) if got is None and on() else got
        with self.lock:
            self.clear(False)
            self.folder = folder
            self.views, self.links = got or ([], [])
            self._fix()
            self._last_floor()

    def _load(self):
        self.views, self.links = self.read(self.folder)
        self._fix()
        self._last_floor()

    def _fix(self):
        self.fixed = dict((v.n, v.pose) for v in self.views if v.held)

    def hold(self, n, pose):
        """This view was taken there, by the map of the laser scanner."""
        with self.lock:
            self.fixed[n] = tuple(float(p) for p in pose)
            for v in self.views:
                if v.n == n:
                    v.held, v.pose = True, self.fixed[n]

    def holds(self):
        """Whether most of his photos lie where the laser scanner put them. Then they aren't fitted to each other any more."""
        here = [v.n in self.fixed for v in list(self.views)]
        return bool(here) and sum(here) * 2 > len(here)

    def show_walls(self, places):
        with self.lock:
            self._walls = places
            self.points_version += 1

    def read(self, folder):
        """(views, links) of the map in a folder. With 300 photos that takes half a minute on a busy TX1."""
        try:
            with open(os.path.join(folder, "views.json"), encoding="utf-8") as f:
                got = json.load(f)
        except (OSError, IOError):
            return [], []
        except ValueError as e:
            print("[stitch] could not be read: %s" % e)
            return [], []
        views = []
        for d in got.get("views") or []:
            try:                            # one that is broken must not cost him the others
                v = View()
                v.n, v.pose, v.back, v.size, v.named, v.cam = d["n"], tuple(d["pose"]), d["back"], tuple(d["size"]), d["named"], d.get("cam")
                v.held = bool(d.get("held"))
                path = os.path.join(folder, "%d" % v.n)
                if os.path.exists(path + ".jpg"):
                    with open(path + ".jpg", "rb") as f:
                        v.jpeg = f.read()
                with np.load(path + ".npz", allow_pickle=False) as z:
                    v.at, v.what, v.spot, v.sure, v.hidden, v.cloud = [z[k] for k in ("at", "what", "spot", "sure", "hidden", "cloud")]
                    v.stuck = z["stuck"] if "stuck" in z.files else None
                    v.deep = z["deep"] if "deep" in z.files else None
                    v.stood = z["stood"] if "stood" in z.files else None
                    v.far = z["far"] if "far" in z.files else None
                    v.range = (z["range"], z["range_at"]) if "range" in z.files else None
                    if "scan" in z.files:
                        v.scan = unpack_scan(z["scan"], z["scan_at"])
                    if "floor" in z.files:
                        v.ground = z["floor"].tobytes(), z["seen"].tobytes()
                if v.jpeg or v.ground:
                    views.append(v)
            except Exception as e:
                print("[stitch] a view could not be read: %s" % e)
        for v in views:                     # maps from before borne_out() was there
            if v.far is not None and len(v.cloud):
                try:
                    v.cloud = v.cloud[self.borne_out(v, v.cloud)]
                except Exception as e:
                    print("[stitch] points not checked: %r" % e)
        here = set(v.n for v in views)
        return views, [(l[0], l[1], tuple(l[2]), np.array(l[3], float), l[4]) for l in got.get("links") or [] if l[0] in here and l[1] in here]

    def save(self, all_=False):
        """The picture and the details of a view are written when it is kept; this writes the rest."""
        with self.lock:
            if not self.views:
                return
            data = {"views": [v.as_dict() for v in self.views], "links": [[a, b, list(p), np.asarray(i).tolist(), k] for a, b, p, i, k in self.links]}
            some = [(v.n, self._arrays(v)) for v in (self.views if all_ else self.views[-4:])]
            folder = self.folder
        if not os.path.isdir(folder):
            os.makedirs(folder)
        for n, arrays in some:
            self._write(n, arrays)
        path = os.path.join(folder, "views.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)

    def raw(self, about=None):
        """All of this map in one file for whoever works on the stitching: the photos, where they lie, how the cameras sit, and what the
        laser scanner saw from there. about: what else there is to know, as it is now."""
        import io
        import zipfile
        with self.lock:
            views, links, folder = list(self.views), list(self.links), self.folder
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
            if os.path.exists(os.path.join(folder, "walls.npz")):
                z.write(os.path.join(folder, "walls.npz"), "walls.npz")
            z.writestr("views.json", json.dumps({
                "cameras": [self.mount(False), self.mount(True)], "views": [v.as_dict() for v in views],
                "links": [[a, b, [float(k) for k in p], np.asarray(i).tolist(), how] for a, b, p, i, how in links]}))
            for v in views:
                if v.jpeg:
                    z.writestr("%d.jpg" % v.n, bytes(v.jpeg))
                if v.stood is not None:
                    z.writestr("%d.stood.json" % v.n, json.dumps(v.stood.tolist()))
                if v.far is not None:
                    z.writestr("%d.far.json" % v.n, json.dumps(v.far.tolist()))
                if v.range is not None:
                    z.writestr("%d.depth.png" % v.n, np.asarray(v.range[0], np.uint8).tobytes())
                    z.writestr("%d.depth.json" % v.n, json.dumps(np.asarray(v.range[1]).tolist()))
                if v.scan is not None:
                    pts, at = pack_scan(v.scan)
                    z.writestr("%d.scan.json" % v.n, json.dumps({"mm": pts.tolist(), "at": at.tolist()}))
            if about is not None:
                about = dict(about)
                if about.get("things") is not None:
                    z.writestr("things.json", json.dumps(about.pop("things")))      # what has a name, and the walls: see maps.from_photos()
                z.writestr("rides.json", json.dumps(about.pop("rides", None)), zipfile.ZIP_DEFLATED)        # see scans.Rider.rides()
                z.writestr("now.json", json.dumps(about, default=str))
            path = os.path.join(folder, "restitch.json")
            if os.path.exists(path):
                z.write(path, "restitch.json")
        return out.getvalue()

    @staticmethod
    def _arrays(v):
        out = dict((k, getattr(v, k)) for k in ("at", "what", "spot", "sure", "hidden", "cloud"))
        if v.stuck is not None:
            out["stuck"] = v.stuck
        if v.deep is not None:
            out["deep"] = v.deep
        if v.stood is not None:
            out["stood"] = v.stood
        if v.far is not None:
            out["far"] = v.far
        if v.range is not None:
            out["range"], out["range_at"] = v.range
        if v.scan is not None:
            out["scan"], out["scan_at"] = pack_scan(v.scan)
        if v.ground is not None:
            out["floor"], out["seen"] = [np.frombuffer(g, np.uint8) for g in v.ground]
        return out

    def _write(self, n, arrays):
        if not os.path.isdir(self.folder):
            os.makedirs(self.folder)
        path = os.path.join(self.folder, "%d.npz" % n)
        tmp = "%s.%d.tmp" % (path, threading.get_ident())       # two threads write here
        with open(tmp, "wb") as f:
            np.savez(f, **arrays)
        os.replace(tmp, path)

    # ------------------------------------------------------------- views

    def _lens(self, v):
        return Lens(v.cam or self.mount(v.back), v.size[1], v.size[0])

    def look(self, img, back, hidden=None, stuck=None, quick=False, cam=None):
        """What a picture gives, as a View that is not on the map yet. quick: only to compare it with another one. cam: as in View."""
        img = small(img)
        v = View()
        v.cam = cam
        v.n, v.pose, v.back, v.size = 0, None, bool(back), img.shape[:2]
        v.hidden = np.full(BINS, 99.0, np.float32) if hidden is None else hidden
        v.stuck = (stuck > 6) if stuck is not None and (stuck > 6).any() else None
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
        v.at, v.what = details(gray, v.stuck)
        v.spot, v.sure = np.full((len(v.at), 3), np.nan, np.float32), np.zeros(len(v.at), np.uint8)
        v.cloud = np.zeros((0, 6), np.float32)
        if not quick:
            v.flat = (self._lens(v).key, flat(gray, self._lens(v), v.hidden, v.stuck))
        return v

    def shape_of(self, v):
        """relief.Shape of a view, or None while it isn't known."""
        if v.deep is None and v.far is None:
            return None
        lens, known = self._lens(v), v.sure > 0
        made = (lens.key, int(known.sum()) // 12, len(v.cloud) // 60, v.deep is not None)
        if v.shape is None or v.shape[0] != made:
            q = np.concatenate([v.spot[known], v.cloud[:, :3]]).astype(float)
            p, front = lens.pixels(q)
            ok = front & (p[:, 0] > 0) & (p[:, 1] > 0) & (p[:, 0] < lens.w) & (p[:, 1] < lens.h)
            z = lens.depth(q)
            v.shape = made, relief.fit(v.deep, lens, np.concatenate([p, z[:, None]], 1)[ok], v.stuck, v.far)
        return v.shape[1]

    def measured(self, v, points, img=None):
        """What the depth camera measured at that moment: n x 3 (right, forward, up), from the view. It says how far away each part of the photo is,
        and so where its details are, without having to see them from a second place."""
        lens = self._lens(v)
        p, front = lens.pixels(points.astype(float))
        z = lens.depth(points.astype(float))
        x, y = [np.floor(p[:, k] * FAR_N / float(s)) for k, s in ((0, lens.w), (1, lens.h))]
        ok = front & (z > 0.2) & (x >= 0) & (y >= 0) & (x < FAR_N) & (y < FAR_N)
        if ok.sum() < 200:
            return
        cell, z = (y[ok] * FAR_N + x[ok]).astype(int), z[ok]
        near = np.full(FAR_N * FAR_N, 99.0)
        np.minimum.at(near, cell, z)
        same = z < near[cell] * 1.06 + 0.02                         # what is seen past an edge doesn't count
        n = np.bincount(cell[same], minlength=FAR_N * FAR_N)
        g = (np.bincount(cell[same], z[same], FAR_N * FAR_N) / np.maximum(n, 1)).reshape(FAR_N, FAR_N)
        for _ in range(2):                                          # single holes between points that agree
            a = np.pad(g, 1, "constant")
            some = np.stack([a[1:-1, :-2], a[1:-1, 2:], a[:-2, 1:-1], a[2:, 1:-1]])
            low, high, n = np.where(some > 0, some, 99.0).min(0), some.max(0), (some > 0).sum(0)
            g = np.where((g == 0) & (n >= 3) & (high < 1.06 * low), some.sum(0) / np.maximum(n, 1), g)
        if v.stuck is not None:                                     # himself
            g[cv2.resize(v.stuck.astype(np.uint8), (FAR_N, FAR_N), interpolation=cv2.INTER_AREA) > 0] = 0
        v.far, v.shape = np.round(g * 1000).clip(0, 60000).astype(np.uint16), None
        if img is not None and v.flat is not None:                  # now it is known what of it is floor
            img = small(img)
            v.flat = lens.key, flat(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img, lens, v.hidden, v.stuck, self._stands(v))
        self._place_details(v)

    def _place_details(self, v):
        """The details of a photo whose distance was measured get their place."""
        if v.far is None or not len(v.at):
            return
        lens, a = self._lens(v), np.pad(v.far.astype(float) / 1000.0, 1, "constant")
        x, y = [np.clip((v.at[:, k] * FAR_N / float(s)).astype(int), 0, FAR_N - 1) + 1 for k, s in ((0, lens.w), (1, lens.h))]
        around = np.stack([a[y + i, x + k] for i in (-1, 0, 1) for k in (-1, 0, 1)])
        z = a[y, x]
        ok = (z > 0) & ((around > 0).sum(0) >= 6) & (np.where(around > 0, around, 0).max(0) < 1.08 * np.where(around > 0, around, 99.0).min(0))
        # On the edge of something it could be the thing or what is behind it: then it stays unknown
        v.spot[ok] = lens.eye() + lens.rays(v.at[ok].astype(float)) * z[ok][:, None]
        v.sure[ok] = np.where(z[ok] < 2.5, 4, 2)

    def _solid_of(self, v):
        """(places, which way their surfaces look, their part of the picture) of what doesn't lie flat in a photo with measured distances."""
        lens = self._lens(v)
        j, i = np.mgrid[0:FAR_N, 0:FAR_N]
        rays = lens.rays(np.stack([(i.ravel() + 0.5) * lens.w / FAR_N, (j.ravel() + 0.5) * lens.h / FAR_N], 1).astype(float))
        z, k = v.far.astype(np.float32) / 1000.0, np.ones((3, 3), np.uint8)
        # What it measures is rough from square to square, and which way a surface looks would be all noise. On edges nothing is mixed
        even = (z > 0) & (cv2.dilate(z, k) < 1.12 * cv2.erode(np.where(z > 0, z, 99.0).astype(np.float32), k))
        some = cv2.GaussianBlur(even.astype(np.float32), (7, 7), 1.6)
        z = np.where(even & (some > 0.3), 1.0 / np.maximum(cv2.GaussianBlur(np.where(even, 1.0 / np.maximum(z, 0.1), 0).astype(np.float32), (7, 7), 1.6) / np.maximum(some, 1e-3), 1e-3), 0.0).astype(float)
        q = (lens.eye() + rays * z.ravel()[:, None]).reshape(FAR_N, FAR_N, 3)
        a, b = np.zeros_like(q), np.zeros_like(q)
        a[:, 3:-3], b[3:-3] = q[:, 6:] - q[:, :-6], q[6:] - q[:-6]
        ok = z > 0
        whole = np.zeros_like(ok)
        s = np.stack([z[3:-3, :-6], z[3:-3, 6:], z[:-6, 3:-3], z[6:, 3:-3], z[3:-3, 3:-3]])
        whole[3:-3, 3:-3] = (s > 0).all(0) & (s.max(0) < 1.35 * s.min(0)) & (np.abs(s[:4].mean(0) - s[4]) < 0.03 * s[4] + 0.01)
        n = np.cross(a, b)
        size = np.linalg.norm(n, axis=2)
        n /= np.maximum(size, 1e-9)[..., None]
        return q, n, whole & (size > 1e-6) & (np.abs(n[..., 2]) < 0.5) & (q[..., 2] > 0.08)

    def by_shape(self, a, v, guess, way=0.15, turn=0.08):
        """The link from view a to v by what the depth camera measured in both, laid over each other: (pose, information, "depth") or None. It needs no
        details, so a plain wall or a door will do. Along a plain wall it knows nothing, and its information says so."""
        if a.far is None or v.far is None:
            return None
        lens = self._lens(a)
        qa, na, ok_a = self._solid_of(a)
        za = lens.depth(qa.reshape(-1, 3)).reshape(FAR_N, FAR_N)
        qv, _, ok_v = self._solid_of(v)
        p = qv[ok_v]
        if len(p) < 150 or ok_a.sum() < 150:
            return None
        p = p[np.linspace(0, len(p) - 1, min(len(p), 900)).astype(int)]
        pose, first = np.array(guess, float), np.array(guess, float)
        prior = np.diag([way ** -2, way ** -2, turn ** -2])

        def pairs(pose, gate):
            q = where3(pose, p)
            at, front = lens.pixels(q)
            x, y = [np.floor(at[:, k] * FAR_N / float(s)) for k, s in ((0, lens.w), (1, lens.h))]
            ok = front & (x >= 0) & (y >= 0) & (x < FAR_N) & (y < FAR_N)
            x, y = np.where(ok, x, 0).astype(int), np.where(ok, y, 0).astype(int)
            seen = ok & (za[y, x] > 0.1)
            on = seen & ok_a[y, x]
            e = ((q - qa[y, x]) * na[y, x]).sum(1)
            near = np.linalg.norm(q - qa[y, x], axis=1)
            z = lens.depth(q)
            return q, na[y, x], e, on & (np.abs(e) < gate) & (near < 3 * gate + 0.1), seen, z, za[y, x]
        for i in range(12):
            gate = (0.3, 0.2, 0.15)[min(i // 2, 2)]
            q, n, e, ok, seen, z, _ = pairs(pose, gate)
            if ok.sum() < 100:
                return None
            s = 0.012 + 0.008 * z[ok] ** 2
            w = 1 / (s * s) / (1 + (e[ok] / (2 * s)) ** 2)
            j = np.stack([n[ok, 0], n[ok, 1], n[ok, 0] * (q[ok, 1] - pose[1]) - n[ok, 1] * (q[ok, 0] - pose[0])], 1)
            h = (j * w[:, None]).T.dot(j) / 40.0            # points beside each other are off alike
            d = first - pose
            d[2] = turned(d[2])
            step = np.linalg.solve(h + prior, -(j * w[:, None]).T.dot(e[ok]) / 40.0 + prior.dot(d))
            pose += np.clip(step, -0.2, 0.2)
            if np.abs(step).max() < 5e-4 and i >= 5:
                break
        q, n, e, ok, seen, z, there = pairs(pose, 0.15)
        solid = seen & (np.abs(z - there) < 0.04 + 0.03 * z)
        through = seen & (z < there - 0.15 - 0.05 * z)      # v sees something where a looked through it
        if seen.sum() < 150 or solid.sum() < 0.7 * seen.sum() or through.sum() > 0.12 * seen.sum():
            return None
        d = pose - first
        if math.hypot(d[0], d[1]) > 3 * way or abs(turned(d[2])) > 3 * turn:
            return None
        # The surfaces' directions are a little off, too, which looks as if they held him along a wall
        turn_, size = np.linalg.eigh(h[:2, :2])[::-1]
        size = np.maximum(size - 0.03 * size.sum(), 0.05)
        h[:2, :2] = (turn_ * size).dot(turn_.T)
        k = np.linalg.eigvalsh(h)[0]
        cov = np.linalg.inv(h + np.eye(3) * (0.5 + max(0.0, -k))) + np.diag([0.015 ** 2, 0.015 ** 2, 0.006 ** 2])
        return (float(pose[0]), float(pose[1]), turned(float(pose[2]))), np.linalg.inv(cov), "depth"

    def _stands(self, v):
        got = self.shape_of(v)
        return None if got is None else ~got.floor

    def set_depth(self, v, deep):
        v.deep, v.shape, v.flat = deep, None, None
        if os.path.exists(os.path.join(self.folder, "%d.npz" % v.n)):
            self._write(v.n, self._arrays(v))
        self._paint(v)                          # better than what was drawn before this was known

    def set_seen(self, tones, wrong):
        """What comparing all views has shown: their brightness, and parts of them where another one saw something in between."""
        with self.lock:
            new = sum(int((m & ~self.wrong[n] if n in self.wrong else m).sum()) for n, m in wrong.items())
            if new > 40 or set(self.wrong) - set(wrong):
                self.wrong, self._canvas = wrong, None
                self.version += 1
            off = max([abs(math.log(a / b)) for n, t in tones.items() for a, b in zip(t, self.tones.get(n, (1.0, 1.0, 1.0)))] or [0])
            if off > 0.05:
                self.tones, self._canvas = tones, None
                self.version += 1

    def unplaced(self):
        """Numbers of the views that aren't shown: nobody knows yet how they belong to the others, so drawn together they would only lie across
        each other. What is shown says spots.shown()."""
        import spots
        with self.lock:
            views, links = list(self.views), list(self.links)
        key = len(views), len(links), views[-1].n if views else 0, self.version, self.mount(True).get("known", True)
        if self._unplaced[0] == key:
            return self._unplaced[1]
        seen = spots.shown(views, links)
        # Where his laser map told the place it is known, whatever the photos know of each other: on a good map of the whole garage 191 of 203 were hidden
        out = set(v.n for v in views if v.n not in seen and not v.held)
        if not self.mount(True).get("known", True):     # nobody knows yet how the back camera sits: its floor would float in the air
            out |= set(v.n for v in views if v.back and v.cam is None)
        if out != self._unplaced[1]:
            with self.lock:
                self._canvas = None
                self.version += 1
                self.points_version += 1
        self._unplaced = key[:3] + (self.version, key[4]), out
        return out

    def redraw(self):
        """The floor anew, if some of it was drawn before it was known what of it is floor."""
        with self.lock:
            if self._early and self._canvas is not None:
                self._canvas = None
                self.version += 1

    def _picture(self, v):
        return cv2.imdecode(np.frombuffer(v.jpeg, np.uint8), cv2.IMREAD_COLOR)

    def _floor_of(self, v):
        """The flat floor of a view in gray, made again if the camera is known better by now."""
        lens = self._lens(v)
        if v.flat is None or v.flat[0] != lens.key:
            if v.jpeg is None:
                img, good = unpack_floor(v.ground)
                v.flat = (lens.key, (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), good))
            else:
                v.flat = (lens.key, flat(cv2.cvtColor(self._picture(v), cv2.COLOR_BGR2GRAY), lens, v.hidden, v.stuck, self._stands(v)))
            old = [o for o in self.views if o.flat is not None and o is not v]
            for o in old[:-60]:
                o.flat = None               # they can be made again: memory is short
        return v.flat[1]

    def _spots(self, v):
        """Where the details of a view are, from it: measured, or else as if they were on the floor."""
        out = self._lens(v).floor(v.at)
        known = v.sure > 0
        out[known] = v.spot[known]
        return out, known

    def _measure(self, a, b, between_them, pairs):
        """Details seen from two places: where they are. between_them: pose of b from a. Fills in spot and sure of both."""
        if a.jpeg is None or b.jpeg is None:
            return
        la, lb = self._lens(a), self._lens(b)
        pa, pb, pairs = self._exact(a, b, pairs)
        if not len(pairs):
            return
        ra, rb = la.rays(pa), lb.rays(pb)
        c, s = math.cos(between_them[2]), math.sin(between_them[2])
        turn = lambda q: np.stack([q[:, 0] * c + q[:, 1] * s, -q[:, 0] * s + q[:, 1] * c, q[:, 2]], 1)
        ra, rb = ra / np.linalg.norm(ra, axis=1)[:, None], turn(rb / np.linalg.norm(rb, axis=1)[:, None])
        oa = la.eye()
        ob = lb.eye(between_them)
        o = ob - oa
        ab, ao, bo = (ra * rb).sum(1), ra.dot(o), rb.dot(o)
        n = 1 - ab * ab
        ok = n > 0.0019                     # at least 2.5 degrees apart: half a pixel is 0.06
        n = np.maximum(n, 1e-9)
        da, db = (ao - ab * bo) / n, (ab * ao - bo) / n
        p, q = oa + ra * da[:, None], ob + rb * db[:, None]
        miss = np.linalg.norm(p - q, axis=1)
        ok &= (da > 0.3) & (db > 0.3) & (da < 8) & (miss < 0.015 + 0.006 * da)
        mid = (p + q) / 2
        ok &= (mid[:, 2] > -0.12) & (mid[:, 2] < 3.2)
        for v, idx, spots in ((a, pairs[ok, 0], mid[ok]), (b, pairs[ok, 1], None)):
            if spots is None:
                d = mid[ok] - np.array([between_them[0], between_them[1], 0.0])
                spots = np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c, d[:, 2]], 1)
            old = v.sure[idx].astype(float)
            v.spot[idx] = np.where(old[:, None] > 0, (np.nan_to_num(v.spot[idx]) * old[:, None] + spots) / (old[:, None] + 1), spots)
            v.sure[idx] = np.minimum(old + 1, 5)

    # ------------------------------------------------------------- how two views belong together

    def by_landmarks(self, a, v, guess=None, pairs=None):
        """The pose of v as seen from the view a, from the landmarks that both see: (pose, information, how many agree) or None.
        One whose place isn't measured yet may be on the floor or anywhere on the line that a saw it on."""
        pairs = same(a.what, v.what) if pairs is None else pairs
        if len(pairs) < AGREE:
            return None
        spots, known = self._spots(a)
        spots, known, to = spots[pairs[:, 0]].astype(float), known[pairs[:, 0]], v.at[pairs[:, 1]].astype(float)
        some = ~np.isnan(spots[:, 0])
        la, lens = self._lens(a), self._lens(v)
        rays = la.rays(a.at[pairs[:, 0]].astype(float))
        see = (np.where(some[:, None], spots, 0.0), some, known, la.eye(), rays / np.hypot(rays[:, 0], rays[:, 1])[:, None], to, lens)
        tries = [tuple(guess)] if guess is not None else []
        if some.sum() >= 8:
            tries += self._three(spots[some], to[some], lens)
        if known.sum() >= 12:
            tries += self._three(spots[known], to[known], lens)
        if not tries:
            return None
        got = self._settle(see, tries)
        if got is None:
            return None
        pose, h, q, which = got
        use = q < 9.0
        cells = lambda pick: len(set(tuple(p) for p in (to[pick] / 10).astype(int).tolist()))      # each part of the picture once
        n = cells(use)
        spread = to[use].max(0) - to[use].min(0) if use.any() else np.zeros(2)
        if n < AGREE or cells(use & which) < 8 or use.sum() < 0.45 * len(pairs) or spread[0] < 0.2 * lens.w:
            return None                     # only what has a place tells how far it was
        info = h / 2.25
        if cells(use & which & known) < 8:
            # Hardly any of them was measured, the others are only taken for floor. That tells the turn well, but not how far it was.
            info = np.linalg.inv(np.linalg.inv(info + np.eye(3) * 1e-6) + np.diag([GUESSED ** 2, GUESSED ** 2, 0.0]))
        return (float(pose[0]), float(pose[1]), turned(float(pose[2]))), info, n

    @staticmethod
    def alike(a, v):
        """Whether two views show the same place: True, False, or None if that can't be told. No distances are needed for it, which
        he doesn't have while he only turns. Views of one place have 60 and more details in common, of two places hardly ten."""
        n = len(same(a.what, v.what))
        return True if n >= ALIKE else False if n < AGREE and min(len(a.at), len(v.at)) >= PLENTY else None

    def spun(self, a, v, pairs=None, about=None):
        """How far he turned to the right on the spot between two pictures of one camera, how many landmarks say so, and how far
        off that may be; or None. A turn moves all of them by the same angle, near or far, so nothing needs to be measured for it.
        But a camera that sits away from his axle swings around it, and then what is near moves by more: with ROOM that comes out about right.
        about: (how far he turned by his moves, how far off that may be at most). In front of a plain wall his own arm is all
        that looks alike, and it stays where it is: that must not count as not having turned."""
        pairs = same(a.what, v.what) if pairs is None else pairs
        if len(pairs) < AGREE:
            return None
        far = np.abs(a.at[pairs[:, 0]].astype(float) - v.at[pairs[:, 1]]).max(1) > 3.0
        moved = about is not None and (abs(about[0]) > 0.02 or about[1] > 0.1)
        if which(a) == which(v) and (far.sum() >= AGREE or moved):
            pairs = pairs[far]                  # what stays where it is while the rest moves is a part of himself
        elif which(a) == which(v) and np.ptp(v.at[pairs[:, 1], 0]) < 0.7 * v.size[1]:
            return None                         # and if nothing else can be told, that says nothing
        p, q = [self._lens(o).rays(o.at[pairs[:, k]].astype(float)) for k, o in enumerate((a, v))]
        d = np.arctan2(p[:, 0], p[:, 1]) - np.arctan2(q[:, 0], q[:, 1])
        up = np.abs(p[:, 2] / np.hypot(p[:, 0], p[:, 1]) - q[:, 2] / np.hypot(q[:, 0], q[:, 1])) < 0.12        # and leaves them at their height
        if up.sum() < AGREE:
            return None
        d = d[up]
        if about is not None:
            d = d[np.abs(turned_all(d / (1 + abs(self._lens(v).ahead) / ROOM) - about[0])) < about[1]]
            if len(d) < AGREE:
                return None
        near = lambda c: np.abs(d - c) < 0.05
        best = max(d.tolist(), key=lambda c: int(near(c).sum()))
        use = near(np.median(d[near(best)]))
        if use.sum() < AGREE or use.sum() < 0.4 * len(d):
            return None
        turn, swing = float(np.median(d[use])), abs(self._lens(v).ahead) / ROOM
        return turn / (1 + swing), int(use.sum()), 0.012 + 0.5 * swing * abs(turn)

    @staticmethod
    def told(a, v):
        """How far he turned from one view to the other by his moves alone, and how far off that may be, for spun(); or None."""
        if not a.odo or not v.odo:
            return None
        d = turned(sub(a.odo[0], v.odo[0])[2])
        return d, 0.06 + 0.08 * abs(d) + 1.5 * abs(v.odo[1][1] - a.odo[1][1])

    def across(self, a, v):
        """The link between a photo of the camera in front and one of the back camera from the same spot, or None. Its way isn't quite
        0, by which it is told from the others: those are of one camera."""
        import spots
        about = self.told(a, v)
        got = spots.across(self, a, v, (about[0], min(0.6, about[1] + 0.04))) if about else None
        return got and ((ACROSS, 0.0, got[0]), np.diag([0.04 ** -2, 0.04 ** -2, got[2] ** -2]), "landmarks")

    def _settle(self, see, tries, rounds=8):
        """The pose with the least energy, starting from the best of the tries: (pose, how firmly it is held, squares, which at their place) or None."""
        cost = lambda p, cap: float(np.minimum(self._off(see, p)[1], cap * cap).sum())
        pose = np.array(min(tries, key=lambda t: cost(t, 8.0)), float)
        for cap in (12.0, 5.0, 3.0):
            for _ in range(rounds):
                e, q, which = self._off(see, pose)
                use = q < cap * cap
                if use.sum() < 8:
                    return None
                j = np.stack([(self._off(see, pose + d, which)[0] - e)[use].ravel() / 1e-4 for d in np.eye(3) * 1e-4], 1)
                h = j.T.dot(j)
                step = np.linalg.solve(h + np.eye(3) * 1e-3, -j.T.dot(e[use].ravel()))
                pose = pose + np.clip(step, -0.4, 0.4)
                if np.abs(step).max() < 1e-4:
                    break
        _, q, which = self._off(see, pose)
        return pose, h, q, which

    @staticmethod
    def _off(see, pose, which=None):
        """How far, in pixels, landmarks are from where a camera at this pose would see them: (x and y, the square, which were taken at their place)."""
        spots, some, known, eye, rays, to, lens = see
        c, s = math.cos(pose[2]), math.sin(pose[2])

        def seen(q):
            dx, dy = q[:, 0] - pose[0], q[:, 1] - pose[1]
            p, front = lens.pixels(np.stack([dx * c - dy * s, dx * s + dy * c, q[:, 2]], 1))
            return p, front
        p, front = seen(spots)
        a = p - to
        a[~front | ~some] = 1e3
        near, ok1 = seen(eye + rays * eyes.NEAR_M)
        far, ok2 = seen(eye + rays * 60.0)
        line = near - far
        t = np.clip(((to - far) * line).sum(1) / np.maximum((line * line).sum(1), 1e-9), 0, 1)
        b = far + line * t[:, None] - to
        b[~ok2 | ~ok1 | known] = 1e3
        qa, qb = (a * a).sum(1), (b * b).sum(1) + 0.5
        if which is None:
            which = qa <= qb
        return np.where(which[:, None], a, b), np.where(which, qa, qb), which

    def _three(self, q, to, lens):
        """Poses that a few landmarks alone suggest."""
        f = np.array([[lens.f, 0, lens.w / 2.0], [0, lens.f, lens.h / 2.0], [0, 0, 1.0]])
        try:
            ok, r, t, _ = cv2.solvePnPRansac(q.reshape(-1, 1, 3), to.reshape(-1, 1, 2), f, None, iterationsCount=200, reprojectionError=6.0, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return []
        if not ok:
            return []
        r = cv2.Rodrigues(r)[0]
        eye, ahead = -r.T.dot(t).ravel(), r[2]
        h = math.atan2(ahead[0], ahead[1]) - lens.yaw
        if not np.isfinite(eye).all() or abs(eye[2] - lens.high) > 1.0:
            return []
        off = lens.eye((0.0, 0.0, h))
        return [(eye[0] - off[0], eye[1] - off[1], h)]

    def fit(self, a, v, guess, known=False):
        """The link from view a to v: (pose of v from a, information, "landmarks" / "floor") or None.
        known: the guess is good to some 10 cm, so floors may be compared even if no landmark is seen from both."""
        marks = self.by_landmarks(a, v, guess)
        if marks is None and not known:
            return None
        start = marks[0] if marks else guess
        if marks is None and math.hypot(start[0], start[1]) > 2.5:
            return None
        got = fit_floors(self._floor_of(a), self._floor_of(v), start)
        if got and got[2] > (0.45 if marks else 0.8) and (marks or got[3] > 1.2):
            off = sub(start, got[0])
            if math.hypot(off[0], off[1]) < (0.12 if marks else 0.15) and abs(off[2]) < (0.06 if marks else 0.08):
                # What stands on the floor is smeared over it, so the floor alone is not trusted much.
                info = self._sober(got[1], *((0.02, 0.01) if marks else (0.08, 0.05)))
                if marks:
                    return self._both(marks[0], self._sober(marks[1], 0.03, 0.01), got[0], info) + ("landmarks",)
                return got[0], info, "floor"
        if marks:
            return marks[0], self._sober(marks[1], 0.03, 0.01), "landmarks"
        return None

    @staticmethod
    def _sober(info, way, turn):
        """Neighbouring points of a picture aren't independent, so it is never as exact as it looks."""
        cov = np.linalg.inv(info + np.eye(3) * 1e-6) * 20
        return np.linalg.inv(cov + np.diag([way ** 2, way ** 2, turn ** 2]))

    @staticmethod
    def _both(p, ip, q, iq):
        d = np.array([q[0] - p[0], q[1] - p[1], turned(q[2] - p[2])])
        d = np.linalg.solve(ip + iq, iq.dot(d))
        return (p[0] + d[0], p[1] + d[1], turned(p[2] + d[2])), ip + iq

    # ------------------------------------------------------------- what comes in

    def near_views(self, pose, far=APART_M, turn=APART_H):
        """The views from about here, the nearest first."""
        out = []
        for v in self.views:
            d, a = math.hypot(v.pose[0] - pose[0], v.pose[1] - pose[1]), abs(turned(v.pose[2] - pose[2]))
            if d < far and a < turn:
                out.append((d / far + a / turn, v))
        return [v for _, v in sorted(out, key=lambda o: o[0])]

    def by_scans(self, scan, pose, err, herr, most=4):
        """[(view, (pose from it, information, "laser"))]: what the laser scanner says about the way from views nearby to this pose. Which
        way they look doesn't matter, the scanner looks all around."""
        if scan is None:
            return []
        near = sorted(((math.hypot(a.pose[0] - pose[0], a.pose[1] - pose[1]) + 0.2 * abs(turned(a.pose[2] - pose[2])), i, a) for i, a in enumerate(self.views)
                       if a.scan is not None and math.hypot(a.pose[0] - pose[0], a.pose[1] - pose[1]) < scans.FAR_M), key=lambda n: n[:2])
        pick = near[:most]
        old = [n for n in near[most:] if n[0] < 2.0]        # and one from long ago, so that errors don't add up from view to view
        if old:
            pick.append(min(old, key=lambda n: n[1]))
        out, way, turn = [], 0.05 + 3 * err, 0.05 + 3 * herr
        for _, _, a in pick:
            got = scans.match(a.scan, scan, sub(a.pose, pose), way, turn)
            if got is None or scans.held(got[1])[0] > scans.WEAK_M:
                continue
            if not out:
                pose, way, turn = add(a.pose, got[0]), 0.2, 0.12
            out.append((a, (got[0], got[1], "laser")))
        return out

    def place_scan(self, scan, pose, err, herr):
        """Where he stood at this scan, by the scans on the map: (pose, error, error of the heading) or None."""
        got = self.by_scans(scan, pose, err, herr, 2)[:2]
        if not got:
            return None
        a, link = got[0]
        at = add(a.pose, link[0])
        for b, l in got[1:]:
            d = sub(at, add(b.pose, l[0]))
            if math.hypot(d[0], d[1]) < 0.15 and abs(d[2]) < 0.05:
                at = add(at, (d[0] / 2, d[1] / 2, d[2] / 2))
        off = scans.held(link[1])
        return at, off[0] + 0.01, off[1] + 0.003

    def forget_scans(self):
        """The scanner sat otherwise than was said: what it seemed to show is wrong."""
        with self.lock:
            for v in self.views:
                v.scan = None
                if v.cloud is not None and len(v.cloud):        # nor its points among those of the photo, which shape it
                    keep = np.abs(v.cloud[:, 3:] - np.array(LASER)).max(1) > 2
                    if not keep.all():
                        v.cloud = v.cloud[keep]
            self.links = [l for l in self.links if l[4] != "laser"]
        self.save(True)

    def place(self, v, pose, err=0.3, herr=0.2, laser=True):
        """Where v was really taken, by what is on the map already: (pose, error, error of the heading) or None. Adds nothing.
        laser: the scanner may tell too. It knows a shape again, not a place, so not when he may stand anywhere."""
        got = self.place_scan(v.scan, pose, err, herr) if laser else None
        if got is not None:
            return got
        for a in [a for a in self.near_views(pose, 1.0, 0.6) if a.far is not None][:2] if v.far is not None else []:
            got = self.by_shape(a, v, sub(a.pose, pose), 0.05 + err, 0.03 + herr)
            if got is not None and scans.held(got[1])[0] < 0.08:     # in a corner, say: not only along a wall
                off = scans.held(got[1])
                return add(a.pose, got[0]), off[0] + 0.02, off[1] + 0.005
        for a in self.near_views(pose, 1.2, 0.7)[:3]:
            got = self.fit(a, v, sub(a.pose, pose), err < 0.35)
            if got is None:
                continue
            at = add(a.pose, got[0])
            off = math.hypot(at[0] - pose[0], at[1] - pose[1]), abs(turned(at[2] - pose[2]))
            if off[0] > SLACK[0] + 4 * err or off[1] > SLACK[1] + 4 * herr:
                continue
            c = np.linalg.inv(got[1])
            return at, math.sqrt(max(c[0, 0], c[1, 1])) + 0.02, math.sqrt(c[2, 2]) + 0.005
        return None

    def find(self, v, but=()):
        """Where on the whole map v was taken, without any idea, not going by the views in but: (pose, how many landmarks agree) or None."""
        with self.lock:
            views = [a for a in self.views if a.n not in but]
        found = []
        for a in views:
            got = self.by_landmarks(a, v)
            if got and got[2] >= SURE:
                found.append((add(a.pose, got[0]), got[2]))
        if not found:
            return None
        best = max(found, key=lambda f: f[1])
        # Two doors that look alike: then he waits for a view that only fits one place
        for at, n in found:
            if n > 0.7 * best[1] and (math.hypot(at[0] - best[0][0], at[1] - best[0][1]) > 1.0 or abs(turned(at[2] - best[0][2])) > 0.35):
                return None
        return best

    def facing(self, v, pose, far=0.5):
        """Which way he looks, if he stands about where he believes: by what the same camera saw from here in any direction. No distances are needed, which
        he often doesn't have of what is far away. (pose, how many landmarks agree) or None."""
        with self.lock:
            views = [a for a in self.views if which(a) == which(v) and math.hypot(a.pose[0] - pose[0], a.pose[1] - pose[1]) < far]
        found = []
        for a in views:
            got = self.spun(a, v)
            if got and got[1] >= ALIKE:
                found.append((turned(a.pose[2] + got[0]), got[1]))
        if not found:
            return None
        h, n = max(found, key=lambda f: f[1])
        if any(m > 0.7 * n and abs(turned(g - h)) > 0.35 for g, m in found):
            return None                         # looks alike in two directions
        return (pose[0], pose[1], h), n

    def keep(self, v, pose, img, err=0.1, herr=0.05, odo=None, spot=(), sure=False, held=False, key=None):
        """Put a view on the map. pose: where he believes it was taken. odo: the same by his moves alone, and how far off those
        have become by now, so that the way between two views is known apart from the landmarks. spot: numbers of views from the
        very same spot, where he has only turned since (around.py); sure: the other camera has already told how far. Returns where it was, after everything was fitted together."""
        lens, told = self._lens(v), tuple(float(p) for p in pose)        # held: walls.py knows the place, and nothing here moves it
        links, spins, before = [], [], self.last.get(which(v))
        if spot:
            v.odo = odo
            for a in [a for a in self.views if a.n in spot and which(a) == which(v) and abs(turned(a.pose[2] - pose[2])) < 0.8]:
                got = self.spun(a, v, None, self.told(a, v))
                if got and got[1] >= ALIKE and abs(turned(a.pose[2] + got[0] - pose[2])) < (0.15 if sure else 0.5 + 4 * herr):
                    spins.append((a, ((0.0, 0.0, got[0]), np.diag([0.04 ** -2, 0.04 ** -2, got[2] ** -2]), "landmarks"), got[1]))
            if spins:                           # the most exact one says where he looks
                a, link, _ = max(spins, key=lambda s: s[1][1][2, 2])
                if link[1][2, 2] > 0.04 ** -2:
                    pose = add(a.pose, link[0])
        lasers = self.by_scans(v.scan, pose, err, herr)
        if spins and max(s[2] for s in spins) >= ALIKE:
            # How far he turned on the spot two photos know: everything in them has moved alike. A scanner that says otherwise follows something that goes
            # along with him, like the line where it meets the floor
            lasers = [l for l in lasers if abs(turned(add(l[0].pose, l[1][0])[2] - pose[2])) < 0.12]
        if lasers:
            pose = add(lasers[0][0].pose, lasers[0][1][0])
            err, herr = min(err, 0.05), min(herr, 0.02)
        before = before if before in self.views else None
        close = [a for a in self.near_views(pose, 2.2, 1.0) if a is not before][:4]
        for a in ([before] if before else []) + close:
            if a.n in spot:
                continue
            rel = sub(a.pose, pose)
            got = self.fit(a, v, rel, a is before or err < 0.3)
            if got:
                off = sub(rel, got[0])
                if a is before and odo and a.odo and odo[1][0] >= a.odo[1][0]:
                    # Since the last one he can't have lost track by much
                    mine, e = sub(sub(a.odo[0], odo[0]), got[0]), 0.02 + odo[1][0] - a.odo[1][0]
                    if math.hypot(mine[0], mine[1]) > 0.08 + 3 * e and math.hypot(*sub(sub(a.odo[0], odo[0]), rel)[:2]) < 0.1:
                        continue
                if math.hypot(off[0], off[1]) < SLACK[0] + 4 * err and abs(off[2]) < SLACK[1] + 4 * herr:
                    links.append((a, got))
        links += [s[:2] for s in spins]
        shapes = []
        if v.far is not None:
            for a in [a for a in self.near_views(pose, 1.5, 0.8) if a.far is not None][:4]:
                got = self.by_shape(a, v, sub(a.pose, pose), 0.05 + min(err, 0.3), 0.03 + min(herr, 0.1))
                if got is not None:
                    shapes.append((a, got))
        if spot:                                # what one camera sees now the other one may have seen before
            other = [a for a in self.views if a.n in spot and which(a) != which(v) and abs(turned(a.pose[2] - pose[2])) < 0.6]
            for a in sorted(other, key=lambda a: abs(turned(a.pose[2] - pose[2])))[:3]:
                got = self.across(a, v)
                if got:
                    links.append((a, got))
        if lasers:                              # what looks alike in two photos needn't be the same thing. The shape of the room decides
            def off(a, got):
                d = sub(pose, add(a.pose, got[0]))
                return math.hypot(d[0], d[1]) > 0.2 or abs(d[2]) > 0.08
            links = [l for l in links if not off(*l)]
            shapes = [l for l in shapes if not off(*l)]
        with self.lock:
            if key is not None and self.key is not key:
                return None                     # key: of the map that it was taken for. Another one is open by now
            v.n, v.pose, v.held = new_id(), told if held else tuple(pose), held
            if held:
                self.fixed[v.n] = v.pose
            for a, got in lasers + shapes:
                self.links.append((a.n, v.n) + got)
            for a, got in links:
                self.links.append((a.n, v.n, got[0], got[1], got[2]))
            # What the wheels and eyes.py say. Also the only link where a floor is plain and nothing stands about.
            newest = next((o for o in reversed(self.views) if o in self.last.values()), None) or (min(self.views, key=lambda o: math.hypot(o.pose[0] - v.pose[0], o.pose[1] - v.pose[1])) if self.views else None)
            if newest is not None:
                d = sub(newest.pose, v.pose)
                spin = abs(turned(d[2] - (math.pi if newest.back != v.back else 0)))
                sw, sh = 0.03 + 0.08 * math.hypot(d[0], d[1]) + 0.03 * spin, 0.02 + 0.05 * spin + 0.02 * math.hypot(d[0], d[1])
                if odo and newest.odo and odo[1][0] >= newest.odo[1][0]:
                    mine, (e, eh) = sub(newest.odo[0], odo[0]), [0.02 + b - a for a, b in zip(newest.odo[1], odo[1])]
                    if math.hypot(mine[0] - d[0], mine[1] - d[1]) < 0.3 + 3 * e and abs(turned(mine[2] - d[2])) < 0.2 + 3 * eh:
                        d, sw, sh = mine, e, eh             # else somebody carried him, or put him right on the page
                self.links.append((newest.n, v.n, d, np.diag([sw ** -2, sw ** -2, sh ** -2]), "moves"))
            v.odo = odo
            self.views.append(v)
            self.last[which(v)] = v
            v.jpeg = cv2.imencode(".jpg", small(img), [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        self.solve()
        for a, _ in links[:3]:
            self._measure(a, v, sub(a.pose, v.pose), same(a.what, v.what, 0.75))
        self.pairs += len(links)
        self._cloud_of_details(v, img, lens)
        for a, _ in links[:1]:
            self._cloud_of_details(a, None, lens)
        self._paint(v)
        if not os.path.isdir(self.folder):
            os.makedirs(self.folder)
        with open(os.path.join(self.folder, "%d.jpg" % v.n), "wb") as f:
            f.write(v.jpeg)
        self._write(v.n, self._arrays(v))
        if len(self.views) > MOST:
            self._thin()
        return v.pose

    def _cloud_of_details(self, v, img, lens):
        """Measured landmarks are points too."""
        idx = np.nonzero(v.sure > 0)[0]
        if len(idx):
            if img is None and v.jpeg is None:
                return                      # another robot's: its points came with it
            img = small(img) if img is not None else self._picture(v)
            at = np.clip(v.at[idx].astype(int), 0, [v.size[1] - 1, v.size[0] - 1])
            color = img[at[:, 1], at[:, 0]] if img.ndim == 3 else np.repeat(img[at[:, 1], at[:, 0]][:, None], 3, 1)
            self._more(v, np.concatenate([v.spot[idx], color.astype(np.float32)], 1))

    def borne_out(self, v, rows):
        """Which of these points of a view its depth camera doesn't speak against. Turning on the spot, two photos are taken from nearly the same place, and
        a detail far behind can seem to hang close before him. Where it measured nothing, a thing up to 3 m away would most likely have been measured."""
        if v.far is None or not len(rows):
            return np.ones(len(rows), bool)
        lens, q = self._lens(v), np.asarray(rows)[:, :3].astype(float)
        p, front = lens.pixels(q)
        z = lens.depth(q)
        x, y = [np.floor(p[:, k] * FAR_N / float(s)) for k, s in ((0, lens.w), (1, lens.h))]
        inside = front & (x >= 0) & (y >= 0) & (x < FAR_N) & (y < FAR_N)
        far = np.where(inside, v.far[np.where(inside, y, 0).astype(int), np.where(inside, x, 0).astype(int)] / 1000.0, 0.0)
        return np.where(inside, np.where(far > 0, np.abs(z - far) < 0.1 + 0.08 * far, z > 3.0), True)

    def _more(self, v, rows):
        """More points of a view: right, forward, up, blue, green, red. Floor is left to the picture of the floor."""
        rows = np.asarray(rows, np.float32).reshape(-1, 6)
        rows = rows[(rows[:, 2] > 0.05) & (rows[:, 2] < 2.6)]
        rows = rows[self.borne_out(v, rows)]
        if len(rows):
            with self.lock:
                both = np.concatenate([v.cloud, rows])
                _, first = np.unique((both[:, :3] / 0.04).round().astype(np.int32), axis=0, return_index=True)
                v.cloud = both[np.sort(first)][-POINTS * 3:]
                self.points_version += 1

    def points(self, pose, spots, img=None, back=False, color=None):
        """Places [(right, forward, up)] measured from a pose of him, by eyes.py or a laser. They go with the newest view of that camera."""
        v = self.last.get(back)
        if v is None or v not in self.views or not len(spots):
            return
        q = np.asarray(spots, float).reshape(-1, 3)
        cam = add(pose, (0, 0, math.pi)) if back else pose
        if back:
            q = q * [-1, -1, 1]
        if color is None:
            rgb = np.full((len(q), 3), 150.0)
            if img is not None:
                img = small(img)
                p, front = Lens(self.mount(back), img.shape[1], img.shape[0]).pixels(q)
                ok = front & (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < img.shape[1]) & (p[:, 1] < img.shape[0])
                at = p[ok].astype(int)
                rgb[ok] = img[at[:, 1], at[:, 0]] if img.ndim == 3 else img[at[:, 1], at[:, 0]][:, None]
        else:
            rgb = np.tile(np.array(color, float), (len(q), 1))
        rel = sub(v.pose, cam)
        self._more(v, np.concatenate([where(rel, q[:, :2]), q[:, 2:3], rgb], 1))

    def _thin(self):
        """Too many: the one that has others closest to it goes."""
        with self.lock:
            old = self.views[:max(2, len(self.views) - 20)]
            p, back = np.array([v.pose for v in old]), np.array([{False: 0, True: 1, UP: 2}[which(v)] for v in old])
            d = np.hypot(p[:, None, 0] - p[None, :, 0], p[:, None, 1] - p[None, :, 1]) + 0.8 * np.abs((p[:, None, 2] - p[None, :, 2] + math.pi) % (2 * math.pi) - math.pi)
            d[back[:, None] != back[None, :]] = 99
            np.fill_diagonal(d, 99)
            d[0] = 99                       # the first one holds the map in place
            gone = self.views[int(np.argmin(d.min(1)))]
            mine = [l for l in self.links if gone.n in (l[0], l[1])]
            self.links = [l for l in self.links if gone.n not in (l[0], l[1])]
            others = sorted(set(n for l in mine for n in l[:2] if n != gone.n))
            by = dict((v.n, v) for v in self.views)
            for a, b in zip(others, others[1:]):            # what hung together through it still does
                self.links.append((a, b, sub(by[a].pose, by[b].pose), np.diag([400.0, 400.0, 2500.0]), "moves"))
            self.views.remove(gone)
            self._canvas = None
            self.version += 1
        for end in (".jpg", ".npz"):
            try:
                os.remove(os.path.join(self.folder, "%d%s" % (gone.n, end)))
            except OSError:
                pass

    def take_out(self, numbers, bridge=False):
        """These views don't belong here. bridge: what hung together through them still does, as it lies now."""
        with self.lock:
            for n in numbers if bridge else ():
                at, mine = dict((v.n, v.pose) for v in self.views), {}
                for l in self.links:
                    if n in l[:2]:              # the surest link to each of the others
                        o, off = l[1] if l[0] == n else l[0], np.linalg.inv(np.asarray(l[3], float) + np.eye(3) * 1e-6)
                        if o in at and o != n and (o not in mine or np.trace(off) < np.trace(mine[o])):
                            mine[o] = np.diag(np.maximum(np.diag(off), 1e-6))
                others = [v.n for v in self.views if v.n in mine]
                self.links = [l for l in self.links if n not in l[:2]]
                for a, b in zip(others, others[1:]):
                    self.links.append((a, b, sub(at[a], at[b]), np.linalg.inv(mine[a] + mine[b]), "moves"))
            self.views = [v for v in self.views if v.n not in numbers]
            self.links = [l for l in self.links if l[0] not in numbers and l[1] not in numbers]
            self.last = dict((k, v) for k, v in self.last.items() if v.n not in numbers)
            self._canvas = None
            self.version += 1
            self.points_version += 1
        for n in numbers:
            for end in (".jpg", ".npz"):
                try:
                    os.remove(os.path.join(self.folder, "%d%s" % (n, end)))
                except OSError:
                    pass

    # ------------------------------------------------------------- the least energy

    def poses(self):
        with self.lock:
            return dict((v.n, v.pose) for v in self.views)

    def solve(self, rounds=8):
        """Move all views but the first so that the links are bent as little as possible. A link that would have to bend a lot counts less."""
        with self.lock:
            here = set(v.n for v in self.views)
            if any(l[0] not in here or l[1] not in here for l in self.links):       # one of these would keep him from fitting anything
                self.links = [l for l in self.links if l[0] in here and l[1] in here]
            views, links = list(self.views), list(self.links)
        held = [i for i, v in enumerate(views) if v.n in self.fixed]
        if len(views) < 2 or not links:
            return
        if len(held) == len(views):
            return self._back(views)
        n, at = len(views), dict((v.n, i) for i, v in enumerate(views))
        x = np.array([self.fixed.get(v.n, v.pose) for v in views], float)
        stay = np.array([3 * i + k for i in held or [0] for k in range(3)])
        ia, ib = np.array([at[l[0]] for l in links]), np.array([at[l[1]] for l in links])
        z, info = np.array([l[2] for l in links]), np.array([l[3] for l in links])
        for _ in range(rounds):
            c, s = np.cos(x[ia, 2]), np.sin(x[ia, 2])
            dx, dy = x[ib, 0] - x[ia, 0], x[ib, 1] - x[ia, 1]
            e = np.stack([dx * c - dy * s - z[:, 0], dx * s + dy * c - z[:, 1], (x[ib, 2] - x[ia, 2] - z[:, 2] + math.pi) % (2 * math.pi) - math.pi], 1)
            cost = np.einsum("ni,nij,nj->n", e, info, e)
            w = np.minimum(1.0, 4.0 / np.maximum(np.sqrt(cost), 1e-9))
            o, l = np.zeros_like(c), np.ones_like(c)
            ja = np.stack([np.stack([-c, s, -dx * s - dy * c], 1), np.stack([-s, -c, dx * c - dy * s], 1), np.stack([o, o, -l], 1)], 1)
            jb = np.stack([np.stack([c, -s, o], 1), np.stack([s, c, o], 1), np.stack([o, o, l], 1)], 1)
            h, g = np.zeros((3 * n, 3 * n)), np.zeros(3 * n)
            m = info * w[:, None, None]
            for p, jp in ((ia, ja), (ib, jb)):
                part = np.einsum("nki,nkl,nl->ni", jp, m, e)
                np.add.at(g, (3 * p[:, None] + np.arange(3)), part)
                for q, jq in ((ia, ja), (ib, jb)):
                    np.add.at(h, (3 * p[:, None, None] + np.arange(3)[None, :, None], 3 * q[:, None, None] + np.arange(3)[None, None, :]), np.einsum("nki,nkl,nlj->nij", jp, m, jq))
            h[stay] = 0
            h[:, stay] = 0
            h[range(3 * n), range(3 * n)] += 1e-6
            h[stay, stay] = 1
            g[stay] = 0
            step = np.linalg.solve(h, -g).reshape(n, 3)
            x += np.clip(step, -1.0, 1.0)
            if np.abs(step).max() < 1e-4:
                break
        moved = False
        with self.lock:
            for v, p in zip(views, x):
                new = (float(p[0]), float(p[1]), turned(float(p[2])))
                v.pose = new
                old = self._drawn.get(v.n)
                moved = moved or old is not None and (math.hypot(old[0] - new[0], old[1] - new[1]) > 0.02 or abs(turned(old[2] - new[2])) > 0.012)
            real = np.array([l[4] != "moves" for l in links])
            self.misfit = float(np.sqrt((e[real, :2] ** 2).sum(1).mean())) if real.any() else None
            if moved:
                self._canvas = None         # drawn anew, with everything in its new place
                self.version += 1
                self.points_version += 1

    def _back(self, views):
        """All of them are held: whatever moved one puts it back."""
        with self.lock:
            off = [v for v in views if v.pose != self.fixed[v.n]]
            for v in off:
                v.pose = self.fixed[v.n]
            if off:
                self._canvas = None
                self.version += 1
                self.points_version += 1

    # ------------------------------------------------------------- the camera itself

    @staticmethod
    def _tilt_from(sets, mount, w, h, full=False, known=False):
        """(tilt, how many pixels the better half is off) for pairs of pictures: [(places in one, places in the other, turn between them)].
        full: and the turns, put right. Things are taken to be a few metres away then unless the pictures say otherwise. known: the turns are right already."""
        f, ahead = w / 2.0 / math.tan(math.radians(mount["fov"]) / 2), mount["ahead"]
        side = float(mount.get("side") or 0.0)
        yaw = math.radians(mount.get("yaw") or 0.0)
        cy, sy = math.cos(yaw), math.sin(yaw)

        # All pairs at once: one call for each of them took the TX1 ten minutes
        count = np.array([len(q[0]) for q in sets])
        some = [slice(None) if n <= 120 else np.linspace(0, n - 1, 120).astype(int) for n in count]
        a, b = [np.concatenate([np.asarray(q[i], float)[k] for q, k in zip(sets, some)]) for i in (0, 1)]
        count = np.minimum(count, 120)
        first = np.concatenate([[0], np.cumsum(count)[:-1]])
        of = np.repeat(np.arange(len(sets)), count)
        ax, ay = (a[:, 0] - w / 2.0) / f, (a[:, 1] - h / 2.0) / f

        def off(tilt, lean, turn):
            """What remains between the places in the second pictures and those that the first ones let him expect. turn: of each pair."""
            cl, sl, ct, st = math.cos(lean), math.sin(lean), math.cos(tilt), math.sin(tilt)
            c, s = np.cos(turn)[of], np.sin(turn)[of]
            x, y = ax * cl - ay * sl, ax * sl + ay * cl
            r = ct - y * st
            rx, ry, rz = x * cy + r * sy, r * cy - x * sy, -st - y * ct
            size = np.sqrt(rx * rx + ry * ry + rz * rz)
            rx, ry, rz = rx / size, ry / size, rz / size

            def place(rx, ry):
                q, r = rx * c - ry * s, rx * s + ry * c                     # as he sees it after the turn
                q, r = q * cy - r * sy, q * sy + r * cy
                z = r * ct - rz * st
                x, y = q / z, (-r * st - rz * ct) / z
                return (x * cl + y * sl) * f + w / 2.0, (-x * sl + y * cl) * f + h / 2.0
            fx, fy = place(rx, ry)
            # The camera swings around his axle: how far that moves something, for each 1 / distance
            bx, by = place(rx - 0.05 * (ahead * s + side * (c - 1)), ry - 0.05 * (ahead * (c - 1) - side * s))
            bx, by, ex, ey = (bx - fx) / 0.05, (by - fy) / 0.05, b[:, 0] - fx, b[:, 1] - fy
            near = np.clip((bx * ex + by * ey + (4.0 if full else 0.0)) / np.maximum(bx * bx + by * by + (10.0 if full else 0.0), 1e-6), 0, 2.5)
            return np.stack([ex - near * bx, ey - near * by], 1)

        def middle(n):
            order = np.lexsort((n, of))
            return (n[order[first + (count - 1) // 2]] + n[order[first + count // 2]]) / 2.0
        best, n_ = None, len(sets)
        for begin in (0.0, 0.35, -0.2):
            p = np.array([begin, 0.0] + [t for _, _, t in sets])
            for r in range(14):
                cap = 12.0 if r < 4 else 5.0 if r < 8 else 2.5
                e = off(p[0], p[1], p[2:])
                n = np.hypot(e[:, 0], e[:, 1])
                cost = np.add.reduceat(np.minimum(n, 6.0), first) / count if known else middle(n)
                m = 1.0 / (1.0 + (n / (cap / 2)) ** 2) ** 2
                j = [(off(p[0] + 1e-4, p[1], p[2:]) - e) / 1e-4, (off(p[0], p[1] + 1e-4, p[2:]) - e) / 1e-4]
                if not known:
                    j.append((off(p[0], p[1], p[2:] + 1e-4) - e) / 1e-4)
                sums = lambda u, v: np.add.reduceat(m * (u * v).sum(1), first)
                if known:
                    hh = np.array([[sums(u, v).sum() for v in j] for u in j]) + np.eye(2) * 1e-3
                    step = np.concatenate([np.linalg.solve(hh, -np.array([sums(u, e).sum() for u in j])), np.zeros(n_)])
                else:
                    hh, g, t = np.eye(len(p)) * 1e-3, np.zeros(len(p)), np.arange(n_) + 2
                    for u in (0, 1):
                        for v in (0, 1):
                            hh[u, v] += sums(j[u], j[v]).sum()
                        hh[u, 2:] = hh[2:, u] = sums(j[u], j[2])
                        g[u] = -sums(j[u], e).sum()
                    hh[t, t] += sums(j[2], j[2])
                    g[2:] = -sums(j[2], e)
                    step = np.linalg.solve(hh, g)
                step = np.clip(step, -0.2, 0.2)
                p = p + step
                if abs(p[0]) > 1.0 or abs(p[1]) > 0.4 or not np.isfinite(p).all():
                    break
            else:
                c = float(np.mean(np.minimum(cost, 6.0)) if known else np.median(cost))
                if best is None or c < best[1]:
                    best = (math.degrees(p[0]), c) + ((p[2:].tolist(),) if full else ())
        return best

    def misfits(self, mount, pairs):
        """The energy of pairs of pictures if the camera sat like this: how badly the details of both fit together at best."""
        all_ = []
        for a, b, w, h, guess in pairs:
            lens = Lens(mount, w, h)
            spots, rays = lens.floor(a), lens.rays(a)
            some = ~np.isnan(spots[:, 0])
            see = (np.where(some[:, None], spots, 0.0), some, np.zeros(len(a), bool), lens.eye(), rays / np.hypot(rays[:, 0], rays[:, 1])[:, None], b, lens)
            got = self._settle(see, [guess] + (self._three(spots[some].astype(float), b[some], lens) if some.sum() >= 8 else []), 5)
            # Some of the details only look alike. The better part of them decides, and no pair alone.
            all_.append(9.0 if got is None else float(np.sort(np.minimum(got[2], 9.0))[:int(0.6 * len(a))].mean()))
        return (float(np.median(all_)) + float(np.mean(all_))) / 2 if all_ else 0.0

    def calibrate(self, back=False, stop=lambda: False):
        """Which tilt and angle of view fit best to all that he saw. {"tilt", "fov", "before", "after"} or None if that is not clear.
        Half of the pairs are used to find it. The other half, which had no say in it, must fit better with it too."""
        with self.lock:
            by = dict((v.n, v) for v in self.views if v.cam is None and v.back == back)
            todo = dict(((l[0], l[1]), l[2]) for l in self.links if l[0] in by and l[1] in by and math.hypot(l[2][0], l[2][1]) + 0.5 * abs(l[2][2]) > 0.15)
        pairs = []
        for (a, b), p in list(todo.items())[-60:]:
            got = self._exact(by[a], by[b])
            if len(got[0]) >= 60:
                pairs.append(got[:2] + (by[a].size[1], by[a].size[0], p))
            if stop():
                return None
        if len(pairs) < 10:
            return None
        learn, test = pairs[::2][:10], pairs[1::2][:10]
        now = dict(self.mount(back))
        cost = lambda t, f, on: self.misfits(dict(now, tilt=t, fov=f), on)
        t, f = now["tilt"], now["fov"]
        # First all around, because there are side valleys, then downhill from the best.
        best = (cost(t, f, learn), t, f)
        for dt in (-6, -4, -2, 0, 2, 4, 6):
            for df in (-9, -6, -3, 0, 3, 6, 9):
                if stop():
                    return None
                best = min(best, (cost(t + dt, f + df, learn[:6]) if dt or df else 99.0, t + dt, f + df))
        best = (cost(best[1], best[2], learn),) + best[1:]
        for size in (1.0, 0.5, 0.25):
            for _ in range(5):
                if stop():
                    return None
                got = min((cost(best[1] + a * size, best[2] + b * size, learn), best[1] + a * size, best[2] + b * size) for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (1, -1), (-1, 1)))
                if got[0] >= best[0]:
                    break
                best = got
        t, f = best[1:]
        if abs(t - now["tilt"]) + abs(f - now["fov"]) < 1.5 or not 20 < f < 150:
            return None
        a, b = cost(now["tilt"], now["fov"], test), cost(t, f, test)
        self.tried = (t, f, a, b)
        if b > 0.8 * a or b > 1.4:          # better, but not good: it is something else
            return None
        return {"tilt": round(t, 2), "fov": round(f, 2), "before": round(a, 3), "after": round(b, 3)}

    def _exact(self, a, b, m=None):
        """Details that two views share, to a part of a pixel: (places in a, places in b, the pairs)."""
        m = same(a.what, b.what, 0.75) if m is None else m
        pa, pb = a.at[m[:, 0]].astype(np.float32), b.at[m[:, 1]].astype(np.float32)
        if len(m) < 10:
            return pa[:0].astype(float), pb[:0].astype(float), m[:0]
        ga, gb = [cv2.cvtColor(self._picture(v), cv2.COLOR_BGR2GRAY) for v in (a, b)]
        q, ok, off = cv2.calcOpticalFlowPyrLK(ga, gb, pa.reshape(-1, 1, 2), pb.reshape(-1, 1, 2).copy(), winSize=(13, 13), maxLevel=0,
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        q = q.reshape(-1, 2)
        ok = (ok.ravel() > 0) & (np.hypot(q[:, 0] - pb[:, 0], q[:, 1] - pb[:, 1]) < 4) & (off.ravel() < 14)
        return pa[ok].astype(float), q[ok].astype(float), m[ok]

    def refit(self, stop=lambda: False, among=None):
        """The camera is known better now: measure all links again, and draw everything anew. That takes a while. If stop() says so, or
        another map was opened or this one emptied meanwhile, nothing is changed: then False. among: numbers of views; only their links."""
        with self.lock:
            views, key = [v for v in self.views if among is None or v.n in among], self.key
            by = dict((v.n, v) for v in views)
            links = [l for l in self.links if l[0] in by and l[1] in by]
        gone = lambda: stop() or self.key is not key
        out = []
        real = set(l[:2] for l in links if l[4] not in ("moves", "laser", "depth", "weld"))
        for a, b, p, info, how in links:
            if gone():
                return False
            if how in ("laser", "depth", "weld"):       # the cameras have nothing to do with it
                out.append((a, b, p, info, how))
                continue
            if how == "moves" and (a, b) not in real:       # perhaps the pictures tell more now
                got = self.fit(by[a], by[b], p, True)
                if got is not None and math.hypot(got[0][0] - p[0], got[0][1] - p[1]) < 0.4 and abs(turned(got[0][2] - p[2])) < 0.3:
                    out.append((a, b) + got)
            if how == "landmarks" and p[0] == p[1] == 0.0:             # he had only turned
                got = self.spun(by[a], by[b], None, self.told(by[a], by[b]))
                if got is None:
                    continue                    # it was measured with the wrong numbers, and doesn't hold with the right ones
                p, info = (0.0, 0.0, got[0]), np.diag([0.04 ** -2, 0.04 ** -2, got[2] ** -2])
            elif how == "landmarks" and p[0] == ACROSS:
                got = self.across(by[a], by[b])
                if got is None:
                    continue
                p, info, how = got
            elif how != "moves":
                got = self.fit(by[a], by[b], p, True)
                if got is None:
                    continue
                p, info, how = got
            out.append((a, b, p, info, how))
        with self.lock:
            if gone():
                return False
            for v in views:
                if v.cam is None:
                    v.sure[:] = 0
                    self._place_details(v)
                    v.cloud = v.cloud[:0]
            old = set((l[0], l[1]) for l in links)
            self.links = out + [l for l in self.links if (l[0], l[1]) not in old]
            self._canvas = None
        self.solve()
        for a, b, p, _, how in out:
            if how == "landmarks":
                self._measure(by[a], by[b], p, same(by[a].what, by[b].what, 0.75))
        for v in views:
            self._cloud_of_details(v, None, self._lens(v))
            with self.lock:
                if self.key is not key:
                    return False
                self._write(v.n, self._arrays(v))
        with self.lock:
            self._canvas = None
            self.version += 1
            self.points_version += 1
        self.save()
        return True

    # ------------------------------------------------------------- views from elsewhere

    def join(self, views, links):
        """Add views that another robot, or he on another day, has made of the same place. Their poses and links must already be given
        in the frame of this map. How many were new."""
        with self.lock:
            here = set(v.n for v in self.views)
            new = [v for v in views if v.n not in here]
            self.views += new
            here |= set(v.n for v in new)
            known = set((l[0], l[1], l[4]) for l in self.links)
            self.links += [l for l in links if l[0] in here and l[1] in here and (l[0], l[1], l[4]) not in known]
            self._canvas = None
            self.version += 1
            self.points_version += 1
        for v in new:
            for a in [a for a in self.near_views(v.pose, 1.5, 0.8) if a is not v and (a not in new)][:2]:
                got = self.by_landmarks(a, v, sub(a.pose, v.pose))
                if got:
                    self.links.append((a.n, v.n, got[0], self._sober(got[1], 0.03, 0.01), "landmarks"))
        if new:
            self.solve()
            while len(self.views) > MOST:
                self._thin()
        return len(new)

    # ------------------------------------------------------------- the picture of it

    def _paint(self, v):
        """Lay the floor of a view on the canvas. Where several saw the same spot, the one who was closest is shown."""
        if v.n in self.unplaced():
            return
        with self.lock:
            canvas = self._canvas
        if canvas is None:
            return
        lens = self._lens(v)
        stands = self._stands(v)
        if stands is None and v.deep is not None:
            stands = np.ones((relief.KEPT, relief.KEPT), bool)          # he could not make out what is floor in it
        elif stands is not None and v.n in self.wrong:
            stands = stands | (cv2.resize(self.wrong[v.n].astype(np.uint8), (relief.KEPT, relief.KEPT), interpolation=cv2.INTER_NEAREST) > 0)
        img, good = flat(self._picture(v), lens, v.hidden, v.stuck, stands) if v.jpeg else unpack_floor(v.ground)
        if v.jpeg:
            tone = self.tones.get(v.n)
            if tone:
                img = np.clip(img * np.array(tone, np.float32), 0, 255).astype(np.uint8)
            if stands is None:                  # nobody knows yet what of it is floor: only what is right before him, and anything else is better
                good = np.where(_flat_at(lens)["far"] < EARLY_M, good * 0.1, 0).astype(np.float32)
        good = good * _inside(good)
        with self.lock:
            if v.jpeg and v.deep is None:
                self._early += 1
            firm = any(l[4] != "moves" and v.n in l[:2] for l in self.links)
        if not firm:
            good = good * 0.3                   # only his wheels say where this was
        x0, y0, cell, pic, best = canvas
        far = where(v.pose, np.array([[-SIDE, 0], [SIDE, 0], [-SIDE, FAR], [SIDE, FAR]], float))
        lo, hi = ((far.min(0) - (x0, y0)) / cell).astype(int) - 1, ((far.max(0) - (x0, y0)) / cell).astype(int) + 2
        if (lo < 0).any() or hi[0] > pic.shape[1] or hi[1] > pic.shape[0]:
            with self.lock:
                self._canvas = None         # it has become too small
                self.version += 1
            return
        # from a point of the flat floor to one of the canvas
        c, s, k = math.cos(v.pose[2]), math.sin(v.pose[2]), CELL / cell
        shift = where(v.pose, np.array([[0.5 * CELL - SIDE, 0.5 * CELL]]))[0]
        m = np.array([[c * k, s * k, (shift[0] - x0) / cell - 0.5 - lo[0]], [-s * k, c * k, (shift[1] - y0) / cell - 0.5 - lo[1]]])
        size = int(hi[0] - lo[0]), int(hi[1] - lo[1])
        img = cv2.warpAffine(img, m, size, flags=cv2.INTER_LINEAR)
        good = cv2.warpAffine(good, m, size, flags=cv2.INTER_NEAREST)
        with self.lock:
            part, old = pic[lo[1]:hi[1], lo[0]:hi[0]], best[lo[1]:hi[1], lo[0]:hi[0]]
            # The better one is shown, and where they are about equal one goes over into the other
            k = np.clip(0.5 + 2.5 * (good - old) / np.maximum(good + old, 1e-9), 0, 1)
            k[good <= 0] = 0
            k = k[..., None]
            use = good > 0
            part[use] = np.maximum(part * (1 - k) + img * k, 24)[use]       # darker means: not seen
            np.maximum(old, good, out=old)
            self._drawn[v.n] = v.pose
            self.version += 1

    def picture(self):
        """(version, JPEG of the floor from above, {"x", "y", "w", "l"} of it on the map) or None. Dark is what he has not seen. The first row is the lowest y."""
        with self.lock:
            views, canvas = list(self.views), self._canvas
            if not views:
                return None
            if self._jpeg[0] == self.version and canvas is not None:
                return self._jpeg
        if canvas is None:
            p = np.array([v.pose[:2] for v in views])
            lo, hi = p.min(0) - FAR - 2.5, p.max(0) + FAR + 2.5
            cell = max(CELL, float((hi - lo).max()) / 2000)
            w, l = [int(math.ceil(a / cell)) for a in hi - lo]
            with self.lock:
                self._canvas, self._drawn = (float(lo[0]), float(lo[1]), cell, np.zeros((l, w, 3), np.uint8), np.zeros((l, w), np.float32)), {}
                self._early = 0
            for v in views:
                self._paint(v)
        with self.lock:
            if self._canvas is None:
                return None
            x0, y0, cell, pic, best = self._canvas
            rows, cols = np.nonzero(best.max(1))[0], np.nonzero(best.max(0))[0]
            if not len(rows):
                return None
            a, b, c, d = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            part, some, version = pic[a:b, c:d].copy(), best[a:b, c:d] > 0, self.version
        # Narrow rays of floor were seen through gaps between things, or are the foot of a wall
        n = max(3, int(0.28 / cell))
        part[cv2.morphologyEx(np.pad(some.astype(np.uint8), n, "constant"), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (n, n)))[n:-n, n:-n] == 0] = 0
        data = cv2.imencode(".jpg", part, [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
        self._jpeg = (version, data, dict((k, round(float(n), 3)) for k, n in (("x", x0 + c * cell), ("y", y0 + a * cell), ("w", (d - c) * cell), ("l", (b - a) * cell))))
        return self._jpeg

    def drawn(self):
        """What picture() gave last for this map, or None: at once, for whoever can't wait until it is drawn anew. With 500 photos that takes a TX1 a minute."""
        return self._jpeg if self._jpeg[1] is not None else None

    def keep_floor(self):
        """Beside the photos, so that it is there right after a restart."""
        got, key = self.drawn(), self.key
        if got is None or not os.path.isdir(self.folder):
            return
        path = os.path.join(self.folder, "floor.npz")
        with open(path + ".tmp", "wb") as f:
            np.savez(f, jpeg=np.frombuffer(got[1], np.uint8), at=np.array([got[2][k] for k in "xywl"], float))
        if self.key is key:
            os.replace(path + ".tmp", path)

    def _last_floor(self):
        try:
            with np.load(os.path.join(self.folder, "floor.npz"), allow_pickle=False) as z:
                self._jpeg = (-1, z["jpeg"].tobytes(), dict(zip("xywl", z["at"].tolist())))
        except (OSError, IOError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            pass

    def cloud(self):
        """(version, [x, y, z in cm, color, ...]) of all measured points."""
        unplaced = self.unplaced()
        with self.lock:
            if self._dots[0] == self.points_version:
                return self._dots
            version, views = self.points_version, [(v.pose, v.cloud) for v in self.views if len(v.cloud) and v.n not in unplaced]
            walls = self._walls
        out = []
        if views:
            all_ = np.concatenate([np.concatenate([where(p, c[:, :2].astype(float)), c[:, 2:]], 1) for p, c in views])
            box = (all_[:, :3] / 0.05).round().astype(np.int64)
            box -= box.min(0)
            size = box.max(0) + 3
            line = lambda b: (b[:, 0] * size[1] + b[:, 1]) * size[2] + b[:, 2]
            keys, first, many = np.unique(line(box), return_index=True, return_counts=True)
            # A single point with nothing next to it is a mistake more often than not.
            coarse = np.unique(line(box // 4), return_inverse=True, return_counts=True)
            good = coarse[2][coarse[1].ravel()][first] >= 3
            pick = first[good]
            if len(pick) > SHOW:
                pick = pick[np.linspace(0, len(pick) - 1, SHOW).astype(int)]
            q = all_[pick]
            color = q[:, 5].astype(int) * 65536 + q[:, 4].astype(int) * 256 + q[:, 3].astype(int)
            out = np.concatenate([(q[:, :3] * 100).round().astype(int), color[:, None]], 1).ravel().tolist()
        if len(walls):
            w = walls if len(walls) <= SHOW else walls[np.linspace(0, len(walls) - 1, SHOW).astype(int)]
            out = out + np.concatenate([(w * 100).round().astype(int), np.full((len(w), 1), 230 * 65536 + 60 * 256 + 60)], 1).ravel().tolist()
        self._dots = (version, out)
        return self._dots
