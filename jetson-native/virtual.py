#!/usr/bin/env python3
"""A made-up Twisty in a made-up room, for the simulator. His own software runs on it and can't tell the difference.

sim_mode.py starts this as a program of its own: agent_server.py and all that belongs to it, with a folder of its own for maps and chats, but
with these in place of what he is made of:
  Mega      the wheelbase with its brake, the arms and the motion sensor     Eye     his cameras: pictures of the room, drawn with OpenCV
  Laser     the laser scanner, byte by byte as the real one talks            see     what the object detector finds
World is where he really is. His software never gets to know that, it has to find out as in real life.

Nothing here can reach the real robot: start() closes the way to every serial port before anything else runs. It trains nothing and asks no API.
Python 3.6 compatible. Test: test_virtual.py
"""
import json
import math
import os
import sys
import threading
import time

import planner
import simulator

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

W, H = 640, 480
CEILING = 2.4
PX = 160.0                      # pixels to a metre of wall or floor
HOLD_S = 0.4                    # the Mega lets go of the stick when nothing comes for so long
SAVE_S = 2.0
KNOWN_AS = {"table": "dining table", "plant": "potted plant", "television": "tv"}      # what the object detector calls it
COLORS = [(60, 60, 190), (190, 130, 50), (60, 150, 70), (50, 160, 200), (150, 80, 150), (120, 120, 120), (90, 110, 160)]


class World(object):
    """Where he really is, and what stands there. x is right, y ahead of the start, a heading grows to the right."""

    def __init__(self, folder, clock=time.monotonic):
        self.path = os.path.join(folder, "world.json")
        self.lock, self._clock = threading.RLock(), clock
        try:
            with open(self.path, encoding="utf-8") as f:
                got = json.load(f)
        except (OSError, IOError, ValueError):
            got = {}
        self.things_there, at = got.get("things"), got.get("at")        # None: the made-up room
        self.body = simulator.Simulator(clock)
        self.body._save = lambda: None                                  # how he really is built. What he believes is in simulator.py's own
        self.body.known = lambda which=None: (self.things_there, tuple(at or got.get("begin") or (0.0, 0.0, 0.0)))
        if self.things_there is not None:
            xs = [t["x"] for t in self.things_there] or [0.0]
            ys = [t["y"] for t in self.things_there] or [0.0]
            self.room = min(xs) - 1.5, max(xs) + 1.5, min(ys) - 1.5, max(ys) + 1.5       # and a wall around it, for there must be something to see
            self.body.world = "known"
        else:
            self.body._set.update((k, v) for k, v in (got.get("size") or {}).items() if k in ("room_w", "room_l"))
            self.room = 0.0, self.body.size("room_w"), 0.0, self.body.size("room_l")
        self.body._reset()
        if at and self.things_there is None and not self.body._hits(*at):
            self.body.x, self.body.y, self.body.heading = at
        self.begin = (self.body.size("room_w") * 0.45, self.body.size("room_l") * 0.35, 0.0) if self.things_there is None else tuple(got.get("begin") or (0.0, 0.0, 0.0))
        self._saved = 0.0

    def pose(self):
        with self.lock:
            self.body._advance()
            return self.body.x, self.body.y, self.body.heading

    def push(self, forward, turn, left, right, dial):
        """What reaches the motors now, each -1..1."""
        with self.lock:
            b = self.body
            b._advance()
            b._hold = {"forward": forward, "turn": turn, "left": left, "right": right, "dial": dial} if forward or turn or left or right else None
            b._hold_left = HOLD_S

    def reset(self):
        with self.lock:
            self.body._halt()
            self.body.x, self.body.y, self.body.heading = self.begin
            self.body.v = self.body.w = 0.0
        self.save(True)

    def resize(self, w, l):
        """The made-up room, in feet. Returns None or why not."""
        if self.things_there is not None:
            return "Only the made-up room can be changed."
        with self.lock:
            why = self.body._measure({"room_w": w, "room_l": l})
            if why:
                return why
            self.room = 0.0, self.body.size("room_w"), 0.0, self.body.size("room_l")
            self.begin = self.room[1] * 0.45, self.room[3] * 0.35, 0.0
        self.reset()
        return None

    def save(self, now=False):
        if not now and self._clock() - self._saved < SAVE_S:
            return
        self._saved = self._clock()
        with self.lock:
            out = {"things": self.things_there, "begin": self.begin, "at": [self.body.x, self.body.y, self.body.heading], "size": dict((k, v) for k, v in self.body._set.items() if k.startswith("room_"))}
        try:
            with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(out, f)
            os.replace(self.path + ".tmp", self.path)
        except (OSError, IOError) as e:
            print("[virtual] not saved: %s" % e)

    def things(self):
        return self.body.things()

    # ------------------------------------------------------------- how far it is to the next thing

    def cast(self, eye, rays):
        """How far each ray (unit vectors, rows) goes from there until it meets something, in metres."""
        x0, x1, y0, y1 = self.room
        with np.errstate(divide="ignore", invalid="ignore"):
            far = np.full(len(rays), np.inf)
            for k, lo, hi in ((0, x0, x1), (1, y0, y1), (2, 0.0, CEILING)):
                d = rays[:, k]
                far = np.minimum(far, np.where(d > 1e-9, (hi - eye[k]) / d, np.where(d < -1e-9, (lo - eye[k]) / d, np.inf)))
            for t in self.things():
                c, s = math.cos(t.get("turn", 0.0)), math.sin(t.get("turn", 0.0))
                ex, ey = eye[0] - t["x"], eye[1] - t["y"]
                o = (ex * c - ey * s, ex * s + ey * c, eye[2] - t.get("z", 0.0) - t["h"] / 2.0)
                d = np.stack([rays[:, 0] * c - rays[:, 1] * s, rays[:, 0] * s + rays[:, 1] * c, rays[:, 2]], 1)
                near, out = np.full(len(rays), -np.inf), np.full(len(rays), np.inf)
                for k, half in enumerate((t["w"] / 2.0, t["l"] / 2.0, t["h"] / 2.0)):
                    a, b = (-half - o[k]) / d[:, k], (half - o[k]) / d[:, k]
                    a, b = np.where(np.isnan(a), -np.inf, a), np.where(np.isnan(b), np.inf, b)
                    near, out = np.maximum(near, np.minimum(a, b)), np.minimum(out, np.maximum(a, b))
                far = np.where((near <= out) & (near > 1e-6), np.minimum(far, near), far)
        return far


# ----------------------------------------------------------------- pictures

def _paper(w, h, color, seed, busy=1.0):
    """What a surface looks like: a color with grain and marks, for a bare one gives him nothing to go by. The same for the same seed."""
    rnd = np.random.RandomState(seed)
    w, h = max(8, int(round(w * PX))), max(8, int(round(h * PX)))
    img = np.empty((h, w, 3), np.uint8)
    img[:] = color
    for size, how in ((4, 14), (24, 16)):
        grain = rnd.randint(-how, how + 1, (h // size + 2, w // size + 2, 1)).astype(np.float32)
        img = np.clip(img + cv2.resize(grain, (w, h), interpolation=cv2.INTER_LINEAR)[..., None], 0, 255).astype(np.uint8)
    for _ in range(int(busy * w * h / PX ** 2 * 9)):
        x, y, a, b = rnd.randint(0, w), rnd.randint(0, h), rnd.randint(3, 22), rnd.randint(3, 22)
        shade = tuple(int(v) for v in np.clip(np.array(color) + rnd.randint(-75, 75, 3), 0, 255))
        if rnd.rand() < 0.5:
            cv2.rectangle(img, (x, y), (x + a, y + b), shade, -1)
        else:
            cv2.ellipse(img, (x, y), (a, b), rnd.randint(0, 180), 0, 360, shade, -1)
    return img


def _concrete(w, h, color, seed):
    """Bare concrete: clouds, small spots and a few cracks. floor_cam.py knows floor from things by photos of a real one, and takes a floor full of
    patches in strong colors, like _paper(), for things everywhere. Then he wouldn't go anywhere."""
    rnd = np.random.RandomState(seed)
    w, h = max(8, int(round(w * PX))), max(8, int(round(h * PX)))
    light = np.zeros((h, w), np.float32)
    for size, how in ((3, 5.0), (12, 6.0), (60, 9.0), (250, 12.0)):
        grain = rnd.uniform(-how, how, (h // size + 3, w // size + 3)).astype(np.float32)
        light += cv2.resize(grain, ((w // size + 3) * size, (h // size + 3) * size), interpolation=cv2.INTER_CUBIC)[:h, :w]
    for _ in range(int(w * h / PX ** 2 * 14)):              # stains, and what sticks to it
        x, y, a = rnd.randint(0, w), rnd.randint(0, h), rnd.randint(1, 5)
        cv2.ellipse(light, (x, y), (a, rnd.randint(1, 5)), rnd.randint(0, 180), 0, 360, float(rnd.uniform(-34, 18)), -1)
    for _ in range(int(w * h / PX ** 2 / 6)):
        p = np.array([rnd.uniform(0, w), rnd.uniform(0, h)])
        way, line = rnd.uniform(0, 6.3), []
        for _ in range(12):
            line.append(p.astype(int))
            way += rnd.normal(0, 0.4)
            p = p + 18 * np.array([math.cos(way), math.sin(way)])
        cv2.polylines(light, [np.array(line)], False, -28.0, 1)
    return np.clip(np.array(color, np.float32) + light[..., None], 0, 255).astype(np.uint8)


def _wall(w, seed):
    """A wall with pictures and a door on it."""
    img, rnd = _paper(w, CEILING, [(196, 206, 212), (205, 200, 188), (190, 208, 196), (200, 196, 210)][seed % 4], 100 + seed, 0.15), np.random.RandomState(50 + seed)
    high, wide = img.shape[:2]
    at = int(wide * (0.2 + 0.15 * (seed % 3)))
    cv2.rectangle(img, (at, high - int(2.0 * PX)), (at + int(0.85 * PX), high), COLORS[seed % len(COLORS)], -1)
    cv2.rectangle(img, (at, high - int(2.0 * PX)), (at + int(0.85 * PX), high), (60, 60, 60), 4)
    cv2.circle(img, (at + int(0.75 * PX), high - int(1.0 * PX)), 7, (40, 200, 220), -1)
    x = at + int(1.1 * PX)
    for n in range(8):
        a, b = int(rnd.uniform(0.3, 0.7) * PX), int(rnd.uniform(0.3, 0.6) * PX)
        left = (x + int(rnd.uniform(0.1, 0.4) * PX)) % max(1, wide - a)
        x = left + a
        if left < at + PX and x > at:
            x = at + int(PX)
            continue
        top = high - int(rnd.uniform(0.9, 1.7) * PX) - b // 2
        img[top:top + b, left:left + a] = _paper(a / PX, b / PX, COLORS[(seed + n) % len(COLORS)], seed * 10 + n, 6.0)[:b, :a]
        cv2.rectangle(img, (left, top), (left + a, top + b), (30, 30, 40), 3)
    return img


class Side(object):
    """A flat piece of the world: a corner, the ways along its two edges, and what is painted on it."""

    def __init__(self, corner, right, down, paper):
        self.o, self.e1, self.e2 = [np.array(v, float) for v in (corner, right, down)]
        self.normal = np.cross(self.e2, self.e1)            # toward the one who looks at the painted side
        self.papers = [paper]                               # and smaller ones, for a picture shrunk at once flickers
        while min(paper.shape[:2]) > 24 and len(self.papers) < 4:
            paper = cv2.resize(paper, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)
            self.papers.append(paper)


class Scene(object):
    def __init__(self, world):
        self.world, self._sig, self.inside, self.boxes = world, None, [], []
        self._lock = threading.Lock()
        self.last = {}              # camera: a small copy of its newest picture
        self._noise = np.random.RandomState(3).randint(0, 7, (H + 64, W + 64, 3)).astype(np.uint8)
        self._n = 0

    def _make(self):
        x0, x1, y0, y1 = self.world.room
        w, l, up = x1 - x0, y1 - y0, CEILING
        self.inside = [Side((x0, y1, 0), (w, 0, 0), (0, -l, 0), _concrete(w, l, (142, 150, 154), 1)),
                       Side((x0, y0, up), (w, 0, 0), (0, l, 0), _paper(w, l, (215, 215, 215), 2, 0.1)),
                       Side((x0, y1, up), (w, 0, 0), (0, 0, -up), _wall(w, 0)), Side((x1, y1, up), (0, -l, 0), (0, 0, -up), _wall(l, 1)),
                       Side((x1, y0, up), (-w, 0, 0), (0, 0, -up), _wall(w, 2)), Side((x0, y0, up), (0, l, 0), (0, 0, -up), _wall(l, 3))]
        self.boxes = []
        for n, t in enumerate(self.world.things()):
            c, s = math.cos(t.get("turn", 0.0)), math.sin(t.get("turn", 0.0))
            r, f = np.array((c, -s, 0.0)), np.array((s, c, 0.0))
            z, u = t.get("z", 0.0), np.array((0.0, 0.0, t["h"]))
            mid, a, b = np.array((t["x"], t["y"], z)), r * t["w"], f * t["l"]
            color = (205, 205, 200) if t["name"] == "the wall" else COLORS[n % len(COLORS)]
            def paper(wide, high, k):
                return _paper(wide, high, color, 1000 + n * 10 + k, 2.0)
            top = mid + u
            self.boxes.append((mid + u / 2.0, [
                Side(top - a / 2 - b / 2, a, -u, paper(t["w"], t["h"], 0)), Side(top + a / 2 + b / 2, -a, -u, paper(t["w"], t["h"], 1)),
                Side(top + a / 2 - b / 2, b, -u, paper(t["l"], t["h"], 2)), Side(top - a / 2 + b / 2, -b, -u, paper(t["l"], t["h"], 3)),
                Side(top - a / 2 + b / 2, a, -b, paper(t["w"], t["l"], 4)), Side(mid - a / 2 - b / 2, a, b, paper(t["w"], t["l"], 5))]))

    @staticmethod
    def look(mount, pose):
        """(where that camera is, its right, down and ahead as rows, how long its lens is), see stitch.Lens."""
        h = pose[2] + (math.pi if mount["back"] else 0.0)
        c, s = math.cos(h), math.sin(h)
        eye = np.array((pose[0] + mount["side"] * c + mount["ahead"] * s, pose[1] - mount["side"] * s + mount["ahead"] * c, mount["camera"]))
        yaw, t, lean = h + math.radians(mount["yaw"]), math.radians(mount["tilt"]), math.radians(mount["lean"])
        c, s, ct, st = math.cos(yaw), math.sin(yaw), math.cos(t), math.sin(t)
        r, d, f = np.array((c, -s, 0.0)), np.array((-st * s, -st * c, -ct)), np.array((ct * s, ct * c, -st))
        cl, sl = math.cos(lean), math.sin(lean)
        return eye, np.stack([cl * r + sl * d, -sl * r + cl * d, f]), W / 2.0 / math.tan(math.radians(mount["fov"]) / 2)

    def _put(self, img, side, eye, turn, f):
        if np.dot(side.normal, eye - side.o) <= 1e-6:
            return                                          # from behind
        o, e1, e2 = turn.dot(side.o - eye), turn.dot(side.e1), turn.dot(side.e2)
        pts, out = [o, o + e1, o + e1 + e2, o + e2], []
        for a, b in zip(pts, pts[1:] + pts[:1]):            # what is behind the camera is cut off
            if a[2] > 0.02:
                out.append(a)
            if (a[2] > 0.02) != (b[2] > 0.02):
                out.append(a + (b - a) * (0.02 - a[2]) / (b[2] - a[2]))
        if len(out) < 3:
            return
        p = np.array([(v[0] / v[2] * f + W / 2.0, v[1] / v[2] * f + H / 2.0) for v in out])
        lo, hi = np.maximum(np.floor(p.min(0)), 0).astype(int), np.minimum(np.ceil(p.max(0)) + 1, (W, H)).astype(int)
        if (hi - lo < 1).any():
            return
        near = max(0.3, min(v[2] for v in out))
        paper = side.papers[min(len(side.papers) - 1, max(0, int(math.log(max(1.0, PX * near / f), 2) + 0.3)))]
        k = np.array([[f, 0, W / 2.0 - lo[0]], [0, f, H / 2.0 - lo[1]], [0, 0, 1.0]])
        m = k.dot(np.stack([e1 / paper.shape[1], e2 / paper.shape[0], o], 1))
        size = int(hi[0] - lo[0]), int(hi[1] - lo[1])
        try:
            drawn = cv2.warpPerspective(paper, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        except cv2.error:
            return
        mask = np.zeros((size[1], size[0]), np.uint8)
        cv2.fillConvexPoly(mask, np.round(np.clip(p - lo, -1e6, 1e6)).astype(np.int32), 255)
        cv2.copyTo(drawn, mask, img[lo[1]:hi[1], lo[0]:hi[0]])

    def picture(self, mount, pose, name=None):
        with self._lock:
            sig = json.dumps([self.world.room, self.world.things()], sort_keys=True)
            if sig != self._sig:
                self._make()
                self._sig = sig
            inside, boxes = self.inside, self.boxes
            self._n += 1
            a, b = self._n * 7 % 64, self._n * 13 % 64
        eye, turn, f = self.look(mount, pose)
        img = np.zeros((H, W, 3), np.uint8)
        for s in inside:
            self._put(img, s, eye, turn, f)
        for mid, sides in sorted(boxes, key=lambda x: -float(np.linalg.norm(x[0] - eye))):
            for s in sides:
                self._put(img, s, eye, turn, f)
        cv2.add(img, self._noise[a:a + H, b:b + W], img)
        if name:
            self.last[name] = cv2.resize(img, (32, 24), interpolation=cv2.INTER_AREA).astype(np.int16)
        return img

    def see(self, mount, pose):
        """What an object detector finds: [{"label", "conf", "box": [x, y, w, h] in percent}]."""
        eye, turn, f = self.look(mount, pose)
        found = []
        for t in self.world.things():
            name = t["name"].split(" ", 1)[-1] if t["name"].startswith(("the ", "a ")) else t["name"]
            if name == "wall":
                continue
            c, s = math.cos(t.get("turn", 0.0)), math.sin(t.get("turn", 0.0))
            z = t.get("z", 0.0)
            p = np.array([(t["x"] + a * c + b * s, t["y"] - a * s + b * c, z + u * t["h"]) for a in (-t["w"] / 2, t["w"] / 2) for b in (-t["l"] / 2, t["l"] / 2) for u in (0, 1)])
            q = (p - eye).dot(turn.T)
            q = q[q[:, 2] > 0.1]
            if len(q) < 4:
                continue
            at = q[:, :2] / q[:, 2:] * f + (W / 2.0, H / 2.0)
            lo, hi = np.clip(at.min(0), 0, (W, H)), np.clip(at.max(0), 0, (W, H))
            whole = float(np.prod(at.max(0) - at.min(0)))
            if min(hi - lo) < 12 or np.prod(hi - lo) < 0.25 * whole:
                continue
            # is it hidden? Look at a few places on it
            u, v = np.meshgrid(np.linspace(0.2, 0.8, 4), np.linspace(0.2, 0.8, 4))
            px = lo + np.stack([u.ravel(), v.ravel()], 1) * (hi - lo)
            rays = np.stack([(px[:, 0] - W / 2.0) / f, (px[:, 1] - H / 2.0) / f, np.ones(len(px))], 1).dot(turn)
            rays /= np.linalg.norm(rays, axis=1)[:, None]
            most = float(np.linalg.norm(p - eye, axis=1).max())
            if (self.world.cast(eye, rays) < float(np.linalg.norm(p - eye, axis=1).min()) * 0.8).mean() > 0.5 or most > 9:
                continue
            found.append({"label": KNOWN_AS.get(name, name), "class_id": -1, "conf": 0.9,
                          "box": [round(float(lo[0]) * 100 / W, 1), round(float(lo[1]) * 100 / H, 1), round(float(hi[0] - lo[0]) * 100 / W, 1), round(float(hi[1] - lo[1]) * 100 / H, 1)]})
        return found


class Eye(object):
    """One of his cameras, in place of cv2.VideoCapture."""

    def __init__(self, name, mount, hz):
        self.name, self.mount, self.gap, self._next = name, mount, 1.0 / hz, time.monotonic()

    def grab(self):
        now = time.monotonic()
        if self._next > now:
            time.sleep(self._next - now)
        self._next = max(self._next + self.gap, time.monotonic() - self.gap)
        return True

    def read(self):
        self.grab()
        return True, SCENE.picture(self.mount, WORLD.pose(), self.name)

    def isOpened(self):
        return True

    def release(self):
        pass


# ----------------------------------------------------------------- the laser scanner

class Laser(object):
    """In place of its serial port. Slamtec's protocol, see lidar.py. sits: where it really is on him, as in lidar.py."""
    BEAMS = 400

    def __init__(self, sits):
        self.sits, self.dtr, self._out, self._on, self._due, self._rnd = sits, False, b"", False, 0.0, np.random.RandomState(5)

    def write(self, data):
        code = data[1]
        self._out = self._out[:4096]
        if code == 0x25:
            self._on = False
        elif code == 0x50:
            self._out += b"\xa5\x5a\x14\0\0\0\x04" + bytes([0x28, 29, 1, 5]) + b"\0" * 16
        elif code == 0x52:
            self._out += b"\xa5\x5a\x03\0\0\0\x06\0\0\0"
        elif code == 0xFF:
            self._out += b"\xa5\x5a\x04\0\0\0\xff\x01\0\0\0"
        elif code == 0x20:
            self._out += b"\xa5\x5a\x05\0\0\x40\x81"
            self._on, self._due = True, time.monotonic() + 0.1
        return len(data)

    def reset_input_buffer(self):
        self._out = b""

    def read(self, n=1):
        if not self._out:
            wait = min(0.1, self._due - time.monotonic()) if self._on else 0.1
            time.sleep(max(0.0, wait))
            if self._on and time.monotonic() >= self._due:
                self._due = max(self._due + 0.1, time.monotonic() - 0.1)
                self._out += self.turn()
        out, self._out = self._out[:n], self._out[n:]
        return out

    def turn(self):
        """Once around, as bytes."""
        import lidar
        s, (x, y, h) = self.sits, WORLD.pose()
        right, front = lidar.axes(s)
        angles = np.arange(self.BEAMS) * 360.0 / self.BEAMS
        a = np.radians((-angles if s["flip"] else angles) + s["turn"])
        d = np.sin(a)[:, None] * np.array(right) + np.cos(a)[:, None] * np.array(front)
        c, k = math.cos(h), math.sin(h)
        rays = np.stack([d[:, 0] * c + d[:, 1] * k, -d[:, 0] * k + d[:, 1] * c, d[:, 2]], 1)
        eye = x + s["right"] * c + s["ahead"] * k, y - s["right"] * k + s["ahead"] * c, s["height"]
        far = WORLD.cast(eye, rays)
        far = far * (1 + self._rnd.normal(0, 0.003, len(far))) + self._rnd.normal(0, 0.004, len(far))
        # It sits behind his seat post, which stands in the way ahead
        far[(d[:, 1] > 0.15) & (np.abs(d[:, 0]) < d[:, 1] * 0.6)] = 0.3
        far[(far > lidar.FAR_M) | (self._rnd.rand(len(far)) < 0.01)] = 0.0
        out = bytearray()
        for n, (angle, dist) in enumerate(zip(angles, far)):
            q, m = int(angle * 64), int(max(0.0, dist) * 4000)
            out += bytes([60 << 2 | (2 if n else 1), (q & 127) << 1 | 1, q >> 7, m & 255, m >> 8])
        return bytes(out)

    def close(self):
        self._on = False


# ----------------------------------------------------------------- the wheelbase, the arms and the motion sensor

class Deep(object):
    """In place of depth.Stream. mount: where it really sits. Only the pixels that depth.points() looks at are worked out."""
    known = projector = True

    def __init__(self, mount):
        import depth
        self.mount, self.w, self.h, self.rate, self.lens, self._rnd = mount, 424, 240, 6, depth.usual_lens(424, 240), np.random.RandomState(5)
        # and those for the shape of a photo
        need = np.zeros((self.h, self.w), bool)
        for s in (depth.STEP, depth.fine(self.w)):
            for k in (0, 2):
                need[s // 2::s, s // 2 + k::s] = True
        self.v, self.u = np.nonzero(need)
        self._next = time.monotonic()

    def read(self, use=True, wait=2.0):
        import depth
        time.sleep(max(0.0, self._next - time.monotonic()))
        self._next = time.monotonic() + 0.17
        if not use:
            return None
        fx, fy, cx, cy = self.lens
        cam = np.column_stack([(self.u - cx) / fx, (self.v - cy) / fy, np.ones(len(self.u))])
        size = np.linalg.norm(cam, axis=1)
        x, y, h = WORLD.pose()
        c, s = math.cos(h), math.sin(h)
        turn = np.array(((c, -s, 0.0), (s, c, 0.0), (0.0, 0.0, 1.0)))
        r, f, up = depth.eye(self.mount)
        z = WORLD.cast((x + r * c + f * s, y - r * s + f * c, up), (cam / size[:, None]).dot(depth.axes(self.mount)).dot(turn)) / size
        z += self._rnd.normal(0, 0.002, len(z)) * z * z
        out = np.zeros((self.h, self.w), np.uint16)
        out[self.v, self.u] = np.where((z > 0.28) & (z < 10), z * 1000, 0)
        return out

    def close(self):
        pass


class Mega(object):
    """In place of robot_base.RobotBase. His wheels are weaker than he thinks and pull to one side, his brake takes a moment to open."""

    def __init__(self, device="virtual", baud=0):
        import robot_base
        self.stop_at = robot_base.ARM_STOP
        self.ser, self.error, self.wake, self.pad, self.imu, self.status_time = object(), None, None, None, [], 0.0
        self.auto = self.estop = False
        self.told, self.at, self.down = (0, 0, 0), 0.0, 30
        self.rest, self.pushed = 9.0, 0.0
        self.born = self._then = time.monotonic()
        self._turned, self._sum = WORLD.pose()[2], 0.0
        self._rnd = np.random.RandomState(7)

    def open(self):
        return True

    def close(self):
        self.ser = None
        WORLD.push(0, 0, 0, 0, 0)

    def poll_status(self):
        import gyro
        now, h = time.monotonic(), WORLD.pose()[2]
        if now - self.at > HOLD_S:
            self.told = 0, 0, self.told[2]
        dt, self._then = now - self._then, now
        # 1.2% wrong and off its zero, as the real one
        self._sum += (-math.degrees(h - self._turned) * 1.012 + 1.3 * dt + self._rnd.normal(0, 0.01)) * gyro.DEGREE * 1000
        self._turned = h
        rolls = max(abs(WORLD.body.v), abs(WORLD.body.w)) > 0.01            # rolling wheels shake him
        a = [int(v) for v in self._rnd.normal(0, 160 if rolls else 40, 3)]
        total = (int(self._sum) + 2 ** 31) % 2 ** 32 - 2 ** 31
        self.imu.append((now, {"ok": True, "ms": int(1000 * (now - self.born)) + 1, "cut": 0, "g": [0, 0, total], "a": [a[0], a[1], int(gyro.G) + a[2]]}))
        self.status_time = now
        WORLD.save()
        x, y, dial = self.told
        return {"fw": 16, "arm_down": self.down, "connected": 1, "asleep": 0, "hold": 0, "xbox": 0, "joy": 1, "autonomy": int(self.auto), "estop": int(self.estop),
                "estop_by": "usb" if self.estop else "", "source": "usb" if self.auto else "idle", "dial": dial, "x": x, "y": y, "btns": 0, "lt": 0, "rt": 0,
                "lh": 128, "lv": 128, "rh": 128, "rv": 128, "usb_bad": 0, "up": int(now - self.born), "drops": 0, "drop_idle": 0, "drop_after": 0, "tries": 1, "way": 1,
                "ctl_ok": 1, "ctl_bad": 0, "reply": "00000000000000", "ctl_last": "0000000000000000"}

    def send_arm_down(self, percent):
        self.down = percent
        return True

    def send_drive(self, x, y, dial=0, l_arm=128, r_arm=128, estop=False, enable=False, clear=False, release=False, wake=False):
        now = time.monotonic()
        dt, self.at = min(0.3, now - self.at), now
        still = not (x or y)
        self.estop = estop or self.estop and not (clear and still)
        self.auto = bool(enable and not release and not self.estop)
        if not self.auto:
            x = y = 0
            l_arm = r_arm = self.stop_at
        self.told = x, y, dial
        forward, turn = x / 100.0, y / 100.0
        if abs(x) + abs(y) < 6:
            forward = turn = 0.0
            self.rest, self.pushed = self.rest + dt, 0.0
        else:
            self.pushed += dt / simulator.opens_s(x, y, dial)
            if self.rest < 0.5 or self.pushed > 1.0:
                self.rest = 0.0
            else:
                forward = turn = 0.0
        arms = [(l_arm - self.stop_at) / 127.0, (self.stop_at - r_arm) / 127.0]
        WORLD.push(forward * 0.93, (turn * 0.95 + 0.02 * forward) if forward or turn else 0.0, max(-1.0, min(1.0, arms[0])), max(-1.0, min(1.0, arms[1])), dial)
        return True


WORLD = SCENE = None


def truth():
    """For the page, never for his software: how far what he believes is from what is so. By two moments, for his map has its own middle."""
    import awareness
    m = awareness.MAP
    if m is None:
        return None
    p, now = m.m["pose"], WORLD.pose()
    me = p["x"], p["y"], p["h"]
    key = m.m.get("map"), WORLD.begin
    if truth.key != key:
        truth.key, truth.was = key, (me, now)

    def rel(a, b):
        c, s = math.cos(a[2]), math.sin(a[2])
        x, y = b[0] - a[0], b[1] - a[1]
        return x * c - y * s, x * s + y * c, b[2] - a[2]
    (x0, y0, h0), (x1, y1, h1) = rel(truth.was[0], me), rel(truth.was[1], now)
    return {"off": round(math.hypot(x0 - x1, y0 - y1), 3), "turned_off": round(abs(math.degrees((h0 - h1 + math.pi) % (2 * math.pi) - math.pi)), 1), "bumps": WORLD.body.bumps}


truth.key = truth.was = None


def start(folder):
    """Make the world, and put it in place of the hardware. Before agent_server starts anything."""
    global WORLD, SCENE
    import depth
    import lidar
    import robot_service                        # it knows where robot_base.py is
    import robot_base
    import trt_detector
    import usb_ports
    import vision_detector
    import api_use
    import lora_trainer
    import rebuild
    import relief
    import update
    import voice

    real = os.environ.get("AGENT_SIM_REAL")

    def shut(*args, **how):
        raise IOError("the simulator has no serial ports")
    for module in (robot_base, lidar, sys.modules.get("serial")):
        port = getattr(module, "serial", module)
        if port is not None and hasattr(port, "Serial"):
            port.Serial = shut
    usb_ports.find_mega = lambda connected, wait_s=0: {"ok": True, "text": "Connected."}
    WORLD, sits = World(folder), {}
    SCENE = Scene(WORLD)
    # how he is really built, whatever he comes to believe later
    mounts = {"front": dict(simulator.mount(), bend=0.0), "back": dict(simulator.mount(True), bend=0.0)}
    sits.update(lidar.DEFAULTS)
    try:
        with open(lidar.PATH, encoding="utf-8") as f:
            sits.update((k, v) for k, v in json.load(f).items() if k in sits)
    except (OSError, IOError, ValueError):
        pass
    import sensors
    up = sensors.Sensors().own["up"]
    mounts["up"] = {"camera": up["height"] * simulator.INCH, "tilt": up["tilt"], "fov": up["fov"], "ahead": up["ahead"] * simulator.INCH, "side": up["right"] * simulator.INCH,
                    "yaw": up["yaw"], "lean": up["lean"], "bend": 0.0, "back": False}

    robot_base.serial = robot_base.serial or object()
    robot_base.RobotBase, robot_base.find_mega_port = Mega, lambda: "virtual"
    lidar.serial = lidar.serial or object()
    lidar.find_port = lambda: "virtual"
    real_lidar = lidar.Lidar
    lidar.Lidar = lambda: real_lidar(lambda port: Laser(sits), lambda: "virtual")

    cams = [("front", "Floor camera", 12.0), ("back", "Back camera", 8.0), ("up", "Front camera", 6.0)]
    # The real one's depth camera, on whichever place it has there
    deep, found = None, [c for c in vision_detector.usb_cameras() if c.get("model") in depth.MODELS]
    for where, path, key in (("front", vision_detector.CHOICE_PATH, "id"), ("back", vision_detector.SECOND_PATH, "camera"), ("up", vision_detector.THIRD_PATH, "camera")):
        try:
            with open(os.path.join(real or folder, os.path.basename(path)), encoding="utf-8") as f:
                was = json.load(f).get(key)
        except (OSError, IOError, ValueError):
            continue
        if any(was in (c["id"], c["old"]) for c in found):
            deep = where
    if deep == "up":                        # it sees as wide as the real one
        mounts["up"]["fov"] = sensors.color_fov(mounts["up"]["fov"], "RealSense D435", (480, 640))
    depth.find_camera = lambda: (deep, "RealSense D435", "virtual", False) if deep else None
    depth.Stream = lambda device, usb2=False: Deep(mounts[deep])
    vision_detector.usb_cameras = lambda: [{"id": i, "name": name, "device": n} for n, (i, name, _) in enumerate(cams)]
    vision_detector.has_csi = lambda: False

    def saved(path, what=None):
        if what is None:
            try:
                with open(path, encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, IOError, ValueError):
                return {}
        with open(path, "w", encoding="utf-8") as f:
            json.dump(what, f)
    faces_too = saved(os.path.join(real or folder, "camera3.json")).get("camera", "off") != "off"
    if not faces_too:
        cams.pop()
    saved(vision_detector.CHOICE_PATH, {"id": "front", "name": "Front camera", "csi": False})
    saved(vision_detector.SECOND_PATH, {"camera": "back", "points": "back", "flip": False})
    saved(vision_detector.THIRD_PATH, {"camera": "up" if faces_too else "off", "points": "up", "flip": False})

    def open_camera(label, device=None):
        if device is None:
            return None, None, "The simulator has no built-in camera"
        eye = Eye(cams[device][0], mounts[cams[device][0]], cams[device][2])
        return eye, eye.read()[1], ""
    vision_detector.open_camera = open_camera

    def look(jpeg, *args, **how):
        img = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_COLOR)
        small = cv2.resize(img, (32, 24), interpolation=cv2.INTER_AREA).astype(np.int16)
        which = min(SCENE.last, key=lambda k: np.abs(SCENE.last[k] - small).mean()) if SCENE.last else "front"
        if np.abs(SCENE.last.get(which, small) - small).mean() > 25:        # taken elsewhere, or some time ago
            return {"ok": True, "detections": [], "count": 0}
        found = SCENE.see(mounts[which], WORLD.pose())
        return {"ok": True, "detections": found, "count": len(found)}
    t = trt_detector
    t.detect_jpeg, t.look_moving = look, lambda jpeg, *a: (look(jpeg)["detections"], "")
    t.too_old = lambda: False
    t.available = t.is_available = t.running = lambda: True
    t.daemon_paused = lambda: False
    t.pause_daemon = t.resume_daemon = t.stop_daemon = lambda *a, **k: None
    t.start_daemon = lambda *a, **k: True
    t.apply_trt_policy = lambda *a, **k: {"paused": False}

    # He learns from what is true only, and what is here is made up. The trainer and the model's server belong to the real one.
    def no_training(*args, **how):
        raise RuntimeError(NO_LESSON)
    tr = lora_trainer
    tr.submit_job = tr.run_training = no_training
    tr.maybe_auto_train = lambda *a, **k: None
    tr.stop_for_motion = tr.yield_running_trainer_to_user = tr.preempt_idle_training_for_ram = tr.restart_llama_server = lambda *a, **k: False
    tr.cancel_all_processes = tr.cancel_active_training = lambda *a, **k: {}
    tr._terminate_pids = lambda *a, **k: []
    real_sending = api_use.sending

    def sending(url, *args, **how):
        if "127.0.0.1" not in url and "localhost" not in url:
            raise RuntimeError(NO_API)
        return real_sending(url, *args, **how)
    api_use.sending = sending
    update.page_open = lambda *a, **k: None
    voice.say = lambda *a, **k: False           # the speaker is the real one's
    if real:                                    # big things that are there already
        relief.MODEL = os.path.join(real, "relief", os.path.basename(relief.MODEL))
        rebuild.DIR = os.path.join(real, "rebuild_engine")


NO_LESSON = "Nothing is learned in the simulator: he only trains on what is true."
NO_API = "In the simulator no API is asked: it would cost money for pictures that are made up."


def request(data=None):
    """For the page: the world itself. {"action": "reset"} puts him back to the start, {"action": "size", "w", "l"} (feet) builds the room anew."""
    data, why = data if isinstance(data, dict) else {}, None
    if data.get("action") == "reset":
        WORLD.reset()
    elif data.get("action") == "size":
        why = WORLD.resize(data.get("w"), data.get("l"))
    elif data.get("action"):
        why = "Unknown action."
    x0, x1, y0, y1 = WORLD.room
    out = {"ok": not why, "truth": truth(), "room": None if WORLD.things_there is not None else {"w": round((x1 - x0) / simulator.FOOT, 1), "l": round((y1 - y0) / simulator.FOOT, 1)}}
    if why:
        out["error"] = why
    return out


def _alone():
    """When the program that started this one is gone, so is this."""
    parent = os.getppid()
    while os.getppid() == parent:
        time.sleep(1.0)
    WORLD.save(True)
    os._exit(0)


def main():
    os.nice(10)                                 # the real robot comes first
    cv2.setNumThreads(2)
    start(os.path.expanduser(os.environ["AGENT_WEIGHTS_ROOT"]))
    threading.Thread(target=_alone, daemon=True).start()
    import agent_server
    agent_server.main_virtual()


if __name__ == "__main__":
    if not os.environ.get("AGENT_SIM_FROM") or not os.environ.get("AGENT_WEIGHTS_ROOT"):
        sys.exit("This is started by the simulator mode of the web page, see sim_mode.py.")
    sys.modules["virtual"] = sys.modules["__main__"]
    main()
