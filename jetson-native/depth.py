#!/usr/bin/env python3
"""
What a RealSense stereo camera (D435 and its relatives) measures: how far away everything in its picture is.

Its color picture is that of any USB camera and goes the way of the others (vision_detector.py). The depth is a second video stream of the
same camera. Linux 4.9 on the TX1 knows it already (pixel format Z16), so Intel's library isn't needed: nothing to build, no password. What
is used here of the way to talk to the camera was read in Intel's librealsense 2.50 (Apache 2.0): the emitter, and its calibration table.

  Stream    opens it, switches its dot projector on, asks it for its lens, and hands out pictures of distances in millimetres
  floor()   finds the floor in one. From that: how high the camera really sits and how it is tilted
  sort()    what stands there and where the floor is free, in squares of 10 cm around him
  Depth     does all that about five times a second, while he is awake and somebody said which of his cameras this one is (sensors.py)

A tilt that is a few degrees wrong would make the floor a wall, or a box a piece of floor. So nothing is said before the floor was found
where it should be, and then the measured tilt and height count, not the typed ones.
near.py gets it for what he drives by now, and each photo of his map keeps it, for solid.py. Python 3.6. Test: test_depth.py
"""
import collections
import ctypes
import json
import math
import mmap
import os
import select
import struct
import threading
import time
import zlib

try:
    import fcntl
    import numpy as np
except ImportError:
    fcntl = np = None

import apart
import near
import rest
import bag
import simulator
import rs_reset

PATH = os.path.join(simulator.ROOT, "depth.json")
MODELS = {"0ad1": "D400", "0ad2": "D410", "0ad3": "D415", "0ad4": "D430", "0b07": "D435", "0b3a": "D435i", "0b5b": "D405", "0b5c": "D455"}      # with Z16, a table of that kind and the same controls
SIZES, SLOW_SIZES = ((848, 480), (640, 480), (480, 270), (424, 240)), ((480, 270), (424, 240), (640, 480), (848, 480))      # on USB 3 and on USB 2
RATE = 15                       # pictures a second at most
EVERY_S = 0.2                   # and how often one is used
NEAR_M, FAR_M = 0.25, 4.0       # nearer it sees nothing; farther it is too rough
PHOTO_M = 5.5                   # for the shape of a photo it may be a little rougher
STEP = 6                        # every so many rows and columns
CELL = 0.1
LOW_M = 0.08                    # as in near.py: lower is floor
FLAT_M = 0.05
NOISE = 0.007                   # metres off at one metre; grows with the square of the distance
TILT_OFF, HIGH_OFF = 25.0, 0.3  # so far from what was typed the floor is looked for: degrees, metres
AGREE, OF = 5, 9                # so many of the last ones must say the same
EXPOSE_S, LATE_S = 0.03, 0.08   # as in vision_detector.py
STALE_S = 0.6
OWN = 0.6                       # metres around him in which something may go along with him: arms, a basket

Z16 = 0x2036315a                # "Z16 "
ENUM_FMT, S_FMT, REQBUFS, QUERYBUF, QBUF, DQBUF = 0xc0405602, 0xc0d05605, 0xc0145608, 0xc0585609, 0xc058560f, 0xc0585611
STREAMON, STREAMOFF, S_PARM, ENUM_SIZES, ENUM_RATES = 0x40045612, 0x40045613, 0xc0cc5616, 0xc02c564a, 0xc034564b
UVC_QUERY, SET_CUR, GET_CUR, GET_LEN = 0xc0107521, 0x01, 0x81, 0x85
BUFFERS = 4
UNIT, HWMON, EMITTER = 3, 1, 2                  # its extension unit; a command to its firmware; the projector
GETINTCAL, TABLE, COLOR_TABLE = 0x15, 25, 32
ORDER = ((1920, 1080), (1280, 720), (640, 480), (848, 480), (640, 360), (424, 240), (320, 240), (480, 270), (1280, 800), (960, 540))


# ------------------------------------------------------------- the camera

def table_command(which=TABLE):
    """What asks its firmware for a calibration table: length, a magic number, the command and four numbers."""
    return struct.pack("<HHIIIII", 20, 0xcdab, GETINTCAL, which, 0, 0, 0)


def _table(answer, which):
    """The table in the answer, or None if there is anything wrong with it."""
    if len(answer) != 1024 or struct.unpack_from("<I", answer)[0] != GETINTCAL:
        return None
    data = answer[4:4 + min(1016, struct.unpack_from("<I", answer, 1020)[0])]
    if len(data) < 16:
        return None
    _, kind, size, _, crc = struct.unpack_from("<HHIII", data)
    return data if kind == which and 16 + size <= len(data) and zlib.crc32(data[16:16 + size]) & 0xffffffff == crc else None


def color_of(answer):
    """(how wide its color picture is in units of the focal length, height by width) as it was measured in the factory, or None."""
    data = _table(answer, COLOR_TABLE)
    if data is None or len(data) < 148:
        return None
    fx = struct.unpack_from("<f", data, 16)[0]          # of half the width
    w, h = struct.unpack_from("<HH", data, 144)
    return (2.0 / fx, h / float(w) if w and h else 9 / 16.0) if 0.5 < fx < 4 else None


def lens_of(answer, w, h):
    """(fx, fy, cx, cy) of the depth picture of that size from the answer, or None if there is anything wrong with it."""
    data = _table(answer, TABLE)
    if data is None or len(data) < 512 or (w, h) not in ORDER:
        return None
    got = struct.unpack_from("<4f", data, 256 + 16 * ORDER.index((w, h)))
    fx, fy, cx, cy = got
    return got if 0.3 * w < fx < 1.2 * w and 0.8 < fx / fy < 1.25 and abs(cx - w / 2.0) < 0.15 * w and abs(cy - h / 2.0) < 0.2 * h else None


def usual_lens(w, h):
    f = {848: 424.0, 640: 382.0, 480: 240.0, 424: 212.0}.get(w, w * 0.5)
    return f, f, w / 2.0, h / 2.0


class Stream(object):
    """device: "/dev/video1", the node that gives Z16."""

    def __init__(self, device, usb2=False):
        self.device, self.maps, self.on = device, [], False
        self.fd = os.open(device, os.O_RDWR | os.O_NONBLOCK)
        try:
            self._begin(usb2)
        except Exception:
            self.close()
            raise

    def _ask(self, what, data):
        for _ in range(3):
            try:
                fcntl.ioctl(self.fd, what, data, True)
                return data
            except (InterruptedError, OSError) as e:
                if getattr(e, "errno", None) != 4:
                    raise
        raise OSError("interrupted")

    def _all(self, what, size, begin):
        """Goes through a list that the driver gives one by one."""
        out = []
        for i in range(64):
            b = bytearray(size)
            struct.pack_into("<I", b, 0, i)
            begin(b)
            try:
                out.append(bytes(self._ask(what, b)))
            except OSError:
                break
        return out

    def sizes(self):
        """{(w, h): [pictures a second]}"""
        out = {}
        for b in self._all(ENUM_SIZES, 44, lambda b: struct.pack_into("<I", b, 4, Z16)):
            if struct.unpack_from("<I", b, 8)[0] != 1:
                continue
            w, h = struct.unpack_from("<II", b, 12)
            got = self._all(ENUM_RATES, 52, lambda b: struct.pack_into("<III", b, 4, Z16, w, h))
            out[(w, h)] = [d / float(n) for n, d in (struct.unpack_from("<II", b, 20) for b in got if struct.unpack_from("<I", b, 16)[0] == 1) if n]
        return out

    def _begin(self, usb2):
        has = self.sizes()
        pick = [s for s in (SLOW_SIZES if usb2 else SIZES) if s in has]
        if not pick:
            raise OSError("it offers no depth picture of a known size")
        self.w, self.h = pick[0]
        rates = [r for r in has[pick[0]] if 4 <= r <= RATE + 1]
        self.rate = max(rates) if rates else min(has[pick[0]] or [RATE])
        b = bytearray(208)
        struct.pack_into("<I", b, 0, 1)
        struct.pack_into("<IIII", b, 8, self.w, self.h, Z16, 1)
        self._ask(S_FMT, b)
        w, h, kind, _, self.row = struct.unpack_from("<IIIII", b, 8)
        if (w, h, kind) != (self.w, self.h, Z16):
            raise OSError("it doesn't give the depth picture that was asked for")
        self.row = self.row or 2 * w
        b = bytearray(204)
        struct.pack_into("<I", b, 0, 1)
        struct.pack_into("<II", b, 12, 1, int(round(self.rate)))
        self._ask(S_PARM, b)
        self.projector = self._control(EMITTER, b"\x01")
        self.color = self._color()
        self.lens = self._lens()
        self.known = self.lens is not None
        self.lens = self.lens or usual_lens(self.w, self.h)
        b = bytearray(20)
        struct.pack_into("<III", b, 0, BUFFERS, 1, 1)
        self._ask(REQBUFS, b)
        for i in range(struct.unpack_from("<I", b)[0]):
            b = self._buffer(i)
            self._ask(QUERYBUF, b)
            at, size = struct.unpack_from("<I", b, 64)[0], struct.unpack_from("<I", b, 72)[0]
            self.maps.append(mmap.mmap(self.fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE, offset=at))
            self._ask(QBUF, self._buffer(i))
        if not self.maps:
            raise OSError("no memory for its pictures")
        self._ask(STREAMON, bytearray(struct.pack("<i", 1)))
        self.on = True

    @staticmethod
    def _buffer(i):
        b = bytearray(88)
        struct.pack_into("<II", b, 0, i, 1)
        struct.pack_into("<I", b, 60, 1)
        return b

    def _query(self, control, what, data):
        keep = (ctypes.c_uint8 * len(data)).from_buffer_copy(bytes(data))
        self._ask(UVC_QUERY, bytearray(struct.pack("<BBBxHxxQ", UNIT, control, what, len(data), ctypes.addressof(keep))))
        return bytes(keep)

    def _control(self, control, data):
        """Set it, filled up to the length that it has. Whether that worked."""
        try:
            n = struct.unpack("<H", self._query(control, GET_LEN, b"\0\0"))[0]
            if not len(data) <= n <= 1024:
                return False
            self._query(control, SET_CUR, data + b"\0" * (n - len(data)))
            return True
        except OSError:
            return False

    def _lens(self):
        try:
            return lens_of(self._query(HWMON, GET_CUR, b"\0" * 1024), self.w, self.h) if self._control(HWMON, table_command()) else None
        except OSError:
            return None

    def _color(self):
        try:
            return color_of(self._query(HWMON, GET_CUR, b"\0" * 1024)) if self._control(HWMON, table_command(COLOR_TABLE)) else None
        except OSError:
            return None

    def read(self, use=True, wait=2.0):
        """The newest picture, h x w millimetres with 0 where it doesn't know, or None if it isn't to be used or is a broken one. OSError if none comes."""
        if not select.select([self.fd], [], [], wait)[0]:
            raise OSError("it sends no depth pictures")
        got, now = None, time.monotonic()
        while True:
            b = self._buffer(0)
            try:
                self._ask(DQBUF, b)
            except BlockingIOError:
                break
            i, _, used, flags = struct.unpack_from("<IIII", b)
            sec, usec = struct.unpack_from("<qq", b, 24)                # when it began to send it, on the clock of time.monotonic()
            at = sec + usec / 1e6 - EXPOSE_S
            self.at = at if -0.05 < now - at < 3.0 else now - LATE_S
            if use and not flags & 0x40 and used >= self.row * self.h and i < len(self.maps):
                got = np.frombuffer(self.maps[i][:self.row * self.h], np.uint16).reshape(self.h, -1)[:, :self.w]
            self._ask(QBUF, self._buffer(i))
        return got

    def close(self):
        if self.on:
            try:
                self._ask(STREAMOFF, bytearray(struct.pack("<i", 1)))
            except OSError:
                pass
            self.on = False
        for m in self.maps:
            m.close()
        self.maps = []
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


def node(numbers):
    """Which of the video nodes of one camera gives the depth, or None."""
    for n in numbers:
        try:
            fd = os.open("/dev/video%d" % n, os.O_RDWR | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            for i in range(16):
                b = bytearray(64)
                struct.pack_into("<II", b, 0, i, 1)
                fcntl.ioctl(fd, ENUM_FMT, b, True)
                if struct.unpack_from("<I", b, 44)[0] == Z16:
                    return "/dev/video%d" % n
        except OSError:
            pass
        finally:
            os.close(fd)
    return None


# ------------------------------------------------------------- what it shows

def axes(mount):
    """Its right, its down and its ahead, as rows of (right, forward, up) of him. As virtual.Scene.look and stitch.Lens."""
    yaw, t, lean = math.radians(mount.get("yaw") or 0.0) + (math.pi if mount["back"] else 0.0), math.radians(mount["tilt"]), math.radians(mount.get("lean") or 0.0)
    c, s, ct, st = math.cos(yaw), math.sin(yaw), math.cos(t), math.sin(t)
    r, d, f = np.array((c, -s, 0.0)), np.array((-st * s, -st * c, -ct)), np.array((ct * s, ct * c, -st))
    cl, sl = math.cos(lean), math.sin(lean)
    return np.stack([cl * r + sl * d, -sl * r + cl * d, f])


def eye(mount):
    """(right, forward, up) of its left lens, from which it measures. What is typed is the middle of the camera."""
    x, y = axes(mount)[0][:2]
    sign = -1.0 if mount["back"] else 1.0
    return sign * (mount.get("side") or 0.0) - 0.0175 * x, sign * mount["ahead"] - 0.0175 * y, mount["camera"]


def fine(w):
    """The step for the shape of a photo: about 140 places across, whatever the size of the picture."""
    return max(2, int(round(w / 140.0)))


def points(raw, lens, far=FAR_M, step=STEP):
    """n x 3: right, down and ahead of the camera in metres. Where two pixels beside each other don't agree, it is the edge of something, or a mistake."""
    return _points(*some(raw, step) + (lens, far, step))


def some(raw, step=STEP):
    """What points() needs of the picture: a fortieth of it."""
    return tuple(raw[step // 2::step, step // 2 + k::step].copy() for k in (0, 2))


def look(a, b, lens, mount, sits, tall):
    """All the work on one picture, for apart.py: (how it sits, or None if it doesn't see enough of the floor, whether it sees anything, (what stands, free
    floor) or None). sits: how it is known to sit so far, or None."""
    p = _points(a, b, lens)
    return floor(p, mount) if len(p) > 200 else None, len(p) > 200, sort(p, dict(mount, camera=sits[0], tilt=sits[1], lean=sits[2]), tall) if sits is not None else None


def _points(a, b, lens, far=FAR_M, step=STEP):
    fx, fy, cx, cy = lens
    a, b = a.astype(np.float32) / 1000.0, b.astype(np.float32) / 1000.0
    n = min(a.shape[1], b.shape[1])
    a, b = a[:, :n], b[:, :n]
    ok = (a > NEAR_M) & (a < far) & (np.abs(a - b) < 0.03 * a)
    v, u = np.nonzero(ok)
    z = a[ok]
    return np.column_stack([(u * step + step // 2 - cx) / fx * z, (v * step + step // 2 - cy) / fy * z, z])


def floor(p, mount, rnd=None):
    """(height, tilt, lean) of the camera by the largest flat piece about where the floor should be, or None."""
    up = -axes(mount)[:, 2]                                     # down, as the camera sees it
    near = p[p.dot(up) > max(0.15, 0.3 * mount["camera"])]
    if len(near) < 120:
        return None
    rnd = rnd or np.random.RandomState(1)
    some = near[rnd.randint(0, len(near), 500)]
    k = rnd.randint(0, 500, (90, 3))
    a, b, c = some[k[:, 0]], some[k[:, 1]], some[k[:, 2]]
    n = np.cross(b - a, c - a)
    size = np.linalg.norm(n, axis=1)
    ok = size > 0.02
    n, a = n[ok] / size[ok][:, None], a[ok]
    n *= np.where(n.dot(up) < 0, -1.0, 1.0)[:, None]
    d = (n * a).sum(1)
    ok = (n.dot(up) > math.cos(math.radians(TILT_OFF))) & (np.abs(d - mount["camera"]) < HIGH_OFF)
    if not ok.any():
        return None
    n, d = n[ok], d[ok]
    within = 0.012 + NOISE * some[:, 2] ** 2
    fits = np.abs(some.dot(n.T) - d) < within[:, None]
    best = int(fits.sum(0).argmax())
    n, d = n[best], d[best]
    for _ in range(6):
        off = np.abs(near.dot(n) - d) / (0.012 + NOISE * near[:, 2] ** 2)
        on = off < 1
        # Only as far off as most of them are: the foot of a wall is close to the floor, too, and would tilt it
        on = off < max(0.1, min(1.0, 3.5 * float(np.median(off[on])))) if on.any() else on
        q = near[on]
        if len(q) < 100:
            return None
        # 1 / distance is what it really measures, and that is equally wrong everywhere. A plane is a plane in that, too
        ray = q / q[:, 2:]
        k = np.linalg.lstsq(ray.astype(float), 1.0 / q[:, 2], rcond=-1)[0]
        d = 1.0 / float(np.linalg.norm(k))
        n = k * d
        n, d = (n, d) if n.dot(up) > 0 else (-n, -d)
    val = np.linalg.eigvalsh(np.cov((q - q.mean(0)).T))
    if val[1] < 0.12 ** 2 or n.dot(up) < math.cos(math.radians(TILT_OFF)) or abs(d - mount["camera"]) > HIGH_OFF:
        return None                                             # a strip that is too narrow says nothing about the tilt
    if (near.dot(n) - d > 0.06 + 2 * NOISE * near[:, 2] ** 2).sum() > 0.1 * len(q):
        return None                                             # much is lower than this: it is a table, or a ramp
    return float(d), math.degrees(math.asin(max(-1.0, min(1.0, float(n[2]))))), math.degrees(math.atan2(n[0], n[1]))


def sort(p, mount, tall):
    """(what stands: right, forward, top; free floor: right, forward) in squares of 10 cm around him. What stands has a row for each LAYER in
    which something was measured: under a shelf stands a box, and who looks over the box has not looked through it."""
    e = np.array(eye(mount))
    q = p.dot(axes(mount)) + e
    err = NOISE * p[:, 2] ** 2 * np.minimum(1.0, np.maximum(0.0, e[2] - q[:, 2]) / np.maximum(0.3, np.linalg.norm(p, axis=1))) + 0.01
    ok = (q[:, 2] < tall) & (q[:, 2] > -0.15)
    q, err, z = q[ok], err[ok], p[ok, 2]
    none = np.zeros((0, 3)), np.zeros((0, 2))
    if not len(q):
        return none
    cells, which = np.unique(np.floor(q[:, :2] / CELL).astype(int), axis=0, return_inverse=True)
    which, n = which.ravel(), len(cells)
    up = q[:, 2] > LOW_M + 2 * err
    many, flat, far = np.bincount(which[up], minlength=n), np.bincount(which[np.abs(q[:, 2]) < FLAT_M], minlength=n), np.zeros(n)
    layers = int(tall / near.LAYER) + 1
    level = which[up] * layers + np.clip((q[up, 2] / near.LAYER).astype(int), 0, layers - 1)
    top, some = np.zeros(n * layers), np.bincount(level, minlength=n * layers)
    np.maximum.at(top, level, q[up, 2])
    np.maximum.at(far, which, z)
    stands = many >= np.where(far > 2.0, 3, 5)
    at = (cells + 0.5) * CELL
    # The lowest one counts even with a single point
    some, top = some.reshape(n, layers), top.reshape(n, layers)
    lowest = np.arange(layers)[None] == (some > 0).argmax(1)[:, None]
    i, k = np.nonzero(stands[:, None] & ((some >= 2) | (some > 0) & lowest))
    return np.column_stack([at[i], top[i, k]]), at[(flat >= 2) & (many == 0)]


class Own(object):
    """What is always at the same place in front of it while he drives about is a part of him, or hangs on him."""

    def __init__(self):
        self.last, self.seen, self.mine = None, collections.deque(maxlen=8), set()

    def without(self, stand, odo):
        """odo: his moves added up (x, y, h)."""
        front, back, half = simulator.shape()
        if not len(stand):
            return stand
        gap = np.hypot(np.maximum(0, np.abs(stand[:, 0]) - half), np.maximum(0, np.maximum(stand[:, 1] - front, -back - stand[:, 1])))
        keys = [tuple(k) for k in np.floor(stand[:, :2] / CELL).astype(int)]
        if self.last is None or math.hypot(odo[0] - self.last[0], odo[1] - self.last[1]) > 0.3 or abs(odo[2] - self.last[2]) > 0.3:
            self.last = odo
            self.seen.append((odo[2], set(k for k, g in zip(keys, gap) if g < OWN)))
            turns = [h for h, _ in self.seen]
            if len(self.seen) == self.seen.maxlen and max(turns) - min(turns) > 1.2:        # a wall that he drives along stays beside him too, but not through turns
                wide = [set((k[0] + a, k[1] + b) for k in s for a in (-1, 0, 1) for b in (-1, 0, 1)) for _, s in self.seen]
                self.mine = set(k for k in set().union(*wide) if sum(k in s for s in wide) >= 7)
        return stand[(gap > 0.05) & np.array([g >= OWN or k not in self.mine for k, g in zip(keys, gap)], bool)]


class Depth(object):
    """find() -> (id, name, device, whether on USB 2) of the camera, or None. sits(id) -> how it sits, as simulator.mount(), or None if nobody said."""

    def __init__(self, find, sits, make=None, clock=time.monotonic):
        self.find, self.sits, self.make, self._clock = find, sits, make or Stream, clock
        self.id, self.note, self.name, self.live, self.floor, self.size = None, "", "", False, None, ""
        self._lock, self._quit, self._thread = threading.Lock(), threading.Event(), None
        self._new, self._at, self._whole = None, -99.0, None
        self.color = {}                         # {id: what color_of() says about it}
        # An apart.Apart. In his own program one picture took 2 s with three busy threads beside it instead of 5 ms, and was thrown away as too old
        self.apart = None
        self._levels, self._typed = collections.deque(maxlen=OF), None
        try:
            with open(PATH, encoding="utf-8") as f:
                got = json.load(f)
            self._typed, self.floor = got["typed"], tuple(float(v) for v in got["floor"])
        except (OSError, IOError, ValueError, KeyError, TypeError):
            self._typed = self.floor = None

    def start(self):
        self._thread = threading.Thread(target=self._run, name="depth")
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._quit.set()
        if self._thread is not None:
            self._thread.join(3.0)

    def _run(self):
        while not self._quit.is_set():
            try:
                self._watch()
            except Exception as e:
                was, self.note = self.note, "It gives no distances: %s. He tries again." % str(e)[:140]
                if was != self.note:
                    print("[depth] %r" % e)
            self._off()
            self._quit.wait(5.0)

    def _off(self):
        self.live = False
        with self._lock:
            self._new = self._whole = None

    def _watch(self):
        got = self.find()
        if not got or rest.asleep():
            self.id, self.name, self.note = got[0] if got else None, got[1] if got else "", rest.NOTE if got else ""
            return
        self.id, self.name, device, usb2 = got
        which = self.id
        if self.sits(which) is None:
            self.note = "It is connected, but none of his cameras is this one yet."
            return
        if device is None:
            self.note = "It is connected, but this TX1 finds no depth picture in it."
            return
        s = self.make(device, usb2)
        born = rs_reset.opened("depth")
        try:
            if getattr(s, "color", None):
                self.color[which] = s.color
            self.size = "%dx%d, %d a second%s%s%s" % (s.w, s.h, s.rate, ", on slow USB 2" if usb2 else "", "" if s.known else ", with the usual lens", "" if s.projector else ", without its dot projector")
            print("[depth] %s: %s" % (self.name, self.size))
            last = checked = self._clock()
            while not self._quit.is_set() and not rest.asleep() and not rs_reset.wants_reopen(born):
                raw = s.read(self._clock() - last >= EVERY_S)
                now = self._clock()
                rs_reset.saw("depth")                 # a picture came, even one that isn't used
                if raw is not None:
                    last = now
                    at = getattr(s, "at", now)
                    if bag.wants_depth(at):
                        bag.put("depth", at, {"w": raw.shape[1], "h": raw.shape[0], "lens": s.lens}, raw.tobytes())
                    rs_reset.busy("depth", True)      # working on it: this time is not a stall of the camera
                    try:
                        self.take_in(raw, s.lens, self.sits(which), at)
                    finally:
                        rs_reset.busy("depth", False)
                        rs_reset.saw("depth")
                if now - checked > 5.0:
                    checked, again = now, self.find()
                    if not again or again[0] != which or self.sits(which) is None:
                        return
        finally:
            rs_reset.closed("depth")
            s.close()

    def take_in(self, raw, lens, mount, at=None):
        """One picture of distances. at: when it was taken."""
        if mount is None:
            return
        typed = [mount["back"]] + [round(float(mount.get(k) or 0.0), 3) for k in ("camera", "tilt", "lean", "yaw", "ahead", "side")]
        if typed != self._typed:                                # somebody put it elsewhere
            self._typed, self.floor = typed, None
            self._levels.clear()
        tall, before = simulator.size("height") + 0.15, self.floor
        ask = some(raw) + (tuple(float(v) for v in lens), dict(mount))
        try:
            sits, sees, seen = self.apart.ask("depth", *ask + (before, tall)) if self.apart is not None else look(*ask + (before, tall))
        except apart.Gone:                                      # his other program is just starting. The next picture comes at once
            return
        self._level(sits)
        if self.floor is None:
            self._off()
            self.note = "He looks for the floor in it, to see how it is tilted. If this stays, check its height and tilt, and that it sees some free floor." if sees else \
                "It sees nothing between 1 and 13 feet away."
            return
        if seen is None:                                        # only now he knows how it sits
            seen = look(*ask + (self.floor, tall))[2]
        mount, (stand, free) = dict(mount, camera=self.floor[0], tilt=self.floor[1], lean=self.floor[2]), seen
        self.live, self.note = True, ""
        with self._lock:
            self._whole = raw, lens, mount
            self._new, self._at = (stand, free, eye(mount), mount["back"]), self._clock() if at is None else at

    def _level(self, got):
        if got is None:
            return
        self._levels.append(got)
        q = np.array(self._levels)
        mid = np.median(q, 0)
        same = (np.abs(q - mid) < np.array((0.03, 1.0, 1.0))).all(1)
        if same.sum() >= AGREE:
            new = tuple(float(v) for v in q[same].mean(0))
            old, self.floor = self.floor, new
            if old is None or abs(old[1] - new[1]) > 1 or abs(old[0] - new[0]) > 0.03:
                try:
                    with open(PATH + ".tmp", "w", encoding="utf-8") as f:
                        json.dump({"typed": self._typed, "floor": [round(v, 4) for v in new]}, f)
                    os.replace(PATH + ".tmp", PATH)
                except (OSError, IOError):
                    pass

    def take(self):
        """The newest (stands, free, eye, back, how many seconds old), each only once, or None."""
        with self._lock:
            got, self._new = self._new, None
            age = self._clock() - self._at
            return got + (age,) if got is not None and age < STALE_S else None

    def newest(self):
        """(picture, lens, how the camera really sits, when it was taken) of the newest one, or None. For deep_ride.py."""
        with self._lock:
            return self._whole + (self._at,) if self._whole is not None else None

    def shape(self):
        """() -> all that it measured in the newest picture: n x 3 (right, forward, up) from his axle, in metres. Only a photo that is kept needs that,
        and it takes a while to work out. None without a picture."""
        with self._lock:
            got = self._whole
        if got is None:
            return None
        raw, lens, mount = got

        def whole():
            return (points(raw, lens, PHOTO_M, fine(raw.shape[1])).dot(axes(mount)) + np.array(eye(mount))).astype(np.float32)
        s = KEEP_STEP                       # a sixteenth: of a round dozens may be waiting
        whole.taken = raw[s // 2::s, s // 2::s].copy(), lens, mount
        return whole

    def state(self):
        """For the page."""
        f = self.floor
        return {"name": self.name, "live": self.live, "note": self.note, "size": self.size,
                "height": round(f[0] / simulator.INCH, 1) if f else None, "tilt": round(f[1], 1) if f else None, "lean": round(f[2], 1) if f else None}


# ------------------------------------------------------------- kept with a photo

KEEP_STEP = 4                   # every so many pixels of it are kept: 212 x 120
SITS = ("camera", "tilt", "lean", "yaw", "ahead", "side")


def keep(small, lens, mount, rel):
    """The picture itself, to put the shape of his surroundings together from many of them later: (PNG, 13 numbers: its lens, how the camera sat, and
    where he stood, from the photo). small: every KEEP_STEPth pixel. rel: that place."""
    import cv2
    s = KEEP_STEP
    png = cv2.imencode(".png", np.minimum(small, 60000).astype(np.uint16))[1]
    fx, fy, cx, cy = lens
    return png, np.array([fx / s, fy / s, (cx - s // 2) / s, (cy - s // 2) / s] + [float(mount.get(k) or 0.0) for k in SITS] + [float(v) for v in rel], np.float64)


def kept(png, at, far=PHOTO_M):
    """What keep() kept, as (rows, columns, 3) places (right, forward, up) from the photo, and which of them were measured."""
    import cv2
    import stitch
    z = cv2.imdecode(np.asarray(png, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 1000.0
    v, u = np.mgrid[:z.shape[0], :z.shape[1]]
    mount = dict(zip(SITS, at[4:10]), back=False)
    p = np.stack([(u - at[2]) / at[0] * z, (v - at[3]) / at[1] * z, z], 2).reshape(-1, 3)
    return stitch.where3(tuple(at[10:13]), p.dot(axes(mount)) + np.array(eye(mount))).reshape(z.shape + (3,)), (z > NEAR_M) & (z < far)

def pack(stand, free, limit=1200):
    """Whole centimetres, n x 3 (right, forward, top), top 0 for free floor. The nearest of them."""
    q = np.concatenate([stand, np.column_stack([free, np.zeros(len(free))])]) if len(free) else np.asarray(stand).reshape(-1, 3)
    q = q[np.argsort(np.hypot(q[:, 0], q[:, 1]))][:limit]
    return np.round(q * 100).clip(-32000, 32000).astype(np.int16)


def seen_from(q, rel):
    """The same from another place. rel: where they were measured, from there."""
    out = q.astype(float)
    c, s, x, y = math.cos(rel[2]), math.sin(rel[2]), out[:, 0].copy(), out[:, 1].copy()
    out[:, 0], out[:, 1] = rel[0] * 100 + x * c + y * s, rel[1] * 100 - x * s + y * c
    return np.round(out).clip(-32000, 32000).astype(np.int16)


def good(q):
    """Whether it can be what pack() makes, for a map that comes from elsewhere."""
    return q.dtype == np.int16 and q.ndim == 2 and q.shape[1] == 3 and len(q) <= 2000


DEPTH = None


def find_camera():
    """The RealSense on his USB that gives depth. With two of them, the one that has been given a place on him."""
    import vision_detector
    some = [c for c in vision_detector.usb_cameras() if c.get("model") in MODELS]
    some.sort(key=lambda c: DEPTH is None or DEPTH.sits(c["id"]) is None)
    if not some:
        return None
    return some[0]["id"], some[0]["name"], node(some[0]["nodes"]), some[0]["usb2"]


def start(sits):
    global DEPTH
    DEPTH = Depth(lambda: find_camera(), sits)
    DEPTH.apart = apart.Apart()
    if np is not None and fcntl is not None:
        DEPTH.start()
        rs_reset.start()
    return DEPTH
