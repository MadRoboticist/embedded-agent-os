"""The shape of what is in his photos, so that the map shows walls and furniture and not only a floor.

A small network (MiDaS v2.1 small, github.com/isl-org/MiDaS, MIT license, 66 MB, fetched once) tells for every part of a photo
whether it is nearer or farther than the rest. It runs on his own processor, about once for each photo that he keeps. It does not
know any distances. Those come from what he has measured: landmarks seen from two places, and the floor, which is as far below
the camera as it is mounted. fit() finds the scale that agrees with both, and a photo without enough of either gets no shape.

From that:
  - only what really is floor is laid flat. What stands on it used to be smeared over the floor behind it.
  - everything else becomes a surface with the photo on it. Where several photos show a place, the one from closest by is taken,
    and what it can look through is not there.
  - photos of the same spot get the same brightness and color.
This is for looking at, and for a cleaner floor. What he steers by (near.py) is still only what was measured directly.
Python 3.6, OpenCV 4.1.1. Test: test_relief.py
"""
import hashlib
import math
import os
import pickle
import select
import struct
import subprocess
import sys
import threading
import time
import zipfile
import urllib.request

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import simulator

DIR = os.path.join(simulator.ROOT, "relief")
MODEL = os.path.join(DIR, "midas_tx1.onnx")
URL = "https://github.com/isl-org/MiDaS/releases/download/v2_1/model-small.onnx"
SHA = "2d8c6cb8f415229daf1eb041024208e2608c9f98e17c81cc7c6ecb449c56fd58"
SIZE, KEPT = 256, 128           # what the network takes; what is kept of its answer
WIDE, TALL = 64, 48             # corners of the surface of a photo
FAR_M, HIGH_M = 6.0, 2.3        # farther or higher than this is not shown: a ceiling would cover the room
USUAL = (0.9, 0.28)             # 1 / distance = this * answer / 1000 + that, for 78 photos of a room with measured distances; it varies by half
ODD = 0.26                      # a photo in which everything is this much larger or smaller (as a logarithm) than in the others has the wrong size
STEP = 0.08                     # neighbouring corners whose distance differs by more than this share don't belong together
FREE_MB = 350                   # memory that must be free to begin; it takes about 140
CAST = 0.12                     # so much bluer, greener or redder than gray, as a logarithm, all photos together may be
FRESH = 12                      # photos that are shown before they are fitted in with all the others
TILE_W, TILE_H, SHEET = 256, 192, 2048
MOST = (SHEET // TILE_W) * (SHEET // TILE_H)


# ------------------------------------------------------------- the network

def _number(b, i):
    n = s = 0
    while True:
        c = b[i]
        i += 1
        n |= (c & 127) << s
        s += 7
        if c < 128:
            return n, i


def _bytes(n):
    out = bytearray()
    while n > 127:
        out.append(n & 127 | 128)
        n >>= 7
    out.append(n)
    return bytes(out)


def _fields(b):
    i = 0
    while i < len(b):
        a = i
        k, i = _number(b, i)
        v = None
        if k & 7 == 2:
            n, i = _number(b, i)
            v = b[i:i + n]
            i += n
        elif k & 7 == 0:
            v, i = _number(b, i)
        else:
            i += 8 if k & 7 == 1 else 4
        yield k >> 3, v, b[a:i]


def _field(n, v):
    return _bytes(n << 3 | 2) + _bytes(len(v)) + v


def readable(data):
    """The model file as OpenCV 4.1.1 can read it: enlarging is called Upsample, and what it does to the colors first is done in near()."""
    out = []
    for f, v, raw in _fields(memoryview(data)):
        if f != 7:                                          # not the graph
            out.append(bytes(raw))
            continue
        g = []
        for f2, v2, raw2 in _fields(v):
            raw2 = bytes(raw2)
            if f2 == 1:
                n = [(a, bytes(b) if not isinstance(b, int) else b, bytes(c)) for a, b, c in _fields(v2)]
                op = [b for a, b, _ in n if a == 4][0]
                if op in (b"Constant", b"Sub", b"Div", b"Squeeze"):
                    continue
                if op == b"Pad" and (1, b"486") in [(a, b) for a, b, _ in n]:
                    raw2 = _field(1, b"".join(_field(1, b"0") if a == 1 else c for a, _, c in n))
                if op == b"Resize":
                    new = _field(1, [b for a, b, _ in n if a == 1][0]) + b"".join(c for a, _, c in n if a in (2, 3)) + _field(4, b"Upsample")
                    new += _field(5, _field(1, b"mode") + _bytes(20 << 3) + _bytes(3) + _field(4, b"bilinear"))
                    new += _field(5, _field(1, b"scales") + _bytes(20 << 3) + _bytes(6) + b"".join(_bytes(7 << 3 | 5) + struct.pack("<f", x) for x in (1, 1, 2, 2)))
                    raw2 = _field(1, new)
            elif f2 == 12:
                raw2 = _field(12, _field(1, b"796"))
            g.append(raw2)
        out.append(_field(7, b"".join(g)))
    return b"".join(out)


def _free_mb():
    try:
        with open("/proc/meminfo") as f:
            return [int(l.split()[1]) for l in f if l.startswith("MemAvailable")][0] / 1024.0
    except (OSError, IOError, IndexError):
        return 1e6


class Apart(object):
    """The heavy work, in a process of its own that comes last when others need the processor. In this one it would hold up
    everything else, above all the noticing of how he moves."""

    def __init__(self, run="import relief; relief.work()", threads=2, nice=15):
        self.proc, self.used, self.lock, self.run, self.threads, self.nice = None, 0.0, threading.Lock(), run, str(threads), str(nice)

    def running(self):
        return self.proc is not None and self.proc.poll() is None

    def call(self, job, stop=lambda: False, most_s=240.0):
        """The answer, or None if it was stopped or went wrong."""
        with self.lock:
            try:
                if not self.running():
                    here = os.path.dirname(os.path.abspath(__file__))
                    self.proc = subprocess.Popen(["nice", "-n", self.nice, sys.executable, "-c", self.run], cwd=here, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                 env=dict(os.environ, OMP_NUM_THREADS=self.threads, OPENBLAS_NUM_THREADS=self.threads))
                data = pickle.dumps(job, 4)
                self.proc.stdin.write(struct.pack("<Q", len(data)) + data)
                self.proc.stdin.flush()
                end, got, want = time.monotonic() + most_s, b"", None
                parts, n, fd = [], 0, self.proc.stdout.fileno()
                while want is None or n < want:
                    if stop() or time.monotonic() > end:
                        self._kill()
                        return None
                    if not select.select([fd], [], [], 0.1)[0]:
                        continue
                    b = os.read(fd, 1 << 20)
                    if not b:
                        raise OSError("it ended")
                    parts.append(b)
                    n += len(b)
                    if want is None and n >= 8:
                        got = b"".join(parts)
                        want, parts, n = struct.unpack("<Q", got[:8])[0], [got[8:]], n - 8
                self.used = time.monotonic()
                ok, out = pickle.loads(b"".join(parts))
                if not ok:
                    print("[%s] %s" % (self.run.split()[-1].split(".")[0], out))
                return out if ok else None
            except (OSError, ValueError, pickle.PickleError, EOFError) as e:
                print("[%s] the process for it: %s" % (self.run.split()[-1].split(".")[0], e))
                self._kill()
                return None

    def _kill(self):
        p, self.proc = self.proc, None
        if p is not None:
            try:
                p.kill()
                p.wait(5)
                p.stdin.close()
                p.stdout.close()
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass

    def close(self):
        """Give its memory back. A job that is under way is given up."""
        p = self.proc
        if p is not None:
            try:
                p.kill()
            except OSError:
                pass

    def rest(self):
        if self.running() and time.monotonic() - self.used > 30 and self.lock.acquire(False):
            try:
                self._kill()
            finally:
                self.lock.release()


APART = Apart()


def work():
    """What the other process does."""
    cv2.setNumThreads(2)
    net = Net()
    serve(lambda job: net.measure(job[1]) if job[0] == "near" else build(*job[1:]))


def serve(do):
    """Jobs from the standard input, one after the other."""
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                       # nothing that is printed may get in between
    read = sys.stdin.buffer.read
    while True:
        head = read(8)
        if len(head) < 8:
            return
        job = pickle.loads(read(struct.unpack("<Q", head)[0]))
        try:
            got = True, do(job)
        except Exception as e:
            got = False, repr(e)
        data = pickle.dumps(got, 4)
        out.write(struct.pack("<Q", len(data)) + data)
        out.flush()


class Pack(object):
    """What build() needs of a map, to be sent to the other process."""

    def __init__(self, st, only=None, beside=()):
        unplaced = st.unplaced() if hasattr(st, "unplaced") else ()
        with st.lock:
            views = [v for v in st.views if v.deep is not None and v.jpeg and v.n not in unplaced and (only is None or v.n in only or v.n in beside)]
            self.links = [(l[0], l[1], None, None, l[4]) for l in st.links]
        self.views = [Packed(v, st._lens(v), st.shape_of(v)) for v in views]

    lock = threading.Lock()             # of the class: it isn't sent, and nobody else touches these

    def shape_of(self, v):
        return v.shape

    def _lens(self, v):
        return v.lens

    def _picture(self, v):
        return cv2.imdecode(np.frombuffer(v.jpeg, np.uint8), cv2.IMREAD_COLOR)


class Packed(object):
    def __init__(self, v, lens, shape):
        self.n, self.pose, self.jpeg, self.deep, self.lens, self.shape = v.n, v.pose, v.jpeg, v.deep, lens, shape
        self.stuck = v.stuck


class Net(object):
    def __init__(self):
        self.net, self.tried, self.note, self.ms = None, None, "", 0

    def ready(self):
        """Whether the model is here. If not it is fetched in the background, and tried again every ten minutes."""
        if os.path.isfile(MODEL):
            return True
        now = time.monotonic()
        if self.tried is None or now - self.tried > 600:
            self.tried, self.note = now, "Getting the model for depth (66 MB)..."
            t = threading.Thread(target=self._fetch, name="depth model")
            t.daemon = True
            t.start()
        return False

    def _fetch(self):
        try:
            with urllib.request.urlopen(URL, timeout=30) as r:
                data = r.read()
            if hashlib.sha256(data).hexdigest() != SHA:
                raise ValueError("the file is not the expected one")
            if not os.path.isdir(DIR):
                os.makedirs(DIR)
            with open(MODEL + ".tmp", "wb") as f:
                f.write(readable(data))
            os.replace(MODEL + ".tmp", MODEL)
            self.note = ""
        except Exception as e:
            self.note = "The model for depth (66 MB) could not be fetched, trying again soon: %s" % str(e)[:100]
            print("[relief] %s" % self.note)

    def near(self, img):
        """How near everything in a BGR picture is, KEPT x KEPT, larger is nearer, without any scale. None if he can't tell now."""
        if not self.ready():
            return None
        if not APART.running() and _free_mb() < FREE_MB:
            self.note = "Too little memory is free to work out what stands where. It goes on when there is more."
            return None
        self.note = ""
        t = time.monotonic()
        out = APART.call(("near", img))
        self.ms = int(1000 * (time.monotonic() - t))
        return out

    def measure(self, img):
        """near(), in the other process."""
        if self.net is None:
            self.net = cv2.dnn.readNetFromONNX(MODEL)
        b = cv2.dnn.blobFromImage(img, 1 / 255.0, (SIZE, SIZE), (0, 0, 0), True, False)
        b = (b - np.array([0.485, 0.456, 0.406]).reshape(1, 3, 1, 1)) / np.array([0.229, 0.224, 0.225]).reshape(1, 3, 1, 1)
        self.net.setInput(b.astype(np.float32))
        out = self.net.forward().reshape(SIZE, SIZE)
        return cv2.resize(out, (KEPT, KEPT), interpolation=cv2.INTER_AREA).astype(np.float16)

    def rest(self):
        """Give the memory back when nothing was asked for a while."""
        APART.rest()

    def let_go(self):
        """Something more urgent needs the memory."""
        APART.close()


NET = Net()


# ------------------------------------------------------------- distances

def _centers(lens):
    v, u = np.mgrid[0:KEPT, 0:KEPT].astype(np.float32)
    return np.stack([(u.ravel() + 0.5) * lens.w / KEPT, (v.ravel() + 0.5) * lens.h / KEPT], 1)


def _pick(grid, p, lens):
    """Values of a KEPT x KEPT grid at places in the picture."""
    x = np.clip((p[:, 0] * KEPT / lens.w).astype(int), 0, KEPT - 1)
    return grid[np.clip((p[:, 1] * KEPT / lens.h).astype(int), 0, KEPT - 1), x]


class Shape(object):
    """z: distance along the camera's axis, nan where nothing is known. floor: which part is floor."""
    __slots__ = ("z", "floor", "firm", "real")      # real: which part was measured by the depth camera, or None

    def __init__(self):
        self.real = None


def fit(deep, lens, marks, stuck=None, far=None):
    """The Shape of a photo. far: what the depth camera measured in it, see stitch.View. That is taken as it is, and the network's answer, scaled to it,
    fills in what it couldn't measure: what shines, what is black, and what is far away."""
    if far is None:
        return _fit(deep, lens, marks, stuck)
    got, real = None, cv2.resize(far, (KEPT, KEPT), interpolation=cv2.INTER_NEAREST).astype(np.float32) / 1000.0
    known = real > 0
    if deep is not None:
        j, i = np.nonzero(far)
        some = np.linspace(0, len(i) - 1, min(len(i), 300)).astype(int) if len(i) else np.zeros(0, int)
        i, j, n = i[some], j[some], float(len(far))
        more = np.stack([(i + 0.5) * lens.w / n, (j + 0.5) * lens.h / n, far[j, i] / 1000.0], 1)
        got = _fit(deep, lens, np.concatenate([np.asarray(marks, np.float32).reshape(-1, 3)[:100], more]), stuck)
    if known.mean() < 0.05:
        return got
    rays = lens.rays(_centers(lens)).reshape(KEPT, KEPT, 3)
    s = Shape()
    if got is None:
        s.z, s.floor = np.full((KEPT, KEPT), np.nan, np.float32), np.zeros((KEPT, KEPT), bool)
    else:
        # Where the two meet there must be no step
        both = known & np.isfinite(got.z)
        r = np.where(both, np.log(real / np.where(both, got.z, 1.0) + 1e-9), 0).clip(-0.5, 0.5).astype(np.float32)
        up, down = cv2.GaussianBlur(r, (0, 0), 5.0), cv2.GaussianBlur(both.astype(np.float32), (0, 0), 5.0)
        s.z, s.floor = np.where(got.floor, got.z, got.z * np.exp(up / (down + 0.05))).astype(np.float32), got.floor.copy()
    high = lens.high + rays[..., 2] * real
    s.z = np.where(known, real, s.z)
    s.floor = np.where(known, high < 0.04 + 0.01 * real ** 2, s.floor)
    with np.errstate(divide="ignore", invalid="ignore"):
        s.z = np.where(known & s.floor & (rays[..., 2] < -0.05), -lens.high / rays[..., 2], s.z).astype(np.float32)       # flat is flat
    s.firm, s.real = True, known
    return s


def _fit(deep, lens, marks, stuck=None):
    """Distances for the network's answer. marks: [(x, y, distance along the axis)] that were measured. A Shape, or None if too little agrees."""
    d = np.asarray(deep, np.float32)
    if not np.isfinite(d).all() or d.std() < 1.0:
        return None
    d = d / 1000.0
    rays = lens.rays(_centers(lens)).reshape(KEPT, KEPT, 3)
    q = -rays[..., 2] / lens.high                       # 1 / distance, if it were floor
    seen = np.ones((KEPT, KEPT), bool)
    if stuck is not None:
        seen = cv2.resize(stuck.astype(np.uint8), (KEPT, KEPT), interpolation=cv2.INTER_NEAREST) == 0
    low = seen & (q > 1 / FAR_M)
    part = np.zeros_like(low)
    part[2::4, 2::4] = True
    fd, fq = d[low & part], q[low & part]
    marks = np.asarray(marks, np.float32).reshape(-1, 3)
    marks = marks[(marks[:, 2] > 0.25) & (marks[:, 2] < 12)]
    md, mq = _pick(d, marks, lens), 1 / np.maximum(marks[:, 2], 0.1)
    if len(marks) > 400:
        some = np.linspace(0, len(marks) - 1, 400).astype(int)
        md, mq = md[some], mq[some]
    share = low.mean()
    trust = min(1.5, len(md) / 25.0)

    def off(a, b):
        f, m = np.outer(a, fd) + b[:, None] - fq, np.outer(a, md) + b[:, None] - mq
        return f, m, np.abs(f) < 0.06 * fq + 0.01, f < -0.12 * fq - 0.02, np.abs(m) < 0.12 * mq + 0.01

    def score(a, b):
        """Much of what may be floor should be floor, nothing can be below it, and what was measured should be where it is."""
        _, _, on, under, good = off(a, b)
        usual = 0.4 * np.maximum(0, np.abs(np.log(a / USUAL[0])) - 0.5) + 0.8 * np.maximum(0, np.abs(b - USUAL[1]) - 0.2)
        return (on.mean(1) - 2.0 * under.mean(1) if len(fd) else 0) * min(1.0, share * 3) + (trust * good.mean(1) if len(md) else 0) - usual
    rnd = np.random.RandomState(1)
    x, y = [], []
    for v, w, n in ((fd, fq, 400), (md, mq, 250)):
        if len(v) >= 6:
            i, k = rnd.randint(0, len(v), n), rnd.randint(0, len(v), n)
            x.append(np.stack([v[i], v[k]], 1))
            y.append(np.stack([w[i], w[k]], 1))
    if len(fd) >= 6 and len(md) >= 6:
        i, k = rnd.randint(0, len(fd), 250), rnd.randint(0, len(md), 250)
        x.append(np.stack([fd[i], md[k]], 1))
        y.append(np.stack([fq[i], mq[k]], 1))
    if not x:
        return None
    x, y = np.concatenate(x), np.concatenate(y)
    ok = np.abs(x[:, 0] - x[:, 1]) > 0.08
    a = (y[ok, 0] - y[ok, 1]) / (x[ok, 0] - x[ok, 1])
    b = y[ok, 0] - a * x[ok, 0]
    ok = (a > 0.2) & (a < 4) & (b > -0.5) & (b < 1.2)
    a, b = a[ok], b[ok]
    if not len(a):
        return None
    i = int(np.argmax(score(a, b)))
    a, b = a[i:i + 1], b[i:i + 1]
    for _ in range(4):                                  # all that agree have a say
        _, _, on, _, good = off(a, b)
        v, w = np.concatenate([fd[on[0]], md[good[0]]]), np.concatenate([fq[on[0]], mq[good[0]]])
        k = np.concatenate([1 / fq[on[0]], max(1.0, 3 * trust) * np.sqrt(max(1.0, on.sum() / max(1.0, float(len(md))))) / mq[good[0]]])
        if len(v) < 12:
            break
        m = np.stack([v, np.ones(len(v))], 1) * k[:, None]
        new = np.linalg.solve(m.T.dot(m) + np.eye(2) * 1e-6, m.T.dot(w * k))
        if new[0] <= 0.2 or score(new[:1], new[1:])[0] < score(a, b)[0] - 0.03:
            break
        a, b = new[:1], new[1:]
    _, _, on, under, good = off(a, b)
    ground = on.mean() * share if len(fd) else 0.0
    if under.mean() > 0.3 if len(fd) else False:
        return None
    if ground < 0.12 and not (good.sum() >= 12 and good.mean() > 0.5):
        return None
    inv = a[0] * d + b[0]
    if good.sum() >= 8:                                 # bend it a little to what was measured near by
        r = np.log(mq[good[0]] / np.maximum(a[0] * md[good[0]] + b[0], 1e-3))
        at = marks if len(marks) <= 400 else marks[some]
        px, py = (at[good[0], 0] * KEPT / lens.w), (at[good[0], 1] * KEPT / lens.h)
        up, down = np.zeros((KEPT, KEPT), np.float32), np.zeros((KEPT, KEPT), np.float32)
        cell = np.clip(py.astype(int), 0, KEPT - 1), np.clip(px.astype(int), 0, KEPT - 1)
        np.add.at(up, cell, np.clip(r, -0.2, 0.2))
        np.add.at(down, cell, 1.0)
        up, down = [cv2.GaussianBlur(g, (0, 0), 9.0) * 2 * math.pi * 81 for g in (up, down)]
        inv = inv * np.exp(up / (down + 2.0))
    s = Shape()
    z = 1 / np.maximum(inv, 1e-3)
    high = lens.high + rays[..., 2] * z
    s.floor = (q > 0.02) & (high < 0.05 + 0.03 * np.minimum(z, 1 / np.maximum(q, 1e-3)))
    z = np.where(s.floor, 1 / np.maximum(q, 1e-3), z)   # nothing is below the floor
    z[(z > FAR_M * 1.6) | ~seen] = np.nan
    s.z = z.astype(np.float32)
    s.firm, s.real = bool(good.sum() >= 12), None
    return s


# ------------------------------------------------------------- one surface

class Piece(object):
    """The corners of a view's surface on the map, and which are worth drawing."""
    __slots__ = ("n", "pose", "lens", "shape", "at", "place", "z", "cost", "use", "stands", "color", "whole", "rays", "deep", "held")

    def lay(self):
        """Put the corners where their distances say."""
        import stitch
        d = self.rays * np.nan_to_num(self.z)[:, None]
        self.place = np.concatenate([stitch.where(self.pose, d[:, :2] + (self.lens.side, self.lens.ahead)), d[:, 2:] + self.lens.high], 1)
        g = np.where(self.use, self.z, 1e3).reshape(TALL, WIDE).astype(np.float32)
        self.whole = (cv2.dilate(g, np.ones((3, 3), np.uint8)) / cv2.erode(g, np.ones((3, 3), np.uint8)) < 1 + 2.5 * STEP).ravel() & self.use
        self.deep = cv2.resize(np.where(self.use, self.z, np.nan).reshape(TALL, WIDE).astype(np.float32), (KEPT, KEPT), interpolation=cv2.INTER_NEAREST)


def _piece(v, lens, shape, color, sure):
    """color: the photo, TILE_H x TILE_W."""
    p = Piece()
    p.n, p.pose, p.lens, p.shape = v.n, v.pose, lens, shape
    j, i = np.mgrid[0:TALL, 0:WIDE].astype(np.float32)
    p.at = np.stack([(i.ravel() + 0.5) * lens.w / WIDE, (j.ravel() + 0.5) * lens.h / TALL], 1)
    p.z = _pick(shape.z, p.at, lens)
    p.rays = lens.rays(p.at)
    p.stands = ~_pick(shape.floor, p.at, lens)
    edge = np.minimum(np.minimum(p.at[:, 0], lens.w - p.at[:, 0]) / lens.w, np.minimum(p.at[:, 1], lens.h - p.at[:, 1]) / lens.h)
    p.use = np.isfinite(p.z) & (p.z < FAR_M) & (p.rays[:, 2] * np.nan_to_num(p.z) + lens.high < HIGH_M) & (edge > 0.025)      # the network is wrong along the edges
    p.lay()
    p.cost = np.nan_to_num(p.z) * sure
    p.held = _pick(shape.real, p.at, lens) if shape.real is not None else np.zeros(WIDE * TALL, bool)
    y, x = np.clip((p.at[:, 1] * TILE_H / lens.h).astype(int), 0, TILE_H - 1), np.clip((p.at[:, 0] * TILE_W / lens.w).astype(int), 0, TILE_W - 1)
    p.color = cv2.blur(color, (5, 5))[y, x].astype(np.float32)
    return p


def _compare(a, b, sure):
    """What a says about the corners of b: (which it covers better or looks through, [brightness of b / a] or None)."""
    c, s, dx, dy = math.cos(a.pose[2]), math.sin(a.pose[2]), b.place[:, 0] - a.pose[0], b.place[:, 1] - a.pose[1]
    q = np.stack([dx * c - dy * s, dx * s + dy * c, b.place[:, 2]], 1)
    p, front = a.lens.pixels(q)
    m = 0.015 * a.lens.w
    ok = b.use & front & (p[:, 0] > m) & (p[:, 1] > m) & (p[:, 0] < a.lens.w - m) & (p[:, 1] < a.lens.h - m)
    if ok.sum() < 20:
        return None, None
    i = np.nonzero(ok)[0]
    z = a.lens.depth(q[i])
    there, fine = _pick(a.deep, p[i], a.lens), a.whole[(p[i, 1] * TALL / a.lens.h).astype(int) * WIDE + (p[i, 0] * WIDE / a.lens.w).astype(int)]
    with np.errstate(invalid="ignore"):
        before = z < there * 1.12 + 0.1
        better = fine & before & (z * sure < b.cost[i])
        same = fine & (np.abs(z - there) < 0.06 * there + 0.04)
    out = np.zeros(len(b.use), bool)
    out[i[better]] = True
    tone = None
    if same.sum() >= 40:
        k = i[same]
        x, y = (p[k, 0] * WIDE / a.lens.w).astype(int), (p[k, 1] * TALL / a.lens.h).astype(int)
        ca, cb = a.color[np.clip(y, 0, TALL - 1) * WIDE + np.clip(x, 0, WIDE - 1)], b.color[k]
        ok = (ca.min(1) > 12) & (cb.min(1) > 12) & (ca.max(1) < 245) & (cb.max(1) < 245)
        if ok.sum() >= 30:
            tone = np.median(np.log(cb[ok] / ca[ok]), 0), min(1.0, ok.sum() / 300.0)
    return out, tone


def _seen_by(p, o):
    """Where the corners of the piece o are in the picture of p: (number of p's corner, distance from p, distance p believes, place in the picture)."""
    k = o.use & o.whole
    q = o.place[k]
    c, s, dx, dy = math.cos(p.pose[2]), math.sin(p.pose[2]), q[:, 0] - p.pose[0], q[:, 1] - p.pose[1]
    q = np.stack([dx * c - dy * s, dx * s + dy * c, q[:, 2]], 1)
    at, front = p.lens.pixels(q)
    x, y = (at[:, 0] * WIDE / p.lens.w).astype(int), (at[:, 1] * TALL / p.lens.h).astype(int)
    ok = front & (at[:, 0] >= 0) & (at[:, 1] >= 0) & (x < WIDE) & (y < TALL)
    i = y[ok] * WIDE + x[ok]
    z, at = p.lens.depth(q[ok]), at[ok]
    ok = p.use[i] & (z > 0.25)
    return i[ok], z[ok], p.z[i[ok]], at[ok]


def _sizes(pieces, near, stop):
    """[how many times farther away than believed all of it is] for each piece, or None if it was stopped. Small and close looks just like
    large and far away in one photo. Several that see the same place tell which of them is wrong: the one that most others contradict."""
    pairs = []
    for b, p in enumerate(pieces):
        for a in near[b]:
            if stop():
                return None
            _, z, mine, _ = _seen_by(p, pieces[a])
            if len(z) < 60:
                continue
            r = np.log(z / np.maximum(mine, 0.05))
            m = float(np.median(r))
            if np.median(np.abs(r - m)) < 0.2:          # else one looks past what the other sees
                pairs.append((a, b, m, min(1.0, len(z) / 400.0)))
    n = len(pieces)
    s, held = np.zeros(n), np.array([p.held.mean() > 0.2 for p in pieces])
    if not pairs:
        return np.ones(n)
    a, b, r, w = [np.array(k) for k in zip(*pairs)]
    for _ in range(25):                                 # least sum of what is off, not of its square: a wrong one can't pull the others along
        k = w / np.maximum(np.abs(s[b] - s[a] - r), 0.03)
        own = np.where(held, 50.0, 0.5) / np.maximum(np.abs(s), 0.03)          # what was measured has the right size
        h, g = np.diag(own), np.zeros(n)
        np.add.at(h, (a, a), k)
        np.add.at(h, (b, b), k)
        np.add.at(h, (a, b), -k)
        np.add.at(h, (b, a), -k)
        np.add.at(g, b, k * r)
        np.add.at(g, a, -k * r)
        s = np.linalg.solve(h, g)
    many = np.bincount(np.concatenate([a, b]), minlength=n)
    return np.exp(np.where(many >= 4, s, 0.0))          # two others at least


def _right_size(pieces, near, again, stop):
    """Those that are much too small or too large are fitted anew to what the others see there. (The numbers of those that still
    don't fit: they aren't drawn, of those that do now). again(k, marks) -> a new piece, or None."""
    f = _sizes(pieces, near, stop)
    if f is None:
        return None
    odd = [k for k in range(len(pieces)) if abs(math.log(f[k])) > ODD]
    left, better = set(), set()
    for k in odd:
        if stop():
            return None
        marks = [np.concatenate([at, z[:, None]], 1) for _, z, _, at in (_seen_by(pieces[k], pieces[a]) for a in near[k] if a not in odd) if len(z) >= 60]
        new = again(k, np.concatenate(marks)) if marks else None
        if new is None:
            left.add(k)
            continue
        old, pieces[k] = pieces[k], new
        off = [np.median(np.log(z / np.maximum(mine, 0.05))) for _, z, mine, _ in (_seen_by(new, pieces[a]) for a in near[k] if a not in odd) if len(z) >= 60]
        if not off or abs(np.median(off)) > ODD:
            pieces[k] = old
            left.add(k)
        else:
            better.add(k)
    if odd:
        print("[relief] %d of %d photos had the wrong size (%s), %d of them are left out" % (len(odd), len(pieces), ", ".join("%.2f" % f[k] for k in odd[:8]), len(left)))
    return left, better


def _agree(pieces, near, stop, rounds=4):
    """Bend the distances of all views a little, until they agree about what several of them see. Floor stays where it is."""
    size = (TALL, WIDE)
    for _ in range(rounds):
        up, down = [np.zeros(size, np.float32) for _ in pieces], [np.zeros(size, np.float32) for _ in pieces]
        for b, p in enumerate(pieces):
            if stop():
                return
            c, s = math.cos(p.pose[2]), math.sin(p.pose[2])
            for a in near[b]:
                o = pieces[a]
                k = o.use & o.whole
                q = o.place[k]
                dx, dy = q[:, 0] - p.pose[0], q[:, 1] - p.pose[1]
                q = np.stack([dx * c - dy * s, dx * s + dy * c, q[:, 2]], 1)
                at, front = p.lens.pixels(q)
                x, y = (at[:, 0] * WIDE / p.lens.w).astype(int), (at[:, 1] * TALL / p.lens.h).astype(int)
                ok = front & (at[:, 0] >= 0) & (at[:, 1] >= 0) & (x < WIDE) & (y < TALL)
                if ok.sum() < 20:
                    continue
                x, y = x[ok], y[ok]
                i = y * WIDE + x
                z = p.lens.depth(q[ok])
                r = np.log(np.maximum(z, 0.05) / np.where(p.use[i], p.z[i], 1.0))
                good = p.use[i] & p.whole[i] & (np.abs(r) < 0.3)
                w = np.where(o.stands[k][ok], 1.0, 0.5) / np.maximum(o.cost[k][ok], 0.3) * (1 - np.abs(r) / 0.3)
                np.add.at(up[b], (y[good], x[good]), (w * r)[good])
                np.add.at(down[b], (y[good], x[good]), w[good])
        for p, u, d in zip(pieces, up, down):
            own = (1 / np.maximum(p.cost, 0.3)).reshape(size) * np.where(p.held, 30.0, np.where(p.stands, 0.7, 6.0)).reshape(size)
            u, d = cv2.GaussianBlur(u, (0, 0), 2.5), cv2.GaussianBlur(d + own.astype(np.float32), (0, 0), 2.5)
            f = np.exp(np.where(p.stands, (u / np.maximum(d, 1e-6)).ravel(), 0.0))
            p.z = (p.z * f).astype(np.float32)
            p.lay()


def _denied(a, b):
    """Parts of b's picture, TALL x WIDE, where it looks through something that a saw from closer by."""
    pick = a.whole & a.stands
    q = a.place[pick]
    c, s, dx, dy = math.cos(b.pose[2]), math.sin(b.pose[2]), q[:, 0] - b.pose[0], q[:, 1] - b.pose[1]
    q = np.stack([dx * c - dy * s, dx * s + dy * c, q[:, 2]], 1)
    p, front = b.lens.pixels(q)
    ok = front & (p[:, 0] > 0) & (p[:, 1] > 0) & (p[:, 0] < b.lens.w) & (p[:, 1] < b.lens.h)
    if ok.sum() < 20:
        return None
    z = b.lens.depth(q[ok])
    p = p[ok]
    with np.errstate(invalid="ignore"):
        hit = (z < 0.8 * _pick(b.deep, p, b.lens) - 0.1) & (a.cost[pick][ok] < 0.9 * _pick(b.cost.reshape(TALL, WIDE).repeat(KEPT // WIDE, 1)[(np.arange(KEPT) * TALL) // KEPT], p, b.lens))
    if hit.sum() < 6:
        return None
    n = np.zeros((TALL, WIDE), np.float32)
    np.add.at(n, ((p[hit, 1] * TALL / b.lens.h).astype(int), (p[hit, 0] * WIDE / b.lens.w).astype(int)), 1.0)
    return cv2.blur(n, (3, 3)) * 9 >= 3


def _corners():
    n = np.arange(WIDE * TALL).reshape(TALL, WIDE)
    a, b, c, d = n[:-1, :-1].ravel(), n[:-1, 1:].ravel(), n[1:, 1:].ravel(), n[1:, :-1].ravel()
    return np.concatenate([np.stack([a, d, c], 1), np.stack([a, c, b], 1)])     # turned so that they face the camera


def _tones(n, pairs):
    """Brightness for n views (b, g, r as logarithms), so that pairs [(a, b, log b / a, weight)] look alike and all together stay as they are."""
    h, g = np.eye(n) * 0.15, np.zeros((n, 3))
    for a, b, r, w in pairs:
        r = np.clip(r, -0.9, 0.9)
        h[a, a] += w
        h[b, b] += w
        h[a, b] -= w
        h[b, a] -= w
        g[a] += w * r
        g[b] -= w * r
    return np.clip(np.linalg.solve(h, g), -0.7, 0.7)


def _cast(photos, tones):
    """The color that lies over all photos together, as logarithms to take off, if it is more than a room has by itself: a camera whose
    white balance is wrong makes everything yellow, and comparing photos with each other doesn't show that."""
    c = np.median([np.log(np.maximum(1.0, p.reshape(-1, 3).mean(0))) + t for p, t in zip(photos, tones)], 0)
    c = c - c.mean()
    return c - np.clip(c, -CAST, CAST)


def build(st, stop=lambda: False, only=None, beside=()):
    """All surfaces of a map, or only those of some views, with others beside them to compare with: {"tones": {view: (b, g, r)}, "wrong": {view: what in its picture another one denies}, "mesh": bytes, "sheet": JPEG, "corners": how many} or None if there is none or it was stopped.
    mesh: number of corners, number of triangles (uint32); corners x, y, z in cm and place in the sheet in 1/16384 (int16 x 5, then one of padding if odd); triangles (uint32 x 3)."""
    unplaced = st.unplaced() if hasattr(st, "unplaced") else ()
    with st.lock:
        views = [v for v in st.views if v.deep is not None and v.jpeg and v.n not in unplaced and (only is None or v.n in only or v.n in beside)]
        firm = set(n for l in st.links if l[4] != "moves" for n in l[:2])
    pieces, photos, sure, of = [], [], [], []
    for v in views:
        if stop():
            return None
        shape = st.shape_of(v)
        if shape is None:
            continue
        img = cv2.resize(st._picture(v), (TILE_W, TILE_H), interpolation=cv2.INTER_AREA)
        sure.append((1.0 if v.n in firm else 1.6) * (1.0 if shape.firm else 1.15) * (0.7 if shape.real is not None else 1.0))
        pieces.append(_piece(v, st._lens(v), shape, img, sure[-1]))
        photos.append(img)
        of.append(v)
    if not pieces:
        return None
    pos = np.array([p.pose for p in pieces])
    near = []
    for b in range(len(pieces)):
        d = np.hypot(pos[:, 0] - pos[b, 0], pos[:, 1] - pos[b, 1])
        near.append([a for a in np.argsort(d)[:40] if a != b and d[a] < FAR_M])

    def again(k, marks):
        shape = fit(of[k].deep, pieces[k].lens, marks, of[k].stuck)
        return shape and _piece(of[k], pieces[k].lens, shape, photos[k], sure[k])
    got = _right_size(pieces, [n[:14] for n in near], again, stop)
    if got is None:
        return None
    left, wrong = got[0], {}
    for k in left | got[1]:                             # what it took for floor isn't: that goes by the wrong size
        wrong[pieces[k].n] = np.ones((TALL, WIDE), bool) if k in left else pieces[k].stands.reshape(TALL, WIDE).copy()
    fixed = set(pieces[k].n for k in got[1])
    if left:                                            # nor do they tell the others anything
        pick = [k for k in range(len(pieces)) if k not in left]
        new = dict((k, i) for i, k in enumerate(pick))
        near = [[new[a] for a in near[k] if a in new] for k in pick]
        pieces, photos, sure = [[l[k] for k in pick] for l in (pieces, photos, sure)]
        if not pieces:
            return None
    _agree(pieces, [n[:14] for n in near], stop)
    gone, pairs = [np.zeros(WIDE * TALL, bool) for _ in pieces], []
    for b, p in enumerate(pieces):
        if stop():
            return None
        for a in near[b]:
            out, tone = _compare(pieces[a], p, sure[a])
            if out is not None:
                gone[b] |= out
                no = _denied(pieces[a], p)
                if no is not None:
                    wrong[p.n] = wrong.get(p.n, False) | no
                    gone[b] |= no.ravel()
            if tone is not None:
                pairs.append((a, b) + tone)
    tones = _tones(len(pieces), pairs)
    tones = np.exp(tones - _cast(photos, tones))
    tri, all_ = _corners(), [_corners()[:0] for _ in pieces]
    for k, p in enumerate(pieces):
        if only is not None and p.n not in only:
            continue
        z = np.where(p.use, p.z, 1e3)[tri]
        with np.errstate(invalid="ignore"):
            ok = p.use[tri].all(1) & (z.max(1) / z.min(1) < 1 + STEP * (128.0 / WIDE) ** 0.5) & p.stands[tri].any(1) & (p.place[:, 2][tri].max(1) > 0.12)
            # Whole parts are left out, not single corners, and they may lie over each other a little: else there are cracks
            left = cv2.erode(cv2.medianBlur(gone[k].reshape(TALL, WIDE).astype(np.uint8), 5), np.ones((3, 3), np.uint8)).ravel() > 0
            ok &= ~left[tri].any(1)
            if p.n in wrong and p.n not in fixed and (wrong[p.n].ravel() & p.use).sum() > 0.4 * max(1, p.use.sum()):
                continue                                # the others say that most of it is not so
        all_[k] = _whole(tri[ok])
    order = np.argsort([-len(t) for t in all_], kind="mergesort")[:MOST]
    size = SHEET if only is None else SHEET // 2
    sheet, corners, faces, n = np.zeros((SHEET, size, 3), np.uint8), [], [], 0
    across = size // TILE_W
    for slot, k in enumerate(order):
        t, p = all_[k], pieces[k]
        if not len(t):
            break
        x0, y0 = slot % across * TILE_W, slot // across * TILE_H
        sheet[y0:y0 + TILE_H, x0:x0 + TILE_W] = np.clip(photos[k] * tones[k], 0, 255)
        used, new = np.unique(t, return_inverse=True)
        uv = (p.at[used] / (p.lens.w, p.lens.h) * (TILE_W, TILE_H) + (x0, y0)) / (size, SHEET) * 16384
        corners.append(np.concatenate([np.clip(p.place[used] * 100, -32000, 32000), uv], 1).round().astype("<i2"))
        faces.append(new.reshape(-1, 3) + n)
        n += len(used)
    out = {"tones": dict((p.n, tuple(float(x) for x in t)) for p, t in zip(pieces, tones)), "wrong": wrong, "mesh": None, "sheet": None, "corners": n}
    if n:
        c, f = np.concatenate(corners), np.concatenate(faces).astype("<u4")
        rows = (int(sum(len(t) > 0 for t in all_)) - 1) // across + 1
        high = 2 ** int(math.ceil(math.log(max(1, min(SHEET, rows * TILE_H)), 2)))
        c[:, 4] = np.round(c[:, 4] * (SHEET / float(high)))
        body = c.tobytes()
        out["mesh"] = struct.pack("<II", n, len(f)) + body + b"\0" * (-len(body) % 4) + f.tobytes()
        out["sheet"] = cv2.imencode(".jpg", sheet[:high], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return out


def _whole(t):
    """Without crumbs: triangles that hang together with only a few others."""
    if not len(t):
        return t
    pic = np.zeros((TALL, WIDE), np.uint8)
    pic.ravel()[np.unique(t)] = 1
    pic = cv2.morphologyEx(pic, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8))          # nor strips
    n, mark, stats, _ = cv2.connectedComponentsWithStats(pic, connectivity=4)
    big = stats[:, cv2.CC_STAT_AREA] >= 40
    big[0] = False
    return t[big[mark.ravel()[t]].all(1)]


def apart(st, stop, only=None, beside=()):
    """build(), in the other process."""
    pack = Pack(st, only, beside)
    return APART.call(("build", pack, _never, only, beside), stop) if pack.views else None


def _never():
    return False


class Relief(object):
    """The surfaces of the map that he uses, made in the background while somebody looks at the page: "whole" is all of it, "fresh" the
    newest photos, which are not in there yet. So the page can show the place growing while he drives."""

    def __init__(self):
        self.lock = threading.Lock()
        self.forget()

    def forget(self):
        self.key, self.files, self.versions = None, {}, {}      # which map; "whole" / "fresh" -> (mesh, sheet); -> number
        self.inside, self.shown, self.made = set(), set(), None  # views in the whole, and in the fresh part; what the whole was made of
        self.mark = None                                        # the same as a number that also holds after a restart, see _mark()
        self.asked, self.at = 0.0, 0.0

    def state(self, st):
        """For the page. Asking keeps it up to date."""
        self.asked = time.monotonic()
        todo = sum(1 for v in list(st.views) if v.deep is None and v.jpeg)
        mine = self.key is st.key
        return {"v": self.versions.get("whole") if mine else None, "fresh": self.versions.get("fresh") if mine else None, "todo": todo, "note": NET.note}

    def _put(self, name, got):
        with self.lock:
            if got and got["mesh"]:
                self.files[name] = got["mesh"], got["sheet"]
                self.versions[name] = max(int(time.time() * 100), (self.versions.get(name) or 0) + 1)
            else:
                self.files.pop(name, None)
                self.versions.pop(name, None)

    @staticmethod
    def _mark(st, views):
        """What the surfaces of these views depend on: which ones are shown, where they lie, and how their cameras sit."""
        off, views = st.unplaced(), [v for v in views if v.deep is not None]
        text = "\n".join("%d %d %r" % (v.n, v.n in off, st._lens(v).key) for v in views)
        return hashlib.sha1(text.encode("utf-8")).hexdigest(), np.array([v.pose for v in views], float).reshape(-1, 3)

    def _as_made(self, mark):
        """Whether they are still the ones that the whole was made of, and lie where they lay."""
        if self.mark is None or self.mark[0] != mark[0] or self.mark[1].shape != mark[1].shape:
            return False
        d = np.abs(self.mark[1] - mark[1])
        return not len(d) or d[:, :2].max() < 0.01 and np.minimum(d[:, 2], abs(2 * math.pi - d[:, 2])).max() < 0.004

    def _save(self, st, views, got):
        """Beside the photos: so after a restart the map is there at once, instead of being worked out from all photos again."""
        if not got or not got["mesh"] or not os.path.isdir(st.folder):
            return
        old = [v for v in views if v.deep is not None]
        path, wrong = os.path.join(st.folder, "whole.npz"), got["wrong"]
        arrays = dict(("wrong_%d" % n, m) for n, m in wrong.items())
        arrays.update(mesh=np.frombuffer(got["mesh"], np.uint8), sheet=np.frombuffer(got["sheet"], np.uint8), mark=np.array(self.mark[0]),
                      inside=np.array([v.n for v in old], int), poses=self.mark[1],
                      toned=np.array(sorted(got["tones"]), int), tones=np.array([got["tones"][n] for n in sorted(got["tones"])], float))
        with open(path + ".tmp", "wb") as f:
            np.savez(f, **arrays)
        if st.key is self.key:                  # not emptied meanwhile
            os.replace(path + ".tmp", path)
        else:
            os.remove(path + ".tmp")

    def _load(self, st):
        try:
            with np.load(os.path.join(st.folder, "whole.npz"), allow_pickle=False) as z:
                inside, poses = z["inside"].tolist(), z["poses"]
                now = dict((v.n, v.pose) for v in list(st.views))
                same = sum(n in now and math.hypot(now[n][0] - p[0], now[n][1] - p[1]) < 0.5 for n, p in zip(inside, poses))
                if not inside or same < 0.8 * len(inside):
                    return
                got = {"mesh": z["mesh"].tobytes(), "sheet": z["sheet"].tobytes()}
                tones = dict(zip(z["toned"].tolist(), map(tuple, z["tones"].tolist())))
                wrong, mark = dict((int(k[6:]), z[k]) for k in z.files if k.startswith("wrong_")), str(z["mark"])
        except (OSError, IOError, ValueError, KeyError, EOFError, zipfile.BadZipFile) as e:
            if os.path.exists(os.path.join(st.folder, "whole.npz")):
                print("[relief] the saved surfaces could not be read: %r" % e)
            return
        st.set_seen(tones, wrong)
        self._put("whole", got)
        self.inside, self.mark = set(inside), (mark, poses)

    def step(self, st, stop, still=True):
        """One bit of work: a photo, the newest ones, or the surfaces of all. True if there was any. still: nobody moves him."""
        if self.key is not st.key:
            with self.lock:
                self.forget_but_asked()
                self.key = st.key
            self._load(st)
        looked = time.monotonic() - self.asked < 20
        views = list(st.views)
        todo = [v for v in views if v.deep is None and v.jpeg]
        fresh = set(v.n for v in views if v.deep is not None and v.jpeg) - self.inside
        if looked and fresh - self.shown and len(fresh) <= FRESH:       # first show what is known, then learn more
            around = [v for v in views if v.n in self.inside]
            last = [v.pose for v in views if v.n in fresh][-1]
            around = sorted(around, key=lambda v: math.hypot(v.pose[0] - last[0], v.pose[1] - last[1]))[:6]
            got = apart(st, stop, fresh, set(v.n for v in around))
            if got is None and stop():
                return True
            self._put("fresh", got)
            self.shown = fresh
            return True
        if todo:
            got = NET.near(st._picture(todo[-1]))
            if got is not None:
                st.set_depth(todo[-1], got)
                if looked and (still or len(fresh) < FRESH):
                    return True
            elif not fresh:
                return False
        else:
            NET.rest()
            if still:
                st.redraw()                                 # the floor, without what stands on it
        now = (st.version, len(fresh) + len(self.inside))
        if self.made == now or not looked or not (still or len(fresh) > FRESH) or time.monotonic() - self.at < (4 if not todo else 15):
            return False
        mark = self._mark(st, views)
        if not fresh and self._as_made(mark):     # only something about the floor has changed, or he was off meanwhile
            self.made = now
            return False
        got = apart(st, stop)
        self.at = time.monotonic()
        if got is None and stop():
            return True
        if got:
            st.set_seen(got["tones"], got["wrong"])
        self._put("whole", got)
        self._put("fresh", None)
        self.inside, self.shown = set(v.n for v in views if v.deep is not None), set()
        self.made, self.mark = (st.version, len(self.inside)), mark
        try:
            self._save(st, views, got)
        except (OSError, IOError) as e:
            print("[relief] could not save the surfaces: %s" % e)
        return True

    def forget_but_asked(self):
        asked = self.asked
        self.forget()
        self.asked = asked


RELIEF = Relief()
