"""The shape of what is in his photos, so that the map shows walls and furniture and not only a floor.

A small network (MiDaS v2.1 small, github.com/isl-org/MiDaS, MIT license, 66 MB, fetched once) tells for every part of a photo
whether it is nearer or farther than the rest. It runs on his own processor, about once for each photo that he keeps. It does not
know any distances. Those come from what he has measured: landmarks seen from two places, and the floor, which is as far below
the camera as it is mounted. fit() finds the scale that agrees with both, and a photo without enough of either gets no shape.

From that:
  - only what really is floor is laid flat. What stands on it used to be smeared over the floor behind it.
  - one wall is drawn around all that he can look through, as all photos and the laser scanner together say, and the photos are put on that. A surface for
    each photo looked like shards: one photo's distances are wrong by a tenth and more, and no two of them met.
  - where his laser map (walls.py) has something, that says where the wall is, and it is drawn straight. Only what the laser hasn't seen goes by the photos.
  - photos of the same spot get the same brightness and color.
This is for looking at, and for a cleaner floor. What he steers by (near.py) is still only what was measured directly.
Python 3.6, OpenCV 4.1.1. Test: test_relief.py
"""
import hashlib
import math
import os
import pickle
import select
import shutil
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
DOWN = 0.17                     # a camera that looks so much (sine) farther down than the others is for the floor: its photos were put up on the walls
FAR_M, HIGH_M = 6.0, 2.3        # farther or higher than this is not shown: a ceiling would cover the room
USUAL = (0.9, 0.28)             # 1 / distance = this * answer / 1000 + that, for 78 photos of a room with measured distances; it varies by half
ODD = 0.26                      # a photo in which everything is this much larger or smaller (as a logarithm) than in the others has the wrong size
STEP = 0.08                     # neighbouring corners whose distance differs by more than this share don't belong together
FREE_MB = 650                   # memory that must still be free after relief starts; on the TX1 it takes about 235-260 MB and up to 62% CPU
DEFAULT_MB = 260                # what it is expected to take until its own memory has been measured
STOP_MB = 400                   # a running worker stops when free memory falls below this
QUIET_S = 60.0                  # seconds without driving, open driving controls, drive_to or seek before it may start
CAST = 0.12                     # so much bluer, greener or redder than gray, as a logarithm, all photos together may be
FRESH = 12                      # photos that are shown before they are fitted in with all the others
TILE_W, TILE_H, SHEET = 256, 192, 2048
SHOWN_W, SHOWN_H = 340, 255     # so large a photo is on the sheet
CELL = 0.06                     # of the plan of where something stands
LEVELS = tuple(0.2 + 0.25 * k for k in range(7))      # heights at which it is asked whether something stands there
WALL_STEP, HIGH_STEP = 0.06, 0.1        # a bit of wall
STEEP, DOUBT = 1.0, 0.05         # how much a vote counts against the length of a wall, and how much it takes to call a place free
START_M = 1.0                   # a camera doesn't see the floor closer than this
ALIKE = 0.7                     # how much it counts that the bits beside it show the same photo
WORTH = 0.001                   # of all walls: how much better they must look for one more photo
LONGEST_S, AGAIN_S = 1800.0, 60.0      # a TX1 that also trains needs minutes for 300 photos
ALONE = 0.1                     # square metres: what stands by itself and is smaller is not drawn
STRAIGHT_M, LONG_M, SQUARE = 0.1, 0.5, math.radians(12)     # walls by his laser map: bends smaller than this are none; how long a straight piece is; so nearly square is square
BARE_M = 0.5                    # so high at least is what the laser has seen
ROUGH_M = 0.6                   # where his laser map has nothing the line is only guessed from photos: bends smaller than this are left out there
NARROW_M = 0.4                  # a narrower strip of a photo that stands by itself shows nothing anybody would recognize
SMALL = 0.8                     # square metres: what stands by itself and is no larger is no piece of a wall, and is only drawn as high as it is seen
LOOK = "walls 3"                # how surfaces are made. Those that were made in another way are made anew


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


class Gate(object):
    """The walls are drawn only while he is idle, has room in memory, and has new pictures for them."""

    def __init__(self):
        self.enabled = False
        self.clock = time.monotonic
        self.last, self.last_why = None, ""
        self.thread = None
        self.pending = 0
        self.reason = "no new wall pictures waiting"
        self.samples, self.sum, self.peak, self.now_mb, self.sampled_at = 0, 0.0, None, None, 0.0
        self.mem_lock = threading.Lock()

    def enable(self, watch=True):
        self.enabled = True
        if watch and self.thread is None:
            import motion_priority
            motion_priority.ON_DRIVE[0] = self.note
            self.thread = threading.Thread(target=self._watch, name="relief-watch", daemon=True)
            self.thread.start()

    def note(self, why):
        self.last, self.last_why = self.clock(), why

    def activity(self):
        """What keeps him from being idle now, or ""."""
        mods = sys.modules
        rs = mods.get("robot_service")
        svc = getattr(rs, "SERVICE", None) if rs is not None else None
        sk = getattr(mods.get("seek"), "SEEK", None)
        if sk is not None and sk.busy():
            return "he is looking for something"
        dr = getattr(mods.get("drive_to"), "DRIVE", None)
        if dr is not None and dr.state == "going":
            return "he is driving to a place"
        if svc is not None:
            if getattr(svc, "planning", False) or getattr(svc, "_plan", None) or getattr(svc, "_plan_step", None) is not None or getattr(svc, "_trip", None):
                return "he is driving by himself"
            if svc.driven_by_person():
                return "a person is driving him"
            at = getattr(svc, "_person_drove_at", None)
            if at is not None:
                # same clock in the robot; a test may give the gate another one
                age = time.monotonic() - at
                if 0 <= age < QUIET_S and (self.last is None or self.clock() - age > self.last):
                    self.last, self.last_why = self.clock() - age, "a person is driving him"
        if rs is not None and rs.stick_line_open():
            return "the driving controls are open"
        w = getattr(mods.get("awareness"), "MAP", None)
        if w is not None and getattr(w, "moves", None) is not None:
            return "he is driving by himself"
        return ""

    def training(self):
        lt = sys.modules.get("lora_trainer")
        if lt is None:
            return False
        if lt._RUNNING_JOB[0] is not None:
            return True
        for p in list(lt._TRAINER_PROCS):
            if p.poll() is None:
                return True
        try:
            return any(j.get("state") == "running" for j in list(lt._JOBS.values()))
        except RuntimeError:
            return True

    def interrupted(self):
        """Why a worker that runs must stop, or "". The 60 quiet seconds also keep a new one from starting."""
        if not self.enabled:
            return ""
        try:
            act = self.activity()
            if act:
                self.note(act)
                return act
            now = self.clock()
            if self.last is not None and now - self.last < QUIET_S:
                return "waiting until he has been idle for %d s (%s)" % (QUIET_S, self.last_why)
            if self.training():
                return "training is running on the TX1"
            free = _free_mb()
            if free < STOP_MB:
                return "free memory is low (%.0f MB, stops below %d MB)" % (free, STOP_MB)
            return ""
        except Exception as e:
            return "could not check whether he is idle: %r" % (e,)

    def size(self):
        return self.sum / self.samples if self.samples else float(DEFAULT_MB)

    def needed(self):
        return FREE_MB + self.size()

    def blocked(self, running=False):
        """Why relief may not start or go on, or ""."""
        if not self.enabled:
            return ""
        why = self.interrupted()
        if why or running:
            return why
        free = _free_mb()
        if free < FREE_MB or free - self.size() < FREE_MB:
            return "not enough free memory (%.0f MB; needs %.0f MB to leave %d MB after taking about %.0f MB)" % (
                free, self.needed(), FREE_MB, self.size())
        return ""

    def sample(self, proc, force=False):
        if proc is None or proc.poll() is not None:
            return
        now = time.monotonic()
        if not force and (now - self.sampled_at < 2.0):
            return
        self.sampled_at = now
        try:
            import trt_detector
            got = trt_detector.memory_now(proc.pid)
        except Exception:
            return
        if not got or got.get("total_mb") is None or got["total_mb"] <= 0:
            return
        v = float(got["total_mb"])
        with self.mem_lock:
            self.samples += 1
            self.sum += v
            self.now_mb = v
            self.peak = v if self.peak is None else max(self.peak, v)

    def tick(self):
        if not self.enabled:
            return
        why = self.interrupted()
        p = APART.proc
        if p is not None and p.poll() is None:
            if why:
                APART.close(why, only=p)
            elif APART.completed and self is GATE:
                self.sample(p, force=False)
        # reap a worker that was stopped between jobs
        if APART.proc is not None and APART.proc.poll() is not None and APART.lock.acquire(False):
            try:
                APART._kill("the worker ended unexpectedly")
            finally:
                APART.lock.release()
        if APART.running():
            return
        if not self.pending:
            return
        if APART.idle_waiting:
            return
        blocked = self.blocked(False)
        if blocked:
            self.reason = blocked

    def _watch(self):
        wait = threading.Event()
        while True:
            try:
                self.tick()
            except Exception as e:
                print("[relief] watch: %r" % (e,), flush=True)
            wait.wait(0.2)

    def status(self):
        p = APART.proc
        running = p is not None and p.poll() is None
        if running:
            state, reason = "running", "working on new wall pictures"
        else:
            reason = self.reason
            state = "waiting" if self.pending else "idle"
        return {
            "state": state,
            "running": running,
            "reason": reason,
            "waiting": self.pending,
            "memory": {
                "avg_mb": round(self.size(), 1),
                "now_mb": self.now_mb if running else None,
                "max_mb": None if self.peak is None else round(self.peak, 1),
                "samples": self.samples,
            },
            "start_free_mb": int(math.ceil(self.needed())),
            "stop_free_mb": STOP_MB,
        }


GATE = Gate()

def _command():
    cmd = [sys.executable, "-c", "import relief; relief.work()"]
    if shutil.which("nice"):
        cmd = ["nice", "-n", "19"] + cmd
    if shutil.which("ionice"):
        cmd = ["ionice", "-c", "3"] + cmd       # idle I/O class; the process is inherited by the next one
    return cmd


class Apart(object):
    """The heavy work, in a process of its own that comes last when others need the processor. In this one it would hold up
    everything else, above all the noticing of how he moves."""

    def __init__(self):
        self.proc, self.used, self.lock = None, 0.0, threading.Lock()
        self.life = threading.RLock()
        self.announced, self.stopped_why, self.completed, self.idle_waiting = False, "", False, False

    def _gated(self):
        return GATE.enabled and self is APART

    def running(self):
        p = self.proc
        return p is not None and p.poll() is None

    def _said_stopped(self, p, why):
        if p is not None and self.announced:
            self.announced = False
            self.stopped_why = why
            print("[relief] stopped: %s" % why, flush=True)
            if self is APART:
                GATE.reason = why

    def call(self, job, stop=lambda: False, most_s=240.0):
        """The answer, or None if it was stopped or went wrong."""
        with self.lock:
            try:
                gated = self._gated()
                if self.proc is not None and not self.running():
                    self._kill("the worker ended unexpectedly")
                if not self.running():
                    if gated:
                        why = GATE.blocked(False)
                        if stop() and not why:
                            why = "the work was held back"
                        if why:
                            GATE.reason = why
                            return None
                    here = os.path.dirname(os.path.abspath(__file__))
                    with self.life:
                        self.stopped_why = ""
                        self.completed = False
                        self.proc = subprocess.Popen(_command(), cwd=here, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                                     env=dict(os.environ, OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2"))
                        self.announced = True
                        detail = "%d wall pictures waiting, %.0f MB free" % (GATE.pending, _free_mb()) if gated else "work was asked for"
                        print("[relief] started: %s" % (("he is idle and has new wall pictures; " + detail) if gated else detail), flush=True)
                p = self.proc
                data = pickle.dumps(job, 4)
                p.stdin.write(struct.pack("<Q", len(data)) + data)
                p.stdin.flush()
                end, got, want = time.monotonic() + most_s, b"", None
                parts, n, fd = [], 0, p.stdout.fileno()
                while want is None or n < want:
                    why = GATE.interrupted() if gated else ""
                    if not why and stop():
                        why = "the work was held back"
                    if not why and time.monotonic() > end:
                        why = "the work took longer than %.0f s" % most_s
                    if why:
                        self._kill(why)
                        return None
                    if self.stopped_why and p.poll() is not None:
                        self._kill(self.stopped_why)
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
                if gated:
                    self.completed = True
                    GATE.sample(p, force=True)
                if not ok:
                    print("[relief] %s" % out)
                return out if ok else None
            except (OSError, ValueError, pickle.PickleError, EOFError) as e:
                if self.stopped_why:
                    self._kill(self.stopped_why)
                else:
                    print("[relief] the process for it: %s" % e)
                    self._kill("the process failed: %s" % e)
                return None

    def _kill(self, why="the work was held back"):
        with self.life:
            p, self.proc = self.proc, None
            if p is not None:
                try:
                    p.kill()
                    p.wait(5)
                    p.stdin.close()
                    p.stdout.close()
                except (OSError, ValueError, subprocess.TimeoutExpired):
                    pass
                finally:
                    self._said_stopped(p, why)

    def close(self, why="its memory is needed elsewhere", only=None):
        """Give its memory back. A job that is under way is given up."""
        with self.life:
            p = self.proc
            if p is not None and (only is None or p is only):
                self._said_stopped(p, why)
                try:
                    p.kill()
                except OSError:
                    pass

    def finish(self, why):
        """End the worker between jobs and close its pipes."""
        if self.proc is not None and self.lock.acquire(False):
            try:
                self._kill(why)
            finally:
                self.lock.release()

    def rest(self):
        if self.running() and time.monotonic() - self.used > 30 and self.lock.acquire(False):
            try:
                self._kill("nothing was asked for a while")
            finally:
                self.lock.release()


APART = Apart()


def work():
    """What the other process does: jobs from the standard input, one after the other."""
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                       # nothing that is printed may get in between
    cv2.setNumThreads(2)
    read, net = sys.stdin.buffer.read, Net()
    while True:
        head = read(8)
        if len(head) < 8:
            return
        job = pickle.loads(read(struct.unpack("<Q", head)[0]))
        try:
            got = True, net.measure(job[1]) if job[0] == "near" else build(*job[1:])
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
            self.laser_map = np.array(getattr(st, "_walls", ()), np.float32).reshape(-1, 3)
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
        self.stuck, self.scan = v.stuck, getattr(v, "scan", None)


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
        gated = GATE.enabled
        if gated and GATE.blocked(APART.running()):
            return None
        if not self.ready():
            return None
        if not APART.running() and _free_mb() < (GATE.needed() if gated else FREE_MB):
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

    def let_go(self, why="its memory is needed elsewhere"):
        """Something more urgent needs the memory."""
        APART.close(why)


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


def build(st, stop=lambda: False, only=None, beside=(), known=None):
    """All surfaces of a map, or only those of some views, with others beside them to compare with. known: [(x, y)] of walls that are shown already: {"tones": {view: (b, g, r)}, "wrong": {view: what in its picture another one denies}, "mesh": bytes, "sheet": JPEG, "corners": how many}, empty if there is none, or None if it was stopped.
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
        return {}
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
    tones_ = dict((p.n, tuple(float(x) for x in t)) for p, t in zip(pieces, tones))
    out = {"tones": tones_, "wrong": wrong, "mesh": None, "sheet": None, "corners": 0}
    every, most = pieces, min(p.lens.st for p in pieces) + DOWN
    up = [k for k, p in enumerate(pieces) if p.lens.st <= most]             # his floor camera knows nothing of walls
    pieces, sure, tones = [pieces[k] for k in up], [sure[k] for k in up], tones[up]
    plan = _plan(pieces, sure, views, stop, getattr(st, "laser_map", None))
    if plan is None:
        return None if stop() else out
    for p in every:                                    # what lies behind the walls is no floor: that is their foot, smeared over what is behind it
        bare = (p.use & ~p.stands).reshape(TALL, WIDE)
        off = bare & (~_inside(plan, p.place[:, :2], 0.1)).reshape(TALL, WIDE)
        if off.any():
            wrong[p.n] = wrong.get(p.n, False) | off
    points, quads = _walls(plan)
    if known is not None and len(known) and len(quads):        # shown already
        far = np.full(len(quads), 9.0)
        at = points[quads][:, :, :2].mean(1)
        for some in np.array_split(np.asarray(known, float), max(1, len(known) // 500)):
            far = np.minimum(far, np.hypot(at[:, None, 0] - some[None, :, 0], at[:, None, 1] - some[None, :, 1]).min(1))
        quads = quads[far > 0.6]
    if not len(quads):
        return out
    laser = None
    if plan.laser is not None:
        mid = points[quads].mean(1)
        laser, high = _at_laser(plan, mid)
        quads, laser = quads[mid[:, 2] < high], laser[mid[:, 2] < high]
    size = SHEET if only is None else SHEET // 2
    across = size // SHOWN_W
    label, pick = _photos(points, quads, pieces, sure, across * (SHEET // SHOWN_H), None if only is None else only, stop, laser)
    if label is None:
        return None
    if laser is not None:
        label = _wide(points, quads, label)
    sheet, corners, faces, n, slot, by = np.zeros((SHEET, size, 3), np.uint8), [], [], 0, 0, dict((v.n, v) for v in views)
    for s, k in enumerate(pick):
        q = quads[label == s]
        if not len(q):
            continue
        p = pieces[k]
        x0, y0 = slot % across * SHOWN_W, slot // across * SHOWN_H
        slot += 1
        img = cv2.resize(st._picture(by[p.n]), (SHOWN_W, SHOWN_H), interpolation=cv2.INTER_AREA)
        sheet[y0:y0 + SHOWN_H, x0:x0 + SHOWN_W] = np.clip(img * tones[k], 0, 255)
        used, new = np.unique(np.concatenate([q[:, [0, 1, 2]], q[:, [0, 2, 3]]]), return_inverse=True)
        at, _, _ = _in_picture(p, points[used])
        uv = (np.clip(at / (p.lens.w, p.lens.h), 0.004, 0.996) * (SHOWN_W, SHOWN_H) + (x0, y0)) / (size, SHEET) * 16384
        corners.append(np.concatenate([np.clip(points[used] * 100, -32000, 32000), uv], 1).round().astype("<i2"))
        faces.append(new.reshape(-1, 3) + n)
        n += len(used)
    out["corners"] = n
    if n:
        c, f = np.concatenate(corners), np.concatenate(faces).astype("<u4")
        high = 2 ** int(math.ceil(math.log(max(1, min(SHEET, ((slot - 1) // across + 1) * SHOWN_H)), 2)))
        c[:, 4] = np.round(c[:, 4] * (SHEET / float(high)))
        body = c.tobytes()
        out["mesh"] = struct.pack("<II", n, len(f)) + body + b"\0" * (-len(body) % 4) + f.tobytes()
        out["sheet"] = cv2.imencode(".jpg", sheet[:high], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()
    return out


# ------------------------------------------------------------- walls

class Plan(object):
    """Where he can go and look, and where something stands, from above. free: 0 to 1, by x and y. low: the corner of it on the map.
    laser: where his laser map (walls.py) has something, by x and y, or None without one. high: how high what stands there is, with one."""
    __slots__ = ("free", "low", "laser", "high")


def _in_picture(p, q):
    """Places on the map in the picture of a piece: (x and y in it, whether they are in front of it, distance along its axis)."""
    c, s, dx, dy = math.cos(p.pose[2]), math.sin(p.pose[2]), q[:, 0] - p.pose[0], q[:, 1] - p.pose[1]
    q = np.stack([dx * c - dy * s, dx * s + dy * c, q[:, 2]], 1)
    at, front = p.lens.pixels(q)
    return at, front, p.lens.depth(q)


def _votes(pieces, sure, stop):
    """For columns of CELL x CELL, at the heights LEVELS: how much speaks for it that one can look through there, minus how much for it that something
    stands there. One photo's distances are wrong by a tenth and more, and each in another way. Most of them together are right."""
    all_ = np.concatenate([p.place[p.use, :2] for p in pieces] + [np.array([p.pose[:2]]) for p in pieces])
    low, top = np.percentile(all_, 1, 0), np.percentile(all_, 99, 0)
    stood = np.array([p.pose[:2] for p in pieces])
    low, top = np.minimum(low, stood.min(0) - 0.3) - 0.3, np.maximum(top, stood.max(0) + 0.3) + 0.3
    n = tuple(np.ceil((top - low) / CELL).astype(int))
    votes, levels = np.zeros((n[0] * n[1], len(LEVELS)), np.float32), np.array(LEVELS)
    a, b = np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing="ij")
    at = np.column_stack([a.ravel(), b.ravel()]) * CELL + low
    for p, su in zip(pieces, sure):
        if stop():
            return None, None, None
        d = at - np.array(p.pose[:2])
        r, c, s = np.hypot(d[:, 0], d[:, 1]), math.cos(p.pose[2]), math.sin(p.pose[2])
        ahead = p.rays[:, :2].mean(0)
        ahead = ahead / max(1e-6, np.hypot(*ahead))
        k = np.nonzero((r < FAR_M + 0.5) & ((d[:, 0] * c - d[:, 1] * s) * ahead[0] + (d[:, 0] * s + d[:, 1] * c) * ahead[1] > 0.5 * r))[0]
        if not len(k):
            continue
        q = np.column_stack([np.repeat(at[k], len(levels), 0), np.tile(levels, len(k))])
        i = (k[:, None] * len(levels) + np.arange(len(levels))).ravel()
        xy, front, z = _in_picture(p, q)
        ok = front & (z > 0.2) & (xy[:, 0] > 0) & (xy[:, 1] > 0) & (xy[:, 0] < p.lens.w) & (xy[:, 1] < p.lens.h)
        xy, z, i = xy[ok], z[ok], i[ok]
        j = (xy[:, 1] * TALL / p.lens.h).astype(int) * WIDE + (xy[:, 0] * WIDE / p.lens.w).astype(int)
        there = np.where(p.use[j], np.nan_to_num(p.z[j]), 0.0)
        ok = there > 0
        z, i, j, there = z[ok], i[ok], j[ok], there[ok]
        rough, much = 0.06 * there + 0.05, np.where(p.whole[j], 1.0, 0.5) * np.where(p.held[j], 2.0, 1.0) / (su * (0.3 + there))
        votes.ravel()[i] += np.where(z < there - rough, much, np.where((z >= there - 0.2 * rough) & (z < there + 2 * rough + CELL) & p.stands[j], -much, 0.0)).astype(np.float32)
    return votes.reshape(n + (len(levels),)), low, n


def _by_laser(votes, low, n, views, poses):
    """What the laser scanner hit, and what it went through before: exact, but only at its height."""
    import stitch
    k = [i for i, z in enumerate(LEVELS) if z < 0.5]
    for v in views:
        scan = getattr(v, "scan", None)
        if scan is None or v.n not in poses or not len(scan.pts):
            continue
        q, eye = stitch.where(poses[v.n], scan.pts.astype(float)), stitch.where(poses[v.n], np.array([scan.eye], float))[0]
        d = np.hypot(q[:, 0] - eye[0], q[:, 1] - eye[1])
        q, d = q[(d > 0.5) & (d < FAR_M)], d[(d > 0.5) & (d < FAR_M)]
        t = np.arange(0.0, FAR_M, CELL)
        way = (eye + (q - eye)[:, None] / d[:, None, None] * t[None, :, None])[t[None] < d[:, None] - 0.15]
        for some, much in ((way, 0.3), (q, -0.9)):
            i = np.floor((some - low) / CELL + 0.5).astype(int)
            i = i[((i >= 0) & (i < np.array(n))).all(1)]
            if not len(i):                      # the TX1's numpy can't do that with nothing
                continue
            i = np.unique(i, axis=0)
            for z in k:
                votes[i[:, 0], i[:, 1], z] += much


def _by_laser_map(c, low, drawn, stood):
    """c, see _plan(), after his laser map (walls.py): that is drawn from thousands of turns and right to a few centimetres, where a photo's distances are
    wrong by a tenth. So what it has seen decides, and the photos only where it has seen nothing. Gives where something is drawn, too."""
    n = np.array(c.shape)
    i = np.floor((drawn[:, :2] - low) / CELL + 0.5).astype(int)
    i = i[((i >= 0) & (i < n)).all(1)]
    there = np.zeros(c.shape, np.uint8)
    there[i[:, 0], i[:, 1]] = 1
    there = cv2.morphologyEx(there, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    c = c.copy()
    if not there.any():
        return c, there > 0
    a = np.arange(0, 2 * math.pi, math.radians(0.5))
    r = np.arange(0.0, FAR_M, CELL / 2)
    way = np.stack([np.sin(a), np.cos(a)], 1)[:, None] * r[None, :, None]
    seen = np.zeros(c.shape, bool)
    for eye in np.unique((stood / 0.3).round(), axis=0) * 0.3:
        q = np.floor((way + eye - low) / CELL + 0.5).astype(int)
        inside = ((q >= 0) & (q < n)).all(2)
        q = np.clip(q, 0, n - 1)
        hit = (there[q[:, :, 0], q[:, :, 1]] > 0) & inside & (r > 0.3)
        first = np.where(hit.any(1), hit.argmax(1), 0)
        first = np.minimum(first, np.minimum(np.roll(first, 1), np.roll(first, -1)))      # between two points of a wall he doesn't look through it
        ok = inside & (np.arange(len(r)) < first[:, None])
        seen[q[ok][:, 0], q[ok][:, 1]] = True
    c[seen] = np.maximum(c[seen], 1.0)
    c[there > 0] = -3.0
    return c, there > 0


def _shortest(c, rounds=600):
    """0 to 1 for each place: 1 where c is above 0 and 0 where it is below, but with an edge as short as can be, so that a few wrong places don't count.
    (Least sum of the edge's length and of what speaks against it, by Chambolle and Pock.)"""
    c = c.astype(np.float32)
    u = (c > 0).astype(np.float32)
    bar, px, py = u.copy(), np.zeros_like(u), np.zeros_like(u)
    for _ in range(rounds):
        px[:-1] += 0.35 * (bar[1:] - bar[:-1])
        py[:, :-1] += 0.35 * (bar[:, 1:] - bar[:, :-1])
        m = np.maximum(1.0, np.sqrt(px * px + py * py))
        px /= m
        py /= m
        d = px + py
        d[1:] -= px[:-1]
        d[:, 1:] -= py[:, :-1]
        new = np.clip(u + 0.35 * (d + c), 0, 1)
        bar, u = 2 * new - u, new
    return u


def _plan(pieces, sure, views, stop, drawn=None):
    votes, low, n = _votes(pieces, sure, stop)
    if votes is None:
        return None
    _by_laser(votes, low, n, views, dict((p.n, p.pose) for p in pieces))
    known = votes != 0                                  # at heights that nobody looked at nothing speaks for either
    half = (known.sum(2) + 1) // 2                      # something stands there if it blocks half of the height
    c = np.cumsum(np.sort(np.where(known, np.clip(votes, -1.5, 1.5), 9.0), 2), 2)
    c = c.reshape(-1, len(LEVELS))[np.arange(half.size), np.maximum(half - 1, 0).ravel()].reshape(half.shape) / np.maximum(half, 1)
    usual = np.percentile(np.abs(c[half > 0]), 80) if half.any() else 1.0       # with only a few photos little speaks for anything, but it is all there is
    c = np.where(half > 0, STEEP * c / min(1.0, max(2 * usual, 0.1)) - DOUBT, -0.15)     # where he never looked he can't go either
    i = np.floor((np.array([p.pose[:2] for p in pieces]) - low) / CELL + 0.5).astype(int)
    here = np.zeros(n, np.uint8)
    here[np.clip(i[:, 0], 0, n[0] - 1), np.clip(i[:, 1], 0, n[1] - 1)] = 1
    laser = None
    if drawn is not None and len(drawn):
        c, laser = _by_laser_map(c, low, drawn, np.array([p.pose[:2] for p in pieces]))
    c[cv2.dilate(here, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))) > 0] = 2.0          # where he was nothing stands
    c[[0, -1]] = c[:, [0, -1]] = -20.0
    u = _shortest(c)
    k, mark, stats, _ = cv2.connectedComponentsWithStats((u > 0.5).astype(np.uint8), connectivity=4)
    wide = int(round(2 * START_M / CELL)) + 1
    near = cv2.dilate(here, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (wide, wide))) > 0
    u[~np.isin(mark, np.unique(mark[near]))] = 0.0      # only what begins at a place where he was
    k, mark, stats, _ = cv2.connectedComponentsWithStats((u <= 0.5).astype(np.uint8), connectivity=4)
    for q in range(1, k):
        if stats[q, cv2.CC_STAT_AREA] * CELL ** 2 < ALONE:
            u[mark == q] = 1.0
    plan = Plan()
    plan.free, plan.low, plan.laser, plan.high = u, low, laser, None
    if laser is not None:
        plan.high = np.full(u.shape, HIGH_M, np.float32)
        k, mark, stats, _ = cv2.connectedComponentsWithStats((u <= 0.5).astype(np.uint8), connectivity=8)
        for q in range(1, k):
            if stats[q, cv2.CC_STAT_AREA] * CELL ** 2 < SMALL:
                blob = mark == q
                v = votes[blob].sum(0)
                up = [z for z, much in zip(LEVELS, v) if much < 0]
                plan.high[cv2.dilate(blob.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0] = max(BARE_M, min(HIGH_M, (max(up) if up else 0.0) + 0.15))
    return plan


def _inside(plan, q, more=0.0):
    """Whether places lie where he can go and look, or at most so many metres beside that."""
    free = (plan.free > 0.5).astype(np.uint8)
    if more:
        m = int(round(more / CELL))
        free = cv2.dilate(free, np.ones((2 * m + 1, 2 * m + 1), np.uint8))
    i = np.floor((np.nan_to_num(q) - plan.low) / CELL + 0.5).astype(int)
    ok = ((i >= 0) & (i < np.array(free.shape))).all(1)
    out = np.zeros(len(q), bool)
    out[ok] = free[i[ok, 0], i[ok, 1]] > 0
    return out


def _corners(p, unit, sure):
    """The corners of a closed line. Where it isn't sure only the large bends count: what photos guess there was drawn as a folded screen."""
    if sure.all() or not sure.any():
        return cv2.approxPolyDP(p.astype(np.float32)[:, None], (STRAIGHT_M if sure.all() else ROUGH_M) / unit, True)[:, 0].astype(float)
    first = int(np.nonzero(sure != np.roll(sure, 1))[0][0])
    p, sure = np.roll(p, -first, 0), np.roll(sure, -first)
    cuts, out = np.append(np.nonzero(np.append(True, sure[1:] != sure[:-1]))[0], len(p)), []
    for a, b in zip(cuts[:-1], cuts[1:]):
        some = np.concatenate([p[a:b], p[[b % len(p)]]]).astype(np.float32)
        out.append(cv2.approxPolyDP(some[:, None], (STRAIGHT_M if sure[a] else ROUGH_M) / unit, False)[:-1, 0])
    return np.concatenate(out).astype(float)


def _straight(p, unit, sure=None):
    """A closed line in straight pieces, as walls are: long ones lie along the line, and square to each other if they nearly do. unit: metres of a step.
    sure: where his laser map has something."""
    q = _corners(p, unit, np.ones(len(p), bool) if sure is None else sure)
    if len(q) < 4:
        return p
    at = np.array([int(np.hypot(*(p - a).T).argmin()) for a in q])
    d = np.roll(q, -1, 0) - q
    far, turn = np.hypot(d[:, 0], d[:, 1]) * unit, np.arctan2(d[:, 1], d[:, 0])
    long_ = far > LONG_M
    main = np.angle((far[long_] * np.exp(4j * turn[long_])).sum()) / 4 if long_.any() else 0.0
    mid, way = q + d / 2, d / np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-9)[:, None]
    for k in np.nonzero(long_)[0]:
        a, b = at[k], at[(k + 1) % len(q)]
        some = p[a:b + 1] if b > a else np.concatenate([p[a:], p[:b + 1]])
        if len(some) < 8:
            continue
        some = some[len(some) // 8:len(some) - len(some) // 8]              # its ends are round
        mid[k] = some.mean(0)
        v = np.linalg.svd(some - mid[k], full_matrices=False)[2][0]
        v = v if (v * way[k]).sum() > 0 else -v
        t = math.atan2(v[1], v[0])
        off = (t - main + math.pi / 4) % (math.pi / 2) - math.pi / 4
        t -= off if abs(off) < SQUARE else 0.0
        way[k] = math.cos(t), math.sin(t)
    out = []
    for k in range(len(q)):                     # the corner between the piece before and this one
        j = k - 1
        cross = way[j][0] * way[k][1] - way[j][1] * way[k][0]
        foot = [mid[i] + way[i] * ((q[k] - mid[i]) * way[i]).sum() for i in (j, k)]
        if abs(cross) > 0.35:
            e = mid[k] - mid[j]
            corner = mid[j] + way[j] * (e[0] * way[k][1] - e[1] * way[k][0]) / cross
            if np.hypot(*(corner - q[k])) * unit < 0.4:
                out.append(corner)
                continue
        out += foot if np.hypot(*(foot[0] - foot[1])) > 1e-6 else foot[:1]
    return np.array(out)


def _at_laser(plan, q):
    """(whether his laser map has something within a hand of these places, how high what stands there is)."""
    near = cv2.dilate(plan.laser.astype(np.uint8), np.ones((5, 5), np.uint8))
    i = np.clip(np.floor((q[:, :2] - plan.low) / CELL + 0.5).astype(int), 0, np.array(near.shape) - 1)
    return near[i[:, 0], i[:, 1]] > 0, plan.high[i[:, 0], i[:, 1]]


def _walls(plan):
    """The edge of the free part, drawn up to HIGH_M: (corners, x y z; four of them for each bit of wall, so turned that one sees it from the free side)."""
    big = cv2.GaussianBlur(cv2.resize(plan.free, None, fx=4, fy=4, interpolation=cv2.INTER_LINEAR), (0, 0), 3.0)
    lines = cv2.findContours((big > 0.5).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)[-2]
    near = None if plan.laser is None else cv2.dilate(plan.laser.astype(np.uint8), np.ones((7, 7), np.uint8))
    rows, points, quads, n = np.linspace(0.0, HIGH_M, int(round(HIGH_M / HIGH_STEP)) + 1), [], [], 0
    for line in lines:
        p = np.column_stack([line[:, 0, 1], line[:, 0, 0]]).astype(float)                # first x, then y of the map
        if len(p) < 24:
            continue
        k = np.exp(-0.5 * (np.arange(-12, 13) / 5.0) ** 2)
        p = np.stack([np.convolve(np.concatenate([p[-12:, a], p[:, a], p[:12, a]]), k / k.sum(), "valid") for a in (0, 1)], 1)
        if plan.laser is not None:
            sure = near[np.clip((p[:, 0] / 4).astype(int), 0, near.shape[0] - 1), np.clip((p[:, 1] / 4).astype(int), 0, near.shape[1] - 1)] > 0
            gap = np.ones(2 * int(round(LONG_M / 2 / CELL * 4)) + 1)                 # a short gap in what the laser has seen is none
            sure = np.convolve(np.concatenate([sure[-len(gap):], sure, sure[:len(gap)]]), gap, "same")[len(gap):-len(gap)] > 0.25 * len(gap)
            p = _straight(p, CELL / 4, sure)
        way = np.append(0, np.cumsum(np.hypot(*(np.roll(p, -1, 0) - p).T)))
        m = max(6, int(round(way[-1] / 4 * CELL / WALL_STEP)))
        t = np.arange(m) * way[-1] / m
        p = np.stack([np.interp(t, way, np.append(p[:, a], p[0, a])) for a in (0, 1)], 1)
        ahead = np.roll(p, -1, 0) - p
        side = np.stack([-ahead[:, 1], ahead[:, 0]], 1) / np.maximum(np.hypot(ahead[:, 0], ahead[:, 1]), 1e-6)[:, None]
        at = lambda q: big[np.clip(q[:, 0].astype(int), 0, big.shape[0] - 1), np.clip(q[:, 1].astype(int), 0, big.shape[1] - 1)]
        mid = p + ahead / 2
        if (at(mid + 3 * side) - at(mid - 3 * side)).sum() > 0:      # the free side is on the left: seen from there it must run to the left
            p = p[::-1]
        p = (p + 0.5) / 4.0 * CELL - 0.5 * CELL + plan.low
        points.append(np.column_stack([np.repeat(p, len(rows), 0), np.tile(rows, m)]))
        a, b = np.meshgrid(np.arange(m), np.arange(len(rows) - 1), indexing="ij")
        a, b = a.ravel(), b.ravel()
        i = lambda c, r: n + (c % m) * len(rows) + r
        quads.append(np.stack([i(a, b), i(a + 1, b), i(a + 1, b + 1), i(a, b + 1)], 1))
        n += m * len(rows)
    if not points:
        return np.zeros((0, 3)), np.zeros((0, 4), int)
    return np.concatenate(points), np.concatenate(quads)


def _wide(points, quads, label):
    """label, see _photos(), without the strips that stand by themselves and are narrower than NARROW_M."""
    tall, label = int(round(HIGH_M / HIGH_STEP)) + 1, label.copy()
    a, b = quads[:, 0] // tall, quads[:, 1] // tall             # the columns of corners that a bit of wall stands between
    i = np.nonzero(label >= 0)[0]
    of = np.arange(len(points) // tall)
    while True:
        low = np.minimum(of[a[i]], of[b[i]])
        new = of.copy()
        np.minimum.at(new, a[i], low)
        np.minimum.at(new, b[i], low)
        new = new[new]
        if (new == of).all():
            break
        of = new
    at, group = points[::tall, :2], of[a[i]]
    for g in np.unique(group):
        some = at[np.unique(np.concatenate([a[i][group == g], b[i][group == g]]))]
        if np.hypot(*(some.max(0) - some.min(0))) < NARROW_M:
            label[i[group == g]] = -1
    return label


def _photos(points, quads, pieces, sure, most, only, stop, laser=None):
    """Which photo is shown on which bit of wall: (number in the second, or -1, for each; [number of the piece]). As few as will do, and each of them over as
    much as possible: every border between two photos is a break. laser: for which bits his laser map has something there."""
    f = points[quads]
    mid, out = f.mean(1), np.cross(f[:, 2] - f[:, 0], f[:, 3] - f[:, 1])
    out /= np.maximum(np.linalg.norm(out, axis=1), 1e-9)[:, None]
    good, past, hit = np.zeros((len(quads), len(pieces)), np.float32), np.zeros(len(quads)), np.zeros(len(quads))
    for k, p in enumerate(pieces):
        if stop():
            return None, None
        if only is not None and p.n not in only:
            continue
        at, front, z = _in_picture(p, mid)
        m = 0.02 * p.lens.w
        i = np.nonzero(front & (z > 0.2) & (z < FAR_M * 1.1) & (at[:, 0] > m) & (at[:, 1] > m) & (at[:, 0] < p.lens.w - m) & (at[:, 1] < p.lens.h - m))[0]
        if not len(i):
            continue
        at, z = at[i], z[i]
        to = np.array(p.lens.eye(p.pose))[:3] - mid[i]
        far = np.linalg.norm(to, axis=1)
        flat = (to * out[i]).sum(1) / far
        # What another bit of wall hides from there
        grid, j = np.full(24 * 32, 99.0), (at[:, 1] * 24 / p.lens.h).astype(int) * 32 + (at[:, 0] * 32 / p.lens.w).astype(int)
        np.minimum.at(grid, j[flat > 0], z[flat > 0])
        grid = grid.reshape(24, 32).astype(np.float32)
        grid = np.minimum(grid, cv2.medianBlur(grid, 3)).ravel()
        seen = (z < grid[j] * 1.12 + 0.12) & (flat > 0.08)
        there = _pick(p.deep, at, p.lens)
        with np.errstate(invalid="ignore"):
            same, beyond = np.abs(z - there) < 0.2 * z + 0.1, there > 1.35 * z + 0.3
        edge = np.minimum(np.minimum(at[:, 0], p.lens.w - at[:, 0]) / p.lens.w, np.minimum(at[:, 1], p.lens.h - at[:, 1]) / p.lens.h)
        g = np.where(seen, np.maximum(flat, 0) ** 0.7 / (0.5 + far) * np.minimum(1.0, edge / 0.1 + 0.3) * np.where(same, 1.0, 0.3) / sure[k], 0.0)
        good[i, k] = g
        past[i] += g * beyond / 0.3
        hit[i] += g * ~beyond
    good[(past > 2 * hit) & (True if laser is None else ~laser)] = 0.0                          # he looks through there: no wall, only the end of what he knows
    best = good.max(1)
    pick, now = [], np.zeros(len(quads), np.float32)
    share = (best > 0) / np.maximum(best, 1e-6)
    for _ in range(min(most, len(pieces))):
        more = (np.maximum(good - now[:, None], 0) * share[:, None]).sum(0)
        k = int(more.argmax())
        if more[k] <= WORTH * max(1, (best > 0).sum()):
            break
        pick.append(k)
        now = np.maximum(now, good[:, k])
    if not pick:
        return np.full(len(quads), -1), []
    good = good[:, pick]
    bare = good.max(1) <= 0
    good = np.where(good > 0, good / np.maximum(good.max(1), 1e-6)[:, None], -9.0)
    e = np.concatenate([np.sort(quads[:, [a, (a + 1) % 4]], 1) for a in range(4)])
    i, order = np.tile(np.arange(len(quads)), 4), np.lexsort((e[:, 1], e[:, 0]))
    two = (e[order][1:] == e[order][:-1]).all(1)
    a, b = i[order][1:][two], i[order][:-1][two]
    a, b = np.concatenate([a, b]), np.concatenate([b, a])
    label, rnd = good.argmax(1), np.random.RandomState(0)
    for _ in range(24):
        beside = np.bincount(a * len(pick) + label[b], minlength=good.size).reshape(good.shape)
        label = np.where(rnd.rand(len(quads)) < 0.6, (good + ALIKE * beside).argmax(1), label)
    label[bare] = -1
    return label, pick


def apart(st, stop, only=None, beside=(), known=None):
    """build(), in the other process. None: it was stopped or went wrong. Empty: there is nothing to show."""
    pack = Pack(st, only, beside)
    return APART.call(("build", pack, _never, only, beside, known), stop, LONGEST_S) if pack.views else {}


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
        self.busy = 0                                           # so many photos are being made into the whole just now
        self.retry_at = 0.0

    def state(self, st):
        """For the page. Asking keeps it up to date."""
        self.asked = time.monotonic()
        todo = sum(1 for v in list(st.views) if v.deep is None and v.jpeg)
        mine = self.key is st.key
        worker = GATE.status()
        return {"v": self.versions.get("whole") if mine else None, "fresh": self.versions.get("fresh") if mine else None, "todo": todo, "note": NET.note, "busy": self.busy if mine else 0,
                "state": worker["state"], "reason": worker["reason"], "worker": worker}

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
        text = LOOK + "%d\n" % Relief._drawn(st) + "\n".join("%d %d %r" % (v.n, v.n in off, st._lens(v).key) for v in views)
        return hashlib.sha1(text.encode("utf-8")).hexdigest(), np.array([v.pose for v in views], float).reshape(-1, 3)

    @staticmethod
    def _drawn(st):
        """How much his laser map has, roughly: the walls are drawn by it, so they are made anew when there is a good deal more of it."""
        n = len(getattr(st, "_walls", ()))
        return int(round(4 * math.log(n / 200.0, 2))) if n > 200 else 0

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
        if GATE.enabled and self is RELIEF:
            return self._gated_step(st, stop, still)
        return self._step(st, stop, still)

    def _gated_step(self, st, stop, still=True):
        """Only new wall pictures, and only while he is idle with memory to spare. Ends the worker when they are done."""
        looked = time.monotonic() - self.asked < 20
        views = list(st.views)
        todo = [v for v in views if v.deep is None and v.jpeg]
        fresh = set(v.n for v in views if v.deep is not None and v.jpeg) - self.inside
        GATE.pending = len(todo) + len(fresh)
        APART.idle_waiting = False

        def release(why, hold=False):
            APART.finish(why)
            GATE.reason = why
            APART.idle_waiting = hold

        def halted():
            return bool(stop() or GATE.interrupted())

        if not todo and not fresh:
            release("no new wall pictures waiting")
            if still and not GATE.blocked(APART.running()):
                st.redraw()                         # the floor, without what stands on it
            return False
        why = GATE.blocked(APART.running())
        if why or stop():
            release(why or "the work was held back")
            return False
        if time.monotonic() < self.retry_at:
            release("waiting to try again after a failure", True)
            return False

        model = True
        if todo:
            ready = getattr(NET, "ready", None)
            model = ready() if ready is not None else True
            if model:
                v = todo[-1]
                got = NET.near(st._picture(v))
                if got is not None:
                    st.set_depth(v, got)
                    GATE.pending = max(0, GATE.pending - 1)
                    if halted():
                        release(GATE.interrupted() or "the work was held back")
                        return False
                    return True
                if halted():
                    release(GATE.interrupted() or "the work was held back")
                    return False
                self.retry_at = time.monotonic() + AGAIN_S
                if not fresh:
                    release("the picture could not be worked out; trying again in a minute", True)
                    return False
            elif not fresh:
                release("the model for depth is not here yet", True)
                return False

        if still and not todo:
            st.redraw()
        if not looked:
            release("waiting for someone to open the map before drawing the walls", True)
            return False
        if time.monotonic() - self.at < 4:
            GATE.reason = "waiting a moment to draw the walls"
            return False

        now_views = list(st.views)
        mark = self._mark(st, now_views)
        self.busy, begun = sum(1 for v in now_views if v.deep is not None), time.monotonic()
        try:
            got = apart(st, halted)
        finally:
            self.busy = 0
        self.at = time.monotonic()
        if got is None:
            if halted():
                release(GATE.interrupted() or "the work was held back")
            else:
                print("[relief] the walls could not be drawn after %.0f s, trying again in a minute" % (self.at - begun), flush=True)
                self.retry_at = time.monotonic() + AGAIN_S
                release("the walls could not be drawn; trying again in a minute", True)
            return False
        print("[relief] the walls of %d photos took %.0f s" % (len(now_views), self.at - begun), flush=True)
        if got:
            st.set_seen(got["tones"], got["wrong"])
        self._put("whole", got)
        self._put("fresh", None)
        self.inside, self.shown = set(v.n for v in now_views if v.deep is not None), set()
        self.made, self.mark = (st.version, len(self.inside), self._drawn(st)), mark
        try:
            self._save(st, now_views, got)
        except (OSError, IOError) as e:
            print("[relief] could not save the surfaces: %s" % e)
        left_todo = sum(1 for v in list(st.views) if v.deep is None and v.jpeg)
        left_fresh = set(v.n for v in list(st.views) if v.deep is not None and v.jpeg) - self.inside
        GATE.pending = left_todo + len(left_fresh)
        if not GATE.pending:
            release("no new wall pictures waiting")
        elif not model or time.monotonic() < self.retry_at:
            release("some wall pictures are still waiting", True)
        return True

    def _step(self, st, stop, still=True):
        looked = time.monotonic() - self.asked < 20
        views = list(st.views)
        todo = [v for v in views if v.deep is None and v.jpeg]
        fresh = set(v.n for v in views if v.deep is not None and v.jpeg) - self.inside
        if looked and fresh - self.shown and len(fresh) <= FRESH:       # first show what is known, then learn more
            around = [v for v in views if v.n in self.inside]
            last = [v.pose for v in views if v.n in fresh][-1]
            around = sorted(around, key=lambda v: math.hypot(v.pose[0] - last[0], v.pose[1] - last[1]))[:6]
            with self.lock:
                whole = (self.files.get("whole") or (None,))[0]
            got = apart(st, stop, fresh, set(v.n for v in around), None if whole is None else np.unique(
                np.frombuffer(whole, "<i2", struct.unpack("<I", whole[:4])[0] * 5, 8).reshape(-1, 5)[:, :2] // 20, axis=0) * 0.2 + 0.1)
            if got is None and stop():
                return True
            if got is not None:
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
        drawn = self._drawn(st)
        now = (st.version, len(fresh) + len(self.inside), drawn)
        if self.made == now or not looked or not (still or len(fresh) > FRESH) or time.monotonic() - self.at < (4 if not todo else 15):
            return False
        mark = self._mark(st, views)
        if not fresh and self._as_made(mark):     # only something about the floor has changed, or he was off meanwhile
            self.made = now
            return False
        self.busy, begun = sum(1 for v in views if v.deep is not None), time.monotonic()
        try:
            got = apart(st, stop)
        finally:
            self.busy = 0
        self.at = time.monotonic()
        if got is None:
            if not stop():                      # it went wrong. What is there is better than nothing, and it is tried again
                print("[relief] the walls could not be drawn after %.0f s, trying again in a minute" % (self.at - begun))
                self.at += AGAIN_S
            return True
        print("[relief] the walls of %d photos took %.0f s" % (len(views), self.at - begun))
        if got:
            st.set_seen(got["tones"], got["wrong"])
        self._put("whole", got)
        self._put("fresh", None)
        self.inside, self.shown = set(v.n for v in views if v.deep is not None), set()
        self.made, self.mark = (st.version, len(self.inside), drawn), mark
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
