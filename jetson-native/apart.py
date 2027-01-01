#!/usr/bin/env python3
"""A program of its own for working out how he moves, so that the rest of him can't hold it up.

Python lets only one thread of a program compute at a time, and numpy asks for its turn again after nearly every step. Laying one turn of the laser
scanner over another is about a hundred such steps: 1 ms of work, but 100 to 500 ms beside two busy threads. On the robot it took 311 ms, and the
depth camera 1260. Then he had rolled on, nothing fitted any more, and he went by his stick alone. Here that is one question and one answer.

Whoever asks gets Gone if there is no answer, and then does it himself. Python 3.6. Test: test_apart.py"""
import collections
import fcntl
import os
import pickle
import select
import struct
import subprocess
import sys
import threading
import time

WAKES_S = 60.0                  # so long it may take to start on a busy TX1
AGAIN_S = 20.0                  # it ended or hung: not before that a new one
PIPE = 1 << 20                  # a picture of distances in one piece
KEPT = 8


class Gone(Exception):
    pass


class Apart(object):
    """ask(name, ...) -> what that function of JOBS says."""

    def __init__(self, clock=time.monotonic, nice=0):
        """nice: how far behind everything else it comes."""
        self.nice = nice
        self.lock, self._clock = threading.Lock(), clock
        self.proc, self.ready, self._since, self._not_before = None, False, 0.0, -1.0

    def _begin(self):
        here = os.path.dirname(os.path.abspath(__file__))
        self.proc = subprocess.Popen((["nice", "-n", str(self.nice)] if self.nice else []) + [sys.executable, "-c", "import apart; apart.work()"], cwd=here, stdin=subprocess.PIPE, stdout=subprocess.PIPE, bufsize=0,
                                     env=dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONIOENCODING="utf-8"))
        self.ready, self._since = False, self._clock()
        for f in (self.proc.stdin, self.proc.stdout):
            try:
                fcntl.fcntl(f.fileno(), 1031, PIPE)             # F_SETPIPE_SZ
            except OSError:
                pass

    def ask(self, name, *args, **k):
        """most_s: longer than this it isn't waited for."""
        most_s = k.pop("most_s", 1.5)
        with self.lock:
            now = self._clock()
            try:
                if self.proc is None:
                    if now < self._not_before:
                        raise Gone("not yet")
                    self._begin()
                if not self.ready:                              # it says hello when it is there. Until then nobody waits for it
                    if not select.select([self.proc.stdout], [], [], 0)[0]:
                        if now - self._since > WAKES_S:
                            raise OSError("it doesn't start")
                        raise Gone("not yet")
                    self._read(now + most_s)
                    self.ready = True
                data = pickle.dumps((name, args), 4)
                data = memoryview(struct.pack("<Q", len(data)) + data)
                while len(data):
                    if not select.select([], [self.proc.stdin], [], max(0.0, now + most_s - self._clock()))[1]:
                        raise OSError("it doesn't listen")
                    data = data[os.write(self.proc.stdin.fileno(), data[:PIPE]):]
                ok, out = self._read(now + most_s)
            except Gone:
                raise
            except Exception as e:
                print("[apart] %s: %s" % (name, e))
                self._end()
                raise Gone(str(e))
        if not ok:
            raise Gone(out)
        return out

    def _read(self, end):
        parts, n, want, fd = [], 0, None, self.proc.stdout.fileno()
        while want is None or n < want:
            if not select.select([fd], [], [], max(0.0, end - self._clock()))[0]:
                raise OSError("no answer in time")
            b = os.read(fd, PIPE)
            if not b:
                raise OSError("it ended")
            parts.append(b)
            n += len(b)
            if want is None and n >= 8:
                got = b"".join(parts)
                want, parts, n = struct.unpack("<Q", got[:8])[0], [got[8:]], n - 8
        return pickle.loads(b"".join(parts))

    def _end(self):
        p, self.proc, self.ready, self._not_before = self.proc, None, False, self._clock() + AGAIN_S
        if p is not None:
            try:
                p.kill()
                p.wait(5)
                p.stdin.close()
                p.stdout.close()
            except (OSError, ValueError, subprocess.TimeoutExpired):
                pass

    def close(self):
        with self.lock:
            self._end()
            self._not_before = -1.0


# ------------------------------------------------------------- what the other program does

_scans, _views = collections.OrderedDict(), collections.OrderedDict()


def _keep(at, key, make):
    """The same turn or picture is asked about again and again: what was worked out about it stays."""
    if key in at:
        at.move_to_end(key)
        return at[key]
    at[key] = out = make()
    while len(at) > KEPT:
        at.popitem(last=False)
    return out


def packed(s):
    return None if s is None else (s.pts.tobytes(), s.eye)


def _scan(p):
    import numpy as np
    import scans
    return None if p is None else _keep(_scans, p, lambda: scans.Scan(np.frombuffer(p[0], np.float32).reshape(-1, 2), p[1]))


def _lay(key, old, scan, guess, before):
    import scans
    return scans.lay(_scan(key), _scan(old), _scan(scan), guess, before)


def _look(n, raw, lens, mount):
    import deep_ride
    v = deep_ride.view(raw, lens, mount)
    if v is None:
        return False
    _views.pop(n, None)
    _keep(_views, n, lambda: v)
    return True


def _depth(*a):
    import depth
    return depth.look(*a)


def _compare(key, n, rel, felt):
    """How the picture n lies over the picture key, "gone" if one of them isn't here (any more)."""
    import deep_ride
    if key not in _views or n not in _views:
        return "gone"
    _views.move_to_end(key)
    return deep_ride.laid(_views[key], _views[n], rel, felt)


_photos = {}


def _take(photos):
    if len(_photos) > 1000:
        _photos.clear()
    _photos.update((p.n, p) for p in photos)
    return True


def _pairs(which):
    import weld
    if any(n not in _photos for p in which for n in p):
        return "gone"
    return [weld.pair(_photos[a], _photos[b]) for a, b in which]


def _lay_out(*args):
    import weld
    return weld.tidy(*args)


def _spare(views, spins, pairs):
    """The photos came before. Here is where the map has them now."""
    import weld
    whole = []
    for v in views:
        p = _photos.get(v.n)
        if p is not None:
            p.pose = v.pose
        elif len(_photos) < 1:
            return "gone"
        whole.append(p or v)
    return weld.spare(whole, spins, pairs)


def _spins(which):
    import weld
    if any(n not in _photos for p in which for n in p):
        return "gone"
    return [weld.spin(_photos[a], _photos[b]) for a, b in which]


_judge = []


def _floor(img, stuck):
    import floor_cam
    if not _judge:
        _judge.append(floor_cam.Judge())
    return _judge[0].judged(img, stuck)


def _solid(*args):
    import solid
    return solid.apart_make(*args)


def _solid_rest(*args):
    import solid
    return solid.apart_rest(*args)


def _walls(*args):
    import walls
    return walls.work(*args)


def _along(*args):
    import along
    return along.work(*args)


def _tipped(*args):
    import scans
    return scans.looked_down(*args)


JOBS = {"walls": _walls, "along": _along, "tipped": _tipped, "depth": _depth, "solid": _solid, "solid_rest": _solid_rest, "floor": _floor, "lay": _lay, "look": _look, "compare": _compare, "photos": _take, "pairs": _pairs, "spins": _spins, "spare": _spare, "lay_out": _lay_out}


def work():
    """Questions from the standard input, one after the other, until that ends."""
    out = os.fdopen(os.dup(1), "wb", 0)
    os.dup2(2, 1)                       # nothing that is printed may get in between
    import deep_ride                    # noqa: F401  so that the first question needn't wait for it
    import scans                        # noqa: F401
    import stitch
    if stitch.cv2 is not None:
        stitch.cv2.setNumThreads(1)
    read = os.fdopen(0, "rb", 1 << 20).read

    def say(got):
        data = pickle.dumps(got, 4)
        data = memoryview(struct.pack("<Q", len(data)) + data)
        while len(data):
            data = data[out.write(data):]
    say((True, "hello"))
    while True:
        head = read(8)
        if len(head) < 8:
            return
        name, args = pickle.loads(read(struct.unpack("<Q", head)[0]))
        try:
            got = True, JOBS[name](*args)
        except Exception as e:
            got = False, repr(e)
        say(got)
