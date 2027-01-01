#!/usr/bin/env python3
"""The inner loops of quick.c for whoever has the same in numpy: LIB() gives them, or None while there are none, and then numpy does it as before.

They are built once on the robot with gcc, in the background, and kept on the SSD for as long as quick.c stays the same. QUICK_C=0 switches them off.
Python 3.6, numpy. Test: test_quick.py"""
import ctypes
import hashlib
import os
import platform
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np

import simulator

SOURCE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "quick.c")
DIR = os.path.join(simulator.ROOT, "quick")
# Sums may be taken in another order, which lets the processor do several at once. Not -ffast-math: that changes how the whole program counts
FLAGS = ["-O3", "-std=c99", "-shared", "-fPIC", "-fno-math-errno", "-fno-trapping-math", "-ffinite-math-only", "-fno-signed-zeros", "-fassociative-math"]
FLAGS += ["-mcpu=cortex-a57"] if platform.machine() == "aarch64" else ["-march=x86-64", "-msse2"] if platform.machine() == "x86_64" else []

_lib, _begun, _lock = None, False, threading.Lock()


def path():
    with open(SOURCE, "rb") as f:
        return os.path.join(DIR, "quick-%s.so" % hashlib.sha1(f.read() + " ".join(FLAGS).encode()).hexdigest()[:12])


def _load(name):
    lib, p, i, d = ctypes.CDLL(name), ctypes.c_void_p, ctypes.c_int, ctypes.c_double
    lib.quick_curve.argtypes, lib.quick_curve.restype = [p, p, i, p, p, i, p, p, i, ctypes.c_float, p, p], None
    lib.quick_climb.argtypes, lib.quick_climb.restype = [p, i, i, p, i, p, d, d, p], d
    return lib


def build():
    """Loads it, built before if need be. Nothing half done stays behind."""
    global _lib
    name, tmp = path(), None
    try:
        if not os.path.isfile(name):
            cc = shutil.which("gcc") or shutil.which("cc")
            if cc is None:
                raise OSError("there is no compiler")
            os.makedirs(DIR, exist_ok=True)
            t, tmp = time.time(), tempfile.mkdtemp(prefix=".new-", dir=DIR)
            new = os.path.join(tmp, "quick.so")
            p = subprocess.run([cc] + FLAGS + ["-o", new, SOURCE, "-lm"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
            if p.returncode:
                raise OSError(p.stdout.decode("utf-8", "replace").strip()[-300:])
            _load(new)
            os.rename(new, name)                # several programs may build it at once: each time it is whole
            print("[quick] built in %.0f s" % (time.time() - t))
        _lib = _load(name)
    except (OSError, AttributeError, subprocess.SubprocessError) as e:
        print("[quick] he goes on without it, more slowly: %s" % e)
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)
    return _lib


def LIB():
    global _begun
    if _lib is None and not _begun:
        with _lock:
            first, _begun = not _begun, True
        if first and os.environ.get("QUICK_C", "1") != "0":
            t = threading.Thread(target=build, name="quick-build")
            t.daemon = True
            t.start()
    return _lib


def _at(a):
    return a.ctypes.data


def curve(a, b, go, k):
    """along.curve() from where b is turned: a, b: [(x, y)]; go: the ways (x, y). None without the program."""
    lib = LIB()
    if lib is None or not len(a) or not len(b):
        return None
    a, b, go = [np.ascontiguousarray(np.asarray(p, np.float32).T) for p in (a, b, go)]
    near, out = np.empty(a.shape[1], np.float32), np.empty(go.shape[1])
    lib.quick_curve(_at(a[0]), _at(a[1]), a.shape[1], _at(b[0]), _at(b[1]), b.shape[1], _at(go[0]), _at(go[1]), go.shape[1], k, _at(near), _at(out))
    return out


def climb(c, part, lo, step, steady, start):
    """(speeds, how well they fit), see along.Along._climb(). None without the program."""
    lib = LIB()
    if lib is None:
        return None
    c, part, lo = [np.ascontiguousarray(q, float) for q in (c, part, lo)]
    v = np.array(start, float)
    if not (c.shape[0] == part.shape[0] == len(lo) and part.shape[1] == len(v) and c.shape[1] >= 2):
        raise ValueError("these don't belong together")
    g = lib.quick_climb(_at(c), c.shape[0], c.shape[1], _at(part), part.shape[1], _at(lo), step, steady, _at(v))
    return v, g
