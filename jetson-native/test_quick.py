#!/usr/bin/env python3
"""quick.c comes to the same as numpy in along.py, and without a compiler numpy goes on alone."""
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="quick-test-")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

import along
import quick

bad, good = [], 0


def check(name, ok, *more):
    global good
    good += bool(ok)
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  " + repr(more)[:400]))
    if not ok:
        bad.append(name)


def drive(seed, speed):
    """What along.py says on the same drive between clutter: [(when, metres, known, speeds)], and ms for each turn."""
    rng, w, way, out, ms = np.random.RandomState(seed), along.Along(), 0.0, [], []
    things = np.stack([rng.uniform(-3, 3, 90), rng.uniform(-4, 9, 90)], 1)
    for k in range(70):
        way += speed(k * 0.15) * 0.15
        p = things - [0.0, way]
        p = p[np.hypot(p[:, 0], p[:, 1]) < 4] + rng.normal(0, 0.01, (int((np.hypot(p[:, 0], p[:, 1]) < 4).sum()), 2))
        t = time.time()
        got = w.feed(k * 0.15, p, 0.0, speed(k * 0.15))
        ms.append((time.time() - t) * 1000)
        if got:
            out.append(got + (w.speed(),))
    return out, float(np.median(ms))


keep, which = quick._lib, quick.shutil.which
quick.shutil.which = lambda name: None
check("without a compiler there is none", quick.build() is None and quick.LIB() is None)
quick._begun = True
rng = np.random.RandomState(1)
a, b, ways = rng.uniform(-3, 3, (61, 2)), rng.uniform(-3, 3, (48, 2)), np.arange(-40, 41) * 0.02
speeds = [(1, lambda t: 0.3), (2, lambda t: 0.0), (3, lambda t: -0.2), (4, lambda t: 0.5 * np.sin(t)), (5, lambda t: 0.9)]
slow, by_numpy = along.curve(a, b, 0.2, ways), [drive(*s) for s in speeds]
check("and numpy does it", len(slow) == 81 and len(by_numpy[0][0]) > 50)
quick.shutil.which = which
if which("gcc") is None and which("cc") is None:
    print("SKIP  there is no compiler here")
else:
    check("it is built", quick.build() is not None and os.listdir(quick.DIR) == [os.path.basename(quick.path())], os.listdir(quick.DIR))
    fast = along.curve(a, b, 0.2, ways)
    check("two turns fit as well", np.abs(fast - slow).max() < 1e-5, np.abs(fast - slow).max())
    by_c = [drive(*s) for s in speeds]
    off = [max(abs(p[1] - q[1]) for p, q in zip(x[0], y[0])) for x, y in zip(by_c, by_numpy)]
    check("the same way on every drive, to a millimetre", max(off) < 0.001 and all(len(x[0]) == len(y[0]) for x, y in zip(by_c, by_numpy)), off)
    check("as sure of it", all(p[2] == q[2] for x, y in zip(by_c, by_numpy) for p, q in zip(x[0], y[0])))
    check("and as fast", max(abs(p[3] - q[3]) for x, y in zip(by_c, by_numpy) for p, q in zip(x[0], y[0])) < 0.011)
    n, c = [np.median([d[1] for d in k]) for k in (by_numpy, by_c)]
    print("ms for each turn: numpy %.1f, C %.1f" % (n, c))
    check("in much less time", c < 0.5 * n, n, c)
    t = time.time()
    quick._lib = None
    check("the next time it is only loaded", quick.build() is not None and time.time() - t < 0.5)
    os.remove(quick.path())
    quick._lib, quick._begun = None, False
    check("nobody waits while it is built", quick.LIB() is None)
    while quick.LIB() is None and time.time() - t < 60:
        time.sleep(0.05)
    check("and then it is there", quick.LIB() is not None)

print("RESULT %d passed, %d failed" % (good, len(bad)))
sys.exit(1 if bad else 0)
