#!/usr/bin/env python3
"""Test of apart.py: the program of its own that works out how he moves."""
import math
import os
import signal
import sys
import threading
import time

import numpy as np

import apart
import deep_ride
import scans
import stitch

bad = []


def check(name, ok, *more):
    print("%s  %s%s" % ("PASS" if ok else "FAIL", name, "" if ok else "  " + repr(more)[:300]))
    if not ok:
        bad.append(name)


def ready(a, s=60):
    end = time.monotonic() + s
    while time.monotonic() < end:
        try:
            a.ask("lay", None, None, None, (0, 0, 0), (0, 0, 0))
            return True
        except apart.Gone:
            time.sleep(0.1)
    return False


def room(x, y, h, n=130):
    """A turn of the scanner in a room with corners, from there."""
    walls = [(-2, -2, 3, -2), (3, -2, 3, 4), (3, 4, -2, 4), (-2, 4, -2, -2), (1, 4, 1, 3), (-2, 1, -1.2, 1), (-1.2, 1, -1.2, 1.6)]
    out = []
    for a in np.arange(n) * 2 * math.pi / n:
        dx, dy, best = math.sin(a + h), math.cos(a + h), 99.0
        for x1, y1, x2, y2 in walls:
            ex, ey = x2 - x1, y2 - y1
            den = dx * ey - dy * ex
            if abs(den) > 1e-9:
                t, u = ((x1 - x) * ey - (y1 - y) * ex) / den, ((x1 - x) * dy - (y1 - y) * dx) / den
                best = t if t > 0.1 and 0 <= u <= 1 and t < best else best
        out.append((math.sin(a) * best, math.cos(a) * best))
    return scans.Scan(out, (0.0, 0.0))


same = lambda a, b: a is b is None or np.allclose(a[0], b[0], atol=1e-6) and np.allclose(a[1], b[1], rtol=1e-4) and abs(a[2] - b[2]) < 1e-6
a = apart.Apart()
begun = time.monotonic()
try:
    a.ask("lay", None, None, None, (0, 0, 0), (0, 0, 0))
    check("while it starts nobody waits for it", False)
except apart.Gone:
    check("while it starts nobody waits for it", time.monotonic() - begun < 0.5, time.monotonic() - begun)
check("it starts", ready(a))

one, two, far = room(0, 0, 0), room(0.05, 0.1, 0.05), room(0.3, 0.35, 0.3)
for name, q in (("a small step", (one, None, two, (0.0, 0.05, 0.0), (0, 0, 0))), ("a large one", (one, None, far, (0.0, 0.1, 0.1), (0, 0, 0))),
                ("by the scan before", (room(9, 9, 0), one, two, (0.0, 0.0, 0.0), (0.0, 0.05, 0.0)))):
    here, there = scans.lay(*q), a.ask("lay", *([apart.packed(s) for s in q[:3]] + list(q[3:])))
    check("it says the same as here: " + name, same(here[0], there[0]) and here[1] == there[1] and (here[0] is not None or name == "by the scan before"), here, there)

# The reason for it: beside threads that compute all the time
stop = [False]


def busy():
    while not stop[0]:
        sum(range(3000))


sys.setswitchinterval(0.001)
threads = [threading.Thread(target=busy) for _ in range(2)]
for t in threads:
    t.daemon = True
    t.start()


def median(f, n=9):
    out = []
    for _ in range(n):
        b = time.monotonic()
        f()
        out.append(time.monotonic() - b)
    return sorted(out)[n // 2] * 1000


inside = median(lambda: scans.lay(one, None, two, (0.0, 0.05, 0.0), (0, 0, 0)))
beside = median(lambda: a.ask("lay", apart.packed(one), None, apart.packed(two), (0.0, 0.05, 0.0), (0, 0, 0)))
stop[0] = True
for t in threads:
    t.join()
check("busy threads don't hold it up", beside < 0.5 * inside, inside, beside)
# ---- whether the scanner is tipped: 45 ms alone, 10 to 20 s beside two busy threads. He was blind for how far he goes in that time, and went by his stick
rng = np.random.RandomState(1)
looks = np.where(rng.rand(36, scans.BINS) > .3, rng.rand(36, scans.BINS) * 4 + .5, 0.0)
stood = [tuple(v) for v in rng.rand(36, 3)]
asked = looks, stood, 0.3, (0.0, -0.35), (0.0, 0.0)
mine = scans.looked_down(*asked)
stop = [False]


def busy():
    while not stop[0]:
        sum(range(300))


for _ in range(2):
    threading.Thread(target=busy, daemon=True).start()
begun = time.monotonic()
there = a.ask("tipped", *asked)
took, stop[0] = time.monotonic() - begun, True
check("how the scanner is tipped is worked out there, too, and quickly", took < 1.0 and there[1] == mine[1] and (there[0] is None) == (mine[0] is None), took, there, mine)


class Nobody(object):
    def ask(self, *args):
        raise apart.Gone("not yet")


f, n = scans.Floor(), [0]
f.apart, f.plane = Nobody(), lambda *args: n.append(1)
for i in range(60):
    f.feed([(d, 2.0 + (d * 7 + i * 31) % 50 / 25.0) for d in range(0, 360, 2)], {"flip": False, "turn": 0.0}, (50, 0), 10.0 + i, 0.3, True, (0.1 * i, 0.0, 0.3 * i))
check("without that program he leaves it out, and doesn't stop to work on it", len(f.rows) > 20 and n == [0], len(f.rows), n)

# The depth camera's pictures
import depth                            # noqa: E402

raw = np.full((480, 848), 2000, np.uint16)
raw[:, 300:420] = 1400
raw[300:, 500:] = 1700
mount = {"camera": 1.0, "tilt": 0.0, "fov": 69.0, "ahead": 0.0, "side": 0.0, "yaw": 0.0, "lean": 0.0, "bend": 0.0, "back": False}
lens = 600.0, 600.0, 424.0, 240.0
try:
    here = deep_ride.view(raw, lens, mount)
except Exception as e:
    here = None
    check("a picture of distances can be read", False, e)
if here is not None:
    got = a.ask("look", 1, raw, lens, mount), a.ask("look", 2, raw, lens, mount)
    there = a.ask("compare", 1, 2, (0.0, 0.03, 0.0), True)
    mine = deep_ride.laid(here, here, (0.0, 0.03, 0.0), True)
    check("two pictures of distances are compared as here", got == (True, True) and mine is not None and there is not None and np.allclose(mine[0], there[0], atol=1e-6), got, mine, there)
check("a picture that it doesn't have", a.ask("compare", 1, 77, (0, 0, 0), True) == "gone")

# It ends or hangs
os.kill(a.proc.pid, signal.SIGKILL)
begun = time.monotonic()
try:
    a.ask("lay", apart.packed(one), None, apart.packed(two), (0, 0, 0), (0, 0, 0))
    check("it was killed: he works it out himself", False)
except apart.Gone:
    check("it was killed: he works it out himself", time.monotonic() - begun < 2)
a.close()
check("and it comes back", ready(a))
os.kill(a.proc.pid, signal.SIGSTOP)
begun, pid = time.monotonic(), a.proc.pid
try:
    a.ask("lay", apart.packed(one), None, apart.packed(two), (0, 0, 0), (0, 0, 0), most_s=0.5)
    check("it hangs: he doesn't wait long", False)
except apart.Gone:
    check("it hangs: he doesn't wait long", time.monotonic() - begun < 3 and not os.path.exists("/proc/%d" % pid), time.monotonic() - begun)
a.close()

r = scans.Rider(lambda: None, lambda: {})
check("without it he goes on by himself", r.apart is None and deep_ride.DeepRider(lambda: None).apart is None)
print("RESULT %d failed" % len(bad))
sys.exit(1 if bad else 0)
