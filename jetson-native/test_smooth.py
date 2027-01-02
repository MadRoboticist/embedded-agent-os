#!/usr/bin/env python3
"""Smoother driving to a tapped spot: smooth.py. Python 3.6."""
import math
import os

import smooth

fails = []


def check(name, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  " + repr(detail)))
    if not ok:
        fails.append(name)


for k in list(os.environ):
    if k.startswith("DRIVE_SMOOTH"):
        del os.environ[k]
check("on by default", all(smooth.settings().values()), smooth.settings())
os.environ["DRIVE_SMOOTH"] = "0"
check("DRIVE_SMOOTH=0 turns all of it off", not any(smooth.settings().values()), smooth.settings())
del os.environ["DRIVE_SMOOTH"]
os.environ["DRIVE_SMOOTH_SLEW"] = "0"
check("one part can be turned off alone", smooth.settings()["aim"] and not smooth.settings()["slew"], smooth.settings())
del os.environ["DRIVE_SMOOTH_SLEW"]

# aim: a path straight ahead, he faces a little to the right
path = [(0.0, 0.5, False), (0.0, 1.0, False), (0.0, 2.0, False)]
straight = smooth.aim(path, (0.0, 0.0, 0.0))
check("straight ahead: no turn", straight == 0.0, straight)
little = smooth.aim(path, (0.0, 0.0, 0.15))
check("facing a little right of the path: a small turn left", little is not None and -0.2 < little < 0, little)
far = smooth.aim([(1.5, 0.1, False)], (0.0, 0.0, 0.0))
check("way far off to the side: left to turning on the spot", far is None, far)
check("backward: left to planner.follow", smooth.aim([(0.0, -1.0, True)], (0.0, 0.0, 0.0)) is None)
# a corner: the aim point lies on the path, so the turn grows gently toward the corner
corner = [(0.0, 0.3, False), (0.6, 0.3, False)]
c = smooth.aim(corner, (0.0, 0.0, 0.0))
check("before a corner to the right: a modest turn right", c is not None and 0 < c <= smooth.MOST_TURN, c)

# hold
g = smooth.Smoother()
g.want(0.0, 0.5, 0.2)
kept = g.want(0.1, 0.5, -0.15)
check("a short flip to the other side becomes no turn", kept[1] == 0.0, kept)
still = g.want(0.3, 0.5, 0.2)
check("back to the first side: turns that way", still[1] == 0.2, still)
g.want(0.4, 0.5, -0.15)
later = g.want(0.4 + smooth.HOLD_S + 0.05, 0.5, -0.15)
check("the other side asked for HOLD_S in a row: he turns that way", later[1] == -0.15, later)
g2 = smooth.Smoother()
g2.want(0.0, 0.5, 0.2)
strong = g2.want(0.1, 0.5, -0.4)
check("a strong turn the other way is not held back", strong[1] == -0.4, strong)
g3 = smooth.Smoother()
g3.want(0.0, 0.0, 0.3)
spot = g3.want(0.1, 0.0, -0.3)
check("turning on the spot is not held", spot[1] == -0.3, spot)

# slew
s = smooth.Smoother()
s.gave_stick(0.0, 0.0, 0.0)
a = s.gave_stick(0.1, 0.6, 0.0)
check("the stick grows no faster than RISE a second", abs(a[0] - smooth.RISE * 0.1) < 1e-9, a)
b = s.gave_stick(0.2, 0.05, 0.0)
check("a smaller stick is given at once", b[0] == 0.05, b)
s.gave_stick(0.3, 0.5, 0.4)
r = s.gave_stick(0.4, 0.5, -0.4)
check("changing sides is given at once", r[1] == -0.4, r)
z = s.gave_stick(0.5, 0.0, 0.0)
check("rest is given at once", z == (0.0, 0.0), z)
off = smooth.Smoother(dict(aim=False, hold=False, slew=False, ease=False))
off.gave_stick(0.0, 0.0, 0.0)
check("switched off: the stick is unchanged", off.gave_stick(0.1, 0.6, 0.3) == (0.6, 0.3))
check("switched off: what is wanted is unchanged", off.want(0.1, 0.6, -0.45, path, (0.0, 0.0, 0.3)) == (0.6, -0.45))

# ease
e = smooth.Smoother()
check("fresh: full", e.ease(0.6, 0.2, ((0.5, 2.0), (1.0, 3.0))) == (0.6, 0.2))
f, t = e.ease(0.6, 0.2, ((0.5, 2.0), (2.7, 3.0)))
check("a look near its limit: less forward, same turn", 0.4 * 0.6 - 1e-9 <= f < 0.6 and t == 0.2, (f, t))
f, t = e.ease(0.6, 0.2, ((0.5, 2.0), (3.0, 3.0)))
check("at the limit: no less than EASE_LEAST", abs(f - 0.6 * smooth.EASE_LEAST) < 1e-9, f)
f, t = e.ease(0.0, 0.3, ((1.9, 2.0), (0.1, 3.0)))
check("turning on the spot: an old place eases the turn", abs(t) < 0.3, t)

# score
sc = smooth.Score()
for i in range(101):
    sc.add(i * 0.1, 0.5, 0.3 if (i // 10) % 2 == 0 else -0.3)
sc.stopped()
w = sc.words()
check("score counts the turn changing sides", w is not None and "changed sides 5" in w or "changed sides 6" in w, w)
print(w)
print("FAILED: %s" % fails if fails else "all passed")
