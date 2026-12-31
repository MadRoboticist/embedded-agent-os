#!/usr/bin/env python3
"""Following him by the laser scanner. The room, what stands in it and the scanner are made up, with the noise of a real one."""
import math
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHT_ROOT"] = tempfile.mkdtemp()
try:
    import numpy as np
except ImportError:
    print("SKIP: no numpy")
    sys.exit(0)
import lidar
import scans
from test_scans_room import box, scan

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


# A garage of 6 by 9 metres with a door at each end, straight across from each other
GARAGE = box(-3, 3, -4.5, 4.5) + box(-1.4, 1.4, 4.4, 4.5) + box(-1.4, 1.4, -4.5, -4.4)
for b in ((-2.9, -2.2, -2, 1.5), (2.3, 2.9, -3.5, -1.2), (1.6, 2.2, 1.2, 1.8), (-1.9, -1.5, 2.6, 3.4), (.9, 1.5, -2.6, -2.2), (-1.2, -1, -3, -2.8), (2.4, 2.9, 2.6, 4.2), (-2.6, -2.2, 3.4, 3.8)):
    GARAGE = GARAGE + box(*b)


SITS = {"turn": 0.0, "ahead": -0.4, "right": 0.0, "height": 0.45, "flip": False}


def one(pose, walls=GARAGE, s=SITS, **k):
    r = scans.Rider(lambda: None, lambda: s)
    return r._take_scan(scan(pose, walls, s, **k), 0.1, s)


def off(got, want):
    return math.hypot(got[0] - want[0], got[1] - want[1]), abs(math.degrees(scans.turned(got[2] - want[2])))


def drive(way, s, real, walls=GARAGE, own=(), told=None, r=None, hz=10):
    """Follow him: way(t) -> (forward, turn) speeds, until it returns None. (rider, true pose at the end, sums of take())"""
    now, at, n, pose, last = [100.0], [None], [0], [0.0, 0.0, 0.0], [None]
    made = scans.Rider(lambda: last[0], lambda: s, lambda: at[0], lambda: now[0], lambda new, text: s.update(new))
    if r is not None:
        made.own, made._sits = r.own, r._sits
    r = made
    seen, begin, nones = (0.0, 0.0, 0.0), None, 0
    while True:
        v = way(now[0] - 100.0)
        if v is None:
            break
        at[0] = (100 * v[0], 100 * v[1] * 2, 0) if told is None else told(v)
        now[0] += 1.0 / hz
        for _ in range(10):
            pose[:] = scans.add(pose, (0.0, v[0] / hz / 10, v[1] / hz / 10))
        n[0] += 1
        last[0] = n[0], now[0], scan(pose, walls, real, own=own, moves=(0, v[0], v[1]), period=1.0 / hz)
        r.step()
        got = r.take()
        if got is None:
            nones += 1
        elif begin is None:
            begin = tuple(pose)
        else:
            seen = scans.add(seen, got[:3])
    return r, scans.sub(begin or (0, 0, 0), pose), seen, nones


def again(r):
    """Another one that knows already what belongs to him."""
    new = scans.Rider(lambda: None, lambda: SITS)
    own, new._sits = r.own, r._sits
    new.own = own
    return new


t0 = time.time()
a = one((0, 0, 0))
worst = [0, 0]
for p in ((0, 0, 0.1), (.05, .1, -.05), (0, 0, 1.6), (0, 0, 3.1), (.8, 1.1, .7), (-.6, -1.3, 2.4), (1.0, -1.5, -1.2)):
    b = one(p)
    got = scans.match(a, b, (p[0] + .06, p[1] - .05, p[2] + .04))
    d = off(got[0], p) if got else (9, 9)
    worst = [max(k) for k in zip(worst, d)]
check("one scan laid over another gives the way and the turn", worst[0] < 0.03 and worst[1] < 0.5, worst)
fine = 0
for p, g in (((.5, .8, .4), (.3, 1.1, .1)), ((-.6, .3, -1.0), (-.2, 0, -.7)), ((0, 0, 2.0), (.3, .3, 1.6))):
    got = scans.match(a, one(p), g, 0.5, 0.45)
    fine += bool(got and off(got[0], p)[0] < 0.03)
check("a poor guess is searched around", fine == 3, fine)
wrong = [scans.match(a, one(p), g, .1, .08) for p, g in (((0, 0, math.pi), (0, 0, 0)), ((0, 0, 0), (0, 0, math.pi)), ((0, 0, 0), (0, 1.0, 0)), ((1, 1, 1), (0, 0, 0)))]
check("the door behind him is not taken for the one before him", not any(wrong), wrong)
shed = box(-1.5, 2.2, -2, 1.2) + box(.6, 1.2, -.4, .2)
check("another room doesn't fit", scans.match(a, one((0, 0, 0), shed), (0, 0, 0), .5, .5) is None)
hall = [((-1, -40), (-1, 40)), ((1, -40), (1, 40))]
got = scans.match(one((0, 0, 0), hall), one((0, .3, .05), hall), (0, 0, 0), .1, .08)
check("in a long plain corridor he knows his turn, and that he doesn't know the way", got and scans.held(got[1])[0] > scans.WEAK_M and abs(got[0][2] - .05) < .01, got and scans.held(got[1]))
person = box(.5, .9, 1.5, 1.8)
got = scans.match(a, one((.1, .1, .3), GARAGE + person), (.1, .1, .3), .1, .08)
check("a person who came in doesn't matter", got and off(got[0], (.1, .1, .3))[0] < .03, got and off(got[0], (.1, .1, .3)))
t1 = time.time()
b = one((.1, .1, .1))
t2 = time.time()
for _ in range(20):
    scans.match(a, b, (0, 0, 0))
print("one match: %.1f ms" % ((time.time() - t2) * 50))

r, real, seen, nones = drive(lambda t: None if t > 40 else (0, 0) if t < 1 else (0, math.radians(10)), dict(SITS), SITS)
d = off(seen, real)
check("a slow turn all around is measured", d[0] < 0.04 and d[1] < 1.0 and nones <= 1 and abs(math.degrees(r.total) - 390) < 3, (d, nones, math.degrees(r.total)))
r, real, seen, nones = drive(lambda t: None if t > 12 else (0, 0) if t < 1 else (.35 * math.sin(t), .8 * math.cos(t * .7)), dict(SITS), SITS)
d = off(seen, real)
check("quick driving too", d[0] < 0.06 and d[1] < 1.0 and nones <= 1, (d, nones, real))
r, real, seen, nones = drive(lambda t: None if t > 8 else (0, 0), dict(SITS), SITS)
check("while he stands he doesn't creep", seen == (0.0, 0.0, 0.0), seen)

arm = box(-.36, -.30, .3, .8) + box(-.4, .4, -1.9, -1.0)
r, real, seen, nones = drive(lambda t: None if t > 25 else (0, 0) if t < 1 else (0, math.radians(20)), dict(SITS), SITS, own=arm)
k, first = r.own.mask, nones
r, real, seen, nones = drive(lambda t: None if t > 25 else (0, 0) if t < 1 else (0, math.radians(20)), dict(SITS), SITS, own=arm, r=again(r))
d = off(seen, real)
check("a trailer behind him that hides a third of the room", d[1] < 1.5 and d[0] < .06 and first <= 4, (d, nones, first))
check("is known to belong to him", 15 < k.sum() < 110 and bool(k[scans.BINS // 2]), int(k.sum()))

for name, real_turn, way in (("on the first turn", 170.0, lambda t: None if t > 14 else (0, 0) if t < 1 else (0, .2)), ("on the first way", 12.0, lambda t: None if t > 14 else (0, 0) if t < 1 else (.15, .0))):
    s = dict(SITS)
    told = []
    r, *_ = drive(way, s, dict(SITS, turn=real_turn))
    check("a scanner that sits turned otherwise than was said shows %s" % name, abs(scans.turned(math.radians(s["turn"] - real_turn))) < math.radians(15 if real_turn > 90 else 3), s["turn"])
s = dict(SITS)
drive(lambda t: None if t > 14 else (0, 0) if t < 1 else (0, .2), s, dict(SITS, flip=True))
check("one that sits upside down too", s["flip"], s)
s = dict(SITS)
drive(lambda t: None if t > 22 else (0, 0) if t < 1 else (.15, 0) if t < 9 else (0, .4) if t < 14 else (-.12, .05), s, SITS)
check("and one that sits right stays as it is", s == SITS, s)

# Tipped down toward his back, it sees the floor there as a straight line that goes with him
ahead, spin = (lambda t: None if t > 14 else (0, 0) if t < 1 else (.12, 0)), (lambda t: None if t > 16 else (0, 0) if t < 1 else (0, math.radians(9)))
tip = dict(SITS, tilt=20.0, lean=4.0)
r, real, seen, nones = drive(ahead, dict(tip), tip)
check("a tipped scanner doesn't take the floor for a wall", off(seen, real)[0] < 0.04 and real[1] > 1.4, (seen, real))
s = dict(SITS)
drive(spin, s, tip)
check("how it is tipped shows when he turns", abs(s.get("tilt", 0) - 20) < 1 and abs(s.get("lean", 0) - 4) < 1, s)
drive(lambda t: None if t > 32 else (0, math.radians(9)), s, SITS)
check("and that it was put level", s["tilt"] == s["lean"] == 0, s)
was, tip = scans.Floor.plane, dict(SITS, tilt=8.0, height=0.28)
level = lidar.axes({"tilt": 0.5, "lean": 5.0})
scans.Floor.plane = lambda *k: (-level[0][2], -level[1][2])          # a row of things that lies like a floor, as in his garage
s = dict(tip)
drive(lambda t: None if t > 40 else (0, math.radians(9)), s, tip)
check("a scanner that nobody has moved stays tipped as it was, whatever else looks like a floor", s["tilt"] == 8.0 and not s.get("lean"), s)
scans.Floor.plane = was
s = dict(tip, tilt=0.5, lean=5.0)
drive(lambda t: None if t > 40 else (0, math.radians(9)), s, tip, box(-6, 6, -7, 7) + box(1.5, 2, 3, 4))
check("and from a wrong tilt he finds back to the right one", abs(s["tilt"] - 8.0) < 1.5 and abs(s["lean"]) < 1.5, s)
r, went, seen, nones = drive(spin, dict(SITS), dict(SITS, tilt=17.0), [((-15, 4), (15, 4))])
check("turning on the spot before a long wall he doesn't slide along it", math.hypot(r.pose[0], r.pose[1]) < 1.2 and r.leaps, (r.pose, r.leaps))
r = scans.Rider(lambda: None, lambda: SITS)
r._goes((60, 0, 0), 10.0)
check("he may roll on for a moment", r._goes((0, 0, 0), 11.0) and not r._goes((0, 50, 0), 12.0) and r._goes(None, 13.0))
r._slides((0.0, 0.0, 0.0), True)
check("a little way beside the spot is his", not r._slides((0.2, 0.1, 0.0), False))
check("more is not, until he is told to drive", r._slides((0.5, 0.1, 0.0), False) and not r._slides((0.5, 0.1, 0.0), True) and not r._slides((0.6, 0.1, 0.0), False))
# Level, in a garage, and he turns fast: walls that he looks along seem to be seen through. That was taken for a floor, and then a wall may be missing
def tour(places, w=.06):
    """He turns once around at each place, then drives to the next: (x, y, h, how far he turned in this tenth of a second)."""
    (x, y), h = places[0], 0.0
    for to in places[1:]:
        d = scans.turned(math.atan2(to[0] - x, to[1] - y) - h - 105 * w)
        for k in range(105 + int(abs(d) / w)):
            v = w if k < 105 else math.copysign(w, d)
            h += v
            yield x, y, h, v
        n = int(math.hypot(to[0] - x, to[1] - y) / .035)
        x0, y0 = x, y
        for k in range(1, n + 1):
            x, y = x0 + (to[0] - x0) * k / n, y0 + (to[1] - y0) * k / n
            yield x, y, h, 0.0


F, s, t, some = scans.Floor(), dict(SITS, tilt=0.0, lean=0.0, height=.46), 0.0, []
room = box(-4, 5, -4.5, 5) + box(-3.6, -2.8, 1.3, 3.7) + box(4.35, 4.85, -.2, 2.3) + box(2.8, 3.6, -3.6, -2.8)
for x, y, h, v in tour([(0, 0), (-1.5, -3), (1.5, 3.5), (3.3, .5), (0, 0)]):
    t += 0.1                                    # the scan is a little older than the place that he believes to have it from
    some.append(F.feed(scan((x, y, h - 1.5 * v), room, s), s, (0, 40) if v else (50, 0), t, v, True, (x, y, h)))
check("a level scanner is not taken for tipped when he turns fast", not any(some), [q for q in some if q][:2])
for bend in (.15, .3):
    s = dict(SITS)
    drive(spin, s, dict(SITS, tilt=17.0, bend=bend))
    check("a floor that slopes away on one side is still the floor", abs(s.get("tilt", 0) - 17) < 3, (bend, s))
far = box(-6, 6, -7, 7) + box(1.5, 2, 3, 4)
for t, l, said in ((6, 2, 0), (6, 1, 12), (0, 0, 0), (2, 0, 0)):
    s = dict(SITS, tilt=said)
    drive(lambda t_: None if t_ > 30 else (0, math.radians(9)), s, dict(SITS, tilt=t, lean=l), far)
    want = (t, l) if t > 3 or said else (0, 0)
    check("a small tilt of %d shows, too, if %d was said" % (t, said), abs(s.get("tilt", 0) - want[0]) < 1.5 and abs(s.get("lean", 0) - want[1]) < 1.5, s)
s = dict(SITS)
drive(spin, s, SITS, own=box(-.6, .6, -2.2, -1.2))
check("the straight front of a trailer is no floor", not s.get("tilt"), s)


class Felt(object):
    """A motion sensor that felt no turn."""
    heard = 0
    live = staticmethod(lambda: True)
    turned = staticmethod(lambda a, b: 0.0)

    def compare(self, at, total):
        self.heard += total is not None


now, turn = [100.0], [None]
r = scans.Rider(lambda: turn[0], lambda: SITS, lambda: (0, 30, 0), lambda: now[0], gyro=Felt())
for n, h in enumerate((0, 0, .09, .18, .18)):
    now[0] += .1
    turn[0] = n + 1, now[0], scan((0, 0, h), GARAGE, SITS)
    r.step()
check("a turn that the motion sensor didn't feel isn't believed, but counted against it", r.odd == 2 and r.gyro.heard >= 3, (r.odd, r.gyro.heard))


class Feels(Felt):
    """One that feels a turn of 0.3 rad a second."""
    turned = staticmethod(lambda a, b: 0.3 * (b - a))


def spun(gyro, pose, holes=0, s=SITS):
    """How far he turned in 10 s at 0.3 rad a second: (rider, by its count). pose(h): where the scanner has him then. Every so many turns next to nothing comes back."""
    r = scans.Rider(lambda: turn[0], lambda: s, lambda: (0, 30, 0), lambda: now[0], gyro=gyro)
    for n in range(101):
        now[0] += .1
        got = scan(pose(.03 * n), GARAGE, s, moves=(0, 0, .3), period=.1)
        turn[0] = n + 1, now[0], [(q[0], 0.1) for q in got] if holes and n % holes == holes - 1 else got
        r.step()
    return r, r.total


for name, g in (("with", Feels()), ("without", None)):
    r, h = spun(g, lambda h: (0, 0, h), 4)
    check("a scanner that loses him again and again leaves no piece of the turn out, %s motion sensor" % name, r.breaks > 15 and abs(h - 3.0) < 0.12, (r.breaks, h))
r, h = spun(Feels(), lambda h: (0, 0, .5 * h))
check("one that is held back by something that goes along with him is put right by the motion sensor", r.unfair >= 2 and abs(h - 3.0) < 0.36, (r.unfair, h))
r, h = spun(Feels(), lambda h: (0, 0, h))
check("and one that is right is left alone", r.unfair == 0 and r.breaks <= 1 and abs(h - 3.0) < 0.03, (r.unfair, r.breaks, h))
import lidar
check("floor that slopes is no wall, low things close by and all in a level beam are there", 0.2 < lidar.lowest(3.0, 0.2, 0.45) and 0.16 > lidar.lowest(0.6, 0.16, 0.45) and lidar.lowest(6.0, 0.4, 0.45) == lidar.FLOOR_M)
# It falls behind and the motion sensor answers instead. What that told isn't told again when it is back
class Spin(object):
    """A motion sensor for somebody who turns 0.5 rad a second."""
    def __init__(self):
        self.had = 0.0

    def mark(self, at):
        self.had = at

    def take(self, at):
        got, self.had = 0.5 * (at - self.had), at
        return got

    def exact(self):
        return 0.006

    def live(self):
        return False

    def rolls(self):
        return None


import awareness
clock, late = [0.0], scans.Rider(lambda: None, lambda: SITS, lambda: (0, 30, 0), lambda: clock[0])
late.good, late.speed = True, (0.0, 0.2, 0.5)
for felt in (Spin(), None):
    asks, waits = awareness.by_all(late, [], felt, lambda: clock[0])
    late._log.clear()
    late.pose, late.at, late._until = (0.0, 0.0, 0.5 * clock[0]), clock[0], None
    late._taken = late.pose
    late._log.append((late.at, late.pose))
    if felt:
        felt.mark(clock[0])
    start, turned_, gaps, since = clock[0], 0.0, 0, clock[0]
    for n in range(1, 400):
        clock[0] = start + n * 0.05
        if n % 16 == 0:                                         # a scan now and then, and it is some time old
            late.at = clock[0] - (0.2 if felt else 0.05)       # the wheels don't know from when on they are asked
            late.pose = (0.0, 0.0, 0.5 * late.at)
            late._log.append((late.at, late.pose))
            late._new = True
        if waits():                                             # as Awareness does: the next scan will tell
            continue
        told_ = asks()
        gaps += told_ is None or len(told_[4]) > 1 and told_[4][0] is None
        turned_ += told_[2] if told_ else 0.5 * (clock[0] - since) if felt is None else 0.0       # without either his wheels tell, about all since
        since = clock[0]
    check("the laser scanner and %s take turns %d times, and nothing counts twice" % ("the motion sensor" if felt else "his wheels", gaps),
          gaps > 20 and abs(turned_ - 0.5 * (clock[0] - start)) < (0.2 if felt else 0.8), (gaps, turned_, 0.5 * (clock[0] - start)))

# He rolls on for a hand's breadth while he begins to turn. That must not look as if the scanner sat turned on him
for roll, off in ((0.2, 0.0), (0.0, 0.0), (0.0, 0.7)):
    hd, said, last = scans.Heading(), [], (0.0, 0.0, 0.0)
    for i in range(1, 26):
        h = 0.1 * min(i, 25 - i // 2)
        go = roll * (1 - math.exp(-i / 3.0))
        pose = (go * math.sin(0.0), go, h)
        # As the scanner tells it when it really sits off to the right of what was said
        c = lambda q: (q[0] * math.cos(off) - q[1] * math.sin(off), q[0] * math.sin(off) + q[1] * math.cos(off))
        eye = np.array((0.0, -0.35))
        true = np.array(c(eye))                             # where the axle's middle is by the wrong frame is turned about the scanner
        mid = eye - true                                    # the fixed place, in the frame that is believed
        turn_ = np.array([[math.cos(h), math.sin(h)], [-math.sin(h), math.cos(h)]])
        t = mid - turn_.dot(mid) + np.array((0.0, go))
        p = (t[0], t[1], h)
        got = hd.feed(scans.sub(last, p), (0, 30), p, tuple(eye))
        last = p
        said.append(got)
    said = [s for s in said if s is not None]
    check("turning tells how the scanner sits, rolling on doesn't (%.1f, %.1f)" % (roll, off), bool(said) == bool(off) and all(abs(abs(s) - off) < 0.05 for s in said), said[:2])

r = scans.Rider(lambda: None, lambda: SITS, lambda: (30, 0, 0), lambda: now[0])
r.good, r.at = True, now[0]
before = r.live()
said = [r.contradicts((0, 0, 0, True, scans.EXACT), (0, .02, 0, True)) for _ in range(20)]
check("he drives and it says that he stands: then the cameras count", before and not said[0] and said[-1] and not r.live())
now[0] += scans.DOUBT_S + 1
r.at = now[0]
check("later it may try again", r.live() and not any(r.contradicts((0, .02, 0, True, scans.EXACT), (0, .02, 0, True)) for _ in range(40)))

print("%d passed, %d failed, %.0f s" % (good, bad, time.time() - t0))
sys.exit(bool(bad))
