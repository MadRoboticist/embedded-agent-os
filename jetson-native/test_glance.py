#!/usr/bin/env python3
"""What he recognizes from other spots tells which way he looks and where he is, and ties a new photo to the old ones before anything is drawn twice."""
import json
import math
import os
import sys
import tempfile
import types

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import apart
import scans
import stitch
import weld

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


class Lens(object):
    key = 1

    def eye(self, pose):
        return pose[0] + 0.2 * math.sin(pose[2]), pose[1] + 0.2 * math.cos(pose[2]), 1.0


def view(n, pose):
    return types.SimpleNamespace(n=n, pose=pose, back=False, cam=None, at=np.zeros((500, 2)), what=None, scan=None)


st = stitch.Stitch(folder=tempfile.mkdtemp())
st._lens = lambda v: Lens()
true = (1.0, 2.0, 0.6)
olds = [view(1, (0.0, 0.0, 0.0)), view(2, (2.5, 0.5, 0.3)), view(3, (-1.0, 2.5, 1.0))]


def seen(a, truth=true, far=None, n=80):
    """What pair() says when v was taken at truth."""
    (x, y, _), (p, q, _) = Lens().eye(a.pose), Lens().eye(truth)
    return a, {"turn": stitch.turned(truth[2] - a.pose[2]), "way": stitch.turned(math.atan2(p - x, q - y) - a.pose[2]), "far": far, "n": n, "of": n, "s": (0.01, 0.02)}


v = view(9, true)
off = (1.3, 1.6, 0.9)                           # 0.5 m and 17 degrees beside it
got = weld.settled(st, v, off, [seen(a) for a in olds], 0.5, 0.2)
check("three photos from other spots: where he looks, and where he is", got and abs(got[0][2] - 0.6) < 0.01 and math.hypot(got[0][0] - 1, got[0][1] - 2) < 0.08, got)
got = weld.settled(st, v, off, [seen(olds[0], n=90)], 0.5, 0.2)
check("one good one tells which way he looks, and the place is no farther off than before", got and abs(got[0][2] - 0.6) < 0.01 and math.hypot(got[0][0] - 1, got[0][1] - 2) <= 0.51, got)
check("one with few details tells nothing", weld.settled(st, v, off, [seen(olds[0], n=45)], 0.5, 0.2) is None)
check("two that contradict each other tell nothing", weld.settled(st, v, off, [seen(olds[0]), seen(olds[1], (1.0, 2.0, 2.0))], 0.5, 0.2) is None)
check("two can't turn him all around", weld.settled(st, v, (1.0, 2.0, -2.0), [seen(a) for a in olds[:2]], 0.5, 0.05) is None)
got = weld.settled(st, v, (1.0, 2.0, -2.0), [seen(a) for a in olds], 0.5, 0.05)
check("three can", got and abs(got[0][2] - 0.6) < 0.01, got)
got = weld.settled(st, v, off, [], 0.5, 0.2, [(0.6, 0.03, 100)])
check("a photo from this very spot tells which way he looks", got and abs(got[0][2] - 0.6) < 0.01 and got[0][:2] == off[:2], got)

# He has gone around and come back, and lost 1 m and 30 degrees on the way: the photo of what he saw at first closes the circle
info = np.diag([0.2 ** -2, 0.2 ** -2, 0.15 ** -2])
way = [(0.0, 0.0, 0.0), (1.0, 1.5, 0.8), (2.5, 1.5, 2.0), (2.5, 0.0, 3.0), (1.0, -0.5, -2.0), (0.6, -0.6, -0.4)]
drift = lambda k: (0.2 * k, 0.05 * k, 0.1 * k)
st.views = [view(20 + k, tuple(a + b for a, b in zip(p, drift(k)))) for k, p in enumerate(way)]
st.links = [(a.n, b.n, stitch.sub(a.pose, b.pose), info, "moves") for a, b in zip(st.views, st.views[1:])]
last = st.views[-1]
was = math.hypot(last.pose[0] - way[-1][0], last.pose[1] - way[-1][1]), abs(last.pose[2] - way[-1][2])
rows = weld.bearings(st, last, last.pose, [seen(a, way[-1]) for a in st.views[:1]])
st.links += [(a.n, last.n, rel, i, weld.KIND) for a, rel, i in rows]
st.solve()
now = math.hypot(last.pose[0] - way[-1][0], last.pose[1] - way[-1][1]), abs(stitch.turned(last.pose[2] - way[-1][2]))
check("seeing again what he saw at first puts the direction right", was[1] > 0.45 and now[1] < 0.06, (was, now))
check("and the place comes nearer, too", now[0] < 0.8 * was[0], (was, now))

fit = [seen(a, last.pose) for a in st.views[:1]]
check("what fits to the photos that show the same may stay", weld.against(st, last, fit) == (0, 1), weld.against(st, last, fit))
turned_ = [seen(a, last.pose[:2] + (last.pose[2] + 0.55,)) for a in st.views[:2]]
check("what is drawn turned away from them is a second copy", weld.against(st, last, turned_) == (2, 0), weld.against(st, last, turned_))

some = weld.beside(st, view(9, (0.5, 0.0, 0.0)), (0.5, 0.0, 0.0))
check("compared with photos that look about the same way, not with those behind him", some and all(abs(stitch.turned(a.pose[2])) < weld.LOOKS_H + 0.2 for a in some), [a.pose for a in some])


class Gone(object):
    def ask(self, *a, **k):
        raise apart.Gone("not yet")


check("the other program isn't there yet: he goes on without", weld.Glance(Gone())(st, view(9, (0.5, 0.0, 0.0)), (0.5, 0.0, 0.0)) == [])


class There(object):
    def __init__(self):
        self.sent, self.lost = [], True

    def ask(self, name, what, most_s=0):
        if name == "photos":
            self.sent.append(len(what))
            return True
        if self.lost:
            self.lost = False
            return "gone"
        return [{"n": 100} for _ in what]


st.key, there = object(), There()
glance = weld.Glance(there)
got = glance(st, last, last.pose)
check("the other program has begun anew: it gets the photos again", got and there.sent[0] == there.sent[1] == len(got) + 1, there.sent)
glance(st, last, last.pose)
check("and then only the new one", there.sent[2] == 1, there.sent)

fresh = view(None, None)                        # as look() gives it, before it is kept
check("a photo that isn't on the map yet has no place of its own", len(glance(st, fresh, last.pose)) == len(got))

# He doesn't know where he is at all. What both cameras saw at two moments, each a little, is lined up at once
def said(truth, moments, some, back=(), far=None, n=60):
    """moments: where he was by his own moves, counted from the unknown place truth."""
    out = []
    for k, c in enumerate(moments):
        c = stitch.add(c, (0.0, 0.0, math.pi)) if k in back else c
        out += [(a, dict(seen(a, stitch.add(truth, c), far, n)[1], v=view(9, None)), c) for a in some[k]]
    return out


start, moves = (1.0, 2.0, 2.2), [(0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.3, 0.8, 0.5)]
says = said(start, moves, [olds[:1], olds[1:2], olds[2:]], back=(1,))
got = weld.anywhere(st, says)
check("three photos, by both cameras and from two spots, tell where he is", got and got[1] is not None and math.hypot(got[0][0] - 1, got[0][1] - 2) < 0.05 and abs(stitch.turned(got[0][2] - 2.2)) < 0.01, got)
got = weld.anywhere(st, says[:1])
check("a single one doesn't", got is None, got)
got = weld.anywhere(st, said(start, moves[:1], [olds[:1] * 2]))
check("two along the same line of sight tell the direction, not the place", got and got[1] is None and abs(stitch.turned(got[0][2] - 2.2)) < 0.01, got)
check("two that contradict each other: he waits", weld.anywhere(st, says[:1] + said((1.0, 2.0, -1.0), moves[:1], [olds[1:2]])) is None)
got = weld.anywhere(st, says + said((4.0, -1.0, 0.4), moves[:1], [olds[1:2]]))
check("one wrong among four doesn't lead him astray", got and got[1] is not None and math.hypot(got[0][0] - 1, got[0][1] - 2) < 0.1, got)
st.key = object()
everywhere = glance.all_over(st, fresh)
check("then every photo of the map is looked through", len(everywhere) == len(st.views) and all(p["v"] is fresh for _, p in everywhere), len(everywhere))
check("without the other program he can't", weld.Glance(Gone()).all_over(st, fresh) is None)

# What the scanner measures while he drives is kept for the file of a map
turn, told, now_ = [None], [None], [0.0]
r = scans.Rider(lambda: turn[0], lambda: dict(turn=0.0, ahead=0.0, right=0.0, flip=False, height=0.45, tilt=0.0, lean=0.0), told=lambda: told[0], clock=lambda: now_[0])
room = lambda y: [(d, min(3.0 / max(1e-6, abs(math.sin(math.radians(d)))), (4.0 - y if math.cos(math.radians(d)) > 0 else 4.0 + y) / max(1e-6, abs(math.cos(math.radians(d)))))) for d in range(0, 360, 3)]
for k in range(1, 13):
    now_[0], told[0] = 0.1 * k, (50, 0, 0) if k > 4 else (0, 0, 0)
    turn[0] = k, now_[0], room(0.03 * max(0, k - 4))
    r.step()
rides = json.loads(json.dumps(r.rides()))
check("only while he is told to drive", len(rides) == 8 and rides[0][0] == 5 and sum(r.why.values()) == 8, (len(rides), dict(r.why)))
check("and it says that the scanner followed him", r.why["follows"] >= 7, dict(r.why))
import base64
raw = np.frombuffer(base64.b64decode(rides[-1][2]), np.uint16).reshape(-1, 2)
check("the turn can be read back", len(raw) == 120 and abs(raw[0, 1] / 1000.0 - (4.0 - 0.03 * 8)) < 0.002 and abs(raw[1, 0] / 64.0 - 3.0) < 0.02, raw[:2])
turn[0], now_[0] = (13, 1.3, room(0.24)[::12]), 1.3
r.step()
turn[0], now_[0] = (14, 1.4, [(d, 0.2) for d in range(0, 360, 3)]), 1.4
r.step()
check("why it lost him is counted", sum(c for k, c in r.why.items() if k not in ("follows", "begins")) >= 1, dict(r.why))
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
