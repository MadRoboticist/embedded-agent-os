#!/usr/bin/env python3
"""He is elsewhere on his map than he believes: the photos of two cameras that agree put him there, a single one doesn't."""
import math
import os
import sys
import tempfile
import threading
import types

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awareness
import stitch

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


class Map(object):
    """Its find() says what the test wants."""
    views, says, out = [1], None, None

    def find(self, v):
        return self.says

    def facing(self, v, pose):
        return None

    def take_out(self, odd):
        self.out = set(odd)


def him():
    m = object.__new__(awareness.Awareness)
    m.now, m.at, m.put = 100.0, (0.0, 0.0, 0.0), []
    m._clock, m._pose, m._lock, m.odo = lambda: m.now, lambda: m.at, threading.RLock(), (0.0, 0.0, 0.0)
    m.m, m.felt, m._faced, m._said_odd = {"map": "a"}, None, None, -99.0
    m._settled, m._said_rooted, m._still_since, m._misses, m._since = None, -99.0, 0.0, 0, None
    m.m["lost"], m.unsure, m.note, m.carried, m.strange, m._drove_m, m._claims = False, False, "", False, False, 0.0, []
    m._held, m._said_held = None, -99.0
    m._search, m._other, m._sees, m._odd, m._missed, m.stitch = {}, None, {}, {7}, [], Map()
    m._corrected = lambda was, is_, e, eh, how: m.put.append(is_) or True
    return m


def look(m, back, there, n=40, details=500, wait=10.0):
    """A photo of this camera, that the map shows from where he would stand at there."""
    m.now += wait
    cam = stitch.add(m.at, (0, 0, math.pi)) if back else m.at
    m.stitch.says = (stitch.add(there, (0, 0, math.pi)) if back else there, n) if there else None
    return m._seen_elsewhere(types.SimpleNamespace(at=[0] * details), cam, m.at, back)


m = him()
check("the front camera says that the door is farther away", look(m, False, (0.1, -2.0, 0.05)) == "maybe" and not m.put)
check("the back camera that the other one is closer: he is there", look(m, True, (0.0, -2.1, 0.0)) is True and abs(m.put[0][1] + 2.1) < 1e-6, m.put)
check("what he had put on the map meanwhile is taken out", m.stitch.out == {7} and not m._odd)
m = him()
look(m, False, (0.1, -2.0, 0.0))
check("they don't agree: he stays", look(m, True, (1.5, 0.5, 1.0)) == "maybe" and not m.put)
m = him()
look(m, True, None)
look(m, False, (0.1, -2.0, 0.0), 80)
check("one camera alone, while the other sees something that it doesn't know: he stays", look(m, False, (0.1, -2.0, 0.0), 80) == "maybe" and not m.put)
m = him()
look(m, True, None, details=3)
look(m, False, (0.1, -2.0, 0.0), 80)
check("the back camera looks at a bare wall, and the front one is very sure twice", look(m, False, (0.1, -2.0, 0.0), 80) is True)
m = him()
look(m, True, None, details=3)
look(m, False, (0.1, -2.0, 0.0))
check("and if it isn't that sure, he stays", look(m, False, (0.1, -2.0, 0.0)) == "maybe" and not m.put)
m = him()
check("it is where he believes: nothing to do", look(m, False, (0.1, 0.1, 0.05)) is False and look(m, True, (0.1, 0.1, 0.05)) is False)
m = him()
look(m, False, (0.0, -2.0, 0.0))
m.at = m.odo = (0.0, 0.5, 0.0)
check("he drove on between the two photos", look(m, True, (0.0, -1.5, 0.0)) is True)
m = him()
look(m, False, (0.1, -2.0, 0.0))
check("the same photo a second later, before he looks again, doesn't go on the map as a second copy", look(m, False, (0.1, -2.0, 0.0), wait=0.7) == "maybe")
m.at = (0.0, 0.0, 1.5)
check("but one of another direction may", look(m, False, None, wait=0.7) is False)


class Felt(object):
    total, breaks = 0.0, 0
    live = staticmethod(lambda: True)


m = him()
m.felt = Felt()
m._faces()                                      # here he recognized something
m.at, m.felt.total = (0.0, 0.0, 0.5), 0.5       # and has turned by half a radian since
look(m, False, (0.0, 0.0, 2.7))
check("two photos say that he faces another way than he felt himself turn: two cabinets that look alike", look(m, True, (0.0, 0.0, 2.7)) == "held" and not m.put, m.put)
m.at = (0.0, 0.0, 1.4)                          # something has put him wrong meanwhile
look(m, False, (0.0, 0.0, 0.5))
check("but photos that say what he felt put him right", look(m, True, (0.0, 0.0, 0.5)) is True and abs(m.put[0][2] - 0.5) < 1e-6, m.put)
m = him()
m.felt = Felt()
m._faces()
m.felt.breaks = 1
look(m, False, (0.0, 0.0, 2.7))
check("and when the motion sensor was gone meanwhile it can't say anything", look(m, True, (0.0, 0.0, 2.7)) is True)
m = him()
m._settled = "a", (0.0, 0.0, 0.0)               # his place was settled here, and he has been standing since
look(m, False, (0.1, -2.0, 0.0))
check("two photos say elsewhere, but he hasn't moved since he knew his place: he stays", look(m, True, (0.0, -2.1, 0.0)) == "held" and not m.put, m.put)
check("nor does it go on the map a little later, as a second copy", look(m, True, (0.0, -2.1, 0.0), wait=1.0) == "held", m._held)
m.unsure = True
check("nor does he begin to look for himself all over the map", m._doubt(None, m.at, m.at, False, 0.1, 0.1) is True and not m.unsure and not m._odd)
m.odo = (0.0, 0.4, 0.0)
look(m, False, (0.1, -2.0, 0.0))
check("once he has driven they count again", look(m, True, (0.0, -2.1, 0.0)) is True)

m = him()
del m._corrected
m._leap, m.pulls, m._changed, m._blindly = lambda far, how: None, {}, False, 0.0
m.m["pose"] = {"x": 0.0, "y": 0.0, "h": 0.0, "err": 0.1, "herr": 0.1}
m._pose = lambda: tuple(m.m["pose"][k] for k in "xyh")
m._corrected((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), 0.1, 0.05)
first = m._pose()
m._corrected((1.0, 0.0, 0.0), (3.0, 2.0, 1.0), 0.1, 0.05, "the laser scanner")
check("the first photo after a start puts him right, then nothing makes him jump while he stands", first == (1.0, 0.0, 0.0) and m._pose() == first, first, )
m._corrected((1.0, 0.0, 0.0), (1.05, 0.0, 0.0), 0.1, 0.05)
check("but small corrections go on", abs(m._pose()[0] - 1.05) < 1e-6)
m.odo = (0.0, 0.0, 0.5)
m._corrected((1.05, 0.0, 0.0), (3.0, 2.0, 1.0), 0.1, 0.05)
check("turning on the spot takes nobody 3 m away: he weighs 300 lb and doesn't pop up elsewhere", abs(m._pose()[0] - 1.05) < 1e-6 and len(m._claims) == 1, m._pose())
m._corrected((1.05, 0.0, 0.0), (3.0, 2.0, 1.0), 0.1, 0.05)
check("nor if the same is said again from the same spot", abs(m._pose()[0] - 1.05) < 1e-6 and len(m._claims) == 1, (m._pose(), m._claims))
m._drove_m = 2.5                        # there and back
m._corrected((1.05, 0.0, 0.0), (3.0, 2.0, 1.0), 0.1, 0.05)
check("once he has driven so far he may be put right", m._pose() == (3.0, 2.0, 1.0) and m._drove_m == 0.0, m._pose())
places = []
for i, there in enumerate([(9.0, 9.0, 0.0), (2.0, 9.0, 0.5), (9.0, 9.0, 0.0), (9.0, 9.0, 0.0)], 1):
    m._settled, m.odo, m._drove_m = ("a", (0.0, 0.0, 0.0)), (0.0, 0.6 * i, 0.0), 0.6 * i
    at = m._pose()
    m._corrected(at, (there[0], there[1] + 0.6 * i, there[2]), 0.1, 0.05)
    places.append(m._pose() != at)
# He has driven a round of 10 m and is back where he began, 1.8 m beside it by his count. That is what makes a map better, and must not wait
V = lambda n, x, y: types.SimpleNamespace(n=n, pose=(x, y, 0.0))
m.stitch.views = [V(0, 5.0, 2.0), V(1, 5.0, 7.0), V(2, 3.2, 2.0)]
m.stitch.links = [(0, 1, (0.0, 5.0, 0.0), None, "moves"), (1, 2, (0.0, -5.0, 0.0), None, "moves")]
m._claims, m._settled, m.odo, m._drove_m, m.m["pose"] = [], ("a", (0.0, 0.0, 0.0)), (0.0, 0.3, 0.0), 0.3, {"x": 3.2, "y": 2.0, "h": 0.0, "err": 0.1, "herr": 0.1}
m._corrected((3.2, 2.0, 0.0), (5.0, 2.0, 0.0), 0.1, 0.05)
check("back from a round he sees where he began, and what he lost on the way is put right at once", m._pose() == (5.0, 2.0, 0.0), m._pose())
m._settled, m.odo, m._drove_m = ("a", (0.0, 0.0, 0.0)), (0.0, 0.3, 0.0), 0.3
m._corrected((5.0, 2.0, 0.0), (5.0, 9.0, 3.1), 0.1, 0.05)
check("but the door at the other end isn't this one", m._pose() == (5.0, 2.0, 0.0), m._pose())
m.stitch = Map()
m._claims = []
m._settled, m.m["watch"] = ("a", (0.0, 0.0, 0.0)), True
check("with nothing against his place he may drive by his map", m.trusted())
for i in (1, 2):
    m.odo, m._drove_m, at = (0.0, 0.6 * i, 0.0), 0.6 * i, m._pose()
    m._corrected(at, (-9.0, 0.6 * i, 0.0), 0.1, 0.05)
check("two spots say that he is elsewhere: he doesn't move on the map, and doesn't drive by it either", m._pose() == at and not m.trusted(), (at, m._pose()))
m.now += 200.0
check("until nothing has said so for a while", m.trusted())
m._missed = [(0.0, 0.0, 0.0), (0.0, 0.5, 0.0)]
check("nor does he drive by it when it looks different from two spots than his map says", not m.trusted())
m._missed = []
check("it was the place he knew that was wrong: said from three spots it is put right, and he says so", places == [False, False, False, True] and "He didn't drive there" in m.note, (places, m.note))

def doubt(m, back, there, n=40, eyes=2, alike=False):
    """After a start, or on a map with a few photos: what does he make of a photo that the map shows from there?"""
    m.now += 1.0
    cam = stitch.add(m.at, (0, 0, math.pi)) if back else m.at
    m.stitch = types.SimpleNamespace(place=lambda *a: None, near_views=lambda *a: [types.SimpleNamespace(n=1)], alike=lambda a, v: alike, take_out=lambda odd: None,
                                     find=lambda v, odd: (stitch.add(there, (0, 0, math.pi)) if back else there, n) if there else None)
    m._views_now = lambda: [(None, None, None, b) for b in (False, True)[:eyes]]
    m._which = lambda s: stitch.UP if not s[3] else True
    m._corrected = lambda was, is_, e, eh, how="": m.put.append(is_)
    return m._doubt(types.SimpleNamespace(at=[0] * 500), cam, m.at, back, 0.05, 0.03)


def fresh():
    m = him()
    m.unsure, m._odd, m._witness, m.carried, m.strange = True, set(), None, False, False
    return m


m = fresh()
check("a photo right after a start looks like a place 7 m away: he stays, however often it says so", not any(doubt(m, False, (6.0, 4.0, -2.7), 80) for _ in range(5)) and not m.put, m.put)
check("the other camera sees what he saw from here: he is here", doubt(m, True, (6.0, 4.0, 1.0), alike=True) is True and not m.put and not m.unsure, m.put)
m = fresh()
doubt(m, False, (6.0, 4.0, 0.5))
check("both cameras say the same place far away: he was carried there", doubt(m, True, (6.1, 4.0, 0.5)) is True and m.put, m.put)
m = fresh()
check("one photo may put him right by less than a metre", doubt(m, False, (0.6, 0.3, 0.1)) is True and m.put, m.put)
m = fresh()
doubt(m, False, (6.0, 4.0, 0.0))
m.at = m.odo = (0.0, 0.5, 0.0)
check("the same camera says it again after he has moved", doubt(m, False, (6.0, 4.5, 0.0)) is True and m.put, m.put)
m = fresh()
doubt(m, False, (6.0, 4.0, 0.0), 80, eyes=1)
check("he has only one camera, and it is very sure twice", doubt(m, False, (6.0, 4.0, 0.0), 80, eyes=1) is True and m.put, m.put)
m = fresh()
m.like = None
m._nothing_known()
check("on a new map he stands where it begins, from the first moment", m._rooted())
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
