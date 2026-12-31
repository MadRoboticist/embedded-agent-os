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
    m._search, m._other, m._sees, m._odd, m._missed, m.stitch = {}, None, {}, {7}, [], Map()
    m._corrected = lambda was, is_, e, eh, how: m.put.append(is_)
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
check("two photos say that he faces another way than he felt himself turn: two cabinets that look alike", look(m, True, (0.0, 0.0, 2.7)) is False and not m.put, m.put)
m.at = (0.0, 0.0, 1.4)                          # something has put him wrong meanwhile
look(m, False, (0.0, 0.0, 0.5))
check("but photos that say what he felt put him right", look(m, True, (0.0, 0.0, 0.5)) is True and abs(m.put[0][2] - 0.5) < 1e-6, m.put)
m = him()
m.felt = Felt()
m._faces()
m.felt.breaks = 1
look(m, False, (0.0, 0.0, 2.7))
check("and when the motion sensor was gone meanwhile it can't say anything", look(m, True, (0.0, 0.0, 2.7)) is True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
