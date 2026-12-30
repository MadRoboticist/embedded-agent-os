#!/usr/bin/env python3
"""The photos of a turn that are left when somebody takes over and drives him: all of them still go on the map."""
import os
import sys
import tempfile
import threading
import time
import types

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import around

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


class World(object):
    """Takes the photos one after the other, as stitch_now() does."""

    def __init__(self):
        self.m, self.survey, self.waiting, self.sure, self.slow, self.broken = {"map": "a"}, None, 0, True, 0.02, ()
        self._stop, self.motion, self.got, self.lose_at = threading.Event(), types.SimpleNamespace(creep=None), [], None
        t = threading.Thread(target=self.run)
        t.daemon = True
        t.start()

    def placed(self):
        return self.sure

    def run(self):
        while not self._stop.wait(0.005):
            job = self.survey
            if job is None or job["done"]:
                continue
            n = job["snap"]
            time.sleep(self.slow)
            if n == self.lose_at:               # what he sees doesn't look like his map
                self.sure, self.lose_at = False, None
            if n in self.broken:
                job["error"] = "broken"
            elif self.sure:
                self.got.append(n)
                job["round"].append(n)
                job["seen"][False] = types.SimpleNamespace(n=n)
            job["done"] = True


def until(what, s=5.0):
    end = time.time() + s
    while not what() and time.time() < end:
        time.sleep(0.01)
    return what()


def begin(w):
    a = around.Around.__new__(around.Around)
    a._token, a._round, a.later, a._late, a._clock = None, [], 0, None, time.monotonic
    a._leave(w, [(k, k) for k in range(8)], "a")
    return a


w = World()
a = begin(w)
check("it is told how many wait", until(lambda: w.waiting > 0) and a.later)
check("all of them go on the map, in their order", until(lambda: len(w.got) == 8 and not w.waiting) and w.got == list(range(8)), w.got)

w = World()
w.lose_at = 3
begin(w)
until(lambda: not w.sure)
time.sleep(0.4)
check("he doesn't know where he is: they wait", w.got == [0, 1, 2] and w.waiting == 5 and w.survey is None, (w.got, w.waiting))
w.sure = True
check("and go on once he does, without one missing", until(lambda: len(w.got) == 8) and w.got == list(range(8)), w.got)

w = World()
w.broken = (2,)
begin(w)
check("one that is broken doesn't hold up the others", until(lambda: len(w.got) == 7 and not w.waiting) and 2 not in w.got, w.got)

w = World()
w.slow = 0.1
begin(w)
until(lambda: len(w.got) == 2)
w.m["map"] = "b"
check("on another map they have no place", until(lambda: not w.waiting) and len(w.got) <= 3, w.got)

# the end of the turn itself must not take away the first of them
w = World()
w.slow = 0.3
a = around.Around.__new__(around.Around)
a._token, a._round, a.later, a._late, a._clock, a.stops, a.note, a._lock = 7, [], 0, None, time.monotonic, 0, "", threading.Lock()
a.service, a.world, a.tell = lambda: types.SimpleNamespace(end_way=lambda t: None), lambda: w, lambda note: None


def go(svc, w_, token):
    a._token = None                             # a person took over
    a._leave(w_, [(k, k) for k in range(3)], "a")
    until(lambda: w_.survey is not None)
    return ""


a._go = go
a._run(7, "around")
check("nor may the end of the turn take away the first", w.survey is not None and until(lambda: len(w.got) == 3) and w.got == [0, 1, 2], w.got)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
