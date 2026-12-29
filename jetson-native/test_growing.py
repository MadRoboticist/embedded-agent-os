#!/usr/bin/env python3
"""His place on the map while the TX1 is busy, and when he is somewhere else than he believes. Run: python3 test_growing.py"""
import math
import os
import sys
import time

import test_drive_to as td          # sets a folder of its own for the data

import cv2
import numpy as np

import awareness
import eyes
import maps
import motion
import near
import relief
import robot_service as rs
import steering
import test_eyes as room

good = bad = 0


def check(what, ok, info=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else "   %s" % (info,)))


def crash(*a):
    os._exit(3)


if __name__ == "__main__":
    # --- the other process
    img = np.full((192, 256, 3), 90, np.uint8)
    a = relief.Apart()
    check("a job that goes wrong gives nothing", a.call(("build", None)) is None and a.running())
    pid = a.proc.pid
    check("and the next one is done by the same process", a.call(("build", relief.Pack(type("S", (), {"lock": relief.Pack.lock, "views": [], "links": []})()), relief._never)) is None and a.proc.pid == pid)
    check("a job can be stopped", a.call(("build", None), lambda: True) is None and not a.running())
    check("after that it starts anew", a.call(("build", None)) is None and a.running())
    a.close()
    a.proc.wait(5)
    check("and also when it died", a.call(("build", None)) is None and a.running())
    a._kill()
    yellow = [np.full((8, 8, 3), (50, 150, 145), np.uint8)] * 5
    t = np.exp(np.zeros((5, 3)) - relief._cast(yellow, np.zeros((5, 3))))[0]
    shown = t * (50, 150, 145)
    check("a wrong white balance is taken off", shown.max() / shown.min() < 1.3, shown)
    check("the usual color of a room stays", np.allclose(relief._cast([np.full((8, 8, 3), (100, 110, 112), np.uint8)] * 3, np.zeros((3, 3))), 0))

    # --- what the page asks for must not hold him up
    n = near.Near()
    for i in range(400):
        n.free[(i % 20 - 10, i // 20 - 10)] = time.time()
    t = time.time()
    for _ in range(5):
        n.around()
    check("what is close to him is worked out fast", (time.time() - t) / 5 < 0.06, (time.time() - t) / 5)

    # --- he comes late, and no camera tells
    relief.NET.near = lambda i: None
    W = td.WORLD
    svc = rs.SERVICE = rs.RobotService(td.Mega, lambda: "x").start()
    td.wait(lambda: svc.status()["fresh"], 3)
    svc.arm()
    svc.set_dial(3)
    time.sleep(1.0)
    told = lambda s: (time.monotonic(), []) if s is None else svc.told_since(s)
    m = awareness.Awareness(None, lambda: svc.wheels())
    m.told = told
    x, y, h = W.x, W.y, W.h
    m.tick()
    for k in range(3):
        svc.move(*((.8, 0, .6) if k % 2 == 0 else (0, .6, .6)))
        time.sleep(1.4)
        m.tick()
    p = m.m["pose"]
    check("moves count, however late he looks at them", W.y - y > 0.15 and math.hypot(p["x"] - W.x + x, p["y"] - W.y + y) < 0.12 and abs(p["h"] - W.h + h) < 0.12, (p, W.x - x, W.y - y, W.h - h))
    now, parts = svc.told_since(time.monotonic() - 2.0)
    check("all the time is accounted for", abs(sum(d for d, _ in parts) - 2.0) < 0.1, parts)
    svc.told.clear()
    check("what nobody told is unknown, not standing still", svc.told_since(time.monotonic() - 2.0)[1] == [(2.0, None)] or all(w is None for _, w in svc.told_since(time.monotonic() - 2.0)[1]))

    # --- he only turns on the spot, and nobody says what the wheels do: then the cameras tell
    a, b = room.picture(0, 0, 0), room.picture(0, 0, 0.15)
    e = eyes.tiny
    check("a picture that shifts means that he moves", eyes.shifted(e(a), e(b)))
    check("one that only gets brighter doesn't", not eyes.shifted(e(a // 2), e(a // 2 + 25)))
    check("nor does somebody who comes in", not eyes.shifted(e(a), e(room.picture(0, 0, 0, person=(0.3, 0.8, 2.6, 2.9, 1.7)))))
    W.x, W.y, W.h = 0.0, 0.0, 0.0
    m = awareness.start(None, lambda: None, None, None, frame=lambda: W.frame)
    time.sleep(1.5)
    h0 = m.m["pose"]["h"]
    for _ in range(40):
        W.h += 0.03
        time.sleep(0.1)
    time.sleep(1.5)
    turned = m.odo[2]
    check("turned by hand: he turns on the map as well", abs(turned - 1.2) < 0.25, turned)
    awareness.stop()
    st = m.stitch
    check("turning on the spot he stays on his map", len(st.views) > 2 and not m.unsure and not m._odd, (len(st.views), m._odd))
    m.map_action({"do": "new"})
    for i in maps.every():
        if i["id"] != m.m["map"]:
            maps.remove(i["id"])
    m._save(True)

    # one bad pair of pictures, and one wrong match of landmarks, must not throw him across the room
    mo = motion.Motion(steering.Steering(), path="/nonexistent/x")
    got = [mo.step((50, 0, 5), (0.0, 0.51 if i == 9 else 0.02, 0.0, True), 0.1) for i in range(12)]
    check("a jump that the wheels can't have done isn't believed", max(g[1] for g in got) < 0.08, [round(g[1], 3) for g in got])

    # --- somebody carries him
    W.x, W.y, W.h = 0.0, -0.6, 0.0
    time.sleep(0.3)
    m = awareness.start(None, lambda: svc.wheels(), None, None, frame=lambda: W.frame)
    m.told = told
    svc.steering = m.steering

    def go(f, t, s, until=lambda: False):
        end = time.time() + s
        while time.time() < end and not until():
            svc.move(f, t, .4)
            time.sleep(.1)

    svc.set_dial(3)
    go(.8, 0, 2)
    time.sleep(2.5)                     # until he stands, and has kept what he sees from here
    first, there, back_at = m.m["map"], m._pose(), (W.x, W.y, W.h)
    kept = len(m.stitch.views)
    check("he has a map", kept >= 1 and not m.unsure, kept)
    W.x, W.y, W.h = 0.5, 0.6, 2.4
    pic = room.picture
    room.picture = lambda *a, **k: cv2.flip(pic(a[0], a[1], -a[2]), 1)[:, :].copy()      # a place that is built the other way round
    asked = lambda: m.strange
    td.wait(lambda: m._missed, 16)
    for f, t, s in ((.5, 0, 2), (0, .9, 9), (.5, 0, 2), (0, .9, 9)):
        go(f, t, s, asked)
    check("nothing looks like his map: he says so", asked() and "adds nothing" in m.note, (m._missed, m._odd, m.unsure, m.note))
    check("but only a person begins a new map", m.m["map"] == first and [i["id"] for i in maps.every()] == [first], maps.every())
    check("he doesn't drive by it, and the page asks", not m.trusted() and m._stitch_state()["carried"])
    kept = len(m.stitch.views)
    go(0, .5, 5)
    time.sleep(1.5)
    check("nothing comes onto the map at a wrong place", len(m.stitch.views) == kept, (kept, len(m.stitch.views)))
    m.map_action({"do": "stay"})
    go(0, .5, 5)
    time.sleep(1.5)
    check("he is right there, says a person: it grows", m.placed() and len(m.stitch.views) > kept, (kept, len(m.stitch.views)))
    m.unsure = m.carried = True
    room.picture = pic
    W.x, W.y, W.h = back_at
    check("he sees again what he knows: he is back on his own", td.wait(lambda: not m.unsure, 15) and m.trusted() and math.hypot(m._pose()[0] - there[0], m._pose()[1] - there[1]) < 0.4, (m.note, m._pose(), there))
    awareness.stop()
    m._save(True)
    check("a restart of the program is no reason to doubt", not awareness.Awareness().carried)
    awareness.BOOT = "another"
    m = awareness.Awareness()
    check("after he was switched off he asks", m.unsure and m.carried and m._doubt is not None)
    m.map_action({"do": "stay"})
    check("not moved, says a person: he goes on", m.placed() and not m.carried and m.m["map"] == first)
    m.unsure = m.carried = m.strange = True
    m.note = "He doesn't recognize where he is"
    m.correct({"action": "clear"})
    check("Start over: an empty map has nothing to recognize, so he asks nothing", m.trusted() and not m.carried and not m.note and not m._stitch_state()["carried"], m.note)
    m.unsure = m.strange = True
    m.stitch_now()
    check("nor however else it became empty", m.trusted(), (m.unsure, m.strange))
    class Seen(object):
        def __init__(self, n):
            self.n = n
    had, m.stitch.views = m.stitch.views, [Seen(0), Seen(1)]
    for others in (True, False):
        m._nothing_known()
        m.survey = {"seen": {}, "done": True, "round": [0] if others else [0, 1]}
        for i in range(5):
            m._fitting(Seen(1), Seen(0), (0, 0, i * 0.5), False)
        check("a round on a map with older photos may show that he is elsewhere" if others else "in the first round on a map he never doubts where he is", m.unsure == others, (m.unsure, m._missed))
    m.survey, m.stitch.views = None, had
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.stdout.flush()
    os._exit(1 if bad else 0)
