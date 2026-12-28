#!/usr/bin/env python3
"""Once around with photos: everything is real but the Mega, the wheels and the room, see test_drive_to.py. Parts: go, dim, wild, care, hang, two, tilt."""
import math
import os
import sys
import threading
import time

import test_drive_to as td          # sets a folder of its own
import cv2
import numpy as np
import around
import awareness
import creep
import drive_to
import robot_service
import simulator
import stitch

around.DEBUG = bool(os.environ.get("DEBUG"))
# "clear": he once found it too dim to take photos while he turns. That must not make him stop on the way
creep.known = lambda: {"ultra": {"stick": 0.5, "rate": 5.0}, "creep": {"stick": 0.7, "rate": 7.0}, "clear": False}
around.STAND_S, W, good, bad = 1.1, td.WORLD, 0, 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    W.x, W.y, W.h = [float(v) for v in os.environ.get("AT", "0,-.3,.4").split(",")]
    seen = W.frame[0]
    td.wait(lambda: W.frame[0] > seen + 2, 5)          # else his first photo is from where he was before
    svc = robot_service.SERVICE = robot_service.RobotService(td.Mega, lambda: "made up").start()
    count = [0]
    LEAN = float(os.environ.get("LEAN", 9)) if part == "tilt" else None      # how far down the back camera really points; he believes 0

    def behind():
        count[0] += 1
        return count[0], cv2.cvtColor(td.room.picture(W.x, W.y, W.h, mount=dict(simulator.mount(True), **({"tilt": LEAN} if LEAN is not None else {}))), cv2.COLOR_GRAY2BGR)
    m = awareness.start(None, lambda: svc.wheels(), None, None, frame=lambda: W.frame, behind=behind if part in ("two", "tilt") else None)
    m.told = lambda s: (time.monotonic(), []) if s is None else svc.told_since(s)
    drive_to.start(lambda: svc, lambda: awareness.MAP)
    said = []
    a = around.start(lambda: svc, lambda: awareness.MAP, said.append)
    td.wait(lambda: svc.status()["fresh"] and W.frame[1] is not None, 3)
    check("without control he doesn't move", a.start() is not None and not a.busy())
    svc.arm()
    svc.set_dial(int(os.environ.get("DIAL", 0)))
    true, keep, snap = {}, stitch.Stitch.keep, m.snap

    def snapped():
        at = W.x, W.y, W.h
        got = snap()
        if got:
            got["true"] = at
        return got
    m.snap = snapped

    def kept(self, v, *k, **kw):
        got = keep(self, v, *k, **kw)
        s = (m.survey or {}).get("snap")
        true[v.n] = (s["true"] if s else (W.x, W.y, W.h)) + (0.0,)
        return got
    stitch.Stitch.keep = kept
    if part == "dim":                       # and grainy
        picture, rnd = td.room.picture, np.random.RandomState(1)
        td.room.picture = lambda *k, **kw: np.clip(picture(*k, **kw) * 0.25 + rnd.normal(0, 2, (480, 640)), 0, 255).astype(np.uint8)
        time.sleep(0.5)
    if part == "wild":                      # he turns three times as fast as he thinks, and his cameras are late
        TURN = simulator.size("turn")
        size, simulator.size = simulator.size, lambda k: TURN / 3.0 if k == "turn" and threading.current_thread().name == "around" else size(k)
        real = W.go
        def go():
            W.told, was = (W.told[0], W.told[1] * 3, W.told[2]), W.told
            real()
            W.told = was
        W.go = go
    if part in ("", "go", "dim", "wild"):
        h0, t0 = W.h, time.time()
        check("he begins", a.start() is None and a.busy(), a.note)
        check("only once", a.start() is not None)
        td.wait(lambda: W.told[1], 30)
        halts = []

        def watch():
            while a.busy() and "He has turned" not in a.note:
                if not W.told[1] and a.busy() and "He has turned" not in a.note:
                    halts.append(a.note)
                time.sleep(0.02)
        threading.Thread(target=watch, daemon=True).start()
        ended = td.wait(lambda: not a.busy(), 280)
        turned = math.degrees(W.h - h0)
        check("he goes on until he sees again what he saw at first", ended and a.closed and 350 < turned < 385, (round(turned), a.stops, round(time.time() - t0), said))
        check("he says so", len(said) == 1 and "once around" in said[0] and a.show()["state"] == "", said)
        views = [v for v in m.stitch.views if v.n in true]
        check("he never paused on the way", len(halts) <= 5, (len(halts), halts[:2]))
        check("a photo in every direction", len(views) >= 28, len(views))
        base, facing = views[0], [math.degrees(true[v.n][2]) for v in views]
        steps = [abs(b - k) for k, b in zip(facing, facing[1:])]
        check("he turns only a little between two photos", max(steps) < 18, [round(d) for d in steps])
        gaps = sorted(d % 360 for d in facing)
        check("and leaves no gap", max(b - k for k, b in zip(gaps, gaps[1:] + [gaps[0] + 360])) < 20)
        off = [math.degrees(stitch.turned((v.pose[2] - base.pose[2]) - (true[v.n][2] - true[base.n][2]))) for v in views]
        way = [math.hypot(*[(v.pose[k] - base.pose[k]) - 0 for k in (0, 1)]) for v in views]
        check("each lies in the right direction", max(abs(o) for o in off) < 4, [round(o, 1) for o in off])
        check("and he stayed on his spot", max(way) < 0.15, round(max(way), 2))
        links = [l for l in m.stitch.links if l[4] == "landmarks"]
        check("they are fitted together all around", len(links) >= len(views), (len(links), len(views)))
        check("then he keeps photos while driving as before", m.survey is None)
    if part == "tilt":                      # the back camera points further down than he thinks
        check("a round begins", not a.start(), a.note)
        ok = td.wait(lambda: not a.busy(), 280)
        check("the round is closed", ok and a.closed, a.note)
        ok = td.wait(lambda: "learned from the full turn" in m.note, 150)
        check("then he works out how far down it points, and says so", ok and abs(simulator.size("back_tilt") - LEAN) < 1.6 and "back camera points down by" in m.note, (simulator.size("back_tilt"), m.note))
        check("the front camera, which was right, stays as it was", abs(simulator.size("tilt") - simulator.mount(False)["tilt"]) < 1e-6 and abs(simulator.size("tilt") - 15) < 1.6, simulator.size("tilt"))
        views = [v for v in m.stitch.views if v.n in true]
        base = [v for v in views if not v.back][0]
        off = [abs(math.degrees(stitch.turned((v.pose[2] - base.pose[2]) - (true[v.n][2] - true[base.n][2]) - (math.pi if v.back else 0)))) for v in views]
        check("photos of both cameras lie where they were taken", sum(v.back for v in views) > 25 and max(off) < 4 and max(math.hypot(v.pose[0] - base.pose[0], v.pose[1] - base.pose[1]) for v in views) < 0.15, (len(views), sum(v.back for v in views), max(off)))
        firm = set(n for l in m.stitch.links if l[4] == "landmarks" for n in l[:2])
        check("and hold together by what they show", sum(v.n not in firm for v in views) <= 2, sum(v.n not in firm for v in views))
        print("tilt", simulator.size("back_tilt"), "really", LEAN)
        if os.environ.get("DEBUG"):
            for v, o in zip(views, off):
                if o > 2:
                    print("OFF", v.n, "back" if v.back else "front", round(o, 1), "number", views.index(v), "pose", [round(p, 2) for p in v.pose], "true", [round(p, 2) for p in true[v.n]],
                          [(l[0], l[1], l[4], [round(p, 2) for p in l[2]]) for l in m.stitch.links if v.n in l[:2]])
    if part == "two":                       # both cameras, at two places
        for f, t, s in ((0, 0, 0), (.7, 0, 2.4)):
            end = time.time() + s
            while time.time() < end:
                svc.move(f, t, .4)
                time.sleep(.1)
            time.sleep(1.5)
            check("a round begins", not a.start(), a.note)
            ok = td.wait(lambda: not a.busy(), 280)
            print("round", a.note, time.strftime("%X"))
            check("a round is closed", ok and a.closed, a.note)
        views = [v for v in m.stitch.views if v.n in true]
        views = [v for v in views if true[v.n][3] < 0.02]       # of the others it isn't known exactly where they were taken
        base, at = views[0], true[views[0].n]
        off = []
        for v in views:
            w = true[v.n]
            rel, real = stitch.sub(base.pose, v.pose), stitch.sub(at[:3], w[:2] + (w[2] + (math.pi if v.back else 0.0),))
            off.append((math.hypot(rel[0] - real[0], rel[1] - real[1]), abs(math.degrees(stitch.turned(rel[2] - real[2])))))
        p = stitch.sub(base.pose, m._pose())
        real = stitch.sub(at[:3], (W.x, W.y, W.h))
        print(len(views), "views,", sum(v.back for v in views), "backward; off", [(round(100 * d), round(t, 1)) for d, t in off])
        check("two rounds make one map", len(views) >= 24 and max(d for d, _ in off) < 0.15 and max(t for _, t in off) < 4, (max(off), math.hypot(true[views[-1].n][0] - at[0], true[views[-1].n][1] - at[1])))
        check("and he knows where he is on it", math.hypot(p[0] - real[0], p[1] - real[1]) < 0.15, (p, real))
    if part == "hang":                      # the detector hangs while it names a photo, and he is told to turn just then
        hung = threading.Event()
        m.detect = lambda jpeg: hung.set() or time.sleep(200)
        svc.move(.5, 0, .4)
        check("the detector hangs", td.wait(hung.is_set, 40), len(m.stitch.views))
        time.sleep(1.0)
        a.start()
        check("he turns all the same", td.wait(lambda: a.stops >= 3, 40), (a.note, said))
        a.stop()
        time.sleep(1.5)
        said[:], look = [], m._take_in

        def broken(*k):
            raise ValueError("odd")
        m._take_in = broken
        a.start()
        check("if a photo can't be used he says why", td.wait(lambda: said, 30) and "ValueError: odd" in said[0], said)
        m._take_in, m.shots = look, lambda: []
        time.sleep(6.0)
        said[:] = []
        a.start()
        check("and if the cameras are silent too", td.wait(lambda: said, 40) and "No fresh picture" in said[0], said)
    if part in ("", "care"):
        said[:] = []
        check("he begins again", a.start() is None, a.note)
        td.wait(lambda: a.stops >= 2, 30)
        svc.stop_all()
        h = W.h
        check("a stop ends it", td.wait(lambda: not a.busy(), 3) and m.survey is None, a.note)
        time.sleep(1.0)
        check("and he stands", abs(W.h - h) < 0.12 and "Stopped after" in a.note and not said, (W.h - h, a.note, said))
        W.stuck = True
        a.start()
        check("wheels that don't turn", td.wait(lambda: not a.busy(), 60) and "hardly move" in a.note, a.note)
        W.stuck = False
        x, y, _ = m._pose()
        with m._lock:
            m.m["things"].append({"id": 99, "name": "bench", "x": x - 0.75, "y": y, "z": 0.0, "w": 0.3, "l": 0.3, "h": 0.8, "turn": 0.0, "err": 0.1, "sure": 0.9, "told": ["place"], "by": "person", "count": 3, "missed": 0, "seen": time.time()})
        why = a.start()
        check("no room to turn: he says what is too close", why and "the bench" in why and not a.busy(), why)
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.stdout.flush()
    os._exit(1 if bad else 0)
