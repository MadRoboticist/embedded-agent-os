#!/usr/bin/env python3
"""Once around with photos: everything is real but the Mega, the wheels and the room, see test_drive_to.py. Parts: go, dim, wild, care, hang, two, tilt,
laser (two places, with the laser scanner and a camera that drops out), gaps (without the scanner), silent (both cameras stop)."""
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
import lidar
import robot_service
import scans
import simulator
import stitch

around.DEBUG = bool(os.environ.get("DEBUG"))
# "clear": he once found it too dim to take photos while he turns. That must not make him stop on the way
creep.known = lambda: {"ultra": {"stick": 0.5, "rate": 5.0}, "creep": {"stick": 0.7, "rate": 7.0}, "clear": False}
around.STAND_S, W, good, bad = 1.1, td.WORLD, 0, 0


class Scanner(object):
    """The laser scanner in the same room, ten turns a second. It really sits turned by OFF degrees more than was said,
    and tipped down toward his back by TILT."""

    def __init__(self, off=0.0):
        import test_scans_room as made
        self.set = {"on": True, "turn": 0.0, "ahead": -0.4, "right": 0.0, "height": 0.45, "flip": False, "tilt": float(os.environ.get("TOLD", 0)), "lean": 0.0}
        r = td.room.ROOM
        self.walls, self.off, self.made = made.box(*r) + [l for b in td.room.BOXES for l in made.box(*b[:4])], off, made
        self.n, self.got = 0, None
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            t = time.monotonic()
            sits = dict(self.set, turn=self.off, tilt=float(os.environ.get("TILT", 0)), lean=0.0)
            turn = self.made.scan((W.x, W.y, W.h), self.walls, sits, moves=(0, W.v, W.w), n=300)
            self.n, self.got = self.n + 1, (self.n + 1, time.monotonic(), turn)
            time.sleep(max(0.01, 0.1 - (time.monotonic() - t)))

    def newest(self):
        return self.got

    def change(self, new):
        self.set = dict(self.set, **new)

    dots, places = lidar.Lidar.dots, lidar.Lidar.places

    def beams(self):
        s, (front, back, side) = dict(self.set), lidar.simulator.shape()
        turn = self.got[2] if self.got else []
        return [(x, y, z, lidar.lowest(q[1], z, s["height"]) < z < lidar.CEILING_M and not (abs(x) <= side and -back <= y <= front))
                for (x, y, z), q in zip(lidar.Lidar._placed(turn, s), turn)]

    def state(self):
        return dict(self.set, note="", model="made up", n=self.n, ok=True, dots=[])

    def stop(self):
        pass


def feel():
    """The motion sensor on the Mega, 1.5% wrong and off its zero, for gyro.py."""
    import gyro
    total, last, t0, zero = 0.0, W.h, time.monotonic(), 1.7
    before = t0
    while True:
        time.sleep(0.05)
        now, h = time.monotonic(), W.h
        total, last = total - math.degrees(h - last) * 1.015 * gyro.DEGREE * 1000 + zero * gyro.DEGREE * (now - before) * 1000, h
        before = now
        gyro.GYRO.feed({"ok": True, "ms": int(1000 * (now - t0)) + 1, "cut": 0, "g": [0, 0, int(total)], "a": [0, 0, 8192]}, now, bool(W.told[0] or W.told[1]))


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

    lost = {"front": lambda: False, "back": lambda: False}
    last = [None]

    def ahead():
        if not lost["front"]():
            last[0] = W.frame, time.monotonic()
        return last[0][0] if last[0] and time.monotonic() - last[0][1] < 1.5 else None

    def behind():
        if lost["back"]():
            return None
        count[0] += 1
        at = W.x, W.y, W.h
        img = cv2.cvtColor(td.room.picture(*at, mount=dict(simulator.mount(True), **({"tilt": LEAN} if LEAN is not None else {}))), cv2.COLOR_GRAY2BGR)
        W.note(img, at)
        return count[0], img
    m = awareness.start(None, lambda: svc.wheels(), None, None, frame=ahead, behind=behind if part in ("two", "tilt", "laser", "gaps", "silent", "felt", "three") else None)
    if part == "three":                     # his face camera takes photos, too
        FACE = {"camera": 1.19, "tilt": -5.0, "fov": 55.0, "ahead": 0.08, "side": 0.0, "yaw": 0.0, "lean": 0.0, "bend": 0.0, "back": False}
        above = [None]

        def film():
            while True:
                when = time.monotonic() + awareness.UP_LATE_S     # the picture shows this moment, and it takes a while to draw it
                above[0] = cv2.cvtColor(td.room.picture(W.x, W.y, W.h, arm=False, mount=FACE), cv2.COLOR_GRAY2BGR), when, dict(FACE, own="up")
                time.sleep(0.45)        # to draw it takes this test more time than a camera does
        threading.Thread(target=film, daemon=True).start()
        m.up = lambda: above[0]
    if part == "laser":
        lidar.SCANNER = Scanner(float(os.environ.get("OFF", 0)))
    if part in ("felt", "laser"):
        threading.Thread(target=feel, daemon=True).start()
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

    was, views_now, moment = {}, m._views_now, []

    def looked():
        got = views_now()
        moment[:] = [dict((s[3], W.truth[id(s[0])][0]) for s in got if id(s[0]) in W.truth)]
        return got

    def snap_true():
        got = snapped()
        if got:
            got["each"] = moment[0]
        return got

    def take_in(shots, *k):
        s = (m.survey or {}).get("snap")
        was.clear()
        was.update(s["each"] if s else moment[0] if moment else {})
        return real_take_in(shots, *k)
    real_take_in = m._take_in
    m._views_now, m.snap, m._take_in = looked, snap_true, take_in

    def kept(self, v, *k, **kw):
        got = keep(self, v, *k, **kw)
        if v.back in was:
            true[v.n] = was[v.back] + (0.0,)
            return got
        s = (m.survey or {}).get("snap")
        true[v.n] = (s["true"] if s else (W.x, W.y, W.h)) + (1.0 if s else 0.0,)       # those are not exactly known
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
    if part in ("", "go", "dim", "wild", "three"):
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
        views = [v for v in m.stitch.views if v.n in true and not v.back and (part != "three" or stitch.which(v) == stitch.UP)]
        check("he never paused on the way", len(halts) <= 5, (len(halts), halts[:2]))
        check("a photo in every direction", len(views) >= 28, len(views))
        base, facing = views[0], [math.degrees(true[v.n][2]) for v in views]
        steps = [abs(b - k) for k, b in zip(facing, facing[1:])]
        wide = 25 if part == "three" else 18            # the face camera of this test has only two pictures a second, each 55 degrees wide
        check("he turns only a little between two photos", max(steps) < wide, [round(d) for d in steps])
        gaps = sorted(d % 360 for d in facing)
        check("and leaves no gap", max(b - k for k, b in zip(gaps, gaps[1:] + [gaps[0] + 360])) < wide + 2)
        off = [math.degrees(stitch.turned((v.pose[2] - base.pose[2]) - (true[v.n][2] - true[base.n][2]))) for v in views]
        way = [math.hypot(*[(v.pose[k] - base.pose[k]) - 0 for k in (0, 1)]) for v in views]
        check("each lies in the right direction", max(abs(o) for o in off) < 4, [round(o, 1) for o in off])
        check("and he stayed on his spot", max(way) < 0.15, round(max(way), 2))
        links = [l for l in m.stitch.links if l[4] == "landmarks"]
        if part == "three":
            many = dict((c, [v for v in m.stitch.views if stitch.which(v) == c]) for c in (False, True, stitch.UP))
            check("all three cameras took part", min(len(v) for v in many.values()) >= 25, [len(v) for v in many.values()])
            ups = set(v.n for v in many[stitch.UP])
            check("the photos of the face camera are tied to each other", sum(l[4] == "landmarks" and l[0] in ups and l[1] in ups for l in m.stitch.links) >= 25)
            m.stitch.save(True)
            again = stitch.Stitch(folder=m.stitch.folder)
            check("and are known as such after a restart", len([v for v in again.views if stitch.which(v) == stitch.UP]) == len(ups))
            import spots
            rings = spots.rings(list(m.stitch.views), list(m.stitch.links))
            check("one round, one spot", len(rings) == 1 and len(spots.beside(m.stitch, rings[0])) >= 25, len(rings))
        check("they are fitted together all around", len(links) >= len(views), (len(links), len(views)))
        check("then he keeps photos while driving as before", m.survey is None)
        # He is turned a quarter wrong on his map: what his cameras see must put that right by itself
        base = views[0]
        wrong = lambda: abs(math.degrees(stitch.turned(stitch.sub(base.pose, m._pose())[2] - (W.h - true[base.n][2]) + (math.pi if base.back else 0.0))))
        check("he knows which way he looks", wrong() < 6, wrong())
        with m._lock:
            m.m["pose"]["h"] += math.pi / 2
        begun = time.monotonic()
        ok = td.wait(lambda: wrong() < 6, 45)
        check("a quarter turn off: his photos put it right", ok, (wrong(), m.note))
        print("put right after %.0f s" % (time.monotonic() - begun))
        m.stitch.find, m._search, m._other = lambda v, but=(): None, {}, None        # what he sees is too far away to be measured
        with m._lock:
            m.m["pose"]["h"] -= 1.9
        check("nor needs he to know how far anything is for that", td.wait(lambda: wrong() < 6, 60), (wrong(), m.note))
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
    if part == "felt":                      # no laser scanner, and most of the time no picture
        import gyro
        td.wait(gyro.GYRO.live, 10)
        check("a round begins", not a.start(), a.note)
        td.wait(lambda: a.stops >= 2, 60)
        lost["front"] = lost["back"] = lambda: time.monotonic() % 4 < 2.5
        begun = math.degrees(W.h), gyro.GYRO.total
        ok = td.wait(lambda: not a.busy(), 280)
        real = math.degrees(W.h) - begun[0]
        check("with the motion sensor he gets around while the cameras come and go", ok and a.closed, a.note)
        check("and he knows how far he turned", abs(math.degrees(W.h - .4) - 360) < 15 and abs(math.degrees(gyro.GYRO.total - begun[1]) / real - 1.015) < 0.01, (math.degrees(W.h - .4), real, gyro.GYRO.total))
        off = [abs(math.degrees(stitch.turned(stitch.sub(m.stitch.views[0].pose, v.pose)[2] - (true[v.n][2] + (math.pi if v.back else 0.0) - true[m.stitch.views[0].n][2])))) for v in m.stitch.views if v.n in true and m.stitch.views[0].n in true and true[v.n][3] < 0.02]
        check("the photos lie in the right direction", len(off) > 10 and max(off) < 5, [len(m.stitch.views)] + [round(o, 1) for o in off])
    if part in ("gaps", "silent"):
        check("a round begins", not a.start(), a.note)
        td.wait(lambda: a.stops >= 2, 60)
        lost["front"] = (lambda: time.monotonic() % 5 < 3.5) if part == "gaps" else lambda: True        # longer than a picture counts as new
        lost["back"] = lambda: part == "silent"
        ok = td.wait(lambda: not a.busy(), 280 if part == "gaps" else 40)
        if part == "gaps":
            check("a camera that keeps dropping out doesn't end the round", ok and a.closed, a.note)
            check("and he knows how far he turned", abs(math.degrees(W.h) - math.degrees(.4) - 360) < 25, math.degrees(W.h) - math.degrees(.4))
        else:
            check("when both cameras stop he says that, and not that it is dark", ok and "cameras stopped sending" in a.note and "light" in a.note and "More light" not in a.note, a.note)
    if part == "laser":
        lost["front"] = lambda: a.busy() and 20 < time.monotonic() % 40 < 26
    if part in ("two", "laser"):                       # both cameras, at two places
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
        if part == "laser":
            links = [l for l in m.stitch.links if l[4] == "laser"]
            check("he went by the scanner", m.rider.live() and m.by == "laser" and len(links) > len(m.stitch.views), (m.by, len(links), len(m.stitch.views), m.rider.state()))
            check("with it the map is exact", max(d for d, _ in off) < 0.06 and max(t for _, t in off) < 3.0, max(off))
            check("and so is his place", math.hypot(p[0] - real[0], p[1] - real[1]) < 0.05 and abs(stitch.turned(p[2] - real[2])) < 0.02, (p, real))
            m.stitch.save(True)
            again = stitch.Stitch(folder=m.stitch.folder)
            import gyro
            check("the motion sensor has learned from it", gyro.GYRO.lessons >= 2 and abs(gyro.GYRO.scale * 1.015 - 1) < 0.004, gyro.GYRO.state())
            check("the scans are kept with the photos", sum(v.scan is not None for v in again.views) >= len(again.views) - 2 and len([l for l in again.links if l[4] == "laser"]) == len(links))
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
        with m._lock:
            m.m["things"][:] = [t for t in m.m["things"] if t["id"] != 99]
        real = m.solid_things
        m.solid_things = lambda: [{"name": "something", "x": x - 0.62, "y": y, "z": 0.0, "w": 0.1, "l": 0.1, "h": 1.0, "turn": 0.0, "dot": True}]
        why = a.start()
        check("something without a name: he says where, and who says so", why and "something is too close" in why and "earlier" in why and "his " not in why.split("close")[1][:14], why)
        m.solid_things = lambda: [{"name": "something", "x": x + k, "y": y, "z": 0.0, "w": 0.1, "l": 0.1, "h": 0.6, "turn": 0.0, "dot": True} for k in (-0.1, 0.0, 0.1)]
        why = a._in_the_way(360.0)
        check("he doesn't take himself for something in the way", why is None, why)
        m.solid_things = real
        said[:] = []
        check("he begins once more", a.start() is None, a.note)
        time.sleep(1.0)
        blocked, svc._drive_blocked = svc._drive_blocked, lambda now: "The wheelbase was gone."
        time.sleep(0.3)
        svc._drive_blocked = blocked
        check("something that lasted a moment ended it: he says so", td.wait(lambda: said, 5) and "The wheelbase was gone." in said[0], said)
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.stdout.flush()
    os._exit(1 if bad else 0)
