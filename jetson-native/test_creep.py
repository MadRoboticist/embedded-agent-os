#!/usr/bin/env python3
"""Creeping around for photos. The wheels stick until they are pushed enough, his brake closes at a stop, and the camera smears what moves.
Everything else is real, see test_drive_to.py. Parts: rules, find, slow, drop, round, two, floor, dim, care."""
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
around.STAND_S, W, good, bad = 1.1, td.WORLD, 0, 0
DRAG = [12]                         # percent of the stick that it costs to turn
STICKS, ROLLS = [24], 16            # percent: where he begins to turn, and where he stops again
STRAIGHT = {1: 18, -1: 31}          # where he begins to drive forward and back
EXPOSURE = [1 / 30.0]
held = [None]                       # the Mega after a new connection: nothing gets through until the stick was at rest. "dead": never
closed = [0]                        # how often his brake closed


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)
    sys.stdout.flush()


real_go, real_picture = W.go, td.room.picture


def go():
    was = W.told
    if held[0] == "yes" and not was[0] and not was[1]:
        held[0] = None
    ahead, side, dial = was if not held[0] else (0, 0, was[2])
    if held[0]:
        W.told = ahead, side, dial
    if not ahead:
        push = abs(side)
        push = max(0.0, push - DRAG[0]) if push >= (ROLLS if abs(W.w) > 0.01 else STICKS[0]) else 0.0
        W.told = 0, math.copysign(max(push, 6.01) if push else 0.0, side), dial
    else:
        way = 1 if ahead > 0 else -1
        push = max(0.0, abs(ahead) - 8) if abs(ahead) >= (12 if abs(W.v) > 0.005 else STRAIGHT[way]) else 0.0
        W.told = way * push if push > 6 else way * 6.01 if push else 0.0, side if push else 0, dial
    rested = W.rest
    real_go()
    closed[0] += rested < 0.5 <= W.rest
    W.told = was


def picture(*k, **kw):
    img, px = real_picture(*k, **kw), abs(W.w) * EXPOSURE[0] * 554
    if px < 0.5:
        return img
    n = int(math.ceil(px)) + 1
    line = np.zeros((1, n + (n % 2 == 0)), np.float32)
    line[0, :n] = 1.0
    line[0, n - 1] = px + 1 - (n - 1) if n > 1 else 1.0
    return cv2.filter2D(img, -1, line / line.sum())


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else "rules"
    if part == "rules":
        a = real_picture(0, -.3, .4)
        for s in (1, 3, 5, 8):
            b = cv2.blur(real_picture(0, -.3, .47), (s, 1))
            got = creep.smear(b, a)
            check("a picture smeared by %d pixels" % s, got is not None and abs(got - s) <= 0.35 * s, got)
        got = [creep.smear(real_picture(0, -.3, h), a) for h in (.9, 1.4, 2.0, 2.6, 3.5, 5.0) for _ in range(3)]
        check("two places say nothing", got == [None] * len(got), got)
        d, t = creep.Drift(fov=60, clock=lambda: t[0]), [0.0]
        for i in range(200):
            t[0] += 0.1
            d.feed((i, real_picture(0, -.3, .4 + math.radians(0.5 * i))))
        check("he sees how far he turns, though his own arm stays", abs(d.total - 99.5) < 4, d.total)
        check("and how fast", abs(d.rate() - 5) < 1, d.rate())
        d, was = creep.Drift(fov=60, clock=lambda: t[0]), 0
        for i in range(60):
            t[0] += 0.1
            x = -1 + i / 30.0
            d.feed((i, real_picture(0, -.3, .4, person=(x, x + .4, 1.2, 1.5, 1.7))))
        check("a person who walks by is no turn", abs(d.total) < 0.4, d.total)
        for i in range(60, 160):
            t[0] += 0.1
            d.feed((i, real_picture(0, -.3, .4 + math.radians(0.03 * (i - 60)))))
        check("a very slow turn is one", abs(d.total - 3) < 0.6, d.total)
        d, was = creep.Drift(fov=60, clock=lambda: t[0]), 0
        for i in range(120):
            t[0] += 0.1
            d.feed((i, real_picture(0, -.3, 0.0 if i < 2 else .4 + math.radians(0.2 * max(0, i - 40)))))
        check("a first picture from elsewhere is soon forgotten", abs(d.total - 15.8) < 1.5, d.total)
        seen = []
        check("his own arm is not the place where he began", not any(around.Around._again(seen, t, 0.0) for t in (305, 310, 315, 340, 358)))
        seen = [(320, 1.0)]
        check("the place where he began is", [around.Around._again(seen, t, t - 357.0) for t in (335, 341, 347, 354)] == [False, False, False, True])
        for text in ("find your creep speed", "find your creep speeds", "learn to creep", "test how slowly you can turn"):
            check("he understands: %s" % text, (td.robot_service.robot_language.parse(text) or {}).get("cmd") == "creep", td.robot_service.robot_language.parse(text))
        check("the usual: 25% and 35% stick, at speed setting 0", creep.found() is None and [creep.gears()[k] for k in creep.KINDS] == [.35] * 3 and [creep.gears(True)[k] for k in creep.KINDS] == [.25] * 3 and creep.known()["clear"] and "usual" in creep.words(creep.known()), creep.table())
        # By hand
        say = lambda t: robot_service.run_command(None, robot_service.robot_language.parse(t))
        check("set by hand, before he found anything", "30%" in say("set your creep speed to 30%") and [creep.gears()[k] for k in creep.KINDS] == [.3] * 3 and creep.known()["creep"]["stick"] == .3 and creep.known()["clear"], creep.table())
        creep._save({"ultra": {"stick": .2, "rate": 2.0}, "creep": {"stick": .4, "rate": 6.0}, "clear": False, "forward": .15, "backward": .3, "levels": [[.2, 2.0], [.3, 4.0], [.4, 6.0]]})
        g = creep.gears()
        check("it stays when he finds something, and the rest is what he found", g["turn"] == .3 and g["least"] == {"turn": .2, "forward": .15, "backward": .3} and abs(g["rate"] - 4) < 1e-6 and "Set by hand: creep for turns" in creep.words(creep.known()), (g, creep.words(creep.known())))
        check("one direction alone", say("set ultra creep forward to twelve percent") == "Ultra creep is now 12% stick forward." and creep.gears(True)["forward"] == .12 and creep.gears(True)["turn"] == .2, creep.table())
        check("no nonsense", creep.set_by_hand("turn", "ultra", 35) and creep.set_by_hand("turn", "creep", 0) and creep.set_by_hand("turn", "creep", "x") and creep.set_by_hand("up", "creep", 5) and creep.gears()["turn"] == .3)
        creep.set_by_hand("turn", "creep", None)
        check("an empty field is what he found again", creep.gears()["turn"] == .4 and creep.gears()["forward"] == .3 and not creep.known()["clear"], creep.table())
        creep.forget_hand()
        check("and all of it", creep.known() == creep.found() and creep.gears()["least"]["forward"] == .15 and abs(creep.gears()["forward"] - .35) < 1e-6, creep.table())
        # Without a motion sensor: the laser scanner follows the floor, which goes along with him, and tells half of the turn
        class Half(object):
            total, breaks = 0.0, 0
            live = staticmethod(lambda: True)

        class Eye(object):
            total, blind, _pts = 0.0, False, []

            def feed(self, shot):
                return True

        for share, name in ((0.5, "a scanner that sees half of the turn isn't believed when a camera saw all of it"), (1.0, "one that sees all of it is")):
            clock, ride = [100.0], Half()
            se = creep.Senses([("front", lambda: None, {"fov": 60})], ride, lambda: clock[0])
            se.eyes[0][2] = Eye()
            for _ in range(300):
                clock[0] += 0.1
                se.eyes[0][2].total += 1.0
                ride.total += share * math.radians(1.0)
                se.feed()
            check(name, abs(se.total - 300) < 14 and se.by == ("front" if share < 1 else "laser"), (se.total, se.by))
        print("RESULT %d passed, %d failed" % (good, bad))
        sys.exit(1 if bad else 0)

    if part == "garage":                    # a door at each end, plain walls between them
        import test_doors
        test_doors.garage()
    W.go, td.room.picture = go, picture
    W.x, W.y, W.h = 0.0, -.3, .4
    seen = W.frame[0]
    td.wait(lambda: W.frame[0] > seen + 2, 5)          # else his first photo is from where he was before
    poll = td.Mega.poll_status

    def poll_status(self):
        st = poll(self)
        return dict(st, x=0, y=0, hold=int(bool(st["x"] or st["y"]) and held[0] == "yes")) if held[0] in ("yes", "none") else st
    td.Mega.poll_status = poll_status
    svc = robot_service.SERVICE = robot_service.RobotService(td.Mega, lambda: "made up").start()
    n_ = [0]

    def behind():
        n_[0] += 1
        return n_[0], cv2.cvtColor(td.room.picture(W.x, W.y, W.h, mount=simulator.mount(True)), cv2.COLOR_GRAY2BGR)
    m = awareness.start(None, lambda: svc.wheels(), None, None, frame=lambda: W.frame, behind=behind if part in ("two", "garage") else None)
    m.told = lambda s: (time.monotonic(), []) if s is None else svc.told_since(s)
    drive_to.start(lambda: svc, lambda: awareness.MAP)
    said = []
    a = around.start(lambda: svc, lambda: awareness.MAP, said.append)
    td.wait(lambda: svc.status()["fresh"] and W.frame[1] is not None, 3)
    svc.arm()
    svc.set_dial(5)
    # Where the photos of a snap were really taken
    true, snap, keep, now = {}, m.snap, stitch.Stitch.keep, [None]

    def snapped():
        at = W.x, W.y, W.h
        got = snap()
        if got:
            got["true"] = at
        return got

    def kept(self, v, *k, **kw):
        got = keep(self, v, *k, **kw)
        s = (m.survey or {}).get("snap")
        true[v.n] = s["true"] if s else (W.x, W.y, W.h)
        return got
    m.snap, stitch.Stitch.keep = snapped, kept
    dials = set()

    def watch():
        while True:
            if a.busy() and (W.told[0] or W.told[1]):
                dials.add(W.told[2])
            time.sleep(0.01)
    w = threading.Thread(target=watch)
    w.daemon = True
    w.start()
    KNOWN = {"ultra": {"stick": .24, "rate": 2.3}, "creep": {"stick": .44, "rate": 6.2}, "clear": True}

    if part in ("find", "dim"):
        x0, y0 = W.x, W.y
        EXPOSURE[0] = 0.25 if part == "dim" else EXPOSURE[0]
        gears = [list(g) for g in m.motion.gears["turn"]]
        check("he begins", a.start("creep") is None, a.note)
        check("he finishes", td.wait(lambda: not a.busy(), 280), a.note)
        got = creep.known()
        print("     " + a.note, W.h)
        check("ultra creep is the least that moves him", got and .24 <= got["ultra"]["stick"] <= .26, got)
        check("always at speed setting 0, and the usual one comes back", dials == {0} and svc.dial == 5 and svc.status()["dial"] in (0, 5), dials)
        check("he learned nothing wrong about his usual speeds", [list(g) for g in m.motion.gears["turn"]] == gears)
        check("no photo was put on his map meanwhile", len(m.stitch.views) <= 1, len(m.stitch.views))
        check("the least that moves him forward and back too", got.get("forward") and .18 <= got["forward"] <= .22 and .31 <= got["backward"] <= .35, (got.get("forward"), got.get("backward"), got.get("straight")))
        check("he hardly left his place for that", math.hypot(W.x - x0, W.y - y0) < 0.25, (W.x - x0, W.y - y0))
        if part == "find":
            g = creep.gears()
            check("creep is as far above that as for a turn", abs(g["forward"] - got["forward"] - g["turn"] + got["ultra"]["stick"]) < 1e-6, g)
            robot_service.run_command(svc, robot_service.robot_language.parse("move forward 2 seconds"))
            want = int(round(100 * g["forward"]))
            check("without a speed he creeps", td.wait(lambda: W.told[0] == want and W.told[2] == 0, 1), (W.told, want))
            y = W.y
            td.wait(lambda: not svc.agent_moving(), 4)
            check("and that moves him", math.hypot(W.x - x0, W.y - y0) > 0.05, (W.x - x0, W.y - y0))
            px = math.radians(got["creep"]["rate"]) * EXPOSURE[0] * 554 + 1
            check("creep is the fastest with clear pictures", got["clear"] and got["why"] == "blur" and 2.0 < px < 4.0, (px, got))
            check("and he knows how long the camera exposes", 0.5 < got["exposure"] / EXPOSURE[0] < 1.7, got["exposure"])
        else:
            check("too dim: he knows", not got["clear"] and "too dim" in a.note, got)
            creep._save(dict(got))
            check("he turns without stopping all the same", a.start() is None and td.wait(lambda: a.stops >= 4, 60) and W.told[1] > 0 and "without stopping" in a.note, a.note)
            a.stop()
    if part == "slow":
        # On the TX1 looking and checking take long. The stick must not go back to rest meanwhile, or his brake closes again and again
        look, room_, steps, zeros = m.front, a.obstacles, [], []

        def slowly(f):
            def g(*k):
                time.sleep(0.7)
                return f(*k)
            return g
        m.front, a.obstacles = slowly(look), slowly(room_)
        STICKS[0] = 9
        a.start("creep")
        td.wait(lambda: W.told[1] > 0, 20)
        shut = closed[0]

        def ramp():
            now = W.told[1]
            zeros.append(now) if not now and "tries" not in a.note else None
            steps.append(now) if now and (not steps or steps[-1] != now) else None
            return zeros or not a.busy() or "He turns" in a.note and len(steps) > 12
        ok = td.wait(ramp, 90)
        check("the stick goes up step by step and never back to rest", ok and not zeros and steps == sorted(steps) and len(steps) > 9, (steps, zeros, a.note))
        check("so his brake stays open", closed[0] == shut, closed[0] - shut)
        svc.stop_all()
        check("and a stop still stops at once", td.wait(lambda: not W.told[1], 0.3), W.told)
        a.stop()
    if part == "drop":
        # He found ultra creep. Then the wheelbase dropped out for a moment, and the stick only went up and up while he stood
        STICKS[0] = 16
        creep.TOP = 4.0
        a.start("creep")
        check("he turns", td.wait(lambda: "He turns" in a.note, 50), a.note)
        held[0], h = "yes", W.h
        check("he lets go once, and what he says gets through again", td.wait(lambda: held[0] is None, 4), a.note)
        check("and he turns on", td.wait(lambda: W.h - h > math.radians(3), 8) and a.busy(), a.note)
        for how, word in (("dead", "didn't push any harder"), ("none", "passes none of my commands on")):
            held[0] = None
            if not a.busy() or "He turns" not in a.note:
                a.stop()
                time.sleep(1.5)
                a.start("creep")
                td.wait(lambda: "He turns" in a.note, 50)
            held[0], most = how, W.told[1]
            ended = td.wait(lambda: not a.busy(), 25)
            check("wheels that answer no more (%s): he says so and pushes no harder" % how, ended and word in a.note, (a.note, most))
        log = open(os.path.join(robot_service.weight_index.INDEX_ROOT, "wheelbase.log")).read()
        check("the log tells", "he stopped turning at" in log and "lets go of the stick" in log and "passes on nothing" in log)
    if part in ("round", "two", "floor", "garage"):
        if part != "round":                     # there with the usual ones, nothing measured
            creep._save(KNOWN)
        if part == "floor":
            STICKS[0] = 50                      # another floor than the one he learned on
        DRAG[0] = 2                             # or it takes three minutes
        h0, t0, sticks = W.h, time.time(), []
        threading.Thread(target=lambda: [sticks.append(W.told[1]) or time.sleep(0.1) for _ in range(900)], daemon=True).start()
        check("he begins", a.start() is None, a.note)
        td.wait(lambda: W.told[1] > 0, 20)
        first = closed[0]
        ok = td.wait(lambda: not a.busy(), 170)
        turned = math.degrees(W.h - h0)
        print("     %s %.0f degrees, %d photos, %.0f s, stick up to there" % (a.note, turned, len(true), time.time() - t0))
        check("he sees again what he saw at first", ok and a.closed and 350 < turned < 440, (turned, a.note, said))
        check("his brake never closed on the way", closed[0] - first <= 1, closed[0] - first)          # once at the end
        if part != "floor":
            check("in ultra creep", set(sticks) - {0} == {round(100 * creep.gears(True)["turn"])}, set(sticks))
        check("at speed setting 0", dials == {0} and svc.dial == 5, dials)
        views = [v for v in m.stitch.views if v.n in true]
        base = views[0]
        turn = [abs(math.degrees(stitch.turned((v.pose[2] - base.pose[2]) - (true[v.n][2] - true[base.n][2]) - (math.pi if v.back else 0)))) for v in views]
        if os.environ.get("DEBUG"):
            worst = lambda back: sorted(round(t, 1) for t, v in zip(turn, views) if v.back == back)[-6:]
            print("     front %s back %s" % (worst(False), worst(True)))
        way = [math.hypot(v.pose[0] - base.pose[0], v.pose[1] - base.pose[1]) for v in views]
        check("a photo every few degrees", len([v for v in views if not v.back]) >= 34 and (part not in ("two", "garage") or len([v for v in views if v.back]) >= 30), (len(views), sum(v.back for v in views)))
        check("each lies in the right direction", max(turn) < (5 if part == "garage" else 3), [round(t, 1) for t in turn])
        check("and he stayed on his spot", max(way) < 0.15, max(way))
        p = stitch.sub(base.pose, m._pose())
        check("he knows where he looks now", abs(math.degrees(stitch.turned(p[2] - (W.h - true[base.n][2])))) < 5, p)
        check("then all is as before", m.survey is None and m.motion.creep is None and svc._trip_dial is None)
    if part == "care":
        creep._save(KNOWN)
        check("he begins", a.start() is None)
        check("he creeps", td.wait(lambda: a.stops >= 3 and W.w > 0.02, 40), a.note)
        svc.stop_all()
        check("a stop ends it", td.wait(lambda: not a.busy(), 3) and m.survey is None and m.motion.creep is None, a.note)
        h = W.h
        time.sleep(1.0)
        check("and he stands", abs(W.h - h) < 0.05 and "Stopped after" in a.note, (W.h - h, a.note))
        W.stuck = True
        a.start()
        check("wheels that don't turn", td.wait(lambda: not a.busy(), 60) and "hardly move" in a.note, a.note)
        W.stuck = False
        a.start()
        td.wait(lambda: a.stops >= 3, 40)
        x, y, _ = m._pose()
        with m._lock:
            m.m["things"].append({"id": 99, "name": "bench", "x": x - 0.75, "y": y, "z": 0.0, "w": 0.3, "l": 0.3, "h": 0.8, "turn": 0.0, "err": 0.1, "sure": 0.9, "told": ["place"], "by": "person", "count": 3, "missed": 0, "seen": time.time()})
        check("something comes too close on the way", td.wait(lambda: not a.busy(), 30) and "too close" in a.note, a.note)
        with m._lock:
            m.m["things"] = []
        slow, take, look = [True], m._take_in, m.front

        def lazy(*k):
            while slow[0]:
                time.sleep(0.05)
            return take(*k)
        a.start()
        td.wait(lambda: a.stops >= 2, 30)
        m._take_in, m.front = lazy, lambda: time.sleep(1.1) or look()       # the map can't keep up, and he sees and steers late
        halts, t0, h = 0, time.time(), W.h
        while time.time() < t0 + 25:
            halts += not W.told[1]
            time.sleep(0.05)
        check("he turns on without a pause", not halts and W.h - h > math.radians(25) and a.busy(), (halts, W.h - h, a.note))
        slow[0] = False
        a.stop()
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.stdout.flush()
    os._exit(1 if bad else 0)
