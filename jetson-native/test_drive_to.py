#!/usr/bin/env python3
"""Driving to a tapped spot: everything is real but the Mega, the wheels and the room, which are made up. The pictures are drawn, see test_eyes.py."""
import math
import os
import random
import sys
import threading
import time

import test_eyes as room            # sets a folder of its own, and leaves without OpenCV
import cv2
import numpy as np
import along
import awareness
import drive_to
import gyro
import planner
import robot_service
import simulator
import stitch
import test_stitch

test_stitch.furnish()
good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


class World(object):
    """Where he really is. His wheels are weaker than he thinks, and pull to one side."""

    def __init__(self):
        self.x = self.y = self.h = self.v = self.w = 0.0
        self.rest, self.pushed = 9.0, 0.0          # his brake closes at a stop, and takes a moment to open
        self.told, self.at, self.stuck, self.person = (0, 0, 0), time.monotonic(), False, None
        self.feels = False          # whether he has a motion sensor: other tests use this world, too, and turn him by hand
        self.sticky, self.felt, self.gone, self.far = 0.0, 0.0, 0.0, []
        self.lock, self.truth = threading.Lock(), {}
        self.frame, self.dark, self.quit = (0, None), False, False
        threading.Thread(target=self.see, daemon=True).start()

    def go(self):
        with self.lock:
            now = time.monotonic()
            dt, self.at = min(0.3, now - self.at), now
            ahead, side, dial = self.told
            if abs(ahead) + abs(side) < 6 or not dial and not ahead and not side:
                self.rest, self.pushed = self.rest + dt if abs(self.v) < 0.03 and abs(self.w) < 0.05 else 0.0, 0.0
            else:
                self.pushed += dt / simulator.opens_s(ahead, side, dial)
                if self.rest < 0.5 or self.pushed > 1.0:
                    self.rest = 0.0
                else:
                    ahead = side = 0
            stands = abs(self.v) < 0.01 and abs(self.w) < 0.02
            if max(abs(ahead), abs(side)) / 100.0 * simulator.pace(dial) / simulator.pace(0) < self.sticky * (1.0 if stands else 0.4):
                ahead = side = 0            # it takes more to get him going than to keep him going
            v = 0 if self.stuck else ahead / 100.0 * simulator.pace(dial) * simulator.size("speed") * 0.92
            w = 0 if self.stuck else side / 100.0 * simulator.pace(dial) * math.radians(simulator.size("turn")) * 0.95 + 0.03 * v
            k = min(1.0, dt / 0.25)
            self.v += (v - self.v) * k
            self.w += (w - self.w) * k
            self.x += self.v * dt * math.sin(self.h + self.w * dt / 2)
            self.y += self.v * dt * math.cos(self.h + self.w * dt / 2)
            self.h += self.w * dt
            self.felt += 1.01 * self.w * dt         # no motion sensor is quite right
            self.gone += 0.98 * self.v * dt         # nor a laser scanner

    def feel(self):
        """What his motion sensor tells of a turn. Without it only one camera could, and when he turns with sticky wheels nobody knows whether they slip or it
        is fooled: then he may believe that he has turned."""
        if not self.feels:
            return
        g = gyro.GYRO
        with self.lock, g._lock:
            g.zero, g._last, g._at = (0.0, 0.0, 0.0), self.at, self.at
            g.total, g.rate = self.felt, self.w
            g._log.append((self.at, self.felt))

    def measure(self):
        """How far he has gone by his laser scanner, see along.Beside.count(): four times a second, and a moment late. In the dark he shall see nothing at all."""
        if self.dark:
            self.far = []
            return None
        now = time.monotonic()
        with self.lock:
            if not self.far or self.at - self.far[-1][0] >= 0.25:
                self.far = self.far[-20:] + [(self.at, self.gone + random.gauss(0, 0.005))]
        got = [p for p in self.far if p[0] <= now - 0.2]
        return (got[-1][0], (0.0, got[-1][1], 0.0), True, 0) if got else None

    def see(self):
        n = 0
        while not self.quit:
            n += 1
            self.go()
            self.feel()
            at = self.x, self.y, self.h
            img = cv2.cvtColor(np.zeros((480, 640), np.uint8) if self.dark else room.picture(*at, person=self.person), cv2.COLOR_GRAY2BGR)
            self.note(img, at)
            self.frame = n, img
            time.sleep(0.03)

    def note(self, img, at):
        """Where a picture was really taken: truth[id(picture)]. The picture is kept, so that no other one gets its id."""
        self.truth[id(img)] = at, img
        for k in list(self.truth)[:-300]:
            self.truth.pop(k, None)

    def inside(self):
        """The thing that he stands in, if any."""
        f, b, s = simulator.shape()
        me = planner.corners(self.x, self.y, self.h, f, b, s)
        for x0, x1, y0, y1, _ in room.BOXES + ([self.person] if self.person else []):
            if planner.overlap(me, planner.corners((x0 + x1) / 2.0, (y0 + y1) / 2.0, 0, (y1 - y0) / 2.0, (y1 - y0) / 2.0, (x1 - x0) / 2.0)):
                return x0, y0
        return None


WORLD = World()


class Mega(object):
    def __init__(self, port="made up"):
        self.ser, self.status_time, self.auto, self.estop, self.enable = object(), 0.0, 0, 0, False

    def open(self):
        return True

    def close(self):
        self.ser = None

    def poll_status(self):
        self.status_time = time.monotonic()
        x, y, dial = WORLD.told
        return {"fw": 12, "connected": 1, "xbox": 0, "autonomy": self.auto, "estop": self.estop, "estop_by": "usb" if self.estop else "", "source": "usb" if self.auto else "idle", "x": x, "y": y, "dial": dial}

    def send_drive(self, x, y, dial=0, l_arm=128, r_arm=128, estop=False, enable=False, clear=False, release=False, wake=False):
        WORLD.go()
        self.auto = 0 if estop or release or not enable else 1
        self.estop = 1 if estop else 0 if clear else self.estop
        WORLD.told = (x, y, dial) if self.auto and not self.estop else (0, 0, 0)
        return True


def wait(test, s):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.05)
    return False


def off(x, y):
    return math.hypot(WORLD.x - x, WORLD.y - y)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    WORLD.feels = True
    if "camera" not in sys.argv[2:]:            # with that: only one camera and the motion sensor. Near a bare wall he can't see then how far he goes, and stops
        along.Beside.count = lambda self: WORLD.measure()
    svc = robot_service.SERVICE = robot_service.RobotService(Mega, lambda: "made up").start()
    m = awareness.start(None, lambda: svc.wheels(), None, None, frame=lambda: WORLD.frame)
    d = drive_to.start(lambda: svc, lambda: awareness.MAP)
    wait(lambda: svc.status()["fresh"], 3)
    ask = lambda **k: drive_to.request(k)
    def afresh(sticky=0.0):
        """Puts him back where he began, with a new map."""
        with WORLD.lock:
            WORLD.x = WORLD.y = WORLD.h = WORLD.v = WORLD.w = 0.0
            WORLD.sticky, WORLD.rest = sticky, 9.0
        put = time.monotonic()
        time.sleep(1.0)
        wait(lambda: (awareness.EYES.newest() or (None, 0.0))[1] > put + 0.3, 10)           # a picture from there
        awareness.request({"action": "map", "do": "new"})
        m.near.clear()
        time.sleep(1.5)
    def inward():
        """A spot 0.9 m from him towards the middle of the room, whichever way he looks. At the wall he says that he doesn't fit there, and is right."""
        return stitch.add(m._pose(), (0.0, 0.9 if (WORLD.y < 0.8) == (math.cos(WORLD.h) > 0) else -0.9, 0.0))
    check("not without control", ask(do="plan", x=0.2, y=1.5) is None and "control" in (ask(do="go") or "") and d.state == "ready", d.note)
    svc.arm()
    svc.set_dial(0)
    m.tick()
    WORLD.told, at = (0, 0, 0), WORLD.y
    svc.move(0.8, 0, 2.5)
    time.sleep(3.2)
    check("speed 0 is his slowest, not standing still, and the map knows it", WORLD.y - at > 0.03 and abs(m.m["pose"]["y"] - WORLD.y) < 0.05, (WORLD.y, m.m["pose"]["y"]))
    with WORLD.lock:
        WORLD.x = WORLD.y = WORLD.h = 0.0
    m.correct({"action": "pose", "x": 0, "y": 0, "h": 0})
    time.sleep(1.2)
    svc.set_dial(5)
    check("nothing moves until Go", not svc.agent_moving() and off(0, 0) < 0.01)
    check("not where he doesn't fit, or nowhere", ask(do="plan", x="a") and ask(do="fly") and ask(do="plan", x=500, y=0))

    at0 = WORLD.x, WORLD.y
    ask(do="plan", x=0.3, y=1.4)
    ask(do="go")
    notes = []
    check("he sets off straight away, without turning aside or backing up to look at the floor first", wait(lambda: notes.append((WORLD.y, WORLD.h)) or WORLD.y > at0[1] + 0.15, 15) and min(n[0] for n in notes) > at0[1] - 0.02
          and all(-0.1 < n[1] < 0.45 for n in notes), (d.note, WORLD.y, min(n[1] for n in notes), max(n[1] for n in notes)))
    ask(do="stop")
    wait(lambda: abs(WORLD.v) + abs(WORLD.w) < 0.01, 3)
    with WORLD.lock:
        WORLD.x = WORLD.y = WORLD.h = 0.0
    # Nobody has carried the real one. Here his next photo must be one from where he stands now, else the new map begins with what he saw from the old place
    put = time.monotonic()
    time.sleep(1.0)
    wait(lambda: (awareness.EYES.newest() or (None, 0.0))[1] > put + 0.3, 10)
    awareness.request({"action": "map", "do": "new"})
    m.near.clear()
    time.sleep(1.5)
    check("a new map begins where he stands", math.hypot(*m._pose()[:2]) < 0.02 and abs(m._pose()[2]) < 0.02, m._pose())
    m.near.viewed({"back": False, "fov": 90, "tilt": 60, "camera": 1.1, "ahead": 0.4})      # as if he had been driven there
    m.near.viewed({"back": True, "fov": 90, "tilt": 60, "camera": 1.1, "ahead": 0.4})

    # something low close to his right side: 6 cm
    front, back, half = simulator.shape()
    laser, d.world().laser = d.world().laser, lambda: [(half + 0.06, front - 0.1), (half + 0.06, front - 0.2)]
    here = m._pose()
    check("his body, not only the way ahead: no turn into what stands beside him", d._close_call(0.0, 0.3, here) is not None and "right" in d._where(d._close_call(0.0, 0.3, here)))
    check("straight on along it he may", d._close_call(0.2, 0.0, here) is None and d._close_call(-0.2, 0.0, here) is None)
    d.world().laser = lambda: [(0.0, front + 0.12)]
    check("not ahead into something, but away from it", d._close_call(0.3, 0.0, here) is not None and d._close_call(-0.3, 0.0, here) is None)
    d.world().laser = lambda: [(np.float64(0.0), np.float64(front + 0.3))]
    room_ = d._room(False)[0]
    check("the room ahead of him is a plain number, also when the laser measured it", type(room_) is float and 0.1 < room_ < 0.3, repr(room_))
    d.world().laser = lambda: [(-half - 0.06, -back + 0.1)]
    check("nor his tail into something in a turn to the right", d._close_call(0.0, 0.3, here) is not None and d._close_call(0.0, -0.3, here) is None)
    d.world().laser = laser

    if part in ("", "go"):
        ask(do="plan", x=0.3, y=1.4)
        check("he sets off", ask(do="go") is None and wait(lambda: off(0, 0) > 0.1, 20) and svc.agent_moving(), svc.status()["step"])
        check("training makes room while he drives", robot_service.motion_priority.held() or svc.agent_moving())
        done = wait(lambda: d.state == "", 80)
        p = m.m["pose"]
        check("he arrives at the spot", done and "Done" in d.note and off(0.3, 1.4) < 0.2, "%s, really %.2f %.2f, he thinks %.2f %.2f" % (d.note, WORLD.x, WORLD.y, p["x"], p["y"]))
        check("and stands", wait(lambda: abs(WORLD.v) < 0.01, 2) and not svc.agent_moving())
        check("the map grew on the way", len(m.stitch.views) >= 3, len(m.stitch.views))
        ask(do="plan", x=0.0, y=0.4)
        ask(do="go")
        done = wait(lambda: d.state == "", 80)
        check("and back", done and off(0.0, 0.4) < 0.25, "%s %.2f %.2f, he thinks %.2f %.2f" % (d.note, WORLD.x, WORLD.y, p["x"], p["y"]))

    if part in ("", "map"):
        # What stands on all of his map takes longer than the whole drive. On the robot, with 330 photos, his look around waited for it and he never got anywhere
        wait(lambda: d.state == "", 5)
        at = WORLD.x, WORLD.y
        spot = inward()
        ask(do="plan", x=spot[0], y=spot[1])
        real, asked, over = m.solid_things, [], threading.Event()
        m.solid_things = lambda: asked.append(1) or over.wait(60) and [] or real()
        ask(do="go")
        ages, end = [], time.monotonic() + 30
        while d.state and time.monotonic() < end:
            if d._seen:
                ages.append(time.monotonic() - d._seen["at"])
            time.sleep(0.05)
        check("his map isn't worked out before he is there: he goes all the same", len(asked) == 1 and "Done" in d.note and math.hypot(WORLD.x - at[0], WORLD.y - at[1]) > 0.6, (asked, d.note))
        check("and what he sees around him is never old", ages and max(ages) < 1.5, max(ages or [99]))
        m.solid_things = real
        over.set()
        time.sleep(1.0)

    if part in ("", "slow"):
        # Each picture takes 0.9 s, as on his busy TX1. That made him steer every other second only, and his brake never opened
        import eyes
        quick, eyes.Moves.feed = eyes.Moves.feed, lambda self, *a, **k: time.sleep(0.9) or quick(self, *a, **k)
        time.sleep(2.0)
        at, told, gaps = (WORLD.x, WORLD.y, WORLD.h), [], []
        spot = inward()
        ask(do="plan", x=spot[0], y=spot[1])
        ask(do="go")
        end = time.monotonic() + 60          # he may have to turn around first, which takes 25 s at the slowest setting
        while d.state and time.monotonic() < end and math.hypot(WORLD.x - at[0], WORLD.y - at[1]) < 0.3:
            told.append(any(WORLD.told[:2]))
            time.sleep(0.05)
        check("pictures that take 0.9 s: he steers ten times a second all the same", d.rate > 7, d.rate)
        check("without a gap, and he goes", math.hypot(WORLD.x - at[0], WORLD.y - at[1]) >= 0.3 and all(told[told.index(True):]), (d.note, len(told), told.count(False)))
        ask(do="stop")
        eyes.Moves.feed = quick
        time.sleep(3.0)

    if part in ("", "stops"):
        for name, how, paused in (("Stop button", lambda: svc.halt(True), True), ("\"Twisty stop\"", lambda: svc.stop_all(), False), ("emergency stop", svc.estop, False),
                                  ("a person takes the buttons", lambda: svc.move(0.0, 0.3, 0.2), True), ("Stop on the map", lambda: ask(do="stop"), False)):
            svc.clear_estop() if svc.estopped() else None
            wait(lambda: not svc.estopped(), 2)
            svc.arm() if svc.why_blocked() else None
            svc.resume()
            goal = (0.0, 1.5) if WORLD.y < 0.8 else (0.0, 0.0)
            why = ask(do="plan", x=goal[0], y=goal[1]) or ask(do="go")
            began = wait(lambda: abs(WORLD.v) + abs(WORLD.w) > 0.05, 12)
            how()
            ended = wait(lambda: d.state == "" and not svc.agent_moving(), 1.0)
            time.sleep(0.9)
            check("%s ends it" % name, why is None and began and ended and abs(WORLD.v) + abs(WORLD.w) < 0.02 and svc.paused() == paused, (why, began, ended, d.note))
        svc.resume()
        # the program that steers hangs
        tok = svc.begin_way("x")["token"]
        svc.steer(tok, 0.0, 0.5)
        moved = wait(lambda: WORLD.told[1] > 0, 1)
        check("nobody steers any more: he stands", moved and wait(lambda: WORLD.told[:2] == (0, 0), 0.8))
        svc.end_way(tok)
        check("an old one can't steer", not svc.steer(tok, 1.0, 0.0))

    if part in ("", "care"):
        svc.resume()
        afresh()                # from where he ended before, the last spot of this part lies right at a box, and he rightly stops before it
        WORLD.stuck = True
        ask(do="plan", x=0.0, y=1.2)
        ask(do="go")
        check("wheels that don't turn", wait(lambda: d.state == "", 26) and "doesn't move" in d.note or "cameras" in d.note, d.note)
        WORLD.stuck = False
        ask(do="plan", x=0.0, y=1.6)
        ask(do="go")
        wait(lambda: off(0, 0) > 0.2, 15)
        WORLD.dark = True
        at = WORLD.y
        ended = wait(lambda: d.state == "", 30)
        check("he sees nothing: he stops soon", ended and ("nothing can tell" in d.note or "doesn't move" in d.note) and WORLD.y - at < 1.1, (d.note, round(WORLD.y - at, 2)))
        WORLD.dark = False
        m.m["lost"] = True
        check("he doesn't know where he is: nowhere far away", "where I am" in (ask(do="plan", x=0.0, y=6.0) or "") and not d.free)
        with m._lock:                                   # by his map he is somewhere quite different
            was = m._pose()
            m.m["pose"].update(x=was[0] + 5.0, y=was[1] - 3.0, h=was[2] + 1.0)
            spot = stitch.add(m._pose(), (0.3, 0.9, 0.0))
        true = stitch.add((WORLD.x, WORLD.y, WORLD.h), (0.3, 0.9, 0.0))
        why = ask(do="plan", x=spot[0], y=spot[1])
        shown = d.show()["way"][-1]
        check("but to a spot close to him, and it is shown where it was tapped", why is None and d.free and math.hypot(shown[0] - spot[0], shown[1] - spot[1]) < 0.15, (why, spot, shown))
        ask(do="go")
        wait(lambda: abs(WORLD.v) + abs(WORLD.w) > 0.05, 12)
        with m._lock:                                   # he recognizes something on the way
            m.m["pose"].update(x=1.0, y=1.0, h=0.0)
        done = wait(lambda: d.state == "", 60)
        check("he gets there, whatever a photo says about his place meanwhile", done and "Done" in d.note and off(true[0], true[1]) < 0.25, (d.note, round(off(true[0], true[1]), 2)))
        check("afterwards his map counts again", not d.free)
        m.m["lost"] = False
        m.correct({"action": "pose", "x": WORLD.x, "y": WORLD.y, "h": WORLD.h})
        # So near that backing up is clearly the shorter way. From 1 m on he may as well turn around, and then he looks at a bare wall here: this one camera
        # can't tell how he moves towards that, so he stops, as he should
        spot = stitch.add(m._pose(), (0.0, -0.7, 0.0))
        true = stitch.add((WORLD.x, WORLD.y, WORLD.h), (0.0, -0.7, 0.0))
        why = ask(do="plan", x=spot[0], y=spot[1]) or ask(do="go")
        wait(lambda: abs(WORLD.v) + abs(WORLD.w) > 0.05, 12)
        m.m["lost"] = True
        done = wait(lambda: d.state == "", 60)
        check("unsure on the way: he does the rest without his map", why is None and done and "Done" in d.note and off(true[0], true[1]) < 0.25, (why, d.note, round(off(true[0], true[1]), 2)))
        m.m["lost"] = False
        m.correct({"action": "pose", "x": WORLD.x, "y": WORLD.y, "h": WORLD.h})
        m.correct({"action": "add", "name": "crate", "x": WORLD.x, "y": WORLD.y + 1.3})
        t = m.find_thing("crate")
        m.correct({"action": "set", "id": t, "w": 6.0, "l": 0.3})
        check("no way through a thing on his map", ask(do="plan", x=WORLD.x, y=WORLD.y + 1.3) is not None, d.note)
    if part in ("", "blocked"):
        # Somebody has put a thing in his way that isn't on the map
        svc.resume()
        afresh()
        WORLD.person = (-0.35, 0.35, 2.0, 2.4, 1.2)
        why = ask(do="plan", x=0.0, y=1.75) or ask(do="go")             # his front would be in it
        hit = wait(lambda: WORLD.inside() or d.state == "", 60) and WORLD.inside()
        check("he doesn't run into what is not on the map", why is None and WORLD.y > 0.2 and not hit and "Done" not in d.note, (hit, d.note, d.state, round(WORLD.y, 2)))
        WORLD.person = None

    if part in ("", "sticky"):
        svc.resume()
        m.felt.rolls = lambda: abs(WORLD.v) + abs(WORLD.w) > 0.02            # what his motion sensor feels on the real wheels
        for sticky in (0.9,):
            afresh(sticky)
            dials = [0]
            why = ask(do="plan", x=0.35, y=0.95) or ask(do="go")
            fast = [0.0]
            done = wait(lambda: dials.append(WORLD.told[2] if any(WORLD.told[:2]) else 0) or fast.append(abs(WORLD.v)) or d.state == "", 60)
            check("wheels that need %d%% of the stick at speed setting 0 to get going: 3 feet, all the same" % (100 * sticky), why is None and done and "Done" in d.note and off(0.35, 0.95) < 0.5,          # one camera alone tells the start badly
                  (why, d.note, round(WORLD.x, 2), round(WORLD.y, 2), round(WORLD.h, 2)))
            check("with a higher speed setting where it takes one, and no jump", (max(dials) > 0 or sticky < 1) and max(dials) <= drive_to.POWER and max(fast) < 0.5, (max(dials), max(fast)))
        WORLD.sticky = 0.0
        del m.felt.rolls
    WORLD.quit = True
    drive_to.stop()
    awareness.stop()
    svc.stop()
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
