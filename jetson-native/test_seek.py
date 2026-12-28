#!/usr/bin/env python3
"""Turning or driving until he sees something. The wheels and the detector are made up, see test_drive_to.py. python3 test_seek.py [part]"""
import math
import os
import sys
import time

import test_drive_to as td          # sets a folder of its own, and leaves without OpenCV
import awareness
import robot_language as rl
import robot_service as rs
import seek
import trt_detector

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


W, part = td.WORLD, sys.argv[1] if len(sys.argv) > 1 else ""
THINGS, STATE = [], {"slow": 0.12, "works": True, "ghost": 0, "calls": 0}


def look():
    """What a detector would say: things within 30 degrees of straight ahead, as it was when the look began."""
    STATE["calls"] += 1
    if not STATE["works"]:
        return None
    x, y, h = W.x, W.y, W.h
    time.sleep(STATE["slow"])
    out = []
    for name, tx, ty, conf in THINGS:
        a = (math.atan2(tx - x, ty - y) - h + math.pi) % (2 * math.pi) - math.pi
        d = math.hypot(tx - x, ty - y)
        if abs(a) < math.radians(30) and d > 0.2:
            high = min(100.0, 60.0 / d)
            out.append({"label": name, "conf": conf, "box": [50 + math.degrees(a) / 30 * 50 - 5, max(0.0, 60 - high / 2), 10, high]})
    if STATE["ghost"] and abs(W.w) > 0.05:         # only there while he moves
        STATE["ghost"] -= 1
        out.append({"label": "motorcycle", "conf": 0.9, "box": [45, 40, 10, 20]})
    return out


told = []
svc = rs.SERVICE = rs.RobotService(td.Mega, lambda: "made up").start()
m = awareness.start(None, lambda: svc.wheels(), None, None, frame=lambda: W.frame)
svc.steering = m.steering
room = [(99.0, 2.0)]
s = seek.start(lambda: svc, look, told.append, lambda: room[0], lambda: awareness.MAP)
bike = lambda seen: trt_detector.match_detections(seen, "motorcycle")


def go(do, dial=6, wait_s=30, speed=1.0):
    del told[:]
    svc.set_dial(dial)
    said = s.start(do, "a motorcycle", bike, speed)
    td.wait(lambda: not s.busy(), wait_s)
    return said, told[0] if told else None


def place(x=0.0, y=0.0, h=0.0):
    td.wait(lambda: abs(W.w) < 0.005 and abs(W.v) < 0.005, 3)
    with W.lock:
        W.x, W.y, W.h, W.v, W.w = x, y, h, 0.0, 0.0
    time.sleep(0.4)


td.wait(lambda: svc.status()["fresh"], 3)
check("not without control", "control" in go("right")[0] and not s.busy(), s.note)
svc.arm()
check("at speed 0 too", "speed is 0" not in go("right", dial=0, wait_s=1)[0])
svc.halt()
td.wait(lambda: not s.busy(), 5)

if part in ("", "turn"):
    for dial, side, bearing in ((6, "right", 120), (14, "left", -100)):
        place()
        THINGS[:] = [("motorcycle", 3 * math.sin(math.radians(bearing)), 3 * math.cos(math.radians(bearing)), 0.8), ("person", 0.0, 3.0, 0.9)]
        said, end = go(side, dial)
        off = math.degrees(W.h) - bearing
        check("he turns %s, stops and faces it, at speed %d" % (side, dial), "until I see a motorcycle" in said and end and end.startswith("I see a motorcycle") and "80% sure" in end and abs(off) < 14, (said, end, off))
        check("and stands", td.wait(lambda: abs(W.w) < 0.01, 2) and not svc.agent_moving())
    # Without a speed he creeps, whatever the speed setting is
    place()
    THINGS[:] = [("motorcycle", 3.0 * math.sin(1.0), 3.0 * math.cos(1.0), 0.8)]
    fast = [0.0]
    import threading
    def watch():
        while fast is not None and not fast[1:]:
            fast[0] = max(fast[0], abs(W.w))
            time.sleep(0.02)
    threading.Thread(target=watch).start()
    said, end = go("right", 14, 30, "creep")
    fast.append(1)
    check("he creeps when nobody says how fast", end and end.startswith("I see a motorcycle") and 0.05 < fast[0] < 0.2, (end, fast))
    said, end = go("right")
    check("it is there already: he doesn't go looking", end and end.startswith("I already see"), end)

if part in ("", "not"):
    place()
    THINGS[:] = [("motorcycle", 0.0, 3.0, 0.3)]
    STATE["ghost"] = 2
    said, end = go("right", 10, 45)
    check("a glimpse that isn't there when he looks again doesn't count, and once around is enough", end and "all the way around" in end and 350 < math.degrees(W.h) < 420, (end, math.degrees(W.h)))

if part in ("", "ahead"):
    place(0.0, -0.6)
    THINGS[:] = []
    room[0] = (99.0, 2.0)
    import threading
    threading.Timer(2.5, lambda: THINGS.append(("motorcycle", W.x, W.y + 4.0, 0.8))).start()
    said, end = go("forward")
    check("he drives until it comes into view", end and end.startswith("I see a motorcycle") and W.y > -0.3, (end, W.y))
    place(0.0, -0.6)
    THINGS[:] = []
    threading.Timer(1.5, lambda: room.__setitem__(0, (0.2, 0.2))).start()
    said, end = go("forward")
    check("he stops where something is in the way", end and "in front of me" in end, end)
    room[0] = (99.0, 2.0)
    place(0.0, -0.6)
    W.stuck = True
    said, end = go("forward")
    check("and when his wheels don't turn", end and "blocking my wheels" in end, end)
    W.stuck = False

if part in ("", "ends"):
    for name, stop in (("Twisty stop", svc.stop_all), ("Stop button", lambda: svc.halt(True)), ("E-stop", svc.estop), ("a person drives", lambda: svc.move(0.0, 0.0, 0.1)), ("Release", svc.disarm)):
        svc.clear_estop()
        svc.disarm() if not svc.why_blocked() is None else None
        time.sleep(0.5)
        svc.arm()
        svc.resume()
        td.wait(lambda: svc.why_blocked() is None, 3)
        place()
        THINGS[:] = []
        svc.set_dial(6)
        del told[:]
        s.start("right", "a motorcycle", bike)
        turned = td.wait(lambda: W.w > 0.1, 5)
        stop()
        check("%s ends it" % name, turned and td.wait(lambda: abs(W.w) < 0.02, 1.5) and td.wait(lambda: not s.busy(), 2), (turned, W.w, s.note, svc.why_blocked()))
    svc.disarm()
    time.sleep(0.5)
    svc.arm()
    svc.resume()
    td.wait(lambda: svc.why_blocked() is None, 3)
    place()
    s.start("right", "a motorcycle", bike)
    td.wait(lambda: W.w > 0.1, 5)
    STATE["slow"] = 3.0
    check("a detector that hangs: he stands still until it answers", td.wait(lambda: abs(W.w) < 0.02, 2.5), W.w)
    STATE["slow"] = 0.12
    svc.stop_all()
    td.wait(lambda: not s.busy(), 5)

if part in ("", "words"):
    for text, want in (("Turn right until you see a motorcycle", ("right", "a motorcycle")), ("twisty, turn left slowly until you see the dog", ("left", "the dog")),
                       ("drive forward until you see me", ("forward", "me")), ("spin around until you find my bike", ("right", "my bike")), ("turn right until you see a cat, then stop", ("right", "a cat")),
                       ("drive forward and stop when you see a person", ("forward", "a person")), ("look for a chair", ("right", "a chair"))):
        c = rl.parse(text) or {}
        check("understood: " + text, c.get("cmd") == "until" and (c["do"], c["see"]) == want, c)
    for text in ("turn right until you don't see a dog", "turn right until you see a dog or a cat", "back up until you see a wall", "turn right until it is dark", "drive forward for 2 seconds until you see a cat", "turn right until you see a cat, then drive forward"):
        c = rl.parse(text) or {}
        check("refused: " + text, c.get("cmd") == "refuse", c)
    check("no order to move", rl.parse("what do you do until you see a doctor") is None and rl.parse("stop when you see a dog") is None)
    check("only what a detector can tell", [trt_detector.known_thing(x) for x in ("motorcycle", "motorcycles", "motor bike", "red chair", "welder", "")] == [True, True, True, False, False, False])
W.quit = True
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
