#!/usr/bin/env python3
"""The simulator: python3 jetson-native/test_simulator.py"""
import math
import os
import subprocess
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import simulator as sm

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    if not ok:
        print("FAIL %s %s" % (name, detail))


now = [100.0]
s = sm.Simulator(lambda: now[0])


def run(seconds, data=None):
    r = s.request(data)
    for _ in range(int(round(seconds / 0.1))):
        now[0] += 0.1
        r = s.request(data if data and data.get("action") == "drive" else None)
    return r


def near(a, b, by):
    return abs(a - b) <= by


out = subprocess.check_output([sys.executable, "-c", "import sys, simulator; print([m for m in sys.modules if m.startswith('robot') or m == 'serial'])"],
                              cwd=os.path.dirname(os.path.abspath(__file__))).decode()
check("it loads nothing that can reach the robot", out.strip() == "['robot_language']", out)
a = s.request()
check("he starts free of obstacles", s._hits(s.x, s.y, s.heading) is None)
r = run(3, {"action": "say", "text": "drive forward for 1 second at full speed"})
want = 5.9 * sm.FOOT * sm.pace(5)
check("forward moves him the right distance", near(r["y"] - a["y"], want, 0.05) and near(r["x"], a["x"], 1e-6) and not r["busy"], (r["y"] - a["y"], want))
check("and he says how far", "feet forward" in r["note"], r["note"])
r = run(2, {"action": "say", "text": "turn right for 1 second at 50% at speed 7"})
check("right is clockwise, at the named stick and speed", near(math.degrees(r["heading"]), 45 * sm.pace(7), 1.5), math.degrees(r["heading"]))
r = run(2, {"action": "say", "text": "turn left at 50% at speed 7, then wave your left arm"})
check("left undoes it", near(math.degrees(r["heading"]), 0, 1.5), math.degrees(r["heading"]))
run(9)
r = run(5, {"action": "say", "text": "lower both arms for 4 seconds"})
check("arms go down to their end", r["arms"] == {"left": sm.ARM_MIN, "right": sm.ARM_MIN}, r["arms"])
r = run(2, {"action": "say", "text": "raise your left arm"})
check("one arm goes up", r["arms"]["left"] > sm.ARM_MIN + 20 and r["arms"]["right"] == sm.ARM_MIN, r["arms"])

s.request({"action": "reset"})
y = s.request()["y"]
r = run(1, {"action": "drive", "forward": 1})
check("holding a button drives", r["y"] > y + 0.4)
r = run(2)
y = r["y"]
check("letting go stops, also without a message", near(run(1)["y"], y, 1e-6))
s.request({"action": "dial", "dial": 14})
r = run(8, {"action": "drive", "forward": 1})
check("he stops at the wall and counts it once", "bumped into" in r["note"] and r["bumps"] == 1 and s._hits(s.x, s.y, s.heading) is None, r["note"])
y = r["y"]
check("and can back away", run(1, {"action": "drive", "forward": -1})["y"] < y - 0.3)
r = s.request({"action": "say", "text": "drive forward for 5 seconds"})
r = run(1, {"action": "say", "text": "stop"})
y = r["y"]
check("stop ends a plan", not r["busy"] and near(run(1)["y"], y, 1e-6))
check("nothing moves while nobody looks", s.request({"action": "say", "text": "back up for 5 seconds"})["busy"])
now[0] += 60
check("he waits for the page to come back", s.request()["busy"] and near(s.y, y, 0.05))
s.request({"action": "reset"})
r = s.request({"action": "say", "text": "set your speed to 0"})
check("speed by command", r["dial"] == 0)
check("speed 0 is slow, not off", 0 < sm.pace(0) < sm.pace(1) < sm.pace(14) == 1.0 and "won't" not in s.request({"action": "say", "text": "drive forward"})["note"])
for text, part in (("take control", "Not needed"), ("what is the weather", "only knows"), ("drive forward for 90 seconds", "at most")):
    check("reply to %s" % text, part in s.request({"action": "say", "text": text})["note"], s.note)

r = s.request({"action": "set", "values": {"height": 50, "width": "24.5"}})
f = dict((x["key"], x) for x in r["fields"])
check("measurements are kept", r["ok"] and f["width"]["value"] == 24.5 and not f["width"]["guess"] and f["length"]["guess"] and near(r["size"]["height"], 1.27, 1e-6))
check("also after a restart", sm.Simulator().size("width") == 24.5 * sm.INCH)
for v in ({"height": 5}, {"height": "tall"}, {"height": float("nan")}, {"axle": 45}):
    check("refused: %s" % v, not s.request({"action": "set", "values": v})["ok"] and s.size("height") == 50 * sm.INCH)
r = s.request({"action": "set", "values": {"width": None}})
check("clearing one brings the estimate back", [x for x in r["fields"] if x["key"] == "width"][0]["guess"])
s.request({"action": "set", "values": {"room_w": 30, "room_l": 30}})
s.x = s.y = 8.5
s.request({"action": "set", "values": {"room_w": 10, "room_l": 10}})
check("a smaller room leaves him inside it", s._hits(s.x, s.y, s.heading) is None)
for w, l in ((10, 10), (60, 10), (16, 14), (60, 60)):
    s.request({"action": "set", "values": {"room_w": w, "room_l": l}})
    s.request({"action": "reset"})
    check("free start in %dx%d" % (w, l), s._hits(s.x, s.y, 0) is None)
check("nonsense is harmless", not s.request({"action": "fly"})["ok"] and s.request([1])["ok"] and s.request({"action": "drive", "forward": "x", "turn": float("nan")})["ok"])
# the tow post on his back
import awareness as aw
import lidar
import near
import planner
simulator = sm
INCH = sm.INCH
sm2 = sm._get()
check("it is not on him at first: the TX1 has its own mount within his outline", not sm2.tow and sm2.shape()[1] > sm2.size("back_off"))
sm2.attach(True)
whole = sm2.shape()[1]
check("on him it makes him longer", sm2.tow and abs(whole - (sm2.size("length") - sm2.size("axle") + 13 * INCH)) < 1e-6)
m = aw.Awareness()
said = m.chat("Twisty, what is attached to you?")
check("he knows about it", "tow post" in said and "13 inches" in said, said)
check("other questions are not for this", all(simulator.attachment_chat(t) is None for t in ("what is that", "what do you see", "what is on the table", "is the door on", "what is behind you", "what are you", "what is on")))
n = near.Near()
spot = (0.0, -(whole - 0.05), 0.3, 0.01)
n.add([spot] * 4, (0.05, 1.1))
check("he doesn't take it for an obstacle", not n.things())
las = lidar.Lidar()
las.change({"ahead": 0.0})
las._turn, las._at = [(180.0, whole - 0.05), (180.0, whole + 0.2)], __import__("time").monotonic()
check("nor does the laser", len(las.dots()) == 1, las.dots())
wall = [{"name": "a wall", "x": 0.0, "y": -(whole - 0.1) - 0.3, "w": 3.0, "l": 0.6, "h": 1.0}]
check("he would hit a wall with it", not planner.Space(sm2.shape(), wall, (9, 9, 0)).fits(0, 0, 0))
sm2.request({"action": "attach", "on": True})
narrow = [{"name": "a", "x": s * 1.0, "y": 0.0, "w": 0.6, "l": 8.0, "h": 1.0} for s in (-1, 1)]
turns = lambda: planner.Space(sm2.shape(), narrow, (9, 9, 0)).turns(0, 0, 0, math.pi)
check("too narrow to turn around with it", not turns())
check("taken off", "41 inches" in m.chat("I took off your tow post") and not sm2.tow and "Nothing" in m.chat("what is attached to you?"), m.chat("what is attached to you?"))
check("now he can turn there, and the wall is free", turns() and planner.Space(sm2.shape(), wall, (9, 9, 0)).fits(0, 0, 0))
check("remembered after a restart", not simulator.Simulator().tow)
sm2.request({"action": "set", "values": {"width": 24}})
check("a new measurement keeps that", not simulator.Simulator().tow)
check("put on again", "is on" in m.chat("the tow bar is back on") and simulator.Simulator().tow and sm2.request()["size"]["back"] > 1.0 * whole - 0.01)
# the TX1 moved from the tow post to its own mount
import json
with open(sm.PATH, "w") as f:
    json.dump({"set": {"width": 24, "back_camera": 31, "back_off": 28, "back_tilt": 9, "back_fov": 71, "camera": 44}, "tow": True}, f)
sm3 = sm.Simulator()
check("from before that: the post is off, the back camera is at the new place, the rest is kept", not sm3.tow and sm3.size("back_camera") == 25 * INCH
      and sm3.size("back_off") == 12 * INCH and sm3.size("back_tilt") == 0 and sm3._set == {"width": 24, "back_fov": 71, "camera": 44}, sm3._set)
sm3.attach(True)
sm3.request({"action": "set", "values": {"back_off": 14}})
sm4 = sm.Simulator()
check("only once", sm4.tow and sm4._set["back_off"] == 14)

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
