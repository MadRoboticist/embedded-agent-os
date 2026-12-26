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
r = run(3, {"action": "say", "text": "drive forward for 2 seconds"})
want = 5.9 * sm.FOOT * 5 / 14 * 2
check("forward moves him the right distance", near(r["y"] - a["y"], want, 0.05) and near(r["x"], a["x"], 1e-6) and not r["busy"], (r["y"] - a["y"], want))
check("and he says how far", "feet forward" in r["note"], r["note"])
r = run(2, {"action": "say", "text": "turn right for 1 second at 50%"})
check("right is clockwise, at the named speed", near(math.degrees(r["heading"]), 45, 1.5), math.degrees(r["heading"]))
r = run(2, {"action": "say", "text": "turn left at 50%, then wave your left arm"})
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
check("speed 0 is explained", "won't turn" in s.request({"action": "say", "text": "drive forward"})["note"])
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
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
