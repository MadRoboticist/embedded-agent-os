#!/usr/bin/env python3
"""Two robots share maps through a stand-in for the tele-op app, or through a real one: ROBOLINK_URL=http://127.0.0.1:... (robots
"twisty" and "rover", password "correct horse", an empty catalog). The rooms are drawn, see test_stitch.py."""
import base64
import http.server
import json
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import uuid

HOME = tempfile.mkdtemp()
os.environ["HOME"] = HOME                   # the settings go there
import test_eyes as room
import cv2
import numpy as np
import agent_router
import api_use
import awareness
import map_share
import maps
import stitch
import test_stitch as t

good = bad = 0
CATALOG, ASKED, PW = {}, [], "correct horse"


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


class App(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def out(self, code, data):
        data = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        self.out(200, CATALOG[self.path[-32:]]["file"])

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        m, do = CATALOG.get(d.get("id")), d["action"]
        if d["password"] != PW:
            return self.out(401, {"error": "Unknown robot or wrong password."})
        if do == "list":
            return self.out(200, {"maps": [dict((k, v) for k, v in m.items() if k != "file") for m in CATALOG.values() if not m.get("gone")], "gone": [i for i, m in CATALOG.items() if m.get("gone")]})
        if do == "where":
            ASKED.append(d)
            hit = next((m for m in CATALOG.values() if m["name"] == "Den"), None)
            return self.out(200, {"map": dict((k, v) for k, v in hit.items() if k != "file") if hit else None, "sure": 0.8, "things": ["couch"]})
        if m and m.get("gone") and do == "put":
            return self.out(410, {"error": "deleted"})
        if do != "put" and (not m or m.get("gone")):
            return self.out(404, {"error": "That map is not in the catalog."})
        if do == "get":
            return self.out(200, {"rev": m["rev"], "url": "http://127.0.0.1:%d/%s" % (self.server.server_port, d["id"])})
        if do == "rename":
            m["name"] = d["name"]
        elif do == "joined":
            m["gone"] = True
        elif do == "put":
            if m and m["rev"] != d["base"]:
                return self.out(409, {"rev": m["rev"]})
            CATALOG[d["id"]] = {"id": d["id"], "name": m["name"] if m else d["name"], "rev": uuid.uuid4().hex, "file": base64.b64decode(d["file"]), "things": d["things"], "views": d["views"], "changed_ms": time.time() * 1000}
            return self.out(200, {"rev": CATALOG[d["id"]]["rev"]})
        self.out(200, {"ok": True})


URL = os.environ.get("ROBOLINK_URL")
if not URL:
    server = http.server.HTTPServer(("127.0.0.1", 0), App)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    URL = "http://127.0.0.1:%d" % server.server_port
t.furnish()
now = [1000.0]


class Robot(object):
    """Each has a disk of its own; only one of them is awake at a time."""

    def __init__(self, name):
        self.name, self.root, self.at = name, tempfile.mkdtemp(), (0.0, 0.0, 0.0)
        self.wake()
        self.m = awareness.Awareness(clock=lambda: now[0], shots=lambda: [(t.seen(*self.at), (0.0, 0.0, 0.0), None, False)])
        self.m.tick()
        self.share = map_share.Share(lambda: self.m)

    def wake(self):
        awareness.PATH = os.path.join(self.root, "map.json")
        maps.ROOT, map_share.ASKED = os.path.join(self.root, "maps"), os.path.join(self.root, "asked")
        maps._RESTING.clear()
        agent_router._atomic_write_secret(map_share._path(), json.dumps({"on": True, "app": URL, "robot_id": self.name, "password": PW}))
        return self

    def look(self, pose, said=None, times=1):
        self.at = pose
        x, y, h = said or pose
        self.m.m["pose"].update(x=x, y=y, h=h, err=0.1, herr=0.05)
        for _ in range(times):
            now[0] += 5
            self.m.tick()
            self.m.stitch_now()

    def sync(self, n=1):
        self.wake()
        for _ in range(n):
            self.share._sent_at = -1e9
            self.share.step()
        return self


def listing():
    return dict((m["id"], m) for m in twisty.wake().share._call("list")["maps"])


twisty = Robot("twisty")
pose = (0.0, 0.0, 0.0)
twisty.look(pose)
twisty.sync()
check("a map with one view isn't sent yet", not listing())
for way, turn in t.LAP[:26]:
    pose = stitch.add(pose, (way * math.sin(turn / 2), way * math.cos(turn / 2), turn))
    twisty.look(pose)
twisty.m.correct({"action": "add", "name": "couch", "x": 1.0, "y": 2.0})
twisty.sync()
den = twisty.m.m["map"]
check("the map is in the app", list(listing()) == [den] and listing()[den]["things"] == ["couch"], twisty.share.note)
rev = listing()[den]["rev"]
twisty.sync(2)
check("sent once, not over and over", listing()[den]["rev"] == rev)
twisty.m.map_action({"do": "name", "name": "Den"})
twisty.sync()
check("his name for it goes there", listing()[den]["name"] == "Den")

rover = Robot("rover")
rover.look((0.02, 0.05, 0.0), (3.0, -1.0, 1.1))
own = rover.m.m["map"]
check("another robot begins a map of its own", own != den and len(maps.every()) == 1)
rover.sync()
check("it fetches the one from the app", sorted(m["id"] for m in maps.every()) == sorted([own, den]) and maps.info(den)["name"] == "Den")
rover.look((0.02, 0.05, 0.0), (3.0, -1.0, 1.1))
check("it recognizes the place, and asks", rover.m.like and rover.m.like["id"] == den and rover.m.m["map"] == own)
rover.m.map_action({"do": "join", "id": den})
rover.look((0.02, 0.05, 0.0), (3.0, -1.0, 1.1))
rover.look((0.02, 0.05, 0.0), tuple(rover.m.m["pose"][k] for k in "xyh"))
p = rover.m.m["pose"]
check("yes: it goes on with that map", rover.m.m["map"] == den and math.hypot(p["x"] - 0.02, p["y"] - 0.05) < 0.12 and rover.m.find_thing("couch"), (rover.m.note, p))
before = len(rover.m.stitch.views)
at = (0.02, 0.05, 0.0)
for way, turn in [(0, -0.15)] * 12:
    at = stitch.add(at, (0, 0, turn))
    rover.look(at)
rover.m.correct({"action": "add", "name": "lamp", "x": -1.5, "y": 0.5})
added = len(rover.m.stitch.views) - before
# both go on at the same time: twisty is faster
twisty.wake()
twisty.m.correct({"action": "add", "name": "door", "x": 0.0, "y": 3.5})
twisty.sync()
rover.sync()
seen = listing()[den]
check("it adds to the map, and twisty's is still there", added > 0 and seen["things"] == ["couch", "door", "lamp"], (added, seen["things"]))
n = len(twisty.m.stitch.views)
twisty.sync()
check("twisty gets what the other one found", len(twisty.m.stitch.views) >= n + added and twisty.m.find_thing("lamp") is not None, twisty.share.note)
rev = listing()[den]["rev"]
for _ in range(3):
    rover.sync()
    twisty.sync()
check("then it is quiet", listing()[den]["rev"] == rev)

# ---- one frame for all robots, whatever his own is like
twisty.wake()
turn, st = (3.0, -2.0, 0.7), twisty.m.stitch
there = dict((n, stitch.add(turn, p)) for n, p in st.poses().items())
kept = maps.app_frame(den)
check("he remembers how the app has it", kept and set(kept) <= set(there))
maps._write(os.path.join(maps.folder(den), "app_frame.json"), {"views": [[n] + list(p) for n, p in there.items()]})
couch, pic = next(q for q in twisty.m.m["things"] if q["name"] == "couch"), st.picture()
blob = twisty.m.file(den)[0]
poses, box, jpeg = maps.frame_of(blob)
check("what he sends is turned into the app's frame", all(math.hypot(poses[n][0] - p[0], poses[n][1] - p[1]) < 0.002 for n, p in there.items()))
sent = next(q for q in maps.unpack(blob)[3] if q["name"] == "couch")
want = stitch.add(turn, (couch["x"], couch["y"], 0.0))
check("things, too, and his own stay", math.hypot(sent["x"] - want[0], sent["y"] - want[1]) < 0.002 and couch["x"] == next(q for q in twisty.m.m["things"] if q["name"] == "couch")["x"], (sent, want))


def color(picture, b, x, y):
    img = picture if isinstance(picture, np.ndarray) else cv2.imdecode(np.frombuffer(picture, np.uint8), cv2.IMREAD_COLOR)
    k, i = int((y - b["y"]) / b["l"] * img.shape[0]), int((x - b["x"]) / b["w"] * img.shape[1])
    return float(cv2.blur(img, (9, 9))[k, i].mean()) if 0 <= k < img.shape[0] and 0 <= i < img.shape[1] else None


apart, n = [], 0
for x in np.arange(-1.5, 1.6, 0.25):
    for y in np.arange(0.5, 3.0, 0.25):
        a, (u, v, _) = color(pic[1], pic[2], x, y), stitch.add(turn, (x, y, 0.0))
        b = color(jpeg, box, u, v)
        if a is not None and b is not None and a > 20:
            apart.append(abs(a - b))
check("the floor lies where the robots are", len(apart) > 20 and np.mean(apart) < 12, (len(apart), np.mean(apart) if apart else None))

# where am I
twisty.wake()
twisty.m.map_action({"do": "new"})
jpg = room.cv2.imencode(".jpg", t.seen(0.6, 2.2, -2.4))[1].tobytes()
n = len(ASKED)
try:
    api_use._HERE = __import__("re").compile("$^")       # the stand-in counts as an outside API
    twisty.share.where(jpg)
    why = ""
except map_share.Problem as e:
    why = str(e)
if "ROBOLINK_URL" not in os.environ:
    check("asked by a person the AI names the map, and only the landmarks open it", not why and twisty.share.state()["guess"]["name"] == "Den" and twisty.m.m["map"] != den, (why, twisty.share.guess))
    check("it is on the list of requests to an API", api_use.recent()[0]["what"].startswith("Where is he") and api_use.recent()[0]["pictures"] == 1 and len(ASKED) == n + 1)
    twisty.share.where(jpg)
    check("the same view is not asked about twice", len(ASKED) == n + 1 and twisty.share.guess["id"] == den)
    twisty.sync(3)
    check("sharing never asks the AI", len(ASKED) == n + 1)
    # gone from the app: the copy stays
    CATALOG[den]["gone"] = True
    twisty.sync(2)
    check("deleted in the app: he keeps it, and doesn't send it again", maps.info(den) and CATALOG[den].get("gone") and maps.info(den)["alone"])
s = twisty.share
check("the password is not on the page", PW not in json.dumps(s.state()) and s.state()["has_password"])
check("a new address needs the password again", s.act({"do": "set", "app": "https://other.example"}) and map_share.settings()["password"] == "" and not map_share.settings()["on"])
check("only https", s.act({"do": "set", "app": "http://other.example"}) and s.act({"do": "set", "app": "file:///etc"}))
check("off means off", s.act({"do": "where"}) == "Turn on sharing first.")
s.act({"do": "set", "app": URL, "password": "wrong password", "on": True})
try:
    s.step()
    check("a wrong password says so", False)
except map_share.Problem as e:
    check("a wrong password says so", "wrong password" in str(e), e)
shutil.rmtree(HOME, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
