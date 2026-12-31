#!/usr/bin/env python3
""""Follow me" from the chat message to the photos and the card on the page: the real server with made-up cameras and people.
Run: python3 jetson-native/test_follow_chat.py     With "stay PORT" it goes on, to look at the page."""
import json
import math
import os
import sys
import tempfile
import threading
import time
import types
import urllib.error
import urllib.request

os.environ.update(AGENT_WEIGHTS_ROOT=tempfile.mkdtemp(), AGENT_TEST_NO_EXIT="1")
import cv2
import numpy as np

import agent_server as S
import conversation_store
import depth
import local_agent
import people_track
import simulator
import trt_detector

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


W, H = 640, 360
SITS = {"camera": 0.75, "tilt": -4.0, "fov": 69.0, "ahead": 0.3, "side": 0.05, "yaw": 0.0, "lean": 0.0, "bend": 0.0, "back": False}
LENS = S.stitch.Lens(SITS, W, H)
PEOPLE = [((40, 40, 190), (110, 75, 50), -0.7, 2.4), ((170, 70, 30), (35, 32, 30), 0.7, 3.0)]        # chest, legs, right, forward
SHOWN, FRAME = [PEOPLE[:1]], [0]


def picture():
    img, found = np.full((H, W, 3), (150, 155, 160), np.uint8), []
    cv2.rectangle(img, (0, 250), (W, H), (95, 110, 125), -1)
    for top, low, x, y in sorted(SHOWN[0], key=lambda p: -p[3]):
        at = lambda dx, z: tuple(int(v) for v in LENS.pixels(np.array([[x + dx, y, z]]))[0][0])
        for a, b, wide, c in ((0.0, 0.08, 0.15, (30, 30, 30)), (0.08, 0.9, 0.17, low), (0.9, 1.45, 0.23, top), (1.45, 1.5, 0.06, (120, 160, 200))):
            cv2.rectangle(img, at(-wide, b), at(wide, a), c, -1)
        cv2.circle(img, at(0, 1.6), int(0.11 * LENS.f / y), (120, 160, 200), -1)
        (x0, y0), (x1, y1) = at(-0.23, 1.72), at(0.23, 0.0)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
        found.append({"label": "person", "conf": 0.9, "box": [100.0 * x0 / W, 100.0 * y0 / H, 100.0 * (x1 - x0) / W, 100.0 * (y1 - y0) / H]})
    return img, found


def raw_depth():
    """What the depth camera gives: millimetres to whoever stands there, or to a wall."""
    w, h, lens = 424, 240, depth.usual_lens(424, 240)
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    rays = np.stack([(u - lens[2]) / lens[0], (v - lens[3]) / lens[1], np.ones((h, w))], 2).dot(depth.axes(SITS))
    eye, out = np.array(depth.eye(SITS)), np.full((h, w), 9e9)
    for left, right, y in [(-9, 9, 5.5)] + [(p[2] - 0.2, p[2] + 0.2, p[3]) for p in SHOWN[0]]:
        k = (y - eye[1]) / np.maximum(rays[..., 1], 1e-6)
        q = rays * k[..., None] + eye
        hit = (q[..., 0] > left) & (q[..., 0] < right) & (q[..., 2] > 0) & (q[..., 2] < (3 if left < -5 else 1.72))
        out = np.where(hit & (k < out), k, out)
    return np.where(out < 60, out * 1000, 0).astype(np.uint16), lens, SITS, time.monotonic()


def frame():
    FRAME[0] = int(time.monotonic() * 10)
    return FRAME[0], picture()[0]


third = types.SimpleNamespace(frame=frame, jpeg=lambda *a, **k: cv2.imencode(".jpg", picture()[0])[1].tobytes(), state=lambda: {"camera": "up"}, set={"camera": "up", "points": "up"})
simulator.TWO_AHEAD = True


class Vision(object):
    def __init__(self):
        self.third, self.second = third, None

    def fresh_frame(self):
        return None

    def __bool__(self):
        return False                        # the rest of the server takes it that there is none


S.sensors.SENSORS = types.SimpleNamespace(face_place=lambda: (dict(SITS), None))
depth.DEPTH = types.SimpleNamespace(newest=raw_depth)
trt_detector.available = trt_detector.running = lambda: True
trt_detector.look_moving = lambda jpeg, timeout=5.0: (picture()[1], "")
trt_detector.too_old = lambda: False
trt_detector.detect_jpeg = lambda *a, **k: {"ok": True, "detections": []}
local_agent.handle_local_chat = lambda *a, **k: {"reply": "MODEL", "overlays": [], "index": "general", "source": "local"}
stay = len(sys.argv) > 1
S.VISION = Vision()
server = S.ThreadingHTTPServer(("127.0.0.1", int(sys.argv[2]) if stay else 0), S.Handler)
BASE = "http://127.0.0.1:%d" % server.server_port
threading.Thread(target=server.serve_forever, daemon=True).start()
people_track.start(S._follow_see, S._follow_ask, S._follow_told, S._follow_tell, S._follow_known)


def post(path, data, kind="application/json"):
    return json.loads(urllib.request.urlopen(urllib.request.Request(BASE + path, json.dumps(data).encode(), {"Content-Type": kind}), timeout=20).read().decode())


def get(path):
    try:
        return urllib.request.urlopen(BASE + path, timeout=20).read()
    except urllib.error.HTTPError as e:
        return e.code


def until(what, seconds=12):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        got = what()
        if got:
            return got
        time.sleep(0.1)
    return None


messages = lambda: (conversation_store.resolve(None) or conversation_store.ensure_active())["messages"]
question = lambda: next((m for m in reversed(messages()) if m.get("follow") and not m["follow"].get("done")), None)
state = lambda: json.loads(get("/api/follow").decode())

check("nothing runs before anybody asks", state()["on"] is False and get("/api/follow/picture") == 404)
r = post("/api/chat", {"message": "follow me"})
check("\"follow me\" in the chat", "in front of me" in r["reply"] and r["source"] == "who he follows", r)
q = until(question)
check("he asks in the chat with a photo", q and q["follow"]["n"] == 1 and "Is this you" in q["content"], messages()[-1])
img = get("/api/follow/picture?q=%s&n=0" % q["follow"]["id"])
check("the photo comes from him", isinstance(img, bytes) and cv2.imdecode(np.frombuffer(img, np.uint8), 1) is not None)
check("there is no second one, and nonsense finds nothing", get("/api/follow/picture?q=%s&n=1" % q["follow"]["id"]) == 404 and get("/api/follow/picture?q=x&n=-1") == 404)
r = post("/api/chat", {"message": "yes"})
far = (math.hypot(0.7, 2.4) - simulator.shape()[0]) / 0.3048
s = until(lambda: state()["seen"] and state())
check("yes: the page shows how far, by the depth camera", s and abs(s["feet"] - far) < 0.4 and s["by"] == "depth camera" and s["sure"] > 90, (s, far))
check("the question in the chat shows that it is answered", any((m.get("follow") or {}).get("done") == "This one." and m["follow"]["pick"] == 0 for m in messages()))
check("the status tells the page to show it", json.loads(get("/api/status").decode())["following"] is True)
S.motion_priority.use_over()
check("training waits while he follows, by the one pause for all use", until(S.motion_priority.in_use, 3))
check("the picture with the box", isinstance(get("/api/follow/picture"), bytes))
r = post("/api/chat", {"message": "who are you following?"})
check("he tells it", "%d feet" % round(far) in r["reply"], r["reply"])
check("none of it becomes a lesson", all(m.get("no_training") for m in messages() if m["role"] == "user"), [(m["content"], m.get("no_training")) for m in messages() if m["role"] == "user"])
r = post("/api/chat", {"message": "stop following me"})
check("\"stop following me\"", "don't follow you" in r["reply"] and not state()["on"], r["reply"])

SHOWN[0] = PEOPLE
post("/api/chat", {"message": "Twisty, follow me please"})
q = until(question)
check("two people: a photo of each", q and q["follow"]["n"] == 2, q)
check("another web site can't answer for you", post("/api/follow", {"action": "pick", "question": q["follow"]["id"], "n": 1}, "text/plain")["ok"] is False and not state()["seen"])
check("nor is nonsense taken", post("/api/follow", {"action": "pick", "question": q["follow"]["id"], "n": "1"})["ok"] is False and post("/api/follow", {"action": "pick", "question": q["follow"]["id"], "n": 7})["feet"] is None)
if stay:
    print("up at", BASE)
    time.sleep(300)
s = post("/api/follow", {"action": "pick", "question": q["follow"]["id"], "n": 1})
check("a tap on the second photo", s["ok"] and abs(s["feet"] - (math.hypot(0.7, 3.0) - simulator.shape()[0]) / 0.3048) < 0.5, s)
check("he says so in the chat", "on the right" in messages()[-1]["content"], messages()[-1]["content"])
r = post("/api/chat", {"message": "stop"})
check("\"stop\" ends it too", not state()["on"], r["reply"])
r = post("/api/chat", {"message": "yes"})
check("after that a \"yes\" is an ordinary message", r.get("source") != "who he follows", r)
people_track.stop()
print("\n%d passed, %d failed" % (results.count(True), results.count(False)))
sys.stdout.flush()
os._exit(0 if all(results) else 1)
