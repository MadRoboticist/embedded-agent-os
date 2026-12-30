#!/usr/bin/env python3
"""Tests for sensors.py: where his cameras and sensors sit, and that a camera beside his middle is reckoned with. No robot, no cameras."""
import math
import os
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import lidar
import sensors
import simulator
import stitch
import vision_detector as vd

failed = done = 0


def check(name, ok, info=""):
    global failed, done
    done += 1
    if not ok:
        failed += 1
        print("FAIL %s %s" % (name, info))


CAMS = [{"id": "csi", "name": "Built-in camera"}, {"id": "usb:a", "name": "Cam A"}, {"id": "usb:a#2", "name": "Cam A 2"}]


class Main(object):
    running, camera_ok, camera_error, csi_seen, camera_source = True, True, "", True, "usb:a"

    def __init__(self):
        self.choice, self.second, self.third = "usb:a", None, None

    def cameras(self):
        return {"cameras": CAMS, "camera": self.choice}

    def fresh_frame(self):
        return (1, None)

    def choose(self, cam):
        self.choice = cam
        return {"ok": True}


v = Main()
v.second, v.third = vd.SecondCamera(v), vd.ThirdCamera(v)
vd.usb_cameras = lambda: [dict(c, device=i) for i, c in enumerate(CAMS) if c["id"] != "csi"]
lidar.SCANNER = lidar.Lidar(make=lambda p: None, find=lambda: None) if hasattr(lidar, "Lidar") else [c for c in vars(lidar).values() if isinstance(c, type) and hasattr(c, "dots")][0](make=lambda p: None, find=lambda: None)
moved = []
S = sensors.Sensors(lambda: v, moved.append, lambda: 12)
get = lambda st, i: [s for s in st["sensors"] if s["id"] == i][0]

st = S.request()
check("two cameras to begin with", [s["id"] for s in st["sensors"] if s["on"]] == ["front", "back"] and st["photos"] == 12, st["sensors"])
check("the back one is where the photos show it", get(st, "back")["values"]["ahead"] == -12 and get(st, "back")["values"]["height"] == 25, get(st, "back"))
check("no third camera is opened by itself", v.third._wanted() is None)
check("the back one takes the built-in", v.second._wanted() == "csi")
check("asking changes nothing", not moved and not os.path.exists(simulator.PATH))

st = S.request({"action": "add", "id": "up"})
check("a camera must be named", not st["ok"] and "Which" in st["error"])
st = S.request({"action": "add", "id": "up", "camera": "usb:a#2"})
check("the face camera is added", st["ok"] and get(st, "up")["on"] and v.third._wanted() == "usb:a#2" and not moved, st)
check("the back one never takes it", v.second._wanted() == "csi" and v.second._others() == ["usb:a#2"])
CAMS.pop(0)
v.csi_seen, vd.has_csi = False, lambda: False
check("not even when its own is gone", v.second._wanted() is None, v.second._wanted())
CAMS.insert(0, {"id": "csi", "name": "Built-in camera"})
v.csi_seen = True

st = S.request({"action": "camera", "id": "up", "camera": "usb:a"})
check("two that were mixed up change places", st["ok"] and v.choice == "usb:a#2" and v.third.set["camera"] == "usb:a" and moved == ["front"], (v.choice, v.third.set, moved, st.get("error")))
S.request({"action": "camera", "id": "front", "camera": "usb:a"})
check("and back", v.choice == "usb:a" and v.third.set["camera"] == "usb:a#2" and get(S.state(), "up")["on"])
check("one that isn't there is refused", not S.request({"action": "camera", "id": "back", "camera": "usb:9"})["ok"])

del moved[:]
st = S.request({"action": "place", "id": "back", "values": {"ahead": -14, "right": 2, "tilt": 10}})
m = simulator.mount(True)
check("the back camera is moved", st["ok"] and moved == ["back"] and abs(m["ahead"] - 14 * 0.0254) < 1e-6 and abs(m["side"] + 2 * 0.0254) < 1e-6 and m["tilt"] == 10, (st.get("error"), m))
check("the same again is no move", S.request({"action": "place", "id": "back", "values": {"ahead": -14}})["ok"] and moved == ["back"])
st = S.request({"action": "place", "id": "front", "values": {"ahead": 4, "right": -3, "height": 44, "tilt": 25}})
m = simulator.mount()
check("the front camera is moved", st["ok"] and moved[-1] == "front" and [round(m[k], 4) for k in ("ahead", "side", "camera", "tilt")] == [0.1016, -0.0762, 1.1176, 25], m)
for bad in ({"height": 500}, {"height": "x"}, {"height": float("nan")}, {"wheel": 3}, {"tilt": None}):
    check("refused %s" % bad, not S.request({"action": "place", "id": "front", "values": bad})["ok"])
n = len(moved)
st = S.request({"action": "place", "id": "up", "values": {"height": 50, "tilt": -20, "right": 1.5}})
check("the face camera is moved, which the map doesn't mind", st["ok"] and get(st, "up")["values"]["tilt"] == -20 and len(moved) == n)
S.request({"action": "add", "id": "voice"})
S.request({"action": "place", "id": "voice", "values": {"height": 33}})
st = S.request({"action": "add", "id": "lidar"})
check("the scanner is turned on", st["ok"] and lidar.SCANNER.set["on"])
S.request({"action": "place", "id": "lidar", "values": {"right": 5, "ahead": -10, "height": 12, "yaw": 170}})
check("and placed", lidar.SCANNER.set["right"] == 5 * 0.0254 and lidar.SCANNER.set["ahead"] == -10 * 0.0254 and lidar.SCANNER.set["turn"] == 170, lidar.SCANNER.set)
import time
lidar.SCANNER.set["turn"], lidar.SCANNER._turn, lidar.SCANNER._at = 0.0, [(0.0, 3.0)], time.monotonic()
check("what it measures is reckoned from there", np.allclose(lidar.SCANNER.dots(), [(0.127, 3 - 0.254)]), lidar.SCANNER.dots())
check("the front one stays", not S.request({"action": "remove", "id": "front"})["ok"])
check("nonsense", not S.request({"action": "x", "id": "up"})["ok"] and not S.request({"action": "place", "id": "nose"})["ok"] and not S.request({"action": "place", "id": "up", "values": 5}).get("error"))
S2 = sensors.Sensors(lambda: v, moved.append)
check("kept over a restart", get(S2.state(), "up")["values"]["height"] == 50 and get(S2.state(), "voice")["on"] and get(S2.state(), "voice")["values"]["height"] == 33 and vd.ThirdCamera(v).set["camera"] == "usb:a#2")
st = S.request({"action": "remove", "id": "up"})
check("taken off", st["ok"] and not get(st, "up")["on"] and v.third._wanted() is None and get(st, "up")["values"]["height"] == 50)
with open(sensors.PATH, "w") as f:
    f.write('{"up": {"height": "x", "tilt": 900}, "voice": 3}')
check("a damaged file does no harm", sensors.Sensors().own["up"]["height"] in (47.0, 50.0))

# ---- a camera beside his middle, against a camera that is reckoned in another way
mount = {"camera": 1.1, "ahead": 0.1, "side": 0.12, "tilt": 20.0, "fov": 62.0, "yaw": 9.0, "lean": 4.0, "bend": 0.0}
lens = stitch.Lens(mount, 512, 384)


def seen(q, pose):
    """Pixels of places on the map for a camera on him when he stands at pose; matrices instead of formulas."""
    h, y, t, l = pose[2], math.radians(9), math.radians(20), math.radians(4)
    z = lambda a: np.array([[math.cos(a), math.sin(a), 0], [-math.sin(a), math.cos(a), 0], [0, 0, 1.0]])       # clockwise from above
    eye = np.array([pose[0], pose[1], 0]) + z(h).dot([0.12, 0.1, 1.1])
    r = z(h + y)
    right, ahead, up = r.dot([1, 0, 0]), r.dot([0, math.cos(t), -math.sin(t)]), r.dot([0, math.sin(t), math.cos(t)])
    d = q - eye
    a, b, c = d.dot(right), -d.dot(up), d.dot(ahead)
    a, b = a / c, b / c
    f = 256 / math.tan(math.radians(31))
    return np.stack([(a * math.cos(l) + b * math.sin(l)) * f + 256, (-a * math.sin(l) + b * math.cos(l)) * f + 192], 1)


rs = np.random.RandomState(3)
q = np.stack([rs.uniform(-1.5, 1.5, 60), rs.uniform(2.5, 5, 60), rs.uniform(0, 1.6, 60)], 1)
px, ok = lens.pixels(q)
check("pixels", ok.all() and np.abs(px - seen(q, (0, 0, 0))).max() < 1e-6, np.abs(px - seen(q, (0, 0, 0))).max())
floor = q * (1, 1, 0)
check("floor", np.nanmax(np.abs(lens.floor(lens.pixels(floor)[0]) - floor)) < 1e-6)
pose = (0.3, -0.2, 0.25)
got = stitch.Stitch(mount=lambda b: mount, folder=tempfile.mkdtemp())._three(q, seen(q, pose).astype(np.float32).astype(float), stitch.Lens(dict(mount, lean=0.0), 512, 384))
lens0 = stitch.Lens(dict(mount, lean=0.0), 512, 384)
flat = stitch.Stitch(mount=lambda b: dict(mount, lean=0.0), folder=tempfile.mkdtemp())
at = np.stack([(q[:, 0] - pose[0]) * math.cos(pose[2]) - (q[:, 1] - pose[1]) * math.sin(pose[2]), (q[:, 0] - pose[0]) * math.sin(pose[2]) + (q[:, 1] - pose[1]) * math.cos(pose[2]), q[:, 2]], 1)
got = flat._three(q, lens0.pixels(at)[0], lens0)
check("where he stands, from what he sees", got and np.abs(np.subtract(got[0], pose)).max() < 0.02, got)
check("where the camera is then", np.allclose(lens.eye(pose)[:2], np.array(pose[:2]) + [0.12 * math.cos(0.25) + 0.1 * math.sin(0.25), 0.1 * math.cos(0.25) - 0.12 * math.sin(0.25)]))
import rebuild
e = lens.eye(pose)
check("and back", np.allclose(rebuild._axle(e[0], e[1], pose[2], mount), pose[:2]))
sets = []
for turn in (0.12, -0.2, 0.3, 0.17):
    p = np.stack([rs.uniform(-2, 2, 200), rs.uniform(2, 5, 200), rs.uniform(0, 2, 200)], 1)
    a, oa = lens0.pixels(p)
    c, s = math.cos(turn), math.sin(turn)
    b, ob = lens0.pixels(np.stack([p[:, 0] * c - p[:, 1] * s, p[:, 0] * s + p[:, 1] * c, p[:, 2]], 1))
    k = oa & ob & (a > 0).all(1) & (a < (512, 384)).all(1) & (b > 0).all(1) & (b < (512, 384)).all(1)
    sets.append((a[k], b[k], turn))
got = stitch.Stitch._tilt_from(sets, dict(mount, lean=0.0), 512, 384, known=True)
check("its tilt, from turning", got and abs(got[0] - 20) < 0.3 and got[1] < 0.1, got)

import eyes
if eyes.cv2 is not None:
    m = eyes.Moves(lambda: dict(mount, lean=0.0, yaw=0.0))
    m._prepare(512, 384)
    l2 = stitch.Lens(dict(mount, lean=0.0, yaw=0.0), 512, 384)
    f = np.stack([rs.uniform(-1, 1, 80), rs.uniform(1.2, 3, 80), np.zeros(80)], 1)
    a = l2.pixels(f)[0]
    way, turn = 0.05, 0.08
    x, y = way * math.sin(turn / 2) / (turn / 2) * math.sin(turn / 2), way * math.sin(turn / 2) / (turn / 2) * math.cos(turn / 2)
    c, s = math.cos(turn), math.sin(turn)
    d = f - (x, y, 0)
    b = l2.pixels(np.stack([d[:, 0] * c - d[:, 1] * s, d[:, 0] * s + d[:, 1] * c, d[:, 2]], 1))[0]
    got = m._solve(a, b, (0.0, 0.0))
    check("his moves, seen from beside his middle", got and abs(got[0] - way) < 0.004 and abs(got[1] - turn) < 0.003, got and got[:2])

# ---- lenses that are known
name = {"id": "usb:046d:0825:ABC123", "name": "UVC Camera (046d:0825)"}
check("a Logitech C270 is known by its USB number", sensors.lens(name["id"])[0] == 42.8 and sensors.lens("usb:046d:0825#2")[0] == 42.8 and sensors.lens("usb:046d:0826") is None and sensors.lens(None) is None)
check("so is the one on the TX1's board", sensors.lens("csi")[0] == round(2 * math.degrees(math.atan(2592 * 0.0014 / 2 / 2.67)), 1) and "NVIDIA" in sensors.lens("csi")[1], sensors.lens("csi"))
simulator._get()._set.pop("fov", None)
CAMS.append(name)
keep_, v.choice = v.choice, name["id"]
S.lenses()
check("so he goes by that", simulator.mount()["fov"] == 42.8 and get(S.request(), "front")["lens"]["fov"] == 42.8, simulator.LENS)
simulator.request({"action": "set", "values": {"fov": 47}})
check("what was typed or measured comes first", simulator.mount()["fov"] == 47)
simulator._get()._set.pop("fov", None)
v.choice = keep_
S.lenses()
check("another camera: as before", simulator.mount()["fov"] == 60, simulator.LENS)
sensors.depth.DEPTH = type("D", (), {"color": {"usb:b": (1.4, 0.75)}, "id": None})()
check("a RealSense says it itself", abs(sensors.lens("usb:b")[0] - 70.0) < 0.1 and "itself" in sensors.lens("usb:b")[1], sensors.lens("usb:b"))
sensors.depth.DEPTH = None

print("%d checks, %d failed" % (done, failed))
sys.exit(1 if failed else 0)
