#!/usr/bin/env python3
"""Keeping several maps, handing them over as a file, and knowing which place it is. The rooms are drawn, see test_stitch.py."""
import io
import json
import math
import os
import sys
import tempfile
import time
import zipfile

import test_eyes as room
import numpy as np
import awareness
import maps
import simulator
import stitch
import test_stitch as t

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


t.furnish()
OUT = t.LAP[:33]
now = [1000.0]
at = [(0.0, 0.0, 0.0)]


def look_from(m, pose, times=1):
    """He stands there and looks."""
    at[0] = pose
    for _ in range(times):
        now[0] += 5
        m.tick()
        m.stitch_now()


m = awareness.Awareness(clock=lambda: now[0], shots=lambda: [(t.seen(*at[0]), (0.0, 0.0, 0.0), None, False)])
m.tick()
first = m.m["map"]
check("he begins with a map", maps.good_id(first) and m._stitch_state()["maps"][0]["id"] == first)
pose = (0.0, 0.0, 0.0)
look_from(m, pose)
for way, turn in OUT:                       # he is moved by hand, and told by how much
    pose = stitch.add(pose, (way * math.sin(turn / 2), way * math.cos(turn / 2), turn))
    m.m["pose"].update(x=pose[0], y=pose[1], h=pose[2], err=0.1, herr=0.05)
    look_from(m, pose)
check("it fills with views", len(m.stitch.views) >= 8 and m.state()["stitch"]["floor"], len(m.stitch.views))
p = m.m["pose"]
p.update(x=p["x"] + 0.12, y=p["y"] - 0.1, h=p["h"] + 0.06, err=0.25, herr=0.1)
look_from(m, pose, 3)
check("a wrong idea of his place is put right", math.hypot(p["x"] - pose[0], p["y"] - pose[1]) < 0.05 and abs(stitch.turned(p["h"] - pose[2])) < 0.03 and p["err"] < 0.1, (p, pose))
m.correct({"action": "add", "name": "Red couch", "x": 1.0, "y": 2.0})
m.correct({"action": "add", "name": "door", "x": -1.0, "y": 3.0})
m.map_action({"do": "name", "name": "  The  living room "})
check("named", maps.info(first)["name"] == "The living room")

# He starts over while a photo is still being worked on: that belongs to the map before, and its place, too
real = m.stitch.look


def slow(*a, **k):
    got = real(*a, **k)
    if m.m["map"] == first:
        m.map_action({"do": "new"})
    return got


for what, where_ in (("from a place without a photo", (1.5, -1.0, 2.0)), ("from where he has been", pose)):
    m.m["pose"].update(x=where_[0], y=where_[1], h=where_[2], err=0.05, herr=0.03)
    m.stitch.look = slow
    m._looked_at = -99.0
    at[0] = where_
    now[0] += 5
    m.tick()
    m.stitch_now()
    m.stitch.look = real
    p = m.m["pose"]
    check("started over during a photo " + what + ": nothing of the old map comes along", m.m["map"] != first and not m.stitch.views and math.hypot(p["x"], p["y"]) < 1e-6 and abs(p["h"]) < 1e-6, (len(m.stitch.views), dict(p)))
    look_from(m, where_)
    check("and the next photo begins it where he stands", len(m.stitch.views) == 1 and math.hypot(*m.stitch.views[0].pose[:2]) < 0.05, [v.pose for v in m.stitch.views])
    new = m.m["map"]
    m.map_action({"do": "open", "id": first})
    m.map_action({"do": "remove", "ids": [new]})
    m.m["lost"] = False
m.m["pose"].update(x=pose[0], y=pose[1], h=pose[2], err=0.05, herr=0.03)
look_from(m, pose)

# the file
blob = maps.pack(m.stitch, m.m["things"], m.m["walls"], {"id": first, "name": "The living room", "made": 1, "changed": 2, "by": "twisty"})
z = zipfile.ZipFile(io.BytesIO(blob))
photos = [v.jpeg for v in m.stitch.views]
check("small", len(blob) < 45000 * len(m.stitch.views), "%d kB, %d views" % (len(blob) / 1024, len(m.stitch.views)))
check("no photo leaves him", all(ph not in z.read(n) for n in z.namelist() for ph in photos) and all(os.path.splitext(n)[1] in (".npz", ".json") or n == "floor.jpg" for n in z.namelist()))
head, views, links, things, walls = maps.unpack(blob)
check("read again", len(views) == len(m.stitch.views) and len(links) == len(m.stitch.links) and sorted(o["name"] for o in things) == ["door", "red couch"])


def broken(change):
    data = json.loads(z.read("map.json").decode())
    data = change(data) or data
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as o:
        for n in z.namelist():
            o.writestr(n, json.dumps(data) if n == "map.json" else z.read(n))
    try:
        maps.unpack(out.getvalue())
        return False
    except ValueError as e:
        return str(e)


check("bad files are refused", all([broken(lambda d: d.update(format="x")), broken(lambda d: d.update(version=2)), broken(lambda d: d.update(id="../../etc")),
                                    broken(lambda d: d["views"][0].update(pose=[1, 2])), broken(lambda d: d["views"][0].update(id="../x")), broken(lambda d: d["things"][0].update(x=float("nan")))]))
try:
    maps.unpack(b"nonsense")
    check("nonsense is refused", False)
except ValueError as e:
    check("nonsense is refused", True, e)

# another robot, which sits lower and sees wider, knows the place from the file, and adds to it
low = dict(simulator.mount(), camera=0.8, tilt=8, fov=70)
folder = tempfile.mkdtemp()
other = stitch.Stitch(lambda back=False: low, folder)
other.join(views, links)
real = room.picture
room.picture = lambda x, y, h, **k: real(x, y, h, **dict(k, mount=low))
q = (0.12, 0.35, 0.08)
v = other.look(t.seen(*q), False)
got = other.find(v)
check("a robot with another camera finds itself on it", got and math.hypot(got[0][0] - q[0], got[0][1] - q[1]) < 0.12 and abs(stitch.turned(got[0][2] - q[2])) < 0.06, got)
place, truth = got[0] if got else q, q
n0 = len(other.views)
for way, turn in [(0, -0.15)] * 8 + [(-0.1, 0)] * 3 + [(0, -0.15)] * 4:
    step = (way * math.sin(turn / 2), way * math.cos(turn / 2), turn)
    truth, place = stitch.add(truth, step), stitch.add(place, step)
    if not other.near_views(place):
        img = t.seen(*truth)
        place = other.keep(other.look(img, False), place, img)
room.picture = real
theirs = maps.pack(other, [dict(o, x=o["x"] + 0.1) for o in things] + [dict(things[0], name="lamp", x=-1.5, y=0.5, told=[])], [], {"id": first, "name": "The living room", "made": 1, "changed": 3, "by": "rover"})
check("it adds to the map", len(other.views) > n0, len(other.views) - n0)

# meanwhile he went on, too: both copies become one
mine = len(m.stitch.views)
for way, turn in t.LAP[33:45]:
    pose = stitch.add(pose, (way * math.sin(turn / 2), way * math.cos(turn / 2), turn))
    m.m["pose"].update(x=pose[0], y=pose[1], h=pose[2], err=0.1, herr=0.05)
    look_from(m, pose)
went = len(m.stitch.views)
new = m.merge(theirs)
check("both copies become one", went > mine and new == len(other.views) - n0 and len(m.stitch.views) == went + new, (mine, went, new))
names = sorted(o["name"] for o in m.m["things"])
check("things are not doubled, new ones are there", names == ["door", "lamp", "red couch"] and next(o for o in m.m["things"] if o["name"] == "red couch")["x"] == 1.0, names)
check("a second time adds nothing", m.merge(theirs) == 0 and len(m.m["things"]) == 3)

# a second place, then back in the first one
m.map_action({"do": "new", "name": ""})
second = m.m["map"]
check("a new map is empty, the other one rests", not m.m["things"] and not m.stitch.views and second != first and len(maps.every()) == 2)
check("the one in use can't be deleted", m.map_action({"do": "remove", "id": second}) and maps.info(second))
home = room.WALL, room.FLOOR, room.BOX
room.WALL, room.FLOOR, room.BOX = room.WALL[:, ::-1].copy(), room.FLOOR[::-1].copy(), room.BOX[::-1].copy()
q = (0.0, 0.0, 0.0)
look_from(m, q)
for i in range(1, 6):
    q = (0.0, 0.0, i * 0.5)
    m.m["pose"].update(x=q[0], y=q[1], h=q[2], err=0.1, herr=0.05)
    look_from(m, q)
check("another place stays another map", m.m["map"] == second and len(m.stitch.views) >= 5)
m.map_action({"do": "name", "name": "Garage"})
room.WALL, room.FLOOR, room.BOX = home
m.map_action({"do": "new"})
q = (0.02, 0.05, 0.0)                       # he was carried into the living room, and doesn't know it
off = (3.0, -1.0, 1.1)                      # his count begins anywhere
for i in range(4):
    if m.like:
        break
    here = stitch.add(q, (0, 0, -0.5 * i))
    b = stitch.add(off, (0, 0, -0.5 * i))
    m.m["pose"].update(x=b[0], y=b[1], h=b[2], err=0.1, herr=0.05)
    look_from(m, here)
third = m.m["map"]
check("he recognizes the living room, but only asks", m.like and m.like["id"] == first and m.m["map"] == third and len(maps.every()) == 3 and m.state()["stitch"]["like"]["name"], m.like)
check("a map that he didn't mean can't be joined", m.map_action({"do": "join", "id": second}))
check("yes, says a person", m.map_action({"do": "join", "id": first}) is None)
look_from(m, here)
p = m.m["pose"]
check("he goes on with its map", m.m["map"] == first and not m.m["lost"] and math.hypot(p["x"] - here[0], p["y"] - here[1]) < 0.15 and abs(stitch.turned(p["h"] - here[2])) < 0.08, (m.note, p, here))
check("the couch is there", m.find_thing("couch") is not None and len(maps.every()) == 2)
m.map_action({"do": "open", "id": second})
check("opened by hand he looks for his place first", m.m["lost"] and m.m["map"] == second)
look_from(m, (0.0, 0.0, 0.5), 2)
check("and doesn't claim to know it", m.m["lost"])
m.map_action({"do": "open", "id": first})
look_from(m, (0.02, 0.05, 0.0), 2)
p = m.m["pose"]
check("found", not m.m["lost"] and math.hypot(p["x"] - 0.02, p["y"] - 0.05) < 0.1, p)

# the simulator can practice in any of them
simulator.practice_in(m.for_simulator, m.resting)
st = simulator.request({"action": "world", "to": "map", "id": first})
check("it lists the maps that rest", [o["id"] for o in st["maps"]] == [second], st["maps"])
check("the simulator opens the living room", st["world"] == "known" and st["which"] == first and any("couch" in o["name"] for o in st["things"]))
m.map_action({"do": "open", "id": second})
st = simulator.request({"action": "world", "to": "map", "id": first})
check("also while it rests", any("couch" in o["name"] for o in st["things"]))
extra = [maps.new("a"), maps.new("b")]
check("not the one in use, not even among others", m.map_action({"do": "remove", "ids": [extra[0], second]}) and maps.info(extra[0]))
check("several at once", m.map_action({"do": "remove", "ids": extra + ["nonsense", 5]}) is None and not maps.info(extra[0]) and not maps.info(extra[1]) and maps.info(first))
check("deleted", m.map_action({"do": "remove", "id": first}) is None and not maps.info(first) and m.map_action({"do": "open", "id": first}))
m.stop()
again = awareness.Awareness(clock=lambda: now[0])
check("after a restart he goes on where he was", again.m["map"] == second and len(again.stitch.views) == len(m.stitch.views))
with open(awareness.PATH, "w") as f:           # as the version before the maps left it
    json.dump({"pose": {"x": 1.0, "y": 2.0, "h": 0.5, "err": 0.2}, "things": m.m["things"][:0], "walls": [], "wrong": [], "ratios": [], "watch": True, "next": 7}, f)
old = awareness.Awareness(clock=lambda: now[0])
check("a map from the version before goes on", old.state()["x"] == 1.0 and old.state()["stitch"]["herr"] > 0 and maps.good_id(old.m["map"]) and old.m["next"] == 7)
# A file with the photos of a map, as "Save the photos of this map" writes it, becomes a map of its own
m = awareness.Awareness(clock=lambda: now[0], shots=lambda: [(t.seen(*at[0]), (0.0, 0.0, 0.0), None, False)])
m.map_action({"do": "new", "name": "Garage"})
pose = (0.0, 0.0, 0.0)
look_from(m, pose)
for way, turn in OUT[:12]:
    pose = stitch.add(pose, (0.0, way, turn))
    m.m["pose"].update(x=pose[0], y=pose[1], h=pose[2], err=0.05, herr=0.03)
    look_from(m, pose)
m.m["things"] = [dict(name="red cart", x=1.0, y=2.0, z=0.0, w=0.5, l=0.8, h=1.0, turn=0.1, err=0.2, sure=0.9, told=["name"], id=1, by="told", count=1, missed=0, seen=0)]
m.m["walls"] = [dict(x1=0.0, y1=4.0, x2=3.0, y2=4.0, id=2, count=1)]
blob = m.raw_file()
file_ = os.path.join(tempfile.mkdtemp(), "a.zip")


def as_file(b):
    with open(file_, "wb") as f:
        f.write(b)
    return file_


said = []
new = maps.from_photos(as_file(blob), say=lambda *a: said.append(a))
st = maps.load(new)
check("a map from a file with photos: all views where they were", len(st.views) == len(m.stitch.views) > 3 and all(np.allclose(a.pose, b.pose) and a.n == b.n and len(a.at) for a, b in zip(st.views, m.stitch.views)), len(st.views))
check("its links, things and walls, and its name", len(st.links) == len(m.stitch.links) and maps.beliefs(new)["things"][0]["name"] == "red cart" and len(maps.beliefs(new)["walls"]) == 1 and maps.info(new)["name"] == "Garage", maps.info(new))
check("he says how far he is", said[-1] == (len(st.views), len(st.views)), said[-1:])
check("the simulator can take that as its room", len(m.for_simulator(new)[0]) == 2, m.for_simulator(new))
before = len(maps.every())


def without(b, drop=None, **change):
    out = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(b)) as z, zipfile.ZipFile(out, "w") as w:
        for n in z.namelist():
            d = z.read(n)
            if n == "views.json":
                d = json.loads(d.decode())
                for k, f in change.items():
                    d[k] = f(d[k])
                d = json.dumps(d).encode()
            if not (drop and n.endswith(drop)):
                w.writestr(n, d)
    return out.getvalue()


nan = lambda v: [dict(v[0], pose=[float("nan"), 0, 0])] + v[1:]
for what, b in (("no zip at all", b"hello"), ("no photos", without(blob, ".jpg")), ("no list of them", without(blob, "views.json")), ("a place that is no number", without(blob, None, views=nan)),
                ("the same photo twice", without(blob, None, views=lambda v: v + v[:1])), ("a path as its number", without(blob, None, views=lambda v: [dict(v[0], n="../../x")])), ("an empty list", without(blob, None, views=lambda v: []))):
    try:
        maps.from_photos(as_file(b))
        why = ""
    except ValueError as e:
        why = str(e)
    check("refused: " + what, why and len(maps.every()) == before, why)
check("opened from the page", m.from_file(as_file(blob)) is None)
end = time.time() + 30
while not m.coming["done"] and time.time() < end:
    time.sleep(0.05)
check("then he uses it and looks for his place", m.coming["done"] and not m.coming["error"] and m.m["map"] == m.coming["id"] and m.m["lost"] and not os.path.exists(file_), m.coming)
# What somebody placed by eye is for the simulator only: it lay beside what he measured, and he could have taken his place from it
look = dict((k, 0.5) for k in ("x", "y", "z", "w", "l", "h", "turn"))
eye = {"name": "By eye", "things": [dict(look, name=n, x=k, err=0.4, sure=0.6, told=["name"]) for k, n in enumerate(("hopper", "tank", "bench", "bike"))], "walls": [{"x1": 0, "y1": 0, "x2": 3, "y2": 0}]}
blob3 = io.BytesIO()
with zipfile.ZipFile(io.BytesIO(blob)) as z, zipfile.ZipFile(blob3, "w") as w:
    for n in z.namelist():
        w.writestr(n, json.dumps(eye) if n == "things.json" else z.read(n))
i = maps.from_photos(as_file(blob3.getvalue()))
b = maps.beliefs(i)
check("placed by eye: not on his map", not b["things"] and not b["walls"] and maps.info(i)["views"], b)
out, _ = m.for_simulator(i)
check("but in the simulator", sorted(t["name"] for t in out) == ["the bench", "the bike", "the hopper", "the tank", "the wall"], out)
hand = maps.by_hand(i)
seen = dict(hand["things"][0], id=99, by="detector", told=[], name="chair", err=0.2)
b.update(things=hand["things"] + [seen], walls=hand["walls"] + [dict(hand["walls"][0], id=100)])        # as a version before had stored it, and what he measured since
maps._write(os.path.join(maps.folder(i), "by_hand.json"), {})
maps.beliefs(i, b)
check("opened", m.map_action({"do": "open", "id": i}) is None)
check("on his own drives what was placed by eye doesn't count", len(m.for_simulator()[0]) > len(m.for_simulator(None, False)[0]) == 2)
check("one that was read in before is put right when he opens it, and what he measured stays", [t["id"] for t in m.m["things"]] == [99] and [w["id"] for w in m.m["walls"]] == [100] and len(maps.by_hand(i)["things"]) == 4, (m.m["things"], m.m["walls"]))
m.m.update(things=hand["things"] + [seen], walls=hand["walls"])
m.m["things"][1].update(x=0.7, err=0.12)           # and one that was moved to where something was measured
m._changed = True
m._save(True)
n = awareness.Awareness(shots=lambda: [])
check("also when he starts with it", [t["id"] for t in n.m["things"]] == [99] and not n.m["walls"], (n.m["walls"], n.m["things"]))
# A smeared photo makes way for a clear one of the same
m = awareness.Awareness(clock=lambda: now[0], shots=lambda: [(t.seen(*at[0]), (0.0, 0.0, 0.0), None, False)])
m.map_action({"do": "new"})
pose = (0.0, 0.0, 0.0)
for way, turn in [(0.0, 0.0)] + OUT[:20]:
    pose = stitch.add(pose, (way * math.sin(turn / 2), way * math.cos(turn / 2), turn))
    m.m["pose"].update(x=pose[0], y=pose[1], h=pose[2], err=0.1, herr=0.05)
    look_from(m, pose)
st, p = m.stitch, m.m["pose"]
old = st.views[3]
clear, n = stitch.cv2.imdecode(np.frombuffer(old.jpeg, np.uint8), 1), len(st.views)
smear = stitch.cv2.blur(clear, (15, 1))
v = st.look(smear, old.back, cam=old.cam)
old.at, old.what, old.spot, old.sure = v.at, v.what, v.spot, v.sure
old.jpeg = stitch.cv2.imencode(".jpg", smear)[1].tobytes()
stood = old.pose
p.update(x=stood[0], y=stood[1], h=stood[2], err=0.05, herr=0.03)
look_from(m, stood, 3)
beside = [v for v in st.views if math.hypot(v.pose[0] - stood[0], v.pose[1] - stood[1]) < 0.1 and abs(stitch.turned(v.pose[2] - stood[2])) < 0.05]
check("a smeared photo makes way for a clear one", old not in st.views and len(beside) == 1 and len(st.views) == n, (old in st.views, len(beside), len(st.views), n))
look_from(m, stood, 3)
check("and that one stays", beside[0] in st.views and len(st.views) == n)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
