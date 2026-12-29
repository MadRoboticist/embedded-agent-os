#!/usr/bin/env python3
"""Naming everything on a map, with a made-up room and a made-up API that sees well but draws its boxes roughly. Run: python3 test_name_map.py"""
import math
import os
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import numpy as np

import awareness
import name_map
import simulator
import stitch
import virtual
import test_solid as ts
from test_solid import check, fails, passed, thing

virtual.KNOWN_AS.clear()
# lidar.SCANNER isn't there, so awareness takes this for how the scanner sits
awareness.lidar.DEFAULTS.update(ts.SITS)
stuff = [thing("red tool cart", -1.9, 2.4, 0.8, 0.5, 0.9, 0.2), thing("blue tool cart", -0.7, 2.7, 0.8, 0.5, 0.9), thing("cabinet", 2.6, 0.8, 0.6, 1.2, 1.5),
         thing("work bench", 0.9, -2.3, 1.4, 0.6, 0.85), thing("barrel", -2.7, -0.8, 0.5, 0.5, 0.8), thing("trash can", 1.3, 2.4, 0.4, 0.4, 0.7)]
room = ts.Room(stuff)
scene = virtual.Scene(room)
rnd = np.random.RandomState(4)
sent, lessons, views_of = [], [], {}
fail = [None]


def api(provider, system, text, jpegs, what="look"):
    if fail[0] is not None and len(sent) >= fail[0]:
        raise RuntimeError("HTTP 500")
    sent.append((what, text, len(jpegs)))
    rows = []
    for i, v in enumerate(asked[0][(len(sent) - 1 - asked[1]) * name_map.IN_ONE:][:name_map.IN_ONE]):
        his = stitch.add(v.pose, (0, 0, math.pi)) if v.back else v.pose
        for b in scene.see(simulator.mount(v.back), his):
            x, y, w, h = b["box"]
            x0, y0, x1, y1 = [float(np.clip(q + rnd.normal(0, 2), 0, 100)) for q in (x, y, x + w, y + h)]
            rows.append([i + 1, b["label"], x0, y0, x1, y1, 1, 0, 0, 90])
        rows.append([i + 1, "person", 10, 10, 30, 90, 1, 0, 0, 95])
    return {"things": rows, "walls": []}


m = awareness.Awareness(ask=api)
m.teach = lambda provider, jpeg, words: lessons.append(words)
st = m.stitch
last = None
for x, y in ((0.0, 0.0), (-1.0, 0.8), (1.0, -0.6)):
    for i in range(12):
        pose = (x, y, i * math.pi / 6)
        for back in (False, True):
            cam = stitch.add(pose, (0, 0, math.pi)) if back else pose
            v = st.look(scene.picture(simulator.mount(back), pose), back)
            s = ts.scan(room, pose)
            v.scan = s.seen_from((0.0, 0.0, math.pi)) if back else s
            v.n, v.pose = len(st.views) + 1, cam
            v.jpeg = stitch.cv2.imencode(".jpg", stitch.small(scene.picture(simulator.mount(back), pose)))[1].tobytes()
            with st.lock:
                st.views.append(v)
                if last is not None:                # so that they hang together
                    st.links.append((last.n, v.n, stitch.sub(last.pose, v.pose), np.diag([900.0, 900.0, 9000.0]), "landmarks"))
            last = v
m.m["lost"] = m.unsure = False


def wait():
    end = time.time() + 60
    while m.asking and time.time() < end:
        time.sleep(0.05)


todo = name_map.todo(st)
asked = [todo, 0]
state = m._names_state()
check("photos that show nearly the same are left out", 0 < len(todo) <= 72 and not any(name_map.close(a, b) for i, a in enumerate(todo) for b in todo[:i]), len(todo))
check("before it is pressed it says how many requests that takes", state == {"photos": len(todo), "requests": -(-len(todo) // 24)} and state["requests"] >= 2, state)
fail[0] = 1
check("pressed once", awareness.Awareness.name_all(m) is None and m.name_all() == "He is at it already.")
wait()
check("it fails in the middle: what was answered is kept, and he says so", len(sent) == 1 and len(name_map.kept(st)) == 24 and "failed" in m.note, m.note)
fail[0] = None
asked = [name_map.todo(st), len(sent)]
left = -(-len(asked[0]) // 24)
check("only the rest goes out the next time", m.name_all() is None)
wait()
check("and no more than that", len(sent) == 1 + left and all(s[0] == "names" and s[2] == 2 or s[2] == 1 for s in sent), (sent, m.note))
check("asked about everything: nothing is sent any more", "named already" in (m.name_all() or "") and len(sent) == 1 + left and m._names_state()["requests"] == 0)
names = [t["name"] for t in m.m["things"]]
print("     ", [(t["name"], round(t["x"], 1), round(t["y"], 1)) for t in m.m["things"]])
for t in stuff:
    mine = [q for q in m.m["things"] if q["name"] == t["name"]]
    d = min([99.0] + [math.hypot(q["x"] - t["x"], q["y"] - t["y"]) for q in mine])
    check("%s: once, and where it stands" % t["name"], len(mine) == 1 and d < 0.3, "%d, %.2f m off" % (len(mine), d))
check("nothing else, and nobody", set(names) == set(t["name"] for t in stuff), names)
check("he learns to know them by sight", sum(m.sight.knows(t["id"]) > 0 for t in m.m["things"]) >= 4)
check("and to describe such photos", len(lessons) >= 24 and any("red tool cart" in w for w in lessons) and not any("person" in w for w in lessons))
check("other models' way to answer", awareness._rows(name_map.tidy({"things": [{"photo": 2, "name": "door", "box": [1, 2, 30, 40], "sure": 80}]}), 3)[1][0][0]["name"] == "door")
try:
    awareness._rows(name_map.tidy("no"), 3)
    check("something else is refused", False)
except ValueError:
    check("something else is refused", True)
print("\n%d passed, %d failed" % (passed[0], len(fails)))
sys.exit(1 if fails else 0)
