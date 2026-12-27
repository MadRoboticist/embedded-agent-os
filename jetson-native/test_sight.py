#!/usr/bin/env python3
"""Knowing things again by sight. Run: python3 jetson-native/test_sight.py (needs OpenCV)"""
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="sight-")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIP needs OpenCV")
    sys.exit(0)
import awareness as aw
import sight

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


rng = np.random.RandomState(3)


def thing(seed, w, h):
    """Something with details of its own."""
    r = np.random.RandomState(seed)
    img = np.full((h, w), 120, np.uint8)
    for _ in range(70):
        a = (int(r.randint(0, w)), int(r.randint(0, h)))
        b = (a[0] + int(r.randint(8, 40)), a[1] + int(r.randint(8, 40)))
        cv2.rectangle(img, a, b, int(r.randint(0, 255)), -1 if r.rand() < 0.6 else 2)
    return img


def scene(*put, **more):
    """A 640 x 480 view of things: (picture, x, y, size)."""
    img = np.full((480, 640), more.get("wall", 170), np.float32)
    for pic, x, y, k in put:
        p = cv2.resize(pic, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
        h, w = p.shape
        x0, y0, x1, y1 = max(0, x), max(0, y), min(640, x + w), min(480, y + h)
        img[y0:y1, x0:x1] = p[y0 - y:y1 - y, x0 - x:x1 - x]
    img = img * more.get("light", 1.0) + rng.normal(0, 4, img.shape)
    return cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tobytes()


def box(x, y, w, h):
    return [x / 6.4, y / 4.8, (x + w) / 6.4, (y + h) / 4.8]


couch, shelf, other = thing(1, 220, 160), thing(2, 130, 200), thing(9, 220, 160)
s = sight.Sight()
first = sight.picture(scene((couch, 60, 200, 1), (shelf, 420, 100, 1)))
check("learned from one picture", s.learn(1, first, box(60, 200, 220, 160)) and s.learn(2, first, box(420, 100, 130, 200)))
check("a plain wall is not", not s.learn(3, first, box(300, 10, 100, 80)))
check("the same view is not kept twice", not s.learn(1, first, box(60, 200, 220, 160)) and s.knows(1) == 1)
t = time.time()
got = dict((i, (n, b)) for i, n, b in s.find(sight.picture(scene((shelf, 80, 120, 0.8), (couch, 330, 220, 0.8), light=0.75))))
check("both known again elsewhere, smaller and darker", set(got) == {1, 2}, got)
near = lambda a, b, by: all(abs(x - y) < by for x, y in zip(a, b))
check("and in the right place", near(got.get(1, (0, [0] * 4))[1], box(330, 220, 176, 128), 3) and near(got.get(2, (0, [0] * 4))[1], box(80, 120, 104, 160), 3), got)
wrong = 0
for k in range(12):
    wrong += len(s.find(sight.picture(scene((thing(50 + k, 220, 160), 60, 200, 1), (thing(80 + k, 130, 200), 420, 100, 1)))))
check("twelve other rooms: nothing claimed", wrong == 0, wrong)
check("another thing in its place is not it", s.find(sight.picture(scene((other, 60, 200, 1)))) == [])
check("nothing in the dark or without a picture", s.find(sight.picture(scene(light=0.0))) == [] and sight.picture(b"no") is None and s.find(None) == [])
check("remembered after a restart", sight.Sight().knows(1) == 1 and len(sight.Sight().find(first)) == 2)
s.keep([2])
check("forgotten with the thing", s.knows(1) == 0 and sight.Sight().knows(2) == 1)
s.keep([])

# ---- in his map
now, view, asked, taught, wheels = [1000.0], [None], [], [], [(0, 0, 0)]


def ask(provider, system, text, jpegs):
    asked.append(jpegs)
    return {"things": [[1, "couch", 9, 41, 44, 75, 1, 6, 3, 95], [1, "person", 66, 21, 86, 62, 1, 6, 1, 95], [2, "door", 1, 1, 9, 9, 1, 5, 0, 90], [1, "bad row"], 5], "walls": [[1, 0, 60, 100, 60], "x"]}


view[0] = scene((couch, 60, 200, 1), (shelf, 420, 100, 1))
m = aw.Awareness(lambda: view[0], lambda: wheels[0], lambda: [], ask, lambda: now[0])
m.teach = lambda provider, jpeg, words: taught.append(words)
m.look("grok")
end = time.time() + 10
while m.busy and time.time() < end:
    time.sleep(0.01)
st = m.state()
names = dict((x["name"], x) for x in st["things"])
check("one request with the picture", len(asked) == 1 and len(asked[0]) == 1)
check("rows are read, wrong ones left out", set(names) == {"couch", "person"}, names)
check("he keeps how the couch looks, not a person", names["couch"]["sight"] == 1 and names["person"]["sight"] == 0 and "know 1 of them again" in st["note"], st["note"])
check("and the local model gets a lesson", taught == ["I see a couch on the left and a person on the right."], taught)
was = dict(names["couch"])
now[0] += 700
for _ in range(20):
    now[0] += 0.1
    m.tick()
m.m["pose"].update(err=0.8, herr=0.3, x=0.5)            # he drove and is not sure any more where he is
m.m["things"][0]["err"] = 0.2
m.m["things"][0]["told"] = ["place"]
m.recognize()
st = m.state()
check("seen again by himself, without an API", st["things"][0]["now"] and len(asked) == 1, st["things"])
check("which tells him where he is", abs(st["x"]) < 0.35 and st["err"] < 0.6, (st["x"], st["err"]))
view[0] = scene((other, 60, 200, 1))
now[0] += 60
m.recognize()
check("gone from view: no claim", not m.state()["things"][0]["now"])
m.correct({"action": "clear"})
check("an empty map forgets the looks", m.sight.views == {})
print("RESULT %d passed, %d failed" % (sum(results), len(results) - sum(results)))
sys.exit(0 if all(results) else 1)
