#!/usr/bin/env python3
"""reactions.py: what a moment of a drive looks like in numbers."""
import json
import os
import shutil
import sys
import tempfile

W = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = os.environ["HOME"] = W
try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIP: no OpenCV here")
    sys.exit(0)
import drive_recorder as dr
import reactions as R

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else str(detail)[:600])


rnd = np.random.RandomState(0)
MOVE = {"l": dict(x=0, y=80), "r": dict(x=0, y=-80), "m": dict(x=-80, y=0), "": dict(x=80, y=0)}
jpg = lambda im: cv2.imencode(".jpg", np.clip(im, 0, 255).astype(np.uint8))[1].tobytes()


def picture(side, near, light, room, off):
    im = np.full((240, 320), 110.0) + room
    if side:
        cx, r = {"l": 70, "r": 250, "m": 160}[side] + off, int(28 + 30 * near)
        im[110 - r:140 + r // 2, max(0, cx - r):cx + r] = 35
    return jpg((im + rnd.randn(240, 320) * 12) * light)


def drive(name, by_chance=False):
    p = os.path.join(dr.SESSIONS, name)
    os.makedirs(p)
    light, room = rnd.uniform(.6, 1.3), cv2.resize(rnd.randn(6, 8) * 25, (320, 240))
    with open(p + "/log.jsonl", "w") as f:
        for i in range(195):
            if i % 15 == 0:
                side, off = ["l", "r", "m", "", ""][rnd.randint(5)], rnd.randint(-25, 25)
                move = MOVE[["l", "r", "m", ""][rnd.randint(4)] if by_chance else side]
            with open(p + "/%05d.jpg" % i, "wb") as h:
                h.write(picture(side, (i % 15) / 15.0, light, room, off))
            f.write(json.dumps(dict(move, t=i * .2, frame="%05d.jpg" % i, by="xbox", dial=14, left=0, right=0)) + "\n")
    return p


p = drive("d0")
seen = lambda *a: R._read([os.path.join(p, "%05d.jpg" % k) for k in a])
one = R.look(seen(2, 4, 7))
check("a moment is a few hundred numbers", one is not None and one.shape == (R.SIZE,) and np.isfinite(one).all())
im = cv2.imdecode(np.frombuffer(seen(7)[0], np.uint8), 0).astype(float)
light = [R.look([jpg(im * k)] * 2) for k in (.7, 1.2)]
check("whatever the light", np.abs(light[0] - light[1]).mean() < .1, np.abs(light[0] - light[1]).mean())
check("nothing in the dark or with the lens covered", R.look([jpg(np.full((240, 320), 20))] * 3) is None)
check("nor with a broken picture", R.look([b"", b"", b""]) is None and R.look([b"x"] * 3) is None)
check("what is a bump", R.SHOCK.search("He bumped into the glass door") and R.NOT.search("he did not hit the wall"))
check("driving on where he should stop", R.on_where_he_should_stop("drive forward", "wait") and not R.on_where_he_should_stop("wait", "wait"))
src = open(R.__file__).read()
check("nothing here can move him", not any(w in src for w in ("motion", "serial", "robot_service", "base_controller")))
shutil.rmtree(W, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
