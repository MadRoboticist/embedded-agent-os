#!/usr/bin/env python3
"""reactions.py on made-up drives: a dark box in the way decides the move, and every drive has another room and light."""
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
import judge
import lora_trainer
import reactions as R
import weight_index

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


D = [drive("d%d" % i) for i in range(10)]
r = R.Reflexes(D[:7], (), D[7:])
st = r.status()
check("learned from every moment, and proven on drives it has not seen", st["in_use"] and st["moments"] > 200 and st["fired"] >= .4 * st["asked"] and st["right"] >= .9 * st["fired"] and not st["unsafe"], st)
strange = [lambda: np.kron(rnd.randint(0, 255, (24, 32)), np.ones((10, 10))), lambda: np.kron(rnd.randint(0, 255, (6, 8)), np.ones((40, 40))),
           lambda: rnd.randint(0, 255, (240, 320)), lambda: np.tile((np.arange(320) + rnd.randint(40)) // rnd.randint(5, 60) % 2 * 200, (240, 1))]
fired = [sum(r.move([jpg(make())] * 3)[0] is not None for _ in range(40)) for make in strange]
check("no reflex in a view unlike anything he knows", sum(fired) <= 3, fired)
check("none in the dark or with the lens covered", r.move([jpg(np.full((240, 320), 20))] * 3) == (None, set()))
check("nor with a broken picture", r.move([b"", b"", b""]) == (None, set()) and r.odds([b"x"] * 3) is None)
check("one drive is not enough", R.Reflexes(D[:1], (), D[7:]).model is None and R.Reflexes().move([jpg(np.eye(240) * 200)] * 3) == (None, set()))
C = [drive("c%d" % i, True) for i in range(8)]
st = R.Reflexes(C[:6], (), C[6:]).status()
check("moves that have nothing to do with the view: not used", not st["in_use"], st)
check("nor is a stick that has nothing to do with the view", R.Reflexes(C[:6], (), C[6:]).stick([picture("l", .5, 1, 0, 0)] * 3) is None)


def around(name):
    """Someone who steers around things: the nearer the middle one is, the farther to the side the stick goes."""
    p = os.path.join(dr.SESSIONS, name)
    os.makedirs(p)
    light = rnd.uniform(.6, 1.3)
    with open(p + "/log.jsonl", "w") as f:
        for i in range(150):
            if i % 10 == 0:
                at = rnd.randint(20, 300)
                y = int((60 - abs(at - 160) * .5) * (1 if at < 160 else -1)) if abs(at - 160) < 120 else 0
            with open(p + "/%05d.jpg" % i, "wb") as h:
                h.write(picture("m", .5, light, 0, at - 160))
            f.write(json.dumps(dict(x=80, y=y, t=i * .2, frame="%05d.jpg" % i, by="xbox", dial=14, left=0, right=0)) + "\n")
    return p


A = [around("a%d" % i) for i in range(9)]
q = R.Reflexes(A[:7], (), A[7:])
aim = [q.stick([picture("m", .5, 1, 0, o)] * 3) for o in (-30, 30)]
check("how far to the side is learned too, finer than the names of the moves", q.aims[0] < .7 * q.aims[1] and None not in aim and aim[0][1] > .2 and aim[1][1] < -.2 and min(a[0] for a in aim) > .6, (q.aims, aim))
keep = os.path.join(R.DIR, "d0.npz")
with open(keep, "wb") as f:
    f.write(b"PK\x03\x04 cut short by a power loss")
check("a damaged file is made again", R.Reflexes(D[:7], (), D[7:]).status() == r.status() and os.path.getsize(keep) > 1000)

# ---- one bump
rows = dr.read_log(D[2])
at = next(i for i, x in enumerate(rows) if x["x"] == 80 and i % 15 == 10 and i > 20)
seen = lambda i: [open(os.path.join(D[2], "%05d.jpg" % k), "rb").read() for k in (i - 5, i - 3, i)]
rec = dr.DriveRecorder(lambda: None, lambda: None)
check("nothing happened there yet", not r.move(seen(at))[1])
rec.label("d2", "he did not hit the wall", "%05d.jpg" % at)
check("'did not hit' is no bump", not R.Reflexes(D[:7]).status()["bumps"])
rec.label("d2", "He bumped into the glass door", "%05d.jpg" % at)
r = R.Reflexes(D[:7], (), D[7:])
check("one bump is enough", r.status()["bumps"] == 1 and "drive forward" in r.move(seen(at))[1], r.status())
rec.reflexes = r
dr.ask = lambda jpegs, adapter=True: "drive forward at 50% for 1 seconds"
check("there he stops, whatever he thinks", rec._react(seen(at)) == ("wait", "shock"), rec._react(seen(at)))
rec.reflexes = None
check("without reflexes he thinks", rec._react(seen(at)) == ("drive forward", "thought"))

# ---- against the big model
for p in D[:7]:
    rec._mark(p, "TRAINED", True)
for p in D[7:]:
    rec._mark(p, "TEST", True)
tests = rec._judged(rec._split([])[1], [])
blind = [dict((m, .25) for m in t["choices"]) for t in tests]
text = rec._who_leads([{"tests": tests}], blind)
check("they lead where they are better", rec.reflexes.leads and "come first" in text and rec._settings["reflexes_lead"], text)
print(text)
sure = [dict((m, .97 if m == t["right"] else .01) for m in t["choices"]) for t in tests]
text = rec._who_leads([{"tests": tests}], sure)
check("and don't where thinking is better", not rec.reflexes.leads and "come first" not in text, text)
stamp = rec.reflexes
check("no drive changed: nothing to do", rec.learn_reflexes() is stamp)
rec._suggesting.clear()
check("in the status for the page", rec.status()["reflexes"]["moments"] > 200)
src = open(R.__file__).read() + open(judge.__file__).read()
check("nothing here can move him", not any(w in src for w in ("motion", "serial", "robot_service", "base_controller")))
shutil.rmtree(W, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
