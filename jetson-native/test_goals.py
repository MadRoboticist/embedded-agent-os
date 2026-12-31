#!/usr/bin/env python3
"""goals.py: which stick gets him to where he was a few seconds later. Made-up drives, no robot."""
import json
import math
import os
import shutil
import sys
import tempfile
import time

W = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = os.environ["HOME"] = W
try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIP: no OpenCV here")
    sys.exit(0)
import drive_recorder as dr
import goals as G
import reactions as R
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else str(detail)[:900])
    sys.stdout.flush()


# ---- drives as numbers. A person goes to a place, and around what stands before him. His motors turn him slower than the settings say
def drives(n, seed, sees=True, chance=False, slow=0.6, lidar=True):
    rnd, out = np.random.RandomState(seed), []
    for _ in range(n):
        d = dict((k, []) for k in ("place", "secs", "dial", "stick", "front", "floor", "back", "scan", "deep", "spin", "rolls", "t"))
        for i in range(110):
            kind, dial = rnd.randint(6), rnd.choice([.2, .4])
            thing = rnd.randint(3)                      # nothing, a little to the left, a little to the right
            x, y = [(rnd.uniform(.5, .9), rnd.uniform(-.1, .1)), (rnd.uniform(.4, .8), rnd.uniform(-.5, .5)), (0, rnd.choice([-1, 1]) * rnd.uniform(.3, .8)), (0, 0), (-rnd.uniform(.3, .7), 0),
                    (rnd.uniform(.5, .9), 0)][kind]
            h = y * G.AHEAD_S[0] * math.radians(simulator.size("turn")) * dial * slow
            far = x * G.AHEAD_S[0] * simulator.size("speed") * dial
            k = far * (math.sin(h / 2) / (h / 2) if abs(h) > 1e-6 else 1)
            place = k * math.sin(h / 2), k * math.cos(h / 2), h
            scan = rnd.uniform(200, 400, 36)
            look = rnd.randn(R.SIZE) * .1
            if kind == 5 and thing:                     # he ends up there all the same, but begins by going around it
                side = 1 if thing == 1 else -1
                y = .6 * side
                scan[[0, 35 if side > 0 else 1]] = 60
                look[100:160] += 1.0 * side
            if chance:
                x, y = rnd.uniform(-1, 1, 2)
            no = np.full(R.SIZE, np.nan)
            for key, v in (("place", place), ("secs", 3.0), ("dial", dial), ("stick", (x, y)), ("front", look if sees else no), ("floor", no), ("back", no), ("scan", scan if lidar else np.full(36, np.nan)),
                           ("deep", np.full(36, np.nan)), ("spin", rnd.randn()), ("rolls", np.nan), ("t", i * .5)):
                d[key].append(v)
        out.append(dict((k, np.array(v, np.float32)) for k, v in d.items()))
    return G.join(out)


t0 = time.time()
A, B = drives(10, 0), drives(5, 1)
m = G.Model(A)
print("     learned in %.1f s" % (time.time() - t0))
t = G.test(m, B)
print("     %s" % t)
check("he picks the stick that gets there, on drives he never saw", m.ok and t["his"][0] > .8 and t["better"]["same"], t)
check("better than arithmetic, which doesn't know his motors or what is in the way", t["better"]["arithmetic"] and t["his"][1] < .7 * t["arithmetic"][1], t)
check("arithmetic is a fair one to beat", .4 < t["arithmetic"][0] < t["his"][0] and t["same"][0] < .3, t)
check("without his camera or his scanner he drives nearly as well", len(t["without"]) == 3 and all(v["without"][0] > .75 and v["without"][1] < t["arithmetic"][1] for v in t["without"].values()), t["without"])
check("with nothing but the place he still does", t["blind"][0] > .55 and t["blind"][1] < .3, t["blind"])
check("he doesn't drive on where he should stop", t["unsafe"] <= 2, t["unsafe"])
one = dict((k, v[:1].copy()) for k, v in B.items())
one["place"][:], one["dial"][:] = (0, 1.2, 0), .3
one["scan"][:] = 300
one["front"][:] = 0
free = m.stick(one)[0]
one["scan"][0, [0, 35]] = 60
left = m.stick(one, ("front camera",))[0]
one["scan"][0, [35, 1]] = 300, 60
right = m.stick(one, ("front camera",))[0]
check("the scanner alone tells him which way around", abs(free[1]) < .25 and left[1] > .25 and right[1] < -.25 and free[0] > .3, (free, left, right))
C = G.test(G.Model(drives(10, 2, chance=True)), drives(5, 3, chance=True))
check("a stick that has nothing to do with the place teaches nothing", not C["better"]["same"] and "not clearly better than guessing" in G.words({"test": C, "had": {}}), C)
old = G.Model(drives(8, 4, lidar=False))
t = G.test(old, drives(4, 5, lidar=False))
check("old drives without the scanner are enough to begin", t["his"][0] > .8 and "laser scanner" not in t["without"], t)
check("a scanner he never learned with changes nothing", np.allclose(old.stick(B), old.stick(B, ("laser scanner",))))
check("one drive is not enough", not G.Model(drives(1, 6)).ok and G.test(G.Model(drives(1, 6)), B) is None)
check("it can be stopped", not G.Model(A, lambda: True).ok)

# ---- how far he got, by the pictures of a drive
import test_eyes as room
real_mount, simulator_mount = simulator.mount, simulator.mount()


def film(name, way, turn, n=34, spin=None, told=(80, 0), hole=None):
    """A drive through the room of test_eyes: the pictures are true, what the wheels were told is not."""
    p = os.path.join(dr.SESSIONS, name)
    os.makedirs(p)
    x, y, h = 0.0, 0.0, 0.0
    with open(p + "/log.jsonl", "w") as f:
        for i in range(n):
            row = dict(t=round(i * .2, 2), x=told[0], y=told[1], dial=3, left=0, right=0, by="xbox")
            if hole is None or i not in hole:
                row["frame"] = "%05d.jpg" % i
                cv2.imwrite(p + "/" + row["frame"], room.picture(x, y, h, arm=False), [cv2.IMWRITE_JPEG_QUALITY, 85])
            if spin is not None:
                row["spin"] = spin
            f.write(json.dumps(row) + "\n")
            x, y, h = x + way * math.sin(h + turn / 2), y + way * math.cos(h + turn / 2), h + turn
    return p


if len(sys.argv) < 2 or sys.argv[1] != "numbers":
    d = G.lessons(film("ahead", .06, .02))
    check("both how far he gets in 3 seconds and in half of that", set(d["secs"].tolist()) == {3.0, 1.5}, d["secs"])
    every = len(d["t"])
    d = dict((k, v[d["secs"] == 3.0]) for k, v in d.items())
    r = .06 * 15
    want = r * math.sin(.15), r * math.cos(.15), .3
    check("the place is where the pictures show him later", len(d["t"]) >= 5 and np.abs(d["place"] - want).max() < .08, (want, d["place"]))
    check("the stick is what the person did", np.allclose(d["stick"], (.8, 0)) and np.isnan(d["scan"]).all() and np.isnan(d["spin"]).all() and not np.isnan(d["floor"]).any() and np.isnan(d["front"]).all())
    before = os.path.getmtime(os.path.join(G.DIR, "ahead.npz"))
    check("it is measured only once", len(G.lessons(os.path.join(dr.SESSIONS, "ahead"))["t"]) == every and os.path.getmtime(os.path.join(G.DIR, "ahead.npz")) == before)
    d = G.lessons(film("stands", 0.0, 0.0, told=(100, 0)))
    check("told to drive, but the pictures say that he stood: that is what counts", len(d["t"]) and np.abs(d["place"]).max() < .03, d["place"])
    d = G.lessons(film("felt", .06, .02, spin=math.degrees(.02) / .2 * 1.1))
    d = dict((k, v[d["secs"] == 3.0]) for k, v in d.items())
    check("the motion sensor tells the turn where it was recorded", abs(np.median(d["place"][:, 2]) - .33) < .01, d["place"][:, 2])
    d = G.lessons(film("hole", .06, .0, hole=(15, 16, 17, 18)))
    check("what wasn't seen is no lesson", not any(a < 3.7 and a + b > 2.8 for a, b in zip(d["t"], d["secs"])), d["t"])
    p = film("stuck", .06, .0, n=20)
    with open(p + "/labels.json", "w") as f:
        json.dump({"stuck": True, "labels": []}, f)
    check("nor a drive that a person marked", len(G.lessons(p)["t"]) == 0)
    check("stopped halfway nothing is kept", G.lessons(film("later", .06, .0, n=8), lambda: True) is None and not os.path.exists(os.path.join(G.DIR, "later.npz")))
    simulator.mount = lambda back=False: dict(simulator_mount, fov=43.0)
    check("when it is known better how his camera sits, it is measured again", str(np.load(os.path.join(G.DIR, "ahead.npz"))["stamp"]) != "" and G.lessons(os.path.join(dr.SESSIONS, "ahead")) is not None and os.path.getmtime(os.path.join(G.DIR, "ahead.npz")) != before)
    simulator.mount = lambda back=False: simulator_mount

    # ---- a drive with everything he has: where he was is in the recording
    p = os.path.join(dr.SESSIONS, "every")
    os.makedirs(p)
    pic = lambda k: room.picture(0, 0, k, arm=False)
    with open(p + "/log.jsonl", "w") as f:
        for i in range(40):
            h = .03 * i
            row = dict(t=round(i * .2, 2), x=0, y=60, dial=3, left=0, right=0, by="xbox", frame="%05d.jpg" % i, odo=[1.0, 2.0, 3.0 + h], saw="wt" if i < 30 else "", scan=[200] * 36, deep=[150] * 3 + [0] * 33, spin=8.6, rolls=1)
            cv2.imwrite(p + "/" + row["frame"], pic(h))
            if i % 2:
                for k in ("front", "back"):
                    row[k] = "%05d-%s.jpg" % (i, k)
                    cv2.imwrite(p + "/" + row[k], pic(h + (3.1 if k == "back" else 1)))
            f.write(json.dumps(row) + "\n")
    d = G.lessons(p)
    check("every sensor is in the lessons", len(d["t"]) > 10 and G._known(d)[d["t"] > 0].all(), d["t"])
    check("the turn is what his sensors measured together", np.allclose(d["place"][:, 2], d["secs"] * .15, atol=.016), d["place"])
    check("what only the wheels say is no truth", max(d["t"] + d["secs"]) <= 29 * .2 + .01, d["t"] + d["secs"])
    q = [x for x in dr.session_lessons(p)]
    check("the big model is asked with the pictures ahead and in front of the wheels, and all sensors in words", len(q) >= 4 and all([f.endswith("-front.jpg") for f in x[0]] == [True, False] for x in q[1:])
          and all(w in q[2][2] for w in ("Nearest things: ahead 150 cm, right 200 cm, behind 200 cm", "turning right", "The place to be in", "turned", dr.GETS_THERE)), q[2:3])
    one = G.at(p, dr.DriveRecorder._which(q[2][0])[1], q[2][2])
    check("the small model finds the same moment", one is not None and len(one["t"]) == 1 and not np.isnan(one["front"]).any(), one and one["t"])

# ---- the recorder does it by itself while nobody drives, with the drives a person chose and those kept for testing
if len(sys.argv) < 2 or sys.argv[1] != "numbers":
    rec = dr.DriveRecorder(lambda: None, lambda: None)
    for n, mark in (("ahead", "QUEUED"), ("felt", "TRAINED"), ("stands", "TEST")):
        rec._mark(os.path.join(dr.SESSIONS, n), mark, True)
    asked, real, apart = [], G.learn, G.learn_apart
    G.learn_apart = lambda paths, tests, stop, rest=0.0: (asked.append((sorted(map(os.path.basename, paths)), list(map(os.path.basename, tests)), stop())), real(paths, tests, stop, rest))[1]
    rec._learn_goals()
    check("only drives that a person chose, and those for testing", asked == [(["ahead", "felt"], ["stands"], False)], asked)
    check("the page is told", "needs more drives" in rec.status()["goals"], rec.status()["goals"])
    rec._learn_goals()
    check("no drive changed: nothing to do", len(asked) == 1)
    rec._mark(os.path.join(dr.SESSIONS, "hole"), "QUEUED", True)
    rec._path = "driving"
    rec._learn_goals()
    check("somebody drives: later", asked[-1][2] and G.kept()["drives"] == 2, (asked[-1], G.kept()))
    rec._path = None
    os.makedirs(dr.LESSONS)
    rec.act("delete", ["ahead"])
    check("a deleted drive leaves nothing", not os.path.exists(os.path.join(G.DIR, "ahead.npz")))
    G.learn_apart = apart
    os.remove(G.RESULT)

# ---- in a process of its own
if len(sys.argv) < 2 or sys.argv[1] != "numbers":
    drives = [os.path.join(dr.SESSIONS, n) for n in ("felt", "stands") if os.path.isdir(os.path.join(dr.SESSIONS, n))]
    simulator.LENS, simulator.mount = {"fov": 71.0}, real_mount        # known only in this process, and what was measured of a drive depends on it
    want, got = G.learn(drives, []), G.learn_apart(drives, [])
    simulator.LENS, simulator.mount = {}, lambda back=False: simulator_mount
    check("another process learns the same", got[1] is not None and dict(got[1], when=0) == dict(want[1], when=0) and got[0].ok == want[0].ok, (got, want))
    check("and is gone afterwards", not G._APART[0].running())
    began = time.time()
    check("it stops at once when somebody drives", G.learn_apart(drives, [], lambda: time.time() - began > 0.3) == (None, None) and time.time() - began < 6 and not G._APART[0].running(), time.time() - began)

# ---- what the page says
_, res = G.learn([], [])
check("nothing yet, in words", "needs more drives" in G.words(res), G.words(res))
res = {"when": 1, "lessons": 900, "drives": 9, "tests": 200, "need": [G.LEAST, G.LEAST_TESTS], "had": {"floor camera": 900}, "test": G.test(m, B)}
for k in range(3):
    got = G.keep(dict(res, when=k), "s")
said = G.words(G.kept())
print("     " + said)
check("in words, and what came before is kept", "clearly better than both" in said and "Without his laser scanner" in said and "depth camera or the motion sensor" in said and len(got["past"]) == 3, said)
check("a new drive is something new", G.stamp([W], []) != G.stamp([], [W]) and G.stamp([W], []) == G.stamp([W], []))

# ---- drives in made-up rooms
import sim_drives as SD
t0 = time.time()
sim = G.join(SD.drives(20, 1))
print("      20 made-up drives: %.1f s, %d moments" % (time.time() - t0, len(sim["t"])))
check("made-up drives look like real ones to him", set(sim) - {"row"} == set(B) and all(sim[k].shape[1:] == B[k].shape[1:] for k in B) and len(sim["t"]) > 300, dict((k, v.shape) for k, v in sim.items()))
check("without a picture, but with what the scanner sees", all(np.isnan(sim[k]).all() for k in G.LOOKS) and (sim["deep"] > 0).mean() > .03 and (sim["scan"] > 0).mean() > 0.4 and not np.isnan(sim["scan"]).any())
check("the same again from the same number", all(np.array_equal(sim[k], G.join(SD.drives(20, 1))[k]) for k in ("place", "stick", "scan")))
chair = {"speed": 0.8, "turn": 0.75, "late": 0.45, "pull": 0.06, "slip": 0.1}
few, unseen = G.join(SD.drives(4, 7, his=chair)), G.join(SD.drives(10, 8, his=chair))
alone, both = G.Model(few), G.Model(few, made_up=sim)
off = [G.test(q, unseen)["his"][1] for q in (alone, both)]
check("with few real drives they help, on drives of a chair that he never saw", both.made_up > 0 and off[1] < off[0] - 0.02, (both.made_up, off))
wrong = dict(sim, stick=-sim["stick"])
none = G.Model(few, made_up=wrong)
check("made-up drives that teach something wrong are left out, for the real ones decide", none.made_up == 0 and np.allclose(none.stick(unseen), alone.stick(unseen)), none.made_up)
check("said in words", "helped him on real ones" in G.words(dict(res, made_up={"share": 0.5})) and "didn't help" in G.words(dict(res, made_up={"share": 0.0})))
check("stopped in the middle", SD.drives(5, 1, lambda: True) is None and G.made_up(lambda: True) is None)
check("nothing here can move him", not any(w in open(G.__file__).read() for w in ("robot_service", "base_controller", "serial")))
shutil.rmtree(W, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
