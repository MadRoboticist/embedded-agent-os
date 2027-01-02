#!/usr/bin/env python3
"""Longer looks for a way, with progress and Cancel: python3 jetson-native/test_long_plans.py

On Dave's real map (/workspace/twisty/map-0101, as things in /workspace/twisty/plan-reach-work/real_things.pkl), if it is there,
and on a made-up room otherwise."""
import math
import os
import pickle
import sys
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("AGENT_WEIGHTS_ROOT", "/tmp/long-plans-weights")
import planner as pl
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


PKL = "/workspace/twisty/plan-reach-work/real_things.pkl"
if os.path.exists(PKL) and os.path.exists("/workspace/twisty/map-0101/now.json"):
    import json
    things = pickle.load(open(PKL, "rb"))
    now = json.load(open("/workspace/twisty/map-0101/now.json"))
    pose = (now["map"]["pose"]["x"], now["map"]["pose"]["y"], now["map"]["pose"]["h"])
    rows = json.load(open("/workspace/twisty/plan-reach-work/real_rows.json"))
    far = sorted([r for r in rows if r[4] == "way"], reverse=True)
    goals = [(r[1], r[2]) for r in far[:6]]
    print("real map:", len(things), "things, pose", tuple(round(v, 2) for v in pose))
else:
    dot = lambda x, y: {"name": "", "x": x, "y": y, "w": 0.1, "l": 0.1, "h": 1.0, "turn": 0.0, "dot": True}
    things = []
    for k in range(-40, 41):
        things += [dot(k * 0.1, -4), dot(k * 0.1, 4), dot(-4, k * 0.1), dot(4, k * 0.1)]
    pose = (0.0, -3.0, 0.0)
    goals = [(0.0, 3.0), (2.0, 2.0), (-2.0, 3.0)]
    print("made-up room")
SHAPE = simulator.shape()


def find(to, job=None, budget=60.0):
    roomy = pl.route([v + 0.08 for v in SHAPE], things, pose, None, to, budget / 3.0, job)
    if "why" not in roomy or roomy.get("cancelled"):
        return roomy
    return pl.route(SHAPE, things, pose, None, to, budget, job)


# 1. progress goes up, never down, and ends at 100% when a way is found
for to in goals[:3]:
    job = pl.Job()
    seen = []
    t = threading.Thread(target=lambda: seen.append(find(to, job)))
    t.start()
    samples = []
    while t.is_alive():
        samples.append(job.fraction)
        time.sleep(0.01)
    t.join()
    samples.append(job.fraction)
    down = [i for i in range(1, len(samples)) if samples[i] < samples[i - 1] - 1e-9]
    got = seen[0]
    check("progress never goes down, goal %s" % (to,), not down, (len(samples), samples[:3], samples[-3:]))
    check("progress ends at 100%% when a way is found, goal %s" % (to,), "why" in got or job.fraction == 1.0, (got.get("why"), job.fraction, job.phase))
    check("progress says how many places and how long, goal %s" % (to,), job.places > 0 and job.show()["seconds"] >= 0, job.show())

# 2. progress during measuring: a tiny budget that runs out while measuring still tells how close it came
job = pl.Job()
got = pl.route(SHAPE, things, pose, None, goals[0], 0.02, job)
check("a look that runs out of time while measuring says how far it came", "time" in got.get("why", "") and ("of the way" in got["why"] or job._measure_far is not None), got.get("why"))

# 3. cancel stops within about a second
for to in goals[:2]:
    job = pl.Job(beside=True)
    res = []
    t = threading.Thread(target=lambda: res.append(find(to, job, 90.0)))
    t.start()
    time.sleep(0.3)
    t0 = time.time()
    job.stop()
    t.join(5)
    dt = time.time() - t0
    check("cancel stops looking within about 1 s, goal %s" % (to,), not t.is_alive() and dt < 1.0 and res and res[0].get("cancelled"), (round(dt, 3), res and res[0].get("why")))

# 4. the long budget is honored: a look that can't find a way uses more than the old 10 s when given more, and stops by its budget
os.environ["ROBOT_PLAN_S"] = "25"
check("ROBOT_PLAN_S sets the long budget", pl.long_budget() == 25.0, pl.long_budget())
os.environ["ROBOT_PLAN_S"] = "500"
check("the long budget is at most 120 s", pl.long_budget() == 120.0, pl.long_budget())
os.environ["ROBOT_PLAN_S"] = "nonsense"
check("a bad ROBOT_PLAN_S gives the default", pl.long_budget() == pl.LONG_S, pl.long_budget())
os.environ.pop("ROBOT_PLAN_S")
check("the default long budget is 90 s", pl.long_budget() == 90.0)

# a goal that takes long: a tiny budget ends early, a longer one is allowed to go on
to = goals[0]
t0 = time.time()
short = pl.route(SHAPE, things, pose, None, to, 0.3)
ts = time.time() - t0
t0 = time.time()
longer = pl.route(SHAPE, things, pose, None, to, 4.0)
tl = time.time() - t0
check("a short budget stops early", ts < 1.0, round(ts, 2))
check("a longer budget is honored: it may look longer, and stops by its budget", tl <= 4.0 + 0.5 and ("why" not in longer or "time" not in longer["why"] or tl >= 3.5), (round(tl, 2), longer.get("why")))

# 5. no starvation: a thread beside it that wakes every 5 ms is not kept waiting long, and the looking thread runs at a lower priority
gaps = []
stop = threading.Event()


def ticker():
    last = time.time()
    while not stop.is_set():
        time.sleep(0.005)
        now = time.time()
        gaps.append(now - last)
        last = now


nice = []


def look():
    nice.append(pl.lower_priority(10))
    for to in goals[:3]:
        find(to, pl.Job(beside=True), 90.0)


tick = threading.Thread(target=ticker)
tick.start()
time.sleep(0.2)
base = max(gaps) if gaps else 0
gaps[:] = []
t = threading.Thread(target=look)
t.start()
t.join()
stop.set()
tick.join()
worst = max(gaps) if gaps else 0
check("looking beside everything else does not starve other threads", worst < 0.1, ("worst gap %.3f s" % worst, "idle %.3f s" % base))
check("the looking thread runs at a lower priority", nice == [True], nice)

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
