#!/usr/bin/env python3
"""Finding his way: python3 jetson-native/test_planner.py"""
import math
import os
import random
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import planner as pl
import robot_language
import simulator as sm

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    if not ok:
        print("FAIL %s %s" % (name, detail))


SHAPE = (20 * sm.INCH, 21 * sm.INCH, 12.5 * sm.INCH)
slowest = [0.0]


def thing(name, x, y, w, l, turn=0.0):
    return {"name": name, "x": x, "y": y, "w": w, "l": l, "h": 1.0, "turn": turn}


def world(things, pose, dial=6):
    now = [0.0]
    s = sm.Simulator(lambda: now[0])
    s.known = lambda: (things, pose)
    s.request({"action": "world", "to": "known"})
    s.request({"action": "dial", "dial": dial})

    def go(text=None, **more):
        a = time.time()
        r = s.request({"action": "say", "text": text} if text else dict(more, action="go"))
        slowest[0] = max(slowest[0], time.time() - a)
        for _ in range(2400):
            if not r["busy"]:
                break
            now[0] += 0.1
            r = s.request()
        return r
    return s, go


# ---- what counts as a place to go to
for t, want in (("go to the couch", "couch"), ("Twisty, drive over to the table.", "table"), ("please go back to the start", "start"), ("come to my desk", "desk"), ("Can you go to the office chair please?", "office chair"),
                ("go to the left", None), ("go to sleep", None), ("go to the couch and then turn left", None), ("go forward", None), ("go", None), ("", None), (None, None), ("talk to the couch", None), ("turn right", None)):
    check("where to: %r" % (t,), pl.destination(t) == want, pl.destination(t))

# ---- the made-up room
now = [0.0]
s = sm.Simulator(lambda: now[0])
for t in ("couch", "shelf", "box", "table", "chair", "couch", "start"):
    r = s.request({"action": "say", "text": "go to the " + t})
    check("he sets off to the %s" % t, r["busy"] and r["way"] and "On his way" in r["note"], r["note"])
    while r["busy"] and now[0] < 1000:
        now[0] += 0.1
        r = s.request()
    check("and gets there without touching anything", r["note"].startswith("Done") and r["bumps"] == 0, (t, r["note"], r["bumps"]))
r = s.request({"action": "say", "text": "go to the moon"})
check("a thing he doesn't know", not r["busy"] and "no moon" in r["note"], r["note"])
s.request({"action": "say", "text": "go to the couch"})
check("stop ends it", not s.request({"action": "say", "text": "stop"})["busy"])
s.request({"action": "say", "text": "go to the couch"})
check("so does a held button", not s.request({"action": "drive", "turn": 1})["busy"])
s.request({"action": "drive"})
r = s.request({"action": "go", "x": "a"})
check("nonsense is refused", not r["ok"] and s.request({"action": "go", "x": float("nan"), "y": 1})["ok"])
s.request({"action": "dial", "dial": 0})
check("at speed 0 he goes too, slowly", "speed is 0" not in s.request({"action": "say", "text": "go to the couch"})["note"])

# ---- a door only fits when he faces it. He is 25 inches wide, the gap is 31.
wall = lambda gap: [thing("wall", -2.5 - gap / 2, 3, 5, 0.1), thing("wall", 2.5 + gap / 2, 3, 5, 0.1), thing("wall", -4.9, 1, 0.1, 4), thing("wall", 4.9, 1, 0.1, 4), thing("wall", 0, -1, 10, 0.1), thing("lamp", 1.5, 5, 0.3, 0.3)]
_, go = world(wall(0.80), (1.5, 0.5, 2.0))
r = go("go to the lamp")
check("through a door", r["note"].startswith("Done") and r["y"] > 3.5 and not r["bumps"], (r["note"], r["x"], r["y"]))
_, go = world(wall(0.66), (1.5, 0.5, 2.0))
a = time.time()
r = go("go to the lamp")
check("not through one that is too narrow", "no way" in r["note"] and not r["bumps"], r["note"])
check("and he finds that out in time", time.time() - a < pl.MAX_S + 1, time.time() - a)

# ---- a dead end he must back out of: too narrow to turn
lane = [thing("wall", -0.45, 0, 0.1, 3), thing("wall", 0.45, 0, 0.1, 3), thing("wall", 0, 1.5, 1.0, 0.1), thing("chair", 0, -4, 0.5, 0.5)]
_, go = world(lane, (0, 0.6, 0))
r = go("go to the chair")
check("backs out of a dead end", r["note"].startswith("Done") and r["y"] < -2 and not r["bumps"], (r["note"], r["y"]))

# ---- a place, and one he can't stand in
_, go = world([thing("box", 0, 2, 1, 1)], (0, 0, 0))
r = go(x=0.0, y=4.0)
check("to a place behind a box", r["note"].startswith("Done") and math.hypot(r["x"], r["y"] - 4) < 0.2 and not r["bumps"], (r["note"], r["x"], r["y"]))
check("not into the box", "don't fit" in go(x=0.0, y=2.0)["note"])
_, go = world([thing("box", 0, 0.3, 0.4, 0.4), thing("chair", 0, -3, 0.5, 0.5)], (0, 0, 0))
check("he can leave when his map puts something on top of him", go("go to the chair")["note"].startswith("Done"))

# ---- many rooms
rnd, reached, stuck = random.Random(4), 0, 0
for n in range(60):
    things, pose = [], (0.0, 0.0, rnd.uniform(-3, 3))
    for k in range(rnd.randint(3, 12)):
        t = thing("thing%d" % k, rnd.uniform(-3.5, 3.5), rnd.uniform(-3.5, 3.5), rnd.uniform(0.2, 1.8), rnd.uniform(0.2, 0.9), rnd.uniform(-3, 3))
        if pl.away(0, 0, t) > 0.8:
            things.append(t)
    if not things:
        continue
    things[-1]["name"] = "goal"
    _, go = world(things, pose, rnd.choice([3, 6, 10, 14]))
    r = go("go to the goal")
    if r["note"].startswith("Done"):
        reached += 1
        d = pl.away(r["x"], r["y"], things[-1]) - SHAPE[0]
        check("room %d: he stands in front of it" % n, 0.03 < d < 0.62, d)
        check("room %d: he looks at it" % n, abs(pl.turned(math.atan2(things[-1]["x"] - r["x"], things[-1]["y"] - r["y"]) - r["heading"])) < 1.45)
    else:
        stuck += "no way" in r["note"] or "too complicated" in r["note"]
    check("room %d: nothing is touched" % n, r["bumps"] == 0, (r["note"], r["x"], r["y"]))
check("he reaches most of them, and says so when he can't", reached >= 45 and reached + stuck >= 58, (reached, stuck))

# ---- a whole garage with hundreds of small measured pieces: "no way" must be found out soon, and be true
def garage(n, r):
    out, dot = [], lambda x, y: {"name": "", "x": x, "y": y, "w": 0.1, "l": 0.1, "h": 1.0, "turn": 0.0, "dot": True}
    for k in range(0, 180, 2):
        out += [dot(-9 + k * 0.1, -9.5), dot(-9 + k * 0.1, 9.5), dot(-9, -9 + k * 0.1), dot(9, -9 + k * 0.1)]
    while len(out) < n:
        x, y = r.uniform(-8.5, 8.5), r.uniform(-9, 9)
        if math.hypot(x, y) > 1.3:
            out += [dot(x + r.uniform(-0.5, 0.5), y + r.uniform(-0.5, 0.5)) for _ in range(r.randint(3, 14))]
    return out


rnd, late, wrong, ways, none = random.Random(11), 0, [], 0, 0
hard = pl.HARD
for n in range(30):
    things, start, to = garage(rnd.choice((900, 1200, 1500)), rnd), (0.0, 0.0, rnd.uniform(-3, 3)), (rnd.uniform(-8, 8), rnd.uniform(-9, 9))
    begun = time.time()
    got = pl.route(SHAPE, things, start, None, to)
    late = max(late, time.time() - begun)
    if "fit" in got.get("why", ""):
        continue
    ways, none = ways + ("why" not in got), none + ("no way" in got.get("why", ""))
    if "why" in got:                            # by the search alone
        pl.HARD = 10 ** 9
        again = pl.route(SHAPE, things, start, None, to, 6.0)
        pl.HARD = hard
        if "why" not in again:
            wrong.append((n, again))
    else:
        space, at = pl.Space(SHAPE, things, start), start
        for x, y, back in got["points"]:
            h = pl.heading(at, (x, y, back))
            if not (space.turns(at[0], at[1], at[2], h) and space.drives(at[0], at[1], x, y, h)):
                wrong.append((n, "through something"))
            at = x, y, h
check("a garage: ways are found, and are free", ways >= 5 and not wrong, (ways, wrong))
check("a garage: \"no way\" is found out soon", none >= 2 and late < 3.0, (none, late))

# ---- a door as his map has it: measured points, to a centimetre, in a flat that lies turned on the map as it happens
import solid


def flat(wide, turn, shift, r):
    """(what his map holds, the real walls, place in the flat -> place on the map)"""
    c, s = math.cos(turn), math.sin(turn)
    on = lambda x, y: (x * c + y * s + shift, -x * s + y * c + shift / 2)
    real = [(-2, -1.1, 4, 0.2), (-2 - wide / 2, 2.05, 4, 0.1), (2 + wide / 2, 2.05, 4, 0.1), (-2.05, 2, 0.1, 6), (2.05, 2, 0.1, 6), (0, 5.05, 4, 0.1)]
    points = []
    for x1, y1, x2, y2 in ((-2, -1, 2, -1), (-2, 2, -wide / 2, 2), (wide / 2, 2, 2, 2), (-wide / 2, 2, -wide / 2, 2.1), (wide / 2, 2, wide / 2, 2.1), (-2, 2.1, -wide / 2, 2.1),
                           (wide / 2, 2.1, 2, 2.1), (-2, -1, -2, 5), (2, -1, 2, 5), (-2, 5, 2, 5)):
        n = int(math.hypot(x2 - x1, y2 - y1) / 0.02) + 1
        points += [on(x1 + (x2 - x1) * k / n + r.gauss(0, 0.008), y1 + (y2 - y1) * k / n + r.gauss(0, 0.008)) for k in range(n + 1)]
    walls = [thing("wall", on(x, y)[0], on(x, y)[1], w, l, turn) for x, y, w, l in real]
    return points, [dict(name="", x=x, y=y, w=2 * q, l=2 * q, h=1.0, turn=0.0, dot=True) for x, y, q in solid.spots(points).tolist()], walls, on


rnd, through, tried, touched, loose = random.Random(3), 0, 0, 0, 0.0
for wide in (0.87, 0.91):                       # 34 and 36 inches
    for turn in (0.0, 0.2, 0.5, 0.8, 1.3):
        for shift in (0.0, 0.03, 0.07):
            points, things, walls, on = flat(wide, turn, shift, rnd)
            loose = max([loose] + [min(math.hypot(t["x"] - x, t["y"] - y) - t["w"] / 2 for t in things) for x, y in points[::7]])
            start = on(0.3, 0) + (turn + 0.4,)
            got = pl.route(SHAPE, things, start, None, on(-0.3, 3.7))
            tried, through = tried + 1, through + ("why" not in got)
            at = start
            for x, y, back in got.get("points", ()):
                h = pl.heading(at, (x, y, back))
                for k in range(41):             # he himself, without any margin, between the real walls
                    f = k / 40.0
                    for pose in ((at[0], at[1], at[2] + pl.turned(h - at[2]) * f), (at[0] + (x - at[0]) * f, at[1] + (y - at[1]) * f, h)):
                        me = pl.corners(*(pose + tuple(v + 0.02 for v in SHAPE)))
                        touched += any(pl.overlap(me, pl.corners(t["x"], t["y"], t["turn"], t["l"] / 2, t["l"] / 2, t["w"] / 2)) for t in walls)
                at = x, y, h
check("through doors of 34 and 36 inches, however his map lies", through == tried, (through, tried))
check("and never nearer than 2 cm to a real wall", not touched, touched)
check("every measured point is in one of the spots, or close between two", loose < pl.MARGIN, loose)
points, things, walls, on = flat(0.70, 0.3, 0.0, rnd)
check("not through 28 inches", "no way" in pl.route(SHAPE, things, on(0.3, 0) + (0.4,), None, on(-0.3, 3.7)).get("why", ""))
check("which way the walls lie", all(abs((pl.lines([(t["x"], t["y"]) for t in flat(0.9, a, 0.0, rnd)[1]]) - a + math.pi / 4) % (math.pi / 2) - math.pi / 4) < 0.02 for a in (0.0, 0.3, 0.77, 1.5)))
# what a picture named may be cut into many pieces
many = [thing("the couch", -1.5 + 0.2 * (k % 20), 2 + 0.2 * (k // 20), 0.2, 0.2, 0.3) for k in range(400)]
space = pl.Space(SHAPE, many, (0.0, 0.0, 0.0))
spots = [(rnd.uniform(-4, 5), rnd.uniform(-1, 8)) for _ in range(300)]
check("looked up by squares, none is missed", all((space._around(x, y) or ([], 0))[0] == [i for i, t in enumerate(many) if pl.away(x, y, t) < space.reach + 0.02] for x, y in spots if math.hypot(x, y) > 0.5))

# ---- the real robot must not take it for a drive
os.environ["AGENT_SPEECH"] = "0"
import agent_server


class Svc(object):
    planning = False

    def __getattr__(self, name):
        raise AssertionError("the robot was asked to " + name)


for t in ("go to the couch", "drive over to the table"):
    reply, how = agent_server.robot_chat_reply(Svc(), t)
    check("chat doesn't send him blindly to what isn't on his map: %s" % t, "don't know where" in reply and "map" in reply, reply)
print("slowest plan here %.2f s" % slowest[0])
# Something is right beside him: he may leave, but not turn into it
f, b, s = sm.shape()
beside = [{"name": "something", "x": s + 0.09, "y": k / 10.0, "w": 0.1, "l": 0.1, "h": 0.6, "turn": 0, "dot": True} for k in range(0, 5)]
sp = pl.Space(sm.shape(), beside, (0, 0, 0))
check("what stands 4 cm beside him is there, too: he doesn't turn into it", not sp.turns(0, 0, 0, 1.0) and not sp.drives(0, 0, 0.3, 0.0, 0))
check("but he can drive on along it, and away from it", sp.drives(0, 0, 0, 0.6, 0) and sp.drives(0, 0, 0, -0.6, 0) and sp.drives(0, 0, -0.3, 0.0, 0))
big = [{"name": "compressor", "x": s + 0.24, "y": 0.3, "w": 0.4, "l": 0.5, "h": 0.7, "turn": 0}]
sp = pl.Space(sm.shape(), big, (0, 0, 0))
check("the same with a thing somebody has put on the map", not sp.turns(0, 0, 0, 1.0) and sp.drives(0, 0, 0, 0.6, 0))
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
