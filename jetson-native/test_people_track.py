#!/usr/bin/env python3
"""people_track.py with made-up people in front of a made-up camera: they cross, turn, leave and come back. Run: python3 jetson-native/test_people_track.py"""
import math
import multiprocessing
import sys

import cv2
import numpy as np

import people_track as pt
import stitch

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


W, H = 640, 360
LENS = stitch.Lens({"camera": 0.75, "tilt": -4.0, "fov": 69.0, "ahead": 0.3, "side": 0.0}, W, H)
RED, BLUE, GREEN, BLACK, WHITE, JEANS, TAN = (40, 40, 190), (170, 70, 30), (60, 130, 40), (35, 32, 30), (215, 215, 210), (110, 75, 50), (120, 160, 190)
WALL = np.random.RandomState(1).normal(150, 12, (H, W, 1)).repeat(3, 2)


class Person(object):
    """way(t) -> (right, forward) or None: not there."""

    def __init__(self, top, low, way, face=None, tall=1.72):
        self.top, self.low, self.way, self.face, self.tall = top, low, way, face, tall


def scene(people, t, rnd, depth_works=True, miss=0.04):
    """(picture, what the detector says, points of the depth camera, [who stands at each box])"""
    img = WALL * (0.92 + 0.16 * rnd.rand())
    there = sorted(((p.way(t), p) for p in people if p.way(t) is not None), key=lambda q: -q[0][1])
    boxes, points = [], []
    light = 0.85 + 0.3 * rnd.rand()
    for (x, y), p in there:
        wide = 0.46 if not hasattr(p, "turns") else 0.46 - 0.18 * abs(math.sin(p.turns(t)))
        px = LENS.pixels(np.array([[x - wide / 2, y, p.tall], [x + wide / 2, y, 0.0]]))[0]
        (x0, y0), (x1, y1) = px
        for a, b, color in ((1.0, 0.86, TAN), (0.86, 0.52, p.top), (0.52, 0.04, p.low), (0.04, 0.0, BLACK)):
            r0, r1 = [LENS.pixels(np.array([[x, y, p.tall * v]]))[0][0, 1] for v in (a, b)]
            r0, r1, c0, c1 = [int(round(v)) for v in (max(0, r0), min(H, r1), max(0, x0), min(W, x1))]
            if r1 > r0 and c1 > c0:
                img[r0:r1, c0:c1] = np.array(color) * light + rnd.normal(0, 9, (r1 - r0, c1 - c0, 1))
        box = [max(0.0, x0), max(0.0, y0), min(W, x1), min(H, y1)]
        boxes = [b for b in boxes if b[1] is not p]
        boxes.append((box, p))
        n = 160
        q = np.column_stack([x + (rnd.rand(n) - 0.5) * wide, y + rnd.normal(0, 0.04 + 0.01 * y * y, n), rnd.rand(n) * p.tall])
        points.append((q, box))
    seen = []
    for i, (b, p) in enumerate(boxes):
        w, h = b[2] - b[0], b[3] - b[1]
        if w < 25 or h < 60 or rnd.rand() < miss:
            continue
        hidden = max([0.0] + [max(0.0, min(b[2], o[2]) - max(b[0], o[0])) / w for o, _ in boxes[i + 1:]])
        if hidden > 0.6:
            continue
        if 0.15 < hidden:                       # only what looks out from behind the other one gets a box
            o = max((o for o, _ in boxes[i + 1:]), key=lambda o: min(b[2], o[2]) - max(b[0], o[0]))
            b = [o[2] - 0.15 * w, b[1], b[2], b[3]] if b[2] > o[2] else [b[0], b[1], o[0] + 0.15 * w, b[3]]
            w = b[2] - b[0]
        j = rnd.normal(0, 0.02, 4) * (w, h, w, h)
        seen.append(({"label": "person", "conf": 0.8, "box": [100 * (b[0] + j[0]) / W, 100 * (b[1] + j[1]) / H, 100 * (w + j[2]) / W, 100 * (h + j[3]) / H]}, p))
    wall = np.column_stack([rnd.rand(400) * 8 - 4, np.full(400, 5.5), rnd.rand(400) * 2.4])
    clear = np.ones(len(wall), bool)
    deep = []
    for k, (q, b) in enumerate(points):
        c = LENS.pixels(q)[0]
        free = np.ones(len(q), bool)
        for _, o in points[k + 1:]:
            free &= ~((c[:, 0] > o[0]) & (c[:, 0] < o[2]) & (c[:, 1] > o[1]) & (c[:, 1] < o[3]))
        deep.append(q[free])
        c = LENS.pixels(wall)[0]
        clear &= ~((c[:, 0] > b[0]) & (c[:, 0] < b[2]) & (c[:, 1] > b[1]) & (c[:, 1] < b[3]))
    return np.clip(img, 0, 255).astype(np.uint8), [s[0] for s in seen], np.concatenate(deep + [wall[clear]]) if depth_works else None, [s[1] for s in seen]


def run(people, seconds, seed, target=0, start=1.0, **how):
    """Follow people[target] from start on. ([what he believed: True right, False wrong, None not sure or not there], tracker, track)"""
    rnd, tr, held, said = np.random.RandomState(seed), pt.Tracker(), None, []
    t = 0.0
    while t < seconds:
        img, found, deep, whom = scene(people, t, rnd, **how)
        faces = [(p.face, p.face, [f["box"][0] * W / 100 + f["box"][2] * W / 400, f["box"][1] * H / 100 + 2, f["box"][2] * W / 200, 20]) for f, p in zip(found, whom) if p.face and p.shows(t)]
        seen = pt.looks(img, found, LENS, deep, None, faces)
        whose = {}
        for l in seen:
            k = min(range(len(found)), key=lambda k: abs(found[k]["box"][0] * W / 100 - l.box[0]) + abs(found[k]["box"][2] * W / 100 - l.box[2]))
            whose[id(l)] = whom[k]
        tr.take(100 + t, seen)
        if held is None and t >= start:
            held = next((x for x in tr.tracks if whose.get(id(x.look)) is people[target]), None)
            tr.hold = held
        elif held is not None:
            now = held.last == 100 + t
            said.append(None if not now or held.doubt_at is not None else whose[id(held.look)] is people[target])
        t += 0.2 + 0.1 * rnd.rand()
    return said, tr, held


def tell(rows):
    wrong, right, whole = sum(r.count(False) for r in rows), sum(r.count(True) for r in rows), sum(len(r) for r in rows)
    return "%d wrong looks, %d%% sure, %d of %d ended on the right one" % (wrong, 100 * right / whole, sum(True in r[-8:] and False not in r[-8:] for r in rows), len(rows))


JOB = [None]


def _job(k):
    cv2.setNumThreads(1)
    return JOB[0](k)


def times(job, n=20):
    """job(0) to job(n - 1), four at a time."""
    JOB[0] = job
    pool = multiprocessing.get_context("fork").Pool(4)
    try:
        return pool.map(_job, range(n))
    finally:
        pool.terminate()


good = lambda rows: not any(False in r for r in rows) and all(True in r[-8:] for r in rows)
safe = lambda rows: not any(False in r for r in rows)


def cross(k, colors=((RED, JEANS), (BLUE, BLACK))):
    """Two walk past each other, one nearer than the other."""
    r = np.random.RandomState(k)
    v, a, b, side = 0.5 + 0.7 * r.rand(), 2.0 + 0.5 * r.rand(), 2.9 + 0.9 * r.rand(), r.choice((-1, 1))
    if r.rand() < 0.5:
        a, b = b, a
    go = lambda s, y: (lambda t: (s * max(-1.1, min(1.1, 1.1 - v * max(0, t - 2))), y))
    return [Person(colors[0][0], colors[0][1], go(side, a)), Person(colors[1][0], colors[1][1], go(-side, b))]


rows = times(lambda k: run(cross(k), 8, k)[0])
print("crossing:", tell(rows))
check("two people cross, 20 times: always the right one", good(rows), tell(rows))
rows = times(lambda k: run(cross(k, ((RED, JEANS), (GREEN, JEANS))), 8, 40 + k)[0])
print("crossing in the same trousers:", tell(rows))
check("the same with the same trousers", good(rows), tell(rows))
rows = times(lambda k: run(cross(k), 8, 60 + k, depth_works=False)[0])
print("crossing without the depth camera:", tell(rows))
check("without the depth camera never the wrong one", safe(rows), tell(rows))


def meet(k):
    """They walk up to each other, stop side by side and go back or go on: only the place can't tell which."""
    r = np.random.RandomState(200 + k)
    on = 1 if r.rand() < 0.5 else -1
    def way(s, y):
        def f(t):
            if t < 2: return s * 1.1, y
            if t < 4: return s * (1.1 - (t - 2) * 0.5), y
            if t < 5: return s * 0.1, y
            return s * (0.1 + on * min(1.0, (t - 5) * 0.6)), y
        return f
    return [way(1, 2.4), way(-1, 3.0)]


ways = [meet(k) for k in range(20)]
rows = times(lambda k: run([Person(RED, JEANS, ways[k][0]), Person(BLUE, BLACK, ways[k][1])], 9, 80 + k)[0])
print("meeting and parting:", tell(rows))
check("two meet, one hides the other, and they go back or on: the right one", good(rows), tell(rows))
got = times(lambda k: run([Person(BLACK, JEANS, ways[k][0]), Person(BLACK, JEANS, ways[k][1])], 9, 120 + k))
rows, ends = [g[0] for g in got], [g[2].doubt_at is not None for g in got]
print("the same, dressed alike:", tell(rows), "| not sure at the end: %d" % sum(ends))
check("dressed alike he says that he isn't sure, and never picks the likelier one", safe(rows) and all(ends), (tell(rows), sum(ends)))


def turning(k):
    p = Person(BLUE, TAN, lambda t: (0.5 * math.sin(t * 0.8), 2.5 + 0.6 * math.sin(t * 0.5 + k)))
    p.turns = lambda t: t * 1.2
    return [p, Person(BLACK, JEANS, lambda t: (-1.2, 3.4))]


rows = times(lambda k: run(turning(k), 9, 160 + k)[0])
print("turning:", tell(rows))
check("somebody turns around and walks about: the same one", good(rows), tell(rows))


def leaves(k, gone=3.0, back=True, other=(BLUE, BLACK)):
    """He walks out to the side. Then he comes back, or somebody else comes from there."""
    def f(t):
        if t < 2: return 0.3, 2.5
        if t < 4: return 0.3 + (t - 2) * 1.1, 2.5
        if t < 4 + gone or not back: return None
        return max(0.2, 2.5 - (t - 4 - gone) * 1.0), 2.5
    stranger = lambda t: None if t < 5.2 else (max(0.0, 2.5 - (t - 5.2) * 1.0), 2.8)
    return [Person(RED, JEANS, f)] + ([] if back else [Person(other[0], other[1], stranger)])


rows = times(lambda k: run(leaves(k), 11, 200 + k)[0])
print("away for 4 seconds:", tell(rows))
check("he is taken up again when he comes back soon", good(rows), tell(rows))
got = times(lambda k: run(leaves(k, back=False), 11, 240 + k))
check("somebody else who comes instead is not taken for him", safe([g[0] for g in got]) and all(g[2].last < 105.5 for g in got), tell([g[0] for g in got]))
got = times(lambda k: run(leaves(k, gone=9.0), 18, 280 + k))
check("away for longer, his clothes alone are not enough", all(g[2].last < 106 and len(g[1].here(118)) == 1 for g in got), [(g[2].last, len(g[1].here(118))) for g in got][:4])



def face_later(k):
    ps = leaves(k, gone=9.0)
    ps[0].face, ps[0].shows = "p1", lambda t: t < 2 or t > 15
    return [[t.name for t in run(ps, 18, 320 + k)[1].here(118)]]


got = times(face_later)
check("a face that he knows brings the name back", all(g == [["p1"]] for g in got), got[:4])

# He is driven meanwhile
tr = pt.Tracker()
for i in range(20):
    h = 0.04 * i
    tr.take(i * 0.2, [pt.Look([0, 0, 9, 9], (3 * math.sin(-h), 3 * math.cos(-h)))], (0.0, 0.0, h))
check("he turns, and the place on the floor stays", len(tr.tracks) == 1 and abs(tr.tracks[0].at[0]) < 0.05 and abs(tr.tracks[0].at[1] - 3) < 0.05, [t.at for t in tr.tracks])

# How far
rnd = np.random.RandomState(5)
wrong = {}
for how in ("depth", "laser", "picture"):
    for d in (1.5, 2.5, 3.5):
        img, found, deep, _ = scene([Person(RED, JEANS, lambda t: (0.3, d))], 0, rnd, miss=0)
        beams = np.array([[0.3 + v, d, 0.3] for v in (-0.12, -0.1, -0.08, 0.08, 0.1, 0.12)] + [[-1, 1, 0.3]] * 5)
        l = pt.looks(img, found, LENS, deep if how == "depth" else None, beams if how == "laser" else None)[0]
        wrong[how, d] = abs(math.hypot(*l.at) - math.hypot(0.3, d)), l.how
check("the distance: within 6 inches by the depth camera and the laser scanner", all(v[0] < 0.16 and v[1].startswith(k[0]) for k, v in wrong.items() if k[0] != "picture"), wrong)
check("and roughly right from the picture alone", all(v[0] < 0.35 * k[1] and v[1] == "picture" for k, v in wrong.items() if k[0] == "picture"), wrong)


# ------------------------------------------------------------- whom, and what is said

class Talk(object):
    def __init__(self, people, known=None, busy=False):
        self.t, self.people, self.rnd, self.asked, self.told, self.says, self.busy = 0.0, people, np.random.RandomState(9), [], [], [], busy
        self.why = None
        self.f = pt.Follow(self.see, self.ask, lambda ref, text, n: self.told.append((ref, text, n)), self.says.append, lambda name: (known or {}).get(name.lower()), clock=lambda: 1000 + self.t, asleep=lambda: False)

    def see(self, now):
        if self.why:
            return self.why
        img, found, deep, whom = scene(self.people, self.t, self.rnd, miss=0)
        faces = [(p.face, p.face, [f["box"][0] * W / 100 + f["box"][2] * W / 400, f["box"][1] * H / 100 + 2, f["box"][2] * W / 200, 20]) for f, p in zip(found, whom) if p.face]
        return 1, img, pt.looks(img, found, LENS, deep, None, faces), (0.0, 0.0, 0.0)

    def ask(self, text, q):
        if self.busy:
            return None
        self.asked.append((text, q))
        return "m%d" % len(self.asked)

    def go(self, seconds):
        end = self.t + seconds
        while self.t < end:
            self.f.tick()
            self.t += 0.25
        return self


still = lambda x, y=2.5: (lambda t: (x, y))
a = Talk([Person(RED, JEANS, still(0.4))])
check("\"follow me\" starts it", "who is in front" in (a.f.chat("Twisty, follow me!") or "") and a.f.on)
a.go(5)
check("one person whose face he doesn't know: he asks with a photo", len(a.asked) == 1 and "Is this you" in a.asked[0][0] and a.f.track is None, a.asked)
q = a.asked[0][1]["id"]
shot = cv2.imdecode(np.frombuffer(a.f.photo(q, 0), np.uint8), 1)
check("the photo shows that person", shot is not None and shot[shot.shape[0] // 2 - 20, shot.shape[1] // 2, 2] > 120, shot is not None and shot.shape)
said = a.f.chat("yes")
check("\"yes\" and he keeps to them", "7 feet" in said and "only watch" in said and "right" not in said and a.f.track is not None and a.told == [("m1", "This one.", 0)], (said, a.told))
a.go(2)
s = a.f.state()
check("the page gets the distance and how sure he is", s["on"] and s["seen"] and abs(s["feet"] - 8.3 + pt.simulator.shape()[0] / pt.FOOT) < 0.6 and s["sure"] > 90 and not s["unsure"], s)
check("and a picture with the box", cv2.imdecode(np.frombuffer(a.f.picture(), np.uint8), 1).shape[1] == 480)
check("\"who are you following\"", "7 feet" in (a.f.chat("who are you following?") or ""), a.f.chat("who are you following?"))
check("\"stop following me\"", "don't follow you" in a.f.chat("stop following me") and not a.f.on and a.f.picture() is None)
check("then a yes is not for him", a.f.chat("yes") is None and a.f.chat("the left one") is None)
check("other sentences are not for him either", all(a.f.chat(t) is None for t in ("follow the wall", "do you follow", "what follows me home", "follow the recipe", "drive forward", "no", "I follow you on the web")))

a = Talk([Person(RED, JEANS, still(-0.8)), Person(BLUE, BLACK, still(0.8)), Person(GREEN, TAN, still(0.0, 3.2))])
a.f.chat("follow me")
a.go(5)
check("several people: he asks who, with a photo of each from left to right", len(a.asked) == 1 and a.asked[0][1]["n"] == 3 and "Who should I follow" in a.asked[0][0], a.asked)
tint = [cv2.imdecode(np.frombuffer(a.f.photo(a.asked[0][1]["id"], k), np.uint8), 1)[60:90].mean((0, 1)).argmax() for k in range(3)]
check("in the right order", tint == [2, 1, 0], tint)
check("\"yes\" is no answer to that", a.f.chat("yes") is None and a.f.open)
said = a.f.chat("the one on the right")
check("\"the one on the right\"", "right" in said and a.f.track.at[0] > 0.5, said)
a.f.chat("follow me"); a.go(5); a.f.chat("the second one")
check("asked again, \"the second one\"", abs(a.f.track.at[0]) < 0.3, a.f.track.at)
a.f.chat("follow me"); a.go(5)
said = a.f.answer(a.asked[-1][1]["id"], 0)
check("or a tap on the photo", a.f.track.at[0] < -0.5 and "left" in said, said)
check("a tap on an old question does nothing", "no longer open" in a.f.answer(a.asked[0][1]["id"], 1) and a.f.track.at[0] < -0.5)

a = Talk([Person(RED, JEANS, still(0.0), face="Dana")], known={"dana": ("Dana", "Dana")})
a.f.chat("follow me")
a.go(4)
check("one person whose face he knows: no question", not a.asked and a.f.track is not None and "Dana" in a.says[0], (a.asked, a.says))
a = Talk([Person(RED, JEANS, still(-0.6)), Person(BLUE, JEANS, still(0.6), face="Dana")], known={"dana": ("Dana", "Dana")})
check("\"follow Dana\"", "Dana's face" in a.f.chat("follow Dana"))
a.go(3)
check("he takes the one with that face", a.f.track is not None and a.f.track.at[0] > 0.3 and not a.asked, a.says)
check("a name that he doesn't know is not for him", a.f.chat("follow Zorro") is None)

a = Talk([Person(RED, JEANS, still(0.0))])
a.f.chat("follow me"); a.go(5); a.f.chat("no")
a.go(4)
check("\"no\": he doesn't ask about the same person again", len(a.asked) == 1 and a.f.track is None and a.f.on, a.asked)
a.f.chat("cancel")

a = Talk([])
a.f.chat("follow me"); a.go(8)
check("nobody there: he says so once", len(a.says) == 1 and "stand in front" in a.says[0], a.says)
a.go(60)
check("and gives up after a minute", not a.f.on and len(a.says) == 2, a.says)

a = Talk([Person(RED, JEANS, lambda t: (0.0, 2.5) if t < 7 or t > 20 else None)])
a.f.chat("follow me"); a.go(5); a.f.chat("yes"); a.go(5)
s = a.f.state()
check("out of sight: he says so", not s["seen"] and "don't see you" in s["say"] and s["sure"] < 70, s)
a.go(14)
check("back after a while: he asks whether it is still the same person", len(a.asked) == 2 and "Is this you?" in a.asked[1][0], a.asked)
a.f.chat("yes"); a.go(1)
check("yes, and he goes on", a.f.state()["seen"] and a.f.state()["sure"] > 90, a.f.state())
a = Talk([Person(RED, JEANS, lambda t: (0.0, 2.5) if t < 7 else None), Person(BLUE, BLACK, lambda t: (0.2, 2.5) if t > 12 else None)])
a.f.chat("follow me"); a.go(5); a.f.chat("yes"); a.go(20)
check("somebody in other clothes: he doesn't even ask", len(a.asked) == 1 and not a.f.state()["seen"], a.asked)
a.go(60)
check("and gives up", not a.f.on and "lost sight" in a.says[-1], a.says)

w1, w2 = ways[0]
a = Talk([Person(BLACK, JEANS, lambda t: w1(max(0, t - 6))), Person(BLACK, JEANS, lambda t: w2(max(0, t - 6)))])
a.f.chat("follow me"); a.go(5); a.f.chat("the left one"); a.go(12)
check("two dressed alike have met: he asks which one, with both photos", len(a.asked) == 2 and a.asked[1][1]["n"] == 2 and "Which one" in a.asked[1][0], a.asked)
a.f.chat("the right one"); a.go(1)
check("and the answer settles it", a.f.track.at[0] > 0.3 and not a.f.state()["unsure"] and a.f.state()["sure"] > 90, a.f.state())

a = Talk([Person(BLACK, JEANS, lambda t: w1(max(0, t - 6))), Person(BLACK, JEANS, lambda t: w2(max(0, t - 6)))])
a.f.chat("follow me"); a.go(5.5)
a.go(5)
said = a.f.chat("the left one")
check("they passed each other before the answer: he doesn't take it", "ask again" in said and a.f.track is None, said)
a.go(6)
check("he asks again", len(a.asked) == 2 and a.f.open is not None, a.asked)

a = Talk([Person(RED, JEANS, still(0.0))], busy=True)
a.f.chat("follow me"); a.go(6)
check("he can't ask now: the question waits", a.f.open is None and a.f.on)
a.busy = False; a.go(1)
check("and comes when he can", a.f.open is not None and len(a.asked) == 1)
a.go(pt.ASK_S + 2)
check("no answer: he stops", not a.f.on and a.told[-1][2] is None)
a = Talk([Person(RED, JEANS, still(0.0))])
a.f.chat("follow me")
a.f.starting, a.t = True, 70.0
check("the detector still starts: he says so", "still starting" in a.f.state()["say"], a.f.state())
a.f.starting = False
a.go(5)
check("and that time doesn't count", a.f.on and len(a.asked) == 1 and not a.says, a.says)
a = Talk([]); a.why = "my camera gives no picture"
a.f.chat("follow me"); a.go(2)
check("no camera: he says why", "gives no picture" in a.f.state()["say"], a.f.state())
a.go(62)
check("and stops", not a.f.on and "gives no picture" in a.says[-1], a.says)

print("\n%d passed, %d failed" % (results.count(True), results.count(False)))
sys.exit(0 if all(results) else 1)
