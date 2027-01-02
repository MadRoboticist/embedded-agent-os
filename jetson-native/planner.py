#!/usr/bin/env python3
"""Finding a way around things, for a robot that is longer than wide and turns on the spot.

route() is an A* search over places and the eight directions he can face, so it knows that he fits through
a door only when he faces it, and that he needs room behind him to turn. The corners it leaves are then
cut where the straight way is free. follow() says how to drive along the result, from where he really is.

It knows only the things it is given. drive_to.py drives the real robot along its routes, and watches on
the way for what was not on the map. Metres and radians as in simulator.py: x right, y forward, headings grow to the right.
"""
import heapq
import math
import os
import re
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

CELL = 0.12
MARGIN = 0.05          # kept free on all sides
HARD = 800             # after so many places he finds out from which ones the goal can be reached at all
EAGER = 1.3            # how much more what is left counts than what is behind him: a little longer a way, found much sooner
LEAST = 0.02           # and of that at least so much from what he stands close to already
MAX_S = 10.0           # then he gives up looking
LONG_S = 90.0          # a look for a way asked from the page, which goes on beside everything else, may take this long (ROBOT_PLAN_S, 10 to 120)
YIELD_S = 0.004        # a look for a way beside everything else lets the other threads run this long every YIELD_EVERY_S
YIELD_EVERY_S = 0.02
CHECK_S = 0.05         # how often it looks whether it was cancelled
NEAR, FAR = 0.12, 0.45     # how far from a thing his front should end up
SLACK = 2.0            # how far outside of everything known a way may lead
SQUARE = 0.3            # side of the squares by which small things are looked up: smaller squares, fewer small things checked, the same answers


def corners(x, y, heading, front, back, half):
    s, c = math.sin(heading), math.cos(heading)
    return [(x + r * c + f * s, y - r * s + f * c)
            for f, r in ((front, half), (front, -half), (-back, -half), (-back, half))]


def overlap(a, b):
    """Whether two convex shapes, given as corner lists, touch."""
    for shape in (a, b):
        for i in range(len(shape)):
            (x1, y1), (x2, y2) = shape[i - 1], shape[i]
            nx, ny = y2 - y1, x1 - x2
            pa = [nx * x + ny * y for x, y in a]
            pb = [nx * x + ny * y for x, y in b]
            if max(pa) <= min(pb) or max(pb) <= min(pa):
                return False
    return True


def turned(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def away(x, y, t):
    """How far a place is from the edge of a thing, 0 inside."""
    dx, dy, k = x - t["x"], y - t["y"], t.get("turn", 0)
    a = abs(dx * math.cos(k) - dy * math.sin(k)) - t["w"] / 2
    b = abs(dx * math.sin(k) + dy * math.cos(k)) - t["l"] / 2
    return math.hypot(max(0.0, a), max(0.0, b))


class Space(object):
    """Where he fits. shape: (front, back, half width) from the middle of his big wheels."""

    def __init__(self, shape, things, start):
        self.shape = [v + MARGIN for v in shape]
        self.reach = math.hypot(max(self.shape[0], self.shape[1]), self.shape[2])
        self.things = things
        self._rects = [corners(t["x"], t["y"], t.get("turn", 0), t["l"] / 2, t["l"] / 2, t["w"] / 2) for t in things]
        # What he already touches, or nearly, must not keep him from leaving. But he may only go away from it, never closer.
        here = corners(start[0], start[1], start[2], *self.shape)
        self._start = start
        self._bare = shape
        body = corners(start[0], start[1], start[2], *shape)
        self._touching = set(i for i, r in enumerate(self._rects) if overlap(here, r))
        self._inside = set(i for i in self._touching if overlap(body, self._rects[i]))       # that can't be: it was measured or placed wrong
        self._near = {}
        # Of small measured pieces there may be hundreds: they count as round, and are looked up by the square they are in
        self._dots, self._large, self._known, self._some, self._sides = {}, [], {}, {}, {}
        for i, t in enumerate(things):
            if t.get("dot"):
                self._dots.setdefault((int(t["x"] // SQUARE), int(t["y"] // SQUARE)), []).append((t["x"], t["y"], t["w"] / 2.0, self._may(t) if i in self._touching else 0.0))
            else:
                self._large.append(i)
        self._wide = int(math.ceil((self.reach + 0.12) / SQUARE))

    def _deep(self, x, y, h, a, b, r):
        """How far a round spot reaches into the room that he needs, 0 or less if it doesn't."""
        s, c, (front, back, half) = math.sin(h), math.cos(h), self.shape
        a, b = a - x, b - y
        f = a * s + b * c
        return min(front + r - f, back + r + f, half + r - abs(a * c - b * s))

    def _may(self, t):
        """How far it may reach in while he leaves: a little farther than now if there is room, else no farther."""
        now = self._deep(self._start[0], self._start[1], self._start[2], t["x"], t["y"], t["w"] / 2.0)
        return max(now + 0.003, min(now + 0.02, MARGIN - LEAST))

    def _close(self, x, y):
        a, b, n = int(x // SQUARE), int(y // SQUARE), self._wide
        some = self._some.get((a, b))
        if some is None:
            some = self._some[(a, b)] = [d for p in range(a - n, a + n + 1) for q in range(b - n, b + n + 1) for d in self._dots.get((p, q), ())]
        r = (self.reach + 0.12) ** 2
        return [d for d in some if (d[0] - x) ** 2 + (d[1] - y) ** 2 < r]

    def _beside(self, x, y):
        """Those of the large things that may be near enough to touch him, for all places in the same square."""
        key = int(x // SQUARE), int(y // SQUARE)
        got = self._sides.get(key)
        if got is None:
            a, b, far = (key[0] + 0.5) * SQUARE, (key[1] + 0.5) * SQUARE, self.reach + 0.03 + SQUARE * 0.71
            got = self._sides[key] = [i for i in self._large if math.hypot(self.things[i]["x"] - a, self.things[i]["y"] - b) < far + math.hypot(self.things[i]["w"], self.things[i]["l"]) / 2]
        return got

    def _around(self, x, y):
        """The things he could touch there, facing any way."""
        key = (int(round(x * 50)), int(round(y * 50)))
        got = self._near.get(key)
        if got is None:
            got = [i for i in self._beside(x, y) if away(x, y, self.things[i]) < self.reach + 0.02]
            dots = self._close(x, y) if self._dots else []
            if math.hypot(x - self._start[0], y - self._start[1]) < 0.4:
                got = [i for i in got if i not in self._inside]
            got = (got, dots) if got or dots else None
            self._near[key] = got
        return got

    def blocked(self, x, y):
        """Whether he doesn't fit there whichever way he faces: something is nearer than he is wide."""
        near = self._around(x, y)
        if not near:
            return False
        half = min(self.shape)
        return any(not may and (a - x) ** 2 + (b - y) ** 2 < (half + r) ** 2 for a, b, r, may in near[1]) or any(
            i not in self._touching and away(x, y, self.things[i]) < half - 0.001 for i in near[0])

    def fits(self, x, y, h):
        near = self._around(x, y)
        if not near:
            return True
        rects, dots = near
        if dots:
            key = round(x, 3), round(y, 3), round(h % (2 * math.pi), 3)
            ok = self._known.get(key)
            if ok is None:
                s, c, (front, back, half) = math.sin(h), math.cos(h), self.shape
                ok = True
                for a, b, r, may in dots:
                    a, b = a - x, b - y
                    f = a * s + b * c
                    if -back - r < f < front + r and -half - r < a * c - b * s < half + r and (
                            not may or min(front + r - f, back + r + f, half + r - abs(a * c - b * s)) > may):
                        ok = False
                        break
                self._known[key] = ok
            if not ok:
                return False
        if not rects:
            return True
        me = corners(x, y, h, *self.shape)
        hit = [i for i in rects if overlap(me, self._rects[i])]
        if hit and all(i in self._touching for i in hit):
            me = corners(x, y, h, *[v + LEAST / 2 for v in self._bare])
            return not any(overlap(me, self._rects[i]) for i in hit)
        return not hit

    def turns(self, x, y, a, b):
        """Whether he can turn there from facing a to facing b, the short way."""
        if not self._around(x, y):
            return True
        d = turned(b - a)
        n = max(1, int(math.ceil(abs(d) / 0.2)))
        return all(self.fits(x, y, a + d * k / n) for k in range(n + 1))

    def drives(self, x1, y1, x2, y2, h):
        n = max(1, int(math.ceil(math.hypot(x2 - x1, y2 - y1) / 0.08)))
        return all(self.fits(x1 + (x2 - x1) * k / n, y1 + (y2 - y1) * k / n, h) for k in range(n + 1))


LOOKED = {}                     # of the last route(): how far he got, for when he gives up looking
JOB = threading.local()         # .job: the Job of the look for a way that is going on in this thread's route(), if it has one


def _job():
    return getattr(JOB, "job", None)


def long_budget():
    """How long a look for a way from the page may take, seconds."""
    try:
        v = float(os.environ.get("ROBOT_PLAN_S", LONG_S))
    except ValueError:
        v = LONG_S
    return max(MAX_S, min(120.0, v))


class Stopped(Exception):
    """The look for a way was cancelled."""


class Job(object):
    """One look for a way: how far it is, and whether it was cancelled.

    fraction: 0 to 1, how far it is, estimated from the closest it has come to the goal against the distance at the start. While it measures
    the distances to the goal (from the goal outwards), the closest place measured so far to where he stands counts the same way. Never goes down.
    beside: it runs beside everything else, so it lets the other threads run now and then."""

    def __init__(self, beside=False, clock=time.time):
        import threading
        self.cancel = threading.Event()
        self.beside, self.clock = beside, clock
        self.began = clock()
        self.fraction, self.places, self.phase = 0.0, 0, "starting"
        self.start_far, self.best = None, None
        self.ended = None
        self._checked = self._yielded = clock()
        self._measure_far = None

    def stop(self):
        self.cancel.set()

    def show(self):
        return {"fraction": round(self.fraction, 3), "percent": int(round(100 * self.fraction)), "places": self.places,
                "seconds": round((self.ended or self.clock()) - self.began, 1), "phase": self.phase,
                "best_m": None if self.best is None else round(self.best, 2), "start_m": None if self.start_far is None else round(self.start_far, 2)}

    def check(self, force=False):
        """Now and then: cancelled? Then Stopped. Lets the other threads run when it works beside them."""
        now = self.clock()
        if not force and now - self._checked < CHECK_S:
            return
        self._checked = now
        if self.cancel.is_set():
            self.phase = "cancelled"
            raise Stopped()
        if self.beside and now - self._yielded >= YIELD_EVERY_S:
            self._yielded = now
            time.sleep(YIELD_S)
            if self.cancel.is_set():
                self.phase = "cancelled"
                raise Stopped()

    def begin(self, start_far):
        if self.start_far is None:
            self.start_far = start_far
        self.phase = "measuring"

    def measured(self, far_to_start):
        """While measuring: the closest to where he stands that the distances have reached."""
        if self._measure_far is None or far_to_start < self._measure_far:
            self._measure_far = far_to_start
            self._part(far_to_start)

    def looked(self, far_to_goal, places):
        self.places = places
        if self.best is None or far_to_goal < self.best:
            self.best = far_to_goal
        self.phase = "looking"
        self._part(far_to_goal)

    def _part(self, far):
        if self.start_far and self.start_far > 0.05:
            self.fraction = max(self.fraction, min(0.99, max(0.0, 1.0 - far / self.start_far)))

    def finish(self, found):
        self.ended = self.clock()
        if found:
            self.fraction = 1.0
        self.phase = "found" if found else "none"


def _tid():
    """The kernel's id of this thread."""
    import threading
    get = getattr(threading, "get_native_id", None)
    if get is not None:
        return get()
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if hasattr(libc, "gettid"):
        return libc.gettid()
    nr = {"aarch64": 178, "x86_64": 186}.get(os.uname()[4])
    return libc.syscall(nr) if nr else None


def lower_priority(nice=10):
    """This thread comes after the others, so that driving and safety loops get the CPU first. Linux only; returns whether it worked."""
    try:
        tid = _tid()
        if not tid:
            return False
        os.setpriority(os.PRIO_PROCESS, tid, nice)
        return os.getpriority(os.PRIO_PROCESS, tid) == nice
    except Exception:
        return False


def route(shape, things, start, target=None, place=None, limit=MAX_S, job=None):
    """The way from start (x, y, heading) to a thing of the list, facing it, or to a place (x, y).
    {"points": [(x, y, back)], "face": heading or None}, or {"why": ...}. back: he drives there backwards."""
    begun = time.time()
    LOOKED.clear()
    LOOKED.update(expanded=0, best=None, start=None, shifts=0)
    was, JOB.job = _job(), job
    try:
        return _route(shape, things, start, target, place, limit, job, begun)
    except Stopped:
        LOOKED["cancelled"] = True
        return {"why": "Stopped looking for a way.", "cancelled": True}
    finally:
        JOB.job = was


def _route(shape, things, start, target, place, limit, job, begun):
    space = Space(shape, things, start)
    goal = (target["x"], target["y"]) if target else place
    LOOKED["start"] = math.hypot(goal[0] - start[0], goal[1] - start[1])
    if job is not None:
        job.begin(LOOKED["start"])
        job.check(True)
    xs = [start[0], goal[0]] + [t["x"] + s * max(t["w"], t["l"]) / 2 for t in things for s in (-1, 1)]
    ys = [start[1], goal[1]] + [t["y"] + s * max(t["w"], t["l"]) / 2 for t in things for s in (-1, 1)]
    low, high = (min(xs) - SLACK, min(ys) - SLACK), (max(xs) + SLACK, max(ys) + SLACK)

    def rest(x, y):
        """At least this far to go."""
        if target:
            return max(0.0, away(x, y, target) - shape[0] - FAR)
        return max(0.0, math.hypot(goal[0] - x, goal[1] - y) - CELL * 0.75)

    def face(x, y):
        """The heading towards the nearest part of the target."""
        k = target.get("turn", 0)
        dx, dy = x - target["x"], y - target["y"]
        a, b = dx * math.cos(k) - dy * math.sin(k), dx * math.sin(k) + dy * math.cos(k)
        a, b = min(target["w"] / 2, max(-target["w"] / 2, a)), min(target["l"] / 2, max(-target["l"] / 2, b))
        px, py = target["x"] + a * math.cos(k) + b * math.sin(k), target["y"] - a * math.sin(k) + b * math.cos(k)
        return math.atan2(px - x, py - y)

    def there(x, y, h):
        if rest(x, y) > 0:
            return False
        if not target:
            return True
        return away(x, y, target) >= shape[0] + NEAR and space.turns(x, y, h, face(x, y))

    if place and not any(space.fits(place[0], place[1], k * math.pi / 8) for k in range(16)):
        if job is not None:
            job.finish(False)
        return {"why": "I don't fit there."}
    # The grid lies along the longest wall or thing, because gaps do too. A door can be hardly wider than
    # he is and fall between two rows of it, so it is shifted a little when no way is found.
    longest = max(things, key=lambda t: max(t["w"], t["l"])) if things else {}
    turn = longest.get("turn", 0.0)
    if longest.get("dot") or max(longest.get("w", 0.0), longest.get("l", 0.0)) < 1.0:
        turn = lines([(t["x"], t["y"]) for t in things if t.get("dot")], turn)
    grid = _Grid(space, start, turn, (low, high), rest, there, goal)
    for shift in (0.0, CELL / 3, CELL * 2 / 3, CELL / 6, CELL / 2, CELL * 5 / 6):
        if job is not None:
            job.check(True)
        if place and grid.shut_in(shift, place):
            continue
        points = _search(grid, shift, begun + limit, target)
        if points == "late":
            if job is not None:
                job.finish(False)
            return {"why": _late()}
        if points:
            points = _shorter(space, points, start[2])
            if job is not None:
                job.finish(True)
            return {"points": points[1:], "face": face(points[-1][0], points[-1][1]) if target else None}
    if job is not None:
        job.finish(False)
    return {"why": "I see no way to get there."}


def _search(grid, shift, until, target):
    """The search of the chosen kind, see planner_kinds.py. ROBOT_PLANNER, default astar: the search below, unchanged."""
    k = os.environ.get("ROBOT_PLANNER", "astar").strip().lower()
    if k in ("", "astar"):
        return grid.search(shift, until, target)
    import planner_kinds
    f = planner_kinds.KINDS.get(k)
    return grid.search(shift, until, target) if f is None else f(grid, shift, until, target)


def _late():
    """Why he stopped looking: how close he got, and how many places he looked at."""
    began, best, n = LOOKED.get("start"), LOOKED.get("best"), LOOKED.get("expanded", 0)
    job = _job()
    if best is None and job is not None and job._measure_far is not None:
        best = job._measure_far          # time ran out while measuring the distances to the goal: how close that came to where he stands
    text = "That is too complicated for me, I found no way in time."
    if began and best is not None and began > 0.05:
        pct = max(0, min(100, int(round(100.0 * (1.0 - best / began)))))
        text += " He got %d%% of the way, %.1f m short, after looking at %d places." % (pct, best, n)
    elif n:
        text += " He looked at %d places." % n
    return text


def lines(spots, else_=0.0):
    """Along which direction most of the small measured pieces lie in rows (radians, 0 to a quarter turn), as they do along walls. His map is
    turned as he stood when he began it, and a door that lies across the grid would seem too narrow for him."""
    if np is None or len(spots) < 20:
        return else_
    p = np.array(spots, float)
    p = p - p.mean(0)

    def rows(a):
        """Many in few rows, seen along that direction and across it."""
        n = 0.0
        for u in (p[:, 0] * math.cos(a) - p[:, 1] * math.sin(a), p[:, 0] * math.sin(a) + p[:, 1] * math.cos(a)):
            u = u / 0.05
            i = np.floor(u).astype(int)
            low, f = i.min(), u - i                         # each counts in the two rows beside it, so it doesn't matter where they begin
            n += ((np.bincount(i - low, 1 - f, i.max() - low + 2) + np.bincount(i - low + 1, f, i.max() - low + 2)) ** 2).sum()
        return n
    best = max((math.radians(2 * k) for k in range(45)), key=rows)
    return max((best + math.radians(0.5 * k) for k in range(-3, 4)), key=rows)


class _Grid(object):
    """States are (i, j, k): a place on the grid and one of eight headings, or (n,): n cells straight ahead
    of where he stands now, for coming out of a place where he can't turn."""

    def __init__(self, space, start, turn, box, rest, there, goal):
        self.space, self.start, self.turn, self.box, self.rest, self.there, self.goal = space, start, turn, box, rest, there, goal
        self.ways = [turn + k * math.pi / 4 for k in range(8)]
        self.steps = [(0, 1), (1, 1), (1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1)]

    def where(self, n):
        x, y, h = self.start
        if len(n) == 1:
            return x + n[0] * CELL * math.sin(h), y + n[0] * CELL * math.cos(h), h
        a, b = n[0] * CELL + self.shift, n[1] * CELL + self.shift
        c, s = math.cos(self.turn), math.sin(self.turn)
        return x + a * c + b * s, y - a * s + b * c, self.ways[n[2]]

    def _next(self, n):
        """(state, price, backwards or None for a turn on the spot, heading while driving)"""
        x, y, h = self.where(n)
        if len(n) == 1:
            yield (n[0] + 1,), CELL, False, h
            yield (n[0] - 1,), CELL * 2.5, True, h
            dx, dy, c, s = x - self.start[0], y - self.start[1], math.cos(self.turn), math.sin(self.turn)
            a, b = int(round((dx * c - dy * s - self.shift) / CELL)), int(round((dx * s + dy * c - self.shift) / CELL))
            for i in range(a - 1, a + 2):
                for j in range(b - 1, b + 2):
                    x2, y2, _ = self.where((i, j, 0))
                    d = math.hypot(x2 - x, y2 - y)
                    go = math.atan2(x2 - x, y2 - y) if d > 0.01 else h
                    if not self.space.turns(x, y, h, go):
                        continue
                    for k in range(8):
                        if abs(turned(self.ways[k] - go)) < 0.8 and self.space.turns(x2, y2, go, self.ways[k]):
                            yield (i, j, k), d + 0.4, False, go
            return
        for d in (1, -1):
            yield (n[0], n[1], (n[2] + d) % 8), 0.25, None, h
        dx, dy = self.steps[n[2]]
        far = CELL * math.hypot(dx, dy)
        yield (n[0] + dx, n[1] + dy, n[2]), far, False, h
        yield (n[0] - dx, n[1] - dy, n[2]), far * 2.5, True, h

    @staticmethod
    def _leads(live, n):
        at, low = live
        i, j = n[0] - low[0], n[1] - low[1]
        return not (0 <= i < at.shape[1] and 0 <= j < at.shape[2]) or at[n[2], i, j]

    def _cell(self, x, y):
        dx, dy, c, s = x - self.start[0], y - self.start[1], math.cos(self.turn), math.sin(self.turn)
        return int(round((dx * c - dy * s - self.shift) / CELL)), int(round((dx * s + dy * c - self.shift) / CELL))

    def _measure(self, target, until, all_=False):
        """How far it is from everywhere to the goal around what stands there, for something round that is as wide as he is. That says which way
        to go, and it is never more than he needs. Worked out from the goal, just as far as he is away and a bit; what lies farther is at
        least as far as the last. False when no way leads to where he stands, None when time is up."""
        self._left, self._least = {}, 0.0
        (x0, y0), (x1, y1) = self.box
        gx, gy = (target["x"], target["y"]) if target else self.goal
        a, b = self._cell(gx, gy)
        n = int(math.ceil(((max(target["w"], target["l"]) + self.space.shape[0] + FAR if target else 0.0) + CELL) / CELL)) + 1
        queue, shut = [], {}
        for i in range(a - n, a + n + 1):
            for j in range(b - n, b + n + 1):
                x, y, _ = self.where((i, j, 0))
                if self.rest(x, y) <= 0 and not self.space.blocked(x, y):
                    queue.append((0.0, i, j))
        heapq.heapify(queue)
        best = dict(((i, j), 0.0) for _, i, j in queue)
        me, end = self._cell(self.start[0], self.start[1]), None
        around = [(p, q, CELL * math.hypot(p, q)) for p, q in self.steps]
        count = 0
        job = _job()
        sx, sy = self.start[0], self.start[1]
        while queue:
            d, i, j = heapq.heappop(queue)
            if d > best[(i, j)]:
                continue
            if end is not None and d > end and not all_:
                self._least = d
                return True
            self._left[(i, j)] = d
            count += 1
            if job is not None:
                x, y, _ = self.where((i, j, 0))
                job.measured(math.hypot(x - sx, y - sy))
                job.check()
            if count % 200 == 0 and time.time() > until:
                return None
            if end is None and abs(i - me[0]) <= 1 and abs(j - me[1]) <= 1:
                end = d + 2.0
            for p, q, far in around:
                m = (i + p, j + q)
                if d + far >= best.get(m, 1e9):
                    continue
                if m not in shut:
                    x, y, _ = self.where(m + (0,))
                    shut[m] = not (x0 <= x <= x1 and y0 <= y <= y1) or self.space.blocked(x, y)
                if not shut[m]:
                    best[m] = d + far
                    heapq.heappush(queue, (d + far,) + m)
        self._least = 1e6                       # all that can be reached is known
        return bool(self._left) and self._reached(me)

    def _reached(self, me):
        """Whether the goal can be reached from beside him, or from a little farther ahead or behind: he may have to come out of a narrow place first."""
        return any(abs(i - me[0]) <= 12 and abs(j - me[1]) <= 12 for i, j in self._left)

    def _live(self):
        """Every place and heading from which he may come to the goal: flooded from there through all that is free, for the whole map at once. Most
        ways that take long to look for don't exist, and this tells it soon. In doubt it says yes: the search then looks closer."""
        if np is None or not self._left:
            return None
        ij = np.array(list(self._left))
        low = ij.min(0) - 2
        w, l = ij.max(0) - low + 3
        base = np.zeros((w, l), bool)
        base[ij[:, 0] - low[0], ij[:, 1] - low[1]] = True
        space, (front, back, half) = self.space, [v - 0.002 for v in self.space.shape]
        spots = [(x, y, r) for some in space._dots.values() for x, y, r, may in some if not may]
        for i in space._large:                  # of large ones points close together
            if i in space._touching:
                continue
            t = space.things[i]
            c, s = math.cos(t.get("turn", 0)), math.sin(t.get("turn", 0))
            na, nb = int(t["w"] / 0.1) + 1, int(t["l"] / 0.1) + 1
            for p in range(na + 1):
                for q in range(nb + 1):
                    a, b = (p / float(na) - 0.5) * t["w"], (q / float(nb) - 0.5) * t["l"]
                    spots.append((t["x"] + a * c + b * s, t["y"] - a * s + b * c, 0.0))
        c, s = math.cos(self.turn), math.sin(self.turn)
        at = np.array(spots, float).reshape(-1, 3)
        dx, dy = at[:, 0] - self.start[0], at[:, 1] - self.start[1]
        a, b, r = (dx * c - dy * s - self.shift) / CELL - low[0], (dx * s + dy * c - self.shift) / CELL - low[1], at[:, 2]      # in cells
        n = int(math.ceil((space.reach + 0.15 + (r.max() if len(r) else 0)) / CELL)) + 1
        ok = (a > -n) & (a < w + n) & (b > -n) & (b < l + n)
        a, b, r = a[ok], b[ok], r[ok]
        p, q = [v.ravel() for v in np.mgrid[-n:n + 1, -n:n + 1]]
        i0, j0 = np.floor(a).astype(int), np.floor(b).astype(int)
        i, j = i0[:, None] + p, j0[:, None] + q
        inside = (i >= 0) & (i < w) & (j >= 0) & (j < l)
        inside &= base[i.clip(0, w - 1), j.clip(0, l - 1)]
        k = np.nonzero(inside)
        side, ahead, r = ((a[k[0]] - i[k]) * CELL).astype(np.float32), ((b[k[0]] - j[k]) * CELL).astype(np.float32), r[k[0]].astype(np.float32)
        flat = (i[k] * l + j[k])

        def free(h, x=0.0, y=0.0):
            """Where he fits facing h (from the grid's own direction), standing beside the middle of the cell by x, y."""
            s, c = math.sin(h), math.cos(h)
            f, o = (side - x) * s + (ahead - y) * c, (side - x) * c - (ahead - y) * s
            hit = (f < front + r) & (f > -back - r) & (np.abs(o) < half + r)
            out = base.copy()
            out.ravel()[flat[hit]] = False
            return out
        fits = [free(m * math.pi / 4) for m in range(8)]
        spin = [np.logical_and.reduce([free((m + v / 4.0) * math.pi / 4) for v in (1, 2, 3)]) for m in range(8)]       # from m to m + 1
        way = []
        for m, (p, q) in enumerate(self.steps):
            v = int(math.ceil(CELL * math.hypot(p, q) / 0.08))
            way.append(np.logical_and.reduce([free(m * math.pi / 4, p * CELL * o / v, q * CELL * o / v) for o in range(1, v)]))         # from here on by (p, q)
        # The flood: a list of places, each step what lies beside the last ones
        fits, spin, way = np.array(fits), np.array(spin), np.array(way)
        live = np.zeros_like(fits)
        for (i, j), d in self._left.items():
            if d <= 0:
                live[:, i - low[0], j - low[1]] = True
        live &= fits
        m, i, j = np.nonzero(live)
        px, py = np.array(self.steps).T
        while len(m):
            new = []
            for m2, i2, j2, go in ((m, i + px[m], j + py[m], way[m, i, j]), (m, i - px[m], j - py[m], way[m, i - px[m], j - py[m]]),
                                   ((m + 1) % 8, i, j, spin[m, i, j]), ((m - 1) % 8, i, j, spin[(m - 1) % 8, i, j])):
                go = go & fits[m2, i2, j2] & ~live[m2, i2, j2]
                m2, i2, j2 = m2[go], i2[go], j2[go]
                live[m2, i2, j2] = True
                new.append((m2, i2, j2))
            m, i, j = [np.concatenate(v) for v in zip(*new)]
        return live, low

    def _ahead(self, n):
        """What is left from there, at least."""
        if len(n) == 3:
            return self._left.get(n[:2], self._least)
        x, y, _ = self.where(n)
        i, j = self._cell(x, y)
        return max(0.0, min(self._left.get((i + p, j + q), self._least) for p in (-1, 0, 1) for q in (-1, 0, 1)) - 1.5 * CELL)

    def search(self, shift, until, target=None):
        """The corners of the way with (x, y, backwards), None when there is none, "late" when time is up."""
        self.shift = shift
        way = self._measure(target, until)
        if not way:
            return "late" if way is None else None
        (x0, y0), (x1, y1) = self.box
        first = (0,)
        cost, came, done = {first: 0.0}, {}, set()
        queue, live = [(0.0, 0.0, first)], None
        job = _job()
        while queue:
            _, g, n = heapq.heappop(queue)
            if n in done:
                continue
            done.add(n)
            x, y, h = self.where(n)
            far = math.hypot(self.goal[0] - x, self.goal[1] - y)
            if LOOKED.get("best") is None or far < LOOKED["best"]:
                LOOKED["best"] = far
            LOOKED["expanded"] = LOOKED.get("expanded", 0) + 1
            if job is not None:
                job.looked(LOOKED["best"], LOOKED["expanded"])
                job.check()
            if self.there(x, y, h):
                return self._corners(n, came)
            if len(done) % 100 == 0 and time.time() > until:
                return "late"
            if len(done) == HARD:
                live = self._live() if self._least >= 1e6 or self._measure(target, until, True) else None
            if live is not None and len(n) == 3 and not self._leads(live, n):
                continue
            for m, price, back, go in self._next(n):
                if m in done or g + price >= cost.get(m, 1e9) or live is not None and len(m) == 3 and not self._leads(live, m):
                    continue
                x2, y2, h2 = self.where(m)
                if not (x0 <= x2 <= x1 and y0 <= y2 <= y1):
                    continue
                if not (self.space.turns(x, y, h, h2) if back is None else self.space.drives(x, y, x2, y2, go)):
                    continue
                left = self._ahead(m)
                if left >= 1e6:
                    continue
                cost[m], came[m] = g + price, (n, back)
                heapq.heappush(queue, (g + price + EAGER * left, g + price, m))
        return None

    def shut_in(self, shift, place, most=600):
        """Whether from that place one gets hardly anywhere: then no way leads there either, and there is no need to go through the whole
        room to find that out. Every move of his can be made the other way round, so this looks from the place."""
        self.shift = shift
        dx, dy, c, s = place[0] - self.start[0], place[1] - self.start[1], math.cos(self.turn), math.sin(self.turn)
        a, b = int(round((dx * c - dy * s - shift) / CELL)), int(round((dx * s + dy * c - shift) / CELL))
        todo = []
        for n in ((i, j, k) for i in (a - 1, a, a + 1) for j in (b - 1, b, b + 1) for k in range(8)):
            x, y, h = self.where(n)
            if self.rest(x, y) <= 0 and self.space.fits(x, y, h):
                todo.append(n)
        seen = set(todo)
        while todo:
            n = todo.pop()
            x, y, h = self.where(n)
            if len(seen) > most or math.hypot(x - self.start[0], y - self.start[1]) < 1.0:
                return False
            for m, _, back, go in self._next(n):
                if m not in seen:
                    x2, y2, h2 = self.where(m)
                    if self.space.turns(x, y, h, h2) if back is None else self.space.drives(x, y, x2, y2, go):
                        seen.add(m)
                        todo.append(m)
        return True

    def _corners(self, n, came):
        points = []
        while n in came:
            before, back = came[n]
            if back is not None:
                points.append(self.where(n)[:2] + (back,))
            n = before
        points.append((self.start[0], self.start[1], False))
        points.reverse()
        out = points[:1]
        for p in points[1:]:
            if len(out) > 1 and p[2] == out[-1][2] and abs(turned(heading(out[-1], p) - heading(out[-2], out[-1]))) < 0.01:
                out.pop()
            out.append(p)
        return out


def heading(a, b):
    """The way he faces while he drives from a to b."""
    return math.atan2(b[0] - a[0], b[1] - a[1]) + (math.pi if b[2] else 0.0)


def _shorter(space, points, h):
    """Leave out corners where he can drive straight to a later one."""
    out, i = [points[0]], 0
    while i < len(points) - 1:
        for j in range(len(points) - 1, i, -1):
            b = points[j]
            if j > i + 1 and any(p[2] for p in points[i + 1:j + 1]):
                continue
            k = heading(points[i], b)
            if j == i + 1 or (space.turns(points[i][0], points[i][1], h, k) and space.drives(points[i][0], points[i][1], b[0], b[1], k)
                              and (j == len(points) - 1 or space.turns(b[0], b[1], k, heading(b, points[j + 1])))):
                break
        h = heading(points[i], points[j])
        out.append(points[j])
        i = j
    return out


AIM = 0.1                   # radians, 6 degrees: so far off the line he may set off


def follow(way, pose, top, turn):
    """(forward, turn), -1..1, for now, from where he is. Drops the points he has reached from way["points"].
    None when he is there. top, turn: what 1 means now, in metres and radians a second."""
    x, y, h = pose
    while way["points"]:
        p = way["points"][0]
        dx, dy = p[0] - x, p[1] - y
        d = math.hypot(dx, dy)
        aim = way.setdefault("aim", heading((x, y), p))       # the line he keeps to
        ahead = (dx * math.sin(aim) + dy * math.cos(aim)) * (-1 if p[2] else 1)
        if d < 0.03 or ahead < 0.02:
            way["points"].pop(0)
            way.pop("aim", None)
            for k in ("rolling", "past", "off"):
                way.pop(k, None)
            continue
        off = turned((heading((x, y), p) if d > 0.25 else aim) - h)
        # He goes on aiming only until he looks about there: the rest he steers while he drives. He turns on a little after the stick is let go,
        # so whoever wants it exact turns left and right without end. Once he has turned past it, he is close enough
        way["past"] = way.get("past") or off * way.get("off", off) < 0
        way["off"] = off
        if not way.get("rolling") and abs(off) > (0.3 if way["past"] else AIM):
            return 0.0, _gently(off, turn, 0.06)
        way["rolling"] = abs(off) < 0.35
        go = _gently(ahead, top, 0.05)
        return (-go if p[2] else go), max(-0.5, min(0.5, _gently(off, turn, 0.0)))
    if way.get("face") is not None:
        off = turned(way["face"] - h)
        if abs(off) > 0.04:
            return 0.0, _gently(off, turn, 0.06)
    return None


def _gently(left, top, least):
    """Full speed, and slower for the last bit: he needs a third of a second to stop."""
    if top <= 0:
        return 0.0
    v = min(1.0, max(least / top if top > least else 1.0, abs(left) / 0.6 / top))
    return math.copysign(v, left)


_GO = re.compile(r"^(?:(?:hey |ok |okay )?twisty[, ]+)?(?:please |can you |could you )*(?:go|drive|head|move|roll|navigate|come|get|take yourself)(?: (?:back|over|up|right))*(?: to| towards?) "
                 r"(?:the |my |your |a |an )?([a-z][a-z' -]{1,40}?)(?: please)?$")
_NOT = re.compile(r"^(?:left|right|front|back|side|sleep|bed now|work|me|hell|forward|backwards?|next)\b|\bthen\b|\band\b")


def destination(text):
    """"go to the couch" -> "couch", or None."""
    m = _GO.match(re.sub(r"\s+", " ", str(text or "").lower()).strip().rstrip(".!? "))
    return m.group(1) if m and not _NOT.search(m.group(1)) else None
