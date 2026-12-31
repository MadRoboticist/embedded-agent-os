#!/usr/bin/env python3
"""Exploring on his own: he goes wherever he hasn't looked yet, until nothing is left that he can get to.

Again and again he works out from his map (solid.py) which floor he has seen to be free, and where that ends without a wall or a thing. Such an
edge is worth a look. He drives to a place from where he sees across it (drive_to.py), and where he is far from every place at which he has
photographed all around, he turns once around there (around.py). When no edge is left he goes to what still lies far from any such place.

He keeps to these rules:
  - he drives only over floor that he has seen to be free. What nobody has looked at counts as a wall (fence()), for this and for every look on the way
  - he goes no farther than FAR_M from where he began. An open garage door would lead him out to the street
  - without a floor camera (floor_cam.py) he doesn't begin: the scanner looks over low things
  - whatever stops him ends all of it: Stop, E-stop, "Twisty stop", somebody who takes over. He never goes on by himself after that
  - when he isn't sure where he is, or is suddenly somewhere else on his map, or FAILS drives in a row didn't get there, he stops and says so
How he drives, slows down and stops for things is drive_to.py's part, and just the same as on the way to a spot that somebody tapped.

He can't see a drop, such as stairs: the laser scanner looks across it. And only in the simulator may he do this so far, see allowed().
Python 3.6 compatible. Metres, on his map. Test: test_explore.py
"""
import heapq
import math
import os
import threading
import time

try:
    import numpy as np
except ImportError:
    np = None

import drive_to
import simulator
import solid
import stitch

ON_ROBOT = False            # the real one has to show first that he stops for what stands in his way
CELL = 0.2
FAR_M = 8.0                 # from where he began, about 26 feet
LOW_M, HIGH_M = 0.05, 1.3   # a beam at such a height tells that the floor there is free
WALL_M = 0.35               # so close to what stands somewhere the scanner can't tell whether it is free, and it needn't
LEAST = 3                   # an edge of fewer cells is too narrow for him
SEE_M, SEE_FAR_M = 2.4, 4.5 # from so near he looks across an edge, or from so far where there is no better place
BEYOND_M = 1.2              # and so far behind it lies what he hopes to see
SPARE_M = 0.08              # room beside him where he is going to stand
ROUND_M = 3.0               # so far a turn with photos all around reaches
TURNED_M, TURNED = 0.7, 9   # photos so close together that look in so many of 12 directions are such a turn
AGAIN_M = 0.6               # what he has tried is not tried again so close to it
TRIES = 3                   # and an edge not more often, wherever he looks at it from
NEW_M2 = 1.5                # less than that is not worth another turn
GREW_M2 = 0.5               # an edge that showed him less than that counts as tried twice: gaps between things on a shelf have edges, too
FAILS = 4
BACK_M = 0.6                # so far he backs up from something that he stopped in front of, to have room to turn
LEG_S, MOST_S = 240.0, 3600.0
TAKES_S = 20.0              # so long he waits for a photo where he has come to
STEPS = [(a, b, math.hypot(a, b)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]


def allowed():
    """None, or why he may not."""
    if ON_ROBOT or os.environ.get("AGENT_SIM_FROM"):
        return None
    return "Exploring on his own only works in Sim for now. The real robot has to show first that he stops for things in his way."


def _beside(m):
    """Which cells have one of m beside them, also across a corner."""
    p = np.pad(m, 1, mode="constant")
    out = np.zeros_like(m)
    for a, b, _ in STEPS:
        out |= p[1 + a:p.shape[0] - 1 + a, 1 + b:p.shape[1] - 1 + b]
    return out


def _least(p, q):
    """How far each place of p is from the nearest one of q."""
    out = np.full(len(p), 99.0)
    if len(q):
        for i in range(0, len(p), 500):
            some = p[i:i + 500]
            out[i:i + 500] = np.sqrt(((some[:, None] - q[None]) ** 2).sum(2).min(1))
    return out


def points(things):
    """Places on the outline and inside of what stands somewhere, close together."""
    out = []
    for t in things:
        if t.get("dot"):
            out.append((t["x"], t["y"]))
            continue
        n, m = max(1, int(math.ceil(t["w"] / 0.15))), max(1, int(math.ceil(t["l"] / 0.15)))
        a, b = np.meshgrid(np.linspace(-t["w"] / 2, t["w"] / 2, n + 1), np.linspace(-t["l"] / 2, t["l"] / 2, m + 1))
        out += stitch.where((t["x"], t["y"], t.get("turn", 0.0)), np.column_stack([a.ravel(), b.ravel()])).tolist()
    return np.array(out, float).reshape(-1, 2)


class Floor(object):
    """What he knows of the floor within far of the place where he began."""

    def __init__(self, free, stood, things, pose, begin, far=None):
        """free(places) -> which of them were seen to be free. stood: places where he has stood himself. things: as for planner.py"""
        far = far or FAR_M
        n = int(math.ceil(far / CELL)) + 1
        self.low = np.floor(np.array(begin[:2], float) / CELL).astype(int) - n
        side = 2 * n + 1
        ij = np.stack(np.meshgrid(np.arange(side), np.arange(side), indexing="ij"), 2)
        self.at = (ij + self.low + 0.5) * CELL
        flat = self.at.reshape(-1, 2)
        within = (np.hypot(flat[:, 0] - begin[0], flat[:, 1] - begin[1]) < far)
        known = np.zeros(len(flat), bool)
        known[within] = free(flat[within])
        known = known.reshape(side, side)
        for a, b in (np.floor(np.asarray(stood, float).reshape(-1, 2) / CELL).astype(int) - self.low).tolist():
            if 0 <= a < side and 0 <= b < side:
                known[a, b] = True
        some = points(things)
        wall = _least(flat, some).reshape(side, side)
        # Unknown is what is neither seen nor close to something that stands there. A single gap between what was seen is none
        p = np.pad(known | (wall < WALL_M), 1, mode="constant").astype(int)
        around = sum(p[1 + a:side + 1 + a, 1 + b:side + 1 + b] for a, b, _ in STEPS)
        self.known, self.wall, self.side = known, wall, side
        self.dark = ~known & (wall >= WALL_M) & (around < 7)
        self.edge = known & _beside(self.dark & within.reshape(side, side))
        self.fenced = self.dark & _beside(known | (wall < WALL_M))
        half = simulator.shape()[2] + SPARE_M
        shut = _least(flat, self.at[self.fenced]).reshape(side, side)
        self.stands = known & (wall > half) & (shut > half + CELL / 2)
        self.room = np.minimum(wall, shut - CELL / 2)
        self.cost = self._ways(pose)

    def _ways(self, pose):
        """How far it is to every place where he can stand, 99 where he can't get."""
        cost, here = np.full((self.side, self.side), 99.0), np.hypot(self.at[..., 0] - pose[0], self.at[..., 1] - pose[1])
        queue = [(float(here[i, j]), int(i), int(j)) for i, j in np.argwhere(self.stands & (here < 0.7))]
        for d, i, j in queue:
            cost[i, j] = d
        heapq.heapify(queue)
        while queue:
            d, i, j = heapq.heappop(queue)
            if d > cost[i, j]:
                continue
            for a, b, f in STEPS:
                p, q = i + a, j + b
                if 0 <= p < self.side and 0 <= q < self.side and self.stands[p, q] and d + f * CELL < cost[p, q]:
                    cost[p, q] = d + f * CELL
                    heapq.heappush(queue, (d + f * CELL, p, q))
        return cost

    def fence(self):
        """What nobody has looked at, as things for planner.py: he may not go there."""
        return [{"name": "floor that he hasn't seen", "x": x, "y": y, "w": CELL, "l": CELL, "h": 1.0, "turn": 0.0, "dot": True, "by": "fence"} for x, y in self.at[self.fenced].tolist()]

    def sees(self, a, b):
        """Whether nothing stands between two places."""
        n = max(2, int(math.hypot(b[0] - a[0], b[1] - a[1]) / 0.1))
        p = np.array(a) + (np.array(b) - np.array(a)) * np.linspace(0, 1, n)[:, None]
        ij = np.floor(p / CELL).astype(int) - self.low
        ij = ij[((ij >= 0) & (ij < self.side)).all(1)]
        return bool((self.wall[ij[:, 0], ij[:, 1]] > CELL * 0.71).all())

    def edges(self):
        """The edges that hang together: [their places], the longest first."""
        left, out = set(map(tuple, np.argwhere(self.edge).tolist())), []
        while left:
            todo = [left.pop()]
            lump = list(todo)
            while todo:
                i, j = todo.pop()
                for a, b, _ in STEPS:
                    k = i + a, j + b
                    if k in left:
                        left.remove(k)
                        todo.append(k)
                        lump.append(k)
            if len(lump) >= LEAST:
                out.append(np.array([self.at[k] for k in lump]))
        return sorted(out, key=lambda e: -len(e))

    def looks(self, tried=()):
        """Where to go to look across an edge, the best first: [(worth, place to stand, the middle of the edge)]
        tried: [(where he stood, the middle of the edge)]"""
        out, reach = [], self.cost < 99
        places, cost, tight = self.at[reach], self.cost[reach], self.room[reach] <= self._turning()
        dark = self.at[self.dark]
        for edge in self.edges():
            for part in self._parts(edge):
                middle = part[np.hypot(*(part - part.mean(0)).T).argmin()]
                was = [p for p, e in tried if math.hypot(middle[0] - e[0], middle[1] - e[1]) < AGAIN_M]
                beyond = dark[_least(dark, part) < BEYOND_M]
                if not len(places) or len(was) >= TRIES or len(beyond) * CELL ** 2 < GREW_M2:
                    continue
                far = np.hypot(places[:, 0] - middle[0], places[:, 1] - middle[1])
                # Close to it, and not in a doorway: there he couldn't turn, and stands in the way of everybody
                ok = (far < SEE_FAR_M) & (cost > 2 * CELL) & np.array([True] * len(places) if not was else _least(places, np.array(was)) > AGAIN_M)
                price = cost + 1.5 * far + 10.0 * tight + 5.0 * (far > SEE_M)
                some, best = beyond[::max(1, len(beyond) // 12)], None
                for k in [k for k in np.argsort(price) if ok[k]][::3][:30]:
                    # What lies behind the edge must be in sight from there. In the shadow of a thing it isn't, however near he comes to it
                    new = len(beyond) * CELL ** 2 * sum(math.hypot(b[0] - places[k][0], b[1] - places[k][1]) < solid.SEEN_M and self.sees(places[k], b) for b in some) / len(some)
                    worth = new / (2.0 + cost[k]) * (0.3 if tight[k] else 1.0)
                    if new >= GREW_M2 and (best is None or worth > best[0]):
                        best = float(worth), tuple(places[k].tolist()), tuple(middle.tolist())
                if best:
                    out.append(best)
        return sorted(out, reverse=True)

    @staticmethod
    def _turning():
        """So much room he needs around him to turn on the spot."""
        front, back, half = simulator.shape()
        return math.hypot(max(front, back), half) + SPARE_M

    @staticmethod
    def _parts(edge, long=3.0):
        """A long edge in pieces, for he can't see all of it from one place."""
        spread = np.ptp(edge, 0)
        n = int(math.ceil(spread.max() / long))
        if n <= 1:
            return [edge]
        order = edge[edge[:, int(spread.argmax())].argsort()]
        return [p for p in np.array_split(order, n) if len(p) >= LEAST]

    def far_from(self, rounds, tried=()):
        """Where to turn once around, the best first: [(worth, place, place)]. rounds: where he has done that."""
        reach = self.cost < 99
        new = self.known & (_least(self.at.reshape(-1, 2), np.array(rounds, float).reshape(-1, 2)).reshape(self.side, self.side) > ROUND_M)
        new, out = self.at[new & reach], []
        if len(new) * CELL ** 2 < NEW_M2:
            return []
        ok = reach & (self.room > self._turning())
        for p, c in zip(self.at[ok], self.cost[ok]):
            if any(math.hypot(p[0] - x, p[1] - y) < AGAIN_M for (x, y), _ in tried):
                continue
            n = (np.hypot(new[:, 0] - p[0], new[:, 1] - p[1]) < ROUND_M).sum() * CELL ** 2
            if n >= NEW_M2:
                out.append((n / (3.0 + c), tuple(p.tolist()), tuple(p.tolist())))
        return sorted(out, reverse=True)[:10]


def rounds(views):
    """Where he has photographed all around: [(x, y)]. By the photos, so it is right for an older map, too, and after his map was put right."""
    at = [(v.pose[0], v.pose[1], (v.pose[2] + (math.pi if v.back else 0.0))) for v in views]
    out, left = [], list(at)
    while left:
        x, y, _ = left[0]
        near = [p for p in at if math.hypot(p[0] - x, p[1] - y) < TURNED_M]
        if len(set(int(math.degrees(p[2]) % 360 // 30) for p in near)) >= TURNED:
            out.append((sum(p[0] for p in near) / len(near), sum(p[1] for p in near) / len(near)))
            left = [p for p in left if p not in near]
        else:
            left.pop(0)
    return out


class Ended(Exception):
    """It is over. What to say."""


class Explore(object):
    def __init__(self, service, world, drive, turn, tell=None, clock=time.monotonic):
        """service, world, drive, turn: () -> RobotService, Awareness, DriveTo, Around. tell(text): how it ended."""
        self.service, self.world, self.drive, self.turn, self.tell, self._clock = service, world, drive, turn, tell or (lambda t: None), clock
        self._lock = threading.Lock()
        self._token, self._way, self._halts = None, None, 0
        self.note, self.ended, self.began_at, self.why = "", -1e9, None, ""

    def busy(self):
        return self._token is not None

    def start(self):
        """Returns what is wrong, or None."""
        svc, w, turn = self.service(), self.world(), self.turn()
        why = allowed()
        if why:
            return why
        if svc is None or w is None or w.stitch is None or turn is None or self.drive() is None or np is None:
            return "His map or the robot base is not running."
        with self._lock:
            if self._token is not None:
                return "He is already at it."
            if turn.busy():
                return "He is turning around for his map. Press Stop first, or wait until he is done."
            why = svc.why_blocked()
            if not why and (w.floor_cam is None or not w.floor_cam.on()):       # what is lower than the beam of the laser scanner only that one sees well
                why = "He needs a camera that looks down at the floor for this, or he would run into low things. See Cameras and sensors under Settings."
            if not why and not w.m["mapping"]:
                why = "He may not add to this map now. Turn that on under His map first."
            if not why and w.stitch.views and not w.trusted():
                why = "He isn't sure where he is on this map. Start a new map, or drive him by hand until he recognizes something."
            if why:
                print("[explore] refused: %s" % why)
                return why
            res = svc.begin_way("Exploring")
            self._leaps = self._leap()
            if not res["ok"]:
                return res["error"]
            self._token, self._way, self._halts = object(), res["token"], svc.halts
            self.note, self.why = "He begins to explore.", ""
            token = self._token
        threading.Thread(target=self._run, args=(token,), name="explore", daemon=True).start()
        return None

    def stop(self, note="Stopped exploring."):
        with self._lock:
            token, self._token = self._token, None
            way, self._way = self._way, None
            if token is not None:
                self.note, self.ended = note, self._clock()
                print("[explore] over: %s" % note)
        if token is None:
            return False
        svc, drive, turn = self.service(), self.drive(), self.turn()
        if drive is not None:
            drive.fence = None
            drive.stop()
        if turn is not None:
            turn.stop()
        if svc is not None and way:
            svc.end_way(way)
        return True

    def show(self):
        """For the page, like the way to a spot."""
        way = self.drive().show()["way"] if self.busy() and self.drive() is not None else []
        return {"state": "going" if self.busy() else "", "note": self.note, "way": way, "name": "explore"}

    # ------------------------------------------------------------- the whole of it

    def _run(self, token):
        note = ""
        try:
            note = self._go(token)
        except Ended as e:
            note = str(e)
        except Exception as e:
            print("[explore] %r" % e)
            note = "Something went wrong, so he stopped: %s" % str(e)[:100]
        with self._lock:
            mine = self._token is token
        if mine and self.stop(note or "Stopped exploring.") and note:
            self.tell(note)

    def _leap(self):
        """The last time that he was suddenly somewhere else on his map, see awareness._leap()."""
        return (self.world().m.get("leaps") or [None])[-1]

    def _check(self, token):
        """Raises Ended if anybody or anything has ended it."""
        svc = self.service()
        if self._token is not token:
            raise Ended("")
        if svc.halts != self._halts:
            raise Ended("Stopped exploring.")
        if self._leap() != self._leaps:             # one of the two places is wrong, and with it what he believes to be free
            raise Ended("He stopped exploring, because by a photo he was suddenly somewhere else on his map. Look at the map: one part of it may lie wrong.")
        why = svc.why_blocked()
        if why:
            raise Ended("He stopped exploring. " + why)

    def _hold(self, token):
        """He stands, and the wheels are his. That ends when somebody takes over, which is seen by it."""
        svc = self.service()
        self._check(token)
        res = svc.begin_way("Exploring")
        if not res["ok"]:
            raise Ended("He stopped exploring. " + res["error"])
        with self._lock:
            if self._token is token:
                self._way = res["token"]
                return
        svc.end_way(res["token"])
        raise Ended("")

    def _stand(self, token):
        self._check(token)
        if not self.service().steer(self._way, 0.0, 0.0):
            raise Ended("Stopped exploring. " + self.service().why_ended(self._way))

    def _wait(self, token, test, seconds):
        end = self._clock() + seconds
        while self._clock() < end:
            self._stand(token)
            if test():
                return True
            time.sleep(0.1)
        return False

    def _floor(self, begin):
        """What he knows now. begin: where he began, see _begin()."""
        w = self.world()
        w.solid_things()                                # brings it up to date
        with w.stitch.lock:
            off = w.stitch.unplaced()
            views = [v for v in w.stitch.views if v.n not in off]
        self.drive().free = False
        things, pose = self.drive()._obstacles()
        things = [t for t in things if t.get("by") != "fence"]
        under = np.array(list(solid.Solid._under(views)), float).reshape(-1, 2) * solid.CELL + solid.CELL / 2
        front, back, half = simulator.shape()
        a, b = np.meshgrid(np.linspace(-half, half, 7), np.linspace(-back, front, 11))
        me = stitch.where(pose, np.column_stack([a.ravel(), b.ravel()]))

        def free(p):
            return np.concatenate([w.solid.free(p[i:i + 500], LOW_M, HIGH_M) for i in range(0, len(p), 500)]) if len(p) else np.zeros(0, bool)
        return Floor(free, np.concatenate([under, me]), things, pose, begin or pose), views, pose

    @staticmethod
    def _begin(views, first, pose):
        """Where he began: it goes with a photo of that place, for his map may be put right meanwhile."""
        v = next((v for v in views if v.n == first[0]), None) if first else None
        if v is None:
            return pose
        return stitch.add(v.pose, first[1])

    def _go(self, token):
        w, drive, turn = self.world(), self.drive(), self.turn()
        where, began, fails, tried, turned, legs = w.m["map"], self._clock(), 0, [], [], 0
        missed, first, start, had, came = [], None, w._pose(), None, False
        while True:
            self._stand(token)
            if w.m["map"] not in (where, None) and where is not None:
                raise Ended("He stopped exploring, because another map was opened.")
            where = w.m["map"]
            if w.stitch.views and not w.placed() and not self._wait(token, w.placed, 20.0):
                raise Ended("He stopped exploring, because he isn't sure any more where he is. Drive him by hand until he recognizes something.")
            if self._clock() - began > MOST_S:
                raise Ended("He stopped exploring after an hour. There may be more to see.")
            self.note = "Exploring: he works out where he hasn't looked yet."
            floor, views, pose = self._floor(self._begin([], None, start))
            size = floor.known.sum() * CELL ** 2
            if had is not None and size - had[0] < GREW_M2:
                tried.append(had[1])
            had = None
            if views:
                near = min(views, key=lambda v: math.hypot(v.pose[0] - start[0], v.pose[1] - start[1]))
                if first is None:
                    first = near.n, stitch.sub(near.pose, start)
                start = self._begin(views, first, start)
            done = rounds(views) + turned
            here = min([math.hypot(x - pose[0], y - pose[1]) for x, y in done] or [99.0])
            wants, came = came or here > ROUND_M, False                 # came: he drove here to turn around
            if wants and not any(math.hypot(x - pose[0], y - pose[1]) < AGAIN_M for x, y in turned) and turn._in_the_way(360.0) is None:
                self._around(token, turned)
                continue
            goals = floor.looks(tried)
            to_turn = not goals
            goals = goals or floor.far_from(done, tried)
            if not goals:
                full = len(rounds(views))
                if not legs and not done:
                    raise Ended("He can't explore here: he has no room to turn around or to go anywhere. Move him to an open spot.")
                return "Done exploring: %d photos on his map, from %d place%s all around.%s%s" % (
                    len(w.stitch.views), full, "" if full == 1 else "s", " He couldn't get to %d place%s." % (len(missed), "" if len(missed) == 1 else "s") if missed else "",
                    " He went no farther than %d feet from where he began." % round(FAR_M / simulator.FOOT) if self._cut(floor, start) else "")
            legs += 1
            _, place, edge = goals[0]
            drive.fence = floor.fence()
            print("[explore] leg %d: from %.1f, %.1f to %.1f, %.1f, to see %.1f, %.1f | %d goals, %d photos, %d rounds, %.0f m2 seen" % (
                (legs,) + pose[:2] + place + edge + (len(goals), len(views), len(done), size)))
            tried.append((place, edge))
            if self._drive(token, place):
                fails, had, came = 0, None if to_turn else (size, (place, edge)), to_turn
                at = w._pose()
                self.note = "Exploring: he looks at what is new here."
                self._wait(token, lambda: any(math.hypot(v.pose[0] - at[0], v.pose[1] - at[1]) < 0.4 for v in list(w.stitch.views)) and w._clock() - w._still_since > 2.0, TAKES_S)
                self._wait(token, lambda: False, solid.AGAIN_S)
            else:
                fails += 1
                if not any(math.hypot(x - edge[0], y - edge[1]) < 2 * AGAIN_M for x, y in missed):
                    missed.append(edge)
                if fails < FAILS:
                    self._back_up(token)
                if fails >= FAILS:
                    raise Ended("He stopped exploring, because he couldn't get to %d places in a row. The last time: %s" % (fails, self.why))

    @staticmethod
    def _cut(floor, start):
        """Whether what he saw goes on where he may not go."""
        far = np.hypot(floor.at[..., 0] - start[0], floor.at[..., 1] - start[1])
        return bool((floor.known & (far > FAR_M - 2 * CELL)).sum() >= LEAST)

    def _back_up(self, token):
        """Straight back, over floor that he has just come from, if he has no room to turn where he stopped."""
        why, turn = self.why, self.turn()
        if turn._in_the_way(360.0) is None or not self.world().watches_back():
            return
        floor, _, pose = self._floor(self.world()._pose())
        place = stitch.add(pose, (0.0, -BACK_M, 0.0))
        i, j = np.floor(np.array(place[:2]) / CELL).astype(int) - floor.low
        if floor.known[i, j]:
            self.drive().fence = floor.fence()
            print("[explore] he backs up to have room")
            self._drive(token, place)
        self.why = why

    def _drive(self, token, place):
        """To that place. True if he got there; self.why if not. Raises Ended if somebody stopped him."""
        drive = self.drive()
        self._stand(token)
        try:
            res = drive.plan(place[0], place[1])
            if not res["ok"]:
                self.why = res["error"]
                return False
            self._stand(token)
            res = drive.go()
            if not res["ok"]:
                self._check(token)
                self.why = res["error"]
                return False
            end = self._clock() + LEG_S
            while drive.state == "going":
                self._check(token)
                self.note = "Exploring: he drives to where he hasn't looked yet."
                if drive.free:
                    drive.stop("He stopped, because he isn't sure where he is on his map.")
                    raise Ended("He stopped exploring, because he isn't sure any more where he is. Drive him by hand until he recognizes something.")
                if self._clock() > end:
                    drive.stop("He stopped: it took too long.")
                time.sleep(0.1)
            self.why, how = drive.note, drive.outcome
        except Ended:
            drive.stop()
            raise
        finally:
            drive.fence = None
        if how == "stopped":
            raise Ended(self.why if self.why != "Stopped." else "Stopped exploring.")
        self._hold(token)
        print("[explore] %s: %s" % (how, self.why))
        return how == "done"

    def _around(self, token, turned):
        """Once around on the spot. Raises Ended if somebody stopped him."""
        w, turn = self.world(), self.turn()
        self._stand(token)
        x, y, _ = w._pose()
        turned.append((x, y))                           # whatever comes of it, he doesn't do it again here
        why = turn.start("around")
        if why:
            self._hold(token)
            print("[explore] no turn here: %s" % why)
            return
        try:
            while turn.busy():
                self._check(token)
                self.note = "Exploring: " + turn.note[:1].lower() + turn.note[1:]
                time.sleep(0.1)
        except Ended:
            turn.stop()
            raise
        print("[explore] turned: %s" % turn.note)
        self._hold(token)


EXPLORE = None


def start(service, world, drive=lambda: drive_to.DRIVE, turn=None, tell=None):
    global EXPLORE
    import around
    EXPLORE = Explore(service, world, drive, turn or (lambda: around.AROUND), tell)
    return EXPLORE


def stop():
    if EXPLORE is not None:
        EXPLORE.stop()


def busy():
    return EXPLORE is not None and EXPLORE.busy()
