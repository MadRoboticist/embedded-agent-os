#!/usr/bin/env python3
"""Finding a way around things, for a robot that is longer than wide and turns on the spot.

route() is an A* search over places and the eight directions he can face, so it knows that he fits through
a door only when he faces it, and that he needs room behind him to turn. The corners it leaves are then
cut where the straight way is free. follow() says how to drive along the result, from where he really is.

It knows only the things it is given. What nobody has told it of, it will run into, so nothing uses it
to move the real robot. Metres and radians as in simulator.py: x right, y forward, headings grow to the right.
"""
import heapq
import math
import re
import time

CELL = 0.12
MARGIN = 0.05          # kept free on all sides
LEAST = 0.02           # and of that at least so much from what he stands close to already
MAX_S = 4.0            # then he gives up looking
NEAR, FAR = 0.12, 0.45     # how far from a thing his front should end up
SLACK = 2.0            # how far outside of everything known a way may lead
SQUARE = 0.5           # side of the squares by which small things are looked up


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
        self._dots, self._large, self._known, self._some = {}, [], {}, {}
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

    def _around(self, x, y):
        """The things he could touch there, facing any way."""
        key = (int(round(x * 50)), int(round(y * 50)))
        got = self._near.get(key)
        if got is None:
            got = [i for i in self._large if away(x, y, self.things[i]) < self.reach + 0.02]
            dots = self._close(x, y) if self._dots else []
            if math.hypot(x - self._start[0], y - self._start[1]) < 0.4:
                got = [i for i in got if i not in self._inside]
            got = (got, dots) if got or dots else None
            self._near[key] = got
        return got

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


def route(shape, things, start, target=None, place=None, limit=MAX_S):
    """The way from start (x, y, heading) to a thing of the list, facing it, or to a place (x, y).
    {"points": [(x, y, back)], "face": heading or None}, or {"why": ...}. back: he drives there backwards."""
    begun = time.time()
    space = Space(shape, things, start)
    goal = (target["x"], target["y"]) if target else place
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
        return {"why": "I don't fit there."}
    # The grid lies along the longest wall or thing, because gaps do too. A door can be hardly wider than
    # he is and fall between two rows of it, so it is shifted a little when no way is found.
    longest = max(things, key=lambda t: max(t["w"], t["l"])) if things else {}
    grid = _Grid(space, start, longest.get("turn", 0.0), (low, high), rest, there)
    for shift in (0.0, CELL / 3, CELL * 2 / 3):
        if place and grid.shut_in(shift, place):
            continue
        points = grid.search(shift, begun + limit)
        if points == "late":
            return {"why": "That is too complicated for me, I found no way in time."}
        if points:
            points = _shorter(space, points, start[2])
            return {"points": points[1:], "face": face(points[-1][0], points[-1][1]) if target else None}
    return {"why": "I see no way to get there."}


class _Grid(object):
    """States are (i, j, k): a place on the grid and one of eight headings, or (n,): n cells straight ahead
    of where he stands now, for coming out of a place where he can't turn."""

    def __init__(self, space, start, turn, box, rest, there):
        self.space, self.start, self.turn, self.box, self.rest, self.there = space, start, turn, box, rest, there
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

    def search(self, shift, until):
        """The corners of the way with (x, y, backwards), None when there is none, "late" when time is up."""
        self.shift = shift
        (x0, y0), (x1, y1) = self.box
        first = (0,)
        cost, came, done = {first: 0.0}, {}, set()
        queue = [(self.rest(self.start[0], self.start[1]), 0.0, first)]
        while queue:
            _, g, n = heapq.heappop(queue)
            if n in done:
                continue
            done.add(n)
            x, y, h = self.where(n)
            if self.there(x, y, h):
                return self._corners(n, came)
            if len(done) % 100 == 0 and time.time() > until:
                return "late"
            for m, price, back, go in self._next(n):
                if m in done or g + price >= cost.get(m, 1e9):
                    continue
                x2, y2, h2 = self.where(m)
                if not (x0 <= x2 <= x1 and y0 <= y2 <= y1):
                    continue
                if not (self.space.turns(x, y, h, h2) if back is None else self.space.drives(x, y, x2, y2, go)):
                    continue
                cost[m], came[m] = g + price, (n, back)
                heapq.heappush(queue, (g + price + self.rest(x2, y2), g + price, m))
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
            way.pop("rolling", None)
            continue
        off = turned((heading((x, y), p) if d > 0.25 else aim) - h)
        if not way.get("rolling") and abs(off) > 0.03:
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


_GO = re.compile(r"^(?:(?:hey |ok |okay )?twisty[, ]+)?(?:please |can you |could you )*(?:go|drive|head|move|roll|navigate|come|get|take yourself)(?: (?:back|over|up|right))*(?: to|towards) "
                 r"(?:the |my |your |a |an )?([a-z][a-z' -]{1,40}?)(?: please)?$")
_NOT = re.compile(r"^(?:left|right|front|back|side|sleep|bed now|work|me|hell|forward|backwards?|next)\b|\bthen\b|\band\b")


def destination(text):
    """"go to the couch" -> "couch", or None."""
    m = _GO.match(re.sub(r"\s+", " ", str(text or "").lower()).strip().rstrip(".!? "))
    return m.group(1) if m and not _NOT.search(m.group(1)) else None
