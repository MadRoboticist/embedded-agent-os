#!/usr/bin/env python3
"""Other ways of looking for a way, beside the A* in planner.py. Chosen with ROBOT_PLANNER, see planner.KINDS.

Every kind uses the same grid, the same moves and the same checks whether he fits (planner.Space.fits, turns, drives), and the same
distances to the goal (_measure). They differ only in the order they look at places, or, for the sampling kinds, in how they join places.

  astar         the A* of planner.py, unchanged (default)
  weighted      weighted A*: what is left counts 2.2 times, so it heads for the goal more greedily. Sooner, maybe a longer way
  hierarchical  coarse to fine: first a way on a grid of twice the cell, then the fine search, which prefers places near that way
  arastar       anytime A* (ARA*): a greedy way first, then better ones with less greed while time is left
  dlite         D* Lite, from the goal backwards. Keeps its search, so that after something new stands in the way it repairs the way
                instead of looking again from scratch
  irrtstar      Informed RRT*: samples places, joins them with his moves, rewires for shorter ways, samples inside the ellipse of the
                way found so far, and smooths the result with the same corner cutting as A*

Python 3.6 compatible.
"""
import heapq
import math
import random
import time

import planner as pl

WEIGHTED = 2.2
ARA_EPS = [2.5, 1.8, 1.3, 1.0]
CORRIDOR_M = 0.6          # hierarchical: the fine search prefers places this close to the coarse way
CORRIDOR = 0.35           # and counts what is left there this much less


def kind():
    import os
    k = os.environ.get("ROBOT_PLANNER", "astar").strip().lower()
    return k if k in KINDS else "astar"


# ---------------------------------------------------------------------------------------------- weighted A*

def weighted(grid, shift, until, target=None, eps=WEIGHTED):
    was = pl.EAGER
    pl.EAGER = eps
    try:
        return grid.search(shift, until, target)
    finally:
        pl.EAGER = was


# ---------------------------------------------------------------------------------------------- shared pieces

def _prepare(grid, shift, until, target):
    grid.shift = shift
    way = grid._measure(target, until)
    if not way:
        return "late" if way is None else None
    return True


def _expand_ok(grid, n, live):
    return not (live is not None and len(n) == 3 and not grid._leads(live, n))


def _steps(grid, n, live, box):
    """The moves from n that he can make: (m, price, back). The same checks as planner._Grid.search."""
    (x0, y0), (x1, y1) = box
    x, y, h = grid.where(n)
    for m, price, back, go in grid._next(n):
        if live is not None and len(m) == 3 and not grid._leads(live, m):
            continue
        x2, y2, h2 = grid.where(m)
        if not (x0 <= x2 <= x1 and y0 <= y2 <= y1):
            continue
        if not (grid.space.turns(x, y, h, h2) if back is None else grid.space.drives(x, y, x2, y2, go)):
            continue
        if grid._ahead(m) >= 1e6:
            continue
        yield m, price, back


def _note(grid, n):
    x, y, h = grid.where(n)
    far = math.hypot(grid.goal[0] - x, grid.goal[1] - y)
    if pl.LOOKED.get("best") is None or far < pl.LOOKED["best"]:
        pl.LOOKED["best"] = far
    pl.LOOKED["expanded"] = pl.LOOKED.get("expanded", 0) + 1
    job = pl._job()
    if job is not None:
        job.looked(pl.LOOKED["best"], pl.LOOKED["expanded"])
        job.check()


# ---------------------------------------------------------------------------------------------- hierarchical

def _coarse(grid, until, target):
    """A way on a grid of twice the cell: states (i, j, k) with i, j even. Moves of two cells, checked all along with drives()."""
    first = (0,)
    cost, came, done = {first: 0.0}, {}, set()
    queue = [(0.0, 0.0, first)]
    (x0, y0), (x1, y1) = grid.box
    while queue:
        _, g, n = heapq.heappop(queue)
        if n in done:
            continue
        done.add(n)
        x, y, h = grid.where(n)
        if grid.there(x, y, h):
            out, m = [], n
            while m in came:
                m = came[m]
                out.append(grid.where(m)[:2])
            return out
        if len(done) % 50 == 0:
            if time.time() > until:
                return None
            job = pl._job()
            if job is not None:
                job.check()
        for m, price, back, go in _coarse_next(grid, n):
            if m in done or g + price >= cost.get(m, 1e9):
                continue
            x2, y2, h2 = grid.where(m)
            if not (x0 <= x2 <= x1 and y0 <= y2 <= y1):
                continue
            if not (grid.space.turns(x, y, h, h2) if back is None else grid.space.drives(x, y, x2, y2, go)):
                continue
            if len(m) == 3 and grid._ahead(m) >= 1e6:
                continue
            cost[m], came[m] = g + price, n
            left = grid._ahead(m) if len(m) == 3 else math.hypot(grid.goal[0] - x2, grid.goal[1] - y2)
            heapq.heappush(queue, (g + price + pl.EAGER * left, g + price, m))
    return None


def _coarse_next(grid, n):
    x, y, h = grid.where(n)
    if len(n) == 1:
        for m, price, back, go in grid._next(n):
            yield m, price, back, go
        return
    for d in (1, -1):
        yield (n[0], n[1], (n[2] + d) % 8), 0.25, None, h
    dx, dy = grid.steps[n[2]]
    far = pl.CELL * math.hypot(dx, dy)
    yield (n[0] + 2 * dx, n[1] + 2 * dy, n[2]), 2 * far, False, h
    yield (n[0] - 2 * dx, n[1] - 2 * dy, n[2]), 2 * far * 2.5, True, h
    yield (n[0] + dx, n[1] + dy, n[2]), far, False, h
    yield (n[0] - dx, n[1] - dy, n[2]), far * 2.5, True, h


def hierarchical(grid, shift, until, target=None):
    if _prepare(grid, shift, until, target) is not True:
        way = grid._measure(target, until)
        return "late" if way is None else None
    t0 = time.time()
    coarse = _coarse(grid, min(until, t0 + max(0.2, 0.25 * (until - t0))), target)
    guide = None
    if coarse:
        guide = coarse + [grid.start[:2]]

    def near_guide(n):
        if not guide or len(n) != 3:
            return False
        x, y, _ = grid.where(n)
        return any(math.hypot(x - p[0], y - p[1]) <= CORRIDOR_M for p in guide)

    (x0, y0), (x1, y1) = grid.box
    first = (0,)
    cost, came, done = {first: 0.0}, {}, set()
    queue, live = [(0.0, 0.0, first)], None
    while queue:
        _, g, n = heapq.heappop(queue)
        if n in done:
            continue
        done.add(n)
        _note(grid, n)
        x, y, h = grid.where(n)
        if grid.there(x, y, h):
            return grid._corners(n, came)
        if len(done) % 100 == 0 and time.time() > until:
            return "late"
        if len(done) == pl.HARD:
            live = grid._live() if grid._least >= 1e6 or grid._measure(target, until, True) else None
        if not _expand_ok(grid, n, live):
            continue
        for m, price, back in _steps(grid, n, live, grid.box):
            if m in done or g + price >= cost.get(m, 1e9):
                continue
            cost[m], came[m] = g + price, (n, back)
            left = grid._ahead(m)
            heapq.heappush(queue, (g + price + pl.EAGER * left * (CORRIDOR if near_guide(m) else 1.0), g + price, m))
    return None


# ---------------------------------------------------------------------------------------------- ARA*

def arastar(grid, shift, until, target=None):
    """Anytime A*: greedy first (eps 2.5), then less greedy, reusing what it knows (ARA*). Returns the best way found when time is up."""
    if _prepare(grid, shift, until, target) is not True:
        way = grid._measure(target, until)
        return "late" if way is None else None
    g = {(0,): 0.0}
    came = {}
    best_goal, best_cost = None, 1e9
    live = None
    expanded = 0
    incons = {}
    for eps in ARA_EPS:
        opened, closed = {}, set()
        queue = []

        def key(n):
            return g.get(n, 1e9) + eps * grid._ahead(n)

        for n in list(opened_start(g)) + list(incons):
            heapq.heappush(queue, (key(n), n))
            opened[n] = g.get(n, 1e9)
        incons = {}
        while queue:
            _, n = heapq.heappop(queue)
            if n in closed or n not in opened:
                continue
            closed.add(n)
            opened.pop(n, None)
            expanded += 1
            _note(grid, n)
            x, y, h = grid.where(n)
            if grid.there(x, y, h):
                if g[n] < best_cost:
                    best_goal, best_cost = n, g[n]
                break
            if expanded % 100 == 0 and time.time() > until:
                return grid._corners(best_goal, came) if best_goal is not None else "late"
            if expanded == pl.HARD:
                live = grid._live() if grid._least >= 1e6 or grid._measure(target, until, True) else None
            if not _expand_ok(grid, n, live):
                continue
            for m, price, back in _steps(grid, n, live, grid.box):
                if g[n] + price < g.get(m, 1e9):
                    g[m], came[m] = g[n] + price, (n, back)
                    if m not in closed:
                        opened[m] = g[m]
                        heapq.heappush(queue, (key(m), m))
                    else:
                        incons[m] = g[m]
        if best_goal is not None and eps == 1.0:
            break
        if time.time() > until:
            break
        # states that were closed and got cheaper are looked at again with the next eps
        for n in closed:
            incons.setdefault(n, g[n])
    if best_goal is not None:
        return grid._corners(best_goal, came)
    return "late" if time.time() > until else None


def opened_start(g):
    return [(0,)]


# ---------------------------------------------------------------------------------------------- D* Lite

class DLite(object):
    """D* Lite on the same grid and moves, looking backwards from the goal. After things change, only the places they touch are
    worked out again."""

    def __init__(self, grid, shift, target=None):
        self.grid, self.shift, self.target = grid, shift, target
        grid.shift = shift
        self.g, self.rhs = {}, {}
        self.queue, self.entry = [], {}
        self.km = 0.0
        self.succ, self.pred = {}, {}
        self.start = (0,)
        self.goals = None
        self.live = None

    def _h(self, a, b):
        xa, ya, _ = self.grid.where(a)
        xb, yb, _ = self.grid.where(b)
        return math.hypot(xa - xb, ya - yb)

    def _key(self, n):
        m = min(self.g.get(n, 1e9), self.rhs.get(n, 1e9))
        return (m + self._h(self.start, n) + self.km, m)

    def _push(self, n):
        k = self._key(n)
        self.entry[n] = k
        heapq.heappush(self.queue, (k, n))

    def _top(self):
        while self.queue:
            k, n = self.queue[0]
            if self.entry.get(n) != k:
                heapq.heappop(self.queue)
                continue
            return k, n
        return None

    def _successors(self, n):
        got = self.succ.get(n)
        if got is None:
            got = self.succ[n] = [(m, price, back) for m, price, back in _steps(self.grid, n, None, self.grid.box)]
        return got

    def _predecessors(self, n):
        # predecessors are known once every neighbour has been expanded; find them by trying the reverse moves
        got = self.pred.get(n)
        if got is None:
            got = []
            for p in self._reverse(n):
                for m, price, back in self._successors(p):
                    if m == n:
                        got.append((p, price, back))
            self.pred[n] = got
        return got

    def _reverse(self, n):
        if len(n) == 1:
            return [(n[0] - 1,), (n[0] + 1,)]
        out = [(n[0], n[1], (n[2] + 1) % 8), (n[0], n[1], (n[2] - 1) % 8)]
        dx, dy = self.grid.steps[n[2]]
        out.append((n[0] - dx, n[1] - dy, n[2]))
        out.append((n[0] + dx, n[1] + dy, n[2]))
        # places on the line straight ahead of where he stands lead onto the grid
        x, y, h = self.grid.where(n)
        sx, sy, sh = self.grid.start
        if math.hypot(x - sx, y - sy) < 3.0:
            for k in range(-25, 26):
                p = (k,)
                px, py, _ = self.grid.where(p)
                if math.hypot(px - x, py - y) < 0.3:
                    out.append(p)
        return out

    def _is_goal(self, n):
        x, y, h = self.grid.where(n)
        return self.grid.there(x, y, h)

    def _update(self, n):
        if not self._is_goal(n):
            self.rhs[n] = min([self.g.get(m, 1e9) + c for m, c, b in self._successors(n)] or [1e9])
        self.entry.pop(n, None)
        if self.g.get(n, 1e9) != self.rhs.get(n, 1e9):
            self._push(n)

    def compute(self, until):
        count = 0
        while True:
            top = self._top()
            if top is None:
                return True
            ks = self._key(self.start)
            if not (top[0] < ks or self.rhs.get(self.start, 1e9) != self.g.get(self.start, 1e9)):
                return True
            k, n = heapq.heappop(self.queue)
            count += 1
            if count % 50 == 0:
                if time.time() > until:
                    return None
                job = pl._job()
                if job is not None:
                    job.check()
            if self.g.get(n, 1e9) == self.rhs.get(n, 1e9):
                continue                      # an old entry of a place that is settled now
            knew = self._key(n)
            if k < knew:
                self._push(n)
            elif self.g.get(n, 1e9) > self.rhs.get(n, 1e9):
                self.g[n] = self.rhs[n]
                for p, c, b in self._predecessors(n):
                    self._update(p)
            else:
                self.g[n] = 1e9
                for p, c, b in self._predecessors(n) + [(n, 0, None)]:
                    self._update(p)

    def path(self):
        if self.g.get(self.start, 1e9) >= 1e9:
            return None
        n, points, seen = self.start, [], set()
        came = {}
        while not self._is_goal(n):
            best = None
            for m, c, b in self._successors(n):
                v = c + self.g.get(m, 1e9)
                if best is None or v < best[0]:
                    best = (v, m, b)
            if best is None or best[0] >= 1e9 or best[1] in seen:
                return None
            seen.add(n)
            came[best[1]] = (n, best[2])
            n = best[1]
        return self.grid._corners(n, came)

    def changed(self):
        """Things changed: forget the moves, and work out again every place whose moves may have changed."""
        old = set(self.succ)
        self.succ, self.pred = {}, {}
        self.grid.space._near.clear()
        self.grid.space._known.clear()
        for n in old:
            self._update(n)


DLITES = {}


def dlite(grid, shift, until, target=None):
    if _prepare(grid, shift, until, target) is not True:
        way = grid._measure(target, until)
        return "late" if way is None else None
    d = DLite(grid, shift, target)
    # every place from which the goal is reached: seed all goal states near the goal
    seeds = []
    gx, gy = grid.goal
    gi, gj = grid._cell(gx, gy)
    r = 8
    for i in range(gi - r, gi + r + 1):
        for j in range(gj - r, gj + r + 1):
            for k in range(8):
                n = (i, j, k)
                x, y, h = grid.where(n)
                if grid.there(x, y, h) and grid.space.fits(x, y, h):
                    seeds.append(n)
    if not seeds:
        return None
    for n in seeds:
        d.rhs[n] = 0.0
        d._push(n)
    ok = d.compute(until)
    if ok is None:
        return "late"
    DLITES[(id(grid), shift)] = d
    return d.path()


# ---------------------------------------------------------------------------------------------- Informed RRT*

class _Node(object):
    __slots__ = ("x", "y", "h", "cost", "parent", "back")

    def __init__(self, x, y, h, cost, parent, back):
        self.x, self.y, self.h, self.cost, self.parent, self.back = x, y, h, cost, parent, back


def _steer(space, a, b, back):
    """Cost of going from pose a to pose b, turning to face it (or away, backwards), driving straight, turning to b's heading. None if he can't."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    dist = math.hypot(dx, dy)
    go = math.atan2(dx, dy) + (math.pi if back else 0.0)
    if not space.turns(a[0], a[1], a[2], go):
        return None
    if dist > 1e-6 and not space.drives(a[0], a[1], b[0], b[1], go):
        return None
    if not space.turns(b[0], b[1], go, b[2]):
        return None
    turn = abs(pl.turned(go - a[2])) + abs(pl.turned(b[2] - go))
    return dist * (2.5 if back else 1.0) + 0.25 * turn / (math.pi / 4)


def buckets_near(buckets, x, y):
    a, b = int(x // 1.0), int(y // 1.0)
    out = []
    for p in range(a - 1, a + 2):
        for q in range(b - 1, b + 2):
            out += buckets.get((p, q), [])
    return out


IMPROVE_S = 1.0          # Informed RRT*: after the first way, it keeps improving it this long, then smooths it


def irrtstar(grid, shift, until, target=None, seed=None):
    if _prepare(grid, shift, until, target) is not True:
        way = grid._measure(target, until)
        return "late" if way is None else None
    rnd = random.Random(seed if seed is not None else int(os_seed()))
    space = grid.space
    (x0, y0), (x1, y1) = grid.box
    sx, sy, sh = grid.start
    gx, gy = grid.goal
    nodes = [_Node(sx, sy, sh, 0.0, None, False)]
    best, best_cost = None, 1e9
    cmin = math.hypot(gx - sx, gy - sy)
    radius = 0.9
    count = 0
    goal_nodes = []
    buckets = {(int(sx // 1.0), int(sy // 1.0)): [nodes[0]]}
    found_at = None
    while time.time() < until:
        if found_at is not None and time.time() > found_at + IMPROVE_S:
            break
        count += 1
        if count % 20 == 0:
            job = pl._job()
            if job is not None:
                job.check()
        if best is not None and rnd.random() < 0.9:
            # inside the ellipse of the way found so far
            cbest = best_cost
            xm, ym = (sx + gx) / 2, (sy + gy) / 2
            ang = math.atan2(gy - sy, gx - sx)
            for _ in range(20):
                u, v = rnd.uniform(-1, 1), rnd.uniform(-1, 1)
                if u * u + v * v > 1:
                    continue
                a = cbest / 2
                b = math.sqrt(max(0.0, cbest * cbest - cmin * cmin)) / 2
                x = xm + a * u * math.cos(ang) - b * v * math.sin(ang)
                y = ym + a * u * math.sin(ang) + b * v * math.cos(ang)
                break
        elif best is None and rnd.random() < 0.7:
            # before a way is found: near the places reached so far, towards the goal
            q = nodes[rnd.randrange(len(nodes))] if rnd.random() < 0.5 else min(nodes, key=lambda q: math.hypot(q.x - gx, q.y - gy))
            x, y = q.x + rnd.uniform(-1.5, 1.5), q.y + rnd.uniform(-1.5, 1.5)
        else:
            x, y = rnd.uniform(max(x0, min(sx, gx) - 3), min(x1, max(sx, gx) + 3)), rnd.uniform(max(y0, min(sy, gy) - 3), min(y1, max(sy, gy) + 3))
        if rnd.random() < 0.1:
            x, y = gx, gy
        h = rnd.choice(grid.ways)
        if not space.fits(x, y, h):
            continue
        near = min(buckets_near(buckets, x, y) or nodes, key=lambda q: math.hypot(q.x - x, q.y - y) + 0.2 * abs(pl.turned(q.h - h)))
        d = math.hypot(near.x - x, near.y - y)
        if d > radius:
            k = radius / d
            x, y = near.x + (x - near.x) * k, near.y + (y - near.y) * k
            if not space.fits(x, y, h):
                continue
        r = min(radius, 1.2 * math.sqrt(math.log(len(nodes) + 1) / (len(nodes) + 1)) * 4 + 0.3)
        near_set = [q for q in buckets_near(buckets, x, y) if math.hypot(q.x - x, q.y - y) <= r] or [near]
        choice = None
        for q in near_set:
            for back in (False, True):
                c = _steer(space, (q.x, q.y, q.h), (x, y, h), back)
                if c is not None and (choice is None or q.cost + c < choice[0]):
                    choice = (q.cost + c, q, back)
        if choice is None:
            continue
        new = _Node(x, y, h, choice[0], choice[1], choice[2])
        nodes.append(new)
        buckets.setdefault((int(x // 1.0), int(y // 1.0)), []).append(new)
        for q in near_set:
            for back in (False, True):
                c = _steer(space, (x, y, h), (q.x, q.y, q.h), back)
                if c is not None and new.cost + c < q.cost:
                    q.parent, q.cost, q.back = new, new.cost + c, back
        _note_xy(grid, x, y)
        if grid.there(x, y, h):
            goal_nodes.append(new)
            if new.cost < best_cost:
                best, best_cost = new, new.cost
                found_at = found_at or time.time()
        elif goal_nodes:
            for q in goal_nodes:
                if q.cost < best_cost:
                    best, best_cost = q, q.cost
    if best is None:
        return "late"
    pts, q = [], best
    while q is not None:
        pts.append((q.x, q.y, q.back))
        q = q.parent
    pts.reverse()
    return pts


def _note_xy(grid, x, y):
    far = math.hypot(grid.goal[0] - x, grid.goal[1] - y)
    if pl.LOOKED.get("best") is None or far < pl.LOOKED["best"]:
        pl.LOOKED["best"] = far
    pl.LOOKED["expanded"] = pl.LOOKED.get("expanded", 0) + 1
    job = pl._job()
    if job is not None:
        job.looked(pl.LOOKED["best"], pl.LOOKED["expanded"])


def os_seed():
    import os
    return int(os.environ.get("ROBOT_PLANNER_SEED", "1"))


KINDS = {"astar": None, "weighted": weighted, "hierarchical": hierarchical, "arastar": arastar, "dlite": dlite, "irrtstar": irrtstar}
