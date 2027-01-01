#!/usr/bin/env python3
"""Joining the pieces of his map by the photos that show the same from different spots.

A map of Dave's garage fell into 16 pieces, one for each spot where he had stood. Some lay 75 degrees wrong, so the same cabinet was on it twice. Yet
photos from different pieces had up to 457 details in common. stitch.by_landmarks() couldn't use them, for it must know how far away the details are, and
from one spot nobody can tell that. But two photos of the same things always tell how far he turned from one to the other, and in which direction he went.
Only how far he went they don't tell. That comes from the floor, whose distance below the cameras is known, and from all directions together.

  pair     two photos: how he turned, in which direction he went, and how far if the floor shows it
  lay      where all photos were taken, so that all of that fits together
  weld     both for a whole map: new places and links, or None

A pair counts only if the camera comes out level and at its height, which nothing makes it do, so what looks alike by chance is found out.
Python 3.6, OpenCV 4.1.1. Test: test_weld.py"""
import collections
import heapq
import math
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import apart
import stitch

ALIKE, AGREE = 30, 25           # details that must look alike, and that must fit one move
FITS = 0.004                    # radians: so well
SHARE = 0.55                    # so much of what looks alike must fit
LEVEL = math.radians(3.0)       # so level he stays from one photo to the other
HIGH = 0.12                     # of the way: so much higher or lower one camera may come out, beside how they are mounted
REACH_M, CELL, FAR_M = 9.0, 0.05, 6.0    # of the laser scanner, for laying two spots over each other; so far apart they may be
WALLS, WITNESS_H = 0.28, 0.21   # so much of what it saw must fit; so many radians the direction may be off what the photos say
APART_H = 0.17                  # radians: photos of one spot closer together than this show nearly the same
TURN, WAY = 0.012, 0.03         # radians: how exact the turn and the direction of a pair are at best
STAYS_M = 0.10                  # metres: a link known like this tells that he didn't go anywhere
KIND = "weld"                   # of the links that come from here, see stitch.py
MUCH = 60                       # so many details in one pair of photos are enough by themselves
STEP_S = 6.0                    # so long he is busy with it at a time
TIPS = 0.02                     # radians: so well it is known how a camera is tipped
VAGUE = 0.08                    # radians: a turn known no better than this is worth nothing
MOST = 160                      # photos that are compared
INTERIM, INTERIM_S = 5, 30.0    # after so many new pairs that are alike, and so long after the last time, the photos are laid out though not all are compared,
NEARLY = 0.8                    # but not before so much is: by a handful of pairs a map that was mostly right came apart
CLEARLY = 0.04                  # so much more of the pairs must agree, and five at least, or no photo is moved
MISSES, SPOT_M, SPOT_H = 3, 0.5, math.radians(12)       # so often he must have looked there again, from within this of the same place, without seeing it
CLEARER, SAME_M, SAME_H = 1.2, 0.35, math.radians(10)   # so much clearer a photo must be to take the place of another one that shows the same from within this
SPINS, HERE_M = 6, 0.12         # with so many photos before it one is compared for how he turned, taken no farther away than this


class Photo(object):
    """What pair() and lay() need of a view, to be sent to the other program."""
    __slots__ = ("n", "pose", "at", "what", "lens", "scan", "back", "cam", "size", "jpeg")

    def __init__(self, st, v):
        self.n, self.pose, self.at, self.what, self.lens, self.scan = v.n, None if v.pose is None else tuple(v.pose), v.at, v.what, st._lens(v), None if v.scan is None else v.scan.pts
        self.back, self.cam, self.size = v.back, v.cam, getattr(v, "size", (480, 640))
        self.jpeg = getattr(v, "jpeg", None)


def pair(a, v):
    """{turn, way (its direction, seen from a), far (metres or None), n} from the photo a to the photo v, between the cameras, or None."""
    m = stitch.same(a.what, v.what)
    if len(m) < ALIKE:
        return None
    la, lv = a.lens, v.lens
    ra, rv = [l.rays(o.at[m[:, k]].astype(float)) for k, (l, o) in enumerate(((la, a), (lv, v)))]
    ok = (ra[:, 1] > 0.2) & (rv[:, 1] > 0.2)
    ra, rv = ra[ok], rv[ok]
    if len(ra) < ALIKE:
        return None
    flat = lambda r: np.stack([r[:, 0] / r[:, 1], -r[:, 2] / r[:, 1]], 1)
    pa, pv = flat(ra), flat(rv)
    cv2.setRNGSeed(1)
    e, on = cv2.findEssentialMat(pa, pv, 1.0, (0.0, 0.0), cv2.RANSAC, 0.999, FITS)
    if e is None or e.shape != (3, 3):
        return None
    n, r, t, on = cv2.recoverPose(e, pa, pv, np.eye(3), mask=on.copy())
    if n < AGREE or n < SHARE * len(ra):
        return None
    r, to = r.T, -r.T.dot(t)[:, 0]              # (right, down, ahead) as a sees it: how v stands, and where
    if abs(math.asin(np.clip(r[1, 2], -1, 1))) > LEVEL or abs(math.asin(np.clip(r[1, 0], -1, 1))) > LEVEL:
        return None
    side = math.hypot(to[0], to[2])
    if side < 0.8:
        return None
    turn, way, up = math.atan2(r[0, 2], r[2, 2]), math.atan2(to[0], to[2]), -to[1] / side
    # In front of one wall many moves fit nearly as well. But he stays level, but for how exactly it is known
    # how the cameras sit: only the turn and the direction are free, and then it is exact
    da, dv = ra / np.linalg.norm(ra, axis=1)[:, None], rv / np.linalg.norm(rv, axis=1)[:, None]
    at, hold = np.array([turn, way, up, 0.0, 0.0]), np.array([0.0, 0.0, 1 / (0.02 + abs(lv.high - la.high)), 1 / TIPS, 1 / TIPS]) ** 2

    def ways(q):
        c, s = math.cos(q[0]), math.sin(q[0])
        x, y, z = dv[:, 0] + q[4] * dv[:, 2], dv[:, 1] + q[3] * dv[:, 2], dv[:, 2] - q[3] * dv[:, 1] - q[4] * dv[:, 0]
        db = np.stack([x * c + y * s, -x * s + y * c, z], 1)
        w = np.array([math.sin(q[1]), math.cos(q[1]), q[2]]) / math.sqrt(1 + q[2] ** 2)
        x = np.cross(w[None], da)
        return (x * db).sum(1) / np.maximum(np.linalg.norm(x, axis=1), 1e-3), db, w
    for k in range(15):
        e = ways(at)[0]
        j = np.stack([(ways(at + d)[0] - e) / 1e-5 for d in np.eye(5) * 1e-5], 1)
        m_ = 1.0 / (1.0 + (e / (FITS / 2)) ** 2) ** 2 / (FITS / 2) ** 2
        h = (j * m_[:, None]).T.dot(j) + np.diag(hold + 1e-6)
        step = np.linalg.solve(h, -(j * m_[:, None]).T.dot(e) - hold * at)
        at += np.clip(step, -0.05, 0.05)
        if np.abs(step).max() < 1e-5:
            break
    e, db, w = ways(at)
    c = np.linalg.inv(h) * 6.0                  # details beside each other are off alike
    s_turn, s_way = math.sqrt(c[0, 0]), math.sqrt(c[1, 1])
    if abs(stitch.turned(at[0] - turn)) > 0.35 or (np.abs(e) < FITS).sum() < max(AGREE, SHARE * len(ra)) or s_turn > VAGUE:
        return None
    turn, way, up = float(at[0]), float(at[1]), float(at[2])
    use = np.abs(e) < FITS
    n, da, db, far = int(use.sum()), da[use], db[use], None
    # Points as far away as both rays say, with the way as measure. What lies lowest, and much of it, is the floor
    ab = (da * db).sum(1)
    k = (da.dot(w) - ab * db.dot(w)) / np.maximum(1 - ab * ab, 1e-6)
    good = (da[:, 2] < -0.1) & (k > 0.1) & (ab < math.cos(0.03))
    if good.sum() >= 8:
        size = np.sort(la.high / (-da[good, 2] * k[good]))
        for q in size:
            near = np.abs(size / q - 1) < 0.08
            if near.sum() >= max(7, 0.25 * len(size)):
                far = float(np.median(size[near])) if (size < 0.85 * q).sum() <= 0.1 * len(size) else None
                break
    if far is not None and not 0.1 < far < 12:
        far = None
    if abs(up - ((lv.high - la.high) / far if far else 0.0)) > HIGH + (0.0 if far or abs(lv.high - la.high) < 0.05 else 0.6):
        return None
    return {"turn": turn, "way": way, "far": far, "n": n, "of": len(ra), "s": (s_turn, s_way)}


def spots(st):
    """{number of a view: which spot}: photos that he took one after the other without going anywhere."""
    at = dict((v.n, v.n) for v in st.views)

    def top(n):
        while at[n] != n:
            n = at[n]
        return n
    for a, b, p, i, how in st.links:
        i = np.asarray(i)
        if a in at and b in at and math.hypot(p[0], p[1]) < 0.05 and min(i[0][0], i[1][1]) >= STAYS_M ** -2:
            at[top(a)] = top(b)
    return dict((n, top(n)) for n in at)


def chosen(st, spot, had=()):
    """The photos that are compared: of each spot and camera one in every direction. The camera that looks at the floor recognizes nothing.
    had: numbers of those that were compared already. They come first, so that they stay."""
    ahead = any(stitch.which(v) == stitch.UP for v in st.views)
    out = collections.OrderedDict()
    for v in sorted(st.views, key=lambda v: v.n not in had):
        if ahead and stitch.which(v) is False or len(v.at) < stitch.PLENTY or v.n not in spot:       # it has only just come
            continue
        mine = out.setdefault((spot[v.n], stitch.which(v)), [])
        near = next((k for k, o in enumerate(mine) if abs(stitch.turned(o.pose[2] - v.pose[2])) < APART_H), None)
        if near is None:
            mine.append(v)
        elif len(v.at) > 1.3 * len(mine[near].at) and mine[near].n not in had:
            mine[near] = v
    picked = set(v.n for some in out.values() for v in some)
    return [v for v in st.views if v.n in picked][-MOST:]


class _Lenses(object):
    """What stitch.Stitch.spun() needs of a map."""
    _lens = staticmethod(lambda v: v.lens)


def spin(a, v):
    """(how far he turned on the spot from the photo a to the photo v of the same camera, how many details say so, how exact), or None."""
    return stitch.Stitch.spun(_Lenses(), a, v) if stitch.which(a) == stitch.which(v) else None


def moments(views):
    """{number: which moment}: the photos that his cameras took at the same time. One place and one direction holds for all of them."""
    out, now, first = {}, [], None
    ahead = lambda v: v.pose[2] - (math.pi if v.back else 0.0)
    for v in views:
        if first is None or stitch.which(v) in now or math.hypot(v.pose[0] - first.pose[0], v.pose[1] - first.pose[1]) > 0.03 or abs(stitch.turned(ahead(v) - ahead(first))) > 0.03:
            now, first = [], v
        now.append(stitch.which(v))
        out[v.n] = first.n
    return out


def _bend(e, s, soft):
    """How much a measurement counts that is off by e and should be off by s: what is far off counts nothing."""
    return 1.0 / (1.0 + (e / (soft * s)) ** 2) ** 2 / s ** 2


def relay(views, links, pairs, spins):
    """Where all photos were taken, worked out anew by the photos themselves. What he believed of his moves only fills the gaps, and none of it has to be
    right: on Dave's map a wrong turn of 53 degrees on one spot had put a garage door there twice, and lay() trusts such a turn.
    First how he stood each time, along the surest chain and then all together, then where, by the directions in which the photos saw each other.
    views: Photos in the order in which they were taken; links: the map's; pairs: [(a, b, what pair() said)], also of one spot; spins: [(a, b, what spin() said)]
    Returns {number: place} or None."""
    if not pairs:
        return None
    by, when = dict((v.n, v) for v in views), moments(views)
    names = []
    for v in views:
        if when[v.n] not in names[-1:]:
            names.append(when[v.n])
    index = dict((m, k) for k, m in enumerate(names))
    of, n = dict((v.n, index[when[v.n]]) for v in views), len(names)
    flip = lambda v: math.pi if by[v].back else 0.0
    was = np.array([(by[m].pose[0], by[m].pose[1], by[m].pose[2] - flip(m)) for m in names], float)
    rows = [(of[a], of[b], p["turn"] + flip(a) - flip(b), 0.02 + p["s"][0], 1.0) for a, b, p in pairs if of[a] != of[b]]
    rows += [(of[a], of[b], s[0], 0.02 + s[2], 1.0) for a, b, s in spins if of[a] != of[b]]
    moves = [stitch.sub(tuple(was[k]), tuple(was[k + 1])) for k in range(n - 1)]
    rows += [(k, k + 1, d[2], 0.12 + 0.15 * abs(d[2]), 8.0) for k, d in enumerate(moves)]
    beside_ = collections.defaultdict(list)
    for a, b, t, s, cost in rows:
        beside_[a].append((b, t, s * cost))
        beside_[b].append((a, -t, s * cost))
    h, todo = np.full(n, np.nan), [(0.0, 0, float(was[0][2]))]
    while todo:
        d, k, at = heapq.heappop(todo)
        if np.isnan(h[k]):
            h[k] = at
            for o, t, s in beside_[k]:
                if np.isnan(h[o]):
                    heapq.heappush(todo, (d + s, o, at + t))
    I, J = [np.array([r[k] for r in rows], int) for k in (0, 1)]
    T, S = [np.array([r[k] for r in rows], float) for k in (2, 3)]
    for _ in range(40):
        e = stitch.turned_all(h[J] - h[I] - T)
        w = _bend(e, S, 2.5)
        A, b = np.eye(n) * 1e-6, np.zeros(n)
        for x, y, sign in ((I, I, 1), (J, J, 1), (I, J, -1), (J, I, -1)):
            np.add.at(A, (x, y), sign * w)
        np.add.at(b, J, w * e)
        np.add.at(b, I, -w * e)
        A[0, 0] += 1e6
        step = np.linalg.solve(A, b)
        h -= step
        if np.abs(step).max() < 1e-5:
            break
    # Where: across a line of sight it is exact. Along it only the floor and his moves tell how far
    eye = lambda v: np.array(by[v].lens.eye((0.0, 0.0, h[of[v]] + flip(v)))[:2])
    rows = []
    for a, b, p in pairs:
        i, j = of[a], of[b]
        if i == j or abs(stitch.turned(h[j] + flip(b) - h[i] - flip(a) - p["turn"])) > 0.15:
            continue
        way, off = h[i] + flip(a) + p["way"], eye(b) - eye(a)
        d, q = np.array([math.sin(way), math.cos(way)]), np.array([math.cos(way), -math.sin(way)])
        rows.append((i, j, q, -q.dot(off), 0.0, 0.03 + p["s"][1]))
        if p["far"]:
            rows.append((i, j, d, p["far"] - d.dot(off), 0.1 + 0.12 * p["far"], 0.0))
    for k, d in enumerate(moves):
        want = stitch.where((0.0, 0.0, h[k]), np.array([d[:2]], float))[0]
        for q in np.eye(2):
            rows.append((k, k + 1, q, q.dot(want), 0.02 + 0.35 * math.hypot(d[0], d[1]), 0.0))
    first = dict((v.n, v) for v in views)
    for a, b, p, i, how in links:               # the laser scanner measured these
        if how == "laser" and a in first and b in first and of[a] != of[b]:
            want = stitch.where((0.0, 0.0, h[of[a]] + flip(a)), np.array([p[:2]], float))[0]
            for q in np.eye(2):
                rows.append((of[a], of[b], q, q.dot(want), 0.06, 0.0))
    I, J = [np.array([r[k] for r in rows], int) for k in (0, 1)]
    D, Z, S0, SA = [np.array([r[k] for r in rows], float) for k in (2, 3, 4, 5)]
    at = None
    for r in range(30):
        if at is None:
            s, w = np.where(S0 > 0, S0, 0.15), 1.0 / np.where(S0 > 0, S0, 0.15) ** 2
        else:
            size = np.hypot(*(at[J] - at[I]).T)
            s = np.where(S0 > 0, S0, 0.05 + SA * np.maximum(size, 0.5))
            w = _bend(((at[J] - at[I]) * D).sum(1) - Z, s, 2.5) if r > 3 else 1.0 / s ** 2
        A, b = np.eye(2 * n) * 1e-6, np.zeros(2 * n)
        for u in (0, 1):
            for v in (0, 1):
                t = w * D[:, u] * D[:, v]
                for x, y, sign in ((I, I, 1), (J, J, 1), (I, J, -1), (J, I, -1)):
                    np.add.at(A, (2 * x + u, 2 * y + v), sign * t)
            np.add.at(b, 2 * J + u, w * D[:, u] * Z)
            np.add.at(b, 2 * I + u, -w * D[:, u] * Z)
        A[0, 0] += 1e6
        A[1, 1] += 1e6
        new = np.linalg.solve(A, b).reshape(-1, 2)
        done, at = at is not None and np.abs(new - at).max() < 1e-4 and r > 6, new
        if done:
            break
    v0 = tuple(was[0])
    turn = stitch.turned(v0[2] - h[0])          # the first photo stays where it is
    out = {}
    for v in views:
        k = of[v.n]
        x, y = stitch.where((v0[0], v0[1], turn), at[k:k + 1])[0]
        out[v.n] = float(x), float(y), stitch.turned(float(h[k]) + turn + flip(v.n))
    return out


def agree(views, poses, pairs):
    """[whether they lie as pair() said] for each pair, with the photos at poses."""
    by, out = dict((v.n, v) for v in views), []
    for a, b, p in pairs:
        (x, y), (u, v) = by[a].lens.eye(poses[a])[:2], by[b].lens.eye(poses[b])[:2]
        far = math.hypot(u - x, v - y)
        side = far * min(1.0, abs(stitch.turned(math.atan2(u - x, v - y) - poses[a][2] - p["way"]))) if far > 0.3 else 0.0
        out.append(abs(stitch.turned(poses[b][2] - poses[a][2] - p["turn"])) < 0.12 and side < 0.15 + 0.1 * far)
    return out


def turned_here(views):
    """[(a, b)] of the photos (each with its details) whose spin() is worth asking for: of one camera, taken one soon after the other without going anywhere."""
    out, last = [], collections.defaultdict(list)
    for v in views:
        mine = last[stitch.which(v)]
        out += [(a.n, v.n) for a in mine[-SPINS:] if math.hypot(a.pose[0] - v.pose[0], a.pose[1] - v.pose[1]) < HERE_M]
        mine.append(v)
    return out


def tidy(views, spot, links, pairs, spins=()):
    """The whole of it: where all photos were taken, by relay(), by lay(), and by both, one after the other. Whichever the most pairs agree with is taken,
    and if none is clearly better, the photos stay where they are, and are only tied. Like lay(), with "agree": (how many of the pairs did before, now, of how many)."""
    was = dict((v.n, v.pose) for v in views)
    count = lambda poses: sum(agree(views, poses, pairs))
    first, best = count(was), None
    try:
        for new in (False, True):
            poses = relay(views, links, pairs, spins) if new else was
            if poses is None:
                continue
            for v in views:
                v.pose = poses[v.n]
            mine = relinked(views, links, poses, pairs, spot) if new else links
            for got in ([{"poses": poses, "links": mine, "tied": sum(l[4] == KIND for l in mine), "laser": []}] if new else []) + [lay(views, spot, mine, pairs)]:
                if got is not None and got["tied"]:
                    got["agree"] = first, count(got["poses"]), len(pairs)
                    if best is None or got["agree"][1] > best["agree"][1] + (0 if got["laser"] else 1):
                        best = got
    finally:
        for v in views:
            v.pose = was[v.n]
    if best is not None and best["agree"][1] >= first + max(5, CLEARLY * len(pairs)):
        return best
    tied = [(a, b, stitch.sub(was[a], was[b]), _sure(p), KIND) for (a, b, p), ok in zip(pairs, agree(views, was, pairs)) if ok and spot[a] != spot[b]]
    if not tied:
        return None
    return {"poses": was, "links": [l for l in links if l[4] != KIND] + tied, "tied": len(tied), "laser": [], "agree": (first, first, len(pairs))}


def _sure(p):
    """How well a pair of photos that agrees with all the others holds them together."""
    return np.diag([0.12 ** -2, 0.12 ** -2, (0.015 + p["s"][0]) ** -2])


def relinked(views, links, poses, pairs, spot):
    """The links of the map as they are to be when its photos are at poses. What says something else goes; only his moves hold the photos together
    where nothing else does, so they say from now on what the photos say."""
    out = []
    for a, b, p, i, how in links:
        if how == KIND:
            continue
        q = stitch.sub(poses[a], poses[b])
        off, turn = math.hypot(q[0] - p[0], q[1] - p[1]), abs(stitch.turned(q[2] - p[2]))
        if off < 0.08 and turn < 0.02:
            out.append((a, b, tuple(p), i, how))
        elif how == "moves" or spot[a] == spot[b]:
            out.append((a, b, q, i, how))
        elif off < 0.15 and turn < 0.05:
            out.append((a, b, tuple(p), i, how))
    for (a, b, p), ok in zip(pairs, agree(views, poses, pairs)):
        if ok and spot[a] != spot[b]:
            out.append((a, b, stitch.sub(poses[a], poses[b]), _sure(p), KIND))
    return out


def clearness(img, at=None):
    """How clear a photo is: the finest detail in it as a share of the coarser. A smeared one has only the coarse. A plain dark door has little of both, so
    it says something only beside another photo of the same thing. at: where in it the details lie that both show, or all of it."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    a, b, c = [cv2.GaussianBlur(g, (0, 0), s).astype(np.float32) for s in (1.0, 3.0, 6.0)]
    y, x = slice(None), slice(None)
    if at is not None:
        (x0, y0), (x1, y1) = at.min(0).astype(int), at.max(0).astype(int) + 1
        x, y = slice(max(0, x0), x1), slice(max(0, y0), y1)
    fine, coarse = np.abs(a - b)[y, x], np.abs(b - c)[y, x]
    return float(fine.mean() / max(0.5, coarse.mean())) if fine.size else 0.0


def clearer(old, new, was, img):
    """How many times clearer the photo new (its picture: img) is than old (was), where both show the same. 0: they don't."""
    m = stitch.same(old.what, new.what)
    if len(m) < 12:
        return 0.0
    a, b = old.at[m[:, 0]], new.at[m[:, 1]]
    if min(np.ptp(a, 0).min(), np.ptp(b, 0).min()) < 60:
        return 0.0
    return clearness(img, b) / max(1e-3, clearness(was, a))


def spare(views, spins, pairs):
    """Which photos the map is better without: {"unseen": [number], "blurred": [(number, that of the clearer one)]}. views: all Photos where the map has them now.

    unseen: Photos that hang together by what they show make one part of the map. Where a much larger part has photos from the same place, taken at another time
    in the same direction, and time after time none of them shows what this part shows, it isn't there. That he never looked there again proves nothing.
    blurred: another one shows the same from the same place, and is clearer."""
    by, when = dict((v.n, v) for v in views), moments(views)
    top = dict((m, m) for m in when.values())

    def of(m):
        while top[m] != m:
            m = top[m]
        return m
    poses = dict((v.n, v.pose) for v in views)
    for (a, b, _), ok in zip(pairs, agree(views, poses, pairs)):
        if ok:
            top[of(when[a])] = of(when[b])
    for a, b, s in spins:
        if abs(stitch.turned(poses[b][2] - poses[a][2] - s[0])) < 0.12:
            top[of(when[a])] = of(when[b])
    some = [v for v in views if v.what is not None]
    part, size = dict((v.n, of(when[v.n])) for v in some), collections.Counter()
    for v in some:
        size[part[v.n]] += 1
    known = {}

    def alike(a, b):
        key = (a.n, b.n) if a.n < b.n else (b.n, a.n)
        if key not in known:
            a, b = by[key[0]], by[key[1]]
            s, p, turn = spin(a, b), pair(a, b), b.pose[2] - a.pose[2]      # something else in the same room may look alike, too, but from another direction
            known[key] = bool(s and s[1] >= 20 and abs(stitch.turned(s[0] - turn)) < 0.15) or bool(p and abs(stitch.turned(p["turn"] - turn)) < 0.15)
        return known[key]
    missed, seen, blurred, clear = collections.defaultdict(set), set(), {}, {}
    for v in some:
        for o in some:
            if o is v or stitch.which(o) != stitch.which(v) or when[o.n] == when[v.n]:
                continue
            far, turn = math.hypot(o.pose[0] - v.pose[0], o.pose[1] - v.pose[1]), abs(stitch.turned(o.pose[2] - v.pose[2]))
            if part[v.n] != part[o.n] and size[part[o.n]] >= max(10, 3 * size[part[v.n]]) and far < SPOT_M and turn < SPOT_H and part[v.n] not in seen:
                if alike(v, o):
                    seen.add(part[v.n])
                else:
                    missed[part[v.n]].add((v.n, when[o.n]))
            if far < SAME_M and turn < SAME_H and v is not views[0] and v.n not in blurred and o.n not in blurred and v.jpeg and o.jpeg:
                for q in (v, o):
                    if q.n not in clear:
                        clear[q.n] = clearness(cv2.imdecode(np.frombuffer(q.jpeg, np.uint8), 0))
                if clear[o.n] > 1.05 * clear[v.n] and alike(v, o) and clearer(v, o, *[cv2.imdecode(np.frombuffer(q.jpeg, np.uint8), 0) for q in (v, o)]) > CLEARER:
                    blurred[v.n] = o.n
    gone = set(p for p, m in missed.items() if p not in seen and len(m) >= MISSES and len(set(w for _, w in m)) >= 2)
    return {"unseen": [v.n for v in some if part[v.n] in gone and v is not views[0]], "blurred": sorted((a, b) for a, b in blurred.items() if part[a] not in gone)}


def _weights(e, at):
    return 1.0 / (1.0 + (e / at) ** 2)


def ring(scans, heads):
    """All that the laser scanner saw from one spot, by how he stood each time: [(right, forward)] from there."""
    out = [stitch.where((0.0, 0.0, h), c.astype(float)) for c, h in zip(scans, heads)]
    return np.concatenate(out) if out else np.zeros((0, 2))


def walls(p, q, way):
    """How far it was from the spot of p to the spot of q, by laying what the laser scanner saw from both over each other: ((right, forward), how much
    fits) or None. way: in which direction the photos say it was, and that he stood the same way in both. That is another witness: along any other
    direction the walls may fit as well, and along a bare wall any distance does."""
    size = int(2 * REACH_M / CELL)

    def near(p):
        im, k = np.full((size, size), 255, np.uint8), ((p + REACH_M) / CELL).astype(int)
        k = k[((k >= 0) & (k < size)).all(1)]
        im[k[:, 1], k[:, 0]] = 0
        return np.exp(-(cv2.distanceTransform(im, cv2.DIST_L2, 5) * CELL / 0.12) ** 2 / 2).astype(np.float32)
    p, q = [c[np.unique((c / CELL).astype(int), axis=0, return_index=True)[1]] for c in (p, q)]
    if min(len(p), len(q)) < 40:
        return None
    d, a = [g.ravel() for g in np.meshgrid(np.arange(0.1, FAR_M, 0.06), way + np.arange(-6, 7) * WITNESS_H / 6)]
    shift = np.stack([d * np.sin(a), d * np.cos(a)], 1)

    def fits(field, c, shift):
        k = ((c[None] + shift[:, None] + REACH_M) / CELL).astype(int)
        ok = ((k >= 0) & (k < size)).all(2)
        k = np.clip(k, 0, size - 1)
        return (field[k[..., 1], k[..., 0]] * ok).sum(1) / np.maximum(ok.sum(1), 40)
    fp, fq = near(p), near(q)
    s = (fits(fp, q, shift) + fits(fq, p, -shift)) / 2
    i = int(np.argmax(s))
    other = s[np.abs(d - d[i]) > 0.5].max()
    if s[i] < WALLS or other > 0.85 * s[i]:
        return None
    return shift[i], float(s[i])


def _middle(a, w):
    """The direction that most of them say, and how much of them."""
    best = max(range(len(a)), key=lambda k: w[np.abs(stitch.turned_all(a - a[k])) < 0.2].sum())
    on = np.abs(stitch.turned_all(a - a[best])) < 0.2
    return a[best] + float((stitch.turned_all(a - a[best]) * w * on).sum() / (w * on).sum()), float(w[on].sum() / w.sum())


def lay(views, spot, links, pairs, rounds=30):
    """Where all photos were taken: {"poses": {number: place}, "links": those of the map as they are to be from now on, "tied": how many ways between spots
    are known, "laser": [(a, b, way, how much fits)], "fits": which pairs do}, or None if nothing ties two spots.
    views: Photos, only the compared ones need their details; spot: {number: which spot}; links: the map's; pairs: [(a, b, what pair() said)]"""
    links = [l for l in links if l[4] != KIND]          # what was found last time is found again
    exact = lambda i: np.sqrt(np.diag(np.linalg.inv(np.asarray(i, float) + np.eye(3) * 1e-6)))
    still, others = [], []
    for a, b, p, i, how in links:
        s = exact(i)
        if spot[a] == spot[b]:                  # over a full turn a small mistake about how wide the camera sees adds up
            still.append((a, b, p[2], max(s[2], 0.02) + 0.02 * abs(stitch.turned(p[2] - (math.pi if abs(p[2]) > 3.1 else 0.0)))))
        else:
            others.append((a, b, tuple(p), max(s[0], s[1], 0.03), max(s[2], 0.02), how))
    if not pairs:
        return None
    index = dict((v.n, k) for k, v in enumerate(views))
    n = len(views)
    # How he stood: first along the surest links, then all together. A link that says something else than all the others counts for less and less
    edge = [(index[a], index[b], t, off, 0) for a, b, t, off in still] + [(index[a], index[b], p["turn"], math.hypot(TURN, p["s"][0]), p["n"]) for a, b, p in pairs]
    edge += [(index[a], index[b], p[2], 2 * h_, 0) for a, b, p, _, h_, _ in others]
    beside = collections.defaultdict(list)
    for i, j, t, off, m in edge:
        beside[i].append((j, t, off, m))
        beside[j].append((i, -t, off, m))
    h, seen = np.array([v.pose[2] for v in views], float), np.zeros(n, bool)
    for start in range(n):
        if seen[start]:
            continue
        todo = [(0.0, start, h[start])]
        while todo:
            d, i, at = heapq.heappop(todo)
            if seen[i]:
                continue
            seen[i], h[i] = True, at
            for j, t, off, m in beside[i]:
                if not seen[j]:
                    heapq.heappush(todo, (d + (off * 8 if not m else 3.0 / m), j, at + t))
    I, J = [np.array([e[k] for e in edge], int) for k in (0, 1)]
    T, S = [np.array([e[k] for e in edge], float) for k in (2, 3)]
    for r in range(rounds):
        e = stitch.turned_all(h[J] - h[I] - T)
        w = _weights(e, np.maximum(3 * S, 0.3 * 0.8 ** r)) / S ** 2
        A, b = np.eye(n) * 1e-3, np.zeros(n)
        np.add.at(A, (I, I), w)
        np.add.at(A, (J, J), w)
        np.add.at(A, (I, J), -w)
        np.add.at(A, (J, I), -w)
        np.add.at(b, I, w * e)
        np.add.at(b, J, -w * e)
        step = np.linalg.solve(A, b)
        h += step
        if np.abs(step).max() < 1e-5 and r > 12:
            break
    # Where he stood: as far as directions tell, and lengths where the floor or his moves know them
    eye = np.array([(v.lens.side * math.cos(a) + v.lens.ahead * math.sin(a), -v.lens.side * math.sin(a) + v.lens.ahead * math.cos(a)) for v, a in zip(views, h)])
    P = np.array([v.pose[:2] for v in views], float)
    PI, PJ = [np.array([index[p[k]] for p in pairs], int) for k in (0, 1)]
    way = h[PI] + np.array([p[2]["way"] for p in pairs])
    d = np.stack([np.sin(way), np.cos(way)], 1)
    off_h = stitch.turned_all(h[PJ] - h[PI] - np.array([p[2]["turn"] for p in pairs]))
    ok = np.abs(off_h) < 0.12
    far = np.array([p[2]["far"] or np.nan for p in pairs], float)
    # How far one spot is from another, by the laser scanner
    laser, by = [], collections.defaultdict(list)
    for k, (a, b, p) in enumerate(pairs):
        if ok[k] and spot[a] != spot[b]:
            turnabout = spot[a] > spot[b]
            by[(spot[b], spot[a]) if turnabout else (spot[a], spot[b])].append((way[k] + (math.pi if turnabout else 0.0), p["n"]))
    seen_, first = {}, {}
    for v, a in zip(views, h):
        first.setdefault(spot[v.n], v.n)
        if v.scan is not None:
            seen_.setdefault(spot[v.n], []).append((v.scan, a))
    for (a, b), ways in sorted(by.items()):
        if a in seen_ and b in seen_:
            mid, much = _middle(*[np.array(c, float) for c in zip(*ways)])
            got = walls(ring(*zip(*seen_[a])), ring(*zip(*seen_[b])), mid) if much > 0.6 else None
            if got is not None:
                laser.append((first[a], first[b], (float(got[0][0]), float(got[0][1])), got[1]))
    # One place for each spot. The directions alone fit best if everything shrinks to a point, so lengths come first: from the laser scanner, the floor and
    # his moves. Then the directions say where to, with the lengths as they are
    of = dict((v.n, spot[v.n]) for v in views)
    names = sorted(set(of.values()))
    name = dict((s, k) for k, s in enumerate(names))
    where = np.array([name[of[v.n]] for v in views], int)
    m = len(names)
    Q = np.array([np.median(P[where == k], 0) for k in range(m)])
    ways = []                                   # (from, to, way, how exact along it, across it)
    for a, b, w, _ in laser:
        ways.append((name[of[a]], name[of[b]], np.array(w), 0.1, 0.1))
    photos = collections.defaultdict(list)
    for k in range(len(pairs)):
        i, j = where[PI[k]], where[PJ[k]]
        if ok[k] and i != j:
            photos[min(i, j), max(i, j)].append((k, 1.0 if i < j else -1.0))
    told = []
    for a, b, p, off, _, how in others:
        i, j = where[index[a]], where[index[b]]
        if i != j:
            told.append((i, j, stitch.where((0.0, 0.0, h[index[a]]), np.array([p[:2]], float))[0], off, how))
    shown = set(k for p in photos for k in p)

    def solve(ways):
        A, b = np.eye(2 * m) * 1e-4, 1e-4 * Q.ravel()
        for r in range(12):
            A, b = np.eye(2 * m) * 1e-4, 1e-4 * Q.ravel()
            for i, j, want, along, across in ways:
                size = max(math.hypot(*want), 1e-6)
                u = want / size
                e = Q[j] - Q[i] - want
                k = 1.0 if r == 0 and first_time[0] else 1.0 / (1.0 + ((e.dot(u) / along) ** 2 + ((e[0] * u[1] - e[1] * u[0]) / across) ** 2) / 9.0)
                q = np.array([u[1], -u[0]])
                W = k * (np.outer(u, u) / along ** 2 + np.outer(q, q) / across ** 2)
                for x, y, sign in ((i, i, 1), (j, j, 1), (i, j, -1), (j, i, -1)):
                    A[2 * x:2 * x + 2, 2 * y:2 * y + 2] += sign * W
                g = W.dot(want)
                b[2 * i:2 * i + 2] -= g
                b[2 * j:2 * j + 2] += g
            Q[:] = np.linalg.solve(A, b).reshape(-1, 2)
        first_time[0] = False
    first_time = [True]
    between = {}                                # by the photos of two spots: (direction from the first to the second, how exact, metres by the floor)
    for (i, j), some in photos.items():
        a, w = np.array([way[k] + (0.0 if s > 0 else math.pi) for k, s in some]), np.array([(WAY ** 2 + pairs[k][2]["s"][1] ** 2) ** -1 for k, _ in some])
        mid, much = _middle(a, w)
        long = [far[k] for k, _ in some if not np.isnan(far[k])]
        if much > 0.6:
            between[i, j] = mid, WAY + 0.10 / math.sqrt(len(some)), float(np.median(long)) if long else None
    for r in range(4):
        rows = list(ways)
        done = set((min(i, j), max(i, j)) for i, j, _, _, _ in ways)
        for (i, j), (mid, off, long) in between.items():
            if (i, j) in done and r == 0:
                continue
            u, lean = np.array([math.sin(mid), math.cos(mid)]), np.median([eye[PJ[k]] - eye[PI[k]] if s > 0 else eye[PI[k]] - eye[PJ[k]] for k, s in photos[i, j]], 0)
            d_ = float((Q[j] - Q[i] + lean).dot(u)) if r else None
            if long is not None:
                rows.append((i, j, u * long - lean, 0.05 + 0.15 * long, 0.05 + off * long))
            elif r and d_ > 0.1:
                rows.append((i, j, u * d_ - lean, 10.0, 0.05 + off * d_))
        for i, j, p, off, how in told:
            key, turnabout = (min(i, j), max(i, j)), i > j
            if how == "moves" and off > 0.2:    # nothing had measured it. His stick tells about how far he went, but where to the photos know better
                if key in between:
                    mid = between[key][0] + (math.pi if turnabout else 0.0)
                    p = np.array([math.sin(mid), math.cos(mid)]) * math.hypot(*p)
                elif r and i in shown and j in shown:
                    now = Q[j] - Q[i]
                    p = now / max(math.hypot(*now), 0.05) * math.hypot(*p)
            rows.append((i, j, p, off, off))
        solve(rows)
    P = Q[where]
    now = P[PJ] + eye[PJ] - P[PI] - eye[PI]
    size = np.hypot(now[:, 0], now[:, 1])
    miss = np.abs(stitch.turned_all(np.arctan2(now[:, 0], now[:, 1]) - way))
    fits = ok & (miss * np.minimum(size, 2.0) < 0.15 + 0.10 * np.minimum(size, 2.0))
    # Two spots are tied if two photos say so, or one and the laser scanner, or one with very much in it: a door may look like another one
    votes, best = collections.Counter(), {}
    for k, (a, b, p) in enumerate(pairs):
        key = min(where[PI[k]], where[PJ[k]]), max(where[PI[k]], where[PJ[k]])
        if fits[k] and key[0] != key[1]:
            votes[key] += 2 if p["n"] >= MUCH else 1
            if key not in best or p["n"] > best[key][0]:
                best[key] = p["n"], a, b
    for a, b, w, _ in laser:
        i, j = name[of[a]], name[of[b]]
        if math.hypot(*(Q[j] - Q[i] - w)) < 0.35:
            votes[min(i, j), max(i, j)] += 1
    ties = [best[key][1:] for key in sorted(votes) if votes[key] >= 2 and key in best]
    if not ties:
        return None
    # The first photo stays where it is, as in stitch.solve()
    v0 = views[0]
    base = stitch.add(v0.pose, stitch.sub((P[0][0], P[0][1], h[0]), (0.0, 0.0, 0.0)))
    poses = dict((v.n, stitch.add(base, (float(P[k][0]), float(P[k][1]), stitch.turned(float(h[k]))))) for k, v in enumerate(views))
    group = dict((v.n, spot[v.n]) for v in views)
    one = dict((s, s) for s in names)

    def top(s):
        while one[s] != s:
            s = one[s]
        return s
    for a, b in ties:
        one[top(group[a])] = top(group[b])
    out = []
    for a, b, p, i, how in links:
        q = stitch.sub(poses[a], poses[b])
        far_, turn = math.hypot(q[0] - p[0], q[1] - p[1]), abs(stitch.turned(q[2] - p[2]))
        if spot[a] == spot[b]:
            out.append((a, b, tuple(p) if far_ < 0.08 and turn < 0.02 else q, i, how))      # they go on holding the spot together
        elif top(spot[a]) != top(spot[b]) or far_ < 0.15 and turn < 0.05:
            out.append((a, b, tuple(p), i, how))
    for a, b in ties:
        out.append((a, b, stitch.sub(poses[a], poses[b]), np.diag([0.06 ** -2, 0.06 ** -2, 0.015 ** -2]), KIND))
    return {"poses": poses, "links": out, "tied": len(ties), "laser": laser, "fits": fits}


# ------------------------------------------------------------- in him

class Welder(object):
    """Compares his photos a few at a time, in the other program, while he does something else. step() says when there is something new."""

    def __init__(self, other):
        self.other, self.key, self.at_once = other, None, 40
        self._clear()

    def _clear(self):
        self.sent, self.pairs, self.spins, self.laid = {}, {}, {}, None
        self.spared = None
        self.laid_at, self.why, self.left, self.photos, self.last = -INTERIM_S, "", 0, 0, None

    def state(self):
        """For the file with his map: how far it has come, and what stands in its way."""
        return {"photos": self.photos, "compared": len(self.pairs), "to compare": self.left, "alike": sum(p is not None for p in self.pairs.values()),
                "last": self.last, "trouble": self.why}

    def step(self, st):
        """None: nothing to do. "more": there is. Else what lay() says."""
        with st.lock:
            key, views, links = st.key, list(st.views), list(st.links)
        if key is not self.key:
            self.key = key
            self._clear()
        if len(views) < 4:
            return None
        spot = spots(st)
        some = [v for v in chosen(st, spot, self.sent) if v.n in spot]
        ahead = any(stitch.which(v) == stitch.UP for v in views)
        every = [v for v in views if not (ahead and stitch.which(v) is False) and len(v.at) >= stitch.PLENTY]      # all of them tell how he turned
        for v in every:
            if self.sent.get(v.n) != st._lens(v).key:           # he knows better how the camera sits
                self.sent.pop(v.n, None)
                self.pairs, self.spins = [dict((k, p) for k, p in d.items() if v.n not in k) for d in (self.pairs, self.spins)]
        try:
            new = [v for v in every if v.n not in self.sent]
            if new:
                self.other.ask("photos", [Photo(st, v) for v in new[:40]], most_s=30.0)
                self.sent.update((v.n, st._lens(v).key) for v in new[:40])
                return "more"
            here, all_ = set(v.n for v in some), set(v.n for v in every)
            good = [(a, b, p) for (a, b), p in sorted(self.pairs.items()) if p is not None and a in here and b in here]
            what = tuple(g[:2] for g in good)
            todo = [(a.n, b.n) for k, b in enumerate(some) for a in some[:k] if (a.n, b.n) not in self.pairs]        # also those of one spot: how he turned there may be wrong
            self.photos, self.left = len(some), len(todo)
            # With many photos there is always something left to compare. What is known by now helps him already
            soon = len(set(what) - set(self.laid or ())) >= INTERIM and time.monotonic() - self.laid_at > INTERIM_S and len(self.pairs) > NEARLY * (len(self.pairs) + len(todo))
            if todo and not soon:
                begun, now = time.monotonic(), todo[-self.at_once:]             # the newest photos first
                got = self.other.ask("pairs", now, most_s=60.0)
                if got == "gone":
                    self.sent = {}
                    return "more"
                self.pairs.update(zip(now, got))
                self.at_once = int(min(2000, max(5, self.at_once * min(3.0, STEP_S / max(0.01, time.monotonic() - begun)))))
                return "more"
            turns = [k for k in turned_here(every) if k not in self.spins]
            if turns:
                got = self.other.ask("spins", turns[:200], most_s=60.0)
                if got == "gone":
                    self.sent = {}
                    return "more"
                self.spins.update(zip(turns, got))
                return "more"
            turned_ = [k + (s,) for k, s in sorted(self.spins.items()) if s and s[1] >= ALIKE and all_.issuperset(k)]
            if not any(spot[a] != spot[b] for a, b, _ in good) or what == self.laid:
                self.why, now = "", (st.version, len(every))
                if todo or self.spared == now:
                    return None
                got = self.other.ask("spare", [_light(st, v) for v in views], turned_, good, most_s=120.0)
                if got == "gone":
                    self.sent = {}
                    return "more"
                self.spared = now
                return got if got["unseen"] or got["blurred"] else None
            got = self.other.ask("lay_out", [_light(st, v) for v in views], spot, links, good,
                                 turned_, most_s=120.0)
            self.laid, self.laid_at, self.why = what, time.monotonic(), ""
            if got is not None:
                self.last = dict(agree=got["agree"], tied=got["tied"], laser=len(got["laser"]))
            return got if got is not None or not todo else "more"
        except apart.Gone as e:
            self.why = str(e)[:200]
            if str(e) != "not yet":
                self.sent = {}
            return None


def _light(st, v):
    p = Photo(st, v)
    p.at = p.what = p.jpeg = None
    return p


def put(st, got):
    """Takes over what lay() said. Photos that he added meanwhile go along with the one before them: while he explores there is always one, and nothing would
    ever be taken over. False if the map is another one by now."""
    with st.lock:
        here = set(v.n for v in st.views)
        if not here.issuperset(got["poses"]) or not got["poses"] or st.views[0].n not in got["poses"]:
            return False
        new, last = here.difference(got["poses"]), None
        for v in st.views:
            was = v.pose
            v.pose = stitch.add(last[1], stitch.sub(last[0], was)) if v.n in new else tuple(float(x) for x in got["poses"][v.n])
            last = was, v.pose
        st.links = [(a, b, tuple(p), np.asarray(i, float), how) for a, b, p, i, how in got["links"]] + [l for l in st.links if l[0] in new or l[1] in new]
    st.solve()
    return True


# ------------------------------------------------------------- one photo, right away

NEAR_M, LOOKS_H = 6.0, 1.1      # so far away and so many radians turned another photo may be and still show the same
ENOUGH = 40                     # details in one pair: it counts though no other pair says the same
AT_ONCE = 14                    # photos that a new one is compared with


def beside(st, v, pose, herr=0.1, most=AT_ONCE):
    """Photos from other spots that may show the same as v, taken at pose, the likeliest first: hardly two of one spot and direction."""
    with st.lock:
        views = list(st.views)
    ahead, out = any(stitch.which(a) == stitch.UP for a in views), []
    if ahead and stitch.which(v) is False or len(v.at) < stitch.PLENTY:
        return out
    off = lambda a: abs(stitch.turned(a.pose[2] - pose[2]))
    far = lambda a: math.hypot(a.pose[0] - pose[0], a.pose[1] - pose[1])
    some = [a for a in views if a is not v and not (ahead and stitch.which(a) is False) and len(a.at) >= stitch.PLENTY and 0.3 < far(a) < NEAR_M and off(a) < LOOKS_H + 2 * min(herr, 0.5)]
    for a in sorted(some, key=lambda a: off(a) + 0.12 * far(a)):
        if not any(stitch.which(a) == stitch.which(b) and math.hypot(a.pose[0] - b.pose[0], a.pose[1] - b.pose[1]) < 0.3 and abs(stitch.turned(a.pose[2] - b.pose[2])) < 0.2 for b in out):
            out.append(a)
            if len(out) >= most:
                break
    return out


def bearings(st, v, pose, pairs, err=0.3):
    """pairs: [(view a, what pair(a, v) says)]. What each of them says about where v was: [(a, pose of v as a sees it, information)]. Which way v looks and
    in which direction it lies are exact. How far, where nothing tells it, is taken from all of them together and from where he believes to be."""
    lens = st._lens(v)
    eye, rows = np.array(lens.eye(pose)[:2]), []
    a_, b_ = np.eye(2) / (0.1 + err) ** 2, eye / (0.1 + err) ** 2
    for a, p in pairs:
        w, c = a.pose[2] + p["way"], np.array(st._lens(a).eye(a.pose)[:2])
        d = np.array([math.sin(w), math.cos(w)])
        s = (0.05 + 0.6 * p["s"][1] + 0.02 * max(0.3, d.dot(eye - c))) ** -2
        m = (np.eye(2) - np.outer(d, d)) * s
        if p["far"]:
            m = m + np.outer(d, d) * (0.1 + 0.15 * p["far"]) ** -2
        a_, b_ = a_ + m, b_ + m.dot(c + d * (p["far"] or 0.0))
        rows.append((a, p, c, d))
    at, out = np.linalg.solve(a_, b_), []
    for a, p, c, d in rows:
        far = p["far"] or max(0.2, float(d.dot(at - c)))
        h = stitch.turned(a.pose[2] + p["turn"])
        here = np.array(lens.eye((0.0, 0.0, h))[:2])
        x, y = c + d * far - here
        way = p["way"]                          # the information stands as a sees it, too
        along, side = 0.1 + 0.15 * far if p["far"] else 0.3 + 0.5 * far, 0.04 + far * (0.02 + p["s"][1])
        u, q = np.array([math.sin(way), math.cos(way), 0.0]), np.array([math.cos(way), -math.sin(way), 0.0])
        info = np.outer(u, u) * along ** -2 + np.outer(q, q) * side ** -2
        info[2, 2] = (0.015 + p["s"][0]) ** -2
        out.append((a, stitch.sub(a.pose, (float(x), float(y), h)), info))
    return out


def settled(st, v, pose, pairs, err, herr, turns=()):
    """(pose of v, how far off the way and the turn may be, how many photos say so), from the directions alone, or None if they don't agree. The things around
    him are the landmarks: which way he looks comes out exact, and where he is as well as lines of sight from several spots cross.
    turns: [(which way he looks, how exact, how many details)] by photos from this very spot."""
    says = [(stitch.turned(a.pose[2] + p["turn"]), 0.02 + p["s"][0], p["n"]) for a, p in pairs] + [t[:3] for t in turns]
    if not says:
        return None
    fits = lambda h: [q for q in says if abs(stitch.turned(q[0] - h)) < 0.08]
    best = max((q[0] for q in says), key=lambda h: sum(min(q[2], 100) for q in fits(h)))
    use = fits(best)
    if len(use) < 2 and use[0][2] < 1.5 * ENOUGH or len(use) <= len(says) - len(use):
        return None
    w = [q[1] ** -2 for q in use]
    h = stitch.turned(best + sum(stitch.turned(q[0] - best) * k for q, k in zip(use, w)) / sum(w))
    s = max(0.02, sum(w) ** -0.5)
    if len(use) < 3 and abs(stitch.turned(h - pose[2])) > 0.15 + 4 * herr:
        return None                             # that much two photos alone don't get to say
    lens = st._lens(v)
    here = np.array(lens.eye((0.0, 0.0, h))[:2])
    a_ = np.eye(2) * max(0.05, err) ** -2
    b_ = a_.dot(np.array(pose[:2]))
    for a, p in pairs:
        if abs(stitch.turned(a.pose[2] + p["turn"] - h)) > 0.08:
            continue
        way, c = a.pose[2] + p["way"], np.array(st._lens(a).eye(a.pose)[:2]) - here
        d = np.array([math.sin(way), math.cos(way)])
        m = (np.eye(2) - np.outer(d, d)) * (0.08 + (0.03 + p["s"][1]) * max(0.5, d.dot(np.array(pose[:2]) - c))) ** -2
        if p["far"]:
            m = m + np.outer(d, d) * (0.15 + 0.2 * p["far"]) ** -2
        a_, b_ = a_ + m, b_ + m.dot(c + d * (p["far"] or 0.0))
    at, e = np.linalg.solve(a_, b_), math.sqrt(np.linalg.eigvalsh(np.linalg.inv(a_))[1])
    if math.hypot(at[0] - pose[0], at[1] - pose[1]) > 0.3 + 3 * err:
        at, e = pose[:2], err                   # the lines of sight cross somewhere else than he can be: then only the turn counts
    return (float(at[0]), float(at[1]), h), float(e), s, len(use)


def anywhere(st, said):
    """Where he is on this map, without any idea before. said: [(photo a of the map, what pair(a, v) says, where the camera stood that took v, by his moves
    alone)]: what his cameras, looking ahead and back, and at several moments, have recognized, all lined up at once. Returns (where on the map his moves
    are counted from, how far off that may be in metres, or None if only the direction is known, how many say so) or None."""
    if not said:
        return None
    says = [(stitch.turned(a.pose[2] + p["turn"] - c[2]), p) for a, p, c in said]
    near = lambda h: [k for k, q in enumerate(says) if abs(stitch.turned(q[0] - h)) < 0.12]
    use = max((near(q[0]) for q in says), key=lambda i: sum(min(says[k][1]["n"], 100) for k in i))
    if len(use) < 2 or len(use) < 2 * (len(says) - len(use)):
        return None                             # two places that look alike: he waits for more
    w = [(0.02 + says[k][1]["s"][0]) ** -2 for k in use]
    h = says[use[0]][0]
    h = stitch.turned(h + sum(stitch.turned(says[k][0] - h) * q for k, q in zip(use, w)) / sum(w))
    rows = []
    for k in use:
        a, p, c = said[k]
        way = a.pose[2] + p["way"]
        d, o = np.array([math.sin(way), math.cos(way)]), stitch.add((0.0, 0.0, h), c)
        rows.append((d, np.array(st._lens(a).eye(a.pose)[:2]) - np.array(st._lens(p["v"]).eye(o)[:2]), p))
    at, w = None, np.ones(len(rows))
    for _ in range(12):
        a_, b_ = np.eye(2) * 1e-3, np.zeros(2)
        for (d, c, p), q in zip(rows, w):
            m = (np.eye(2) - np.outer(d, d)) * q * (0.08 + (0.03 + p["s"][1]) * (2.0 if at is None else max(0.5, abs(d.dot(at - c))))) ** -2
            if p["far"]:
                m = m + np.outer(d, d) * q * (0.15 + 0.25 * p["far"]) ** -2
            a_, b_ = a_ + m, b_ + m.dot(c + d * (p["far"] or 0.0))
        at = np.linalg.solve(a_, b_)
        off = [math.hypot(*((np.eye(2) - np.outer(d, d)).dot(at - c))) if d.dot(at - c) > -0.3 else 9.0 for d, c, p in rows]
        w = np.array([1.0 / (1.0 + (o / 0.25) ** 2) ** 2 for o in off])
    fit = [k for k, o in enumerate(off) if o < 0.35]
    e = math.sqrt(1.0 / max(1e-9, np.linalg.eigvalsh(a_)[0]))
    much = sum(rows[k][2]["n"] >= ENOUGH for k in fit)
    known = e < 0.4 and len(fit) >= 0.7 * len(rows) and (len(fit) >= 3 or much >= 2)
    return (float(at[0]), float(at[1]), h), e if known else None, len(use)


def against(st, v, pairs):
    """v is on the map, fitted in as well as it goes. How many of the photos that show the same say that it doesn't belong there, and how many say it does. Where
    the first are more, it would be drawn as a second copy of what is there already."""
    no = yes = 0
    x, y = st._lens(v).eye(v.pose)[:2]
    for a, p in pairs:
        p_, q_ = st._lens(a).eye(a.pose)[:2]
        far = math.hypot(x - p_, y - q_)
        side = far * abs(math.sin(min(math.pi / 2, abs(stitch.turned(math.atan2(x - p_, y - q_) - a.pose[2] - p["way"])))))
        ok = abs(stitch.turned(v.pose[2] - a.pose[2] - p["turn"])) < 0.15 and side < 0.35 + 0.1 * far
        yes, no = yes + ok, no + (not ok)
    return no, yes


class Glance(object):
    """What one new photo has in common with those from other spots, while he drives. other: apart.Apart."""

    def __init__(self, other):
        self.other, self.key, self.sent = other, None, {}

    def all_over(self, st, v, stop=lambda: False):
        """The same with every photo of the map, for when he doesn't know where he is: [(a, what pair(a, v) says)], or None if the other program isn't there.
        That takes some seconds."""
        if len(v.at) < stitch.PLENTY:
            return []
        if st.key is not self.key:
            self.key, self.sent = st.key, {}
        with st.lock:
            views = list(st.views)
        ahead, out = any(stitch.which(a) == stitch.UP for a in views), []
        some = [a for a in views if a is not v and not (ahead and stitch.which(a) is False) and len(a.at) >= stitch.PLENTY]
        try:
            for i in range(0, len(some), 24):
                if stop():
                    return None
                part, now = some[i:i + 24], Photo(st, v)
                now.n = "now"
                for _ in range(2):
                    new = [a for a in part if self.sent.get(a.n) != st._lens(a).key]
                    self.other.ask("photos", [Photo(st, a) for a in new] + [now], most_s=8.0)
                    self.sent.update((a.n, st._lens(a).key) for a in new)
                    got = self.other.ask("pairs", [(a.n, "now") for a in part], most_s=8.0)
                    if got != "gone":
                        out += [(a, dict(p, v=v)) for a, p in zip(part, got) if p is not None and p["n"] >= ALIKE]
                        break
                    self.sent = {}
        except apart.Gone:
            self.sent = {}
            return None
        return out

    def __call__(self, st, v, pose, herr=0.1):
        """[(a, what pair(a, v) says)] of those that count, or [] if none does or the other program isn't there."""
        if st.key is not self.key:
            self.key, self.sent = st.key, {}
        some = beside(st, v, pose, herr)
        if not some:
            return []
        try:
            for _ in range(2):
                new = [a for a in some if self.sent.get(a.n) != st._lens(a).key]
                now = Photo(st, v)
                now.n = "now"
                self.other.ask("photos", [Photo(st, a) for a in new] + [now], most_s=4.0)
                self.sent.update((a.n, st._lens(a).key) for a in new)
                got = self.other.ask("pairs", [(a.n, "now") for a in some], most_s=4.0)
                if got != "gone":
                    return [(a, p) for a, p in zip(some, got) if p is not None and p["n"] >= ENOUGH]
                self.sent = {}
        except apart.Gone:
            self.sent = {}
        return []
