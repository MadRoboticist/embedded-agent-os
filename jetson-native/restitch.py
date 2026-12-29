#!/usr/bin/env python3
"""Putting his map together again with the help of an API. Only when a person presses the button, see awareness.Awareness.restitch.

An API can't measure, but it recognizes the same barrel in two photos where landmarks fail: from another side, or with little
in the photo to go by. So one request shows it his photos with numbers, and where he believes each was taken. It answers which
photos show the same spots. That is only a hint where to look: for each pair he compares the details around these spots himself,
and only what holds then becomes a link between the photos. An answer that is wrong changes nothing.

The answer is kept beside the map (restitch.json), so nothing is asked twice about the same photos, and so is how the map was
before, to put it back. Python 3.6, OpenCV 4.1.1. Test: test_restitch.py"""
import json
import math
import os

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import simulator
import stitch

MOST = 24                       # photos in a request
COLS, ROWS, TILE_W, TILE_H, HEAD = 4, 3, 320, 240, 26
PAIRS, SPOTS = 40, 8            # taken from an answer at most
AROUND = 0.11                   # of the width: so far from where the answer puts it a detail may be
HOLDS, SHARE, OFF_PX = 18, 0.5, 2.0     # so many details of a pair must agree on one movement of the camera, so exactly
BESIDE = 30                     # pairs that have become neighbours are compared too

SYSTEM = ("You help a small robot to put its map together. You get its photos on contact sheets; each photo has its number above it. "
          "Find pairs of photos that show the same real, fixed spot, and mark that spot in both. Answer with JSON only:\n"
          "{\"pairs\": [{\"a\": 1, \"b\": 5, \"same\": [[\"red barrel, top left corner\", ax, ay, bx, by], ...]}, ...]}\n"
          "ax, ay: percent of the width from the left and of the height from the top of photo a (0 to 100); bx, by the same in photo b. "
          "3 to 6 spots for each pair, far apart from each other in the photo: corners of things, marks on the wall or floor, legs, handles. "
          "Never use people, animals, reflections, shadows or parts of the robot. Only pairs that you are sure of: things that merely look alike "
          "(two equal chairs) don't count. Most useful are pairs that connect groups of photos which would not be connected otherwise, "
          "then photos whose place looks wrong. At most %d pairs." % PAIRS)


def choose(st):
    """The views to ask about: those that hang loose first, and else spread over all places and directions. Always the same for the same map."""
    with st.lock:
        views, links = [v for v in st.views if v.jpeg and v.cam is None], list(st.links)
    if len(views) <= MOST:
        return views
    firm = dict((v.n, 0) for v in views)
    for a, b, _, _, how in links:
        if how != "moves":
            for n in (a, b):
                if n in firm:
                    firm[n] += 1
    at = np.array([[v.pose[0], v.pose[1], 0.8 * math.sin(v.pose[2]), 0.8 * math.cos(v.pose[2])] for v in views])
    loose = np.array([1.6 if not firm[v.n] else 1.0 for v in views])
    out, far = [0], np.hypot(*(at - at[0]).T[:2]) + np.hypot(*(at - at[0]).T[2:])
    while len(out) < MOST:
        i = int(np.argmax(far * loose))
        out.append(i)
        far = np.minimum(far, np.hypot(*(at - at[i]).T[:2]) + np.hypot(*(at - at[i]).T[2:]))
        far[out] = -1.0
    return [views[i] for i in sorted(out)]


def sheets(views):
    """The photos with their numbers, as JPEGs of up to COLS x ROWS."""
    out = []
    for k in range(0, len(views), COLS * ROWS):
        part = views[k:k + COLS * ROWS]
        pic = np.zeros((((len(part) - 1) // COLS + 1) * (TILE_H + HEAD), min(COLS, len(part)) * TILE_W, 3), np.uint8)
        for i, v in enumerate(part):
            x, y = i % COLS * TILE_W, i // COLS * (TILE_H + HEAD)
            img = cv2.imdecode(np.frombuffer(v.jpeg, np.uint8), cv2.IMREAD_COLOR)
            pic[y + HEAD:y + HEAD + TILE_H, x + 1:x + TILE_W - 1] = cv2.resize(img, (TILE_W - 2, TILE_H), interpolation=cv2.INTER_AREA)
            cv2.putText(pic, "%d" % (k + i + 1), (x + 6, y + HEAD - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        out.append(cv2.imencode(".jpg", pic, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes())
    return out


def text(views):
    """What he believes: from where and in which direction each photo was taken."""
    first, rows = views[0].pose, []
    for i, v in enumerate(views):
        x, y, h = stitch.sub(first, v.pose)
        rows.append("%d: %s camera, looks %d\u00b0, from %.1f, %.1f" % (i + 1, "back" if v.back else "upper front" if stitch.which(v) == stitch.UP else "front", round(math.degrees(h)) % 360, x, y))
    return ("Where he believes the photos were taken (may be wrong). Direction clockwise from photo 1; place in metres to the right and ahead of photo 1. "
            "The front camera sees %d\u00b0 from side to side, the back one %d\u00b0.\n" % (round(simulator.size("fov")), round(simulator.size("back_fov"))) + "\n".join(rows))


def read(got, count):
    """The answer as [(index of a, index of b, [(name, ax, ay, bx, by) in parts of 1])]. Whatever is no pair is left out. ValueError if it is something else."""
    if not isinstance(got, dict) or not isinstance(got.get("pairs"), list):
        raise ValueError("the answer was not a list of pairs")
    out, seen = [], set()
    for p in got["pairs"][:PAIRS]:
        if not isinstance(p, dict) or not isinstance(p.get("same"), list):
            continue
        a, b = p.get("a"), p.get("b")
        if not all(isinstance(k, int) and not isinstance(k, bool) and 1 <= k <= count for k in (a, b)) or a == b or (min(a, b), max(a, b)) in seen:
            continue
        spots = []
        for s in p["same"][:SPOTS]:
            if isinstance(s, (list, tuple)) and len(s) == 5 and all(isinstance(x, (int, float)) and not isinstance(x, bool) and 0 <= x <= 100 for x in s[1:]):
                spots.append((str(s[0])[:60],) + tuple(x / 100.0 for x in s[1:]))
        if len(spots) >= 2:
            seen.add((min(a, b), max(a, b)))
            out.append((a - 1, b - 1, spots))
    return out


def _guided(a, b, spots):
    """Details of two views that belong together, looked for around where the spots say: pairs of indices. They must also fit one
    movement of the camera, exactly: details that were only taken because they are the nearest don't."""
    size = lambda v: np.array([v.size[1], v.size[0]], float)
    pa = np.array([s[1:3] for s in spots]) * size(a)
    pb = np.array([s[3:5] for s in spots]) * size(b)
    if len(a.at) < 2 or len(b.at) < 2 or max(np.ptp(pa[:, 0]), np.ptp(pa[:, 1])) < 0.06 * a.size[1]:
        return None
    m, _ = cv2.estimateAffinePartial2D(pa.astype(np.float32).reshape(-1, 1, 2), pb.astype(np.float32).reshape(-1, 1, 2), method=cv2.LMEDS if len(pa) > 3 else cv2.RANSAC,
                                       ransacReprojThreshold=AROUND * b.size[1])
    if m is None or not np.isfinite(m).all() or not 0.3 < math.hypot(m[0, 0], m[1, 0]) < 3.3 or abs(math.atan2(m[1, 0], m[0, 0])) > 0.5:
        return None                         # his cameras don't lie on their side
    there = a.at.astype(float).dot(m[:, :2].T) + m[:, 2]
    bits = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1).astype(np.int32)
    want, away = {}, AROUND * b.size[1]
    for i in range(len(a.at)):
        k = np.nonzero(np.abs(b.at - there[i]).max(1) < away)[0]
        if len(k):
            d = bits[np.bitwise_xor(b.what[k], a.what[i])].sum(1)
            o = np.argsort(d)
            if d[o[0]] < 64 and (len(o) < 2 or d[o[0]] < 0.88 * d[o[1]]):
                j = int(k[o[0]])
                if j not in want or d[o[0]] < want[j][1]:
                    want[j] = i, int(d[o[0]])
    pairs = np.array([(i, j) for j, (i, _) in want.items()], int).reshape(-1, 2)
    if len(pairs) and stitch.which(a) == stitch.which(b):     # what is at the same place in both photos is a part of himself
        pairs = pairs[np.abs(a.at[pairs[:, 0]].astype(float) - b.at[pairs[:, 1]]).max(1) > 3.0]
    if len(pairs) < HOLDS:
        return None
    f, on = cv2.findFundamentalMat(a.at[pairs[:, 0]].astype(np.float32), b.at[pairs[:, 1]].astype(np.float32), cv2.FM_RANSAC, OFF_PX, 0.999)
    if f is None or on is None:
        return None
    on = on.ravel() > 0
    return pairs[on] if on.sum() >= max(HOLDS, SHARE * len(pairs)) else None


def _spots(links):
    """{number of a view: name of the spot} for views that were taken while he only turned (around.py). That he believes two
    photos to be close to each other is not enough: his map may be wrong, which is why he asks."""
    at = {}

    def top(n):
        while at.setdefault(n, n) != n:
            n = at[n]
        return n
    for a, b, p, _, how in links:
        if how == "landmarks" and p[0] == p[1] == 0.0:
            at[top(a)] = top(b)
    return dict((n, top(n)) for n in at)


def measure(st, a, b, spots, turned_only=False):
    """The link from view a to b as he measures it himself with the hint of the spots, or None if it doesn't hold."""
    pairs = _guided(a, b, spots)
    if pairs is None:
        return None
    la, lb = st._lens(a), st._lens(b)
    bearing = lambda lens, p: np.arctan2(*lens.rays(p.astype(float))[:, :2].T)
    turn = float(np.median(bearing(la, a.at[pairs[:, 0]]) - bearing(lb, b.at[pairs[:, 1]])))
    rel = stitch.sub(a.pose, b.pose)
    if turned_only and stitch.which(a) == stitch.which(b):
        got = st.spun(a, b, pairs)
        if got is not None:
            return (0.0, 0.0, got[0]), np.diag([0.04 ** -2, 0.04 ** -2, got[2] ** -2]), "landmarks"
    got = st.by_landmarks(a, b, (rel[0], rel[1], turn), pairs)
    if got is None or math.hypot(got[0][0], got[0][1]) > 6.0:
        return None
    return got[0], st._sober(got[1], 0.03, 0.01), "landmarks"


def energy(poses, links):
    """How much the links are bent, the way Stitch.solve() counts it."""
    out = 0.0
    for a, b, p, info, _ in links:
        if a in poses and b in poses:
            x, y, h = stitch.sub(poses[a], poses[b])
            e = np.array([x - p[0], y - p[1], stitch.turned(h - p[2])])
            c = float(e.dot(np.asarray(info)).dot(e))
            out += c if c < 16 else 8 * math.sqrt(c) - 16
    return out


def laid_out(views, links):
    """All places anew, one view after the other along the firmest links, beginning with the first one."""
    ways = {}
    for a, b, p, info, how in links:
        firm = (how != "moves", float(np.asarray(info)[2][2]))
        ways.setdefault(a, []).append((firm, b, tuple(p)))
        ways.setdefault(b, []).append((firm, a, stitch.sub(tuple(p), (0.0, 0.0, 0.0))))
    at, left = {}, dict((v.n, v.pose) for v in views)
    while left:
        n = next(v.n for v in views if v.n in left)
        at[n] = left.pop(n)
        edge = list(ways.get(n, []))
        edge = [(f, n, b, p) for f, b, p in edge]
        while edge:
            i = max(range(len(edge)), key=lambda k: edge[k][0])
            _, a, b, p = edge.pop(i)
            if b not in left:
                continue
            left.pop(b)
            at[b] = tuple(float(x) for x in stitch.add(at[a], p))
            edge += [(f, b, c, q) for f, c, q in ways.get(b, []) if c in left]
    return at


def _settle(st):
    """The places with the least energy, from where the views are now and from laying them out anew."""
    st.solve()
    now = st.poses()
    with st.lock:
        views, links = list(st.views), list(st.links)
    new = laid_out(views, links)
    for v in views:
        v.pose = new[v.n]
    st.solve()
    if energy(st.poses(), links) >= energy(now, links) - 1e-6:
        for v in views:
            v.pose = now[v.n]


def _redrawn(st):
    with st.lock:
        st._canvas = None
        st.version += 1
        st.points_version += 1
    st.save()


def apply(st, views, pairs):
    """Measure the pairs that the answer names, and fit all views together anew. {"named", "held", "new", "moved", "names"}; moved: by
    how much the photo that went farthest was moved, (metres, degrees). names: {number of a view: [(name, x, y)]} of pairs that held."""
    before, had = st.poses(), set((l[0], l[1]) for l in st.links if l[4] != "moves")
    old = [[a, b, list(p), np.asarray(i).tolist(), k] for a, b, p, i, k in st.links]
    held, names, here, spot = [], {}, set(before), _spots(st.links)
    for i, k, spots in pairs:
        a, b = views[i], views[k]
        if a.n not in here or b.n not in here:
            continue
        got = measure(st, a, b, spots, a.n in spot and spot[a.n] == spot.get(b.n))
        if got is None:
            continue
        held.append((a.n, b.n) + got)
        for name, ax, ay, bx, by in spots:
            names.setdefault(a.n, []).append((name, ax, ay))
            names.setdefault(b.n, []).append((name, bx, by))
    new = [l for l in held if (l[0], l[1]) not in had and (l[1], l[0]) not in had]
    out = {"named": len(pairs), "held": len(held), "new": len(new), "moved": (0.0, 0.0), "names": names}
    if not new:
        return out
    keep(st, undo={"poses": dict((str(n), list(p)) for n, p in before.items()), "links": old})
    with st.lock:
        st.links += new
    _settle(st)
    # What has come to lie side by side by now may have more in common
    linked, tried, more = set((l[0], l[1]) for l in st.links if l[4] != "moves"), set(), []
    for v in list(st.views):
        for a in st.near_views(v.pose, 1.0, 0.6)[:4]:
            key = (min(a.n, v.n), max(a.n, v.n))
            if a is v or key in tried or len(tried) >= BESIDE or (a.n, v.n) in linked or (v.n, a.n) in linked or a.back != v.back:
                continue
            tried.add(key)
            got = st.fit(a, v, stitch.sub(a.pose, v.pose))
            if got and got[2] == "landmarks":
                more.append((a.n, v.n) + tuple(got))
    if more:
        with st.lock:
            st.links += more
        _settle(st)
    after = st.poses()
    out["moved"] = (max(math.hypot(after[n][0] - before[n][0], after[n][1] - before[n][1]) for n in after),
                    max(abs(math.degrees(stitch.turned(after[n][2] - before[n][2]))) for n in after))
    _redrawn(st)
    return out


def put_back(st):
    """The map as it was before apply(). What he added since goes along with its neighbour. False if there is nothing to put back."""
    old = kept(st).get("undo")
    if not old:
        return False
    was, now = dict((int(n), tuple(p)) for n, p in old["poses"].items()), st.poses()
    both = [n for n in now if n in was]
    if not both:
        return False
    with st.lock:
        for v in st.views:
            if v.n in was:
                v.pose = was[v.n]
            else:
                n = min(both, key=lambda n: math.hypot(now[n][0] - now[v.n][0], now[n][1] - now[v.n][1]))
                v.pose = tuple(float(x) for x in stitch.add(was[n], stitch.sub(now[n], now[v.n])))
        here = set(now)
        st.links = [(a, b, tuple(p), np.array(i), k) for a, b, p, i, k in old["links"] if a in here and b in here] + [l for l in st.links if l[0] not in was or l[1] not in was]
        for v in st.views if old.get("sizes") else []:      # rebuild.py: measured with another lens
            if v.cam is None:
                v.sure[:], v.cloud, v.shape = 0, v.cloud[:0], None
                st._place_details(v)
    if old.get("sizes"):
        import simulator
        simulator.request({"action": "set", "values": old["sizes"]})
    keep(st, undo=None, spots=dict(kept(st).get("spots") or {}, tried=[]))
    _redrawn(st)
    return True


# ------------------------------------------------------------- what is kept beside the map

def kept(st):
    try:
        with open(os.path.join(st.folder, "restitch.json"), encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, IOError, ValueError):
        return {}


def keep(st, **new):
    data = dict(kept(st), **new)
    if not os.path.isdir(st.folder):
        os.makedirs(st.folder)
    path = os.path.join(st.folder, "restitch.json")
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)
