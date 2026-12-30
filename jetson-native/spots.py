#!/usr/bin/env python3
"""Tying together the spots where he turned once around (around.py), and learning from a full circle what his cameras see.

While he drives, a new photo is compared with the few that lie near where he believes he is. If that is wrong, the right ones
are never looked at. So when he has turned around somewhere, everything seen from there is compared with everything seen from each
other spot, wherever he believed that to be. From two places the same things are seen in other directions, and only one way from
one place to the other explains all of these directions at once. No distances are needed for that. How far it was, the floor tells.

  circle   a full turn has 360 degrees: how wide a camera sees and how far down it points follow from that
  tie      the way from one group of photos to another, or None if not much more fits than by chance
  groups   which photos hold together by what they show. relief.py and stitch.py only draw those that he can put in their place

Python 3.6, OpenCV 4.1.1. Test: test_spots.py"""
import heapq
import math

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import scans
import stitch

EXACT = 0.010                   # radians: so well the directions of one thing must fit
LEAST, CLEAR = 40, 2.0          # so many things must fit, and so many times more than by chance
WIDE, SHARE = 5, 0.3            # in so many directions (of 20 degrees each), and so much of all that looks alike
LONG = 0.12                     # of the width of a picture: shorter upright edges may be anything
USUAL = 15.0, 0.0              # how far down his cameras point as far as anybody has said: in front, behind
FULL = 24                       # photos of each group that are compared
SURE_TURN = 0.35                # radians: so far off a full turn by the motion sensor may be
SHOW_M, SHOW_H = 0.5, 0.15      # a group is drawn if its place beside the largest one is known like this, even if no photo ties them
TRY = 10                        # photos of a group with which a second try is made
VOTE_M, VOTE_H = 0.25, 0.07     # so near each other two of them must put the group
SURE_M, SURE_H = 0.10, 0.05     # a way by wheels and cameras that is known like this holds two photos together as well


def groups(views, links):
    """{number of a view: number of its group}. A group holds together by what the photos show, or by moves that were measured well."""
    at = dict((v.n, v.n) for v in views)

    def top(n):
        while at[n] != n:
            at[n] = at[at[n]]
            n = at[n]
        return n
    for a, b, _, info, how in links:
        if a in at and b in at:
            if how == "moves":
                i = np.asarray(info)
                if i[0][0] < SURE_M ** -2 or i[1][1] < SURE_M ** -2 or i[2][2] < SURE_H ** -2:
                    continue
            at[top(a)] = top(b)
    return dict((n, top(n)) for n in at)


def shown(views, links):
    """Numbers of the views whose place on the map is known: the largest group, and every other one from which a chain of measured moves leads
    there that is good enough. And where he is at now, that he always sees grow."""
    of = groups(views, links)
    many = {}
    for v in views:
        many[of[v.n]] = many.get(of[v.n], 0) + 1
    if not many:
        return set()
    main = max(many, key=lambda g: many[g])
    beside_ = {}
    for a, b, p, info, how in links:
        if a in of and b in of:
            c = np.linalg.inv(np.asarray(info, float) + np.eye(3) * 1e-6)
            way = max(c[0, 0], c[1, 1]), c[2, 2], math.hypot(p[0], p[1])
            beside_.setdefault(a, []).append((b, way))
            beside_.setdefault(b, []).append((a, way))
    # From the largest group outward, the surest way first. Within a group nothing is added: there the photos hold each other
    best = dict((v.n, (0.0, 0.0)) for v in views if of[v.n] == main)
    queue, done = [(0.0, n) for n in best], set()
    heapq.heapify(queue)
    members = {}
    for v in views:
        members.setdefault(of[v.n], []).append(v.n)
    while queue:
        _, n = heapq.heappop(queue)
        if n in done:
            continue
        done.add(n)
        m, h = best[n]
        for o, (dm, dh, far) in beside_.get(n, ()):
            if o in done:
                continue
            m2, h2 = (m, h) if of[o] == of[n] else (m + dm + h * far ** 2, h + dh)
            if m2 > SHOW_M ** 2 or h2 > SHOW_H ** 2:
                continue
            if o not in best or m2 + h2 < sum(best[o]):
                best[o] = m2, h2
                heapq.heappush(queue, (m2 + h2, o))
    good = set(of[n] for n in done) | {of[views[-1].n]}
    return set(n for g in good for n in members[g])


def second_try(st, stop=lambda: False, tried=()):
    """The photos that hang together with none of the largest group are compared with all of it again: since they were taken he has seen more, and
    knows better how his cameras sit. One photo may be mistaken, so two must put their group at the same place, each by itself, or one photo and the
    shape of the room. (key of what was tried, links to add or [], numbers of the group), or None when there is nothing left to try."""
    views, links = list(st.views), list(st.links)
    of = groups(views, links)
    members = {}
    for v in views:
        members.setdefault(of[v.n], []).append(v)
    if len(members) < 2:
        return None
    main = max(members, key=lambda g: len(members[g]))
    big = members[main]
    for g in sorted(members, key=lambda g: -len(members[g])):
        G = members[g]
        key = [min(v.n for v in G), len(G), len(big) // 10]     # again when the largest has grown by some
        if g == main or key in tried:
            continue
        step = max(1, len(G) // TRY)
        votes, anchor = [], G[0]
        for v in G[::step][:TRY + 1]:
            got = _where(st, v, big, stop)
            if stop():
                return key, None, []
            for a, link in got:
                votes.append((stitch.add(stitch.add(a.pose, link[0]), stitch.sub(v.pose, anchor.pose)), a, v, link))
        best = []
        for at, _, _, _ in votes:
            near = [o for o in votes if math.hypot(o[0][0] - at[0], o[0][1] - at[1]) < VOTE_M and abs(stitch.turned(o[0][2] - at[2])) < VOTE_H]
            best = max(best, near, key=lambda n: len(set((o[2].n, o[3][2] == "landmarks") for o in n)))
        ways = lambda some: len(set((o[2].n, o[3][2] == "landmarks") for o in some))
        others = [o for o in votes if not any(o is b for b in best)]
        if ways(best) >= 2 and ways(best) >= 2 * ways(others) and any(o[3][2] == "landmarks" for o in best):
            return key, [(a.n, v.n) + tuple(link) for _, a, v, link in best], [v.n for v in G]
        return key, [], [v.n for v in G]
    return None


def _where(st, v, big, stop):
    """[(view of the largest group, link from it)]: where v was taken by what it shows, without any idea, and by the shape of the room from about there."""
    found = []
    for a in big:
        if stop():
            return []
        got = st.by_landmarks(a, v)
        if got and got[2] >= stitch.SURE:
            found.append((got[2], a, got))
    if not found:
        return []
    n, a, got = max(found, key=lambda f: f[0])
    at = stitch.add(a.pose, got[0])
    for m, b, other in found:                   # two things that look alike
        p = stitch.add(b.pose, other[0])
        if m > 0.7 * n and (math.hypot(p[0] - at[0], p[1] - at[1]) > 0.8 or abs(stitch.turned(p[2] - at[2])) > 0.3):
            return []
    out = [(a, (got[0], st._sober(got[1], 0.03, 0.01), "landmarks"))]
    near = sorted((b for b in big if math.hypot(b.pose[0] - at[0], b.pose[1] - at[1]) < 1.5), key=lambda b: math.hypot(b.pose[0] - at[0], b.pose[1] - at[1]) + abs(stitch.turned(b.pose[2] - at[2])))
    for b in [b for b in near if b.far is not None and abs(stitch.turned(b.pose[2] - at[2])) < 0.8][:2] if v.far is not None else []:
        s = st.by_shape(b, v, stitch.sub(b.pose, at), 0.2, 0.1)
        if s is not None and scans.held(s[1])[0] < 0.1:
            out.append((b, s))
            break
    for b in [b for b in near if b.scan is not None][:2] if v.scan is not None else []:
        s = scans.match(b.scan, v.scan, stitch.sub(b.pose, at), 0.3, 0.12)
        if s is not None and scans.held(s[1])[0] < scans.WEAK_M:
            out.append((b, (s[0], s[1], "laser")))
            break
    return out


def rings(views, links):
    """The spots where he turned: [[views in the order in which they were taken]], those with a few photos only."""
    import restitch
    views = [v for v in views if stitch.which(v) != stitch.UP]          # those only help to tie two spots, see beside()
    spot, out = restitch._spots(links), {}
    for v in views:
        if v.n in spot:
            out.setdefault(spot[v.n], []).append(v)
    # The photos of each camera hang together among themselves. Those that were taken in turns are of the same place
    order = dict((v.n, i) for i, v in enumerate(views))
    front = [r for r in out.values() if not r[0].back and len(r) >= 4]
    alone = []
    for r in [r for r in out.values() if r[0].back]:
        a, b = order[r[0].n], order[r[-1].n]
        both = [(min(b, order[f[-1].n]) - max(a, order[f[0].n]), k) for k, f in enumerate(front)]
        if both and max(both)[0] > 0.5 * (b - a):
            front[max(both)[1]] += r
        elif len(r) >= 12:                      # the camera in front saw nothing to go by, like bare floor
            alone.append(sorted(r, key=lambda v: order[v.n]))
    # Photos with too little in them to be sure of are from there too, if they were taken in between
    front = [sorted(r, key=lambda v: order[v.n]) for r in front]
    taken = set(v.n for r in front for v in r)
    front = [r + [v for v in views[order[r[0].n]:order[r[-1].n]] if v.n not in taken and v.cam is None] for r in front if len(r) >= 8]
    front = [sorted(r, key=lambda v: order[v.n]) for r in front]
    return sorted([r for r in front if len(r) >= 8] + alone, key=lambda r: order[r[0].n])


def beside(st, ring):
    """What the face camera took during such a turn. It looks ahead, where the one in front may only see floor."""
    order = dict((v.n, i) for i, v in enumerate(st.views))
    if any(v.n not in order for v in ring):
        return []
    x, y = np.median([v.pose[:2] for v in ring], 0)
    return [v for v in st.views[order[ring[0].n]:order[ring[-1].n] + 3] if stitch.which(v) == stitch.UP and math.hypot(v.pose[0] - x, v.pose[1] - y) < 0.2]


# ------------------------------------------------------------- a full circle

def by_moves(ring):
    """{number of a view: how far he had turned} by his motion sensor and the laser scanner, or {} if they didn't follow all of a turn well.
    For when the camera in front has nothing to go by, since it looks at the floor."""
    views = [v for v in ring if v.odo]
    if len(views) < 12 or abs(views[-1].odo[1][1] - views[0].odo[1][1]) > SURE_TURN:
        return {}
    at = np.unwrap([v.odo[0][2] - (math.pi if v.back else 0.0) for v in views])
    return dict((v.n, float(h - at[0])) for v, h in zip(views, at)) if np.ptp(at) > 4.2 else {}


def circle(st, ring, back, stop=lambda: False):
    """(tilt, angle of view) in degrees of a camera, from the photos of one full turn, or None if it isn't closed or not clear.
    The camera in front sits above his axle, so its turns add up to a full one. The back one swings around him, and what is near moves
    by more: it is measured by the turns that the front one saw."""
    front = [v for v in ring if not v.back and v.jpeg and v.cam is None]
    got = _front(st, front, stop)
    if not back:
        return got and got[:2]
    turned, at, now = got[2] if got else {}, {} if got else by_moves(ring), None              # {number of a front view: how far he had turned}
    for v in ring if got else ():
        if v.back and now in turned:
            at[v.n] = turned[now]
        elif not v.back:
            now = v.n
    views, sets = [v for v in ring if v.n in at and v.jpeg and v.cam is None], []
    wide = len(views) > 1 and np.median(np.abs(np.diff([at[v.n] for v in views]))) > 0.2        # few photos, far apart
    for a, b in list(zip(views, views[1:] if wide else views[3:])) + list(zip(views, views[2:])):
        got = _pair(st, a, b, 15)
        if stop():
            return None
        if got is not None and 0.08 < abs(at[b.n] - at[a.n]) < 0.6:
            sets.append(got[:2] + (at[b.n] - at[a.n],))
    if len(sets) < 10:
        return None
    sets = [sets[k] for k in np.linspace(0, len(sets) - 1, min(len(sets), 36)).astype(int)]
    mount, (h, w) = dict(st.mount(True)), views[0].size
    seen = {}

    def cost(fov):
        fov = round(fov, 2)
        if fov not in seen:
            seen[fov] = None if stop() or not 25 < fov < 130 else st._tilt_from(sets, dict(mount, fov=fov), w, h, True, True)
        return seen[fov][1] if seen[fov] else 99.0
    best, step = min(np.arange(36.0, 112.0, 6.0), key=cost), 3.0
    while step > 0.4:
        best = min((best, best - step, best + step), key=cost)
        step /= 2.0
    got = seen[round(best, 2)]
    if stop() or got is None or got[1] > 3.5 or abs(got[0]) > 50:
        return None
    return round(got[0], 2), round(float(best), 2)


def back_alone(st, views, stop=lambda: False):
    """(tilt, angle of view) of the back camera from its own photos of one full turn: it needs neither the camera in front nor a count of the turn.
    None if a part of the turn is missing or they don't fit."""
    views = [v for v in views if v.back and v.jpeg and v.cam is None]
    if len(views) >= 12 and by_moves(views):                # his other senses know how far he turned: then what is close doesn't mislead it
        got = circle(st, views, True, stop)
        if got is not None:
            return got
    got = _front(st, views, stop, True) if len(views) >= 12 else None
    return got and got[:2]


def learn(st, ring, stop=lambda: False):
    """What a full turn says about how his cameras sit: {"tilt", "fov", "back_tilt", "back_fov", "back_yaw"}, or those of them that are
    clear. The map isn't changed."""
    out, keep = {}, st.mount
    try:
        now = {False: dict(keep(False)), True: dict(keep(True))}
        st.mount = lambda back=False: now[bool(back)]
        got = circle(st, ring, False, stop)
        if got is not None:
            now[False].update(tilt=got[0], fov=got[1])
            out.update(tilt=got[0], fov=got[1])
        alone = back_alone(st, ring, stop)
        if not alone and got is None and not by_moves(ring):
            return {}
        st.back_alone = False
        for last in (False, True):              # which way the back camera points, and how wide it sees, depend on each other
            got = circle(st, ring, True, stop)
            if got is None:
                break
            now[True].update(tilt=got[0], fov=got[1])
            side = yaw(st, ring, stop)
            if side is None:
                break
            now[True]["yaw"] = side
            if last:
                got = circle(st, ring, True, stop) or got
                out.update(back_tilt=got[0], back_fov=got[1], back_yaw=side)
        if "back_tilt" not in out and alone:    # how far aside it points isn't clear, but the rest is
            out.update(back_tilt=alone[0], back_fov=alone[1])
            st.back_alone = True
        return {} if stop() else out
    finally:
        st.mount = keep


def upright(photos, fov):
    """How far down a camera points and how far it leans, by the edges in its photos: most long ones that are nearly upright belong to posts,
    legs, shelves and doors, and those meet in one point straight below him. (tilt, lean) in degrees, or None if that isn't clear. Not very
    exact, but it depends on nothing else that he believes, so it tells whether the rest can be true. photos: pictures in color."""
    parts = []
    for img in photos:
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (0, 0), 1.0)
        h, w = g.shape
        l = cv2.HoughLinesP(cv2.Canny(g, 40, 110), 1, math.pi / 360, 30, minLineLength=int(w * LONG), maxLineGap=4)
        if l is not None:
            s = l.reshape(-1, 4).astype(float) / w                      # in widths of the picture, from its middle
            s[:, 0::2] -= 0.5
            s[:, 1::2] -= 0.5 * h / w
            d = s[:, 2:] - s[:, :2]
            parts.append(s[np.abs(d[:, 0]) < 0.6 * np.abs(d[:, 1])][:60])
    # What stays at its place in the picture while he turns is on himself: his arms are upright, too
    own = [np.zeros(len(p), int) for p in parts]
    for i, p in enumerate(parts):
        for k, q in enumerate(parts):
            if i != k and len(p) and len(q):
                a, b = (p[:, 0] + p[:, 2])[:, None] / 2, (q[:, 0] + q[:, 2])[None] / 2
                lean = np.abs(np.arctan2(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])[:, None] - np.arctan2(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])[None])
                own[i] += ((np.abs(a - b) < 0.012) & (np.minimum(lean, math.pi - lean) < 0.03)).any(1)
    parts = [p[o < max(2, 0.25 * len(parts))] for p, o in zip(parts, own)]
    s = np.concatenate(parts) if parts else np.zeros((0, 4))
    if len(s) < 25:
        return None
    m, d = (s[:, :2] + s[:, 2:]) / 2, s[:, 2:] - s[:, :2]
    long_, f = np.hypot(d[:, 0], d[:, 1]), 0.5 / math.tan(math.radians(fov) / 2)

    def much(t, r):
        x, y, z = math.sin(r) * math.cos(t), math.cos(r) * math.cos(t), math.sin(t)      # down, as the camera sees it
        a, b = f * x - m[:, 0] * z, f * y - m[:, 1] * z
        off = np.abs(d[:, 0] * b - d[:, 1] * a) / (long_ * np.hypot(a, b) + 1e-9)
        return float((np.minimum(long_, 0.3) * np.exp(-(off / 0.03) ** 2)).sum())
    tilts, leans = np.arange(-20, 51, 2.0), np.arange(-8, 8.1, 2.0)
    all_ = np.array([[much(math.radians(t), math.radians(r)) for r in leans] for t in tilts])
    i, k = np.unravel_index(int(np.argmax(all_)), all_.shape)
    other = all_[np.abs(tilts - tilts[i]) >= 12].max()
    if all_[i, k] < 1.2 * other or all_[i, k] < 0.25 * np.minimum(long_, 0.3).sum() or i in (0, len(tilts) - 1):
        return None
    near = slice(max(0, i - 2), i + 3)
    part = np.maximum(all_[near, k] - other, 0)
    return round(float((tilts[near] * part).sum() / part.sum()), 1), float(leans[k])


def believable(st, ring, got):
    """Of what learn() says, only what can be true: ({name: value}, {name: what upright edges say of the tilt}). A real lens bends the picture
    a little, and that can turn a full circle into a wrong tilt."""
    out, edges = {}, {}
    for back in (False, True):
        pre = "back_" if back else ""
        now = st.mount(back)
        photos = [st._picture(v) for v in ring if v.back == back and v.jpeg and v.cam is None][:40]
        fov = got.get(pre + "fov", now["fov"])
        up = upright(photos, fov)
        if up is not None:
            edges[pre + "tilt"] = up[0]
        if pre + "tilt" not in got or pre + "fov" not in got or not 40 <= fov <= 100:
            continue
        tilt = got[pre + "tilt"]
        if up is not None:
            if abs(tilt - up[0]) > 6:
                continue
        elif min(abs(tilt - now["tilt"]), abs(tilt - USUAL[back])) > (15 if back else 5) or abs(fov - 60) > 12:
            continue
        out.update((k, v) for k, v in got.items() if k.startswith("back_") == back)
    if "fov" in got and "fov" not in out and not getattr(st, "back_alone", False):       # the back one was measured by what the front one saw
        out = {}
    return out, edges


def _front(st, views, stop, back=False):
    """(tilt, angle of view, {number of a view: how far he had turned}), from what one camera saw of a full turn and nothing else."""
    if len(views) < 12:
        return None
    mount, (h, w) = dict(st.mount(back)), views[0].size
    chain, total, close = [], 0.0, None
    path, k = [views[0]], 0
    while k < len(views) - 1:
        for n in range(k + 1, min(k + 4, len(views))):          # a photo that is too dark or blurred is passed over
            got = _pair(st, views[k], views[n])
            if stop():
                return None
            if got is not None:
                break
        else:
            if k > 0.7 * len(views):
                break
            return None                         # a gap: how far he turned there is not known
        chain.append(got)
        path.append(views[n])
        k = n
    views = path
    for j in range(1, len(views)):              # the first photos that were seen again
        total += chain[j - 1][2]
        for i in range(0, 4) if abs(total) > 4.2 else ():
            got = _pair(st, views[i], views[j], 40) if i < j - 8 else None
            if stop():
                return None
            if got is not None and (close is None or len(got[0]) > len(close[2][0])):
                close = i, j, got
    if close is None:
        return None
    i, j, last = close
    way, fov = 1.0 if total > 0 else -1.0, float(mount["fov"])
    for _ in range(6):
        k = math.tan(math.radians(fov) / 2) / math.tan(math.radians(mount["fov"]) / 2)
        got = None if stop() else st._tilt_from([(a, b, t * k) for a, b, t in chain + [last]], dict(mount, fov=fov), w, h, True)
        if got is None:
            return None
        over = way * (sum(got[2][i:j]) - got[2][-1]) - 2 * math.pi        # more than a full turn, with such a lens
        if abs(over) < 0.01:
            break
        fov = math.degrees(2 * math.atan(math.tan(math.radians(fov) / 2) * 2 * math.pi / (2 * math.pi + over)))
        if not 25 < fov < 130:
            return None
    if abs(over) > 0.03 or got[1] > 2.2 or abs(got[0]) > 50:
        return None
    sums = np.concatenate([[0.0], np.cumsum(got[2][:-1])])
    return round(got[0], 2), round(fov, 2), dict((v.n, float(s)) for v, s in zip(views, sums))


def _pair(st, a, b, least=25):
    """Details of two photos between which he turned: (places in a, places in b, about how far), or None."""
    got = st.spun(a, b)
    if got is None:
        return None
    m = stitch.same(a.what, b.what)
    p, q = a.at[m[:, 0]].astype(float), b.at[m[:, 1]].astype(float)
    ra, rb = st._lens(a).rays(p), st._lens(b).rays(q)
    turn = np.arctan2(ra[:, 0], ra[:, 1]) - np.arctan2(rb[:, 0], rb[:, 1])
    on = (np.abs(p - q).max(1) > 3.0) & (np.abs(turn - got[0]) < 0.12)
    if on.sum() < least:
        return None
    k = np.nonzero(on)[0]
    k = k[np.linspace(0, len(k) - 1, min(len(k), 100)).astype(int)]
    return p[k], q[k], got[0]


def yaw(st, ring, stop=lambda: False):
    """How many degrees the back camera points too far to its right, or None: what it saw of a full turn, beside what the front one saw of it."""
    got = _front(st, [v for v in ring if not v.back and v.jpeg and v.cam is None], stop)
    turned, now, A, B = got[2] if got else by_moves(ring), None, [], []
    if got is None:                             # then beside what his face camera saw
        ahead = by_moves(ring[:1] + beside(st, ring))
        first = ring[0]
        A = [(v, (0.0, 0.0, ahead[v.n])) for v in beside(st, ring) if v.n in ahead]
        B = [(v, (0.0, 0.0, turned[v.n] + math.pi)) for v in ring if v.back and v.n in turned]
        if len(A) < 10 or first.n not in turned or first.n not in ahead:
            return None
    for v in ring if got else ():
        if not v.back:
            now = v.n
            if now in turned:
                A.append((v, (0.0, 0.0, turned[now])))
        elif now in turned:
            B.append((v, (0.0, 0.0, turned[now] + math.pi)))
    if len(B) < 10:
        return None
    m = _matches(st, A, B, (0, 0, 0), (0, 0, 0), stop)
    if m is None or stop():
        return None
    weight = np.clip(np.abs(m[1][:, 2]) / 0.12, 0.15, 1.0)
    h = np.radians(np.arange(-40, 40.1, 0.25))

    def eyes(t):
        """The camera turns on its post: its place stays, only what it sees turns."""
        c, s, d = np.cos(t), np.sin(t), m[3]
        return m[0], m[1], m[2], np.stack([d[:, 0] * c + d[:, 1] * s, -d[:, 0] * s + d[:, 1] * c, d[:, 2]], 1)
    zero = np.zeros(1)
    many = np.array([_score(eyes(t), zero, zero, zero, 0.02, weight)[0] for t in h])
    many = np.convolve(many, np.ones(5) / 5, "same")
    k = int(np.argmax(many))
    other = many[np.abs(h - h[k]) > math.radians(8)].max()
    st.turned_by = float(math.degrees(h[k])), float(many[k]), float(other), len(m[0])
    if many[k] < 25 or many[k] < 1.35 * other or k in (0, len(h) - 1):
        return None
    near = np.abs(h - h[k]) < math.radians(3)
    part = many[near] - many[near].min()
    return round(st.mount(True).get("yaw", 0.0) + math.degrees(float((h[near] * part ** 3).sum() / (part ** 3).sum())), 1)


def across(st, a, b, about):
    """Two photos of one spot, one of each camera, that show the same things: (how far b looks to the right of a, how many things
    fit, how far off that may be), or None. about: (that by his moves, how far off it may be at most). The cameras sit apart, so what is
    near moves in the picture by more than what is far; only one angle explains all of it at whatever distance."""
    n = stitch.same(a.what, b.what)
    if len(n) < 20:
        return None
    half = (0.0, 0.0, 0.0)
    m = _rays(st, a, half, n[:, 0], half) + _rays(st, b, half, n[:, 1], half)
    h = about[0] + np.arange(-about[1], about[1] + 0.002, 0.004)
    zero = np.zeros(len(h))
    weight = np.clip(np.abs(m[1][:, 2]) / 0.12, 0.15, 1.0)
    many = np.convolve(_score(m, zero, zero, h, 0.015, weight), np.ones(3) / 3, "same")
    k = int(np.argmax(many))
    fits = _good(*[c[0] for c in _fit(m, zero[:1], zero[:1], h[k:k + 1])], exact=0.015)
    far = np.abs(h - h[k]) > 0.10
    if fits.sum() < 20 or fits.sum() < 0.5 * len(n) or many[k] < 8 or k in (0, 1, len(h) - 2, len(h) - 1) or far.any() and many[k] < 1.35 * many[far].max():
        return None
    near = np.abs(h - h[k]) < 0.03
    part = np.maximum(many[near] - 0.6 * many[k], 0)
    return float((h[near] * part).sum() / part.sum()), int(fits.sum()), 0.02


# ------------------------------------------------------------- one spot and another

def _some(views):
    """Not more of them than needed, in all directions. views: [(view, its place)]"""
    if len(views) <= FULL:
        return views
    at = np.array([[p[0], p[1], math.sin(p[2]), math.cos(p[2]), 2.0 * v.back, 2.0 * (stitch.which(v) == stitch.UP)] for v, p in views])
    out, far = [0], ((at - at[0]) ** 2).sum(1)
    while len(out) < FULL:
        i = int(np.argmax(far))
        out.append(i)
        far = np.minimum(far, ((at - at[i]) ** 2).sum(1))
    return [views[i] for i in sorted(out)]


def _rays(st, v, at, k, pose):
    """From where and in which direction details of a view were seen that was taken at a place, in the frame of pose."""
    lens, (x, y, h) = st._lens(v), stitch.sub(pose, at)
    r = lens.rays(v.at[k].astype(float))
    r = r / np.linalg.norm(r, axis=1)[:, None]
    c, s = math.cos(h), math.sin(h)
    eye = lens.eye((x, y, h))
    return np.tile(eye, (len(r), 1)), np.stack([r[:, 0] * c + r[:, 1] * s, -r[:, 0] * s + r[:, 1] * c, r[:, 2]], 1)


def _matches(st, A, B, pa, pb, stop):
    """What looks alike in the photos of both groups: (eyes a, directions a, eyes b, directions b, which pair of photos)."""
    out, n = [], 0
    for a, at_a in _some(A):
        for b, at_b in _some(B):
            if stop():
                return None
            m = stitch.same(a.what, b.what, 0.75, 56)
            if len(m) < 8:
                continue
            ea, da = _rays(st, a, at_a, m[:, 0], pa)
            eb, db = _rays(st, b, at_b, m[:, 1], pb)
            out.append((ea, da, eb, db, np.full(len(m), n)))
            n += 1
    return [np.concatenate(c) for c in zip(*out)] if out else None


def _fit(m, x, y, h):
    """For places of b seen from a: how far off, in radians, each direction is, and how far away the thing would be (from a, from b).
    x, y, h: arrays of guesses. Rows are guesses, columns are things."""
    ea, da, eb, db = m[:4]
    x, y, c, s = x[:, None], y[:, None], np.cos(h)[:, None], np.sin(h)[:, None]
    ex, ey, ez = x + eb[:, 0] * c + eb[:, 1] * s - ea[:, 0], y - eb[:, 0] * s + eb[:, 1] * c - ea[:, 1], eb[:, 2] - ea[:, 2]
    bx, by, bz = db[:, 0] * c + db[:, 1] * s, -db[:, 0] * s + db[:, 1] * c, db[:, 2]
    ax, ay, az = da[:, 0], da[:, 1], da[:, 2]
    nx, ny, nz = ey * az - ez * ay, ez * ax - ex * az, ex * ay - ey * ax              # across the plane of the way and the ray of a
    size = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-9
    e = (nx * bx + ny * by + nz * bz) / size
    # Where both rays come closest
    ab = ax * bx + ay * by + az * bz
    ea_, eb_ = ax * ex + ay * ey + az * ez, bx * ex + by * ey + bz * ez
    d = np.maximum(1 - ab * ab, 1e-5)
    return e, (ea_ - ab * eb_) / d, (ab * ea_ - eb_) / d


def _good(e, ra, rb, exact):
    return (np.abs(e) < exact) & (ra > 0.25) & (rb > 0.25) & (ra < 25) & (rb < 25)


def _score(m, x, y, h, exact, weight):
    """How much fits, for each guess. What is seen level fits nearly any guess, so it counts little."""
    out = np.zeros(len(x))
    for k in range(0, len(x), 400):
        e, ra, rb = _fit(m, x[k:k + 400], y[k:k + 400], h[k:k + 400])
        out[k:k + 400] = (_good(e, ra, rb, exact) * weight).sum(1)
    return out


def _search(m, stop, seed=1):
    """(x, y, h) that explains most, and how many things it explains."""
    n, rnd = len(m[0]), np.random.RandomState(seed)
    weight = np.clip(np.abs(m[1][:, 2]) / 0.12, 0.15, 1.0)
    pick = rnd.permutation(n)[:700]
    few = [c[pick].astype(np.float32) for c in m[:4]]
    d, p, h = [g.ravel().astype(np.float32) for g in np.meshgrid([0.5, 1.2, 2.8], np.radians(np.arange(0, 360, 12.0)), np.radians(np.arange(0, 360, 5.0)))]
    x, y = d * np.sin(p), d * np.cos(p)
    s = _score(few, x, y, h, 0.035, weight[pick])
    best = None
    for i in np.argsort(-s)[:24]:
        if stop():
            return None
        at, exact = np.array([x[i], y[i], h[i]], float), 0.035
        step, now = np.array([0.35, 0.35, 0.07]), None
        for _ in range(7):                      # look around the place, closer and closer
            t = at + np.concatenate([np.zeros((1, 3)), rnd.normal(0, 1, (70, 3)) * step])
            v = _score(few, t[:, 0], t[:, 1], t[:, 2], exact, weight[pick])
            at, now = t[int(np.argmax(v))], v.max()
            step, exact = step * 0.62, max(EXACT * 1.3, exact * 0.8)
        if best is None or now > best[1]:
            best = at, now
    return best[0]


def _refine(m, at, free=False):
    """Exactly, from all that fits: ((x, y, h), what fits, how far away it is, how far off the length of the way may be). free: the length
    is looked for as well. Directions alone don't tell it, but his two cameras sit apart from each other, and so they do."""
    at = np.array(at, float)
    for r in range(12):
        exact = max(EXACT, 0.03 * 0.75 ** r)
        e, ra, rb = [c[0] for c in _fit(m, *[np.array([t]) for t in at])]
        on = _good(e, ra, rb, exact)
        if on.sum() < 12:
            return None
        some = [c[on] for c in m[:4]]
        j = np.stack([(_fit(some, *[np.array([t]) for t in at + d])[0][0] - e[on]) / 1e-4 for d in np.eye(3) * 1e-4], 1)
        w = 1 / (1 + (e[on] / (exact / 2)) ** 2)
        hh, g = (j * w[:, None]).T.dot(j), (j * w[:, None]).T.dot(e[on])
        far = max(0.3, math.hypot(at[0], at[1]))
        along = np.array([at[0], at[1], 0.0]) / far         # how far is hardly known from directions: it stays as it is
        hh += np.outer(along, along) * (0.0 if free else hh.trace()) + np.eye(3) * 1e-3
        at = at - np.clip(np.linalg.solve(hh, g), -0.2, 0.2)
    e, ra, rb = [c[0] for c in _fit(m, *[np.array([t]) for t in at])]
    on = _good(e, ra, rb, EXACT)
    return at, on, ra, EXACT * math.sqrt(20 * float(along.dot(np.linalg.inv(hh)).dot(along)))


def _length(m, at, on, ra):
    """(how much longer or shorter the way is than guessed, how far off that may be) by the floor: nothing is below it, and much is on it."""
    down = on & (m[1][:, 2] < -0.12)
    if down.sum() < 8:
        return None
    k = np.log(m[0][down, 2] / np.maximum(-m[1][down, 2] * ra[down], 1e-3))      # this much longer, and it lies on the floor
    k = np.sort(k[np.abs(k) < 1.6])
    if len(k) < 8:
        return None
    for c in k:                                 # the lowest that much lies on
        if (np.abs(k - c) < 0.06).sum() >= max(8, 0.2 * len(k)):
            break
    else:
        return None
    if (k < c - 0.12).sum() > 0.1 * len(k):
        return None
    mid = float(np.median(k[np.abs(k - c) < 0.06]))
    return math.exp(mid), 0.05


def tie(st, A, B, stop=lambda: False):
    """The link between two groups of photos: (number of a view of A, one of B, pose, information, "landmarks"), or None."""
    a0, b0 = A[0], B[0]
    A, B = A + beside(st, A), B + beside(st, B)
    m = _matches(st, [(v, v.pose) for v in A], [(v, v.pose) for v in B], a0.pose, b0.pose, stop)
    if m is None or len(m[0]) < LEAST:
        return None
    at = _search(m, stop)
    if at is None:
        return None
    got = _refine(m, at)
    if got is None:
        return None
    at, on, ra, _ = got
    # The same search in things that were mixed up shows what fits by chance
    rnd = np.random.RandomState(5)
    lots = list(m)
    k = rnd.permutation(len(m[0]))
    lots[2], lots[3] = m[2][k], m[3][k]
    luck = _search(lots, stop, 2)
    if luck is None:
        return None
    luck = _refine(lots, luck)
    tell = np.abs(m[1][:, 2]) > 0.06            # what is seen level says nothing
    n, by_chance = int((on & tell).sum()), int((luck[1] & (np.abs(lots[1][:, 2]) > 0.06)).sum()) if luck else 0
    wide = np.unique((np.arctan2(m[1][on & tell, 0], m[1][on & tell, 1]) / math.radians(20)).astype(int))
    st.tied = n, by_chance, len(wide), len(m[0])
    if n < LEAST or n < CLEAR * by_chance + 10 or len(wide) < WIDE or n < SHARE * tell.sum():
        return None
    # How far it was: from both cameras together, or else from the floor, as long as everything goes on fitting
    count = lambda got: int((got[1] & tell).sum()) if got else 0
    free = _refine(m, at, True)
    if count(free) >= 0.97 * n and free[3] < 0.05 + 0.15 * math.hypot(free[0][0], free[0][1]):
        at, off = free[0], free[3]
    else:
        off, size = 0.2 + 0.5 * math.hypot(at[0], at[1]), _length(m, at, on, ra)
        if size is not None:
            new = _refine(m, at * (size[0], size[0], 1.0))
            if count(new) >= 0.9 * n:
                at, off = new[0], 0.08 + 0.15 * math.hypot(new[0][0], new[0][1])
    way = math.hypot(at[0], at[1])
    if way > 12:
        return None
    u = np.array([at[0], at[1]]) / max(way, 1e-6)
    along, across = max(0.03, off), 0.03 + 0.02 * way
    cov = np.zeros((3, 3))
    cov[:2, :2] = np.outer(u, u) * along ** 2 + (np.eye(2) - np.outer(u, u)) * across ** 2
    cov[2, 2] = 0.012 ** 2
    return a0.n, b0.n, (float(at[0]), float(at[1]), stitch.turned(float(at[2]))), np.linalg.inv(cov), "landmarks"


def square(st, ring, stop=lambda: False):
    """The camera in front and the one behind take their photos while he stands, one after the other, so one looks exactly away from the
    other. And how far he turned in between, the photos tell. What was measured on the way, when he knew less about his cameras, no
    longer counts. If stop() says so, nothing is changed."""
    pairs = [(a, b) for a, b in zip(ring, ring[1:]) if not a.back and b.back]
    turns = []
    for p, q in zip(pairs, pairs[1:]):
        if stop():
            return
        turns.append([st.spun(p[k], q[k]) for k in (0, 1)])
    fits = [None if None in t else abs(stitch.turned(t[0][0] - t[1][0])) < 0.09 for t in turns]        # else a photo is missing there
    sure = {}
    for k, (a, b) in enumerate(pairs):
        near = [f for f in ([fits[k - 1]] if k else []) + fits[k:k + 1] if f is not None]
        sure[b.n] = a.n, any(near), near and not any(near)
    here = dict((v.n, v) for v in ring)
    linked = set(n for l in st.links if l[4] == "landmarks" and l[0] in here and l[1] in here for n in l[:2])
    with st.lock:
        now = set(v.n for v in st.views)
        if any(n not in now for n in here):         # the map was emptied meanwhile
            return
        out = [l for l in st.links if not (l[4] == "moves" and l[0] in here and l[1] in here and l[0] in linked and l[1] in linked)]
        for n, (a, good, bad) in sure.items():
            if not bad:
                out.append((a, n, (0.0, 0.0, math.pi), np.diag([0.02 ** -2, 0.02 ** -2, (0.006 if good else 0.03) ** -2]), "moves"))
        st.links = out


def _agrees(link, A, B, new):
    """Whether an older link between a photo of A and one of B says about the same as the new one between the groups."""
    a, b, p = link[:3]
    if a in B:
        a, b, p = b, a, stitch.sub(tuple(p), (0.0, 0.0, 0.0))
    there = stitch.add(stitch.add(A[new[0]].pose, new[2]), stitch.sub(B[new[1]].pose, B[b].pose))
    x, y, h = stitch.sub(A[a].pose, there)
    return math.hypot(x - p[0], y - p[1]) < 0.3 and abs(stitch.turned(h - p[2])) < 0.12


def bind(st, A, B, new):
    """Put the way between two groups on the map. What was believed before and says something else goes: how many links that were."""
    A, B = dict((v.n, v) for v in A), dict((v.n, v) for v in B)
    with st.lock:
        here = set(v.n for v in st.views)
        if new[0] not in here or new[1] not in here:
            return 0
        between = [l for l in st.links if l[0] in A and l[1] in B or l[0] in B and l[1] in A]
        out = [l for l in between if not _agrees(l, A, B, new)]
        if any(l[4] == "laser" for l in out):   # the laser scanner has measured it, and that is not what the photos seemed to show
            return 0
        st.links = [l for l in st.links if not any(l is o for o in out)] + [new]
    return len(out)
