#!/usr/bin/env python3
"""Putting a map together again with hints from an API. Run: python3 test_restitch.py"""
import json
import math
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()

import cv2
import numpy as np

import awareness
import maps
import restitch
import simulator
import stitch
import test_eyes as room
import test_stitch as ts

good = bad = 0


def check(what, ok, info=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else "   %s" % (info,)))


def hint(st, true, a, b, rnd, wrong=False):
    """What an API might say of two photos: spots on the walls that are in both, some 2% off; or, wrong, any spots."""
    x0, x1, y0, y1 = room.ROOM[:4]
    q = []
    for t in np.linspace(0.02, 0.98, 60):
        for u in (0.3, 0.7, 1.1, 1.5, 1.9):
            q += [(x0, y0 + t * (y1 - y0), u), (x1, y0 + t * (y1 - y0), u), (x0 + t * (x1 - x0), y1, u), (x0 + t * (x1 - x0), y0, u)]
    q = np.array(q, float)
    out, ok = [], np.ones(len(q), bool)
    for v in (a, b):
        x, y, h = true[v.n]
        dx, dy = q[:, 0] - x, q[:, 1] - y
        p, front = st._lens(v).pixels(np.stack([dx * math.cos(h) - dy * math.sin(h), dx * math.sin(h) + dy * math.cos(h), q[:, 2]], 1))
        p = p / (v.size[1], v.size[0])
        ok &= front & (p > 0.05).all(1) & (p < 0.95).all(1)
        out.append(p)
    k = np.nonzero(ok)[0]
    if wrong:
        return [["thing", ] + [float(n) for n in rnd.uniform(10, 90, 4)] for _ in range(4)]
    if len(k) < 5 or np.ptp(out[0][k, 0]) < 0.25:
        return None
    k = k[np.argsort(out[0][k, 0])][np.linspace(0, len(k) - 1, 5).astype(int)]
    return [["corner %d, left edge" % i] + [float(np.clip(100 * n + rnd.normal(0, 2), 0, 100)) for n in (out[0][i][0], out[0][i][1], out[1][i][0], out[1][i][1])] for i in k]


def answer(st, true, views, rnd, wrong=False):
    pairs = []
    for i, a in enumerate(views):
        for k in range(i + 1, len(views)):
            d = stitch.sub(true[a.n], true[views[k].n])
            if math.hypot(d[0], d[1]) < 1.2 and abs(stitch.turned(d[2])) < 0.6 and len(pairs) < restitch.PAIRS:
                same = hint(st, true, a, views[k], rnd, wrong)
                if same:
                    pairs.append({"a": i + 1, "b": k + 1, "same": same})
    return {"pairs": pairs}


def off(st, true, n0):
    """How far the photos are from their real places, seen from the first one: metres, degrees."""
    at, d = st.poses(), []
    for n in at:
        x, y, h = stitch.sub(stitch.sub(at[n0], at[n]), (0, 0, 0))
        p, q = stitch.sub(at[n0], at[n]), stitch.sub(true[n0], true[n])
        d.append((math.hypot(p[0] - q[0], p[1] - q[1]), abs(math.degrees(stitch.turned(p[2] - q[2])))))
    return max(k[0] for k in d), max(k[1] for k in d)


def broken(folder=None, arm=False):
    """A map of photos from two places in a room. Nothing ties the second half to the first, and it lies askew."""
    st, true = stitch.Stitch(folder=folder or tempfile.mkdtemp()), {}
    for spot, askew in (((0.0, 0.3), (0, 0, 0)), ((0.5, 1.0), (0.8, -0.5, math.radians(35)))):
        for h in np.arange(-0.9, 1.0, 0.3):
            p = (spot[0], spot[1], float(h))
            img = cv2.cvtColor(room.picture(*p, arm=arm), cv2.COLOR_GRAY2BGR)
            v = st.look(img, False)
            before = set(o.n for o in st.views)
            st.keep(v, stitch.add(askew, p), img, 0.02, 0.01)
            true[v.n] = p
            st.links = [l for l in st.links if not (l[1] == v.n and spot[0] and l[0] in first)]
            v.pose = stitch.add(askew, p) if spot[0] else v.pose
        if not spot[0]:
            first = set(o.n for o in st.views)
    a, b = st.views[len(first) - 1], st.views[len(first)]
    st.links.append((a.n, b.n, stitch.sub(a.pose, b.pose), np.diag([1.5 ** -2, 1.5 ** -2, 0.8 ** -2]), "moves"))
    st.solve()
    return st, true, first


if __name__ == "__main__":
    rnd = np.random.RandomState(3)
    st, true, first = broken()
    n0 = st.views[0].n
    was, before = off(st, true, n0), st.poses()
    check("the map is askew to begin with", was[0] > 0.4 and was[1] > 20, was)
    views = restitch.choose(st)
    pics = restitch.sheets(views)
    check("all photos in few pictures", len(views) == len(st.views) and len(pics) == math.ceil(len(views) / 12.0) and sum(map(len, pics)) < 900000, (len(views), [len(p) for p in pics]))
    said = restitch.text(views)
    check("with where he believes they were taken", said.count("front camera,") == len(views) and "1: front camera, looks 0\u00b0, from 0.0, 0.0" in said, said)

    # an API that is wrong changes nothing
    lies = restitch.read(answer(st, true, views, rnd, True), len(views))
    held = [(true[views[i].n], true[views[k].n], got[0]) for i, k, got in ((i, k, restitch.measure(st, views[i], views[k], spots)) for i, k, spots in lies) if got]
    check("spots that are made up tie nothing together wrongly", len(lies) > 15 and len(held) <= 3 and all(np.abs(np.subtract(stitch.sub(a, b), p)).max() < 0.2 for a, b, p in held), held)
    far = [(i, k, [("x", .2, .2, .2, .2), ("y", .8, .2, .8, .2), ("z", .5, .8, .5, .8)]) for i in range(len(views)) for k in range(i + 1, len(views)) if abs(true[views[i].n][2] - true[views[k].n][2]) > 1.1]
    held = [p[:2] for p in far if restitch.measure(st, views[p[0]], views[p[1]], p[2])]
    check("nor do photos of different walls", len(far) > 10 and not held, held)

    # one that is about right helps
    t = time.time()
    pairs = restitch.read(answer(st, true, views, rnd), len(views))
    got = restitch.apply(st, views, pairs)
    now = off(st, true, n0)
    check("many of its pairs hold", got["held"] >= 5 and got["new"] >= 1, got)
    check("and the map is straight", now[0] < 0.12 and now[1] < 4, (was, now))
    print("     %d named, %d held, %d new; off by %.2f m %.0f degrees before, %.3f m %.1f after; %.1f s" % ((got["named"], got["held"], got["new"]) + was + now + (time.time() - t,)))
    check("it can be put back", restitch.put_back(st) and max(abs(a - b) for n in before for a, b in zip(before[n], st.poses()[n])) < 1e-9 and not restitch.put_back(st))
    mixed = answer(st, true, views, rnd)
    for p in mixed["pairs"][::2]:
        p["same"] = hint(st, true, None or views[0], views[0], rnd, True)
    got = restitch.apply(st, views, restitch.read(mixed, len(views)))
    check("also if half of what it says is wrong", off(st, true, n0)[0] < 0.2 and off(st, true, n0)[1] < 4, (got["held"], off(st, true, n0)))

    st, true, first = broken(arm=True)
    views = restitch.choose(st)
    got = [restitch.measure(st, views[i], views[k], [tuple([s[0]] + [x / 100 for x in s[1:]]) for s in (hint(st, true, views[i], views[k], rnd) or [])] or [("x", .2, .2, .2, .2), ("y", .8, .8, .8, .8)])
           for i in range(3) for k in range(8, 11)]
    check("his own arm in the photos ties nothing together", all(g is None or math.hypot(g[0][0], g[0][1]) > 0.3 for g in got), got)

    # answers of any kind
    for junk in (None, [], {}, {"pairs": 3}, {"pairs": {}}):
        try:
            restitch.read(junk, 5)
            check("an answer without pairs is refused", False, junk)
        except ValueError:
            pass
    ok = ["a", 1, 2, 3, 4]
    odd = {"pairs": [7, {}, {"a": 1, "b": 1, "same": [ok, ok]}, {"a": 0, "b": 2, "same": [ok, ok]}, {"a": 1, "b": 9, "same": [ok, ok]}, {"a": True, "b": 2, "same": [ok, ok]},
                     {"a": 1, "b": 2, "same": [ok, ["b", 1, 2, 300, 4], ["c", float("nan"), 1, 1, 1], ["d"]]}, {"a": 1, "b": 3, "same": [ok, ok]}, {"a": 3, "b": 1, "same": [ok, ok]}]}
    check("what is no pair is left out", [p[:2] for p in restitch.read(odd, 5)] == [(0, 2)], restitch.read(odd, 5))

    # the button
    sent, taught, reply, clock = [], [], [None], [1000.0]

    def ask(provider, system, text, jpegs, what=None):
        sent.append((provider, what, len(jpegs)))
        if isinstance(reply[0], Exception):
            raise reply[0]
        return reply[0]
    m = awareness.Awareness(None, lambda: (0, 0), lambda: [], ask, lambda: clock[0])
    awareness.MAP = m
    check("not without photos", "too few" in (awareness.request({"action": "restitch"}).get("error") or "") and not sent)
    st, true, first = broken(m.stitch.folder)
    m.stitch, m._still_since, m.teach = st, 0.0, lambda *k: taught.append(k)
    last = st.views[-1]
    m.m["pose"].update(zip("xyh", last.pose))
    n0, views = st.views[0].n, restitch.choose(st)

    def press(**kw):
        got = awareness.request(dict({"action": "restitch"}, **kw))
        end = time.time() + 20
        while m.asking and time.time() < end:
            time.sleep(0.01)
        return got
    reply[0] = RuntimeError("no key yet")
    press()
    m._restitch_now()
    check("a request that fails says why", "no key yet" in m.note and not m.asking and st.poses()[n0] == views[0].pose, m.note)
    m.survey = {"done": True}
    check("not while he takes photos", "turning" in (press().get("error") or ""))
    m.survey = None
    del sent[:]
    reply[0] = answer(st, true, views, rnd)
    press(provider="grok")
    check("one request, for what the button says", sent == [("grok", "restitch", 2)], sent)
    check("the page waits", awareness.request()["stitch"]["asking"])
    m._restitch_now()
    now, d = off(st, true, n0), stitch.sub(stitch.sub((0, 0, 0), last.pose), tuple(m.m["pose"][k] for k in "xyh"))
    state = awareness.request()["stitch"]
    check("the map is straight, and it says what came of it", now[0] < 0.12 and "held" in m.note and not state["asking"], (now, m.note))
    print("     " + m.note)
    check("he goes along with the photos around him", max(abs(k) for k in d) < 1e-6, d)
    check("names of what held teach the local model", 1 <= len(taught) <= 6 and all(k[2].startswith("I see a corner") and "left edge" not in k[2] for k in taught), [k[2] for k in taught])
    check("it can be put back on the page", state["undo"])
    press(do="back")
    m._restitch_now()
    check("and is askew again", off(st, true, n0)[0] > 0.4 and not awareness.request()["stitch"]["undo"] and m.note == "His map is as it was before.", m.note)
    n = len(taught)
    press()
    m._restitch_now()
    check("the same photos are not sent twice", len(sent) == 1 and off(st, true, n0)[0] < 0.12 and len(taught) == n, (len(sent), m.note))
    check("the map is read again as it was left", len(stitch.Stitch(folder=st.folder).links) == len(st.links))
    m.stitch.clear()
    check("starting over forgets all of it", not restitch.kept(m.stitch))
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
