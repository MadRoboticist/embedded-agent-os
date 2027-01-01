#!/usr/bin/env python3
"""What he learns from turning around, and tying such places together. Run: python3 test_spots.py [part: learn, tie, all of it]"""
import math
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()

import cv2
import numpy as np

import awareness
import restitch
import simulator
import spots
import stitch
import test_eyes as room

good = bad = 0


def check(what, ok, info=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else "   %s" % (info,)))


def paper(seed=8):
    """Walls that don't repeat, each one different."""
    rnd, out = np.random.RandomState(seed), np.zeros((1024, 16384), np.float32)
    for size, much in ((8, 25), (32, 25), (128, 35), (256, 35)):
        out += much * cv2.resize(rnd.rand(size, size * 16).astype(np.float32) - 0.5, (16384, 1024), interpolation=cv2.INTER_LINEAR)
    room.WALL, room.APART = out + 120, 12.5


REAL = {False: dict(simulator.mount(False), fov=66.0), True: dict(simulator.mount(True), fov=54.0, tilt=11.0, yaw=8.0, known=True)}       # he believes 60, 60, 0 and 0


def photo(at, h, back, real):
    """What a camera sees that sits like this. The back one is turned on its post: its place stays."""
    m = real[back]
    if back:
        d = h + math.pi
        at = at[0] + m["ahead"] * math.sin(d), at[1] + m["ahead"] * math.cos(d)
        h, m = h + math.radians(m.get("yaw") or 0.0), dict(m, ahead=0.0)
    return cv2.cvtColor(room.picture(at[0], at[1], h, arm=False, mount=m), cv2.COLOR_GRAY2BGR)


def turn(st, at, askew, true, real, seed, stops=38):
    """He turns once around at a place, and his map takes it in as around.py does it. askew: how wrong he is about where he is."""
    rnd, h, spot = np.random.RandomState(seed), at[2], []
    for _ in range(stops):
        for back in (False, True):
            img = photo(at, h, back, real)
            v = st.look(img, back)
            cam = at[0], at[1], h + (math.pi if back else 0.0)
            n = len(st.links)
            st.keep(v, stitch.add(askew, cam), img, 0.05, 0.03, None, spot, back)
            true[v.n] = cam
            st.links = st.links[:n] + [l for l in st.links[n:] if l[0] in spot or l[1] in spot and l[0] in spot]      # nothing is known about other places
            spot.append(v.n)
        h += math.radians(rnd.uniform(9, 11))
    return spot


def off(st, true, among=None):
    at = st.poses()
    n0, d = st.views[0].n, []
    for n in among or at:
        p, q = stitch.sub(at[n0], at[n]), stitch.sub(true[n0], true[n])
        d.append((math.hypot(p[0] - q[0], p[1] - q[1]), abs(math.degrees(stitch.turned(p[2] - q[2])))))
    return round(max(k[0] for k in d), 3), round(max(k[1] for k in d), 1)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    paper()
    if part in ("", "learn"):
        st, true = stitch.Stitch(folder=tempfile.mkdtemp()), {}
        turn(st, (0.3, 0.4, 0.2), (0, 0, 0), true, REAL, 4)
        got = spots.learn(st, spots.rings(st.views, st.links)[0])
        check("a full turn tells how the front camera sits", got and abs(got["fov"] - 66) < 0.5 and abs(got["tilt"] - 15) < 0.5, got)
        check("and the back one, also that it points aside", "back_yaw" in got and abs(got["back_yaw"] - 8) < 1 and abs(got["back_tilt"] - 11) < 1 and abs(got["back_fov"] - 54) < 2, got)
        check("the map isn't touched by that", st.mount(False)["fov"] == 60)
        print("     %s" % got)
        for n in (6, 7, 30, 31):                # two stops at which it was too dark
            v = st.views[n]
            v.at, v.what, v.spot, v.sure = v.at[:5], v.what[:5], v.spot[:5], v.sure[:5]
        got = spots.learn(st, st.views)
        check("also if some photos show nothing", "back_yaw" in got and abs(got["fov"] - 66) < 1 and abs(got["back_yaw"] - 8) < 1.5 and abs(got["back_fov"] - 54) < 3, got)
        ok, edges = spots.believable(st, st.views, got)
        check("that may be believed", sorted(ok) == sorted(got), (got, ok, edges))
        print("     upright edges say %s" % edges)
        for lie in ({"tilt": 1.0}, {"fov": 85.0}):
            ok, _ = spots.believable(st, st.views, dict(got, **lie))
            check("but not what no photo of his agrees with", not ok, ok)
        half = spots.rings(st.views, st.links)[0][:40]
        check("half a turn says nothing", spots.learn(st, half) == {}, spots.learn(st, half))
    if part in ("", "tie"):
        st, true = stitch.Stitch(lambda back=False: REAL[back], tempfile.mkdtemp()), {}
        P = [(0.0, 0.0, 0.2), (0.4, 1.2, 2.5), (-0.5, -1.0, -1.0)]
        for i, p in enumerate(P):
            turn(st, p, (0, 0, 0) if not i else (1.5, -1.0, 2.0 * i), true, REAL, i)
        R = spots.rings(st.views, st.links)
        check("each place is one", [len(r) for r in R] == [76] * 3, [len(r) for r in R])
        of = spots.groups(st.views, st.links)
        check("nothing holds them together", len(set(of.values())) == 3, len(set(of.values())))
        check("only one of them and the newest are shown then", st.unplaced() == set(v.n for v in R[1]), len(st.unplaced()))
        for v in st.views:
            v.held = True
        st.version += 1
        check("but all whose place his laser map has told", not st.unplaced(), len(st.unplaced()))
        for v in st.views:
            v.held = False
        st.version += 1
        for i, k in ((0, 1), (0, 2)):
            got = spots.tie(st, R[i], R[k])
            d = stitch.sub(true[R[i][0].n], true[R[k][0].n])
            check("the way from one to another, whatever he believed", got is not None and math.hypot(got[2][0] - d[0], got[2][1] - d[1]) < 0.05 and abs(stitch.turned(got[2][2] - d[2])) < 0.02, (got and got[2], d))
            if got:
                wrong = R[i][3].n, R[k][5].n, (0.3, 0.3, 0.3), np.eye(3) * 900, "landmarks"
                st.links.append(wrong)
                gone = spots.bind(st, R[i], R[k], got)
                check("an old link that says something else goes", gone >= 1 and not any(l is wrong for l in st.links), gone)
        restitch._settle(st)
        check("all photos lie where they were taken", off(st, true)[0] < 0.08 and off(st, true)[1] < 1.5, off(st, true))
        check("and all are shown", not st.unplaced())
        print("     off by up to %.3f m and %.1f degrees" % off(st, true))
        old = room.FLOOR, room.BOX
        paper(77)
        room.FLOOR, room.BOX = room.pattern(60), room.pattern(70)
        other, more = stitch.Stitch(lambda back=False: REAL[back], tempfile.mkdtemp()), {}
        turn(other, (0.0, 0.5, 0.0), (0, 0, 0), more, REAL, 9)
        paper()
        room.FLOOR, room.BOX = old
        lie = spots.tie(st, R[0], spots.rings(other.views, other.links)[0])
        check("another room is not tied to this one", lie is None, (lie, st.tied))
    if part in ("", "floor"):                   # the camera in front looks at bare floor, the face camera ahead, and a motion sensor counts
        for n in (38, 21):
            st = stitch.Stitch(folder=tempfile.mkdtemp())
            up, rnd, h, spot = dict(REAL[False], camera=1.15, tilt=3.0, fov=60.0, own="up"), np.random.RandomState(4), 0.2, []
            for i in range(n):
                for back, cam_ in ((False, None), (False, up), (True, None)):
                    img = photo((0.3, 0.4), h, back, {False: up, True: REAL[True]}) if back or cam_ else np.full((480, 640, 3), 120, np.uint8)
                    v = st.look(img, back, cam=cam_)
                    cam = 0.3, 0.4, h + (math.pi if back else 0.0)
                    st.keep(v, cam, img, 0.05, 0.03, (cam, (0.01, 0.002 * i)), spot, back)
                    spot.append(v.n)
                h += math.radians(rnd.uniform(0.9, 1.1) * 380 / n)
            rings = spots.rings(st.views, st.links)
            got = spots.learn(st, rings[0]) if rings else None
            check("a camera that only sees floor: the back one is learned by the motion sensor and the face camera, with %d photos" % n, got and "tilt" not in got and abs(got.get("back_yaw", 99) - 8) < 1.5
                  and abs(got["back_tilt"] - 11) < 1 and abs(got["back_fov"] - 54) < 2, (len(rings), got))
            ok, _ = spots.believable(st, rings[0], got or {}) if rings else ({}, 0)
            check("and believed", sorted(ok) == ["back_fov", "back_tilt", "back_yaw"], ok)
            for v in st.views:
                v.odo = v.odo[0], (v.odo[1][0], 0.02 * v.n)
            got = spots.learn(st, rings[0])         # its own photos may still tell how it is tilted and how wide it sees (back_alone)
            check("not by a count that may be far off", set(got) <= {"back_tilt", "back_fov"} and abs(got.get("back_tilt", 11) - 11) < 1
                  and abs(got.get("back_fov", 54) - 54) < 2, got)
    if part in ("", "hand"):                    # a person turns him, no photo of it goes on the map
        clock, shot, rnd, h = [1000.0], [None], np.random.RandomState(4), 0.2
        m = awareness.Awareness(None, lambda: (0, 0), lambda: [], None, lambda: clock[0])
        m.m["watch"], m.raw, was = True, lambda: [(shot[0], None, True, None)], simulator.request
        sent = []
        simulator.request = lambda d: sent.append(d) or {}
        for i in range(44):
            shot[0] = photo((0.3, 0.4), h, True, REAL)
            m.odo = (0.3, 0.4, h)
            m._watch_turn()
            if i == 22:
                m._learn_back(m.stitch, lambda: False)
                check("half a turn by hand tells nothing about the back camera", not sent and "of 360" in m.back_words(), sent)
            h += math.radians(9.2)
        m._learn_back(m.stitch, lambda: False)
        got = sent[-1]["values"] if sent else {}
        check("a full turn by hand tells how it sits", abs(got.get("back_tilt", 99) - 11) < 1.5 and abs(got.get("back_fov", 99) - 54) < 2.5, got)
        m.odo = (1.3, 0.4, h)
        m._watch_turn()
        check("somewhere else he begins anew", len(m._turned) == 1, len(m._turned))
        simulator.request = was
    if part in ("", "all"):                     # as on the robot: he believes wrong things about his cameras and about where he is
        clock = [1000.0]
        m = awareness.Awareness(None, lambda: (0, 0), lambda: [], None, lambda: clock[0])
        awareness.MAP, m._still_since = m, 0.0
        st, true = m.stitch, {}
        for i, p in enumerate([(0.0, 0.0, 0.2), (0.4, 1.2, 2.5)]):
            turn(st, p, (0, 0, 0) if not i else (1.0, -0.6, 1.2), true, REAL, i)
        was, last = off(st, true), st.views[-2]
        check("until he knows how the back camera sits, nothing of it is drawn", set(v.n for v in st.views if v.back) <= st.unplaced())
        m.m["pose"].update(zip("xyh", last.pose))
        steps = 0
        while m._straighten() and steps < 12:
            steps += 1
        now = off(st, true)
        check("he finds out by himself how his cameras sit", abs(simulator.size("fov") - 66) < 1 and abs(simulator.size("back_yaw") - 8) < 1.5 and abs(simulator.size("back_tilt") - 11) < 1.5, simulator.sizes())
        check("and puts everything in its place", was[0] > 0.8 and now[0] < 0.12 and now[1] < 3, (was, now))
        d = stitch.sub(stitch.add((0, 0, 0), st.poses()[last.n]), m._pose())
        check("he goes along", max(abs(k) for k in d) < 1e-6, d)
        check("he says what came of it", "All 2 places" in m.note and "learned" in m.note, m.note)
        print("     off by %s before, %s now, after %d steps\n     %s" % (was, now, steps, m.note))
        clock[0] += 60
        import io
        import json
        import zipfile
        with zipfile.ZipFile(io.BytesIO(st.raw())) as z:
            check("the photos can be taken along as a file", len([n for n in z.namelist() if n.endswith(".jpg")]) == len(st.views) and len(json.loads(z.read("views.json").decode())["links"]) == len(st.links))
        import scans
        st.views[0].scan = scans.Scan(np.array([[1.0, 2.0], [-1.5, 0.25]]), (0.0, -0.4), (0.0, False))
        with zipfile.ZipFile(io.BytesIO(m.raw_file())) as z:
            now_, scan = json.loads(z.read("now.json").decode()), json.loads(z.read("%d.scan.json" % st.views[0].n).decode())
            check("with what the scanner saw, and how he is now", scan["mm"] == [[1000, 2000], [-1500, 250]] and set(now_["map"]["pose"]) >= set("xyh") and "speed" in now_["motion"] and len(now_["version"]) > 6
                  and not any("Error" in str(v) for v in now_.values()), now_)
        st.views[0].scan = None
        links, poses = list(st.links), st.poses()
        m.survey = {"done": True, "round": []}
        t = time.time()
        check("he drops it at once when he is to turn, and nothing is changed", st.refit(lambda: m.survey is not None) is False and time.time() - t < 0.5 and st.links == links and st.poses() == poses)
        m.survey = None
        check("and doesn't begin again", not m._straighten())
        check("now it is", not st.unplaced())
        # A full turn says something impossible
        sizes, up, learn = dict((k, simulator.size(k)) for k in awareness.ANGLES), spots.upright, spots.learn
        spots.upright, spots.learn = (lambda photos, fov: (14.0, 0.0)), (lambda *k: {"tilt": 24.0, "fov": 71.0})
        restitch.keep(st, spots={})
        m._straight = 0.0
        m._straighten()
        check("a tilt that the edges in his photos deny is not kept", all(simulator.size(k) == v for k, v in sizes.items()), simulator.sizes())
        spots.upright, spots.learn = up, learn
        awareness.forget_angles()
        check("and once all of it is forgotten", all(simulator.size(k) == v for k, v in awareness.ANGLES.items()), simulator.sizes())
        simulator.request({"action": "set", "values": sizes})
        awareness.forget_angles()
        check("but only once", simulator.size("back_yaw") == sizes["back_yaw"])
        # Start over while he measures everything anew
        spun, n = st.spun, [0]

        def slow(*k, **kw):
            n[0] += 1
            if n[0] == 40:
                m.correct({"action": "clear"})
            return spun(*k, **kw)
        st.spun = slow
        before = st.poses()
        check("the map is emptied meanwhile: nothing of it comes back", st.refit() is False and not st.views and not st.links, (len(st.views), len(st.links)))
        m._go_with_views(before)
        st.spun = spun
        st.links = [(1, 2, (0.0, 0.0, 0.1), np.eye(3), "landmarks")]      # as an older version left them behind
        fresh = {}
        turn(st, (0.3, 0.2, 0.0), (0, 0, 0), fresh, REAL, 5, 5)
        check("links to photos that are gone don't stop him from fitting new ones", len(st.views) == 10 and off(st, fresh)[1] < 12 and all(l[0] in fresh and l[1] in fresh for l in st.links), (len(st.views), off(st, fresh)))
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
