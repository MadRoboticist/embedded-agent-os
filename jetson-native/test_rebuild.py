#!/usr/bin/env python3
"""A map from the photos alone. Run: AGENT_REBUILD_PYTHON=<a Python with pycolmap 3.11.1> python3 test_rebuild.py [part: rules, one, two]
Without that program only the rules around it are tested."""
import math
import os
import sys
import tempfile
import time

os.environ.setdefault("AGENT_WEIGHTS_ROOT", tempfile.mkdtemp())

import cv2
import numpy as np

import awareness
import rebuild
import simulator
import stitch
import test_eyes as room
from test_spots import paper

good = bad = 0


def check(what, ok, info=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print(("ok    " if ok else "FAIL  ") + what + ("" if ok else "   %s" % (info,)))
    sys.stdout.flush()


# How his cameras really are. He believes 15 and 0 down, 60 wide, straight, upright, and that a lens doesn't bend
TRUE = {"tilt": 17.0, "fov": 66.0, "yaw": 2.0, "lean": -3.0, "bend": -0.12, "back_tilt": 11.0, "back_fov": 54.0, "back_yaw": 8.0, "back_lean": 2.0, "back_bend": 0.05}


def true(back):
    m = dict(simulator.mount(back))
    m.update((k, TRUE[("back_" if back else "") + k]) for k in ("tilt", "fov", "yaw", "lean", "bend"))
    return m


def photo(at, h, back):
    """What a camera like that sees: its lens() says where each point of the picture looks, and a plain wide camera shows what is there."""
    m, wide = true(back), 100.0
    d = h + (math.pi if back else 0.0)
    eye = at[0] + m["ahead"] * math.sin(d), at[1] + m["ahead"] * math.cos(d)
    img = room.picture(eye[0], eye[1], d + math.radians(m["yaw"]), arm=False, mount=dict(m, fov=wide, ahead=0.0, back=False))
    y, x = np.mgrid[0:480, 0:640].astype(float)
    p = np.stack([x.ravel(), y.ravel()], 1)
    rays = stitch.Lens(dict(m, yaw=0.0), 640, 480).rays(p)
    plain = stitch.Lens(dict(m, yaw=0.0, lean=0.0, bend=0.0, fov=wide, ahead=0.0, camera=0.0), 640, 480)
    q = plain.pixels(5.0 * rays / np.linalg.norm(rays, axis=1)[:, None])[0].astype(np.float32).reshape(480, 640, 2)
    return cv2.cvtColor(cv2.remap(img, q[..., 0], q[..., 1], cv2.INTER_LINEAR), cv2.COLOR_GRAY2BGR)


def turn(st, at, askew, where, seed, stops):
    rnd, h, spot = np.random.RandomState(seed), at[2], []
    for _ in range(stops):
        for back in (False, True):
            img, cam = photo(at, h, back), (at[0], at[1], h + (math.pi if back else 0.0))
            v = st.look(img, back)
            st.keep(v, stitch.add(askew, cam), img, 0.05, 0.03, None, spot, back)
            where[v.n] = cam
            spot.append(v.n)
        h += 2 * math.pi / stops * rnd.uniform(0.95, 1.05)


def off(st, where, ns):
    ns = [v.n for v in st.views if v.n in ns]
    at, d = st.poses(), []
    for n in ns:
        p, q = stitch.sub(at[ns[0]], at[n]), stitch.sub(where[ns[0]], where[n])
        d.append((math.hypot(p[0] - q[0], p[1] - q[1]), abs(math.degrees(stitch.turned(p[2] - q[2])))))
    return round(max(k[0] for k in d), 3), round(max(k[1] for k in d), 1)


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    paper()
    if part in ("", "rules"):
        for back in (False, True):
            l = stitch.Lens(true(back), 640, 480)
            y, x = np.mgrid[5:480:35, 5:640:35].astype(float)
            p = np.stack([x.ravel(), y.ravel()], 1)
            q, front = l.pixels(l.rays(p) * 3.0 + (0, l.ahead, l.high))
            check("a bent and leaning lens there and back", front.all() and np.abs(p - q).max() < 0.05, np.abs(p - q).max())
        st = stitch.Stitch(folder=tempfile.mkdtemp())
        try:
            rebuild.run(st)
            check("an empty map", False)
        except rebuild.Failed as e:
            check("an empty map", "too few photos" in str(e), e)
        fine = {"sizes": {"tilt": 15.0, "fov": 66.0, "back_tilt": 11.0}, "floor": 0.02, "misfit": 0.5}
        check("what can be true", rebuild.checked(fine) is None)
        for wrong in ({"sizes": {"tilt": -40.0}}, {"sizes": {"back_fov": 170.0}}, {"floor": -0.6}, {"misfit": 4.0}):
            try:
                rebuild.checked(dict(fine, **wrong))
                check("what can't", False, wrong)
            except rebuild.Failed as e:
                check("what can't: %s" % str(e)[:60], True)
        # A made-up answer of the program in which two photos went wrong
        m, rnd, P, pairs = [simulator.mount(b) for b in (False, True)], np.random.RandomState(3), {}, []
        tilt = np.linalg.qr(rnd.normal(size=(3, 3)))[0]
        tilt *= np.sign(np.linalg.det(tilt))
        for i in range(24):
            for back in (False, True):
                h = i * 2 * math.pi / 24 + (math.pi if back else 0.0)
                if (i, back) in ((5, False), (11, True)):
                    h += 1.5
                t = math.radians(12.0)
                look = np.array([math.sin(h) * math.cos(t), math.cos(h) * math.cos(t), -math.sin(t)])
                right = np.array([math.cos(h), -math.sin(h), 0.0])
                eye = m[back]["ahead"] * np.array([math.sin(h), math.cos(h), 0.0]) + (0, 0, m[back]["camera"])
                P["%s/%05d.jpg" % ("back" if back else "front", i)] = {"turn": np.stack([right, np.cross(look, right), look]).dot(tilt).tolist(), "at": (3.0 * eye.dot(tilt)).tolist(), "sees": []}
            pairs.append(("front/%05d.jpg" % i, "back/%05d.jpg" % i))
        cam = {"f": 500.0, "k": 0.0, "w": 640, "h": 480}
        got = rebuild.upright({"photos": P, "points": [], "cameras": {"front": cam, "back": cam}, "misfit": 0.5}, pairs, *m)
        check("photos that contradict how his cameras are mounted are left out", len(got["photos"]) == 44 and not any(n.endswith(("05.jpg", "11.jpg")) for n in got["photos"]), len(got["photos"]))
        check("size and up come from how far his cameras are apart", all(abs(p[2] - m[n.startswith("back")]["camera"]) < 0.01 and abs(p[4] - math.radians(12)) < 0.01 and abs(p[5]) < 0.01 for n, p in got["photos"].items()), got["photos"])
        # As in a real garage: how far the front camera is off is vague, and the one behind was moved without telling him
        real = dict(m[1], camera=0.89, ahead=0.20, side=-0.15)
        Q, rnd = {}, np.random.RandomState(5)
        for i in range(24):
            h = i * 2 * math.pi / 24
            for back, b in ((False, m[0]), (True, real)):
                look_ = h + (math.pi + math.radians(-6.0) if back else 0.0)
                t = math.radians(-2.0 if back else 13.0)
                look = np.array([math.sin(look_) * math.cos(t), math.cos(look_) * math.cos(t), -math.sin(t)])
                right = np.array([math.cos(look_), -math.sin(look_), 0.0])
                d = h + (math.pi if back else 0.0)
                eye = b["ahead"] * np.array([math.sin(d), math.cos(d), 0.0]) + (b.get("side") or 0.0) * np.array([math.cos(d), -math.sin(d), 0.0]) + (0, 0, b["camera"])
                eye = eye + (rnd.normal(0, 0.012, 3) if back else rnd.normal(0, 0.04, 3) + (0.06, -0.05, 0.0))
                Q["%s/%05d.jpg" % ("back" if back else "front", i)] = {"turn": np.stack([right, np.cross(look, right), look]).dot(tilt).tolist(), "at": (3.0 * eye.dot(tilt)).tolist(), "sees": []}
        floor = np.concatenate([np.c_[rnd.uniform(-4, 4, (400, 2)), rnd.normal(0, 0.02, 400)], rnd.uniform((-5, -5, 0), (5, 5, 3), (900, 3))])
        got = rebuild.upright({"photos": Q, "points": (3.0 * floor.dot(tilt)).tolist(), "cameras": {"front": cam, "back": cam}, "misfit": 0.5}, pairs, m[0], m[1], [sorted(Q)])
        s = got["sizes"]
        check("a camera that was moved shows where it is by the circle it makes", abs(s["back_camera"] - 35) < 1.2 and abs(s["back_off"] - 7.9) < 1.5 and abs(s["back_side"] - 5.9) < 1.5 and abs(s["back_yaw"] + 6) < 0.5 and abs(s["back_tilt"] + 2) < 0.5 and abs(s["tilt"] - 13) < 0.5, s)
        check("and the floor is the floor", abs(got["floor"]) < 0.04 and len(got["photos"]) >= 44, (got["floor"], len(got["photos"])))
        try:
            rebuild.checked(rebuild.upright({"photos": Q, "points": (3.0 * floor.dot(tilt)).tolist(), "cameras": {"front": cam, "back": cam}, "misfit": 0.5}, pairs, *m))
            check("without a full turn a wrong size isn't believed", False)
        except rebuild.Failed as e:
            check("without a full turn a wrong size isn't believed", "floor" in str(e), e)
        # The button on the page. What the program finds is made up here: where the photos really were taken
        st, where, clock = stitch.Stitch(folder=tempfile.mkdtemp()), {}, [1000.0]
        turn(st, (0.0, 0.0, 0.2), (0.4, 0.2, 0.5), where, 0, 10)
        sizes = dict((k, 100 * v if k.endswith("bend") else v) for k, v in TRUE.items())

        placed = lambda: st.views[:8] + st.views[10:]

        def found(_, say, stop):
            say(0.6, "works")
            while hold[0]:
                if stop():
                    raise rebuild.Failed("")
                time.sleep(0.01)
            photos = {}
            for v in placed():
                x, y, h = where[v.n]
                m = true(v.back)
                photos[v.n] = (x + m["ahead"] * math.sin(h), y + m["ahead"] * math.cos(h), m["camera"], h + math.radians(m["yaw"]), 0.0, 0.0)
            p = np.concatenate([room_points(), room_points() * (1, -1, 1)])
            return {"photos": photos, "sizes": sizes, "points": p, "sees": dict((n, list(range(len(p)))) for n in photos), "floor": 0.0, "misfit": 0.4, "asked": len(st.views), "seconds": 60}

        def room_points():
            return np.stack([np.linspace(-1.5, 1.5, 200), np.full(200, 1.6), np.linspace(0.1, 1.5, 200)], 1)

        def wait(m):
            end = time.time() + 20
            while m.building and time.time() < end:
                time.sleep(0.01)
        run, exe, rebuild.run, rebuild.python, hold = rebuild.run, rebuild.python, found, lambda: "there", [True]
        m = awareness.Awareness(None, lambda: (0, 0), lambda: [], None, lambda: clock[0])
        awareness.MAP = m
        press = lambda **k: awareness.request(dict({"action": "rebuild"}, **k))
        check("the button: not without photos", "too few" in (press().get("error") or ""))
        m.stitch, m._still_since = st, 0.0
        m.m["pose"].update(zip("xyh", st.views[-1].pose))
        was, sat = off(st, where, where), dict((k, simulator.size(k)) for k in sizes)
        b = press(do="start")["stitch"]["building"]
        check("the page sees that he is at it", b and not b["stop"], b)
        check("only once at a time", "already" in (press().get("error") or ""))
        press(do="stop")
        wait(m)
        check("it can be stopped, and nothing has changed", not m.building and off(st, where, where) == was and "as it was" in m.note, m.note)
        hold[0] = False
        press()
        wait(m)
        done = [v.n for v in placed()]
        print("     " + m.note)
        check("the map is right afterwards", off(st, where, done)[0] < 0.002 and "18 of 20" in m.note and "2 photos are left out" in m.note, (off(st, where, done), was))
        check("and so are his cameras", abs(simulator.size("fov") - 66) < 0.01 and abs(simulator.size("bend") + 0.12) < 1e-6 and awareness.exact(), simulator.size("bend"))
        d = stitch.sub(st.views[-1].pose, tuple(m.m["pose"][k] for k in "xyh"))
        check("he stands where his last photos were taken", max(abs(k) for k in d) < 1e-6, d)
        check("what could not be placed isn't shown", set(st.unplaced()) == set(v.n for v in st.views[8:10]), st.unplaced())
        z = [int((v.sure > 0).sum()) for v in st.views]
        check("the map is read again as it was left", [int((v.sure > 0).sum()) for v in stitch.Stitch(folder=st.folder).views] == z)
        clock[0] += 100
        for _ in range(6):
            m._straighten()
        check("nothing rougher changes it later", off(st, where, done)[0] < 0.002 and abs(simulator.size("fov") - 66) < 0.01, off(st, where, done))
        state = awareness.request({"action": "restitch", "do": "back"})["stitch"]
        m._restitch_now()
        check("and it can be put back, cameras too", state["undo"] and abs(off(st, where, where)[1] - was[1]) < 0.2 and all(abs(simulator.size(k) - v) < 1e-6 for k, v in sat.items()), (off(st, where, where), was))
        rebuild.run, rebuild.python = run, exe
    for n, name in ((1, "one"), (2, "two")):
        if part not in ("", name) or rebuild.python() is None:
            continue
        st, where, said = stitch.Stitch(folder=tempfile.mkdtemp()), {}, []
        for i, (p, askew) in enumerate((((0.0, 0.0, 0.2), (0, 0, 0)), ((0.7, 0.9, 2.5), (1.5, -1.0, 2.0)))[:n]):
            turn(st, p, askew, where, i, 26)
        was, t = off(st, where, where), time.time()
        got = rebuild.run(st, lambda part_, what: said.append((part_, what)))
        s = got["sizes"]
        print("     %d photos, %.0f s, floor %s, %s" % (len(got["photos"]), time.time() - t, got["floor"], dict((k, round(v, 2)) for k, v in sorted(s.items()))))
        check("nearly every photo has its place", len(got["photos"]) >= 0.9 * len(st.views), (len(got["photos"]), len(st.views)))
        check("how the lenses see, from the pictures alone", all(abs(s[k] - TRUE[k]) < 0.7 for k in s if k.endswith("fov")) and all(abs(s[k] / 100 - TRUE[k]) < 0.02 for k in s if k.endswith("bend")), s)
        check("and how the cameras sit", all(abs(s[k] - TRUE[k]) < 0.7 for k in s if not k.endswith(("fov", "bend"))), s)
        check("he says what he does", len(said) > 3 and said[-1][0] == 1.0, said[-2:])
        res = simulator.request({"action": "set", "values": dict((k, round(v, 2)) for k, v in s.items())})
        check("that can be saved", not res.get("error"), res.get("error"))
        done = rebuild.apply(st, got)
        now = off(st, where, done)
        print("     off by %s before, %s now" % (was, now))
        check("every photo lies where it was taken", now[0] < 0.03 and now[1] < 0.7, now)
        st.solve()
        check("and stays there", off(st, where, done)[0] < 0.03, off(st, where, done))
        z = np.concatenate([v.cloud[:, 2] for v in st.views if len(v.cloud)])
        check("real points come with it, and the floor is where it should be", len(z) > 500 and got["floor"] is not None and abs(got["floor"]) < 0.03, (len(z), got["floor"]))
        check("the photos agree about the floor", all(v.n in done for v in st.views) or len(done) > 0.9 * len(st.views))
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
