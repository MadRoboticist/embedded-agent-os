#!/usr/bin/env python3
"""A garage with a door at each end that look exactly alike, and plain walls between them, where his own arm is the clearest thing to see.
Nothing of it may be missing on his map. Parts: doors, bare (no doors at all), tilted."""
import math
import sys

import test_stitch as ts            # sets a folder of its own
import cv2
import numpy as np
import simulator
import spots
import stitch
import test_eyes as room

rnd = np.random.RandomState(9)


def garage(doors=True, plain=0.05, floor=0.3):
    """One can drive straight through: a door in front, the same one behind, plain walls at the sides. plain, floor: how much is left of
    what test_stitch.py shows there."""
    ts.furnish()
    wall, room.FLOOR = 170 + (room.WALL - 170) * plain, 130 + (room.FLOOR - 130) * floor
    door = np.full((440, 500), 215, np.float32)             # from the floor up, 5 mm to a point
    for z in range(0, 440, 110):                            # four rows of the same panels
        cv2.line(door, (0, z), (500, z), 90, 3)
        for x in range(10, 440, 82):
            cv2.rectangle(door, (x, z + 18), (x + 62, z + 92), 150, 3)
            cv2.rectangle(door, (x + 8, z + 26), (x + 54, z + 84), 190, 2)
    for k in range(40):                                     # and the same prints on both
        cv2.circle(door, (rnd.randint(10, 490), rnd.randint(10, 430)), int(rnd.randint(2, 9)), int(rnd.randint(40, 130)), -1)
    door[:, :8] = door[:, -8:] = 60
    for k, look in ((3, door), (2, door[:, ::-1])) if doors else ():
        a = int((room.ROOM[k] + (5 - k if k == 2 else k) * room.APART * (1 if k == 3 else 2 / 3.0)) * 200) - 250
        wall[:440, a % wall.shape[1]:a % wall.shape[1] + 500] = look
    room.WALL = cv2.GaussianBlur(wall, (3, 3), 0)


def turn(st, at=(0.0, -.3, .4), belief=(0.0, 0.0, 0.0), step=8.0, wrong=0.03, err=0.05, both=True, tilt=0.0):
    """One round, as around.py does it: what he believes of each step is a little wrong. {number of a view: where it was taken}"""
    true, spot, h, pose, odo, off, half = {}, [], at[2], belief, belief, 0.02, (0, 0, math.pi)
    for k in range(46):
        for back in (False, True) if both else (False,):
            img = room.picture(at[0], at[1], h, mount=dict(simulator.mount(True), tilt=simulator.mount(True)["tilt"] + tilt) if back else None)
            put = lambda p: stitch.add(p, half) if back else p
            got = st.keep(st.look(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), back), put(pose), img, err, 0.03, (put(odo), (0.02, off)), spot, back)
            pose = put(got)
            spot.append(st.views[-1].n)
            true[spot[-1]] = put((at[0], at[1], h))
        d = math.radians(step + rnd.uniform(-2, 2))
        h += d
        d *= 1 + wrong
        off += abs(wrong) * d + 0.02 * d
        pose, odo = stitch.add(pose, (0, 0, d)), stitch.add(odo, (0, 0, d))
    return true


def off(st, true):
    base = next(v for v in st.views if v.n in true)
    b = true[base.n]
    out = []
    for v in st.views:
        got, want = stitch.sub(base.pose, v.pose), stitch.sub(b, true[v.n])
        out.append((math.hypot(got[0] - want[0], got[1] - want[1]), abs(math.degrees(stitch.turned(got[2] - want[2])))))
    return max(o[0] for o in out), max(o[1] for o in out)


if __name__ == "__main__":
    good = bad = 0

    def check(name, ok, detail=""):
        global good, bad
        good, bad = good + bool(ok), bad + (not ok)
        print("PASS" if ok else "FAIL", name, detail)
        sys.stdout.flush()
    for part in [p for p in sys.argv[1:] or ("doors", "bare") if p != "tilted"]:
        garage(part == "doors")
        for wrong in (-0.1, 0.1, 0.03):         # how badly his moves are measured
            st = stitch.Stitch()
            st.clear()
            true = turn(st, wrong=wrong)
            got = off(st, true)
            if part == "doors":
                check("turns measured %d%% wrong: every photo in its direction" % (100 * wrong), got[0] < 0.15 and got[1] < 5, got)
            else:                               # nothing tells where the circle closes: then it can't be better than what he measured
                check("no doors, turns measured %d%% wrong: hardly more is missing than that" % (100 * wrong), got[1] < 5 + 1.35 * 360 * abs(wrong), got)
            across = [abs(math.degrees(stitch.turned(l[2][2] - true[l[1]][2] + true[l[0]][2]))) for l in st.links if l[4] == "landmarks" and l[2][0] == stitch.ACROSS]
            check("what one camera sees he knows again in photos of the other one", len(across) >= (8 if part == "doors" else 2) and max(across) < 1.5, (len(across), across and max(across)))
        if part == "bare":
            continue
        first = list(st.views)
        there = stitch.sub((0.0, -.3, .4), (1.0, 0.5, 1.03))
        true.update(turn(st, (0.9, 0.6, 1.0), stitch.add(first[0].pose, there), err=0.15))
        got = off(st, true)
        check("and a second round from elsewhere", got[0] < 0.25 and got[1] < 5, got)
        # The spots are tied together wherever he believes them to be
        got = spots.tie(st, first, [v for v in st.views if v not in first])
        if got is None:
            check("the spots are tied together right, or not at all", True, None)
        else:
            want = stitch.sub(true[got[0]], true[got[1]])
            check("the spots are tied together right, or not at all", math.hypot(got[2][0] - want[0], got[2][1] - want[1]) < 0.25 and abs(stitch.turned(got[2][2] - want[2])) < 0.09, (got[2], want))
    if "tilted" in (sys.argv[1:] or ["tilted"]):
        ts.furnish()
        st = stitch.Stitch()
        st.clear()
        true = turn(st, tilt=6.0)               # the back camera points further down than he believes
        across = [abs(math.degrees(stitch.turned(l[2][2] - true[l[1]][2] + true[l[0]][2]))) for l in st.links if l[4] == "landmarks" and l[2][0] == stitch.ACROSS]
        got = off(st, true)
        check("a back camera that points 6 degrees lower than he believes spoils nothing", got[1] < 5 and (not across or max(across) < 4), (got, len(across), across and max(across)))
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.exit(1 if bad else 0)
