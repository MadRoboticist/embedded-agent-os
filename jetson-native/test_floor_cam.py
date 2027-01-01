#!/usr/bin/env python3
"""What stands on the floor ahead, by single pictures of a camera that looks down like his, and a whole drive toward such things.
The pictures are drawn. How well real photos are judged was measured apart from this, see README.md."""
import math
import sys
import time

import test_drive_to as drive           # sets a folder of its own, and leaves without OpenCV
import cv2
import numpy as np
import apart
import awareness
import drive_to
import floor_cam
import near
import robot_service
import simulator
import test_eyes as room

check, WORLD = drive.check, drive.WORLD
SITS = {"camera": 41, "tilt": 37, "fov": 43}               # as on the robot
simulator.request({"action": "set", "values": SITS})
MOUNT = simulator.mount()
FRONT, BACK, HALF = simulator.shape()
rnd = np.random.RandomState(5)


def concrete(size=1024):
    out = np.full((size, size), 135.0, np.float32)
    for n, much in ((6, 14), (24, 12), (128, 9), (512, 8)):
        out += much * cv2.resize(rnd.rand(n, n).astype(np.float32) - 0.5, (size, size), interpolation=cv2.INTER_LINEAR)
    return out


def crate(size=1024):
    """Boards with dark gaps between them, 5 mm to a pixel."""
    out = np.full((size, size), 150.0, np.float32) + 20 * cv2.resize(rnd.rand(8, 256).astype(np.float32), (size, size))
    for k in range(0, size, 18):
        out[k:k + 4] = 25
    return out


FLOOR, CRATE = concrete(), crate()


def picture(x, y, h, box=None, **_):
    """In color, as the floor camera on him sees it. box: (x from, to, y from, to, top)."""
    room.FLOOR, room.BOX, room.BOXES, was = FLOOR, CRATE, [box] if box else [], (room.FLOOR, room.BOX, room.BOXES)
    img = room.picture_(x, y, h, arm=False, mount=MOUNT)
    room.FLOOR, room.BOX, room.BOXES = was
    return np.stack([img, (img * 0.99).astype(np.uint8), (img * 0.97).astype(np.uint8)], 2)


room.picture_ = room.picture
room.ROOM = (-6.0, 6.0, -6.0, 9.0)

if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    judge = floor_cam.Judge()
    ahead = lambda got: min([f - FRONT for r, f, _ in got[0] if abs(r) < HALF] or [9.0])
    bare = [ahead(judge.things(picture(0.3 * i, 0.4 * i, 0.5 * i), MOUNT)) for i in range(8)]
    check("bare concrete is floor", bare == [9.0] * 8, bare)
    for far in (0.5, 0.8, 1.2, 1.7):
        got = ahead(judge.things(picture(0, 0, 0, (-0.3, 0.3, FRONT + far, FRONT + far + 0.4, 0.3)), MOUNT))
        check("a crate %.1f m ahead of his basket" % far, far - 0.1 - 0.2 * far < got < far + 0.12, round(got, 2))
    got = judge.things(picture(0, 0, 0, (-0.3, 0.3, FRONT + 0.15, FRONT + 0.6, 0.25)), MOUNT)
    check("one that reaches down to the lower edge of the picture is at his basket, closer than he goes to anything", ahead(got) - near.CELL / 2 < drive_to.ROOM_M, round(ahead(got), 2))
    got = judge.things(picture(0, 0, 0, (0.55, 0.9, FRONT + 0.9, FRONT + 1.3, 0.3)), MOUNT)
    check("one beside his way is seen, but not in his way", got[0] and ahead(got) == 9.0, got[0])
    check("a dark picture tells nothing", judge.things(np.zeros((480, 640, 3), np.uint8), MOUNT) is None)
    t = time.time()
    for _ in range(20):
        judge.things(np.full((480, 640, 3), 130, np.uint8), MOUNT)
    check("quick enough", (time.time() - t) / 20 < 0.05, (time.time() - t) / 20)

    # On the robot other threads want to compute all the time: by itself it is then hundreds of times slower
    if part in ("", "busy"):
        stop, number, told = [], [0], []

        def work():
            while not stop:
                sum(range(2000))

        def newest():
            number[0] += 1
            return number[0], img
        img, stuck = picture(0, 0, 0, (-0.3, 0.3, FRONT + 0.8, FRONT + 1.2, 0.3)), np.zeros((60, 80), np.uint8)
        stuck[30:] = 9
        looks = floor_cam.FloorCam(newest, lambda at, spots, bare: told.append((at, spots)), lambda: True, mount=lambda: MOUNT)
        alone = [looks.judge.parts(img), looks.judge.parts(img, stuck)]
        looks.judge.apart = apart.Apart()
        check("until the other program is there he judges by himself", (looks.judge.parts(img) == alone[0]).all())
        drive.wait(lambda: looks.judge.parts(img) is not None and looks.judge.apart.ready, 20)
        there = [looks.judge.parts(img), looks.judge.parts(img, stuck)]
        check("the other program says the same", looks.judge.apart.ready and all((a == b).all() for a, b in zip(alone, there)) and alone[0].any())
        for _ in range(3):
            drive.threading.Thread(target=work, daemon=True).start()
        looks.start()
        time.sleep(1.0)
        ages = []
        for _ in range(40):
            ages.append(looks.age())
            time.sleep(0.05)
        check("beside busy threads his picture of the floor stays fresh, and shows the thing", max(ages) < 1.0 and told and ahead((told[-1][1], [])) < 1.0, (max(ages), len(told)))
        looks.judge.apart.proc.kill()
        stop.append(1)
        n = len(told)
        check("the other program ended: he goes on by himself", drive.wait(lambda: len(told) > n + 3, 10), (n, len(told)))
        looks.stop()

    # What near.py keeps of it
    now = [100.0]
    n = near.Near(lambda: now[0])
    thing, floor = [(0.0, FRONT + 0.4, 0.04)], [(0.1 * i, FRONT + 0.31 + 0.1 * k) for i in range(-3, 4) for k in range(12)]
    n.saw(thing, floor[:14])
    check("seen once is not enough", not n.spots())
    n.saw(thing, floor[:14])
    check("twice is", len(n.spots()) == 1 and len(n.things()) == 1, n.spots())
    n.moved(0.0, 0.25, 0.0)
    for _ in range(9):
        n.saw([], floor)
    check("it left the picture at his basket, and he still knows", len(n.spots()) == 1 and abs(n.spots()[0][1] - FRONT - 0.15) < 0.01, n.spots())
    for _ in range(9):
        n.saw([], floor, stands=True)
    check("somebody took it away while he stood", not n.spots(), n.spots())
    for _ in range(3):
        n.saw([(0.0, FRONT + 0.9, 0.04)], floor[:14])
    for _ in range(9):
        n.saw([], floor)
    check("bare floor where it was: gone", not n.spots(), n.spots())

    # Driving, with everything but the Mega, the wheels and the room as on the robot
    room.picture = lambda x, y, h, **kw: picture(x, y, h, drive.BOX)
    drive.BOX, drive.OFF = None, [False]
    drive.cv2.cvtColor, plain = lambda img, how: img if how == cv2.COLOR_GRAY2BGR else plain(img, how), cv2.cvtColor
    svc = robot_service.SERVICE = robot_service.RobotService(drive.Mega, lambda: "made up").start()
    m = awareness.start(None, lambda: svc.wheels(), None, None, frame=lambda: WORLD.frame if WORLD.frame[1] is not None and not drive.OFF[0] else None)
    d = drive_to.start(lambda: svc, lambda: awareness.MAP)
    drive.wait(lambda: svc.status()["fresh"], 3)
    svc.arm()
    svc.resume()
    drive.wait(lambda: not svc.why_blocked(), 3)
    simulator.request({"action": "set", "values": SITS})

    def gone(box):
        """From his front to the thing, or what he did to it."""
        return round(box[2] - WORLD.y - FRONT * math.cos(WORLD.h), 2)

    def begin(box):
        with WORLD.lock:
            WORLD.x = WORLD.y = WORLD.h = WORLD.v = WORLD.w = 0.0
            drive.BOX, WORLD.rest = box, 9.0
        time.sleep(1.0)
        awareness.request({"action": "map", "do": "new"})
        m.near.clear()
        time.sleep(2.5)

    for name, blind, sees in (("he sees how he moves", False, True), ("nothing tells him how he moves", True, True), ("without this, to see that it is what stops him", True, False)):
        if part not in ("", {(False, True): "crate", (True, True): "blind", (True, False): "without"}[blind, sees]):
            continue
        begin(None)
        tick, looks, places = m.fusion.tick, m.floor_cam, m.places
        if blind:                           # as in his log: eyes.py measures nothing then
            m.places = None
            m.fusion.tick = lambda at, steps: ((0.0, 0.0, 0.0), 0.0, 0.0, False, "gyro")
        if not sees:
            m.floor_cam, looks.tell = None, lambda *a: None
        why = drive_to.request({"do": "plan", "x": 0.0, "y": 2.4}) or drive_to.request({"do": "go"})
        began = drive.wait(lambda: WORLD.v > 0.1, 15)
        front = WORLD.y + FRONT
        box = (-1.6, 1.6, front + 0.75, front + 1.15, 0.3)          # put before him while he rolls
        drive.BOX, least = box, [9.0]
        drive.wait(lambda: least.append(gone(box)) or d.state == "" or least[-1] < 0 or abs(WORLD.w) > 0.2, 25)
        if sees:
            check("a low crate is put in his way, %s: he doesn't touch it" % name, why is None and began and 0.08 < min(least) < 0.7, (why, d.note, min(least), WORLD.y))
        else:
            check("a low crate is put in his way, %s: he would touch it" % name, min(least) <= 0.0, (why, d.note, min(least), WORLD.y))
        d.stop()
        m.fusion.tick, m.floor_cam, m.places = tick, looks, places
        looks.tell = m.floor_seen
    if part in ("", "bare"):
        m.places = None                         # only this is tried here: his moves are measured badly on a floor that repeats
        begin(None)
        why = drive_to.request({"do": "plan", "x": 0.0, "y": 1.2}) or drive_to.request({"do": "go"})
        drive.wait(lambda: d.state == "", 45)
        check("the same way with nothing on it: he gets there", why is None and "Done" in d.note, (why, d.note, WORLD.y))
        begin(None)
        why = drive_to.request({"do": "plan", "x": 0.0, "y": 1.8}) or drive_to.request({"do": "go"})
        drive.wait(lambda: WORLD.v > 0.05, 15)
        drive.OFF[0], at = True, WORLD.y
        drive.wait(lambda: d.state == "", 30)
        check("his floor camera gives no pictures any more: he stops", why is None and "Done" not in d.note and WORLD.y - at < 1.2, (why, d.note, round(WORLD.y - at, 2)))

    for name, long, often in (("a shadow that he takes for a thing now and then", 0.6, 3.1), ("pictures of the floor that come late again and again", 0.0, 0.0)):
        if part not in ("", "click" if often else "late"):
            continue
        begin(None)
        m.places, real, quit_ = None, m.floor_cam.judge.things, []
        if often:                               # seen for a moment, gone for longer
            def now_and_then(img, mount, stuck=None):
                return ([(0.02 * i, FRONT + 0.3, 0.04) for i in range(-9, 10, 3)], []) if time.monotonic() % often < long else real(img, mount, stuck)
            m.floor_cam.judge.things = now_and_then
        else:
            def late():
                while not quit_:
                    drive.OFF[0] = time.monotonic() % 5.0 < 3.2
                    time.sleep(0.05)
            drive.threading.Thread(target=late, daemon=True).start()
        pushes, was = 0, False
        why = drive_to.request({"do": "plan", "x": 0.0, "y": 2.4}) or drive_to.request({"do": "go"})
        end = time.monotonic() + 45
        while d.state == "going" and time.monotonic() < end:
            told = any(WORLD.told[:2])
            pushes, was = pushes + (told and not was), told
            time.sleep(0.02)
        check("%s: he doesn't click his brake again and again, and says why he stopped" % name, why is None and d.state == "" and pushes <= 4 and "He stopped" in d.note, (why, pushes, d.state, d.note))
        d.stop()
        quit_.append(1)
        m.floor_cam.judge.things = real
        time.sleep(0.1)
        drive.OFF[0] = False

    WORLD.quit = True
    drive_to.stop()
    awareness.stop()
    svc.stop()
    print("RESULT %d passed, %d failed" % (drive.good, drive.bad))
    sys.exit(1 if drive.bad else 0)
