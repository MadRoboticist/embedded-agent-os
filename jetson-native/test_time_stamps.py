#!/usr/bin/env python3
"""When each picture, turn of the laser and picture of distances was taken, and two cameras of the same moment."""
import json
import os
import struct
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIPPED: needs numpy and OpenCV")
    sys.exit(0)
import depth
import eyes
import lidar
import vision_detector as v

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


class Cap(object):
    """A USB camera as its driver shows it: up to 4 pictures wait in line, and when that is full no newer one gets in. A picture is one gray, which tells
    when it was taken: as if he turned meanwhile."""
    BEGAN = time.monotonic()

    def __init__(self, hz=15.0, stamps=True):
        self.gap, self.stamps, self.line, self.next, self.now, self.unpacked = 1.0 / hz, stamps, [], time.monotonic(), None, 0

    def _fill(self):
        while self.next <= time.monotonic():
            if len(self.line) < 4:
                self.line.append(self.next)
            self.next += self.gap

    def grab(self):
        self._fill()
        while not self.line:
            time.sleep(0.002)
            self._fill()
        self.now = self.line.pop(0)
        return True

    def get(self, what):
        return (self.now + v.EXPOSE_S) * 1000.0 if self.stamps else 40.0

    def retrieve(self):
        self.unpacked += 1
        return True, np.full((48, 64, 3), int((self.now - self.BEGAN) * 40) % 250, np.uint8)

    def read(self):
        return self.grab() and self.retrieve()

    def isOpened(self):
        return True

    def release(self):
        pass


c = Cap()
time.sleep(0.1)
frame, at, off = v.read_picture(c)
check("a picture has the time when it was taken, by the clock of the camera's driver", at == c.now and off < 0.05, off)
time.sleep(1.2)                         # the TX1 was busy with something else
asked, before = time.monotonic(), c.unpacked
frame, at, off = v.read_picture(c)
check("after a pause he doesn't take the old pictures that waited in line", asked - at < 0.1 and c.unpacked == before + 1, "%.0f ms old" % (1000 * (asked - at)))
c = Cap(stamps=False)
frame, at, off = v.read_picture(c)
check("without such a clock it is guessed, and he knows that it is less exact", abs(time.monotonic() - v.LATE_S - at) < 0.03 and off >= 0.05)


class Plain(object):
    def grab(self):
        return True

    def read(self):
        return False, None


check("no picture is none", v.read_picture(Plain())[0] is None)
s = v.Shot(3, "x", 5.0, 0.02)
check("it is still (number, picture) for everyone else", s == (3, "x") and tuple(s) + (1,) == (3, "x", 1) and v.taken(s) == 5.0 and v.taken((3, "x"), 9.0) == 9.0)

# ---- the floor camera and the front camera, while both threads run
v.usb_cameras = lambda: [{"id": "a", "name": "A", "device": 1}, {"id": "b", "name": "B", "device": 2}]
v.has_csi = lambda: False
CAPS = {1: Cap(), 2: Cap()}
CAPS[2].next += 0.03            # two cameras never take theirs at quite the same time


def opened(label, device=None):
    return CAPS[device], CAPS[device].read()[1], ""


v.open_camera, v.garbled = opened, lambda frame: False
main = v.VisionSystem()
main.choice = "a"
third = main.third = v.ThirdCamera(main)
third.set["camera"] = "b"
main.start()
third.start()
end = time.monotonic() + 5
while (main.fresh_frame() is None or third.frame() is None) and time.monotonic() < end:
    time.sleep(0.02)
time.sleep(0.5)
check("nothing is kept while nobody asks for two", not main.film._shots and not third.film._shots)
main.pair("third")
time.sleep(0.6)
single, apart, after, count, order = [], [], 0.0, 0, True
t0 = time.monotonic()
while time.monotonic() - t0 < 4.0:
    a, b = third.frame(), main.fresh_frame()
    single.append(abs(a.at - b.at))
    got = main.pair("third", after)
    n = struct.unpack("<I", got[:4])[0]
    head = json.loads(got[4:4 + n].decode())
    order, after, count = order and head["at"] > after, head["at"], count + 1
    apart.append(abs(head["apart"]))
print("the newest of each: up to %.0f ms apart; as a pair: up to %.0f ms, %d pairs in 4 s" % (1000 * max(single), 1000 * max(apart), count))
check("a pair is from the same moment", max(apart) < 0.05 and max(apart) < max(single))
check("each pair is newer than the one before, and they come quickly enough", order and count >= 20, count)
j = got[4 + n:]
one, two = [cv2.imdecode(np.frombuffer(x, np.uint8), 1) for x in (j[:head["sizes"][0]], j[head["sizes"][0]:])]
check("both are whole pictures", one is not None and two is not None and len(j) == sum(head["sizes"]))
check("a camera that isn't there gives no pair", main.pair("second") is None)
out = {}


def ask(which):
    out[which] = main.same_moment(which, "t1")


ask("")
time.sleep(0.15)                        # the browser asks for the other one a little later
ask("third")
check("on the map too: pictures that are asked for together belong together", abs(out[""].at - out["third"].at) < 0.05, "%.0f ms" % (1000 * abs(out[""].at - out["third"].at)))
main.running = False
third.stop()
main.stop()

# ---- those that use it
e = eyes.Eyes(lambda: None, lambda: False)
e.see(np.random.RandomState(1).randint(0, 255, (480, 640), np.uint8), at=123.0)
check("what moved him counts for the moment of the picture, not for when it was worked out", e._plain[1] == 123.0)

import awareness


class Rel(object):
    def rel(self, at):
        return (0.0, -0.4, 0.0) if at == 5.0 else None          # he has gone 0.4 m ahead since then


m = awareness.Awareness.__new__(awareness.Awareness)
m.fusion, m.m = Rel(), {"watch": True}
check("a place that a late picture shows is put where it is from where he stands now", np.allclose(m.since([(0.5, 2.0, 0.3, 0.1)], 5.0), [(0.5, 1.6, 0.3, 0.1)])
      and m.since([(0.5, 2.0, 0.3, 0.1)], 6.0) == [(0.5, 2.0, 0.3, 0.1)] and m.since([], 5.0) == [])
e._is, e._at = ((1.0, 2.0, 0.0), True, 0), 77.0
e.take()
check("and the camera tells of which moment its places are", e.taken_at == 77.0)

d = depth.Stream.__new__(depth.Stream)
r, w = os.pipe()
os.write(w, b"x")
d.fd, d.w, d.h, d.row, d.maps = r, 4, 2, 8, [struct.pack("<8H", *range(8))]
sent, took = time.monotonic() - 0.2, []


def asked_(what, b):
    if what == depth.DQBUF:
        if took:
            raise BlockingIOError()
        took.append(1)
        struct.pack_into("<IIII", b, 0, 0, 1, 16, 0)
        struct.pack_into("<qq", b, 24, int(sent), int((sent % 1) * 1e6))


d._ask, d.on = asked_, False
raw = d.read()
check("distances have the time when they were measured", raw is not None and abs(d.at - (sent - depth.EXPOSE_S)) < 0.001, d.at - sent)


class Serial(object):
    in_waiting, baudrate = 1152, 115200


check("a turn of the laser that waited in line is so much older", abs(lidar.Lidar._waits(Serial()) - 0.1) < 1e-6 and lidar.Lidar._waits(object()) == 0.0)
print("%d good, %d bad" % (good, bad))
os._exit(1 if bad else 0)
