#!/usr/bin/env python3
"""What stands on the floor right ahead of him, by one picture of his floor camera.

eyes.py measures things too, but only from how the picture changes while he is known to move. On bare concrete, on a busy TX1 or in a turn it often
measures nothing, and then he drove as if nothing were there. This one needs no movement, no map and no knowledge of where he is: each small part of
the picture is floor or it isn't, by its colors, edges and pattern. What isn't is where it meets the floor, and as the picture is known to begin
right at the front of his basket, the lowest such part tells how much room he has.

  - floor_cam.npz holds the decision trees for that. They were learned from photos of the floor of one garage, with leaves, stains, cracks and mats
    as floor, and boxes, pallets, wheels, a door, tools, hoses and chains as things. Another floor may look like a thing to them: then he stops too early
  - hard edges between sunlight and shadow are sometimes taken for a thing
  - what is seen goes to near.py, seen twice or it doesn't count, and is remembered there where the picture ends
  - something at the lower edge of the picture is at his basket, wherever the camera's angle would put it: he doesn't go on toward it
  - the judging is done in a program of its own (apart.py). Between the other threads of this one 6 ms of it took 1.7 s, and he stood there without a
    fresh picture of the floor. Until that program is there, or if it ends, it is done here, slowly
  - a picture that is too dark tells nothing. drive_to.py doesn't drive forward without a fresh one
Only for a camera that looks down at the floor. Python 3.6. Needs numpy and OpenCV. Test: test_floor_cam.py
"""
import math
import os
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import apart
import simulator
import stitch

W, H, PART = 160, 120, 8        # the picture is made so small first, and judged in squares of PART
WINDOWS = 9, 25, 49
SURE = 0.62                     # a part that so many of the trees take for a thing
MAYBE, WHOLE = 0.35, 4          # or only so many, but in all of a piece of WHOLE x WHOLE parts: a thing like none that they have learned
TILT = 25.0                     # degrees. A camera that looks down less sees walls, not mainly floor
DARK, FLAT = 12.0, 3.0          # with less light than that, or only one color, a picture tells nothing
FAR_M = 2.5                     # from his front. Farther away a part of the picture is too large on the floor
LINE_M = 0.6                    # the picture begins so close to his front, or its lower edge says nothing about that
AT_LINE = 0.19                  # so far ahead of his front counts what is at the lower edge: closer than he goes to anything
FAST_S, SLOW_S = 0.2, 1.0       # from one look to the next: while he drives, while he stands
REST_S = 0.05                   # and at least so long a rest between two
MOST_S = 3.0                    # longer than this the other program isn't waited for
MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "floor_cam.npz")


def features(img):
    """rows x columns x n: for each part of a color picture, its colors, how much they change, how strong its edges are and whether they run one way."""
    lab = cv2.cvtColor(img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 1:] -= 128
    log = np.log(lab[..., 0] + 12.0) * 40
    gx, gy = cv2.Sobel(log, cv2.CV_32F, 1, 0, scale=0.25), cv2.Sobel(log, cv2.CV_32F, 0, 1, scale=0.25)
    size, xx, yy, xy, out = np.sqrt(gx * gx + gy * gy), gx * gx, gy * gy, gx * gy, []
    for k in WINDOWS:
        def around(x):
            return cv2.blur(x, (k, k), borderType=cv2.BORDER_REFLECT_101)
        mean = [around(lab[..., i]) for i in range(3)]
        out += [mean[0] / 50, mean[1] / 6, mean[2] / 6]
        out += [np.sqrt(np.maximum(around(lab[..., i] ** 2) - mean[i] ** 2, 0)) / (4 if i else 15) for i in range(3)]
        edge, a, b, c = around(size), around(xx), around(yy), around(xy)
        e = a + b + 1.0
        out += [np.log1p(edge), np.log1p(e) / 2, (a - b) / e, 2 * c / e, np.sqrt((a - b) ** 2 + 4 * c * c) / e]
        out.append(np.sqrt(np.maximum(around(size * size) - edge ** 2, 0)) / (edge + 1))
    return np.stack(out, -1)[PART // 2::PART, PART // 2::PART]


class Trees(object):
    """The learned trees, all in one table: which feature, the limit, where to go below and above it, and what a leaf says."""

    def __init__(self, path=MODEL):
        with np.load(path) as f:
            self.what, self.limit, self.low, self.high, self.says, self.first = [f[k] for k in ("what", "limit", "low", "high", "says", "first")]
            self.deep = int(f["deep"])
        self.low, self.high = self.low.astype(np.int64), self.high.astype(np.int64)

    def __call__(self, x):
        """x: n x features. For each, the share of the trees that call it a thing."""
        at, rows = np.repeat(self.first.astype(np.int64)[:, None], len(x), 1), np.arange(len(x))[None]
        for _ in range(self.deep):              # a leaf leads to itself
            at = np.where(x[rows, self.what[at]] <= self.limit[at], self.low[at], self.high[at])
        return self.says[at].mean(0) / 255.0


class Judge(object):
    """things(picture, how the camera sits) -> what stands on the floor in it."""

    def __init__(self, path=MODEL):
        self.trees, self._sits, self._at = Trees(path), None, None
        self.apart = None                       # apart.Apart: works out the parts where nothing holds it up

    def parts(self, img, stuck=None):
        """rows x columns: which parts of the picture are no floor. None: nobody can tell by this picture. stuck: parts that show himself, see eyes.py."""
        img = cv2.resize(img, (W, H), interpolation=cv2.INTER_AREA)
        if stuck is not None:
            stuck = cv2.resize((stuck > 6).astype(np.uint8), (W // PART, H // PART), interpolation=cv2.INTER_NEAREST)
        if self.apart is not None:
            try:
                return self.apart.ask("floor", img, stuck, most_s=MOST_S)
            except apart.Gone:
                pass
        return self.judged(img, stuck)

    def judged(self, img, stuck=None):
        """The same, here and now, for a picture of W x H and one number for each part."""
        f = features(img)
        small = cv2.resize(img, (16, 12), interpolation=cv2.INTER_AREA).astype(float)
        if small.mean() < DARK or small.std() < FLAT and not 40 < small.mean() < 215:
            return None
        share = self.trees(f.reshape(-1, f.shape[-1])).reshape(f.shape[:2])
        if stuck is not None:
            share[stuck > 0] = 0
        odd, maybe, piece = (share > SURE).astype(np.uint8), (share > MAYBE).astype(np.uint8), np.ones((WHOLE, WHOLE), np.uint8)
        # One alone is a leaf or noise
        sure = (odd > 0) & (cv2.filter2D(odd, -1, np.ones((3, 3), np.float32), borderType=cv2.BORDER_REPLICATE) >= 4)
        return sure | (cv2.morphologyEx(maybe, cv2.MORPH_OPEN, piece) > 0)

    def places(self, mount):
        """Where the lower edge of each part is if that is on the floor: rows x columns x (right, forward), from the axle. nan: nowhere near."""
        lens = stitch.Lens(mount, W, H)
        if lens.key != self._sits:
            rows, cols = H // PART, W // PART
            p = np.array([[(x + 0.5) * PART, (y + 1) * PART - 0.5] for y in range(rows) for x in range(cols)], float)
            self._sits, self._at = lens.key, lens.floor(p)[:, :2].reshape(rows, cols, 2)
        return self._at

    def things(self, img, mount, stuck=None):
        """(places [(right, forward, radius)] where something begins that stands there, the nearest one of each column, bare: [(right, forward)] of the
        floor seen before that), or None if the picture tells nothing."""
        odd = self.parts(img, stuck)
        if odd is None:
            return None
        at, front, half = self.places(mount), simulator.shape()[0], simulator.shape()[2]
        rows, cols = odd.shape
        with np.errstate(invalid="ignore"):
            good = np.isfinite(at[..., 1]) & (at[..., 1] - front < FAR_M)
        line = float(at[-1, cols // 2, 1]) - front
        spots, bare = [], []
        for x in range(cols):
            for y in range(rows - 1, -1, -1):
                if not good[y, x]:
                    break
                r, f = float(at[y, x, 0]), float(at[y, x, 1])
                if not odd[y, x]:
                    bare.append((r, f))
                    continue
                wide = abs(float(at[y, min(x + 1, cols - 1), 0] - at[y, max(x - 1, 0), 0])) / 4
                if y == rows - 1 and line < LINE_M and abs(r) < half + 0.1:
                    f = min(f, front + AT_LINE)         # it goes on below the picture: that is at his basket, whatever the angle of the camera says
                spots.append((r, f, max(0.02, min(0.06, wide))))
                break
        return spots, bare


class FloorCam(object):
    """Looks again and again. frame() -> (number, picture) or None. tell(when the picture was taken, spots, bare): what it saw.
    busy() -> whether he drives or is about to. stuck() -> parts of the picture that show himself, or None."""

    def __init__(self, frame, tell, busy, stuck=lambda: None, mount=simulator.mount, clock=time.monotonic):
        self.frame, self.tell, self.busy, self.stuck, self.mount, self._clock = frame, tell, busy, stuck, mount, clock
        self.judge, self.at, self.note, self.nearest, self.ms = None, -1e9, "", None, 0.0       # at: when the last picture that told something was taken
        self._number, self._quit = None, threading.Event()
        if cv2 is not None:
            try:
                self.judge = Judge()
            except (OSError, IOError, KeyError, ValueError) as e:
                print("[floor camera] it can't tell things from floor: %r" % e)

    def on(self):
        """Whether he has a camera that looks at the floor, and this can judge its pictures."""
        return self.judge is not None and self.mount()["tilt"] >= TILT

    def age(self):
        """How old the last picture is that told something, in seconds."""
        return self._clock() - self.at

    def start(self):
        threading.Thread(target=self._run, name="floor-look", daemon=True).start()

    def stop(self):
        self._quit.set()
        other = self.judge and self.judge.apart
        if other:
            self.judge.apart = None
            other.close()

    def _run(self):
        while not self._quit.wait(0.02):
            began = self._clock()
            try:
                self.look()
            except Exception as e:
                print("[floor camera] %r" % e)
                self._quit.wait(1.0)
            # A look that took long mostly waited for its turn. To rest longer after it would only make the next one later
            self._quit.wait(max(REST_S, (FAST_S if self.busy() else SLOW_S) - (self._clock() - began)))

    def look(self):
        """One picture. True if it told something."""
        got = self.frame() if self.on() else None
        if got is None or got[1] is None or got[0] == self._number or got[1].ndim != 3:
            return False
        begun, self._number = self._clock(), got[0]
        at = getattr(got, "at", begun)          # he turns on while the picture is on its way
        mount = self.mount()
        seen = self.judge.things(got[1], mount, self.stuck())
        self.ms += 0.2 * ((self._clock() - begun) * 1000 - self.ms)
        if seen is None:
            self.note = "The picture of his floor camera is too dark."
            return False
        self.note = ""
        front, _, half = simulator.shape()
        ahead = [f - front for r, f, _ in seen[0] if abs(r) < half + 0.08]
        self.nearest = min(ahead) if ahead else None
        self.tell(at, seen[0], seen[1])
        self.at = at
        return True
