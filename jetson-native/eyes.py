"""How far he moved and turned, from the camera alone.

Small corners in the picture are followed from one frame to the next. The camera's height and tilt are known, so
a point on the floor has a known place, and how those places shift gives the movement in meters. Points that are
not on the floor help with the turn. He can only go forward, back and around, so that is all that is looked for.

It adds up: small errors grow with the distance. Recognizing a place he has been before is a later step.
Python 3.6 compatible. Needs numpy and OpenCV; without them the wheels are used as before.
"""
import math
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import simulator

WIDTH = 480                     # pictures are made this wide first
TILE, WEAK = 40, 2e-4           # up to two points in each part of the picture this big, if there is anything to see
LEAST, LEAST_FLOOR = 24, 12     # fewer that agree: not believed
FLOOR_SHARE = 0.3               # of the points where floor can be, so many must move like it: else furniture fills the view
CAP = 2.5                       # pixels; what is farther off doesn't agree
NEAR_M, FLOOR_M = 0.5, 6.0      # nothing above the floor is taken to be nearer; floor farther away says too little
CELL = 24
GAP_S = 0.5                     # a longer pause between pictures and it starts afresh


class Moves(object):
    """feed() gray pictures; x, y, h is where he is seen to be, from where it began."""

    def __init__(self, sizes=None, ahead=None):
        self.sizes, self.ahead = sizes or simulator.sizes, ahead or simulator.camera_ahead
        self.x = self.y = self.h = 0.0
        self.lost()
        self.stuck = None       # parts of the picture that never move with the rest: his own arms

    def lost(self):
        self.key = self.key_pts = self.last = self.pts = None
        self.step = (0.0, 0.0)  # (forward, turn) since the key picture
        self.speed = (0.0, 0.0)
        self.good = self.good_way = False
        self.agree = 0

    # ------------------------------------------------------------- geometry
    # Directions are (right, forward, up), level, from the camera. A turn is clockwise.

    def _prepare(self, w, h):
        s = self.sizes()
        self.f = w / 2.0 / math.tan(s["fov"] / 2 * (1.0 if s["fov"] < 3.2 else math.pi / 180))
        t = s["tilt"] * math.pi / 180
        self.ct, self.st, self.high, self.c, self.w, self.hh = math.cos(t), math.sin(t), s["camera"], self.ahead(), w, h

    def _rays(self, p):
        a, b = (p[:, 0] - self.w / 2.0) / self.f, (p[:, 1] - self.hh / 2.0) / self.f
        return np.stack([a, self.ct - b * self.st, -self.st - b * self.ct], 1)

    def _floor(self, d):
        """Place on the floor (right, forward) seen from the wheel axle, and which rays reach it near enough."""
        ok = d[:, 2] < -self.high / FLOOR_M
        k = self.high / np.where(ok, -d[:, 2], 1.0)
        return np.stack([d[:, 0] * k, d[:, 1] * k + self.c], 1), ok

    def _pixels(self, r, f, u):
        z = np.maximum(f * self.ct - u * self.st, 0.05)
        return np.stack([r / z * self.f + self.w / 2.0, (-f * self.st - u * self.ct) / z * self.f + self.hh / 2.0], 1)

    def _seen_from(self, way, turn, r, f):
        """Places given from the axle before a move, from the camera after it."""
        k = way * (math.sin(turn / 2) / (turn / 2) if abs(turn) > 1e-6 else 1.0)
        r, f = r - k * math.sin(turn / 2), f - k * math.cos(turn / 2)
        c, s = math.cos(turn), math.sin(turn)
        return r * c - f * s, r * s + f * c - self.c

    def _off(self, way, turn, rays, spots, floor, to):
        """How far each point is, in pixels, from where this move would put it: (as floor, as something standing higher or farther)."""
        r, f = self._seen_from(way, turn, spots[:, 0], spots[:, 1])
        a = self._pixels(r, f, np.full(len(r), -self.high)) - to
        c, s = math.cos(turn), math.sin(turn)
        end = self._pixels(rays[:, 0] * c - rays[:, 1] * s, rays[:, 0] * s + rays[:, 1] * c, rays[:, 2])
        flat = NEAR_M / np.hypot(rays[:, 0], rays[:, 1])
        r, f = self._seen_from(way, turn, rays[:, 0] * flat, rays[:, 1] * flat + self.c)
        line = self._pixels(r, f, rays[:, 2] * flat) - end
        t = np.clip(((to - end) * line).sum(1) / np.maximum((line * line).sum(1), 1e-9), 0, 1)
        b = end + line * t[:, None] - to
        return np.where(floor[:, None], a, 1e3), b

    def _cost(self, move, args):
        a, b = self._off(move[0], move[1], *args)
        a, b = (a * a).sum(1), (b * b).sum(1)
        return float(np.minimum(np.minimum(a, b + 0.5), CAP * CAP).sum())

    def _solve(self, before, after, guess):
        """(way, turn, points that agree, floor points that agree) from the points before to those after."""
        rays = self._rays(before)
        spots, floor = self._floor(rays)
        args = (rays, spots, floor, after)
        spots2, floor2 = self._floor(self._rays(after))
        tries = [guess, (0.0, 0.0)]
        both = np.nonzero(floor & floor2)[0]
        if len(both):
            # every floor point alone gives a move
            for i in both[np.linspace(0, len(both) - 1, min(16, len(both))).astype(int)]:
                (r1, f1), (r2, f2) = spots[i], spots2[i]
                way = turn = 0.0
                for _ in range(4):
                    turn = (r1 - r2) / (f2 + way / 2)
                    way = (f1 - f2) + turn * r2
                if abs(way) < 1.0 and abs(turn) < 0.6:
                    tries.append((float(way), float(turn)))
        turns = np.arctan2(rays[:, 0], rays[:, 1])
        d2 = self._rays(after)
        tries.append((guess[0], float(np.median(turns - np.arctan2(d2[:, 0], d2[:, 1])))))
        best = min(tries, key=lambda m: self._cost(m, args))
        cost = self._cost(best, args)
        for _ in range(6):
            a, b = self._off(best[0], best[1], *args)
            qa, qb = (a * a).sum(1), (b * b).sum(1) + 0.5
            use_a, off = qa <= qb, np.minimum(qa, qb) < CAP * CAP
            if off.sum() < 6:
                break
            e = np.where(use_a[:, None], a, b)[off].ravel()
            cols = []
            for dw, dt in ((1e-3, 0.0), (0.0, 1e-3)):
                a2, b2 = self._off(best[0] + dw, best[1] + dt, *args)
                cols.append((np.where(use_a[:, None], a2, b2)[off].ravel() - e) / 1e-3)
            j = np.stack(cols, 1)
            d = np.linalg.solve(j.T.dot(j) + np.diag([1e-3, 1e-3]), -j.T.dot(e))
            new = (best[0] + float(d[0]), best[1] + float(d[1]))
            c = self._cost(new, args)
            if c >= cost:
                break
            best, cost = new, c
        a, b = self._off(best[0], best[1], *args)
        qa, qb = (a * a).sum(1), (b * b).sum(1)
        on = (qa < CAP * CAP) & (qa <= qb + 0.5)
        return best[0], best[1], np.minimum(qa, qb) < CAP * CAP, int(on.sum()) if on.sum() >= FLOOR_SHARE * (floor & ((qa < CAP * CAP) | (np.abs(after - before).max(1) > 0.7))).sum() else 0

    # ------------------------------------------------------------- pictures

    def _find(self, img):
        """Corners from all over the picture: else the one thing with the most contrast, his own arm, gets them all."""
        mask = None
        if self.stuck is not None:
            mask = np.where(cv2.resize((self.stuck > 6).astype(np.uint8), (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST) > 0, 0, 255).astype(np.uint8)
        strong = cv2.cornerMinEigenVal(img, 5)
        if mask is not None:
            strong[mask == 0] = 0
        strong[:4], strong[-4:], strong[:, :4], strong[:, -4:] = 0, 0, 0, 0
        out = []
        for y in range(0, img.shape[0] - TILE // 2, TILE):
            for x in range(0, img.shape[1] - TILE // 2, TILE):
                part = strong[y:y + TILE, x:x + TILE]
                for _ in range(2):
                    _, best, _, at = cv2.minMaxLoc(part)
                    if best < WEAK:
                        break
                    out.append((x + at[0], y + at[1]))
                    part[max(0, at[1] - 9):at[1] + 10, max(0, at[0] - 9):at[0] + 10] = 0
        return np.array(out, np.float32).reshape(-1, 2)

    def _new_key(self, img):
        self.key, self.last = img, img
        self.key_pts = self.pts = self._find(img)
        self.at, self.step = (self.x, self.y, self.h), (0.0, 0.0)

    def _follow(self, img):
        how = dict(winSize=(17, 17), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03))
        p = self.pts.reshape(-1, 1, 2)
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.last, img, p, None, **how)
        back, ok2, _ = cv2.calcOpticalFlowPyrLK(img, self.last, q, None, **how)
        q = q.reshape(-1, 2)
        fine = (ok.ravel() > 0) & (ok2.ravel() > 0) & (np.abs(back - p).reshape(-1, 2).max(1) < 0.7)
        fine &= (q[:, 0] > 2) & (q[:, 1] > 2) & (q[:, 0] < img.shape[1] - 3) & (q[:, 1] < img.shape[0] - 3)
        return q, fine

    def _note_stuck(self, before, after, agree):
        """Points that stay put in the picture while the rest moves are on himself."""
        moved = np.abs(after - before).max(1)
        if np.median(moved[agree]) < 4:
            return
        if self.stuck is None:
            self.stuck = np.zeros((self.hh // CELL + 1, self.w // CELL + 1), np.int16)
        at = (after / CELL).astype(int)
        still = (moved < 0.7) & ~agree
        np.add.at(self.stuck, (at[still, 1], at[still, 0]), 1)
        np.add.at(self.stuck, (at[agree, 1], at[agree, 0]), -2)
        np.clip(self.stuck, 0, 20, self.stuck)

    def feed(self, img):
        """A gray picture. True when the movement since the last one is known."""
        if img.shape[1] > WIDTH:
            img = cv2.resize(img, (WIDTH, int(round(img.shape[0] * float(WIDTH) / img.shape[1]))), interpolation=cv2.INTER_AREA)
        self._prepare(img.shape[1], img.shape[0])
        if self.key is None or self.key.shape != img.shape or len(self.pts) < LEAST:
            self._new_key(img)
            self.good = self.good_way = False
            return False
        q, fine = self._follow(img)
        self.good = self.good_way = False
        if fine.sum() >= LEAST:
            before, after = self.key_pts[fine], q[fine]
            way, turn, agree, floor = self._solve(before, after, (self.step[0] + self.speed[0], self.step[1] + self.speed[1]))
            self.agree = int(agree.sum())
            self.good = bool(self.agree >= LEAST and self.agree >= 0.45 * len(before) and self.agree >= 0.3 * len(q))   # not just his own arms
            self.good_way = bool(self.good and floor >= LEAST_FLOOR)
        if not self.good:
            self._new_key(img)              # what happened since the last picture is not known
            self.speed = (0.0, 0.0)
            return False
        if not self.good_way:
            way = self.step[0] + self.speed[0]      # as before; whoever asks can use the wheels instead
        self._note_stuck(before, after, agree)
        self.speed = (way - self.step[0], turn - self.step[1])
        self.step = (way, turn)
        k = way * (math.sin(turn / 2) / (turn / 2) if abs(turn) > 1e-6 else 1.0)
        x, y, h = self.at
        self.x, self.y, self.h = x + k * math.sin(h + turn / 2), y + k * math.cos(h + turn / 2), h + turn
        if abs(way) > 0.2 or abs(turn) > 0.14 or fine.sum() < 0.5 * len(self.key_pts) or len(self.key_pts) < 60:
            self._new_key(img)
        else:
            self.last, self.pts, self.key_pts = img, q[fine], before
        return True


class Eyes(object):
    """Watches the camera while he moves, for the map."""

    def __init__(self, frame, moving):
        self.frame, self.moving = frame, moving     # () -> (number, picture) or None; whether he may be moving
        self.m = Moves() if cv2 is not None else None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._taken, self._at, self._way = (0.0, 0.0, 0.0), 0.0, True
        self.busy_ms = 0.0

    def start(self):
        if self.m is not None:
            t = threading.Thread(target=self._run, name="eyes")
            t.daemon = True
            t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        seen, last, until = None, 0.0, 0.0
        while not self._stop.wait(0.02):
            try:
                now = time.monotonic()
                if self.moving():
                    until = now + 1.0
                got = self.frame() if now < until else None
                if got is None:
                    if self.m.key is not None:
                        self.m.lost()
                    self._stop.wait(0.03)
                    continue
                if got[0] == seen:
                    continue
                seen = got[0]
                self.see(got[1], now - last > GAP_S)
                last = now
                self._stop.wait(min(0.1, self.busy_ms / 1000.0))        # at most half of a core
                self.busy_ms += 0.1 * ((time.monotonic() - now) * 1000 - self.busy_ms)
            except Exception as e:
                print("[eyes] %s" % e)
                self.m.lost()
                self._stop.wait(5)

    def see(self, img, afresh=False):
        with self._lock:
            if afresh:
                self.m.lost()
            if img.ndim == 3:
                img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            if self.m.feed(img):
                self._at, self._way = time.monotonic(), self.m.good_way

    def take(self):
        """(right, forward, turn, whether forward was seen) since the last call, from his place then. None while it is not known."""
        if self.m is None:
            return None
        with self._lock:
            x, y, h = self._taken
            self._taken = (self.m.x, self.m.y, self.m.h)
            if not self.m.good or time.monotonic() - self._at > GAP_S:
                return None
            dx, dy = self.m.x - x, self.m.y - y
            return dx * math.cos(h) - dy * math.sin(h), dx * math.sin(h) + dy * math.cos(h), self.m.h - h, self._way
