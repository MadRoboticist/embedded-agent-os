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

import level
import simulator

WIDTH = 480                     # pictures are made this wide first
TILE, WEAK = 40, 2e-4           # up to two points in each part of the picture this big, if there is anything to see
ENOUGH = 60                     # with fewer points weaker ones are taken too
LEAST, LEAST_FLOOR = 24, 12     # fewer that agree: not believed
FLOOR_SHARE = 0.3               # of the points where floor can be, so many must move like it: else furniture fills the view
CAP = 2.5                       # pixels; what is farther off doesn't agree
NEAR_M, FLOOR_M = 0.5, 6.0      # nothing above the floor is taken to be nearer; floor farther away says too little
BELOW = 0.05                    # radians that his camera may lean more than he knows
CELL = 24
STALE_S = 0.2                   # at 15 pictures a second the next one should long be there
BUSY_S = 1.5                    # so long he may be at one picture
GAP_S = 0.5                     # a longer pause between pictures and it starts afresh


class Moves(object):
    """feed() gray pictures; x, y, h is where he is seen to be, from where it began."""

    def __init__(self, mount=simulator.mount):
        self.breaks = 0         # how often what happened between two pictures stayed unknown
        self.mount = mount      # () -> how the camera sits, see simulator.mount
        self.x = self.y = self.h = 0.0
        self.lost()
        self.places = []        # what was measured beside the way: [((x, y, h) then, [(right, forward, up, error)])]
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
        s = self.mount()
        self.f = w / 2.0 / math.tan(math.radians(s["fov"]) / 2)
        t = s["tilt"] * math.pi / 180
        self.ct, self.st, self.high, self.c, self.w, self.hh = math.cos(t), math.sin(t), s["camera"], s["ahead"], w, h
        self.side = float(s.get("side") or 0.0)         # and sits this far to the right of his middle
        yaw = math.radians(s.get("yaw") or 0.0)         # it looks this much to the right of where it should
        self.cy, self.sy = math.cos(yaw), math.sin(yaw)

    def _rays(self, p):
        a, b = (p[:, 0] - self.w / 2.0) / self.f, (p[:, 1] - self.hh / 2.0) / self.f
        f = self.ct - b * self.st
        return np.stack([a * self.cy + f * self.sy, f * self.cy - a * self.sy, -self.st - b * self.ct], 1)

    def _floor(self, d):
        """Place on the floor (right, forward) seen from the wheel axle, and which rays reach it near enough."""
        ok = d[:, 2] < -self.high / FLOOR_M
        k = self.high / np.where(ok, -d[:, 2], 1.0)
        return np.stack([d[:, 0] * k + self.side, d[:, 1] * k + self.c], 1), ok

    def _pixels(self, r, f, u):
        r, f = r * self.cy - f * self.sy, r * self.sy + f * self.cy
        z = np.maximum(f * self.ct - u * self.st, 0.05)
        return np.stack([r / z * self.f + self.w / 2.0, (-f * self.st - u * self.ct) / z * self.f + self.hh / 2.0], 1)

    def _seen_from(self, way, turn, r, f):
        """Places given from the axle before a move, from the camera after it."""
        k = way * (math.sin(turn / 2) / (turn / 2) if abs(turn) > 1e-6 else 1.0)
        r, f = r - k * math.sin(turn / 2), f - k * math.cos(turn / 2)
        c, s = math.cos(turn), math.sin(turn)
        return r * c - f * s - self.side, r * s + f * c - self.c

    def _off(self, way, turn, rays, spots, floor, to):
        """How far each point is, in pixels, from where this move would put it: (as floor, as something standing higher or farther)."""
        r, f = self._seen_from(way, turn, spots[:, 0], spots[:, 1])
        a = self._pixels(r, f, np.full(len(r), -self.high)) - to
        c, s = math.cos(turn), math.sin(turn)
        end = self._pixels(rays[:, 0] * c - rays[:, 1] * s, rays[:, 0] * s + rays[:, 1] * c, rays[:, 2])
        flat = NEAR_M / np.hypot(rays[:, 0], rays[:, 1])
        r, f = self._seen_from(way, turn, rays[:, 0] * flat + self.side, rays[:, 1] * flat + self.c)
        line = self._pixels(r, f, rays[:, 2] * flat) - end
        # Looking down, nothing is farther than the floor. Without that, a short way past near things looks like a long one past far things
        out = np.hypot(rays[:, 0], rays[:, 1])
        k = self.high * 1.1 / np.maximum(-rays[:, 2] / out - BELOW, 1e-3) / out
        r, f = self._seen_from(way, turn, rays[:, 0] * k + self.side, rays[:, 1] * k + self.c)
        size = np.maximum((line * line).sum(1), 1e-9)
        least = np.clip(((self._pixels(r, f, rays[:, 2] * k) - end) * line).sum(1) / size, 0, 1)
        t = np.clip(((to - end) * line).sum(1) / size, least, 1)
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

    def _measure(self, before, after, agree, way, turn):
        """Where the points are, from the two directions they were seen in: nothing is assumed about them."""
        if abs(way) < 0.08:
            return
        a, b = self._rays(before[agree]), self._rays(after[agree])
        c, s = math.cos(turn), math.sin(turn)
        a = np.stack([a[:, 0] * c - a[:, 1] * s, a[:, 0] * s + a[:, 1] * c, a[:, 2]], 1)
        a, b = a / np.linalg.norm(a, axis=1)[:, None], b / np.linalg.norm(b, axis=1)[:, None]
        r, f = self._seen_from(way, turn, np.full(1, self.side), np.full(1, self.c))
        o = np.array([r[0], f[0], 0.0])                  # the first camera, from the second
        ab, ao, bo = (a * b).sum(1), a.dot(o), b.dot(o)
        n = np.maximum(1 - ab * ab, 1e-9)
        far = (bo - ab * ao) / n                         # along b, where it comes closest to a
        err = far * (0.7 / self.f) / np.sqrt(n)
        spot = b * far[:, None]
        ok = (far > 0.3) & (far < 7) & (err < 0.12 * far) & (bo * ab - ao > 0)
        if ok.any():
            up = np.abs(b[:, 2]) * err + 0.01
            self.places.append(((self.x, self.y, self.h), [(float(p[0]) + self.side, float(p[1]) + self.c, float(p[2]) + self.high, float(u)) for p, u in zip(spot[ok], up[ok])]))
            del self.places[:-20]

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
        # In a dim room, and when a turn smears the picture, no corner is strong. Then weaker ones will do: _follow() drops those that
        # can't be found again both ways, and the rest still has to agree on one move.
        for weak in (WEAK, WEAK / 8, WEAK / 64):
            out = self._corners(strong.copy(), weak)
            if len(out) >= ENOUGH:
                break
        return np.array(out, np.float32).reshape(-1, 2)

    @staticmethod
    def _corners(strong, weak):
        # All tiles at once. One call for each would let the other threads in hundreds of times, and each time this one waits for its turn
        rows, cols = [len(range(0, n - TILE // 2, TILE)) for n in strong.shape]
        whole = np.zeros((rows * TILE, cols * TILE), strong.dtype)
        h, w = min(strong.shape[0], rows * TILE), min(strong.shape[1], cols * TILE)
        whole[:h, :w] = strong[:h, :w]
        tiles = whole.reshape(rows, TILE, cols, TILE).swapaxes(1, 2).reshape(rows * cols, -1)
        n, side = np.arange(rows * cols), np.arange(TILE)
        first = tiles.argmax(1)
        best = tiles[n, first]
        y, x = first // TILE, first % TILE
        near = (np.abs(side - y[:, None]) <= 9)[:, :, None] & (np.abs(side - x[:, None]) <= 9)[:, None, :]
        tiles[near.reshape(len(n), -1)] = 0
        second = tiles.argmax(1)
        good = np.stack([best >= weak, (best >= weak) & (tiles[n, second] >= weak)], 1)
        at = np.stack([first, second], 1)
        return np.stack([n[:, None] % cols * TILE + at % TILE, n[:, None] // cols * TILE + at // TILE], 2)[good]

    def _new_key(self, img):
        self.key, self.last = img, img
        self.key_pts = self.pts = self._find(img)
        self.at, self.step = (self.x, self.y, self.h), (0.0, 0.0)

    def _follow(self, img):
        how = dict(winSize=(17, 17), maxLevel=4, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03), minEigThreshold=1e-6)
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

    def _without_himself(self, before, after, way, turn):
        """An arm of his that fills much of the picture says "nothing moves", and it is always sure. If all that does move agrees on a
        move of his, then that is what he did: (before, after, way, turn, agree, floor) from it alone. Else None."""
        if abs(way) > 0.03 or abs(turn) > 0.02:
            return None
        far = np.abs(after - before).max(1)
        on = far > 1.5
        n = int(on.sum())
        if n < LEAST or n < 0.2 * len(before) or np.ptp(before[on, 0]) < 0.35 * self.w or np.ptp(before[on, 1]) < 0.2 * self.hh:
            return None                 # too little, or in one spot: more likely somebody who walks by
        rays = self._rays(before[~on])
        args = (rays,) + self._floor(rays) + (after[~on],)
        if (~on).sum() >= 10 and self._cost((way, turn), args) < 0.7 * self._cost((0.0, 0.0), args):
            return None                 # an arm doesn't move at all. These do a little, the way he does: he is only slow
        way, turn, agree, floor = self._solve(before[on], after[on], (self.step[0] + self.speed[0], self.step[1] + self.speed[1]))
        if agree.sum() < max(LEAST, 0.7 * n) or abs(way) < 0.01 and abs(turn) < 0.005:
            return None
        return before[on], after[on], way, turn, agree, floor

    def _note_himself(self, before, after):
        if self.stuck is None:
            self.stuck = np.zeros((self.hh // CELL + 1, self.w // CELL + 1), np.int16)
        still = np.abs(after - before).max(1) < 0.7
        at = (after[still] / CELL).astype(int)
        np.add.at(self.stuck, (at[:, 1], at[:, 0]), 4)
        np.clip(self.stuck, 0, 20, self.stuck)

    def feed(self, img):
        """A gray picture. True when the movement since the last one is known."""
        if img.shape[1] > WIDTH:
            img = cv2.resize(img, (WIDTH, int(round(img.shape[0] * float(WIDTH) / img.shape[1]))), interpolation=cv2.INTER_AREA)
        self._prepare(img.shape[1], img.shape[0])
        if self.key is None or self.key.shape != img.shape or len(self.pts) < LEAST:
            self._new_key(img)
            self.good = self.good_way = False
            self.breaks += 1
            return False
        q, fine = self._follow(img)
        self.good = self.good_way = False
        if fine.sum() >= LEAST:
            before, after = self.key_pts[fine], q[fine]
            way, turn, agree, floor = self._solve(before, after, (self.step[0] + self.speed[0], self.step[1] + self.speed[1]))
            other = self._without_himself(before, after, way, turn)
            if other is not None:
                self._note_himself(before, after)
                before, after, way, turn, agree, floor = other
            self.agree = int(agree.sum())
            self.good = bool(self.agree >= LEAST and self.agree >= 0.45 * len(before) and (other is not None or self.agree >= 0.3 * len(q)))   # not just his own arms
            # "Nothing moves", but some of it does: an arm of his may hide the rest. Until that is clear the wheels tell the way.
            doubt = other is None and abs(way) < 0.03 and abs(turn) < 0.01 and (np.abs(after - before).max(1) > 0.7).sum() >= max(8, 0.04 * len(before))
            # If many points don't agree, the turn may still be right, but how far he went is a guess
            self.good_way = bool(self.good and floor >= LEAST_FLOOR and not doubt and self.agree >= 0.6 * len(before))
        if not self.good:
            self._new_key(img)              # what happened since the last picture is not known
            self.speed = (0.0, 0.0)
            self.breaks += 1
            return False
        if not self.good_way:
            way = self.step[0] + self.speed[0]      # as before; whoever asks can use the wheels instead
        self._note_stuck(before, after, agree)
        self.speed = (way - self.step[0], turn - self.step[1])
        self.step = (way, turn)
        k = way * (math.sin(turn / 2) / (turn / 2) if abs(turn) > 1e-6 else 1.0)
        x, y, h = self.at
        self.x, self.y, self.h = x + k * math.sin(h + turn / 2), y + k * math.cos(h + turn / 2), h + turn
        if other is not None or abs(way) > 0.2 or abs(turn) > 0.14 or fine.sum() < 0.5 * len(self.key_pts) or len(self.key_pts) < 60:
            if self.good_way:
                self._measure(before, after, agree, way, turn)
            self._new_key(img)
        else:
            self.last, self.pts, self.key_pts = img, q[fine], before
        return True


def tiny(img):
    g = cv2.resize(img, (64, 48), interpolation=cv2.INTER_AREA)
    return (cv2.cvtColor(g, cv2.COLOR_BGR2GRAY) if g.ndim == 3 else g).astype(np.float32)


def shifted(a, b):
    """Whether most of the picture looks different, so that he himself may be moving. A person who walks by changes a part of it,
    and light all of it alike."""
    d = a - b
    d = np.abs(d - np.median(d))
    parts = d.reshape(6, 8, 8, 8).mean((1, 3))
    return bool((parts > 4.0).sum() >= 0.5 * parts.size)


class Eyes(object):
    """Watches one camera while he moves, for the map. back: it looks backward."""

    def __init__(self, frame, moving, back=False):
        self.back = back
        self.frame, self.moving = frame, moving     # () -> (number, picture) or None; whether he may be moving
        self.m = Moves(lambda: simulator.mount(back)) if cv2 is not None else None
        self._lock = threading.Lock()   # only for a moment: whoever steers him waits for it
        self._work = threading.Lock()   # a picture is being worked on. On a busy TX1 that takes a second
        self._begun = None              # since when
        self._is = (0.0, 0.0, 0.0), False, 0    # what m said after the last whole picture: where he is, whether it is good, the breaks
        self._places = []
        self._stop = threading.Event()
        self._taken, self._at, self._way = (0.0, 0.0, 0.0), 0.0, True
        self._new, self._breaks = False, 0      # whether a picture was measured since the last take(), and the breaks until then
        self._shot = None       # the newest picture, and where it was taken
        self._plain = None      # the same and when it was taken, whether or not it told how he moved
        self.taken_at = 0.0     # when the picture was taken that the last take() went up to. places() are from there
        self._done = 0.0        # when the last picture that told something had been worked on. _at is when it was taken
        self._seen = None, 0.0  # the number of the last picture that was looked at, and when it was new
        self.busy_ms = 0.0
        self.level = level.Level()      # measures how far down this camera points, as long as somebody wants to know
        self.measure_level = True

    def start(self):
        if self.m is not None:
            t = threading.Thread(target=self._run, name="eyes")
            t.daemon = True
            t.start()

    def stop(self):
        self._stop.set()

    def _run(self):
        seen, last, until = None, 0.0, 0.0
        looked, small = 0.0, None
        while not self._stop.wait(0.02):
            try:
                now = time.monotonic()
                if self.moving():
                    until = now + 1.0
                elif now >= until and now - looked > 0.25:
                    # Somebody may push him, or the wheels don't say what they do: does the whole picture change?
                    f, looked = self.frame(), now
                    was, small = small, tiny(f[1]) if f else None
                    if was is not None and small is not None and shifted(was, small):
                        until = now + 1.0
                got = self.frame() if now < until else None
                if got is None:
                    if self.m.key is not None:
                        self._lost()
                    self._stop.wait(0.03)
                    continue
                if got[0] == seen:
                    continue
                seen, self._seen = got[0], (got[0], now)
                self.see(got[1], now - last > GAP_S, getattr(got, "at", None))
                last = now
                self._stop.wait(min(0.1, self.busy_ms / 1000.0))        # at most half of a core
                self.busy_ms += 0.1 * ((time.monotonic() - now) * 1000 - self.busy_ms)
            except Exception as e:
                print("[eyes] %s" % e)
                self._lost()
                self._stop.wait(5)

    def _lost(self):
        with self._work:
            self.m.lost()
            self._tell()

    def _tell(self, more=lambda: None):
        """What came of a picture, all at once."""
        with self._lock:
            self._is = (self.m.x, self.m.y, self.m.h), self.m.good, self.m.breaks
            self._places, self.m.places = (self._places + self.m.places)[-40:], []
            more()

    def _fresh(self):
        """Whether what he saw last still tells where he is. The time that he has been at the next picture doesn't count against it."""
        now = time.monotonic()
        begun = self._begun
        return (begun if begun is not None and now - begun < BUSY_S else now) - self._done <= GAP_S

    def places(self):
        """[(right, forward, up, error)] measured since the last call, from where he stood at the last take()."""
        if self.m is None:
            return []
        with self._lock:
            got, self._places = self._places, []
            x0, y0, h0 = self._taken
            out = []
            for (x, y, h), spots in got:
                c, s = math.cos(h - h0), math.sin(h - h0)
                dx, dy = x - x0, y - y0
                r0, f0 = dx * math.cos(h0) - dy * math.sin(h0), dx * math.sin(h0) + dy * math.cos(h0)
                side = -1 if self.back else 1       # to the camera's right and ahead of it is to his left and behind him
                out += [(side * (r0 + r * c + f * s), side * (f0 - r * s + f * c), up, err) for r, f, up, err in spots]
            return out

    def see(self, img, afresh=False, at=None):
        """at: when it was taken, if that is known. It counts for that moment, however long the work on it takes."""
        with self._work:
            begun = self._begun = time.monotonic()
            when = begun if at is None else at
            try:
                if afresh:
                    self.m.lost()
                    self.level.key = None
                color = img
                if img.ndim == 3:
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                if self.measure_level:
                    self.level.feed(img, simulator.mount(self.back)["fov"], self.m.stuck)
                fed = self.m.feed(img)

                def more():
                    self._shot, self._plain = None, (color, when)
                    if fed:
                        self._at, self._done, self._way, self._new = when, time.monotonic(), self.m.good_way, True
                        if self._way:
                            self._shot = color, self._is[0], self._done
                self._tell(more)
            finally:
                self._begun = None

    def shot(self):
        """(picture, where it was taken: right, forward and turn of him since the last take(), parts of it that show himself), or None."""
        with self._lock:
            if self._shot is None or time.monotonic() - self._shot[2] > GAP_S:
                return None
            img, (x, y, h), _ = self._shot
            x0, y0, h0 = self._taken
            dx, dy, side = x - x0, y - y0, -1 if self.back else 1
            return img, (side * (dx * math.cos(h0) - dy * math.sin(h0)), side * (dx * math.sin(h0) + dy * math.cos(h0)), h - h0), self.m.stuck

    def stale(self, number):
        """Whether that picture is one from a while ago: its camera has stopped for a moment, and he may have moved since."""
        seen, when = self._seen
        return number == seen and time.monotonic() - when > STALE_S

    def newest(self):
        """(picture, when, parts of it that show himself) of the newest one that was looked at, or None. For who knows his moves otherwise."""
        with self._lock:
            return self._plain + (self.m.stuck,) if self._plain and time.monotonic() - self._plain[1] < GAP_S + BUSY_S else None

    def waiting(self):
        """Nothing new since the last take(), but the next picture will tell what happened since then."""
        with self._lock:
            return self.m is not None and self._is[1] and not self._new and self._is[2] == self._breaks and self._fresh()

    def count(self):
        """As scans.Rider.count()."""
        if self.m is None:
            return None
        with self._lock:
            side = -1 if self.back else 1
            (x, y, h), good, breaks = self._is
            return (self._at, (side * x, side * y, h), self._way, breaks) if good and self._fresh() else None

    def take(self):
        """(right, forward, turn, whether forward was seen) since the last call, from his place then. None while it is not known."""
        if self.m is None:
            return None
        with self._lock:
            x, y, h = self._taken
            self._taken, good, breaks = self._is
            self.taken_at = self._at
            whole, self._breaks, self._new = breaks == self._breaks, breaks, False
            if not whole or not good or not self._fresh():
                return None                     # a part of it was not seen, so the rest doesn't tell where he is
            dx, dy = self._taken[0] - x, self._taken[1] - y
            side = -1 if self.back else 1
            return side * (dx * math.cos(h) - dy * math.sin(h)), side * (dx * math.sin(h) + dy * math.cos(h)), self._taken[2] - h, self._way
