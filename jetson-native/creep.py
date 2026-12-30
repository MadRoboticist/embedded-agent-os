"""How slowly he can turn, at speed setting 0:
    ultra creep   the least stick that gets him moving
    creep         the most at which the pictures are still clear
He uses creep for whatever he is told without a speed or stick, and to drive somewhere by himself: gears(). Found by trying (find()): the stick is pushed a little, and if the picture hasn't changed after two seconds, a little more, without ever
letting go in between: at a stop his brake would close, and it takes time to open. Once he moves
it goes on growing. Then he lets go, and the last picture from the turn is compared with one of the same view from standing: how far it is
smeared at that speed tells how long the camera exposes, and so how fast he may turn. Straight on may need another stick than a turn, so he
also finds the least that moves him forward and back, a few centimetres each; creep is as far above it as for a turn. around.py takes its photos in ultra creep, without
stopping, so his brake doesn't close between them. Test: test_creep.py. Python 3.6
"""
import json
import math
import os
import time

import simulator
import stitch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

PATH = os.path.join(simulator.ROOT, "creep.json")
HAND = os.path.join(simulator.ROOT, "creep_hand.json")          # what a person set in its place
KINDS = ("turn", "forward", "backward")
STEP, FINE = 0.02, 0.01         # of the stick, and until he moves
WAIT_S = 2.0                    # the picture must change in that time, else the stick is pushed further
MOVED = 0.4                     # degrees in that time are a move
LEVEL_S = 1.2                   # at each push after he moves
TOP = 20.0                      # degrees a second: faster is no creeping
SMEAR = 3.0                     # pixels of a picture 640 wide: his landmarks are still found
MOST = 720.0                    # degrees in all
LOOP_S = 0.05
WIDE, CELL = 320, 40
CREEP, ULTRA = 0.35, 0.25       # of the stick, unless he found or a person set something else
FAR_M = 0.6                     # forward or back, while he finds out


def _gray(img, wide=None):
    if wide and img.shape[1] != wide:
        img = cv2.resize(img, (wide, int(round(img.shape[0] * float(wide) / img.shape[1]))), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


class Drift(object):
    """How far he turned by the pictures alone, whatever the wheels are told. Quick, so it can run in the loop that steers."""

    def __init__(self, fov=None, clock=time.monotonic):
        self.fov, self._clock = fov, clock
        self.total, self.blind = 0.0, True      # degrees to the right; whether there is too little to see
        self._number = self._last = self._pts = self._key = None
        self._base, self._since, self._odd = 0.0, 0.0, 0
        self._log = []                          # (when, total)

    def _begin(self, g):
        self._last, self._base, self._since = g, self.total, self._clock()
        got, (h, w) = [], [n // CELL for n in g.shape]
        for y in range(h):                      # a few from every part: else his own arms, which never move in it, could get most of them
            for x in range(w):
                p = cv2.goodFeaturesToTrack(g[y * CELL:(y + 1) * CELL, x * CELL:(x + 1) * CELL], 3, 0.05, 6)
                if p is not None and g[y * CELL:(y + 1) * CELL, x * CELL:(x + 1) * CELL].std() > 4:
                    got.append(p + np.array([x * CELL, y * CELL], np.float32))
        self._pts = self._key = np.concatenate(got).astype(np.float32) if got else np.zeros((0, 1, 2), np.float32)

    def feed(self, shot):
        """shot: (number, picture) or None. True if it was a new one."""
        if not shot or shot[0] == self._number or shot[1] is None:
            return False
        self._number, g = shot[0], _gray(shot[1], WIDE)
        if self._last is None or self._last.shape != g.shape:
            self._begin(g)
        elif len(self._pts) < 25:
            self.blind = True
            self._begin(g)
        else:
            # Always from the same first picture: from one to the next a very slow turn would be lost in the noise
            q, ok, _ = cv2.calcOpticalFlowPyrLK(self._last, g, self._key, self._pts.copy(), winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
            ok = ok.ravel() > 0
            q, k = q[ok], self._key[ok]
            f = WIDE / 2.0 / math.tan(math.radians(self.fov or simulator.size("fov")) / 2)
            d = np.degrees(np.arctan((k[:, 0, 0] - WIDE / 2.0) / f) - np.arctan((q[:, 0, 0] - WIDE / 2.0) / f)) if len(q) else np.zeros(0)
            px = np.abs(k[:, 0, 0] - q[:, 0, 0]) if len(q) else np.zeros(0)
            moving = px > 0.6
            self.blind, stale = len(q) < 25, self._clock() - self._since > 2.5
            # Most of the picture must move, and all of that alike: his own arms stay, and a person who walks by is only a part of its width
            if not self.blind and moving.mean() > 0.35:
                m = float(np.median(d[moving]))
                with_it = moving & (np.abs(d - m) < 0.25 * abs(m) + 0.3)
                col = np.clip(k[:, 0, 0] // CELL, 0, WIDE // CELL - 1).astype(int)
                wide = [with_it[col == c].mean() > 0.3 for c in range(WIDE // CELL) if (col == c).sum() > 2]
                if with_it.sum() > 0.6 * moving.sum() and np.mean(wide) > 0.6:
                    self.total, self._odd, stale = self._base + m, 0, False
                else:                           # the first picture shows something else than this one: begin again from here
                    self._odd, stale = self._odd + 1, True
                    self.blind = self._odd > 5
            self._pts, self._key = q, k
            if len(q) < 60 or abs(self.total - self._base) > 8.0 or stale:
                self._begin(g)
        now = self._clock()
        self._log = [r for r in self._log if now - r[0] < 6.0] + [(now, self.total)]
        return True

    def ready(self):
        return self._last is not None

    def plain(self):
        """Whether the picture has next to no details."""
        return self._pts is None or len(self._pts) < 25

    def over(self, seconds):
        """(degrees, seconds) of about the last so many seconds."""
        if not self._log:
            return 0.0, 0.0
        now, end = self._log[-1]
        then, was = next((r for r in self._log if now - r[0] <= seconds + 0.05), self._log[-1])
        return end - was, now - then

    def rate(self, seconds=1.0):
        d, s = self.over(seconds)
        return d / s if s > 0.2 else 0.0


class Senses(Drift):
    """The same by all that he has: the motion sensor, which nothing in view can fool, else the laser scanner while it follows him, else the first of his cameras that can tell. One that has no
    picture for a moment doesn't leave him blind that way, and what the cameras show is never mixed up. All of them count all the time: who
    takes over goes on from where the other one left off."""

    FRESH_S = 0.5

    def __init__(self, looks, rider=None, clock=time.monotonic, felt=None):
        """looks: [(name, frame(), mount)], see awareness.py. rider: scans.Rider, felt: gyro.Gyro"""
        Drift.__init__(self, clock=clock)
        self.eyes = [[name, frame, Drift(mount["fov"], clock), 0.0, clock(), 0] for name, frame, mount in looks]       # total when he was last sure, when it had a new picture, how many
        self.riders = [[name, r, None, None] for name, r in (("gyro", felt), ("laser", rider)) if r is not None]        # total when he was last sure, and how often it had lost him
        self.by, self._sure = "", clock()
        self._test, self.fooled = None, -99.0          # the laser scanner against the cameras; since when it isn't believed

    def feed(self, shot=None):
        now, told, new = self._clock(), None, False
        for e in self.eyes:
            if e[0] != (self.by or self.eyes[0][0]) and now - e[4] < 0.3:
                continue                        # who doesn't tell now only keeps up, that is less work
            if e[2].feed(e[1]()):
                e[4], e[5], new = now, e[5] + 1, True
        fresh = [e for e in self.eyes if e[5] and not e[2].blind and now - e[4] < self.FRESH_S]
        fresh.sort(key=lambda e: e[0] != self.by)       # who has told so far goes on, else the first one
        now_at = [(r, math.degrees(r[1].total), r[1].breaks) if r[1].live() else None for r in self.riders]
        if fresh and now_at and now_at[-1] and now_at[-1][0][0] == "laser" and not any(x for x in now_at[:-1]):
            now_at[-1] = self._believed(now_at[-1], fresh[0], now)
        ride = next((x for x in now_at if x), None)
        if ride:
            r, total, breaks = ride
            if r[2] is not None and (breaks == r[3] or r[0] == "laser"):     # that one tells by itself what it missed in a moment
                told = total - r[2]
            else:                               # it has just begun, or lost him in between: what happened then the cameras may know
                told = fresh[0][2].total - fresh[0][3] if fresh else 0.0
            self.by, new = r[0], True
        elif fresh:
            told, self.by = fresh[0][2].total - fresh[0][3], fresh[0][0]
        if told is not None and (ride or now == fresh[0][4]):
            self.total += told
            self._sure = now
            for r, x in zip(self.riders, now_at):
                r[2:] = x[1:] if x else (None, None)
            for e in self.eyes:
                e[3] = e[2].total
        self.blind = told is None and now - self._sure > self.FRESH_S
        if new:
            self._log = [r for r in self._log if now - r[0] < 6.0] + [(now, self.total)]
        return new

    def _believed(self, ride, eye, now):
        """Without a motion sensor: the scanner may follow the floor, which goes along with him. If a camera saw him turn much farther, the camera is right."""
        at = ride[1], eye[2].total, eye[0]
        if self._test is None or self._test[2] != eye[0]:
            self._test = at
        saw, says = at[1] - self._test[1], at[0] - self._test[0]
        if abs(saw) > 20.0:
            self._test = at
            if says / saw < 0.8:
                if now - self.fooled > 30.0:
                    print("[creep] the laser scanner saw a turn of %.0f degrees, the camera %.0f: he goes by the camera" % (says, saw))
                self.fooled = now
        return None if now - self.fooled < 30.0 else ride

    def silent(self):
        """For how many seconds no camera has given a new picture."""
        return self._clock() - max([e[4] for e in self.eyes] or [-1e9])

    def plain(self):
        return all(e[2].plain() for e in self.eyes) and self.by not in ("laser", "gyro")

    def ready(self):
        return bool(self.by) or any(e[5] for e in self.eyes)

    def words(self):
        """What became of the cameras, for the log."""
        return ", ".join("%s: %d pictures, the last %.1f s ago, %s details%s" % (e[0], e[5], self._clock() - e[4], len(e[2]._pts) if e[2]._pts is not None else "no", ", can't tell" if e[2].blind else "") for e in self.eyes)


class Approach(object):
    """Whether he moves forward or back: what he sees grows or shrinks, everywhere in the picture."""

    def __init__(self):
        self.way, self._number, self._drift = 0, None, Drift(fov=60)        # 1 forward, -1 back, since begin()

    def begin(self):
        self.way, self._drift._last = 0, None

    def feed(self, shot):
        if not shot or shot[0] == self._number or shot[1] is None:
            return
        d, self._number, g = self._drift, shot[0], _gray(shot[1], WIDE)
        if d._last is None or d._last.shape != g.shape:
            d._begin(g)
            return
        if len(d._pts) < 25:
            return
        q, ok, _ = cv2.calcOpticalFlowPyrLK(d._last, g, d._key, d._pts.copy(), winSize=(21, 21), maxLevel=2, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
        ok = ok.ravel() > 0
        d._pts, d._key = q[ok], d._key[ok]
        if len(d._pts) < 25:
            return
        go, at = (d._pts - d._key)[:, 0], d._key[:, 0] - np.array([WIDE / 2.0, g.shape[0] / 2.0], np.float32)
        moved = np.hypot(go[:, 0], go[:, 1]) > 0.6
        out = (go * at).sum(1) > 0
        if moved.mean() > 0.3 and moved[at[:, 0] < 0].mean() > 0.15 and moved[at[:, 0] > 0].mean() > 0.15:
            share = float(out[moved].mean())
            self.way = 1 if share > 0.8 else -1 if share < 0.2 else 0


def _fine(g):
    """How much fine detail there is sideways, compared with up and down. A turn smears only the first."""
    g = cv2.GaussianBlur(g.astype(np.float32), (3, 3), 0)

    def e(d, side):
        return float(np.mean(np.square(g[:, d:] - g[:, :-d] if side else g[d:] - g[:-d]))) + 1e-3
    return (e(1, 1) / e(6, 1)) / (e(1, 0) / e(6, 0))


def smear(moving, still):
    """By how many pixels (of 640) the first picture is smeared, 1 = not at all, or None if they don't show the same. still is smeared
    more and more until it looks like the other one."""
    a, b = _gray(moving, 640), _gray(still, 640)
    (p, x), (q, y) = stitch.details(b), stitch.details(a)
    n = stitch.same(x, y)
    d, x = q[n[:, 1]] - p[n[:, 0]], p[n[:, 0], 0]
    if len(d) < 20 or np.ptp(np.percentile(x, (10, 90))) < 0.25 * b.shape[1]:
        return None                             # only a part of himself is in both
    if len(d) and (np.abs(d).max(1) > 4).mean() > 0.3:
        d = d[np.abs(d).max(1) > 4]             # the rest is a part of himself
    if len(d) < 20:
        return None
    dx, dy = [int(round(float(v))) for v in np.median(d, 0)]
    if (np.abs(d - np.median(d, 0)).max(1) < 20).mean() < 0.6 or abs(dx) > 400 or abs(dy) > 60:
        return None
    h, w = a.shape
    a = a[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
    b = b[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
    # Part by part: his own arms are not smeared, and a person may have moved
    rows, cols = a.shape[0] // 3, max(1, a.shape[1] // 160)
    got, asked, like = [], 0, [cv2.blur(g, (17, 5)) for g in (a, b)]
    for i in range(3):
        for k in range(cols):
            part = np.s_[i * rows:(i + 1) * rows, k * (a.shape[1] // cols):(k + 1) * (a.shape[1] // cols)]
            if a[part].std() > 6 and b[part].std() > 6:
                asked += 1
                if np.corrcoef(like[0][part].ravel(), like[1][part].ravel())[0, 1] > 0.7:
                    got.append(_smear(a[part], b[part]))
    return float(np.median(got)) if len(got) >= max(3, 0.5 * asked) else None       # else hardly more than himself is in both


def _smear(a, b):
    want, last = _fine(a), None
    for s in (1, 2, 3, 4, 5, 6, 8, 10, 13, 16):
        now = _fine(cv2.blur(b, (s, 1)))
        if last is not None and now > last[1] + 0.02:           # beyond that it can't be told
            return float(last[0])
        if now <= want:
            return 1.0 if last is None else last[0] + (s - last[0]) * (last[1] - want) / max(1e-6, last[1] - now)
        last = s, now
    return 16.0


def _read(path):
    try:
        with open(path) as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, IOError, ValueError):
        return {}


def found():
    """What he found out: {"ultra": {"stick", "rate"}, "creep": {"stick", "rate"}, "clear", "exposure", "why", "when", "forward", "backward"}, or None."""
    got = _read(PATH)
    try:
        ok = all(0 < float(got[k]["stick"]) <= 1 and 0 < float(got[k]["rate"]) < 90 for k in ("ultra", "creep"))
    except (KeyError, TypeError, ValueError):
        ok = False
    return got if ok else None


def by_hand():
    """What a person set: {"turn": {"ultra": 0.2, "creep": 0.4}, "forward": .., "backward": ..}, only what was set. It counts more than what he finds."""
    got, out = _read(HAND), {}
    for kind in KINDS:
        row = got.get(kind) if isinstance(got.get(kind), dict) else {}
        out[kind] = dict((w, float(row[w])) for w in ("ultra", "creep") if isinstance(row.get(w), (int, float)) and 0 < row[w] <= 1)
    return out


def set_by_hand(kind, which, percent):
    """kind: "turn", "forward", "backward", or None for all. which: "ultra" or "creep". percent of the stick at speed setting 0, None: use what
    he finds again. Returns what is wrong, or None."""
    if kind not in KINDS + (None,) or which not in ("ultra", "creep"):
        return "That is no creep speed."
    if percent is not None:
        try:
            percent = float(percent)
        except (TypeError, ValueError):
            percent = 0.0
        if not 1 <= percent <= 100:
            return "The stick goes from 1 to 100%."
    hand = by_hand()
    for k in (kind,) if kind else KINDS:
        hand[k].pop(which, None)
        if percent is not None:
            hand[k][which] = round(percent / 100.0, 3)
        row = hand[k]
        if len(row) == 2 and row["ultra"] > row["creep"]:
            return "Ultra creep can't be faster than creep. Set %s first." % ("creep" if which == "ultra" else "ultra creep")
    _save(hand, HAND)
    return None


def forget_hand():
    _save({}, HAND)


def _rate(stick, got):
    """Degrees a second in a turn with so much stick, as far as he knows."""
    levels = [l for l in (got or {}).get("levels") or [] if len(l) == 2]
    if not levels and got:
        levels = [[got[k]["stick"], got[k]["rate"]] for k in ("ultra", "creep")]
    if not levels:
        return stick * simulator.pace(0) * simulator.size("turn")
    if stick <= levels[0][0]:
        return max(0.1, levels[0][1] * stick / levels[0][0])
    if stick >= levels[-1][0]:
        return min(89.0, levels[-1][1] * stick / levels[-1][0])
    return float(np.interp(stick, [l[0] for l in levels], [l[1] for l in levels]))


def table():
    """{"turn": {"ultra": stick, "creep": stick}, "forward": .., "backward": ..}, what he uses now: set by hand, else found, else the usual."""
    got, hand, out = found(), by_hand(), {}
    turn = {"ultra": got["ultra"]["stick"], "creep": got["creep"]["stick"]} if got else {"ultra": ULTRA, "creep": CREEP}
    for kind in KINDS:
        row = dict(turn)
        if got and kind != "turn" and got.get(kind):
            row = {"ultra": got[kind], "creep": min(1.0, got[kind] + turn["creep"] - turn["ultra"])}
        row.update(hand[kind])
        if row["ultra"] > row["creep"]:         # one of them was set beyond the other, which wasn't
            row = dict.fromkeys(row, hand[kind].get("creep", row["ultra"]))
        out[kind] = row
    return out


def known():
    """As found(), with what was set by hand in its place, and the usual where nothing was found. "set": not measured, so the rate is only about that."""
    got, hand = found(), by_hand()["turn"]
    if got and not hand:
        return got
    row, out = table()["turn"], dict(got or {})
    for w in ("ultra", "creep"):
        out[w] = {"stick": row[w], "rate": round(_rate(row[w], got), 2)}
    if not got or "creep" in hand:
        out.update(clear=True, set=True)        # the person knows best
    return out


def gears(ultra=False):
    """How far to push the stick at speed setting 0 to creep: {"turn", "forward", "backward", "least": the same for ultra creep, "rate": degrees a second
    in a turn}. ultra: ultra creep in place of creep."""
    rows = table()
    least = dict((k, rows[k]["ultra"]) for k in KINDS)
    out = dict((k, rows[k]["ultra" if ultra else "creep"]) for k in KINDS)
    return dict(out, least=least, rate=_rate(out["turn"], found()))


def _save(got, path=PATH):
    with open(path + ".tmp", "w") as f:
        json.dump(got, f)
    os.replace(path + ".tmp", path)


def words(got):
    out = "" if found() else "He hasn't measured his creep speeds yet, so these are the usual ones. "
    out += "Ultra creep: %d%% stick, %.1f\u00b0 a second. Creep: %d%% stick, %.1f\u00b0 a second. Once around for his map takes about %d seconds, in ultra creep." % (
        round(100 * got["ultra"]["stick"]), got["ultra"]["rate"], round(100 * got["creep"]["stick"]), got["creep"]["rate"], round(360 / got["ultra"]["rate"]))
    rows, hand = table(), by_hand()
    if got.get("forward") and got.get("backward") or hand["forward"] or hand["backward"]:
        out += " Straight on: %d%% to %d%% stick forward, %d%% to %d%% back." % tuple(round(100 * rows[k][w]) for k in ("forward", "backward") for w in ("ultra", "creep"))
    elif got.get("straight"):
        out += " Straight on he uses the same: %s" % got["straight"]
    if any(hand.values()):
        out += " Set by hand: %s." % ", ".join("%s for %s" % (" and ".join(w for w in (("ultra", "creep")) if w in hand[k]).replace("ultra", "ultra creep"), {"turn": "turns"}.get(k, k)) for k in KINDS if hand[k])
    return out + ("" if got["clear"] else " Even that smears the pictures: it is too dim here to take photos while he turns.")


class Ended(Exception):
    """Somebody stopped him, or he can't go on. With what to say, if anything."""


class Refused(Exception):
    """He can't try it straight on. Why."""


def _straight(sign, name, turn, straight, frame, say, clock):
    """The least stick that moves him forward or back."""
    see = Approach()

    def hold(stick, seconds, until=lambda: False):
        end = clock() + seconds
        while clock() < end:
            why = straight(sign * stick)
            if why is not None:
                raise Refused(why) if why else Ended("")
            see.feed(frame())
            if until():
                return True
            time.sleep(LOOP_S)
        return False
    hold(0.0, 1.0)
    stick = FINE
    while stick <= min(1.0, 2 * turn + 0.2):
        say("Looking for his slowest way %s: stick at %d%%." % (name, round(100 * stick)))
        see.begin()
        if hold(stick, WAIT_S, lambda: see.way == sign):
            see.begin()
            if hold(stick, WAIT_S, lambda: see.way == sign):    # not just a jerk
                hold(0.0, 1.0)
                return stick
        stick = round(stick + FINE, 3)
    raise Refused("he could not see himself move %s." % name)


def find(steer, frame, say=lambda text: None, may=lambda: None, feel=lambda rate: None, clock=time.monotonic, straight=None, note=lambda text: None, drift=None):
    """Find both speeds, turning to the right. steer(stick) -> False when he was stopped; it must be called all the time. frame() -> (number, picture)
    or None. straight(forward) steers him forward (or back, below 0), and returns why he can't go on, or None: without it only the turn is tried. may() -> why he can't turn on, or None. feel(degrees a second) is told how fast he turns. note(text) is for
    the log. Returns known(), or raises Ended."""
    drift = drift or Drift(clock=clock)

    def hold(stick, seconds, until=lambda: False):
        end, looked = clock() + seconds, 0.0
        while clock() < end:
            if not steer(stick):
                raise Ended("")
            drift.feed(frame())
            feel(drift.rate())
            if clock() - looked > 0.5:
                looked, why = clock(), may() if stick else None
                if why:
                    raise Ended(why)
            if abs(drift.total) > MOST:
                raise Ended("I stopped looking for my creep speeds after two turns.")
            if until():
                return True
            time.sleep(LOOP_S)
        return False
    hold(0.0, 1.0)
    if not drift.ready():
        raise Ended("I can't look for my creep speeds, because there is no camera picture.")
    if drift.blind and drift.plain():
        raise Ended("I can't look for my creep speeds here: there is too little to see for me to tell whether I move. More light would help.")

    # Up from nothing, until he moves and goes on moving
    stick, ultra = 0.0, None
    while ultra is None:
        stick = round(stick + FINE, 3)
        if stick > 1.0:
            raise Ended("I don't move at speed setting 0, not even with the stick all the way over.")
        say("Looking for his slowest turn: stick at %d%%." % round(100 * stick))
        begin = drift.total
        if hold(stick, WAIT_S, lambda: drift.total - begin > MOVED):
            begin = drift.total
            hold(stick, WAIT_S)
            if drift.total - begin > MOVED:             # not just a jerk
                ultra = stick, max(0.05, drift.rate(1.5))
    levels, stood = [ultra], 0

    # Faster, until it is no creeping any more
    while levels[-1][1] < TOP and stick + STEP <= 1.0 and abs(drift.total) < MOST - 180:
        stick = round(stick + STEP, 3)
        say("He turns. Looking for the fastest clear speed: stick at %d%%, %.1f\u00b0 a second." % (round(100 * stick), levels[-1][1]))
        begin, least = drift.total, max(0.15, 0.25 * ultra[1] * LEVEL_S)
        hold(stick, LEVEL_S)
        if drift.total - begin <= least and not hold(stick, WAIT_S, lambda: drift.total - begin > least):
            # He stopped. A little more may get him going again, but not on and on: that would end in a jump
            stood += 1
            note("looking for creep: he stopped turning at %d%% stick, after %s" % (round(100 * stick), ", ".join("%d%%: %.1f" % (round(100 * s), r) for s, r in levels[-4:])))
            if stood >= 5:
                raise Ended("I found ultra creep, %d%% stick, but then I stopped turning, and up to %d%% didn't get me going again. %s The wheelbase log may tell more: in Settings, Driving and arms, Wheelbase doesn't respond." % (
                    round(100 * ultra[0]), round(100 * stick), "There is also too little to see here for me to be sure." if drift.blind else "I didn't push any harder."))
            continue
        stood = 0
        levels.append((stick, max(levels[-1][1], drift.rate(0.6))))

    # How clear are the pictures? Let go, and look at the same again
    fov = math.radians(simulator.size("fov"))
    px = lambda rate: math.radians(rate) * 320.0 / math.tan(fov / 2)          # pixels a second
    creep, exposure, why = levels[-1], None, "top" if levels[-1][1] >= TOP else "stick"
    for _ in range(4):
        moving, rate = frame(), max(0.05, drift.rate(0.6))
        hold(0.0, 1.8)
        got = smear(moving[1], frame()[1]) if moving else None
        if got is None:
            raise Ended("I couldn't tell how clear my pictures are while I turn. Try again where there is more to see.")
        if got <= SMEAR + 0.5:
            break
        # A long smear can't be measured well, so not all of the way back at once
        exposure, why = (got - 1) / px(rate), "blur"
        slower = [l for l in levels if l[1] < creep[1] and px(l[1]) * exposure + 1 <= SMEAR]
        if creep is ultra or not slower:
            if creep is ultra:
                break
            creep = ultra
        else:
            creep = slower[-1]
        say("Too fast for clear pictures. He tries %d%% stick, %.1f\u00b0 a second." % (round(100 * creep[0]), creep[1]))
        hold(max(creep[0], ultra[0]), 3.0)
        creep = (creep[0], max(0.05, drift.rate(1.0))) if creep is not ultra else ultra
    if exposure is None and got > 1.2:
        exposure = (got - 1) / px(rate)
    out = {"ultra": {"stick": ultra[0], "rate": round(ultra[1], 2)}, "creep": {"stick": creep[0], "rate": round(creep[1], 2)}, "clear": got <= SMEAR + 0.5, "smear": round(got, 1),
           "exposure": round(exposure, 4) if exposure else None, "why": why, "levels": [[s, round(r, 2)] for s, r in levels], "when": time.time()}
    _save(out)              # the turn is worth keeping, whatever comes now
    if straight:
        try:
            for name, sign in (("forward", 1), ("backward", -1)):
                out[name] = _straight(sign, name, ultra[0], straight, frame, say, clock)
                _save(out)
        except Refused as e:
            out["straight"] = str(e)
    _save(out)
    print("[creep] %s" % json.dumps(out))
    return out
