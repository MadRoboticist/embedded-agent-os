#!/usr/bin/env python3
"""Keeps hold of one person: who he should follow, how far away they are, and how sure he is that it is still the same one.

Nothing in here moves him: follow.py drives after whom this one has found. See docs/follow-and-deliver.md.

The detector says "a person", new in every picture. Here each of them gets a track: a place on the floor, a speed, the colors of the
clothes (upper and lower half) and maybe a name. Each new picture is matched to the tracks by all of that together.
  - A name comes only from a known face, or from the person who said "follow me".
  - If two people could be the one, the answer is "not sure", never the likelier one. Then only the clothes or a face count, no longer
    the place, until they settle it, or he asks in the chat with photos.
  - Somebody who was away for longer than RETURN_S is not taken up again without a known face or a "yes".
Photos and clothes stay in memory only, and are gone when he stops following. No API is asked.

Track, Tracker   the matching, without any hardware
Follow           what is said about it: whom to follow, "is this you?", "I lost you". Runs in its own thread, only while he follows
Python 3.6 compatible, numpy and OpenCV. Test: test_people_track.py"""
import math
import re
import threading
import time

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

import rest
import simulator

FOOT = 0.3048
MOST = 6                    # people in one picture, the largest
RETURN_S = 8.0              # so long he may be out of sight and is taken up again by his clothes
GONE_S = 60.0               # then he gives up
RIVAL_S = 600.0             # so long he remembers the clothes of others, to know that somebody else may look the same
HERE_S = 1.0                # seen within: he is there
MISS, NEW = -3.0, -5.0      # what it costs that somebody isn't seen, and that somebody new is there
NEED = 2.5                  # so much better than any other explanation it must be
ALIKE = 0.28                # clothes that differ less may be the same ones
SPREAD = 0.13               # how much the same clothes differ from picture to picture
WALK_M = 2.2                # metres a second
EVERY_S = 0.2
ASK_S = 90.0                # so long he waits for an answer
CLOSEST, FARTHEST = 4 * FOOT, 12 * FOOT          # that he can be told to keep, from his front
STEP = 2 * FOOT             # "closer"


# ------------------------------------------------------------- clothes

def _hist(part):
    """What colors a piece of a picture has: 12 hues, dark and light, and 6 grays. Neighbors share, so that a little more light changes little."""
    hsv = cv2.cvtColor(part, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(np.float32)
    h, s, v = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    colored = np.clip((s * v / 255.0 - 20.0) / 40.0, 0, 1)             # in between it counts as some of both
    light = np.clip((v - 70.0) / 80.0, 0, 1)
    hues = [np.bincount((h / 15.0).astype(int) % 12, w, 12) for w in (colored * (1 - light), colored * light)]
    gray = np.bincount(np.minimum(v / 43.0, 5).astype(int), 1 - colored, 6)
    hues = [0.5 * a + 0.25 * np.roll(a, 1) + 0.25 * np.roll(a, -1) for a in hues]
    pad = np.concatenate([gray[:1], gray, gray[-1:]])
    out = np.concatenate(hues + [0.5 * gray + 0.25 * pad[:-2] + 0.25 * pad[2:]])
    return out / max(1e-6, out.sum())


def differ(a, b):
    """0: the same clothes, 1: nothing in common, None: nothing to compare. a, b: (upper, lower), each may be None."""
    got = [math.sqrt(max(0.0, 1.0 - float(np.sqrt(p * q).sum()))) for p, q in zip(a, b) if p is not None and q is not None]
    return math.sqrt(sum(d * d for d in got) / len(got)) if got else None


# ------------------------------------------------------------- one person in one picture

class Look(object):
    """at: (right, forward) of him in metres. err: how wrong the distance may be. how: what measured it. crowded: somebody else covers a part."""

    def __init__(self, box, at, err=0.1, how="", clothes=(None, None), crowded=False, who=None, name="", pic=None):
        self.box, self.at, self.err, self.how, self.clothes, self.crowded = box, at, err, how, clothes, crowded
        self.who, self.name, self.pic, self.spot = who, name, pic, at     # spot: at, on the floor


def _near(p, wide):
    """The place of what is nearest among points (right, forward), if there is enough of it: behind a person is a wall."""
    r = np.hypot(p[:, 0], p[:, 1])
    first = np.percentile(r, 30)
    p = p[np.abs(r - first) < wide]
    return np.median(p, 0) if len(p) >= 4 else None


def place(box, lens, size, deep=None, beams=None):
    """(right, forward), how wrong it may be, and what said so: the depth camera, the laser scanner, or only how the person stands in the picture.
    deep, beams: n x 3 (right, forward, up) of him."""
    (x, y, w, h), high = box, size[1]
    mid = lens.rays(np.array([[x + w / 2.0, y + h / 2.0]]))[0]
    if deep is not None and len(deep):
        q, ok = lens.pixels(deep)[:2]
        q = np.asarray(q)
        ok = np.asarray(ok) & (np.abs(q[:, 0] - x - w / 2.0) < 0.22 * w) & (q[:, 1] > y + 0.08 * h) & (q[:, 1] < y + 0.7 * h) & (deep[:, 2] > 0.3)
        if ok.sum() >= 6:
            at = _near(deep[ok][:, :2], 0.35)
            if at is not None:
                return (float(at[0]), float(at[1])), 0.06 + 0.02 * float(at.dot(at)), "depth camera"
    way = mid[:2] / max(1e-6, math.hypot(mid[0], mid[1]))
    eye = np.array((lens.side, lens.ahead))
    top, foot = lens.rays(np.array([[x + w / 2.0, float(y)], [x + w / 2.0, float(y + h)]]))
    if y + h < 0.96 * high and foot[2] < -0.03:
        far = lens.high / -foot[2] * math.hypot(foot[0], foot[1])
        err = 0.1 + 0.12 * far
    elif y > 0.04 * high and top[2] > 0.05 and lens.high < 1.4:
        far = (1.7 - lens.high) / top[2] * math.hypot(top[0], top[1])
        err = 0.2 + 0.2 * far
    else:
        far = 0.5 * lens.f / max(1.0, w)
        err = 0.2 + 0.4 * far
    far = min(8.0, max(0.4, far))
    if beams is not None and len(beams):
        rel = np.asarray(beams)[:, :2] - eye
        r = np.hypot(rel[:, 0], rel[:, 1])
        ok = (rel.dot(way) > 0) & (np.abs(rel[:, 0] * way[1] - rel[:, 1] * way[0]) < 0.3) & (np.abs(r - far) < 0.35 * far + 0.2)
        if ok.sum() >= 3:
            at = eye + way * float(np.percentile(r[ok], 30))
            return (float(at[0]), float(at[1])), 0.12, "laser scanner"
    at = eye + way * far
    return (float(at[0]), float(at[1])), err, "picture"


def _clothes(img, box, at, lens):
    """The colors of the chest and of the legs. Where they are in the picture is worked out from the distance: the camera sits low, so of
    somebody near it sees neither the head nor the feet."""
    x, y, w, h = box
    high, wide = img.shape[:2]
    rows = np.asarray(lens.pixels(np.array([[at[0], at[1], z] for z in (1.4, 0.95, 0.8, 0.35)]))[0])[:, 1]
    x0, x1 = int(max(0, x + 0.28 * w)), int(min(wide, x + 0.72 * w))
    out = []
    for a, b in ((rows[0], rows[1]), (rows[2], rows[3])):
        a, b = int(max(0, a, y + 0.12 * h)), int(min(high, b, y + h))
        out.append(_hist(img[a:b:2, x0:x1:2]) if b - a >= 10 and x1 - x0 >= 6 else None)
    return tuple(out)


def _share(a, b):
    """How much of box a is under box b."""
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    return max(0.0, w) * max(0.0, h) / max(1.0, float(a[2] * a[3]))


def looks(img, found, lens, deep=None, beams=None, faces=()):
    """What the detector found in a picture, as Looks. found: [{"label", "conf", "box" in percent}]. faces: [(who, name, box)] in the same picture."""
    high, wide = img.shape[:2]
    boxes = [[b["box"][0] * wide / 100.0, b["box"][1] * high / 100.0, b["box"][2] * wide / 100.0, b["box"][3] * high / 100.0]
             for b in found if b.get("label") == "person" and b.get("conf", 1) >= 0.45 and b.get("box")]
    boxes = sorted((b for b in boxes if b[2] >= 0.03 * wide and b[3] >= 0.15 * high), key=lambda b: -b[2] * b[3])
    kept = []
    for b in boxes:                             # one person twice: a box that is all inside another and of about its height
        if not any(_share(b, o) > 0.85 and b[3] > 0.6 * o[3] and abs(b[0] + b[2] / 2 - o[0] - o[2] / 2) < 0.2 * o[2] for o in kept):
            kept.append(b)
    out = []
    for b in kept[:MOST]:
        at, err, how = place(b, lens, (wide, high), deep, beams)
        crowded = any(o is not b and _share(b, o) > 0.12 for o in kept)
        x, y, w, h = [int(v) for v in b]
        m = int(0.08 * w)
        part = img[max(0, y):y + h, max(0, x - m):x + w + m]
        k = 220.0 / max(1, max(part.shape[:2]))
        pic = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else part.copy()
        out.append(Look(b, at, err, how, _clothes(img, b, at, lens), crowded, pic=pic))
    for who, name, f in faces:
        cx, cy = f[0] + f[2] / 2.0, f[1] + f[3] / 2.0
        on = [l for l in out if l.box[0] < cx < l.box[0] + l.box[2] and l.box[1] - 0.05 * high < cy < l.box[1] + 0.45 * l.box[3]]
        if len(on) == 1 and on[0].who is None and not on[0].crowded:
            on[0].who, on[0].name = who, name
    return out


# ------------------------------------------------------------- the same person over time

class Track(object):
    count = 0

    def __init__(self, look, at, now):
        Track.count += 1
        self.id, self.first, self.last, self.looks = Track.count, now, now, 1
        self.at, self.v, self.err, self.how, self.box = at, (0.0, 0.0), look.err, look.how, look.box
        self.clothes = look.clothes if not look.crowded else (None, None)
        self.who, self.name, self.pic, self.look = look.who, look.name, look.pic, look
        self.mixed, self.clear, self.margin, self.doubt_at = set(), 0, 5.0, None

    def ahead(self, now):
        """Where he should be by now. Nobody walks straight on for long."""
        dt = min(0.8, now - self.last)
        return self.at[0] + self.v[0] * dt, self.at[1] + self.v[1] * dt


class Tracker(object):
    def __init__(self):
        self.tracks, self.others, self.hold = [], [], None      # others: (when, clothes) of those who left. hold: the followed one, never forgotten

    def here(self, now):
        return [t for t in self.tracks if now - t.last <= HERE_S]

    def _fits(self, t, look, at, now, me):
        """How well this look fits that track, as the logarithm of a chance. None: it can't be."""
        dt = now - t.last
        same = t.who is not None and t.who == look.who
        d = differ(t.clothes, look.clothes)
        if dt > 1.5 and not same:
            # Out of sight: only the clothes speak for him, and only if nobody else was dressed like that
            if dt > RETURN_S or d is None or d > ALIKE or any(self._rival(c, look, d) for c in self._rivals(t, now)):
                return None
        best = None
        for o in [t] + [o for o in t.mixed if o in self.tracks]:
            (px, py), gap = o.ahead(now), now - o.last
            dx, dy = at[0] - px, at[1] - py
            u = np.array((at[0] - me[0], at[1] - me[1]))
            r = max(0.3, math.hypot(u[0], u[1]))
            along = (dx * u[0] + dy * u[1]) / r
            side = (dx * u[1] - dy * u[0]) / r
            if math.hypot(dx, dy) > 0.6 + 1.5 * look.err + o.err + WALK_M * gap:
                continue
            grow = 0.6 * min(gap, 4.0)
            s = -side * side / (2 * ((0.15 + 0.1 * look.err) ** 2 + grow ** 2)) - along * along / (2 * ((0.15 + look.err) ** 2 + o.err ** 2 + grow ** 2))
            best = s if best is None else max(best, s)
        if best is None:
            return None
        best = max(best, -8.0)
        if d is not None:
            best += max(-12.0, -d * d / (2 * SPREAD ** 2)) * (0.3 if look.crowded else 1.0)
        if t.who is not None and look.who is not None:
            best += 8.0 if same else -14.0
        return best

    def _rivals(self, t, now):
        return [c for at, c in self.others if now - at < RIVAL_S] + [o.clothes for o in self.tracks if o is not t]

    @staticmethod
    def _rival(clothes, look, d):
        other = differ(clothes, look.clothes)
        return other is not None and other < d + 0.1

    @staticmethod
    def _best(fits, n, but=None):
        """The best way to give each track one look or none. but: (track, look) that is not allowed. (how good, [look or None])"""
        way = {0: (n * NEW, ())}
        for i, row in enumerate(fits):
            new = {}
            for mask, (s, got) in way.items():
                for j, v in [(None, row[1])] + [(j, v) for j, v in enumerate(row[0]) if v is not None]:
                    if j is not None and (mask >> j & 1 or but == (i, j)):
                        continue
                    m = mask if j is None else mask | 1 << j
                    s2 = s + v - (0.0 if j is None else NEW)
                    if m not in new or s2 > new[m][0]:
                        new[m] = s2, got + (j,)
            way = new
        return max(way.values(), key=lambda w: w[0])

    def take(self, now, seen, pose=(0.0, 0.0, 0.0)):
        """The people of one picture. pose: where he stands himself (x, y, heading), from anywhere: he may be driven meanwhile."""
        c, s = math.cos(pose[2]), math.sin(pose[2])
        places = [(pose[0] + l.at[0] * c + l.at[1] * s, pose[1] - l.at[0] * s + l.at[1] * c) for l in seen]
        for l, p in zip(seen, places):
            l.spot = p
        fits = [([self._fits(t, l, p, now, pose) for l, p in zip(seen, places)], MISS if now - t.last < 1.5 else 0.0) for t in self.tracks]
        total, got = self._best(fits, len(seen))
        old, mix = list(self.tracks), []
        for i, (t, j) in enumerate(zip(old, got)):
            if j is None:
                continue
            other, way = self._best(fits, len(seen), (i, j))
            t.margin = total - other
            if t.margin < NEED:
                t.doubt_at = t.doubt_at or now
                mix += [(t, u) for u, k in zip(old, way) if k == j and u is not t]
        for t, u in mix:
            for a, b in ((t, u), (u, t)):
                a.mixed.add(b)
                a.doubt_at, a.clear = a.doubt_at or now, 0
        for t, j in zip(old, got):
            if j is not None:
                self._add(t, seen[j], places[j], now)
        for j, l in enumerate(seen):
            if j not in got:
                self.tracks.append(Track(l, places[j], now))
        for t in list(self.tracks):
            if t is not self.hold and now - t.last > (RETURN_S if t.looks >= 5 else 1.5):
                self.drop(t)
        self.others = [o for o in self.others if now - o[0] < RIVAL_S][-20:]

    def afresh(self, t):
        """In place of a track that isn't sure who it is, a new one of whom he sees there now. From here on the place counts again."""
        if t.doubt_at is None:
            return t
        new = Track(t.look, t.look.spot, t.last)
        new.looks, new.first = t.looks, t.first
        self.settle(t)
        t.doubt_at = t.last
        self.tracks = [new if o is t else o for o in self.tracks]
        return new

    def drop(self, t):
        self.tracks.remove(t)
        if t.looks >= 5 and any(c is not None for c in t.clothes):
            self.others.append((t.last, t.clothes))
        for o in self.tracks:                   # its doubt stays: one who left may have been the right one
            if t in o.mixed:
                o.mixed.discard(t)

    def _add(self, t, look, at, now):
        dt = now - t.last
        if t.doubt_at is not None:
            d = differ(t.clothes, look.clothes)
            # While two are dressed alike only a face or an answer settles it, also when one of them has left
            sure = t.margin >= NEED and not look.crowded and d is not None and not any(self._rival(c, look, d) for c in self._rivals(t, now))
            t.clear = t.clear + 1 if sure else 0
            if t.clear >= 3 and (t.mixed or now - t.doubt_at > 1.0) or look.who is not None and look.who == t.who:
                self.settle(t)
        if 0 < dt < 1.0:
            k = min(1.0, dt / 0.6)
            v = (at[0] - t.at[0]) / dt, (at[1] - t.at[1]) / dt
            fast = math.hypot(v[0], v[1])
            if fast > WALK_M:
                v = v[0] * WALK_M / fast, v[1] * WALK_M / fast
            t.v = tuple((1 - k) * a + k * b for a, b in zip(t.v, v))
        else:
            t.v = (0.0, 0.0)
        # A rough distance moves him less than a good one
        k = 1.0 if dt > 1.0 else max(0.35, t.err ** 2 / (t.err ** 2 + look.err ** 2))
        t.at = tuple(a + k * (b - a) for a, b in zip(t.ahead(now), at))
        t.err, t.how, t.box, t.last, t.looks, t.look = look.err, look.how, look.box, now, t.looks + 1, look
        if t.doubt_at is None and not look.crowded:
            t.pic = look.pic
            t.clothes = tuple(b if a is None else a if b is None else 0.93 * a + 0.07 * b for a, b in zip(t.clothes, look.clothes))
            if look.who is not None and t.who is None:
                t.who, t.name = look.who, look.name

    def settle(self, t):
        """It is clear again who is who."""
        for o in list(t.mixed):
            o.mixed.discard(t)
            if not o.mixed:
                o.doubt_at, o.clear = None, 0
        t.mixed, t.clear, t.doubt_at = set(), 0, None

    def sure(self, t, now):
        """0 to 1, that the one he follows is this one, and there now."""
        gone = max(0.0, now - t.last - 0.5)
        s = 1 / (1 + math.exp(-min(5.0, t.margin)))
        return round((min(s, 0.5) if t.doubt_at is not None else s) * max(0.0, 1 - gone / RETURN_S), 2)


# ------------------------------------------------------------- whom he follows

_ME = re.compile(r"^(?:(?:please|now|and|ok|okay|come on|let's go|can you|could you|will you|would you|i want you to|start|you can|you may) )*(?:follow(?:ing)?|track(?:ing)?|keep an eye on|come with) me(?: (?:please|now|around|again))*$")
_WHOM = re.compile(r"^(?:(?:please|now|can you|could you|start) )*(?:follow(?:ing)?|track(?:ing)?|keep an eye on) (.+?)(?: (?:please|now|around|again))*$")
_STOP = re.compile(r"^(?:please )?(?:(?:stop|quit|don't|do not) (?:following|follow|tracking|track|watching)(?: (?:me|us|him|her|them|anybody|everybody))?|you can stop following(?: me)?)(?: (?:please|now|any ?more))*$")
_ASKS = re.compile(r"^(?:who(?:m)? are you (?:following|tracking)|who's that you(?:'re| are) following|are you (?:still )?(?:following|tracking)(?: me)?|do you (?:still )?(?:have|see|follow) me|can you (?:still )?see me|how far (?:away )?am i(?: away)?(?: from you)?)(?: now| right now)?$")
_YES = re.compile(r"^(?:yes|yeah|yep|yup|correct|right|sure|that's right|yes i am|that's me|that is me|it's me|yes that's me|yes it is|it is)$")
_NO = re.compile(r"^(?:no|nope|that's not me|not me|no that's not me|no it isn't|wrong|wrong person|no wrong person)$")
_WATCH = re.compile(r"^(?:(?:please|now|just|only|can you|could you) )*(?:track|tracking|keep an eye on|watch) ")
_APART = re.compile(r"(?:^| )(?:(?:at|from|with|keep|of|to) )*(?:a )?(?:distance (?:of )?)?(?:about |around )?(\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty) ?"
                    r"(feet|foot|ft|meters?|metres?|m|yards?)(?: (?:of )?(?:behind|back|away|apart|distance|space))*(?: (?:from|of|behind))?(?: (?:me|us|him|her|them))?(?= |$)")
_COUNT = dict(zip("one two three four five six seven eight nine ten eleven twelve fifteen twenty".split(), list(range(1, 13)) + [15, 20]))
_KEEP = re.compile(r"^(?:(?:please|now|and|ok|okay|can you|could you) )*(?:stay|keep|remain|follow|hold|make it|i said|behind me|back|come|go|get)?(?: (?:back|away|behind|within|to))*(?: (?:please|now|instead))*$")
_NEARER = re.compile(r"^(?:(?:please|now|can you|could you|you can|a) )*(?:(?:come|get|stay|follow|keep|move|be) )?(?:me )?(?:(?:a )?(?:little|bit|little bit) |much )?(closer|nearer|farther|further|more distance|more space)(?: (?:to|from|than that|back|away|behind|me|please|now))*$")
_OFF = re.compile(r"^(?:cancel|never ?mind|none|none of them|nobody|no one|neither|neither of them|forget it)$")
_WHICH = re.compile(r"^(?:(?:i am|i'm|it's|it is|that's|follow|me)[, ]+)*(?:the )?(?:one |person |number |photo |picture )*(?:on |in )?(?:the |your )*(far left|far right|left|right|middle|center|first|second|third|fourth|fifth|one|two|three|four|five|[1-9])(?: one| person| photo| picture| side)?$")
_NUM = {"first": 1, "one": 1, "second": 2, "two": 2, "third": 3, "three": 3, "fourth": 4, "four": 4, "fifth": 5, "five": 5}


def feet(m):
    f = max(1, int(round(m / FOOT)))
    return "%d %s" % (f, "foot" if f == 1 else "feet")


def far(at):
    """From his front to somebody, given (right, forward)."""
    return max(0.0, math.hypot(at[0], at[1]) - simulator.shape()[0])


def distance(s):
    """(the sentence without the distance in it, that distance in metres or None)"""
    m = _APART.search(s)
    if not m:
        return re.sub(r" (?:at|from) a (?:safe |little )?distance$", "", s), None
    n, unit = float(_COUNT.get(m.group(1), 0) or m.group(1)), m.group(2)
    return re.sub(r"\s+", " ", s[:m.start()] + " " + s[m.end():]).strip(), n * (FOOT if unit[0] == "f" else 0.9144 if unit[0] == "y" else 1.0)


def side(at):
    a = math.degrees(math.atan2(at[0], at[1]))
    return "ahead" if abs(a) < 10 else "ahead on the %s" % ("right" if a > 0 else "left") if abs(a) < 60 else "on the %s" % ("right" if a > 0 else "left") if abs(a) < 120 else "behind me"


class Follow(object):
    """see(now) -> (number, picture, [Look], pose) of a new picture, None if there is no new one, or why he can't see, in words.
    ask(text, question) -> where that message is. told(where, text, n): it is answered, photo n is the one. tell(text): he says something by himself.
    known(name) -> (who, name) of somebody whose face he knows, or None."""

    def __init__(self, see, ask, told, tell, known, clock=time.monotonic, asleep=rest.asleep):
        self.see, self.ask, self.told, self.tell, self.known, self.clock, self.asleep = see, ask, told, tell, known, clock, asleep
        self.lock, self._go, self._quit, self._thread = threading.RLock(), threading.Event(), threading.Event(), None
        self.photos = {}                        # {question: [jpeg]}: of the question that is open and the last answered one
        self.last, self.shot, self._n = "", None, 0
        self.driver, self.arm = None, lambda: None              # follow.Chase, and what takes control for a spoken order: why not, or None
        self.now = None                         # what the driver needs, without waiting for the lock, see _tell_now()
        self._clear()

    def _clear(self):
        self.on, self.want, self.track, self.open, self.not_ = False, None, None, None, []
        self.people, self.why, self.since, self.said, self.ms, self.pose, self.stood = Tracker(), "", 0.0, "", 0, (0.0, 0.0, 0.0), None
        self.shot, self.missed_at, self.starting, self.looked = None, None, False, False
        self.drives, self.keep, self.spoken, self.cant, self.now, self.seen_at = True, None, False, "", None, 0.0

    # --------------------------------------------------------- orders

    def begin(self, want=None, keep=None, drives=True, spoken=False):
        """want: (who, name) of a known face, or None for the one who says "follow me". keep: how far from them, None: as usual.
        drives: whether he goes after them, or only watches. spoken: said aloud, so he may take control for it."""
        if self.driver is not None:
            self.driver.stop()
        with self.lock:
            self._close("")
            people = self.people if self.on else Tracker()
            people.hold = None
            self._clear()
            self.people, self.on, self.want, self.since = people, True, want, self.clock()
            self.keep, self.drives, self.spoken = keep, drives, spoken
            self.last = ""
            self._go.set()

    def end(self, why="", say=False):
        if self.driver is not None:
            self.driver.stop()
        with self.lock:
            if not self.on:
                return
            self._close(why)
            self._clear()
            self.last = why
        if say:
            self.tell(why)

    def _choose(self, t):
        """This one it is. Returns what to say."""
        now = self.clock()
        if t not in self.people.tracks:
            self.people.tracks.append(t)
        old = self.track
        if old is not None and old is not t:
            if t.who is None or old.who is not None and t.who == old.who:
                t.who, t.name = old.who, old.name
            if old in self.people.tracks and now - old.last > HERE_S:
                self.people.tracks.remove(old)          # the same person, from before
        self.people.settle(t)
        self.track = self.people.hold = t
        self.not_, self.missed_at = [], None
        if self.want and t.who is None:
            t.who, t.name = self.want
        self._tell_now(now)
        return "%s %s" % (self.words(False), self._go_along())

    def _go_along(self):
        """Drive after them from now on. Returns what to say about it."""
        d = self.driver
        if d is None or not self.drives:
            return "I only watch, I don't drive."
        if not d.drives():
            why = (self.arm() if self.spoken else None) or d.begin(self.keep)
            self.cant = why or ""
            if why:
                return "I only watch, because I can't drive now: %s Say \"follow me\" again when that is solved." % (why.rstrip(".") + ".")
        return "I come along, %s behind. Say \"Twisty, stop\" to stop me." % feet(d.keep)

    def _tell_now(self, now):
        """For the driver: where they are, whether it is sure that it is them, and where everybody else is."""
        t = self.track
        if not self.on or t is None:
            self.now = None
            return
        self.now = {"at": self.seen_at, "place": t.at, "speed": t.v, "last": t.last, "sure": self.open is None and t.doubt_at is None and not self.why,
                    "id": t.id, "others": [o.at + (o.id,) for o in self.people.here(now) if o is not t and o.looks >= 2]}

    def words(self, more=True):
        """Whom he follows, in words. more: and what he does about it"""
        now, t = self.clock(), self.track
        if self.on and self.starting:
            return "My object detector is still starting. That can take up to a minute."
        if not self.on:
            return "I'm not following anybody."
        if t is None:
            return "I'm still finding out who to follow." if not self.why else "I can't follow anybody now: %s." % self.why
        if self.why:
            return "I can't see now: %s." % self.why
        who = t.name or "you"
        rel = self._rel(t)
        if self.open is not None:
            return "I'm not sure who %s. I asked in the chat." % ("is " + t.name if t.name else "you are")
        if now - t.last > HERE_S:
            return "I don't see %s now. I last saw %s %s, %s." % (who, "them" if t.name else "you", feet(far(rel)), side(rel))
        if t.doubt_at is not None:
            return "I'm not sure which one %s." % ("is " + t.name if t.name else "you are")
        d = self.driver
        on = d is not None and d.drives()
        return "I'm keeping my eyes on %s, %s %s.%s" % (who, feet(far(rel)), side(rel), "" if not more or not on else " " + d.waits if d.waits else " I stay %s behind." % feet(d.keep))

    def _rel(self, t):
        x, y, h = self.pose
        dx, dy = t.at[0] - x, t.at[1] - y
        return dx * math.cos(h) - dy * math.sin(h), dx * math.sin(h) + dy * math.cos(h)

    def _apart(self, keep):
        """He is told another distance on the way. Returns what to say."""
        d = self.driver
        if d is None or not d.drives():
            return "I'm only watching now. Say \"follow me at %s\" and I come along." % feet(max(CLOSEST, min(FARTHEST, keep)))
        d.keep = self.keep = max(CLOSEST, min(FARTHEST, keep))
        return "OK, I stay %s behind.%s" % (feet(d.keep), self._limit(keep))

    @staticmethod
    def _limit(keep):
        return " I don't come closer than that." if keep is not None and keep < CLOSEST - 0.01 else " Farther away I could lose you." if keep is not None and keep > FARTHEST + 0.01 else ""

    def chat(self, text, stopped=False, spoken=False):
        """Answer a message about following, or None. stopped: it began with "stop", which was done already. spoken: he heard it."""
        raw = re.sub(r"\s+", " ", re.sub(r"[,!?]|\.(?!\d)", " ", str(text or "").replace(u"\u2019", "'"))).strip()
        s = re.sub(r"^(?:(?:hey|ok|okay) )?twisty ", "", raw.lower()).strip()
        whole = s
        s, keep = distance(s)
        with self.lock:
            if _STOP.match(s) or stopped and re.match(r"^(?:following|tracking|watching)(?: (?:me|us|him|her|them))?$", s):
                was = self.on
                self.end("You told him to stop.")
                return "OK, I don't follow you any more." if was or stopped else "I'm not following anybody."
            how = {"keep": keep, "drives": not _WATCH.match(s), "spoken": spoken}
            sees = "OK, let me see who is in front of me." + self._limit(keep)
            if self.on and self.track is not None and self.drives:
                if keep is not None and (_ME.match(s) and self.driver is not None and self.driver.drives() or _KEEP.match(s)):
                    return self._apart(keep)
                m = _NEARER.match(s)
                if m and keep is None and self.driver is not None:
                    return self._apart(self.driver.keep + (-STEP if m.group(1) in ("closer", "nearer") else STEP))
            if (_ME.match(s) or s == "watch me") and not stopped:
                self.begin(**how)
                return sees
            m = _WHOM.match(s)
            if m and not stopped and not _WHICH.match(m.group(1)):
                got = self.known(m.group(1))
                if got:
                    self.begin(got, **how)
                    return "OK, I look for %s's face.%s" % (got[1], self._limit(keep))
                if m.group(1) in ("him", "her", "them", "this person", "that person", "the person", "somebody", "someone", "anybody", "anyone"):
                    self.begin(**how)
                    return sees
            if _ASKS.match(s) and (self.on or "follow" in s or "track" in s):
                return self.words()
            q, s = self.open, whole
            if q is None:
                return None
            n = len(q["tracks"])
            if _OFF.match(s) or n > 1 and _NO.match(s):
                return self.answer(q["id"], None)
            if n == 1 and (_YES.match(s) or _NO.match(s)):
                return self.answer(q["id"], 0 if _YES.match(s) else None)
            m = _WHICH.match(s)
            if m and n > 1:
                w = m.group(1)
                k = 0 if "left" in w else n - 1 if "right" in w else (n // 2 if n % 2 else None) if w in ("middle", "center") else int(_NUM.get(w, w if w.isdigit() else 0)) - 1
                return self.answer(q["id"], k) if k is not None and 0 <= k < n else "I have %d photos. Tap the right one, or say \"the first one\"." % n
            named = [k for k, t in enumerate(q["tracks"]) if t.name and re.sub(r"^(?:i'm|i am|it's|follow) ", "", s) == t.name.lower()]
            return self.answer(q["id"], named[0]) if len(named) == 1 else None

    def answer(self, qid, n):
        """Photo n is the right one, None: none of them. Returns what to say."""
        with self.lock:
            q = self.open
            if q is None or q["id"] != qid:
                return "That question is no longer open. Say \"follow me\" again."
            if n is not None and not 0 <= n < len(q["tracks"]):
                return "There is no such photo."
            if n is not None:
                t = q["tracks"][n]
                if self.clock() - t.last > RETURN_S:
                    self._close("They had left by then.", None)
                    if self.track is None:
                        self.since = self.clock()
                    return "I don't see that person any more. Please stand in front of me, then I ask again."
                if t.doubt_at is not None:
                    self._close("They have moved past each other since.", None)
                    return "You have moved past each other since, so I can't tell any more. I ask again."
                self._close("This one.", n)
                return self._choose(t)
            self._close("None of them.")
            self.not_ += [t.id for t in q["tracks"]]
            if self.track is None:
                self.since = self.clock()
                return "OK. Please stand in front of me, where I can see you, and I ask again."
            if self.track not in self.people.tracks:
                self.people.tracks.append(self.track)
            return "OK, then I go on looking for %s." % (self.track.name or "you")

    # --------------------------------------------------------- questions

    def _close(self, text, n=None):
        q, self.open = self.open, None
        if q is not None:
            self.photos = {q["id"]: self.photos.get(q["id"]) or []}
            if q["ref"]:
                self.told(q["ref"], text, n)

    def _question(self, text, tracks):
        """Ask with photos, from left to right as he sees them."""
        if self.open is not None:
            return
        tracks = sorted(tracks, key=lambda t: t.box[0] + t.box[2] / 2.0)[:5]
        self._n += 1
        qid = "%x-%d" % (int(time.time()), self._n)
        shots = [t.pic if t.pic is not None and t.doubt_at is None else t.look.pic for t in tracks]
        self.photos[qid] = [cv2.imencode(".jpg", p, [int(cv2.IMWRITE_JPEG_QUALITY), 82])[1].tobytes() if p is not None else b"" for p in shots]
        ref = self.ask(text, {"id": qid, "n": len(tracks), "names": [t.name for t in tracks]})
        if ref:                                 # not now: he is asked again with the next picture
            tracks = [self.people.afresh(t) for t in tracks]
            self.open = {"id": qid, "tracks": tracks, "until": self.clock() + ASK_S, "ref": ref}
        else:
            self.photos.pop(qid, None)

    def photo(self, qid, n):
        with self.lock:
            got = self.photos.get(qid) or []
            return got[n] or None if 0 <= n < len(got) else None

    # --------------------------------------------------------- looking

    def tick(self):
        """One look, if there is a new picture."""
        t0 = time.monotonic()
        got = self.see(self.clock())
        now = self.clock()
        with self.lock:
            if not self.on:
                return
            if isinstance(got, str):
                if got != self.why:
                    print("[people] %s" % got)
                self.why = got
            elif got is not None:
                self.why, self.pose = "", got[3]
                if not self.looked:             # until now he could not see anybody
                    self.looked, self.since = True, now
                self.people.take(now, got[2], got[3])
                self.shot, self.seen_at = got[1], now
                self.ms = int((time.monotonic() - t0) * 1000)
            say = self._think(now)
            self._tell_now(now)
        if say:
            self.tell(say)

    def _think(self, now):
        """What to ask or to say now. Returns what to say by himself."""
        here = [t for t in self.people.here(now) if t.looks >= 3 and now - t.first >= 0.6 and t.id not in self.not_]
        q, t = self.open, self.track
        if q is not None:
            if now < q["until"]:
                return None
            self.end("Nobody answered, so he stopped looking.")
            return None
        if self.why:
            if now - self.since > GONE_S and t is None or t is not None and now - t.last > GONE_S:
                why = self.why
                self.end("He could not see: %s." % why)
                return "I stopped following, because %s." % why
            return None
        if t is None:
            return self._find(now, here)
        if now - t.last > GONE_S:
            self.end("He lost sight of %s." % (t.name or "you"))
            return "I lost sight of %s. Say \"follow me\" to start again." % (t.name or "you")
        if t.doubt_at is not None and now - t.last <= HERE_S:
            some = [o for o in here if o is t or o in t.mixed]
            if now - t.doubt_at > 2.0 and t in some and not any(o.look.crowded for o in some):
                self._question("I'm not sure any more. Which one %s?" % ("is " + t.name if t.name else "are you") if len(some) > 1 else
                               "I'm not sure any more. Is this %s?" % (t.name or "still you"), some)
            return None
        if now - t.last > 1.5:
            face = [o for o in here if o.who is not None and o.who == t.who]
            if len(face) == 1:
                self._choose(face[0])
                return None
            maybe = [o for o in here if o is not t and (o.who is None or t.who is None)]
            alike = [o for o in maybe if (differ(t.clothes, o.clothes) or (1 if differ(t.clothes, o.clothes) is None else 0)) < ALIKE + 0.1]
            if alike and now - t.last > 3.0:
                self._question("I lost sight of %s for a moment. %s" % (t.name or "you", ("Is this %s?" % (t.name or "you") if len(alike) == 1 else "Which one %s?" % ("is " + t.name if t.name else "are you"))), alike)
        return None

    def _find(self, now, here):
        """Nobody chosen yet."""
        long = now - self.since
        if self.want:
            face = [t for t in here if t.who == self.want[0]]
            if len(face) == 1:
                return self._choose(face[0])
            if long > GONE_S:
                name = self.want[1]
                self.end("He did not see %s." % name)
                return "I didn't see %s's face, so I stopped looking. My camera has to see it from the front, up to about 8 feet away." % name
            return None
        if here:
            self.stood = self.stood or now
            faces = all(t.who is not None for t in here)
            if now - self.stood < (1.0 if faces else 3.0):         # his face may still be made out
                return None
            if len(here) == 1 and faces and not self.not_:
                return self._choose(here[0])
            if len(here) == 1:
                self._question("Is this you, the one I should follow?", here)
            else:
                self._question("I see %d people. Who should I follow?" % len(here), here)
            return None
        self.stood = None
        if long > GONE_S:
            self.end("He saw nobody.")
            return "I still see nobody, so I stopped looking. Say \"follow me\" when you stand in front of me."
        if long > 6 and self.said != "nobody":
            self.said = "nobody"
            return "I don't see you yet. Please stand in front of me, about 5 to 10 feet away."
        return None

    # --------------------------------------------------------- the page

    def state(self):
        with self.lock:
            now, t = self.clock(), self.track
            if not self.on:
                return {"ok": True, "on": False, "last": self.last}
            rel = self._rel(t) if t is not None else None
            return {"ok": True, "on": True, "say": self.words(), "asks": self.open is not None, "why": self.why, "starting": self.starting, "ms": self.ms,
                    "name": t.name if t else "", "seen": bool(t and now - t.last <= HERE_S), "unsure": bool(t and (self.open is not None or t.doubt_at is not None)),
                    "feet": round(far(rel) / FOOT, 1) if t else None, "by": t.how if t else "", "sure": int(round(100 * self.people.sure(t, now))) if t else None,
                    "gone": round(now - t.last, 1) if t else None, "people": len(self.people.here(now)),
                    "keeps": round(self.driver.keep / FOOT, 1) if self.driver is not None and self.driver.drives() else None}

    def picture(self, wide=480):
        """What he saw last, with a box around everybody: green the one he follows, yellow when he isn't sure, gray the others."""
        with self.lock:
            if self.shot is None:
                return None
            now, img = self.clock(), self.shot
            marks = [(t.box, t is self.track, t.doubt_at is not None, t.name, feet(far(self._rel(t)))) for t in self.people.here(now) if now - t.last < 0.6]
        k = float(wide) / img.shape[1]
        img = cv2.resize(img, (wide, int(img.shape[0] * k)), interpolation=cv2.INTER_AREA)
        for box, mine, doubt, name, away in sorted(marks, key=lambda m: m[1]):
            x, y, w, h = [int(v * k) for v in box]
            color = (60, 200, 250) if mine and doubt else (90, 220, 90) if mine else (170, 170, 170)
            cv2.rectangle(img, (x, y), (x + w, y + h), color, 3 if mine else 1)
            label = ("%s %s" % (name.encode("ascii", "replace").decode(), away)).strip()
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
            x, y = min(max(0, x), wide - tw - 8), min(y + h, img.shape[0]) - th - 10            # at the feet, not over the face
            cv2.rectangle(img, (x, y), (x + tw + 8, y + th + 10), (20, 20, 20), -1)
            cv2.putText(img, label, (x + 4, y + th + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 1, cv2.LINE_AA)
        ok, jpg = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
        return jpg.tobytes() if ok else None

    # --------------------------------------------------------- running

    def start(self):
        self._thread = threading.Thread(target=self._run, name="people-track")
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._quit.set()
        self._go.set()
        if self._thread is not None:
            self._thread.join(2)

    def _run(self):
        while not self._quit.is_set():
            if not self.on:
                self._go.wait()
                self._go.clear()
                continue
            t0 = time.monotonic()
            try:
                if self.asleep():
                    self.end("He went to sleep.")
                    continue
                self.tick()
            except Exception as e:
                print("[people] %r" % e)
                self.why, self.starting = "something went wrong with a picture", False
                self._quit.wait(1.0)
            took = time.monotonic() - t0
            self._quit.wait(max(0.02, EVERY_S - took, 0.3 * took))      # the rest of him needs the processor too


FOLLOW = None


def start(see, ask, told, tell, known):
    global FOLLOW
    FOLLOW = Follow(see, ask, told, tell, known)
    FOLLOW.start()
    return FOLLOW


def stop():
    if FOLLOW is not None:
        FOLLOW.stop()
