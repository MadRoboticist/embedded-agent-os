#!/usr/bin/env python3
"""
Which stick gets him there? A small model that learns from every moment of his drives in seconds, with every sensor he has.

A lesson is: from here he was to get to that place AHEAD_S seconds later, so how was the stick pushed in the next second? The place is where
he really was then. That is the truth, and it takes away what no picture can tell: where the person wanted to go. Without it, left and right
around a thing are both good answers, and to learn from that is to learn nothing. The lessons of the big model ask the same (drive_recorder.py).

Where he was is in the recording, as his laser scanner, depth camera, cameras and motion sensor measured it together ("odo" in the log). Drives
from before that are measured by their pictures (eyes.py). What only the wheels say about it is no truth, and is left out.

What he goes by: the front, floor and back camera, the laser scanner, the depth camera and the motion sensor. Any may be missing in a drive, and
while he learns each is taken away now and then, so he learns to do without it.

It has to do better than two others on drives that it never saw: always the same stick, and plain arithmetic, which steers to the place in
an arc and knows of nothing in the way. Drives from made-up rooms (sim_drives.py) are offered to him as well. Real drives alone decide whether
they count, and only real ones are the test. Nothing here moves him. Python 3.6 compatible.
"""
import json
import math
import os
import time
import zipfile
import zlib

import reactions
import simulator

DIR = os.path.join(reactions.DIR, "goals")
RESULT = os.path.join(DIR, "result.json")
FORMAT = 2
AHEAD_S = (3.0, 1.5)     # short drives teach something, too
EVERY_S = 0.5           # one lesson for each half second
LONGEST_S = 0.45        # between two rows; a longer gap and what happened isn't known
SEES = 32               # numbers that are left of a picture
PLACE, SCAN = 8, 36
LOOKS = ("front", "floor", "back")
KINDS = (("front camera", "front", SEES), ("floor camera", "floor", SEES), ("back camera", "back", SEES), ("laser scanner", "scan", SCAN), ("depth camera", "deep", SCAN),
         ("motion sensor", "spin", 2))         # each with one number more: whether it is there
AWAY = 0.3              # how often each is taken away while he learns
HIDDEN, STEPS, MOST_STEPS, BATCH = 48, 700, 4000, 256
HOLD = (1e-4, 1e-3, 1e-2)
FOLDS = 3
SHARES = (0.0, 0.5, 0.85)               # of what he learns from may be made up, see sim_drives.py
MADE_UP = 60            # drives
LEAST, LEAST_TESTS = 120, 20            # lessons, to begin; and moments of test drives
RUN_S = 5.0             # moments of a drive this close together are one piece of evidence
MOVES = 0.15            # of the stick: less is standing
STANDS_M, STANDS_RAD = 0.15, 0.2        # farther than this he went somewhere
CLOSE = 0.2             # so far from where the person pushed it is as good as the same


# ------------------------------------------------------------- lessons

def steps(path, rows, stop=lambda: False, rest=0.0):
    """[(forward, turn) or None]: how he moved from each row to the next. None if that was not seen. None instead of a list: stopped.
    rest: how long to pause after each picture, beside the time that it took, so that the rest of him isn't slowed down."""
    import cv2
    import eyes
    m, out, x, y, h = eyes.Moves(lambda: simulator.mount()), [], 0.0, 0.0, 0.0
    last = None                                 # (row, whether its picture was measured)
    for i, r in enumerate(rows):
        if stop():
            return None
        began = time.time()
        img = cv2.imread(os.path.join(path, r["frame"]), cv2.IMREAD_GRAYSCALE) if r.get("frame") else None
        if img is None or last is not None and r["t"] - last["t"] > LONGEST_S:
            m.lost()
        good = img is not None and m.feed(img) and m.good_way
        if last is not None:
            got = None
            if good:
                dx, dy, turn = m.x - x, m.y - y, m.h - h
                way = dx * math.sin(h + turn / 2) + dy * math.cos(h + turn / 2)
                if last.get("spin") is not None and r.get("spin") is not None:
                    turn = math.radians((last["spin"] + r["spin"]) / 2.0) * (r["t"] - last["t"])
                got = way, turn
            out.append(got)
        x, y, h, last = m.x, m.y, m.h, r
        if rest:
            time.sleep(min(0.2, rest * (time.time() - began)))
    return out


def _by_odo(rows):
    """The same from where his sensors said he was. None where only the wheels told it: that he went as far as he was told is no truth."""
    out = []
    for a, b in zip(rows, rows[1:]):
        p, q = a.get("odo"), b.get("odo")
        if not p or not q or b["t"] - a["t"] > LONGEST_S:
            out.append(None)
            continue
        saw = b.get("saw") or ""
        told = [max(abs(r.get(k) or 0) for r in (a, b)) >= 10 for k in ("x", "y")]
        dx, dy, turn = q[0] - p[0], q[1] - p[1], q[2] - p[2]
        turn = (turn + math.pi) % (2 * math.pi) - math.pi
        h = p[2] + turn / 2
        out.append(None if told[0] and "w" not in saw or told[1] and "t" not in saw else (dx * math.sin(h) + dy * math.cos(h), turn))
    return out


def went(path, rows, stop=lambda: False, rest=0.0, measure=True):
    """steps(), from the recording or measured once by the pictures. None: stopped, or not measured yet and measure is off."""
    if any(r.get("odo") for r in rows):
        return _by_odo(rows)
    keep, mark = os.path.join(path, "went.json"), "%s %d" % (_mount(), len(rows))
    try:
        with open(keep) as f:
            got = json.load(f)
        if got["stamp"] == mark:
            return [s and tuple(s) for s in got["went"]]
    except (OSError, IOError, ValueError, KeyError, TypeError):
        pass
    if not measure:
        return None
    try:
        out = steps(path, rows, stop, rest) if len(rows) > 5 else []
    except ImportError:                         # no OpenCV here
        return None
    if out is not None:
        with open(keep + ".tmp", "w") as f:
            json.dump({"stamp": mark, "went": [s and [round(float(v), 5) for v in s] for s in out]}, f)
        os.replace(keep + ".tmp", keep)
    return out


def ahead(rows, moves, i, secs):
    """Where he was so many seconds after row i, or None if that isn't known. moves: by went()."""
    for end in range(i, len(rows)):
        if rows[end]["t"] >= rows[i]["t"] + secs - 0.01:
            return place(moves, i, end)
    return None


def tells(there, stick):
    """Whether the stick of the next second has to do with that place. Who waits first and then goes there teaches nothing."""
    return stick is not None or math.hypot(there[0], there[1]) < STANDS_M and abs(there[2]) < STANDS_RAD


def place(went, a, b):
    """(right, forward, turn) of him at row b, as seen from where he was at row a, or None."""
    x = y = h = 0.0
    for s in went[a:b]:
        if s is None:
            return None
        way, turn = s
        x, y, h = x + way * math.sin(h + turn / 2), y + way * math.cos(h + turn / 2), h + turn
    return x, y, h


def _mount():
    m = simulator.mount()
    return "%d %s" % (FORMAT, " ".join("%.3f" % float(m.get(k) or 0.0) for k in ("camera", "tilt", "fov", "ahead", "side", "yaw")))


def moment(row, there, secs, looks):
    """One moment as Model wants it, in lists of one. looks: {"front", "floor", "back": what reactions.look() made of it, or None}"""
    import numpy as np
    grid = lambda v: v if v and len(v) == SCAN else [np.nan] * SCAN
    out = {"place": there, "secs": secs, "dial": simulator.pace(row.get("dial") or 0), "scan": grid(row.get("scan")), "deep": grid(row.get("deep")),
           "spin": np.nan if row.get("spin") is None else row["spin"], "rolls": np.nan if row.get("rolls") is None else row["rolls"], "t": row["t"]}
    for k in LOOKS:
        out[k] = np.full(reactions.SIZE, np.nan, np.float32) if looks.get(k) is None else looks[k]
    return out


SHAPE = {"place": (-1, 3), "stick": (-1, 2), "scan": (-1, SCAN), "deep": (-1, SCAN), "front": (-1, reactions.SIZE), "floor": (-1, reactions.SIZE), "back": (-1, reactions.SIZE)}
PARTS = ("place", "secs", "dial", "stick", "front", "floor", "back", "scan", "deep", "spin", "rolls", "t", "row")


def at(path, picture, prompt):
    """The moment with this picture number, as Model wants it, for the time that the question names. None if it isn't known where he went."""
    import re
    import drive_recorder as dr
    m = re.search(r"in ([\d.]+) seconds:", prompt)
    rows = dr.read_log(path) if m else []
    moves = went(path, rows, measure=False) if rows else None
    for i, r in enumerate(rows if moves else ()):
        if max([f[:5] for f in [dr.shot(rows, i, k) for k in LOOKS] if f] or [""]) == picture:
            there = ahead(rows, moves, i, float(m.group(1)))
            return there and grids([moment(r, there, float(m.group(1)), looks(path, rows, i))])
    return None


def grids(many):
    """Many of moment() as one."""
    import numpy as np
    return dict((k, np.array([m[k] for m in many if k in m], np.float32).reshape(SHAPE.get(k, (-1,)))) for k in (PARTS if not many else [q for q in PARTS if q in many[0]]))


def looks(path, rows, i):
    """What each camera showed at that row, and what had changed in the second before."""
    import drive_recorder as dr
    out = {}
    for k in LOOKS:
        now = dr.shot(rows, i, k)
        if not now:
            continue
        first = min((j for j in range(max(0, i - 8), i + 1) if dr.shots(rows[j]).get(k)), key=lambda j: abs(rows[i]["t"] - rows[j]["t"] - 1.0), default=i)
        try:
            out[k] = reactions.look(reactions._read([os.path.join(path, f) for f in (dr.shots(rows[first]).get(k) or now, now)]))
        except (OSError, IOError):
            pass
    return out


def lessons(path, stop=lambda: False, rest=0.0):
    """What one drive teaches: {"place": n x 3, "secs", "dial", "stick": n x 2, "front", "floor", "back": n x reactions.SIZE, "scan", "deep": n x 36,
    "spin", "rolls", "t", "row": which row of the log}, nan where something wasn't there. Remembered on the SSD, and measured again when it is
    known better how his camera sits. None: stopped."""
    import numpy as np
    import drive_recorder as dr
    keep = os.path.join(DIR, os.path.basename(path) + ".npz")
    stamp = "%s %r" % (_mount(), max(os.path.getmtime(os.path.join(path, n)) for n in ("log.jsonl", "labels.json") if os.path.exists(os.path.join(path, n))))
    try:
        with np.load(keep) as z:
            if str(z["stamp"]) == stamp:
                return dict((k, z[k]) for k in z.files if k != "stamp")
    except (OSError, IOError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass
    data, out, last = dr.read_labels(path), [], -99.0
    rows = [] if data["stuck"] else dr.read_log(path)
    moves = went(path, rows, stop, rest)
    if moves is None:
        return None
    bumps = [r["t"] for l in data["labels"] if l["frame"] and reactions.SHOCK.search(l["text"]) and not reactions.NOT.search(l["text"]) for r in rows if dr.picture(r) == l["frame"]]
    for i, r in enumerate(rows):
        if stop():
            return None
        if not dr.picture(r) or r["t"] - last < EVERY_S:
            continue
        now = rows[i:i + 12]
        s, words, seen = dr.main_stick(now, r["t"]), dr.main_move(now, r["t"]) or "", None
        if s is None and words != "wait":
            continue                            # he only moved his arms
        for secs in AHEAD_S:
            there = None if any(-0.5 < b - r["t"] < secs for b in bumps) else ahead(rows, moves, i, secs)      # that way was no good example
            if there is None or not tells(there, s):
                continue
            seen = looks(path, rows, i) if seen is None else seen
            out.append(dict(moment(r, there, secs, seen), stick=s or (0.0, 0.0), row=i))
            last = r["t"]
        if rest and seen:
            time.sleep(0.02 * rest)
    out = grids(out)
    if not os.path.isdir(DIR):
        os.makedirs(DIR)
    with open(keep + ".tmp", "wb") as h:
        np.savez(h, stamp=stamp, **out)
    os.replace(keep + ".tmp", keep)
    return out


def join(many):
    """Several drives as one, with "of": the number of the drive."""
    import numpy as np
    many = [d for d in many if len(d["t"])]
    out = dict((k, np.concatenate([d[k] for d in many])) for k in many[0]) if many else {"t": np.zeros(0)}
    out["of"] = np.concatenate([np.full(len(d["t"]), i) for i, d in enumerate(many)]) if many else np.zeros(0, int)
    return out


def moments(d):
    """How many there are. One counts once, though it teaches two ways."""
    return len(set(zip(d["of"].tolist(), [round(float(t), 2) for t in d["t"]]))) if len(d["t"]) else 0


# ------------------------------------------------------------- the others that he has to beat

def arithmetic(place, dial, secs):
    """The stick that leads there in an arc, by the speeds that are set for him."""
    import numpy as np
    r, f, h = place[:, 0], place[:, 1], place[:, 2]
    far, dial = np.hypot(r, f), np.maximum(dial, 0.05)
    way = np.where(f < 0, -1.0, 1.0)
    turn = np.where(far > 0.25, 2 * np.arctan2(r * way, np.abs(f) + 1e-6) * way, h)      # in an arc he ends up turned by twice that angle
    out = np.stack([way * far * (far > 0.1) / (secs * simulator.size("speed") * dial), turn / (secs * math.radians(simulator.size("turn")) * dial)], 1)
    return out / np.maximum(1.0, np.abs(out).max(1))[:, None]


# ------------------------------------------------------------- the model

def _known(d):
    """What is there: n x 3, for KINDS."""
    import numpy as np
    return np.stack([~np.isnan(d[key].reshape(len(d["t"]), -1)[:, 0]) for _, key, _ in KINDS], 1)


def _where(place, dial, secs):
    import numpy as np
    r, f, h = place[:, 0], place[:, 1], place[:, 2]
    far = np.hypot(r, f)
    way = np.where(far > 0.1, far, 1.0)
    return np.stack([r, f, np.where(far > 0.1, r / way, 0.0), np.where(far > 0.1, f / way, 0.0), np.sin(h), 1 - np.cos(h), dial, secs / 3.0], 1)


class Model(object):
    """d: lessons as join() gives them. made_up: the same from sim_drives.py. How much those count, or whether they do at all, is decided
    on real drives that were left out in turn."""

    def __init__(self, d, stop=lambda: False, made_up=None):
        import numpy as np
        self.ok = False
        n, s = len(d["t"]), d.get("stick")
        if moments(d) < LEAST or len(set(d["of"].tolist())) < 2:
            return
        self.eyes = {}                          # for each camera: what it sees usually, the SEES ways in which that differs most, and how much
        for k in LOOKS:
            look = d[k][~np.isnan(d[k][:, 0])]
            mean = look.mean(0) if len(look) else np.zeros(reactions.SIZE, np.float32)
            some = (look - mean)[::1 + len(look) // 2000]
            found = np.linalg.svd(some, full_matrices=False)[2][:SEES] if len(some) > SEES else np.zeros((0, reactions.SIZE))
            axes, size = np.zeros((SEES, reactions.SIZE), np.float32), np.ones(SEES, np.float32)
            axes[:len(found)] = found
            if len(found):
                size = np.maximum(1e-3, some.dot(axes.T).std(0)).astype(np.float32)
            self.eyes[k] = mean, axes, size
        x = self._inputs(d)
        # Every kind of move counts the same in all, or driving straight drowns out the rest
        self.names = [_name(a) for a in s]
        w = self._even(self.names)
        more = None
        if made_up is not None and len(made_up["t"]):
            more = self._inputs(made_up), made_up["stick"], self._even([_name(a) for a in made_up["stick"]])
        fold, best = d["of"] % min(FOLDS, len(set(d["of"].tolist()))), None
        # How strongly he is held back from learning by heart, and how much of what he learns from is made up: decided on real drives left out in turn
        for hold, share in [(a, b) for b in (SHARES if more else SHARES[:1]) for a in HOLD]:
            off = 0.0
            for k in sorted(set(fold.tolist())):
                if stop():
                    return
                a, b = fold != k, fold == k
                net = self._fit(*self._mixed(x[a], s[a], w[a], more, share) + (hold,))
                off += float((w[b] * ((self._out(net, x[b]) - s[b]) ** 2).sum(1)).sum())
            if best is None or off < best[0]:
                best = off, hold, share
        self.made_up = best[2]
        self.net = self._fit(*self._mixed(x, s, w, more, best[2]) + (best[1],))
        self.same = (w[:, None] * s).sum(0) / w.sum()
        self.moments, self.ok = moments(d), True

    @staticmethod
    def _even(names):
        """What each moment counts, so that every kind of move counts the same in all."""
        import numpy as np
        kinds = sorted(set(names))
        y = np.array([kinds.index(k) for k in names])
        w = (1.0 / np.bincount(y))[y]
        return np.minimum(w * len(y) / w.sum(), 10.0)

    @staticmethod
    def _mixed(x, s, w, more, share):
        """The real moments and the made-up ones together, and how often to look at each: share of the time at one that is made up."""
        import numpy as np
        if not more or not share:
            return x, s, w, None
        often = np.concatenate([np.full(len(x), (1.0 - share) / len(x)), np.full(len(more[0]), share / len(more[0]))])
        return np.concatenate([x, more[0]]), np.concatenate([s, more[1]]), np.concatenate([w, more[2]]), often / often.sum()

    def _inputs(self, d, without=()):
        """n x what goes in. without: names of KINDS that he has to do without."""
        import numpy as np
        on = _known(d).astype(np.float32)
        for i, (name, _, _) in enumerate(KINDS):
            if name in without:
                on[:, i] = 0.0
        parts = [_where(d["place"], d["dial"], d["secs"])]
        for i, (_, key, _) in enumerate(KINDS):
            if key in self.eyes:
                mean, axes, size = self.eyes[key]
                p = np.nan_to_num(d[key] - mean).dot(axes.T) / size / 2.0
            elif key == "spin":
                p = np.stack([np.nan_to_num(d["spin"]) / 45.0, np.nan_to_num(d["rolls"])], 1)
            else:
                far = np.nan_to_num(d[key]) / 100.0
                p = np.where(far > 0.05, 1.0 / np.maximum(0.3, far), 0.0)
            parts += [np.clip(p, -4, 4) * on[:, i:i + 1], on[:, i:i + 1]]
        return np.concatenate(parts, 1).astype(np.float32)

    @staticmethod
    def _spans():
        out, at = [], PLACE
        for _, _, n in KINDS:
            out.append((at, at + n + 1))
            at += n + 1
        return out

    @staticmethod
    def _mirrored(x, s):
        """The same the other way around: to the left what was to the right. The pictures can't be turned around here, so they are left out."""
        import numpy as np
        x = x.copy()
        x[:, [0, 2, 4]] *= -1
        for (_, key, _), (lo, hi) in zip(KINDS, Model._spans()):
            if key in LOOKS:
                x[:, lo:hi] = 0
            elif key == "spin":
                x[:, lo] *= -1
            else:
                x[:, lo:hi - 1] = x[:, lo:hi - 1][:, [(-k) % SCAN for k in range(SCAN)]]
        return x, s * np.array([1.0, -1.0], np.float32)

    @staticmethod
    def _run(net, x):
        import numpy as np
        h = np.tanh(x.dot(net[0]) + net[1])
        return h, h.dot(net[2]) + x.dot(net[4]) + net[3]

    @staticmethod
    def _out(net, x):
        import numpy as np
        return np.clip(Model._run(net, x)[1], -1, 1)

    @staticmethod
    def _fit(x, s, w, often, hold):
        import numpy as np
        rnd, n = np.random.RandomState(0), len(x)
        wide = x.shape[1]
        net = [(rnd.randn(wide, HIDDEN) / math.sqrt(wide)).astype(np.float32), np.zeros(HIDDEN, np.float32), np.zeros((HIDDEN, 2), np.float32),
               np.zeros(2, np.float32), np.zeros((wide, 2), np.float32)]
        a, b = [np.zeros_like(p) for p in net], [np.zeros_like(p) for p in net]
        sums = None if often is None else np.cumsum(often)
        last = min(MOST_STEPS, max(STEPS, 40 * n // BATCH))
        for i in range(1, last + 1):
            k = rnd.randint(0, n, BATCH) if often is None else np.minimum(np.searchsorted(sums, rnd.rand(BATCH)), n - 1)
            xb, sb, wb = x[k].copy(), s[k], w[k][:, None]
            for lo, hi in Model._spans():
                xb[rnd.rand(BATCH) < AWAY, lo:hi] = 0.0
            half = BATCH // 2
            xb[:half], sb = Model._mirrored(xb[:half], sb[:half])[0], np.concatenate([sb[:half] * np.array([1.0, -1.0], np.float32), sb[half:]])
            h, out = Model._run(net, xb)
            e = 2 * wb * (out - sb) / BATCH
            back = e.dot(net[2].T) * (1 - h * h)
            grads = [xb.T.dot(back) + hold * net[0], back.sum(0), h.T.dot(e) + hold * net[2], e.sum(0), xb.T.dot(e) + hold * net[4]]
            rate = 0.01 * (1 - 0.95 * i / last)
            for j, g in enumerate(grads):       # Adam
                a[j], b[j] = 0.9 * a[j] + 0.1 * g, 0.99 * b[j] + 0.01 * g * g
                net[j] = (net[j] - rate * (a[j] / (1 - 0.9 ** i)) / (np.sqrt(b[j] / (1 - 0.99 ** i)) + 1e-8)).astype(np.float32)
        return net

    def stick(self, d, without=()):
        """n x (forward, right), -1..1."""
        return self._out(self.net, self._inputs(d, without))


def _name(s):
    import drive_recorder as dr
    return dr.kind(dr.stick_words(float(s[0]), float(s[1]))) if math.hypot(s[0], s[1]) >= MOVES else "wait"


# ------------------------------------------------------------- the test

def test(model, d):
    """How he does on drives that he never learned from, beside the others. {"of", "blocks", "off", "right": {who: share}, ...}, or None."""
    import numpy as np
    import judge
    if not model.ok or moments(d) < LEAST_TESTS:
        return None
    s, names = d["stick"], [_name(a) for a in d["stick"]]
    kinds = sorted(set(names))
    each = np.array([1.0 / names.count(k) for k in names])
    each /= each.sum()

    def score(p, some=None):
        """(share of the moments with the stick CLOSE to the person's, how far off it is), every kind of move counts the same. The names
        of the moves alone would be too easy: with the place known, nearly everybody gets those right."""
        on = np.ones(len(s), bool) if some is None else some
        w = each * on
        if w.sum() <= 0:
            return None
        off = np.hypot(*(p - s).T)
        return round(float((w * (off < CLOSE)).sum() / w.sum()), 3), round(float((w * off).sum() / w.sum()), 3)
    his, plain, same = model.stick(d), arithmetic(d["place"], d["dial"], d["secs"]), np.tile(model.same, (len(s), 1))
    block = d["of"] * 100000 + (d["t"] // RUN_S).astype(int)

    def beats(other):
        gain = each * (np.hypot(*(other - s).T) - np.hypot(*(his - s).T))
        return float(gain.sum()) > 0 and judge._flips([float(gain[block == b].sum()) for b in sorted(set(block.tolist()))]) < judge.CLEAR
    out = {"of": moments(d), "drives": len(set(d["of"].tolist())), "kinds": len(kinds), "blocks": len(set(block.tolist())), "his": score(his), "arithmetic": score(plain), "same": score(same)}
    on = _known(d)
    out["without"] = {}
    for i, (name, _, _) in enumerate(KINDS):
        if on[:, i].sum() >= LEAST_TESTS:
            out["without"][name] = {"with": score(his, on[:, i]), "without": score(model.stick(d, (name,)), on[:, i]), "of": int(on[:, i].sum())}
    out["blind"] = score(model.stick(d, [k[0] for k in KINDS]))
    out["unsafe"] = int(sum(reactions.on_where_he_should_stop(_name(a), b) for a, b in zip(his, names)))
    out["stops"] = int(sum(b == "wait" or b.startswith("drive backward") for b in names))
    out["better"] = {"same": beats(same), "arithmetic": beats(plain)}
    return out


def made_up(stop=lambda: False, rest=0.0):
    """The lessons of sim_drives.py. Made once and kept. None if stopped."""
    import numpy as np
    import sim_drives
    path, mark = os.path.join(DIR, "made_up.npz"), "%d %d %s" % (FORMAT, MADE_UP, simulator.shape())
    try:
        with np.load(path) as z:
            if str(z["stamp"]) == mark:
                return dict((k, z[k]) for k in z.files if k != "stamp")
    except (OSError, IOError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass

    def pause():
        time.sleep(min(0.3, 0.3 * rest))        # between two drives, so that the rest of him isn't slowed down
        return stop()
    many = sim_drives.drives(MADE_UP, 1, pause)
    if many is None:
        return None
    out = join(many)
    if not os.path.isdir(DIR):
        os.makedirs(DIR)
    with open(path + ".tmp", "wb") as h:
        np.savez(h, stamp=mark, **out)
    os.replace(path + ".tmp", path)
    return out


def learn(paths, tests, stop=lambda: False, rest=0.0):
    """Learns anew from all of these drives and takes the test. The result, which is also kept with those before it, or None if stopped."""
    many = [[], []]
    for k, those in enumerate((paths, tests)):
        for p in those:
            got = lessons(p, stop, rest)
            if got is None:
                return None, None
            many[k].append(got)
    a, b = join(many[0]), join(many[1])
    extra = made_up(stop, rest) if moments(a) >= LEAST else None
    if stop():
        return None, None
    m = Model(a, stop, extra)
    if stop():
        return None, None
    res = {"when": int(time.time()), "lessons": moments(a), "drives": len(set(a["of"].tolist())), "tests": moments(b), "need": [LEAST, LEAST_TESTS], "test": test(m, b)}
    if extra is not None and m.ok:
        res["made_up"] = {"lessons": len(extra["t"]), "share": m.made_up}
    res["had"] = dict((name, int(_known(a)[:, i].sum()) if len(a["t"]) else 0) for i, (name, _, _) in enumerate(KINDS))
    return m, res


_APART = []


def learn_apart(paths, tests, stop=lambda: False, rest=0.0):
    """learn() in a process of its own that lets him go first, and that gives its memory back when it is done."""
    import relief
    if not _APART:
        _APART.append(relief.Apart("import goals; goals.work()", 1, 5))        # behind him, but not so far behind that a trainer on all cores leaves it nothing
    got = _APART[0].call((paths, tests, rest, simulator.LENS, simulator.TWO_AHEAD), stop, 6 * 3600.0)
    _APART[0]._kill()
    return got or (None, None)


def work():
    """What that process does. It ends with the one that started it."""
    import cv2
    import relief
    cv2.setNumThreads(1)
    parent = os.getppid()

    def do(job):
        paths, tests, rest, simulator.LENS, simulator.TWO_AHEAD = job
        return learn(paths, tests, lambda: os.getppid() != parent, rest)
    relief.serve(do)


def stamp(paths, tests):
    """Changes when there is something new to learn from."""
    when = lambda p: [round(os.path.getmtime(os.path.join(p, n)), 1) for n in ("log.jsonl", "labels.json") if os.path.exists(os.path.join(p, n))]
    return "%s %08x" % (_mount(), zlib.crc32(json.dumps([[[os.path.basename(p), when(p)] for p in sorted(some)] for some in (paths, tests)]).encode()))


def forget():
    """He starts again. The scores of before stay in a file of their own. What was measured of the drives is still true."""
    if os.path.exists(RESULT):
        os.replace(RESULT, "%s.%s.off" % (RESULT, time.strftime("%Y%m%d-%H%M%S")))


def kept():
    try:
        with open(RESULT) as f:
            return json.load(f)
    except (OSError, IOError, ValueError):
        return {}


def keep(res, mark):
    """The newest result, and the scores of those before it."""
    had = kept()
    past = had.get("past") or []
    if res["test"]:
        past = (past + [{"when": res["when"], "lessons": res["lessons"], "his": res["test"]["his"][0], "arithmetic": res["test"]["arithmetic"][0], "same": res["test"]["same"][0]}])[-60:]
    out = dict(res, stamp=mark, past=past)
    if not os.path.isdir(DIR):
        os.makedirs(DIR)
    with open(RESULT + ".tmp", "w") as f:
        json.dump(out, f)
    os.replace(RESULT + ".tmp", RESULT)
    return out


def words(res):
    """For the page."""
    if not res:
        return ""
    t = res.get("test")
    if not t:
        if res["lessons"] < res["need"][0]:
            return "He needs more drives for this: of %d moments it is known where he got to, and it takes %d from at least two drives." % (res["lessons"], res["need"][0])
        return "Not tested yet: his test drives have %d moments that could be used, and it takes %d." % (res["tests"], res["need"][1])
    pct = lambda v: "%d%%" % round(100 * v[0])
    out = "On %d moments of drives he never learned from, he pushed the stick nearly the way the person did %s of the time. Plain arithmetic: %s. Always the same: %s." % (t["of"], pct(t["his"]), pct(t["arithmetic"]), pct(t["same"]))
    if t["better"]["arithmetic"] and t["better"]["same"]:
        out += " He is clearly better than both."
    elif t["better"]["same"]:
        out += " He has learned something, but isn't clearly better than plain arithmetic yet."
    else:
        out += " That is not clearly better than guessing yet."
    if res.get("made_up"):
        out += " Drives in made-up rooms %s." % ("helped him on real ones, so he learns from those, too" if res["made_up"]["share"] else "were tried as well, but didn't help him on real ones, so they don't count")
    past = res.get("past") or []
    if len(past) > 1:
        out += " Tests before: %s." % ", ".join("%d%%" % round(100 * p["his"]) for p in past[-6:-1])
    if t["unsafe"]:
        out += " %d times of %d he would have driven on where the person stopped or backed up." % (t["unsafe"], t["stops"])
    for name, v in sorted(t["without"].items()):
        out += " Without his %s: %s (with it %s)." % (name, pct(v["without"]), pct(v["with"]))
    missing = [name for name, _, _ in KINDS if not res["had"].get(name)]
    if missing:
        out += " None of the drives he learned from has the %s in it yet." % " or the ".join(missing)
    return out
