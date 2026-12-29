#!/usr/bin/env python3
"""
Which stick gets him there? A small model that learns from every moment of his drives in seconds.

A lesson is: from here he was to get to that place GOAL_S later, so how was the stick pushed in the next second? The place is where he
really was then. That is the truth, and it takes away what no picture can tell: where the person wanted to go. Without it, left and right
around a thing are both good answers, and to learn from that is to learn nothing.

How far he got is measured by the pictures of the drive (eyes.py), and how he turned by the motion sensor where it was recorded.
Never by what the wheels were told: then the question would hold its answer. Where it can't be seen, there is no lesson.

He looks at the place, the speed setting, the camera, the laser scanner and the motion sensor. While he learns, each of these but the
place and the setting is taken away now and then, so that he can still drive when one fails. The tests say how well he does without each.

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
FORMAT = 1
GOAL_S = 3.0
EVERY_S = 0.5           # one lesson for each half second
LONGEST_S = 0.45        # between two rows; a longer gap and what happened isn't known
SEES = 32               # numbers that are left of a picture
PLACE, SCAN = 7, 36
KINDS = (("camera", SEES), ("scanner", SCAN), ("motion sensor", 1))      # each with one number more: whether it is there
AWAY = 0.3              # how often each is taken away while he learns
HIDDEN, STEPS, BATCH = 48, 700, 256
HOLD = (1e-4, 1e-3, 1e-2)
FOLDS = 3
SHARES = (0.0, 0.5, 0.85)               # of what he learns from may be made up, see sim_drives.py
MADE_UP = 60            # drives
LEAST, LEAST_TESTS = 120, 20            # lessons, to begin; and moments of test drives
RUN_S = 5.0             # moments of a drive this close together are one piece of evidence
MOVES = 0.15            # of the stick: less is standing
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


def lessons(path, stop=lambda: False, rest=0.0):
    """What one drive teaches: {"place": n x 3, "dial": n, "stick": n x 2, "look": n x reactions.SIZE, "scan": n x 36, "spin": n, "t": n},
    nan where something wasn't there. Remembered on the SSD, and measured again when it is known better how his camera sits. None: stopped."""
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
    out = dict((k, []) for k in ("place", "dial", "stick", "look", "scan", "spin", "t"))
    data = dr.read_labels(path)
    rows = [] if data["stuck"] else dr.read_log(path)
    went = steps(path, rows, stop, rest) if len(rows) > 5 else []
    if went is None:
        return None
    frames = [r for r in rows if r.get("frame")]
    bumps = [r["t"] for l in data["labels"] if l["frame"] and reactions.SHOCK.search(l["text"]) and not reactions.NOT.search(l["text"]) for r in frames if r["frame"] == l["frame"]]
    last, end = -99.0, 0
    for i, r in enumerate(rows):
        if stop():
            return None
        if not r.get("frame") or r["t"] - last < EVERY_S or any(-0.5 < b - r["t"] < GOAL_S for b in bumps):      # that way was no good example
            continue
        while end < len(rows) and rows[end]["t"] < r["t"] + GOAL_S - 0.01:
            end += 1
        if end >= len(rows):
            break
        there = place(went, i, end)
        now = rows[i:i + 12]
        s, words = dr.main_stick(now, r["t"]), dr.main_move(now, r["t"]) or ""
        if there is None or s is None and words != "wait":
            continue                            # not seen, or he only moved his arms
        seen = dr.views(rows[max(0, i - 12):i + 1], r["t"])
        try:
            v = reactions.look(reactions._read([os.path.join(path, q["frame"]) for q in seen])) if seen else None
        except (OSError, IOError):
            v = None
        scan = r.get("scan")
        out["place"].append(there)
        out["dial"].append(simulator.pace(r.get("dial") or 0))
        out["stick"].append(s or (0.0, 0.0))
        out["look"].append(np.full(reactions.SIZE, np.nan, np.float32) if v is None else v)
        out["scan"].append(scan if scan and len(scan) == SCAN else [np.nan] * SCAN)
        out["spin"].append(np.nan if r.get("spin") is None else r["spin"])
        out["t"].append(r["t"])
        last = r["t"]
    shape = {"place": (-1, 3), "stick": (-1, 2), "look": (-1, reactions.SIZE), "scan": (-1, SCAN)}
    out = dict((k, np.array(v, np.float32).reshape(shape.get(k, (-1,)))) for k, v in out.items())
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


# ------------------------------------------------------------- the others that he has to beat

def arithmetic(place, dial):
    """The stick that leads there in an arc, by the speeds that are set for him."""
    import numpy as np
    r, f, h = place[:, 0], place[:, 1], place[:, 2]
    far, dial = np.hypot(r, f), np.maximum(dial, 0.05)
    way = np.where(f < 0, -1.0, 1.0)
    turn = np.where(far > 0.25, 2 * np.arctan2(r * way, np.abs(f) + 1e-6) * way, h)      # in an arc he ends up turned by twice that angle
    out = np.stack([way * far * (far > 0.1) / (GOAL_S * simulator.size("speed") * dial), turn / (GOAL_S * math.radians(simulator.size("turn")) * dial)], 1)
    return out / np.maximum(1.0, np.abs(out).max(1))[:, None]


# ------------------------------------------------------------- the model

def _known(d):
    """What is there: n x 3, for KINDS."""
    import numpy as np
    return np.stack([~np.isnan(d["look"][:, 0]), ~np.isnan(d["scan"][:, 0]), ~np.isnan(d["spin"])], 1)


def _where(place, dial):
    import numpy as np
    r, f, h = place[:, 0], place[:, 1], place[:, 2]
    far = np.hypot(r, f)
    way = np.where(far > 0.1, far, 1.0)
    return np.stack([r, f, np.where(far > 0.1, r / way, 0.0), np.where(far > 0.1, f / way, 0.0), np.sin(h), 1 - np.cos(h), dial], 1)


class Model(object):
    """d: lessons as join() gives them. made_up: the same from sim_drives.py. How much those count, or whether they do at all, is decided
    on real drives that were left out in turn."""

    def __init__(self, d, stop=lambda: False, made_up=None):
        import numpy as np
        self.ok = False
        n, s = len(d["t"]), d.get("stick")
        if n < LEAST or len(set(d["of"].tolist())) < 2:
            return
        look = d["look"][~np.isnan(d["look"][:, 0])]
        self.mean = look.mean(0) if len(look) else np.zeros(reactions.SIZE, np.float32)
        some = (look - self.mean)[::1 + len(look) // 2000]
        axes = np.linalg.svd(some, full_matrices=False)[2][:SEES] if len(some) > SEES else np.zeros((0, reactions.SIZE))
        self.axes = np.zeros((SEES, reactions.SIZE), np.float32)
        self.axes[:len(axes)] = axes
        self.size = np.ones(SEES, np.float32)
        if len(axes):
            self.size = np.maximum(1e-3, some.dot(self.axes.T).std(0)).astype(np.float32)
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
        self.moments, self.ok = n, True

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
        for i, (name, _) in enumerate(KINDS):
            if name in without:
                on[:, i] = 0.0
        look = np.nan_to_num(d["look"] - self.mean).dot(self.axes.T) / self.size / 2.0
        far = np.nan_to_num(d["scan"]) / 100.0
        near = np.where(far > 0.05, 1.0 / np.maximum(0.3, far), 0.0)
        spin = np.nan_to_num(d["spin"])[:, None] / 45.0
        parts = [_where(d["place"], d["dial"])]
        for i, p in enumerate((look, near, spin)):
            parts += [np.clip(p, -4, 4) * on[:, i:i + 1], on[:, i:i + 1]]
        return np.concatenate(parts, 1).astype(np.float32)

    @staticmethod
    def _spans():
        out, at = [], PLACE
        for _, n in KINDS:
            out.append((at, at + n + 1))
            at += n + 1
        return out

    @staticmethod
    def _mirrored(x, s):
        """The same the other way around: to the left what was to the right. The picture can't be turned around here, so it is left out."""
        import numpy as np
        x, (look, scan, spin) = x.copy(), Model._spans()
        x[:, [0, 2, 4]] *= -1
        x[:, look[0]:look[1]] = 0
        x[:, scan[0]:scan[1] - 1] = x[:, scan[0]:scan[1] - 1][:, [(-k) % SCAN for k in range(SCAN)]]
        x[:, spin[0]] *= -1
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
        for i in range(1, STEPS + 1):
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
            rate = 0.01 * (1 - 0.95 * i / STEPS)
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
    if not model.ok or len(d["t"]) < LEAST_TESTS:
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
    his, plain, same = model.stick(d), arithmetic(d["place"], d["dial"]), np.tile(model.same, (len(s), 1))
    block = d["of"] * 100000 + (d["t"] // RUN_S).astype(int)

    def beats(other):
        gain = each * (np.hypot(*(other - s).T) - np.hypot(*(his - s).T))
        return float(gain.sum()) > 0 and judge._flips([float(gain[block == b].sum()) for b in sorted(set(block.tolist()))]) < judge.CLEAR
    out = {"of": len(s), "drives": len(set(d["of"].tolist())), "kinds": len(kinds), "blocks": len(set(block.tolist())), "his": score(his), "arithmetic": score(plain), "same": score(same)}
    on = _known(d)
    out["without"] = {}
    for i, (name, _) in enumerate(KINDS):
        if on[:, i].sum() >= LEAST_TESTS:
            out["without"][name] = {"with": score(his, on[:, i]), "without": score(model.stick(d, (name,)), on[:, i]), "of": int(on[:, i].sum())}
    out["blind"] = score(model.stick(d, [k for k, _ in KINDS]))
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
    extra = made_up(stop, rest) if len(a["t"]) >= LEAST else None
    if stop():
        return None, None
    m = Model(a, stop, extra)
    if stop():
        return None, None
    res = {"when": int(time.time()), "lessons": len(a["t"]), "drives": len(set(a["of"].tolist())), "tests": len(b["t"]), "need": [LEAST, LEAST_TESTS], "test": test(m, b)}
    if extra is not None and m.ok:
        res["made_up"] = {"lessons": len(extra["t"]), "share": m.made_up}
    res["had"] = dict((name, int(_known(a)[:, i].sum()) if len(a["t"]) else 0) for i, (name, _) in enumerate(KINDS))
    return m, res


def stamp(paths, tests):
    """Changes when there is something new to learn from."""
    when = lambda p: [round(os.path.getmtime(os.path.join(p, n)), 1) for n in ("log.jsonl", "labels.json") if os.path.exists(os.path.join(p, n))]
    return "%s %08x" % (_mount(), zlib.crc32(json.dumps([[[os.path.basename(p), when(p)] for p in sorted(some)] for some in (paths, tests)]).encode()))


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
            return "He needs more drives for this: %d moments could be used so far, and it takes %d from at least two drives." % (res["lessons"], res["need"][0])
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
    missing = [name for name, _ in KINDS if not res["had"].get(name)]
    if missing:
        out += " None of the drives he learned from has the %s in it yet." % " or the ".join(missing)
    return out
