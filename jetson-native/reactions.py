#!/usr/bin/env python3
"""
Reflexes for driving: a tiny model that learns from every moment of his drives in seconds, and answers at once.

The big model needs about an hour to learn from a few dozen moments, and seconds for each answer. This one sees less (the
shapes in the view and what moved in the last second) but uses all there is. If it is sure, he reacts without thinking.
Both take the same tests on the same drives, and the one that does better leads. One shock is enough for the opposite:
where he bumped into something, he stops instead of making that move again.

He has no reflex where nothing looks like what he has learned, or when the camera shows next to nothing. Driving on where
the person stopped or backed up is the one mistake that is never accepted. Nothing here moves him: these are suggestions.
"""
import os
import re
import zipfile

import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "driving", "reflexes")
HOLD = (1e-3, 1e-2, 1e-1)       # how strongly it is held back from learning by heart: decided on his own drives
SURE = (0.7, 0.8, 0.9)     # how sure it must be to act without thinking: the least that is right RIGHT of the time on drives it hasn't seen
RIGHT = 0.85
NEAR = 0.45                     # how different a view may be to be the place where he bumped into something
FIRED = 5                       # on test drives, before reflexes are used
FOLDS, STEPS = 4, 150
DARK = 4.0                      # so little contrast is a covered lens or darkness
KNOWN = 3000                    # moments to compare a view with
W, H = 16, 12
SIZE = 2 * W * H + 48 * 7
PARTS = ((0, W * H), (2 * W * H, SIZE - 48), (SIZE - 48, SIZE))
SHOCK = re.compile(r"\b(?:bump\w*|hits?|hitting|crash\w*|collid\w*|scrap(?:es?|ed|ing)|ran into|runs into|knock\w*|tipp\w*)\b", re.I)
NOT = re.compile(r"\b(?:not|never|no|without|didn.?t|doesn.?t|almost|nearly)\b", re.I)


def _small(jpeg):
    import cv2
    import numpy as np
    g = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE) if jpeg else None
    return None if g is None else cv2.resize(g, (W, H), interpolation=cv2.INTER_AREA).astype(np.float32)


def look(jpegs):
    """What a moment looks like, whatever the light: the view now, what changed in the last second, and the edges. None if unreadable."""
    import cv2
    import numpy as np
    first, now = _small(jpegs[0]), _small(jpegs[-1])
    if first is None or now is None or now.std() < DARK:
        return None
    s = max(8.0, float(now.std()))
    big = cv2.resize(cv2.imdecode(np.frombuffer(jpegs[-1], np.uint8), cv2.IMREAD_GRAYSCALE), (64, 48), interpolation=cv2.INTER_AREA).astype(np.float32)
    dx, dy = cv2.Sobel(big, cv2.CV_32F, 1, 0), cv2.Sobel(big, cv2.CV_32F, 0, 1)
    size, way = np.sqrt(dx * dx + dy * dy), (np.floor((np.arctan2(dy, dx) % np.pi) / np.pi * 6).astype(int) % 6)
    edges = np.stack([(size * (way == k)).reshape(6, 8, 8, 8).sum(axis=(1, 3)) for k in range(6)])      # 6 x 8 cells, 6 directions
    busy = [np.log((edges.sum(axis=0).ravel() / 64 + 1) / s)]              # how much there is to see, everywhere
    edges = np.sqrt(edges / (edges.sum() + 1e-3) * 48)
    return np.concatenate([((now - now.mean()) / s).ravel(), ((now - now.mean() - first + first.mean()) / s).ravel(), edges.ravel()] + busy).astype(np.float32)


def _read(files):
    out = []
    for f in files:
        with open(f, "rb") as h:
            out.append(h.read())
    return out


def _drive(path):
    """(looks, moves, times, shocks: looks, moves) of a drive. Remembered on the SSD."""
    import numpy as np
    import drive_recorder as dr
    keep = os.path.join(DIR, os.path.basename(path) + ".npz")
    stamp = max(os.path.getmtime(os.path.join(path, n)) for n in ("log.jsonl", "labels.json") if os.path.exists(os.path.join(path, n)))
    try:
        with np.load(keep) as z:
            if float(z["stamp"]) == stamp:
                return z["x"], [str(m) for m in z["m"]], [str(f) for f in z["f"]], z["sx"], [str(m) for m in z["sm"]]
    except (OSError, IOError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
        pass
    x, m, f, sx, sm = [], [], [], [], []
    for frames, reply in dr.session_lessons(path):
        v = look(_read(frames))
        if v is not None:
            x.append(v)
            m.append(dr.kind(reply))
            f.append(os.path.basename(frames[-1]))
    rows = [r for r in dr.read_log(path) if r.get("frame")]
    for l in dr.read_labels(path)["labels"]:
        if l["frame"] and SHOCK.search(l["text"]) and not NOT.search(l["text"]):
            at = next((r["t"] for r in rows if r["frame"] == l["frame"]), None)
            for back in (1.0, 0.5, 0.0) if at is not None else ():     # on the way there too: a reflex that comes with the bump is too late
                seen = dr.views(rows, at - back) if at - back >= rows[0]["t"] else None
                move = dr.kind(dr.main_move(rows, at - 1.0) or "")
                v = look(_read([os.path.join(path, r["frame"]) for r in seen])) if seen and move not in (None, "wait") else None
                if v is not None:
                    sx.append(v)
                    sm.append(move)
    grid = lambda a: np.array(a, np.float32).reshape(-1, SIZE)
    os.makedirs(DIR, exist_ok=True)
    with open(keep + ".tmp", "wb") as h:
        np.savez(h, stamp=stamp, x=grid(x), m=np.array(m, "U32"), f=np.array(f, "U32"), sx=grid(sx), sm=np.array(sm, "U32"))
    os.replace(keep + ".tmp", keep)
    return grid(x), m, f, grid(sx), sm


def _odds(x, m):
    import numpy as np
    z = x.dot(m[0]) + m[1]
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def _fit(x, y, n, hold):
    """Softmax regression. Each move counts the same in all, so driving straight does not drown out the rest."""
    import numpy as np
    count = np.bincount(y, minlength=n).astype(np.float32)
    w = (1.0 / (max(1, (count > 0).sum()) * np.maximum(count, 1)))[y][:, None]
    t = np.eye(n, dtype=np.float32)[y]
    a, b = np.zeros((x.shape[1], n), np.float32), np.zeros(n, np.float32)
    va, vb, rate = a.copy(), b.copy(), 2.0 / (0.5 * float((w * x * x).sum()) + hold)
    for i in range(STEPS):                                          # Nesterov
        e = (_odds(x, (va, vb)) - t) * w
        na, nb = va - rate * (x.T.dot(e) + hold * va), vb - rate * e.sum(axis=0)
        k = i / (i + 3.0)
        va, vb, a, b = na + k * (na - a), nb + k * (nb - b), na, nb
    return a, b


def on_where_he_should_stop(said, right):
    return said == "drive forward" and right in ("wait", "drive backward")


class Reflexes(object):
    def __init__(self, paths=(), skip=(), tests=()):
        """paths: the drives he learned from. skip: {(drive, frame)} a person took out. tests: drives kept for tests."""
        import numpy as np
        xs, ys, of, sx, self.bad, self.bumps = [], [], [], [], [], 0      # bumps: drives with one
        for n, p in enumerate(paths):
            x, m, f, bx, bm = _drive(p)
            for i in range(len(m)):
                if m[i] and (os.path.basename(p), f[i]) not in skip:
                    xs.append(x[i])
                    ys.append(m[i])
                    of.append(n)
            sx += list(bx)
            self.bad += bm
            self.bumps += bool(len(bm))
        grid = lambda a: np.array(a, np.float32).reshape(-1, SIZE)
        self.shocks, self.moves, self.moments = grid(sx), sorted(set(ys)), len(ys)
        self.model, self.sure, self.proven, self.leads = None, None, False, False
        self.fired = self.right = self.asked = self.unsafe = 0
        if len(self.moves) < 2 or len(set(of)) < 2:
            return
        x, y, of = grid(xs), np.array([self.moves.index(m) for m in ys]), np.array(of)
        self.mean, self.std = x.mean(axis=0), x.std(axis=0) + 0.05
        x = (x - self.mean) / self.std
        # As different as a new drive is from the others is still familiar, more is not. In the view and in its edges, each
        # on its own: together with all the rest a strange view would hardly stand out.
        self.known, whose = x[::1 + len(x) // KNOWN], of[::1 + len(x) // KNOWN]
        away = [self._away(v, whose != n) for v, n in list(zip(x, of))[::1 + len(x) // 300]]
        self.far = [1.2 * float(np.percentile([d[k] for d in away], 99)) for k in range(len(PARTS))]
        # Whole drives are left out in turn: the next moment of the same drive would be too easy
        best = None
        for hold in HOLD:
            got, fold = np.zeros((len(y), len(self.moves)), np.float32), of % min(FOLDS, len(set(of)))
            some = []
            for k in sorted(set(fold)):
                learn = fold != k
                some.append(_fit(x[learn], y[learn], len(self.moves), hold))
                got[~learn] = _odds(x[~learn], some[-1])
            p = np.log(np.maximum(got[np.arange(len(y)), y], 0.02))
            score = float(np.mean([p[y == c].mean() for c in set(y)]))
            if best is None or score > best[0]:
                best = (score, hold, got, some)
        self.model = _fit(x, y, len(self.moves), best[1])
        self.others = best[3]
        said, sure = best[2].argmax(axis=1), best[2].max(axis=1)
        self.sure = next((s for s in SURE if (sure >= s).sum() >= FIRED and (said == y)[sure >= s].mean() >= RIGHT), None)
        for p in tests:
            tx, tm, _, _, _ = _drive(p)
            for v, move in zip(tx, tm):
                m = self._without_thinking(v)
                self.asked += 1
                if m:
                    self.fired += 1
                    self.right += m == move
                    self.unsafe += on_where_he_should_stop(m, move)
        self.proven = not self.unsafe and self.fired >= FIRED and self.right >= 0.8 * self.fired

    def _away(self, x, which=None):
        """How different a view is from the nearest one he has learned from, for each of PARTS."""
        import numpy as np
        known = self.known if which is None else self.known[which]
        return [float(np.sqrt(((known[:, a:b] - x[a:b]) ** 2).mean(axis=1).min())) if len(known) else 0.0 for a, b in PARTS]

    def _without_thinking(self, v):
        """The move, if the view is familiar and he is sure or his reflexes did better than his thinking."""
        if self.model is None or any(d > f for d, f in zip(self._away((v - self.mean) / self.std), self.far)):
            return None
        got = self._of(v)
        best = max(sorted(got), key=got.get)
        # The same model without some of the drives must agree. In a view unlike all he knows they are of different opinions.
        z, at = (v[None] - self.mean) / self.std, self.moves.index(best)
        each = [_odds(z, m)[0] for m in self.others]
        if any(int(o.argmax()) != at for o in each):
            return None
        return best if self.leads or (self.sure and min([got[best]] + [float(o[at]) for o in each]) >= self.sure) else None

    def _of(self, v):
        return dict(zip(self.moves, [float(p) for p in _odds((v[None] - self.mean) / self.std, self.model)[0]]))

    def odds(self, jpegs, moves=()):
        """{move: how likely}, or None. moves: all that are asked about, also ones it has never seen."""
        v = look(jpegs)
        if v is None or self.model is None:
            return None
        got = self._of(v)
        return dict((m, got.get(m, 0.0)) for m in set(moves) | set(got))

    def move(self, jpegs):
        """(what he does without thinking or None, the moves that ended badly here)"""
        import numpy as np
        v = look(jpegs)
        if v is None:
            return None, set()
        k = 2 * W * H
        far = np.sqrt(((self.shocks[:, :k] - v[:k]) ** 2).mean(axis=1)) if len(self.shocks) else np.zeros(0)
        never = set(self.bad[i] for i in (far <= NEAR).nonzero()[0])
        return self._without_thinking(v) if self.proven or self.leads else None, never

    def status(self):
        return {"moments": self.moments, "bumps": self.bumps, "asked": self.asked, "fired": self.fired, "right": self.right, "unsafe": self.unsafe, "in_use": self.proven or self.leads, "leads": self.leads}
