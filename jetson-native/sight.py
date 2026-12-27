#!/usr/bin/env python3
"""Knowing things on his map again by sight, with nothing but the TX1.

When somebody or an API he was told to ask has named a thing and shown where it is in a picture, he keeps
the small details in that part of the picture (ORB points). Later he looks for the same details in what his
camera shows. Enough of them in the same arrangement mean that it is that very thing, and where. A plain
wall or something that has changed gives too few, and then he says nothing: he does not guess.

Kept in sight.json, up to VIEWS pictures' worth of details for each thing; no pictures. Test: test_sight.py"""
import base64
import json
import os
import threading

import simulator

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

PATH = os.path.join(simulator.ROOT, "sight.json")
WIDTH = 640
VIEWS, MOST = 5, 160            # views of a thing, details in a view
LEAST, SURE = 14, 0.75          # details that must agree; how much better the best match is than the next
KNOWN = 40                      # so many agree: this view is as good as the one he has


def picture(jpeg):
    """The gray picture he compares, or None."""
    if cv2 is None or not jpeg:
        return None
    img = cv2.imdecode(np.frombuffer(bytes(jpeg), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    k = WIDTH / float(img.shape[1])
    return img if abs(k - 1) < 0.01 else cv2.resize(img, (WIDTH, int(round(img.shape[0] * k))), interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)


class Sight(object):
    def __init__(self):
        self._lock = threading.RLock()
        self.load_from(PATH)

    def load_from(self, path):
        self.views = {}         # id of a thing: [(places in the picture, details, box in the picture)]
        try:
            with open(path) as f:
                for i, got in json.load(f).items():
                    self.views[int(i)] = [(np.array(v["at"], np.float32), np.frombuffer(base64.b64decode(v["what"]), np.uint8).reshape(-1, 32).copy(), v["box"]) for v in got]
        except (OSError, IOError):
            pass
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            print("[sight] sight.json could not be read: %s" % e)
            self.views = {}

    def _save(self):
        self.save_to(PATH)

    def save_to(self, path):
        data = dict((str(i), [{"at": [[round(float(a), 1) for a in p] for p in at], "what": base64.b64encode(what.tobytes()).decode(), "box": [round(float(b), 1) for b in box]}
                              for at, what, box in views]) for i, views in self.views.items())
        with open(path + ".tmp", "w") as f:
            json.dump(data, f)
        os.replace(path + ".tmp", path)

    @staticmethod
    def _details(img, most, part=None):
        mask = None
        if part is not None:
            mask = np.zeros(img.shape[:2], np.uint8)
            x0, y0, x1, y1 = [int(max(0, v)) for v in part]
            mask[y0:y1, x0:x1] = 255
        at, what = cv2.ORB_create(nfeatures=most, fastThreshold=12).detectAndCompute(img, mask)
        return np.array([p.pt for p in at], np.float32).reshape(-1, 2), what

    @staticmethod
    def on():
        return cv2 is not None

    def knows(self, i):
        return len(self.views.get(i, ()))

    def learn(self, i, img, box):
        """Remember how thing i looks. box: percent of the picture. False if there is too little to remember, or he knows this view."""
        if cv2 is None or img is None:
            return False
        h, w = img.shape[:2]
        px = [min(100.0, max(0.0, float(b))) / 100 * s for b, s in zip(box, (w, h, w, h))]
        if px[2] - px[0] < 24 or px[3] - px[1] < 24:
            return False
        at, what = self._details(img, MOST, px)
        if what is None or len(at) < LEAST + 6:
            return False
        with self._lock:
            views = self.views.get(i, [])
            if any((self._match(v, at, what) or (0,))[0] >= min(KNOWN, 0.5 * len(at)) for v in views):
                return False
            self.views[i] = (views + [(at, what, px)])[-VIEWS:]
            self._save()
        return True

    @staticmethod
    def _match(view, at, what):
        """(how many details agree, box in pixels) or None."""
        got = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(view[1], what, k=2)
        good = [m[0] for m in got if len(m) == 2 and m[0].distance < SURE * m[1].distance and m[0].distance < 64]
        if len(good) < LEAST:
            return None
        a, b = view[0][[m.queryIdx for m in good]], at[[m.trainIdx for m in good]]
        how, fits = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=6.0)
        if how is None:
            return None
        n = len(set(tuple(p) for p, ok in zip(b.round().tolist(), fits.ravel()) if ok))      # each place once
        size, lean = float(np.hypot(how[0, 0], how[1, 0])), abs(float(np.arctan2(how[1, 0], how[0, 0])))
        if n < LEAST or n < 0.4 * len(good) or not 0.35 < size < 2.8 or lean > 0.35:
            return None
        x0, y0, x1, y1 = view[2]
        c = np.array([[x, y, 1.0] for x in (x0, x1) for y in (y0, y1)]).dot(how.T)
        return n, [c[:, 0].min(), c[:, 1].min(), c[:, 0].max(), c[:, 1].max()]

    def find(self, img, ids=None):
        """[(id, how many details agree, box in percent)] for the things in this picture, the surest first."""
        if cv2 is None or img is None or not self.views:
            return []
        h, w = img.shape[:2]
        at, what = self._details(img, 1200)
        if what is None or len(at) < LEAST:
            return []
        with self._lock:
            todo = [(i, list(v)) for i, v in self.views.items() if ids is None or i in ids]
        out = []
        for i, views in todo:
            best = max([m for m in (self._match(v, at, what) for v in views) if m] or [None], key=lambda m: m[0] if m else 0)
            if best:
                box = [min(100.0, max(0.0, 100.0 * b / s)) for b, s in zip(best[1], (w, h, w, h))]
                if box[2] - box[0] > 1 and box[3] - box[1] > 1:
                    out.append((i, best[0], box))
        return sorted(out, key=lambda o: -o[1])

    def keep(self, ids):
        """Forget the things that are no longer on the map."""
        with self._lock:
            gone = [i for i in self.views if i not in ids]
            for i in gone:
                del self.views[i]
            if gone:
                self._save()
