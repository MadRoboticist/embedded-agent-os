#!/usr/bin/env python3
"""
What a moment of a drive looks like, in a few hundred numbers, whatever the light: the shapes in the view and what moved in the last second.

His reflexes are the small model of goals.py. It learns from every moment of his drives and answers in milliseconds, where the big model needs an
hour for a few dozen moments and seconds for each answer. Nothing here moves him.
"""
import os
import re

import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "driving", "reflexes")
DARK = 4.0                      # so little contrast is a covered lens or darkness
W, H = 16, 12
SIZE = 2 * W * H + 48 * 7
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


def on_where_he_should_stop(said, right):
    return said.startswith("drive forward") and (right == "wait" or right.startswith("drive backward"))
