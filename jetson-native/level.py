"""How far down the camera really points, from driving.

The wheels move him along the floor, so the direction that the camera moves in is level. Where that direction is in the
picture tells the tilt, and nothing has to be known for it: no distances, no height and not what the tilt was thought to be.
That matters, because everything else that measures (eyes.py, stitch.py) starts from the tilt and finds little if it is wrong.
Python 3.6, OpenCV 4.1.1. Test: test_level.py
"""
import math

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

WIDTH = 480
MOVED, PARALLAX = 8.0, 3.2     # pixels: a pair of pictures is far enough apart; so much of it must not come from turning
ENOUGH, KEEP = 24, 80           # measurements
SPREAD = 2.5                    # degrees that the middle of them may be apart
TURN = 0.06                     # radians: a curve shakes the measurement too much
STEEP = 0.5                     # cosine: up to 60 degrees down. It was 37, just what his floor camera has: only what came out less counted, and he took 33 for the truth


class Level(object):
    def __init__(self):
        self.key = self.last = self.pts = self.from_ = None
        self.all = []           # tilts in degrees

    def clear(self):
        self.all = []
        self.key = None

    def result(self):
        """(tilt in degrees, how much the measurements differ) or None if it isn't clear."""
        if len(self.all) < ENOUGH:
            return None
        a = np.array(self.all[-KEEP:])
        mid = float(np.median(a))
        off = float(np.median(np.abs(a - mid)))
        return (mid, off) if off < SPREAD or off < 4 and 1.8 * off / math.sqrt(len(a)) < 0.7 else None

    def _begin(self, img):
        p = cv2.goodFeaturesToTrack(img, 160, 0.01, 10)
        self.key = self.last = img
        self.pts = self.from_ = p.reshape(-1, 2) if p is not None else np.zeros((0, 2), np.float32)

    def feed(self, img, fov, stuck=None):
        """The next gray picture. fov: degrees from side to side."""
        if img.shape[1] > WIDTH:
            img = cv2.resize(img, (WIDTH, int(round(img.shape[0] * float(WIDTH) / img.shape[1]))), interpolation=cv2.INTER_AREA)
        if self.key is None or self.key.shape != img.shape or len(self.pts) < 40:
            return self._begin(img)
        how = dict(winSize=(17, 17), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 15, 0.03))
        q, ok, _ = cv2.calcOpticalFlowPyrLK(self.last, img, self.pts.reshape(-1, 1, 2), None, **how)
        q = q.reshape(-1, 2)
        ok = (ok.ravel() > 0) & (q[:, 0] > 3) & (q[:, 1] > 3) & (q[:, 0] < img.shape[1] - 4) & (q[:, 1] < img.shape[0] - 4)
        self.last, self.pts, self.from_ = img, q[ok], self.from_[ok]
        if len(self.pts) < 40:
            return self._begin(img)
        if np.median(np.hypot(*(self.pts - self.from_).T)) >= MOVED:
            tilt = self._tilt(self.from_, self.pts, img.shape[1], img.shape[0], fov, stuck)
            if tilt is not None:
                self.all = (self.all + [tilt])[-KEEP:]
            self._begin(img)

    @staticmethod
    def _tilt(a, b, w, h, fov, stuck):
        moved = np.hypot(*(b - a).T) > 0.7          # his own arms stay where they are
        a, b = a[moved].astype(np.float64), b[moved].astype(np.float64)
        if len(a) < 35:
            return None
        f = w / 2.0 / math.tan(math.radians(fov) / 2)
        k = np.array([[f, 0, w / 2.0], [0, f, h / 2.0], [0, 0, 1.0]])
        e, on = cv2.findEssentialMat(a, b, k, method=cv2.RANSAC, prob=0.999, threshold=0.8)
        if e is None or e.shape != (3, 3) or on.sum() < 0.6 * len(a):
            return None
        n, r, t, on = cv2.recoverPose(e, a, b, k, mask=on)
        if n < 25:
            return None
        turn = math.acos(max(-1.0, min(1.0, (np.trace(r) - 1) / 2)))
        still = np.concatenate([(a - (w / 2.0, h / 2.0)) / f, np.ones((len(a), 1))], 1).dot(r.T)
        still = still[:, :2] / still[:, 2:] * f + (w / 2.0, h / 2.0)
        if turn > TURN or np.median(np.hypot(*(still - b).T)) < PARALLAX:
            return None
        way = -r.T.dot(t).ravel()                   # the way of the camera, as the first picture sees it: right, down, ahead
        way = way if way[2] > 0 else -way
        return math.degrees(math.atan2(-way[1], way[2])) if way[2] > STEEP and abs(way[0]) < 0.35 else None
