"""Find faces in a picture, and turn each into 128 numbers that are alike for pictures of the same person.

Both networks run on the processor through OpenCV, so nothing leaves the robot:
  faces/yunet_tx1.onnx   finds faces and five points on each. YuNet from github.com/opencv/opencv_zoo, MIT license.
                         Its last layers, which OpenCV 4.1.1 can't read, are cut off and done in find() instead.
  SFace, 37 MB, same place, Apache 2.0 license: fetched once, see faces.py.
Python 3.6 and OpenCV 4.1.1 compatible.
"""
import os

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

FINDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "faces", "yunet_tx1.onnx")
WIDTH = 640                     # pictures are made this wide to find faces in
STEPS = (8, 16, 32)
OUT = [kind + str(s) for kind in ("cls", "obj", "box", "pts") for s in STEPS]
# where the eyes, the nose and the corners of the mouth belong in the 112 x 112 picture that SFace was made for
SPOTS = ((38.2946, 51.6963), (73.5318, 51.5014), (56.0252, 71.7366), (41.5493, 92.3655), (70.7299, 92.2041))


class Face(object):
    """box: x, y, w, h and points: right eye, left eye, nose, mouth corners, all in pixels of the whole picture."""
    def __init__(self, box, points, score):
        self.box, self.points, self.score = box, points, score

    def aside(self):
        """0: looks straight at the camera. 0.5 and more: turned well away."""
        right, left, nose = self.points[0], self.points[1], self.points[2]
        along = left - right
        apart = float(np.hypot(*along)) or 1.0
        return abs(float(np.dot(nose - (right + left) / 2.0, along)) / apart / apart)


def crop(img, face):
    """The face upright, 112 x 112."""
    src, dst = np.asarray(face.points, np.float64), np.array(SPOTS, np.float64)
    a, b = src - src.mean(0), dst - dst.mean(0)
    u, s, vt = np.linalg.svd(b.T.dot(a) / 5)
    d = np.array([1.0, -1.0 if np.linalg.det(u) * np.linalg.det(vt) < 0 else 1.0])
    r = (u * d).dot(vt)
    scale = (s * d).sum() / ((a ** 2).sum() / 5)
    m = np.zeros((2, 3))
    m[:, :2] = scale * r
    m[:, 2] = dst.mean(0) - scale * r.dot(src.mean(0))
    return cv2.warpAffine(img, m, (112, 112), flags=cv2.INTER_LINEAR)


class Nets(object):
    def __init__(self, knower):
        self.finders = {}       # OpenCV 4.1.1 can't change the size of a network that has run
        self.knower = cv2.dnn.readNetFromONNX(knower) if knower else None

    def find(self, img, least=0.8):
        """The faces in a BGR picture, the largest first."""
        h, w = img.shape[:2]
        k = min(1.0, float(WIDTH) / max(h, w))
        small = cv2.resize(img, (int(round(w * k)), int(round(h * k))), interpolation=cv2.INTER_AREA) if k < 1 else img
        sh, sw = small.shape[:2]
        full = np.zeros(((sh + 31) // 32 * 32, (sw + 31) // 32 * 32, 3), np.uint8)
        full[:sh, :sw] = small
        finder = self.finders.get(full.shape)
        if finder is None:
            if len(self.finders) >= 3:
                self.finders.clear()
            finder = self.finders[full.shape] = cv2.dnn.readNetFromONNX(FINDER)
        finder.setInput(cv2.dnn.blobFromImage(full))
        out = dict(zip(OUT, finder.forward(OUT)))
        boxes, points, scores = [], [], []
        for s in STEPS:
            on = lambda v: 1.0 / (1.0 + np.exp(-np.clip(v[0, 0], -50, 50)))
            sure = np.sqrt(on(out["cls%d" % s]) * on(out["obj%d" % s]))
            for r, c in zip(*np.where(sure >= least)):
                b, p = out["box%d" % s][0, :, r, c], out["pts%d" % s][0, :, r, c]
                bw, bh = float(np.exp(b[2])) * s, float(np.exp(b[3])) * s
                boxes.append([(c + float(b[0])) * s - bw / 2, (r + float(b[1])) * s - bh / 2, bw, bh])
                points.append((p.reshape(5, 2) + (c, r)) * s)
                scores.append(float(sure[r, c]))
        keep = cv2.dnn.NMSBoxes(boxes, scores, least, 0.3) if boxes else []
        found = [Face([v / k for v in boxes[i]], points[i] / k, scores[i]) for i in np.array(keep).reshape(-1)]
        return sorted(found, key=lambda f: -f.box[2] * f.box[3])

    def numbers(self, img, face):
        """What makes this face different, as a vector of length 1. Two of them multiplied say how alike they are."""
        self.knower.setInput(cv2.dnn.blobFromImage(crop(img, face), 1.0, (112, 112), (0, 0, 0), True, False))
        v = self.knower.forward().reshape(-1).astype(np.float64)
        return v / (np.linalg.norm(v) or 1.0)
