#!/usr/bin/env python3
"""What he believes about the world around him: a small map of things, walls and himself.

It is built from three sources, and each belief keeps how sure he is:
  detector   the boxes of the on-board detector (free, whenever it runs)
  look       one camera picture shown to the chosen API, only when asked for, or after he has moved if
             "look after moving" is on. The API names things and marks them in the picture. Where they
             stand is computed here from the camera's height, tilt and angle, because models are bad at
             distances; their own guess counts little and is corrected by what the operator said before
  told       corrections. They win over everything, and things in told places tell him where he is

Between looks he keeps track of himself from the wheel commands, which drifts, so `err` grows.
Saved in awareness.json. Metres and radians, x right, y forward, heading 0 along y and growing to the
right, from where he stood when the map began. The page draws it, simulator.py can practice in it, and
chat() answers and takes corrections in words.
"""
import json
import math
import os
import re
import threading
import time

import eyes
import lidar
import near
import simulator

PATH = os.path.join(simulator.ROOT, "awareness.json")
FOOT = simulator.FOOT
MAX_THINGS = 80
MAX_WALLS = 24
REACH_M = 9.0                   # nothing is believed to be farther away
MOVERS = ("person", "man", "woman", "child", "dog", "cat")
MOVER_S = 45.0                  # they are forgotten after this
ONCE_S = 600.0                 # what only the detector saw, and hardly, is forgotten after this
LOOK_GAP_S = 20.0               # least time between looks of his own
SAME = {"sofa": "couch", "settee": "couch", "loveseat": "couch", "television": "tv", "tv monitor": "tv", "tvmonitor": "tv", "monitor": "tv",
        "dining table": "table", "diningtable": "table", "coffee table": "table", "desk": "table", "potted plant": "plant", "pottedplant": "plant",
        "cardboard box": "box", "bookshelf": "shelf", "bookcase": "shelf", "man": "person", "woman": "person", "human": "person", "office chair": "chair"}
WIDE = {"couch": 1.9, "bed": 1.5, "table": 1.2, "door": 0.85, "shelf": 0.9, "tv": 1.0}
# depth in metres when nothing says otherwise
DEPTH = {"couch": 0.9, "bed": 2.0, "table": 0.7, "chair": 0.5, "shelf": 0.35, "tv": 0.1, "door": 0.08, "window": 0.08, "person": 0.35, "refrigerator": 0.75}
SYSTEM = (
    "You help a wheeled robot map the room from one picture of its camera. Answer with one JSON object only: "
    "{\"things\": [{\"name\": \"couch\", \"box\": [x1, y1, x2, y2], \"on_floor\": true, \"distance_ft\": 6, \"depth_ft\": 3, \"sure\": 0.9}], "
    "\"walls\": [{\"from\": [x, y], \"to\": [x, y]}]}. "
    "All picture positions are percent of the width and height, 0,0 is the top left. A box is tight around the whole thing. "
    "on_floor is true only if its lowest edge in the picture is where it stands on the floor. distance_ft is your best guess of the distance from the camera. "
    "A wall is the straight line where it meets the floor, from its left to its right visible end; leave out walls whose lower edge is hidden. "
    "List only what you really see: furniture, doors, boxes, people, appliances and other things a robot must know of or could bump into, at most 20. "
    "Leave out parts of the robot itself, such as green metal arms, a green basket, a gray steel post, or a tray with a circuit board and antennas, at the edges. Use short common names.")


def _turned(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _name(text):
    text = re.sub(r"[^a-z0-9 '-]", " ", str(text or "").lower())
    return re.sub(r"\s+", " ", re.sub(r"^(?:the|a|an|my|your|some)\s+", "", text.strip())).strip()[:40]


def _same(a, b):
    a, b = SAME.get(a, a), SAME.get(b, b)
    return a == b or a.split(" ")[-1] == b.split(" ")[-1]


def _num(v, lo, hi):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return v if lo <= v <= hi else None


def jpeg_shape(jpeg):
    """height / width, or 0.75 if it can't be read."""
    i = 2
    while jpeg and i + 9 < len(jpeg) and bytearray(jpeg[i:i + 1])[0] == 0xFF:
        b = bytearray(jpeg[i:i + 9])
        if 0xC0 <= b[1] <= 0xCF and b[1] not in (0xC4, 0xC8, 0xCC):
            w = b[7] * 256 + b[8]
            return (b[5] * 256 + b[6]) / float(w) if w else 0.75
        i += 2 + b[2] * 256 + b[3]
    return 0.75


class Awareness(object):
    def __init__(self, grab=None, wheels=None, tracks=None, ask=None, clock=time.time, seen=None, places=None, back=None, laser=None):
        self.grab = grab                # newest JPEG, or None
        self.wheels = wheels            # (x, y, dial) that the wheels are being told, or None if unknown
        self.tracks = tracks            # boxes of the detector
        self.seen = seen                # take() of eyes.Eyes: how he moved, by the camera
        self.places = places            # () -> [(places measured by one camera, its mount)], see eyes.Eyes.places
        self.back = back                # newest JPEG of the camera that looks backward, or None
        self.laser = laser or (lambda: [])      # points of the laser scanner, from the axle
        self.near = near.Near(clock)
        self.view = simulator.mount()   # the camera that the picture at hand is from
        self.by = ""                    # what his last move was measured with: "camera" or "wheels"
        self.ask = ask                  # ask(provider, system, text, jpeg) -> dict
        self._clock = clock
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self.busy, self.note = False, ""
        self._changed, self._saved, self._ticked, self._still_since, self._detected = False, 0.0, None, 0.0, 0.0
        self._tried = 0.0
        self._empty()
        try:
            with open(PATH, encoding="utf-8") as f:
                self.m.update(json.load(f))
        except (OSError, ValueError, TypeError):
            pass

    def _empty(self):
        self.m = {"pose": {"x": 0.0, "y": 0.0, "h": 0.0, "err": 0.05, "herr": 0.03}, "things": [], "walls": [], "wrong": [], "ratios": [],
                  "next": 1, "auto": False, "looked": None, "watch": True}

    def _save(self, force=False):
        now = self._clock()
        if not self._changed or (not force and now - self._saved < 30.0):
            return
        self._changed, self._saved = False, now
        with open(PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(self.m, f)
        os.replace(PATH + ".tmp", PATH)

    # ------------------------------------------------------------- where he is

    def tick(self):
        """Follow the wheels and the detector. Called a few times a second."""
        now = self._clock()
        with self._lock:
            gap = 0.0 if self._ticked is None else min(0.5, max(0.0, now - self._ticked))
            self._ticked = now
            w = self.wheels() if self.wheels else None
            dial = (w[2] if w else 0) / float(simulator.MAX_DIAL)
            v = (w[0] if w and abs(w[0]) > 6 else 0) / 100.0 * dial * simulator.size("speed")
            t = (w[1] if w and abs(w[1]) > 6 else 0) / 100.0 * dial * math.radians(simulator.size("turn"))
            told = bool(v or t)
            side, way, turn, off = 0.0, v * gap, t * gap, 0.2
            got = self.seen() if self.seen else None
            if got is not None and self.m["watch"]:
                # The camera knows better than the wheels what became of it. Without floor in view it only knows the turn.
                turn = got[2]
                if got[3]:
                    side, way, off = got[0], got[1], 0.05
                else:
                    way = v * gap
            if told or abs(way) + abs(side) + abs(turn) > 0.002:
                self.by = "camera" if off < 0.1 else "wheels"
                p = self.m["pose"]
                # what was seen is given from where he stood, what the wheels were told from the middle of the turn
                mid = p["h"] + (0.0 if off < 0.1 else turn / 2)
                p["x"] += way * math.sin(mid) + side * math.cos(mid)
                p["y"] += way * math.cos(mid) - side * math.sin(mid)
                p["h"] = _turned(p["h"] + turn)
                p["err"] = min(5.0, p["err"] + off * math.hypot(way, side) + 0.03 * abs(turn))
                p["herr"] = min(1.5, p["herr"] + (0.2 if got is None or not self.m["watch"] else 0.03) * abs(turn) + 0.03 * abs(way))
                self._still_since, self._changed = now, True
                self.near.moved(side, way, turn, off >= 0.1)
            for spots, view in self.places() if self.places else []:
                if self.m["watch"]:
                    self.near.add(spots, (-view["ahead"] if view["back"] else view["ahead"], view["camera"]))
            for th in list(self.m["things"]):
                gone = MOVER_S if th["name"] in MOVERS else ONCE_S if th["by"] == "detector" and th["sure"] < 0.3 else None
                if gone and not th["told"] and now - th["seen"] > gone:
                    self.m["things"].remove(th)
                    self._changed = True
            still = now - self._still_since > 1.0
            if self.tracks and still and now - self._detected >= 2.0:
                self._detected = now
                self._see([{"name": b["label"], "box": [b["box"][0], b["box"][1], b["box"][0] + b["box"][2], b["box"][1] + b["box"][3]],
                            "on_floor": True, "sure": b.get("conf", 0.5) * 0.5} for b in self.tracks() if b.get("box")], [], 0.75, "detector")
            self._save()
        if self.m["auto"] and still and not self.busy and self._away() and now - (self.m["looked"] or {}).get("t", 0) > LOOK_GAP_S \
                and now - self._still_since > 2.0 and now - self._tried > LOOK_GAP_S:
            self._tried = now
            self.look()

    def _away(self):
        """Whether he stands somewhere else than at the last look."""
        l, p = self.m["looked"], self.m["pose"]
        return l is None or math.hypot(p["x"] - l["x"], p["y"] - l["y"]) > 0.7 or abs(_turned(p["h"] - l["h"])) > 0.6

    def _run(self):
        while not self._stop.wait(0.1):
            try:
                self.tick()
            except Exception as e:
                print("[awareness] %s" % e)
                self._stop.wait(5)

    def start(self):
        t = threading.Thread(target=self._run, name="awareness")
        t.daemon = True
        t.start()

    def stop(self):
        self._stop.set()
        with self._lock:
            self._save(True)

    # ------------------------------------------------------------- from picture to place

    def _ray(self, x, y, shape):
        """Direction of a point in the picture (percent), as parts to the right, forward and up."""
        k = 2 * math.tan(math.radians(self.view["fov"]) / 2)
        tilt = math.radians(self.view["tilt"])
        right, down = (x / 100.0 - 0.5) * k, (y / 100.0 - 0.5) * k * shape
        return right, math.cos(tilt) - down * math.sin(tilt), -math.sin(tilt) - down * math.cos(tilt)

    def _floor(self, x, y, shape):
        """(right, forward) from the camera to where that point meets the floor, or None."""
        r, f, u = self._ray(x, y, shape)
        if u > -0.05 or f <= 0.05:
            return None
        k = self.view["camera"] / -u
        return (r * k, f * k) if math.hypot(r * k, f * k) <= REACH_M else None

    def _place(self, right, forward):
        """From camera to map."""
        p = self.m["pose"]
        forward += self.view["ahead"]
        if self.view["back"]:
            right, forward = -right, -forward
        return (p["x"] + right * math.cos(p["h"]) + forward * math.sin(p["h"]), p["y"] - right * math.sin(p["h"]) + forward * math.cos(p["h"]))

    def _from_me(self, x, y):
        """(distance, bearing to the right) from his camera to a place on the map."""
        p = self.m["pose"]
        ahead = simulator.camera_ahead()
        dx, dy = x - p["x"] - ahead * math.sin(p["h"]), y - p["y"] - ahead * math.cos(p["h"])
        return math.hypot(dx, dy), _turned(math.atan2(dx, dy) - p["h"])

    def _scale(self):
        """How the API's distances compare to what the operator said, 1 until there are three."""
        r = sorted(self.m["ratios"])
        return r[len(r) // 2] if len(r) >= 3 else 1.0

    def _measure(self, t, shape):
        """Turn one named box into a belief relative to him, or None."""
        box = t.get("box")
        name = _name(t.get("name"))
        if not name or not isinstance(box, (list, tuple)) or len(box) != 4:
            return None
        box = [_num(b, -5, 105) for b in box]
        if None in box or box[2] - box[0] < 0.5 or box[3] - box[1] < 0.5:
            return None
        cx, guess = (box[0] + box[2]) / 2, _num(t.get("distance_ft"), 0.3, 60)
        r, f, _ = self._ray(cx, 50, shape)
        bearing = math.atan2(r, f)
        spot = self._floor(cx, box[3], shape) if t.get("on_floor") is not False and box[3] < 98 else None
        got = []                                  # (distance, its error)
        if spot:
            d = math.hypot(*spot)
            got.append((d, 0.1 + 0.05 * d * d / max(0.5, self.view["camera"])))
        if guess:
            d = guess * FOOT * self._scale()
            got.append((d, 0.15 + 0.4 * d))
        if not got:
            return None
        weight = sum(1 / e ** 2 for _, e in got)
        d, err = sum(v / e ** 2 for v, e in got) / weight, math.sqrt(1 / weight)
        if d > REACH_M:
            return None
        a, b = self._ray(box[0], 50, shape), self._ray(box[2], 50, shape)
        wide = min(5.0, max(0.05, d * abs(math.atan2(b[0], b[1]) - math.atan2(a[0], a[1]))))
        height = lambda y: self.view["camera"] + d * self._ray(cx, y, shape)[2] / max(0.2, self._ray(cx, y, shape)[1])
        low = 0.0 if spot else max(0.0, height(box[3]))
        if low < 0.15 or t.get("on_floor") is True:
            low = 0.0
        tall = min(3.0, max(0.05, height(max(0, box[1])) - low))
        depth = _num(t.get("depth_ft"), 0.1, 12)
        depth = depth * FOOT if depth else DEPTH.get(SAME.get(name, name), min(0.6, wide))
        middle = d + depth / 2                    # the picture shows its near side
        # The edge of the picture may cut it off: then it is wider than it looks, to that side.
        cut = (box[2] >= 99) - (box[0] <= 1)
        return {"cut": cut, "name": name, "right": middle * math.sin(bearing), "forward": middle * math.cos(bearing), "err": err, "w": wide, "l": depth, "h": tall, "z": low,
                "bearing": bearing, "guess": guess * FOOT if guess else None, "near": d, "sure": _num(t.get("sure"), 0, 1) or 0.5}

    def _see(self, things, walls, shape, by, full=False, view=None):
        """Bring what one picture shows into the map. full: everything in view was listed. view: how the camera sits."""
        self.view = view or simulator.mount()
        try:
            return self._seen(things, walls, shape, by, full)
        finally:
            self.view = simulator.mount()

    def _seen(self, things, walls, shape, by, full):
        p, now, turned = self.m["pose"], self._clock(), math.pi if self.view["back"] else 0.0
        seen = [s for s in (self._measure(t, shape) for t in things[:40] if isinstance(t, dict)) if s]
        pairs, used = [], set()

        def whole(s, wide):
            more = max(0.0, wide - s["w"]) if s["cut"] else 0.0
            return dict(s, w=s["w"] + more, right=s["right"] + s["cut"] * more / 2 * math.cos(s["bearing"]), forward=s["forward"] - s["cut"] * more / 2 * math.sin(s["bearing"]))

        for s in seen:
            s = whole(s, WIDE.get(SAME.get(s["name"], s["name"]), 0))
            x, y = self._place(s["right"], s["forward"])
            best = None
            for th in self.m["things"]:
                far = math.hypot(th["x"] - x, th["y"] - y)
                room = 0.6 + s["err"] + th["err"] + p["err"] + p["herr"] * s["near"] + th["w"] * 0.25
                if th["id"] not in used and _same(th["name"], s["name"]) and far < min(3.5, room) and (best is None or far < best[0]):
                    best = (far, th)
            if best:
                used.add(best[1]["id"])
                s = whole(s, best[1]["w"])
                more = (best[1]["l"] - s["l"]) / 2         # its near side is what he measured
                s.update(right=s["right"] + more * math.sin(s["bearing"]), forward=s["forward"] + more * math.cos(s["bearing"]))
            pairs.append((s, best[1] if best else None))
        # Things whose place is certain tell him where he is.
        sure = [(s, th) for s, th in pairs if th and ("place" in th["told"] or th["err"] < 0.35 and th["count"] >= 3) and th["name"] not in MOVERS]
        if sure and (p["err"] > 0.1 or p["herr"] > 0.05):
            self._settle(sure)
        for s, th in pairs:
            x, y = self._place(s["right"], s["forward"])
            err = math.hypot(s["err"], p["err"] + p["herr"] * s["near"])
            if th is None:
                if any(_same(w["name"], s["name"]) and math.hypot(w["x"] - x, w["y"] - y) < 0.9 for w in self.m["wrong"]) or len(self.m["things"]) >= MAX_THINGS:
                    continue
                th = {"id": self.m["next"], "name": s["name"], "x": x, "y": y, "z": s["z"], "w": s["w"], "l": s["l"], "h": s["h"], "turn": _turned(p["h"] + s["bearing"] + turned),
                      "err": err, "sure": s["sure"] * 0.6, "told": [], "by": by, "count": 1, "missed": 0}
                self.m["next"] += 1
                self.m["things"].append(th)
            else:
                # Seeing it again from the same spot repeats the same mistake, so it makes him no surer.
                was = th.get("from")
                again = was is not None and (was[3:] or [False])[0] == self.view["back"] and math.hypot(p["x"] - was[0], p["y"] - was[1]) < 0.3 and abs(_turned(p["h"] - was[2])) < 0.2
                k = 0.2 if again else th["err"] ** 2 / (th["err"] ** 2 + err ** 2)
                if "place" not in th["told"]:
                    th["x"] += k * (x - th["x"])
                    th["y"] += k * (y - th["y"])
                    th["err"] = th["err"] if again else max(0.08, th["err"] * math.sqrt(1 - k))
                if "size" not in th["told"]:
                    for a in ("w", "h", "z"):
                        th[a] += min(0.5, k) * (s[a] - th[a])
                th["sure"] = max(th["sure"], 0.8 * s["sure"]) if again else 1 - (1 - th["sure"]) * (1 - 0.4 * s["sure"])
                th["count"] += not again
                if by == "look" and th["by"] == "detector" and "name" not in th["told"]:
                    th["name"], th["by"] = s["name"], by
            th.update(seen=now, missed=0)
            th["from"] = [p["x"], p["y"], p["h"], self.view["back"]]
            if s["guess"]:
                th["guess"] = {"said": s["guess"], "x": p["x"], "y": p["y"], "h": p["h"]}
            used.add(th["id"])
        if full:
            half = math.radians(self.view["fov"]) / 2
            for th in list(self.m["things"]):
                d, b = self._from_me(th["x"], th["y"])
                hidden = any(o["id"] in used and self._from_me(o["x"], o["y"])[0] < d - 0.3 and
                             abs(_turned(self._from_me(o["x"], o["y"])[1] - b)) < math.atan2(o["w"] / 2, max(0.3, d)) for o in self.m["things"])
                if th["id"] in used or hidden or not 1.2 < d < 5.0 or abs(_turned(b - turned)) > half * 0.75:
                    continue
                th["missed"] += 1
                if not th["told"]:
                    th["sure"] *= 0.6
                    if th["sure"] < 0.15:
                        self.m["things"].remove(th)
        for w in walls[:8]:
            self._wall(w, shape)
        self._changed = True
        return len(seen)

    def _settle(self, sure):
        """Shift and turn him so that known things fit best where he sees them (least squares), weighed
        against how far his wheels may be off. Directions count more than distances."""
        p = self.m["pose"]
        a = [[1 / p["err"] ** 2, 0, 0, 0.0], [0, 1 / p["err"] ** 2, 0, 0.0], [0, 0, 1 / p["herr"] ** 2, 0.0]]
        for s, th in sure:
            x, y = self._place(s["right"], s["forward"])
            dx, dy = x - p["x"], y - p["y"]
            d = max(0.3, math.hypot(dx, dy))
            for ux, uy, err in ((dx / d, dy / d, s["err"] + th["err"]), (dy / d, -dx / d, 0.04 * d + th["err"])):
                row = (ux, uy, ux * dy - uy * dx)          # what a step to the right, forward and a turn change
                miss = ux * (th["x"] - x) + uy * (th["y"] - y)
                for i in range(3):
                    for k in range(3):
                        a[i][k] += row[i] * row[k] / err ** 2
                    a[i][3] += row[i] * miss / err ** 2
        a = [r + [float(i == k) for k in range(3)] for i, r in enumerate(a)]
        for i in range(3):
            a[i] = [v / a[i][i] for v in a[i]]
            for k in range(3):
                if k != i:
                    a[k] = [v - a[k][i] * q for v, q in zip(a[k], a[i])]
        p["x"] += a[0][3]
        p["y"] += a[1][3]
        p["h"] = _turned(p["h"] + a[2][3])
        p["err"], p["herr"] = max(0.08, math.sqrt((a[0][4] + a[1][5]) / 2)), max(0.03, math.sqrt(a[2][6]))

    def _wall(self, w, shape):
        ends = []
        for k in ("from", "to"):
            q = w.get(k) if isinstance(w, dict) else None
            q = [_num(v, -1, 101) for v in q] if isinstance(q, (list, tuple)) and len(q) == 2 else [None]
            spot = None if None in q else self._floor(q[0], q[1], shape)
            if spot is None:
                return
            ends.append(self._place(*spot))
        (x1, y1), (x2, y2) = ends
        if math.hypot(x2 - x1, y2 - y1) < 0.4:
            return
        for old in self.m["walls"]:
            ux, uy = old["x2"] - old["x1"], old["y2"] - old["y1"]
            n = math.hypot(ux, uy)
            ux, uy = ux / n, uy / n
            angle = abs(_turned(2 * (math.atan2(ux, uy) - math.atan2(x2 - x1, y2 - y1)))) / 2
            side = [(q[1] - old["y1"]) * ux - (q[0] - old["x1"]) * uy for q in ends]
            along = [(q[0] - old["x1"]) * ux + (q[1] - old["y1"]) * uy for q in ends]
            if angle < 0.35 and abs(sum(side) / 2) < 0.7 and min(along) < n + 1.0 and max(along) > -1.0:
                if old.get("told"):
                    return
                old["count"] += 1
                k = 1.0 / min(5, old["count"])
                turn = k * math.atan2(side[1] - side[0], along[1] - along[0] or 1e-6) if abs(along[1] - along[0]) > 0.3 else 0
                turn = turn if abs(turn) < 0.4 else 0
                vx, vy = ux * math.cos(turn) - uy * math.sin(turn), uy * math.cos(turn) + ux * math.sin(turn)
                mx, my = old["x1"] + ux * n / 2 - uy * k * sum(side) / 2, old["y1"] + uy * n / 2 + ux * k * sum(side) / 2
                lo, hi = min([0.0] + along) - n / 2, max([n] + along) - n / 2
                old.update(x1=mx + vx * lo, y1=my + vy * lo, x2=mx + vx * hi, y2=my + vy * hi)
                return
        if len(self.m["walls"]) < MAX_WALLS:
            self.m["walls"].append({"id": self.m["next"], "x1": x1, "y1": y1, "x2": x2, "y2": y2, "count": 1})
            self.m["next"] += 1

    # ------------------------------------------------------------- looking, with an API

    def look(self, provider=None, asked=False):
        """Show the camera picture to the API once, in the background. If the operator asks, the one from behind too."""
        with self._lock:
            if self.busy:
                return {"ok": False, "error": "He is looking already."}
            w = self.wheels() if self.wheels else None
            if w and (abs(w[0]) > 6 or abs(w[1]) > 6) and w[2]:
                return {"ok": False, "error": "He is moving. Look again when he stands still."}
            jpeg = self.grab() if self.grab else None
            if not jpeg:
                return {"ok": False, "error": "There is no camera picture."}
            pose = dict(self.m["pose"])
            self.busy, self.note = True, "Looking..."
            self.m["looked"] = dict(x=pose["x"], y=pose["y"], h=pose["h"], t=self._clock())
            views = [(jpeg, simulator.mount())]
            behind = self.back() if self.back and asked else None
            if behind:
                views.append((behind, simulator.mount(True)))
        t = threading.Thread(target=self._look, args=(provider, views, pose), name="awareness-look")
        t.daemon = True
        t.start()
        return {"ok": True}

    def _look(self, provider, views, pose):
        try:
            n = 0
            for jpeg, view in views:
                with self._lock:
                    half = math.radians(view["fov"]) / 2 + 0.1
                    known = sorted(set(t["name"] for t in self.m["things"] if abs(_turned(self._from_me(t["x"], t["y"])[1] - (math.pi if view["back"] else 0))) < half))
                text = "Map what this picture shows."
                if known:
                    text += " Names used so far in this direction, for the same things if you see them: %s." % ", ".join(known[:20])
                got = self.ask(provider, SYSTEM, text, jpeg)
                things, walls = got.get("things"), got.get("walls")
                if not isinstance(things, list):
                    raise ValueError("the answer was not a list of things")
                with self._lock:
                    p = self.m["pose"]
                    if math.hypot(p["x"] - pose["x"], p["y"] - pose["y"]) > 0.15 or abs(_turned(p["h"] - pose["h"])) > 0.1:
                        self.note = "He moved while he was looking, so that look doesn't count."
                        return
                    n += self._see(things, walls if isinstance(walls, list) else [], jpeg_shape(jpeg), "look", True, view)
                    pose = dict(p)              # what he knows may have corrected it
            self.note = "He recognized %d thing%s%s." % (n, "" if n == 1 else "s", " ahead and behind him" if len(views) > 1 else "")
        except Exception as e:
            self.note = "Looking failed: %s" % str(e)[:200]
        finally:
            self.busy = False
            with self._lock:
                self._save(True)

    # ------------------------------------------------------------- corrections

    def _find(self, name):
        """Things of that name, the nearest first."""
        name = _name(name)
        hits = [t for t in self.m["things"] if name and (t["name"] == name or _same(t["name"], name))]
        exact = [t for t in hits if t["name"] == name]
        return sorted(exact or hits, key=lambda t: self._from_me(t["x"], t["y"])[0])

    def _move(self, t, x, y):
        g = t.get("guess")
        if g and g["said"]:
            d = math.hypot(x - g["x"], y - g["y"]) - t["l"] / 2 - simulator.camera_ahead()
            if 0.2 < d / g["said"] < 5:
                self.m["ratios"] = (self.m["ratios"] + [round(d / g["said"], 3)])[-15:]
            t["guess"] = None
        t.update(x=x, y=y, err=0.1)
        self._told(t, "place")

    def _told(self, t, what):
        t["told"] = sorted(set(t["told"] + [what]))
        t.update(sure=1.0, missed=0, seen=self._clock())

    def correct(self, data):
        """{"action": "set" | "right" | "gone" | "add" | "pose" | "auto" | "clear", ...}. Returns None or what is wrong."""
        action = data.get("action")
        with self._lock:
            t = [t for t in self.m["things"] if t["id"] == data.get("id")]
            t = t[0] if t else None
            if action in ("set", "right", "gone") and t is None:
                w = [w for w in self.m["walls"] if w["id"] == data.get("id")]
                if action == "gone" and w:
                    self.m["walls"].remove(w[0])
                    self._changed = True
                    self._save(True)
                    return None
                return "That thing is gone."
            if action == "right":
                self._told(t, "place")
                self._told(t, "name")
                t["err"] = min(t["err"], 0.2)
            elif action == "gone":
                self.m["things"].remove(t)
                self.m["wrong"] = (self.m["wrong"] + [{"name": t["name"], "x": t["x"], "y": t["y"]}])[-40:]
            elif action in ("set", "add"):
                new = {}
                if action == "add" or "name" in data:
                    new["name"] = _name(data.get("name"))
                    if not new["name"]:
                        return "Give it a name."
                for key, lo, hi in (("x", -60, 60), ("y", -60, 60), ("w", 0.02, 15), ("l", 0.02, 15), ("h", 0.02, 4), ("z", 0, 4), ("turn", -400, 400),
                                    ("distance", 0, 60), ("bearing", -4, 4)):
                    if data.get(key) is not None:
                        new[key] = _num(data[key], lo, hi)
                        if new[key] is None:
                            return "That number can't be right."
                if action == "add":
                    if len(self.m["things"]) >= MAX_THINGS:
                        return "His map is full."
                    kind = SAME.get(new["name"], new["name"])
                    wide = WIDE.get(kind, 0.5)
                    t = {"id": self.m["next"], "name": new["name"], "x": 0.0, "y": 0.0, "z": 0.0, "w": wide, "l": DEPTH.get(kind, 0.5), "h": {"door": 2.0, "shelf": 1.8, "person": 1.7}.get(kind, 0.75),
                         "turn": self.m["pose"]["h"], "err": 0.1, "sure": 1.0, "told": [], "by": "told", "count": 1, "missed": 0}
                    new.setdefault("distance", 1.5) if "x" not in new else None
                    self.m["next"] += 1
                    self.m["things"].append(t)
                    self.m["wrong"] = [w for w in self.m["wrong"] if not _same(w["name"], t["name"])]
                if "name" in new:
                    if t["name"] != new["name"]:
                        t["name"] = new["name"]
                    self._told(t, "name")
                if "distance" in new or "bearing" in new:       # to its near side, as seen from him
                    d, b = self._from_me(t["x"], t["y"])
                    d, b = new["distance"] + t["l"] / 2 if "distance" in new else d, new.get("bearing", b if action == "set" else 0.0)
                    x, y = self._place(d * math.sin(b), d * math.cos(b))
                    self._move(t, x, y)
                elif "x" in new and "y" in new:
                    self._move(t, new["x"], new["y"])
                for k in ("w", "l", "h", "z", "turn"):
                    if k in new:
                        t[k] = new[k]
                        self._told(t, "size")
            elif action == "pose":
                x, y, h = _num(data.get("x"), -60, 60), _num(data.get("y"), -60, 60), _num(data.get("h"), -400, 400)
                p = self.m["pose"]
                if x is not None and y is not None:
                    p.update(x=x, y=y, err=0.1)
                if h is not None:
                    p.update(h=_turned(h), herr=0.06)
            elif action == "auto":
                self.m["auto"] = data.get("on") is True
            elif action == "watch":
                self.m["watch"] = data.get("on") is True
            elif action == "clear":
                keep = self.m["ratios"], self.m["auto"], self.m["watch"]
                self._empty()
                self.m["ratios"], self.m["auto"], self.m["watch"] = keep
                self.near.clear()
            else:
                return "Unknown action."
            self._changed = True
            self._save(True)
        return None

    # ------------------------------------------------------------- using it

    def words(self, t):
        """"about 6 feet ahead, a little to the left"."""
        d, b = self._from_me(t["x"], t["y"])
        d, deg = max(0.0, d - t["l"] / 2) / FOOT, math.degrees(b)
        side = "left" if deg < 0 else "right"
        a = abs(deg)
        where = "straight ahead" if a < 8 else "ahead, a little to the %s" % side if a < 25 else "ahead to the %s" % side if a < 60 else \
            "to the %s" % side if a < 120 else "behind me to the %s" % side if a < 165 else "behind me"
        return "%s %s %s" % ("about" if t["err"] < 0.6 else "maybe", "%d feet" % round(d) if d >= 1.5 else "a foot" if d > 0.4 else "right here,", where)

    def close(self):
        """near.around(), with the names that the map has for things, and the things that only the map knows."""
        with self._lock:
            laser, p = self.laser(), self.m["pose"]
            out = self.near.around(laser)
            known = []
            for t in self.m["things"]:
                if t["sure"] >= 0.5 and t["z"] < 1.2 and t["err"] < 1.0:
                    dx, dy, c, s = t["x"] - p["x"], t["y"] - p["y"], math.cos(p["h"]), math.sin(p["h"])
                    known.append((t, dx * c - dy * s, dx * s + dy * c))
            for a in out:
                a["name"] = ""
                if a["state"] == "thing":
                    hits = sorted((math.hypot(r - a["right"], f - a["forward"]) - max(t["w"], t["l"]) / 2, t["name"]) for t, r, f in known)
                    if hits and hits[0][0] < 0.5:
                        a["name"] = hits[0][1]
            for t, r, f in known:
                gap = max(0.0, self.near.gap(r, f) - min(t["w"], t["l"]) / 2)
                a = out[self.near.side(r, f)]
                if gap < near.REACH_M and (a["state"] != "thing" or gap < a["gap"] - 0.5):
                    a.update(state="thing", gap=round(gap, 2), right=round(r, 2), forward=round(f, 2), name=t["name"])
            return out

    def close_words(self, sides=None):
        """What close() says, as sentences. Empty when nothing at all is known."""
        got = [a for n, a in enumerate(self.close()) if sides is None or n in sides]
        feet = lambda m: "less than a foot" if m < 0.25 else "a foot" if m < 0.45 else "%d feet" % int(m / FOOT + 0.3)
        an = lambda n: "something" if not n else n if n.endswith("s") else ("an " if n[0] in "aeiou" else "a ") + n
        things = ["%s %s %s" % (an(a["name"]), feet(a["gap"]) + (" away" if a["side"][:2] == "on" else ""), a["side"]) for a in sorted((a for a in got if a["state"] == "thing"), key=lambda a: a["gap"])]
        free = ["%s for %s" % (a["side"], feet(a["gap"])) for a in got if a["state"] == "free"]
        blind = [a["side"] for a in got if a["state"] == "unknown"]
        if not things and not free:
            return ""
        out = []
        if things:
            out.append("There is " + "; ".join(things))
        if free:
            out.append("The floor is clear " + ", ".join(free))
        if blind:
            out.append("I have not seen what is " + ", ".join(blind))
        return ". ".join(out) + "."

    def summary(self, most=8):
        """What he believes, for a chat model. Empty when there is nothing."""
        with self._lock:
            things = sorted([t for t in self.m["things"] if t["sure"] >= 0.3], key=lambda t: self._from_me(t["x"], t["y"])[0])[:most]
            return "; ".join("%s %s%s" % (t["name"], self.words(t), "" if t["sure"] >= 0.6 else " (not sure)") for t in things)

    def chat(self, text):
        """Answer a question about the map or take a correction, or None if the message is something else."""
        s = re.sub(r"\s+", " ", str(text or "").lower().replace(u"\u2019", "'")).strip().rstrip(".!? ")
        s = re.sub(r"^(?:(?:hey |ok |okay )?twisty|no|actually|please|well|hey)[, ]+", "", re.sub(r"^(?:(?:hey |ok |okay )?twisty)[, ]+", "", s))
        got = simulator.attachment_chat(s)
        if got:
            return got
        with self._lock:
            if re.match(r"^(?:what(?:'s| is| things are| do you know (?:is|that is|that's)?) ?(?:all )?(?:around|near) you|what do you know about (?:the|this) room|describe (?:your surroundings|the room from memory|your map))$", s):
                got, by = self.summary(), self.close_words()
                return "%s%s" % ("From my map: %s. " % got if got else "", "Close to me: " + by if by else "") if got or by else "My map is empty. Use Look around on the Sim tab, or tell me, like \"there is a couch 6 feet ahead\"."
            m = re.match(r"^(?:is there (?:anything|something|someone|anybody|anyone)|what(?:'s| is)|is it (?:clear|free|safe)|is the (?:way|path|floor) (?:clear|free)|is (?:anything|something|someone)|how much (?:room|space) (?:is there|do you have))"
                         r" ?(?:right )?(?:(behind|in back of|in front of|ahead(?: of)?|(?:to|on) (?:your |the )?(left|right)(?: of| side)?)(?: you)?)?$", s)
            if m and (m.group(1) or "way" in s or "path" in s):
                where = m.group(2) or ("behind" if (m.group(1) or "").startswith(("behind", "in back")) else "ahead")
                if s.startswith("what") and (where == "ahead" or where == "behind" and self.back and self.back()):
                    return None                     # a question for the camera
                sides = {"left": (5, 6, 7), "right": (1, 2, 3), "behind": (3, 4, 5), "ahead": (7, 0, 1)}[where]
                if not self.close_words(sides) and (where == "ahead" and self.grab and self.grab() or where == "behind" and self.back and self.back()):
                    return None                     # nothing measured, but he can look
                return self.close_words(sides) or \
                    "I don't know. I have not measured what is %s me. I learn that while I drive%s." % (
                        {"left": "to the left of", "right": "to the right of", "ahead": "in front of"}.get(where, where), " and a camera looks there" if where != "ahead" else "")
            m = re.match(r"^(?:where(?:'s| is| are)|how far (?:away )?is) (?:the |my |your |a )?([a-z' -]{2,40}?)(?: from you| away)?$", s)
            if m:
                hits = self._find(m.group(1))
                if not hits:
                    return None
                return "The %s is %s%s." % (hits[0]["name"], self.words(hits[0]), " I'm not sure about it." if hits[0]["sure"] < 0.6 else "") \
                    if len(hits) == 1 else "I know %d: %s." % (len(hits), "; ".join("one %s" % self.words(t) for t in hits[:4]))
            m = re.match(r"^(?:there is|there's|there are) no ([a-z' -]{2,40}?)(?: there| here| in (?:the|this) room)?$", s) or \
                re.match(r"^(?:forget|remove) (?:about )?the ([a-z' -]{2,40}?)(?: from your map)?$", s)
            if m:
                hits = self._find(m.group(1))
                if not hits:
                    return None
                self.correct({"action": "gone", "id": hits[0]["id"]})
                return "OK, I took the %s off my map." % hits[0]["name"]
            m = re.match(r"^(?:that|the thing you call (?:a|the) [a-z' -]+?|it)(?:'s| is|) not an? ([a-z' -]{2,30}?),? (?:it's|it is|that's|but|that is) (?:an? |the )?([a-z' -]{2,30})$", s) or \
                re.match(r"^the ([a-z' -]{2,30}?) is (?:really|actually) an? ([a-z' -]{2,30})$", s)
            if m:
                hits = self._find(m.group(1))
                if not hits:
                    return None
                self.correct({"action": "set", "id": hits[0]["id"], "name": m.group(2)})
                return "Thanks. The %s %s is a %s." % (_name(m.group(1)), self.words(hits[0]), hits[0]["name"])
            m = re.match(r"^(?:(there is|there's) an? |the )([a-z' -]{2,30}?)(?: is)? (?:about |around |only |actually )*([0-9.]+|an?|two|three|four|five|six|seven|eight|nine|ten|twelve|fifteen|twenty) "
                         r"(feet|foot|ft|meters?|metres?|inches|yards?)(?: away)?(?: from you)?,?(?: (?:to |on )?(?:your |the )?(straight ahead|ahead|in front(?: of you)?|left|right|behind(?: you)?))?$", s)
            if m:
                words = {"a": 1, "an": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "twelve": 12, "fifteen": 15, "twenty": 20}
                n = words.get(m.group(3)) or _num(m.group(3), 0, 200)
                hits = self._find(m.group(2))
                if n is None or not hits and not m.group(1):
                    return None
                n *= {"f": FOOT, "m": 1.0, "i": 0.0254, "y": 0.9144}[m.group(4)[0]]
                data = {"action": "set", "distance": n}
                side = (m.group(5) or "").split(" ")[0]
                if side:
                    data["bearing"] = {"left": -math.pi / 2, "right": math.pi / 2, "behind": math.pi}.get(side, 0.0)
                if hits:
                    data["id"] = hits[0]["id"]
                else:
                    data.update(action="add", name=m.group(2))
                why = self.correct(data)
                t = self._find(m.group(2))
                return why or "Got it: the %s is %s." % (t[0]["name"], self.words(t[0]))
        return None

    def for_simulator(self):
        """(things, pose) to practice in: what stands in his way, walls as thin things."""
        with self._lock:
            out = [{"name": "the " + t["name"], "x": t["x"], "y": t["y"], "w": t["w"], "l": t["l"], "h": t["h"], "z": t["z"], "turn": t["turn"], "sure": t["sure"]}
                   for t in self.m["things"] if t["sure"] >= 0.3 and t["name"] not in MOVERS]
            for w in self.m["walls"]:
                out.append({"name": "the wall", "x": (w["x1"] + w["x2"]) / 2, "y": (w["y1"] + w["y2"]) / 2, "z": 0.0, "h": 2.3, "l": 0.08, "sure": 0.8,
                            "w": math.hypot(w["x2"] - w["x1"], w["y2"] - w["y1"]), "turn": math.atan2(w["x2"] - w["x1"], w["y2"] - w["y1"]) - math.pi / 2})
            p = self.m["pose"]
            return out, (p["x"], p["y"], p["h"])

    def state(self):
        with self._lock:
            p, r3 = self.m["pose"], lambda v: round(v, 3)
            things = []
            for t in self.m["things"]:
                d, b = self._from_me(t["x"], t["y"])
                things.append({"id": t["id"], "name": t["name"], "x": r3(t["x"]), "y": r3(t["y"]), "z": r3(t["z"]), "w": r3(t["w"]), "l": r3(t["l"]), "h": r3(t["h"]),
                               "turn": r3(t["turn"]), "sure": r3(t["sure"]), "err": r3(t["err"]), "told": t["told"], "by": t["by"], "missed": t["missed"],
                               "distance": r3(max(0.0, d - t["l"] / 2)), "bearing": r3(b), "words": self.words(t)})
            things.sort(key=lambda t: t["distance"])
            return {"ok": True, "x": r3(p["x"]), "y": r3(p["y"]), "heading": r3(p["h"]), "err": r3(p["err"]), "things": things,
                    "walls": [dict((k, r3(v) if isinstance(v, float) else v) for k, v in w.items()) for w in self.m["walls"]], "busy": self.busy, "note": self.note,
                    "auto": self.m["auto"], "watch": self.m["watch"], "by": self.by, "learned": len(self.m["ratios"]), "size": simulator.sizes(), "near": self.near.picture(), "close": self.close(), "close_words": self.close_words()}


MAP = EYES = BACK_EYES = None


def one_move(front, back):
    """What both cameras say he did, as one: (right, forward, turn, whether forward was seen), or None."""
    got = [g for g in (front, back) if g is not None]
    if len(got) < 2:
        return got[0] if got else None
    way = [g for g in got if g[3]]
    turn = (front[2] + back[2]) / 2
    if not way:
        return front[0], front[1], turn, False
    return sum(g[0] for g in way) / len(way), sum(g[1] for g in way) / len(way), turn, True


def start(grab, wheels, tracks, ask, frame=None, behind=None, back=None):
    """frame() and behind() -> (number, picture) of the cameras that look ahead and backward, or None. back() -> JPEG of the latter."""
    global MAP, EYES, BACK_EYES

    def moving():
        w = wheels()
        return bool(MAP.m["watch"] and w and w[2] and max(abs(w[0]), abs(w[1])) > 6)

    EYES = eyes.Eyes(frame, moving) if frame else None
    BACK_EYES = eyes.Eyes(behind, moving, True) if behind else None
    both = [e for e in (EYES, BACK_EYES) if e]
    MAP = Awareness(grab, wheels, tracks, ask, seen=(lambda: one_move(EYES.take(), BACK_EYES.take() if BACK_EYES else None)) if EYES else None,
                    places=lambda: [(e.places(), simulator.mount(e.back)) for e in both], back=back,
                    laser=lambda: lidar.SCANNER.dots() if lidar.SCANNER and lidar.SCANNER.set["on"] else [])
    for e in both:
        e.start()
    lidar.start()
    MAP.start()
    return MAP


def stop():
    if MAP is not None:
        MAP.stop()
    for e in (EYES, BACK_EYES):
        if e is not None:
            e.stop()
    lidar.stop()


def request(data=None):
    """What the page asks for. Returns the state."""
    if MAP is None:
        return {"ok": False, "error": "His map is not running."}
    data = data if isinstance(data, dict) else {}
    error = None
    if data.get("action") == "look":
        res = MAP.look(data.get("provider"), True)
        error = res.get("error")
    elif data.get("action") == "laser":
        error = lidar.SCANNER.change(data) if lidar.SCANNER else "The laser scanner is not running."
    elif data.get("action"):
        error = MAP.correct(data)
    out = MAP.state()
    if lidar.SCANNER:
        out["laser"] = lidar.SCANNER.state()
    if error:
        out.update(ok=False, error=error)
    return out
