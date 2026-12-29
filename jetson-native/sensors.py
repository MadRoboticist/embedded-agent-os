"""Where his cameras, laser scanner and speakerphone sit on him, for the page that places them.

front  the main camera, mostly the floor before him     back   the one that looks behind him
up     a second one in front that looks up, at faces     lidar  the laser scanner       voice  the speakerphone
The first two are what his map is made with. Their numbers are kept with his other measurements (simulator.py), those of the scanner with
the scanner (lidar.py), the rest here. Inches from the floor under the middle of the big wheels: right, ahead, height. Degrees: yaw to its
own right, tilt down, lean to its right. The scanner: tilt down toward his back, lean down to his right. The camera behind him has its yaw from straight back.

Python 3.6 compatible. Test: test_sensors.py
"""
import json
import math
import os
import threading

import depth
import lidar
import simulator

PATH = os.path.join(simulator.ROOT, "sensors.json")
NAMES = {"front": "Front camera", "up": "Face camera", "back": "Back camera", "lidar": "Laser scanner", "voice": "Speakerphone"}
ORDER = ("front", "up", "back", "lidar", "voice")
# value: (least, most)
PLACE = {"right": (-30, 30), "ahead": (-60, 60), "height": (1, 90)}
AIM = {"yaw": (-60, 60), "tilt": (-60, 80), "lean": (-30, 30), "fov": (20, 150)}
SAVED = {                       # those of the simulator: value -> (its name there, how it counts there)
    "front": {"right": ("cam_side", 1), "ahead": ("cam_ahead", 1), "height": ("camera", 1), "yaw": ("yaw", 1), "tilt": ("tilt", 1), "lean": ("lean", 1), "fov": ("fov", 1)},
    "back": {"right": ("back_side", 1), "ahead": ("back_off", -1), "height": ("back_camera", 1), "yaw": ("back_yaw", 1), "tilt": ("back_tilt", 1), "lean": ("back_lean", 1), "fov": ("back_fov", 1)},
}
GUESS = {"up": {"right": 0.0, "ahead": 3.0, "height": 47.0, "yaw": 0.0, "tilt": -15.0, "lean": 0.0, "fov": 60.0},
         "voice": {"on": False, "right": 0.0, "ahead": 3.0, "height": 38.0}}
USB = {"up": "face", "front": "front", "back": "back"}


def color_fov(typed, name, shape):
    """How wide the color picture of a RealSense D435 sees, as long as nobody has typed that: by the data sheet 69.4 degrees at 16:9, of
    which a picture of 4:3 is the middle."""
    if typed != GUESS["up"]["fov"] or "435" not in name:
        return typed
    return round(2 * math.degrees(math.atan(math.tan(math.radians(34.7)) * min(1.0, shape[1] / float(shape[0]) * 9 / 16))), 1)


class Sensors(object):
    def __init__(self, vision=None, moved=None, photos=None):
        """vision() -> VisionSystem or None. moved(which): one that his map is made with sits elsewhere now. photos() -> how many are on the map."""
        self.vision, self.moved, self.photos = vision or (lambda: None), moved or (lambda which: None), photos or (lambda: 0)
        self._lock = threading.RLock()
        self.own = dict((k, dict(v)) for k, v in GUESS.items())
        try:
            with open(PATH, encoding="utf-8") as f:
                got = json.load(f)
            for k, v in self.own.items():
                for key, old in v.items():
                    new = (got.get(k) or {}).get(key)
                    if isinstance(old, bool):
                        v[key] = new is True
                    elif isinstance(new, (int, float)) and not isinstance(new, bool) and _fits(key, new):
                        v[key] = float(new)
        except (OSError, IOError, ValueError, AttributeError):
            pass

    def _save(self):
        tmp = PATH + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.own, f, indent=1, sort_keys=True)
        os.replace(tmp, PATH)

    # ------------------------------------------------------------- which cameras there are

    def _extra(self, which):
        v = self.vision()
        return None if v is None else v.second if which == "back" else v.third if which == "up" else None

    def _camera(self, which):
        """(id of the camera that does this now or is meant to, whether it has a picture)"""
        v = self.vision()
        if v is None:
            return None, False
        if which == "front":
            return v.cameras()["camera"], v.fresh_frame() is not None
        c = self._extra(which)
        if c is None or c.set["camera"] == "off":
            return None, False
        live = c.frame() is not None
        return (c.camera if live else None) or (c.set["camera"] if c.set["camera"] != "auto" else None), live

    def sits(self, camera):
        """How the camera with that id sits on him, as simulator.mount() says it, or None if it has no place yet."""
        which = next((k for k in USB if self.is_on(k) and self._camera(k)[0] == camera), None)
        if which in SAVED:
            return simulator.mount(which == "back")
        if which is None:
            return None
        v = self.own[which]
        return {"camera": v["height"] * simulator.INCH, "tilt": v["tilt"], "fov": v["fov"], "ahead": v["ahead"] * simulator.INCH, "side": v["right"] * simulator.INCH, "yaw": v["yaw"], "lean": v["lean"], "bend": 0.0, "back": False}

    def face_photo(self):
        """(picture, when it came, how the camera sat) of the face camera for his map, or None. A photo from a camera whose place is only
        guessed would lie wrong on it: so either he has measured by the floor how it sits, as a RealSense does, or somebody has set it."""
        c = self._extra("up")
        got = c.frame() if c is not None and self.is_on("up") else None
        cam = self.sits(c.camera) if got else None
        if not cam:
            return None
        d = depth.DEPTH
        if d is not None and d.id == c.camera:
            if not d.live or d.floor is None:
                return None
            cam.update(camera=round(d.floor[0], 3), tilt=round(d.floor[1], 1), lean=round(d.floor[2], 1))
            cam["fov"] = color_fov(cam["fov"], d.name, got[1].shape)
        elif all(self.own["up"][k] == v for k, v in GUESS["up"].items()):
            return None
        return got[1], c.at, dict(cam, own="up")

    def is_on(self, which):
        if which == "front":
            return True
        if which in ("up", "back"):
            c = self._extra(which)
            return c is not None and c.set["camera"] != "off" and c.set["points"] == which
        if which == "lidar":
            return lidar.SCANNER is not None and lidar.SCANNER.set["on"]
        return self.own["voice"]["on"]

    # ------------------------------------------------------------- the page

    def values(self, which):
        if which in SAVED:
            f = dict((f[0], f[3]) for f in simulator.FIELDS)
            return dict((k, round(simulator.size(key) / f[key] * sign, 2) + 0.0) for k, (key, sign) in SAVED[which].items())
        if which == "lidar":
            s = lidar.SCANNER.set if lidar.SCANNER else lidar.DEFAULTS
            return dict([(k, round(s[k] / simulator.INCH, 2)) for k in PLACE] + [("yaw", s["turn"]), ("tilt", s.get("tilt", 0.0)), ("lean", s.get("lean", 0.0))])
        return dict((k, v) for k, v in self.own[which].items() if k != "on")

    def state(self):
        with self._lock:
            v, out = self.vision(), []
            cams = v.cameras()["cameras"] if v is not None else []
            used = {}
            for which in ORDER:
                on = self.is_on(which)
                d = {"id": which, "name": NAMES[which], "on": on, "values": self.values(which), "fixed": which == "front"}
                d["limits"] = dict((k, list(_limits(which, k))) for k in d["values"])
                if which in USB:
                    d["camera"], d["live"] = self._camera(which) if on else (None, False)
                    if d["camera"]:
                        used[d["camera"]] = which
                    if d["camera"] and depth.DEPTH is not None and depth.DEPTH.id == d["camera"]:
                        d["depth"] = depth.DEPTH.state()
                    c = self._extra(which)
                    d["flip"] = bool(c and c.set["flip"])
                    d["error"] = "" if d["live"] or not on else (v.camera_error if which == "front" else c.error if c else "") if v is not None else ""
                elif which == "lidar":
                    d["flip"] = bool(lidar.SCANNER and lidar.SCANNER.set["flip"])
                    d["live"] = bool(on and lidar.SCANNER.dots())
                    d["error"] = lidar.SCANNER.note if on else ""
                out.append(d)
            return {"ok": True, "sensors": out, "cameras": [dict(c, used=used.get(c["id"])) for c in cams], "size": simulator._get().sizes(), "photos": self.photos()}

    def _use(self, which, camera):
        """This one is that camera from now on. If another one was, they change places."""
        v = self.vision()
        if v is None:
            return "The camera is not running."
        if camera not in [c["id"] for c in v.cameras()["cameras"]]:
            return "That camera is not connected."
        now = dict((k, self._camera(k)[0]) for k in USB if self.is_on(k))
        if now.get(which) == camera:
            return None
        other, mine = next((k for k, c in now.items() if c == camera and k != which), None), now.get(which)
        if other == "front" and mine is None:
            return "He looks ahead with that one. Give the front camera another one first."

        def give(k, cam):
            if k == "front":
                res = v.choose(cam)
                return None if res["ok"] else res["error"]
            return self._extra(k).change({"camera": cam, "points": k})
        for k in (which, other):        # the extra ones let go first, so that nothing is wanted twice
            if k in ("up", "back") and (k == other or other is not None):
                give(k, "off")
        for k, cam in sorted(((which, camera), (other, mine)), key=lambda g: g[0] != "front"):
            if k is not None:
                why = give(k, cam or "off")
                if why:
                    return why
        for k in (which, other):
            if k in SAVED:
                self.moved(k)
        return None

    def _place(self, which, values):
        new = {}
        for k, v in values.items():
            if k not in self.values(which):
                return "Unknown value."
            try:
                v = float(v)
            except (TypeError, ValueError):
                return "That is not a number."
            lo, hi = _limits(which, k)
            if not lo <= v <= hi:
                return "%s must be from %g to %g." % ({"right": "To his right", "ahead": "Ahead of the big wheels", "height": "Height", "yaw": "Turned to its right", "tilt": "Pointing down",
                                                       "lean": "Leaning", "fov": "How wide it sees"}[k], lo, hi)
            new[k] = v
        was = self.values(which)
        new = dict((k, v) for k, v in new.items() if abs(v - was[k]) > 0.004)
        if not new:
            return None
        if which in SAVED:
            res = simulator.request({"action": "set", "values": dict((SAVED[which][k][0], v * SAVED[which][k][1]) for k, v in new.items())})
            if res.get("error"):
                return res["error"]
            self.moved(which)
        elif which == "lidar":
            if lidar.SCANNER is None:
                return "The laser scanner is not running."
            why = lidar.SCANNER.change(dict(("turn", v) if k == "yaw" else (k, v if k in AIM else v * simulator.INCH) for k, v in new.items()))
            self.moved(which)
            return why
        else:
            self.own[which].update(new)
            self._save()
        return None

    def _turn_on(self, which, on, camera=None):
        if which == "front":
            return None if on else "He can't be without his front camera."
        if which == "voice":
            self.own["voice"]["on"] = on
            self._save()
            return None
        if which == "lidar":
            return lidar.SCANNER.change({"on": on}) if lidar.SCANNER else "The laser scanner is not running."
        c = self._extra(which)
        if c is None:
            return "The camera is not running."
        if not on:
            return c.change({"camera": "off"})
        if not camera:
            return "Which camera is it?"
        return self._use(which, camera)

    def request(self, data=None):
        """{"action": "place", "id", "values"}, {"action": "add" or "remove", "id", "camera"}, {"action": "camera", "id", "camera"},
        {"action": "flip", "id", "on"}. Returns the state, with "error" if it was not done."""
        data = data if isinstance(data, dict) else {}
        do, which, why = data.get("action"), data.get("id"), None
        with self._lock:
            try:
                if do and which not in ORDER:
                    why = "Unknown sensor."
                elif do == "place":
                    why = self._place(which, data.get("values") if isinstance(data.get("values"), dict) else {})
                elif do in ("add", "remove"):
                    why = self._turn_on(which, do == "add", data.get("camera"))
                elif do == "camera" and which in USB:
                    why = self._use(which, data.get("camera"))
                elif do == "flip" and which in ("up", "back", "lidar"):
                    c = lidar.SCANNER if which == "lidar" else self._extra(which)
                    why = c.change({"flip": data.get("on") is True}) if c is not None else "It is not running."
                elif do:
                    why = "Unknown action."
            except (OSError, IOError) as e:
                why = "It could not be saved: %s" % e
            out = self.state()
        if why:
            out.update(ok=False, error=why)
        return out


def _limits(which, key):
    if which in SAVED:
        name, sign = SAVED[which][key]
        lo, hi = [f[5:7] for f in simulator.FIELDS if f[0] == name][0]
        return (lo, hi) if sign > 0 else (-hi, -lo)
    if which == "lidar" and key == "yaw":
        return -180, 180
    if which == "lidar" and key in ("tilt", "lean"):
        return -lidar.TIPPED, lidar.TIPPED
    return (PLACE.get(key) or AIM[key])


def _fits(key, v):
    lo, hi = PLACE.get(key) or AIM[key]
    return math.isfinite(v) and lo <= v <= hi


SENSORS = None


def start(vision=None, moved=None, photos=None):
    global SENSORS
    SENSORS = Sensors(vision, moved, photos)
    return SENSORS
