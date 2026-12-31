#!/usr/bin/env python3
"""His measurements, and a simple model of how he moves.

The page keeps here how long and wide he is and how his cameras sit (mount()), and virtual.py moves its made-up robot with it.

This never talks to the robot: it imports nothing that can reach the Mega. It understands the same
commands as he does (robot_language.py) and moves a model of him, which the web page draws in 3D.
He practices in a made-up room, or in the world as he knows it (awareness.py).
Time only passes while someone looks: each request moves the simulation on to now.

Lengths are in metres here and in inches or feet on the page. x is right, y is forward from the door
and z is up. A heading of 0 looks along y, and a turn to the right makes it grow.
"""
import json
import math
import os
import re
import threading
import time

import planner
import robot_language
from planner import corners, overlap

ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights")
PATH = os.path.join(ROOT, "simulator.json")
MAX_DIAL = 14
SLOWEST = 0.2                   # of his full speed at speed setting 0: that is his slowest, not standing still. motion.py learns the rest
INCH, FOOT = 0.0254, 0.3048
DT = 0.02
MAX_GAP_S = 0.5        # a page that was away for longer finds the simulation paused
HOLD_S = 0.5           # a held button must be repeated within this time
REACH_S = 0.35         # seconds from standing still to full speed, a guess
# Each arm is a parallelogram: an upper bar hinged at the shoulder, a lower bar hinged below it, and the
# forearm joining their ends. The motor sits at the elbow and turns the forearm against the lower bar.
# The upper bar holds the forearm, so it keeps its tilt and the whole arm swings forward and up instead.
# The angle is that of the bars, 0 is hanging straight down, 90 is level to the front.
ARM_DEG_S = 60.0       # at full power, a guess
ARM_MIN, ARM_MAX = 14.0, 110.0     # hanging, on a photo; all the way up, reckoned from a picture of his face camera

# key, label, unit, metres (or 1) per unit, default, least, most. The defaults are read off photos.
FIELDS = [
    ("height", "Height, floor to top of the cap", "in", INCH, 53, 20, 90),
    ("length", "Length, front of the basket to the back wheels", "in", INCH, 41, 15, 80),
    ("width", "Width, over the big wheels", "in", INCH, 25, 10, 50),
    ("axle", "Front of the basket to the middle of the big wheels", "in", INCH, 20, 3, 70),
    ("wheel", "Big wheel, across", "in", INCH, 13, 4, 30),
    ("camera", "Camera height", "in", INCH, 45, 4, 90),
    ("cam_ahead", "Camera, in front of the middle of the big wheels", "in", INCH, 0.05 * 20 / 0.52, -40, 60),
    ("cam_side", "Camera, to the right of his middle", "in", INCH, 0, -30, 30),
    ("tilt", "Camera points down by", "degrees", 1, 15, -45, 80),
    ("fov", "Camera sees, side to side", "degrees", 1, 60, 20, 150),
    ("yaw", "Camera points to its right by", "degrees", 1, 0, -60, 60),
    ("lean", "Camera leans to its right by", "degrees", 1, 0, -30, 30),
    ("bend", "Its lens bends the picture by", "%", 0.01, 0, -80, 80),
    ("tow_out", "Tow post: how far it reaches past the back wheels", "in", INCH, 13, 0, 60),
    ("tow_up", "Tow post: its height", "in", INCH, 27, 6, 60),
    ("back_camera", "Back camera height", "in", INCH, 25, 4, 90),
    ("back_tilt", "Back camera points down by", "degrees", 1, 0, -45, 80),
    ("back_fov", "Back camera sees, side to side", "degrees", 1, 60, 20, 150),
    ("back_off", "Back camera, behind the middle of the big wheels", "in", INCH, 12, -40, 60),
    ("back_side", "Back camera, to the right of his middle", "in", INCH, 0, -30, 30),
    ("back_yaw", "Back camera points to its right by", "degrees", 1, 0, -60, 60),
    ("back_lean", "Back camera leans to its right by", "degrees", 1, 0, -30, 30),
    ("back_bend", "Back camera's lens bends the picture by", "%", 0.01, 0, -80, 80),
    ("speed", "Forward speed at setting 14", "feet a second", FOOT, 5.9, 0.2, 15),
    ("turn", "Turning speed at setting 14", "degrees a second", 1, 90, 5, 360),
    ("room_w", "Made-up room, side to side", "ft", FOOT, 16, 10, 60),
    ("room_l", "Made-up room, front to back", "ft", FOOT, 14, 10, 60),
]

# The TX1 moved from a tray on the tow post to its own mount on the seat post. What was measured or learned about the
# camera on its board before that is about the old place.
MOUNT = "seat post"
WITH_TX1 = ("back_camera", "back_tilt", "back_off", "back_side", "back_yaw", "back_lean")

# name, width, depth, height, and the place in the room: 0 is the left or front wall, 1 the opposite one
THINGS = [
    ("the couch", 1.9, 0.85, 0.8, 0.0, 1.0),
    ("the table", 1.1, 0.6, 0.75, 1.0, 0.75),
    ("a chair", 0.45, 0.45, 0.9, 0.72, 0.62),
    ("a box", 0.5, 0.4, 0.5, 1.0, 0.1),
    ("the shelf", 0.35, 0.9, 1.8, 0.0, 0.35),
]


LENS = {}                       # "fov" and "back_fov" of the cameras that he has now, if their lens is known, see sensors.lenses()


class Simulator(object):
    def __init__(self, clock=time.time):
        self._clock = clock
        self._lock = threading.RLock()
        self._set = {}                  # what the operator measured, in the units on the page
        self.dial = 5
        self.known = None              # returns (things, pose) of his map
        self.world = "room"            # or "known", with the id of a map in self.which, or None for the one he uses
        self.which, self.maps = None, lambda: []
        self._map = []
        self.tow = False                # the tow post is on him
        try:
            with open(PATH, encoding="utf-8") as f:
                saved = json.load(f)
            moved = saved.get("mount") != MOUNT
            self.tow = saved.get("tow") is True and not moved
            for key, _, _, _, _, lo, hi in FIELDS:
                v = saved.get("set", {}).get(key)
                if isinstance(v, (int, float)) and lo <= v <= hi and not (moved and key in WITH_TX1):
                    self._set[key] = v
        except (OSError, ValueError, AttributeError):
            pass
        self._last = clock()
        self._reset()

    def size(self, key):
        f = [f for f in FIELDS if f[0] == key][0]
        return self._set.get(key, LENS.get(key, f[4])) * f[3]

    def shape(self):
        """His outline: how far he reaches to the front, to the back and to a side of the middle of his big wheels.
        What is attached to him counts. It is taken to be as wide as he is, which it isn't, to be safe."""
        return self.size("axle"), max(0.05, self.size("length") - self.size("axle")) + (self.size("tow_out") if self.tow else 0.0), self.size("width") / 2

    def sizes(self):
        out = dict((f[0], self.size(f[0])) for f in FIELDS)
        out.update(back=self.shape()[1], tow=self.tow)
        return out

    def attach(self, on):
        """The tow post was put on or taken off."""
        with self._lock:
            self.tow = bool(on)
            self._halt()                # a way found before may not fit any more
            self._save()
            if self._hits(self.x, self.y, self.heading):
                self._reset()

    def _save(self):
        with open(PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"set": self._set, "tow": self.tow, "mount": MOUNT}, f, indent=1, sort_keys=True)
        os.replace(PATH + ".tmp", PATH)

    def things(self):
        if self.world == "known":
            return self._map
        w, l = self.size("room_w"), self.size("room_l")
        return [{"name": n, "x": sw / 2 + px * (w - sw), "y": sl / 2 + py * (l - sl), "w": sw, "l": sl, "h": h}
                for n, sw, sl, h, px, py in THINGS]

    def _reset(self):
        self.x, self.y, self.heading = self.size("room_w") * 0.45, self.size("room_l") * 0.35, 0.0
        if self.world == "known":
            self._map, (self.x, self.y, self.heading) = self.known(self.which) if self.which else self.known()
        self.v = self.w = 0.0
        self.arms = {"left": ARM_MIN, "right": ARM_MIN}
        self.roll = {"left": 0.0, "right": 0.0}
        self.bumps, self.note = 0, ""
        self._bump = None               # what he pushes against, and where he stood
        self._halt()

    def _halt(self):
        self._plan, self._step_left, self._hold, self._hold_left = [], 0.0, None, 0.0
        self._way = None                # from planner.route
        self._moved = [0.0, 0.0]

    # ------------------------------------------------------------- moving

    def _hits(self, x, y, heading):
        """The name of what he would touch there, or None."""
        me = corners(x, y, heading, *self.shape())
        w, l = self.size("room_w"), self.size("room_l")
        if self.world != "known" and (min(p[0] for p in me) < 0 or max(p[0] for p in me) > w or min(p[1] for p in me) < 0 or max(p[1] for p in me) > l):
            return "the wall"
        for t in self.things():
            if t.get("z", 0) < self.size("height") and overlap(me, corners(t["x"], t["y"], t.get("turn", 0), t["l"] / 2, t["l"] / 2, t["w"] / 2)):
                return t["name"]
        return None

    def _advance(self):
        now = self._clock()
        gap = now - self._last
        if gap > MAX_GAP_S or gap < 0:
            self._last, gap = now, 0.0
        while gap >= DT:
            gap -= DT
            self._last += DT
            self._tick()

    def _tick(self):
        want = None
        if self._hold is not None:
            want = self._hold
            self._hold_left -= DT
            if self._hold_left <= 0:
                self._hold = None
        elif self._plan:
            want = self._plan[0]
            self._step_left -= DT
        dial = pace(self.dial)
        if want is None and self._way:
            go = planner.follow(self._way, (self.x, self.y, self.heading), dial * self.size("speed"), dial * math.radians(self.size("turn")))
            if go is None:
                self._way, self.note = None, "Done: he is at %s." % self._way["name"]
            else:
                want = {"forward": go[0], "turn": go[1]}
        if want is not None and want.get("dial") is not None:
            dial = pace(want["dial"])
        elif want is not None and want.get("creep"):
            import creep
            g = creep.gears(want["creep"] == "ultra")
            dial = pace(0) * g["forward" if want["forward"] > 0 else "backward" if want["forward"] else "turn"]
        want = want or {}
        self._drive((want.get("forward") or 0.0) * dial * self.size("speed"),
                    (want.get("turn") or 0.0) * dial * math.radians(self.size("turn")))
        for side, up in (("left", robot_language.LEFT_ARM_UP), ("right", 1.0)):
            self.arms[side] = min(ARM_MAX, max(ARM_MIN, self.arms[side] + (want.get(side) or 0.0) * up * ARM_DEG_S * DT))
        if self._plan and self._hold is None and self._step_left <= DT / 2:
            self._plan.pop(0)
            if self._plan:
                self._step_left = self._plan[0]["seconds"]
            else:
                self._done()

    def _drive(self, v, w):
        for name, goal, top in (("v", v, self.size("speed")), ("w", w, math.radians(self.size("turn")))):
            most, now = top * DT / REACH_S, getattr(self, name)
            setattr(self, name, now + min(most, max(-most, goal - now)))
        if abs(self.v) < 1e-9 and abs(self.w) < 1e-9:
            return
        heading = self.heading + self.w * DT
        mid = self.heading + self.w * DT / 2
        x, y = self.x + self.v * DT * math.sin(mid), self.y + self.v * DT * math.cos(mid)
        hit = self._hits(x, y, heading)
        if hit and not self._hits(self.x, self.y, self.heading):
            self.v = self.w = 0.0
            if not self._bump or self._bump[0] != hit:
                self.bumps += 1
            self._bump = (hit, self.x, self.y, self.heading)
            self.note = "He bumped into %s." % hit
            self._way = None
            return
        if self._bump and (math.hypot(x - self._bump[1], y - self._bump[2]) > 0.05 or abs(heading - self._bump[3]) > 0.05):
            self._bump = None
        r = self.size("wheel") / 2
        for side, sign in (("left", 1), ("right", -1)):
            self.roll[side] = (self.roll[side] + (self.v + sign * self.w * self.size("width") / 2) * DT / r) % (2 * math.pi)
        self._moved[0] += self.v * DT
        self._moved[1] += self.w * DT
        self.x, self.y, self.heading = x, y, heading

    def _done(self):
        feet, deg = self._moved[0] / FOOT, math.degrees(self._moved[1])
        out = []
        if abs(feet) >= 0.05:
            out.append("%.1f feet %s" % (abs(feet), "forward" if feet > 0 else "back"))
        if abs(deg) >= 1:
            out.append("%d degrees to the %s" % (round(abs(deg)), "right" if deg > 0 else "left"))
        moved = "Done: he moved %s." % " and ".join(out) if out else "Done."
        self.note = self.note + " " + moved if self.note.startswith("He bumped") else moved

    # ------------------------------------------------------------- requests

    def go(self, name=None, place=None):
        """Find a way to a thing or a place, and set off."""
        self._halt()
        things = [t for t in self.things()]
        if self.world != "known":
            w, l = self.size("room_w"), self.size("room_l")
            things += [{"name": "the wall", "x": x, "y": y, "w": a, "l": b, "h": 2.3} for x, y, a, b in
                       ((w / 2, -0.05, w, 0.1), (w / 2, l + 0.05, w, 0.1), (-0.05, l / 2, 0.1, l), (w + 0.05, l / 2, 0.1, l))]
        things = [t for t in things if t.get("z", 0) < self.size("height")]
        target = None
        if name and name in ("start", "beginning", "door") and self.world != "known":
            place = (self.size("room_w") * 0.45, self.size("room_l") * 0.35)
            name = "the start"
        elif name:
            last = name.split(" ")[-1]
            hits = [t for t in things if t["name"].split(" ", 1)[-1] == name] or [t for t in things if t["name"].split(" ")[-1] == last]
            if not hits:
                self.note = "He knows no %s here." % name
                return
            target = min(hits, key=lambda t: planner.away(self.x, self.y, t))
            name = target["name"]
        way = planner.route(self.shape(), things, (self.x, self.y, self.heading), target, place)
        if "why" in way:
            self.note = way["why"]
            return
        way["name"] = name or "the place you tapped"
        self._way = way
        self.note = "On his way to %s." % way["name"]

    def say(self, text):
        if planner.destination(text):
            self.go(planner.destination(text))
            return
        cmd = robot_language.parse(text) or {"cmd": ""}
        kind = cmd["cmd"]
        if kind in ("halt", "estop"):
            self._halt()
            self.note = "Stopped."
        elif kind == "plan":
            self._halt()
            self._plan = [dict(s) for s in cmd["steps"]]
            self._step_left = self._plan[0]["seconds"]
            self.note = robot_language.describe(self._plan) + "."
        elif kind == "speed":
            to = cmd["to"] * MAX_DIAL if "to" in cmd else cmd["dial"] if "dial" in cmd else self.dial + cmd["by"]
            self.dial = int(min(MAX_DIAL, max(0, round(to))))
            self.note = "Speed is now %d out of %d." % (self.dial, MAX_DIAL)
        elif kind == "refuse":
            self.note = cmd["why"]
        elif kind in ("take", "release", "clear", "resume"):
            self.note = "Not needed here. In the simulator he always obeys."
        else:
            self.note = "Here he only knows the driving, arm and speed commands from Help. " + robot_language.EXAMPLE

    def _measure(self, values):
        new = dict(self._set)
        for key, label, unit, _, _, lo, hi in FIELDS:
            if key not in values:
                continue
            v = values[key]
            if v is None or v == "":
                new.pop(key, None)
                continue
            try:
                v = float(v)
            except (TypeError, ValueError):
                v = float("nan")
            if not lo <= v <= hi:
                return "%s must be from %g to %g %s." % (label, lo, hi, unit)
            new[key] = v
        full = dict((f[0], new.get(f[0], f[4])) for f in FIELDS)
        if full["axle"] >= full["length"]:
            return "The big wheels must be between the front and the back: the distance to them is longer than he is."
        self._set = new
        self._save()
        if self._hits(self.x, self.y, self.heading):
            self._reset()
        return None

    def request(self, data=None):
        """Do what the page asks, if anything, and return the state."""
        data = data if isinstance(data, dict) else {}
        action, error = data.get("action"), None
        with self._lock:
            self._advance()
            if action == "drive":
                want = {}
                for k in ("forward", "turn", "left", "right"):
                    try:
                        want[k] = min(1.0, max(-1.0, float(data.get(k) or 0)))
                    except (TypeError, ValueError):
                        want[k] = 0.0
                    if want[k] != want[k]:
                        want[k] = 0.0
                if any(want.values()):
                    if self._plan or self._way:
                        self._halt()
                    self._hold, self._hold_left = want, HOLD_S
                    self.note = self.note if self._bump else ""
                else:
                    self._hold = None
            elif action == "say":
                self.say(str(data.get("text") or "")[:300])
            elif action == "go":
                try:
                    place = float(data.get("x")), float(data.get("y"))
                    if max(abs(place[0]), abs(place[1])) < 100:
                        self.go(place=place)
                except (TypeError, ValueError):
                    error = "Where to?"
            elif action == "halt":
                self._halt()
                self.note = "Stopped."
            elif action == "reset":
                self._reset()
            elif action == "world":
                self.world = "known" if data.get("to") in ("known", "map") and self.known else "room"
                self.which = str(data.get("id") or "") or None if data.get("to") == "map" else None
                self._reset()
            elif action == "dial":
                try:
                    self.dial = int(min(MAX_DIAL, max(0, int(data.get("dial")))))
                except (TypeError, ValueError):
                    error = "The speed must be a number."
            elif action == "attach":
                self.attach(data.get("on") is True)
            elif action == "set":
                error = self._measure(data.get("values") if isinstance(data.get("values"), dict) else {})
            elif action:
                error = "Unknown action."
            out = self._state()
        if error:
            out.update(ok=False, error=error)
        return out

    def _state(self):
        return {"ok": True, "x": self.x, "y": self.y, "heading": self.heading, "arms": dict(self.arms), "roll": dict(self.roll),
                "dial": self.dial, "world": self.world, "which": self.which, "maps": self.maps(), "bumps": self.bumps, "note": self.note, "busy": bool(self._plan or self._way),
                "way": [[self.x, self.y]] + [[p[0], p[1]] for p in self._way["points"]] if self._way else [],
                "size": self.sizes(), "things": self.things(),
                "fields": [{"key": k, "label": label, "unit": unit, "value": self._set.get(k, d), "guess": k not in self._set}
                           for k, label, unit, _, d, _, _ in FIELDS]}


_SIM = None
_LOCK = threading.Lock()


def _get():
    global _SIM
    with _LOCK:
        if _SIM is None:
            _SIM = Simulator()
        return _SIM


def practice_in(known, maps=lambda: []):
    """known(id of a map or None) returns (things, (x, y, heading)): the world as he believes it. maps() lists the maps that rest: [{"id", "name"}]."""
    _get().known, _get().maps = known, maps


def pace(dial):
    """Which part of his full speed a full stick gives at this speed setting, 0 to MAX_DIAL."""
    return SLOWEST + (1.0 - SLOWEST) * max(0, min(MAX_DIAL, dial or 0)) / float(MAX_DIAL)


def opens_s(x, y, dial):
    """How long the stick must be held like this, x and y in percent, from a stop until his brake is open: about 2 seconds at half of it at the slowest
    setting, less with more, and very long close to the least that moves him. For the made-up wheelbases, see BRAKE.md"""
    push = max(abs(x), abs(y)) / 100.0 * pace(dial) / pace(0)
    return min(8.0, max(0.4, 2.0 * 0.3 / max(0.01, push - 0.2)))


def size(key):
    """One of his measurements, in metres, or as it is on the page for angles."""
    return _get().size(key)


def sizes():
    return _get().sizes()


def shape():
    """His outline with what is attached to him, see Simulator.shape."""
    return _get().shape()


TOW = r"(?:tow(?:ing)?[ -]?(?:post|bar|hitch|attachment|mount|arm)|attachment)"


def attachment_chat(s):
    """Answer a cleaned message about what is attached to him, or None."""
    if re.match(r"^what(?:'s| is| do you have| attachments? do you have)? ?(?:attached|hitched|connected|on)?(?: to| on| behind)? ?(?:you|your back|your hitch)?$", s) and \
            re.search(r"attach|hitch", s) or re.match(r"^(?:do you have|is|are) (?:your |the |a )?%s(?: on| attached| connected)*$" % TOW, s):
        if not _get().tow:
            return "Nothing is attached to me."
        return "My tow post. It reaches about %d inches past my back wheels, so I need more room behind me and when I turn." % round(size("tow_out") / INCH)
    m = re.match(r"^(?:(?:i|we) (?:have |just )*(?P<off>took|removed|detached|unhooked)(?: off)? (?:your |the )?%s(?: off)?|(?:your|the) %s is (?:now )?(?P<gone>off|gone|removed|detached))(?: now)?$" % (TOW, TOW), s)
    if m:
        _get().attach(False)
        return "OK, my tow post is off. I count on being %d inches long again." % round(size("length") / INCH)
    if re.match(r"^(?:(?:i|we) (?:have |just )*(?:attached|put on|put|added|mounted|connected|installed) (?:your |the |a )?%s(?: on| back on)?|(?:your|the) %s is (?:now )?(?:back )?(?:on|attached|mounted|connected))(?: now)?$" % (TOW, TOW), s):
        _get().attach(True)
        return "OK, my tow post is on. I count on it reaching %d inches past my back wheels." % round(size("tow_out") / INCH)
    return None


TWO_AHEAD = False       # a camera beside the one in front looks ahead, set by sensors.py. Then that one is his floor camera


def called(which):
    """What a camera is called: by where it looks. "front" is the one that shows how he moves, "up" the one that sees faces."""
    return "back camera" if which == "back" else "floor camera" if which == "front" and TWO_AHEAD else "front camera"


def camera_ahead():
    """How far his front camera is in front of the big wheels' axle."""
    return size("cam_ahead")


def mount(back=False):
    """How a camera sits: height, how far it points down and how wide it sees in degrees, how far it is from the
    axle in the direction it looks and to the right of his middle as it looks, and whether that is backward."""
    if back:
        return {"camera": size("back_camera"), "tilt": size("back_tilt"), "fov": size("back_fov"), "ahead": size("back_off"), "side": -size("back_side"), "yaw": size("back_yaw"), "lean": size("back_lean"), "bend": size("back_bend"), "back": True,
                "known": any(size(k) != d for k, d in (("back_tilt", 0), ("back_fov", LENS.get("back_fov", 60)), ("back_yaw", 0)))}      # else it is only assumed
    return {"camera": size("camera"), "tilt": size("tilt"), "fov": size("fov"), "ahead": camera_ahead(), "side": size("cam_side"), "yaw": size("yaw"), "lean": size("lean"), "bend": size("bend"), "back": False}


def request(data=None):
    return _get().request(data)
