#!/usr/bin/env python3
"""What he believes about the world around him: a small map of things, walls and himself.

It is built from four sources, and each belief keeps how sure he is:
  detector   the boxes of the on-board detector (free, whenever it runs)
  sight      things he was shown before and knows again by their details (sight.py). Free, by himself
  look       the camera pictures shown to the chosen API in one request, only when a person presses the
             button. The API names things and marks them in the picture. Where they
             stand is computed here from the camera's height, tilt and angle, because models are bad at
             distances; their own guess counts little and is corrected by what the operator said before
  told       corrections. They win over everything, and things in told places tell him where he is

Between looks he keeps track of himself from the wheel commands, which drifts, so `err` grows.
Saved in awareness.json. Metres and radians, x right, y forward, heading 0 along y and growing to the
right, from where he stood when the map began. The page draws it, simulator.py can practice in it, and
chat() answers and takes corrections in words.
"""
import collections
import contextlib
import json
import math
import os
import re
import sys
import threading
import time
import traceback

import numpy as np

import deep_ride
import depth
import eyes
import floor_cam
import along
import walls
import fusion
import gyro
import lidar
import maps
import near
import performance
import scheduler
import sensor_topics
import scans
import sight
import apart
import motion
import motion_priority
import map_msgs
import relief
import rebuild
import name_map
import restitch
import rest
import simulator
import solid
import votes
import weld
import spots
import steering
import stitch
import trt_detector

PATH = os.path.join(simulator.ROOT, "awareness.json")
TURN_SPOT_M, TURN_STEP, TURN_FULL, TURN_MOST = 0.35, math.radians(8), math.radians(385), 60     # a turn that tells how the back camera sits: from one spot, a photo each so far, all of it and a little more
LEAP_M = 1.0                        # metres: moved by more at once on his map, that is written down
BLINDLY_M = 6.0                 # so far he counts by what his wheels are told alone, while nothing sees how far he really goes
FAST_V = 0.35                       # metres a second: faster than this, a photo that nothing nearby agrees with stays off the map
try:
    with open("/proc/sys/kernel/random/boot_id") as _f:
        BOOT = _f.read().strip()        # another one each time that the computer starts
except (OSError, IOError):
    BOOT = ""
FOOT = simulator.FOOT
MAX_THINGS = 80
MAX_WALLS = 24
FAR_OFF = 1.0, 0.5      # metres and radians: one photo alone doesn't put him farther away than that
DRIFT = 0.25, 3.0               # coming back to where he has been shows how far off his count is by now: so much of the way since then, and so many metres at most
REACH = 0.5, 1.3                # he weighs 300 lb: since his place was last known he is at most so many metres, and so many times what he drove, away from there
ROOTED_M = 0.2                  # while he stands nothing moves him farther than this at once
REACH_M = 9.0                   # nothing is believed to be farther away
MOVERS = ("person", "man", "woman", "child", "dog", "cat")
MOVER_S = 45.0                  # they are forgotten after this
SIGHT_S = 3.0                   # between looks for what he knows, while he stands
COUNT_S, VOTE_S = 0.15, 1.5     # his moves are counted again after so long within a step; the scanner votes for the page this often
ONCE_S = 600.0                  # what only the detector saw, and hardly, is forgotten after this
MAP_SURE = 0.5                  # only things the detector is this sure of are named on his map: many weaker COCO names were wrong, and named things count as obstacles
SAME = {"sofa": "couch", "settee": "couch", "loveseat": "couch", "television": "tv", "tv monitor": "tv", "tvmonitor": "tv", "monitor": "tv",
        "dining table": "table", "diningtable": "table", "coffee table": "table", "desk": "table", "potted plant": "plant", "pottedplant": "plant",
        "cardboard box": "box", "bookshelf": "shelf", "bookcase": "shelf", "man": "person", "woman": "person", "human": "person", "office chair": "chair"}
WIDE = {"couch": 1.9, "bed": 1.5, "table": 1.2, "door": 0.85, "shelf": 0.9, "tv": 1.0}
# depth in metres when nothing says otherwise
DEPTH = {"couch": 0.9, "bed": 2.0, "table": 0.7, "chair": 0.5, "shelf": 0.35, "tv": 0.1, "door": 0.08, "window": 0.08, "person": 0.35, "refrigerator": 0.75}
# One short request, and an answer of bare rows: every word of both is paid for. What is asked for is exactly what _rows() reads.
SYSTEM = (
    "You map a room for a small wheeled robot from its camera pictures. Reply with this JSON only, without spaces or comments:\n"
    "{\"things\":[[picture,\"name\",x1,y1,x2,y2,floor,feet,deep,sure]],\"walls\":[[picture,x1,y1,x2,y2]]}\n"
    "picture: its number. x,y: whole percent of its width and height, 0,0 is the top left. The box is tight around the whole thing. "
    "floor: 1 if the lowest edge of the box is where the thing stands on the floor, else 0. feet: distance from the camera to its near side. "
    "deep: its size from front to back in feet. sure: 0 to 100.\n"
    "walls: the straight line where a wall meets the floor, from its left to its right visible end. Leave out walls whose lower edge is hidden.\n"
    "At most 20 things for each picture. First what the robot could bump into: furniture, boxes, appliances, doors, people. Then what stays in place and is easy to know again: "
    "windows, shelves, pictures on a wall. Only what you really see, with short common names. Leave out loose small stuff, floor and ceiling, and parts of the robot at the edges: "
    "green metal arms, a green basket, a gray post, a tray with a circuit board and antennas.")


def in_view(things):
    """What a picture shows, in a sentence for the local model: only what the API was sure of, with the side it is on."""
    said = []
    for t in things:
        name, box = _name(t.get("name")), t.get("box")
        box = [_num(b, -5, 105) for b in box] if isinstance(box, (list, tuple)) and len(box) == 4 else [None]
        if name and None not in box and (_num(t.get("sure"), 0, 1) or 0) >= 0.7:
            x = (box[0] + box[2]) / 2
            said.append("%s %s %s" % ("an" if name[0] in "aeiou" else "a", name, "on the left" if x < 36 else "on the right" if x > 64 else "in the middle"))
    return "I see %s." % (", ".join(said[:-1]) + " and " + said[-1] if len(said) > 1 else said[0]) if said else ""


def _rows(got, pictures):
    """The answer of an API as [(things, walls)] for each picture. Raises ValueError if it is something else."""
    if not isinstance(got, dict) or not isinstance(got.get("things"), list):
        raise ValueError("the answer was not a list of things")
    out = [([], []) for _ in range(pictures)]
    for t in got["things"]:
        if isinstance(t, dict):                 # some models insist on names
            out[0][0].append(t)
        elif isinstance(t, list) and len(t) >= 7 and t[0] in range(1, pictures + 1):
            t = t + [None] * 3
            sure = _num(t[9], 0, 100)
            out[t[0] - 1][0].append({"name": t[1], "box": t[2:6], "on_floor": t[6] in (1, True), "distance_ft": t[7], "depth_ft": t[8], "sure": sure / 100 if sure is not None and sure > 1 else sure})
    for w in got.get("walls") if isinstance(got.get("walls"), list) else []:
        if isinstance(w, dict):
            out[0][1].append(w)
        elif isinstance(w, list) and len(w) == 5 and w[0] in range(1, pictures + 1):
            out[w[0] - 1][1].append({"from": w[1:3], "to": w[3:5]})
    return out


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
    walls = None

    def __init__(self, grab=None, wheels=None, tracks=None, ask=None, clock=time.time, seen=None, places=None, back=None, laser=None, shots=None, detect=None):
        self.shots = shots              # () -> [(picture, his moves since the last seen(), parts that show himself, whether that camera looks backward)]
        self.detect = detect            # detect(jpeg) -> boxes, like tracks(), or None if the detector is not there or busy
        self.grab = grab                # newest JPEG, or None
        self.wheels = wheels            # (x, y, dial) that the wheels are being told, or None if unknown
        self.told = None                # told(since) -> (now, [(seconds, what wheels() was)]), so that no command is lost when he comes late
        self._told_to = None
        self.tracks = tracks            # boxes of the detector
        self.fusion = None              # fusion.Fusion: he goes by all that tells how he moves, together
        self.waits = None               # () -> whether the next picture of the cameras will tell what happens now
        self.seen = seen                # take() of eyes.Eyes: how he moved, by the camera
        self.places = places            # () -> [(places measured by one camera, its mount)], see eyes.Eyes.places
        self.back = back                # newest JPEG of the camera that looks backward, or None
        self.laser = laser or (lambda: [])      # points of the laser scanner, from the axle
        self.pulls, self._drove = {}, None      # on the last drive: {what put him elsewhere on the map: [times, metres]}; his place when it began, until it is in the log
        self.trouble = None                     # what last went wrong in tick(), for the page and the file of a map
        self.draws = False                      # whether _draw_floor() runs
        self.doing, self.votes = "", votes.Votes()
        self._map_task_note = None          # his map note when a person last started a mapping task, see map_msgs.py              # where the laser scanner hit something again and again, for looking at
        self.solid = solid.Solid()              # what was measured to stand anywhere on this map
        self.shape = None                       # shape() of it
        self.depth, self._deep, self._own = None, None, depth.Own()        # take() of depth.Depth; the newest: (packed, his moves then, back, when)
        self._beam = None                       # what the laser scanner saw when the picture at hand was taken [(right, forward, up)]. None: it sees it now
        self.near, self._swept = near.Near(clock), 0.0
        self._voted, self._counted, self._took = -99.0, 0.0, [0.0, 0.0]         # when his scanner voted last, when his moves were counted; the longest wait and count
        self.floor_cam = None                   # floor_cam.FloorCam: what stands on the floor ahead, by each picture alone
        self.steering = steering.Steering()
        self.motion = motion.Motion(self.steering)
        self.odo, self.odo_off = (0.0, 0.0, 0.0), [0.0, 0.0]    # his moves added up, whatever landmarks say; how far off that may be by now
        self._moment, self._known_at, self._blindly = None, None, 0.0
        self.view = simulator.mount()   # the camera that the picture at hand is from
        self.by = ""                    # what his last move was measured with: "camera" (and the wheels) or "wheels" alone
        self.ask = ask                  # ask(provider, system, text, jpeg) -> dict
        self._clock = clock
        self._lock = sensor_topics.TimedLock(threading.RLock(), "awareness._lock")
        self._telling = sensor_topics.TimedLock(threading.RLock(), "awareness._telling")        # held while what is around him is half told, see tick(). Never to be taken by somebody who has the other one
        self.topics = sensor_topics.TopicBus(clock=time.monotonic)
        self._views_local = threading.local()   # the moment of this thread's last _views_now()
        self._stop = threading.Event()
        self.busy, self.note = False, ""
        self.teach = None               # teach(provider, jpeg, words): what a picture shows, for the local model
        self.sight, self._paired, self.knew, self._sighted = sight.Sight(), [], [], 0.0     # knew: ids of what he knows again in the picture now
        self.trip, self._told_at = [0.0] * 6, -99.0     # since he last set off: way and turn the wheels were told, way and turn seen, moments, moments seen
        self._changed, self._saved, self._ticked, self._still_since, self._detected = False, 0.0, None, 0.0, 0.0
        self._empty()
        try:
            with open(PATH, encoding="utf-8") as f:
                got = json.load(f)
            got["pose"] = dict(self.m["pose"], **got.get("pose") or {})     # older versions didn't keep how sure he is of his direction
            self.m.update(got)
            self.m.pop("auto", None)        # older versions could look again by themselves, with an API
        except (OSError, ValueError, TypeError, AttributeError):
            pass
        if not maps.good_id(self.m.get("map")):
            self.m["map"], self._changed = maps.new(), True
        self.recheck = False
        self.front = lambda: None       # (number, picture) of the first camera that gives one
        self.now = None                 # what whoever steers him needs, without waiting for the lock: see _tell_now()
        self.taps = None                # () -> [fusion.Tap] of his own for each sensor that sees how far he goes, for drive_to.py
        self.moves = None               # () -> whether he is seen to move, while he drives by himself: what nobody saw doesn't count then
        self.looks = None               # () -> [(name, frame() of a camera, its mount)]
        self.rider = None               # scans.Rider, which follows him by the laser scanner
        self.felt = None                # gyro.Gyro, the motion sensor
        self.walls = None               # walls.Walls, the map that the laser scanner draws, and his place on it
        self._owed = []                 # [(map, was, is_, err)] from walls.py that isn't counted yet, see by_walls()
        self._lined = 0.0               # when he last lined himself up with the map by it
        self.up = None                  # () -> (picture, when, how the camera sits) of his face camera, or None: see sensors.face_photo()
        self.glance, self.glanced = None, {}    # weld.Glance; how often photos from other spots told where he looks
        self.welder, self._welded = None, None                  # weld.Welder; what it found, until he stands
        self.raw = None                 # () -> [(picture, parts of him in it, back, how it sits if it is the face camera)] of the cameras now, whether or not they can tell how he moves
        self.survey = None              # set by around.py: photos only when it asks for them. {"seen": {back: view}, "done": bool,
                                        # "round": numbers of the views that he kept on this spot, "snap": photos from before, see snap()}
        if self.m["map"] and maps.set_apart(self.m["map"], self.m):         # it was opened from a file before that was done there
            self._changed = True
        self.stitch = stitch.Stitch(folder=maps.folder(self.m["map"])) if stitch.on() else None
        self.votes.home = lambda: self.stitch.folder if self.stitch is not None else None
        self._measured, self._looked_at, self._stitched, self._fits, self._elsewhere = [], 0.0, 0.0, 0, 0
        # After a start somebody may have carried him, so his place counts only once he has seen something there that he knows.
        self.unsure, self._misses, self._missed, self._odd, self._since, self._strange = bool(self.stitch and self.stitch.views), 0, [], set(), None, 0
        # carried: he was switched off since, so he may stand anywhere. strange: he goes on with his map, but knew nothing on it again
        self.carried, self.strange, self._calm = self.unsure and self.m.get("boot") not in (None, BOOT), False, -99.0
        self.like, self._unlike = None, set()       # another map that seems to show the same place; those of which a person said no
        self.seen_as, self.better = "", None        # how he last found his place; {"tilt", "fov", ...} that would fit his pictures better
        self._refit = False
        self._undo_is = None, False
        self._naming = None                     # what the detector is asked about a photo, see name_views()
        self._turned, self._back_tried, self.back_why = [], [], ""      # photos of the back camera from this turn [(JPEG, his count, parts of him in it)], see _learn_back()
        self._again = 0.0                       # when to look for photos that hang together with nothing
        self.waiting = 0                        # photos of a round that still have to go on the map, see around.py
        self.coming = None                      # a map that is read from a file: {"done", "n", "of", "error"}
        self._clear = None, None                # number and picture of the photo that a new one was last compared with, see _clearer()
        self._said = None                       # what he has recognized since he doesn't know where he is, see _by_photos()
        self._glances = [-99.0, 0]              # when to look next, and how often in a row it was not what he expected, see _looks_wrong()
        self._sees = {}                         # {whether it is the back camera: (when, whether there was enough to see for it)}
        self._drove_m, self._claims = 0.0, []                 # metres driven since then, and who said meanwhile that he is out of reach of it
        self._settled, self._said_rooted = None, -99.0         # (map, his moves added up) when his place was last settled
        self._witness = None                    # where one photo says that he is, while he doubts his place, see _vouched()
        self._faced, self._said_odd = None, -99.0       # which way he looked when he last recognized something, and the sum of the motion sensor then
        self._held, self._said_held = None, -99.0       # (camera, where, when) of a photo that shows another part of the map, but he can't be there
        self._search, self._other = {}, None    # when to look again on the whole map for what he sees; where one photo says that he is, see _seen_elsewhere()
        self._straight, self._learned, self._tied = 0.0, [], (0, 0.0)      # when to look again; what came of it, see _straighten()
        self.asking, self._restitched = False, None      # see restitch()
        self.all_names, self._to_name = None, (None, 0)  # see name_all(): {"done", "of", "stop"} while it asks; photos that it could ask about
        self.building = None                    # what rebuild() is at: {"part": 0..1, "what": words, "stop": whether it should}

    def _empty(self):
        self.m = {"pose": {"x": 0.0, "y": 0.0, "h": 0.0, "err": 0.05, "herr": 0.03}, "things": [], "walls": [], "wrong": [], "ratios": [],
                  "next": 1, "looked": None, "watch": True, "map": None, "mapping": True, "lost": False}

    def _save(self, force=False):
        now = self._clock()
        if not self._changed or (not force and now - self._saved < 30.0):
            return
        self._changed, self._saved = False, now
        with open(PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(dict(self.m, boot=BOOT), f)
        os.replace(PATH + ".tmp", PATH)
        self.votes.save()

    # ------------------------------------------------------------- where he is

    def _count(self):
        """His moves since the last time, and so his place: with the lock, and quick. Whether the cameras are still at work on theirs."""
        now = self._clock()
        asked = time.monotonic()
        # What the wheels and the sensors say is asked before the lock: those calls can wait for robot_service._lock or the
        # sensors, and nobody else should wait for _lock meanwhile. Only this thread counts his moves (tick and _between).
        early = None
        if not self._holds_lock():
            w0 = self.wheels() if self.wheels else None
            t0 = self.told(self._told_to) if self.told else None
            waiting0 = bool(self.m["watch"] and self.waits and self.waits())
            early = (w0, t0, waiting0, self.seen() if self.seen and not waiting0 else None)
        with self._lock:
            begun = time.monotonic()
            self._settle_walls()
            gap = 0.0 if self._ticked is None else min(0.5, max(0.0, now - self._ticked))
            self._ticked = now
            if early is None:
                w = self.wheels() if self.wheels else None
            else:
                w = early[0]
            parts = [(gap, w)]
            if self.told:
                self._told_to, parts = early[1] if early is not None else self.told(self._told_to)
                parts = parts or [(0.0, w)]
                gap = sum(p[0] for p in parts)
            if early is None:
                waiting = bool(self.m["watch"] and self.waits and self.waits())
                got = self.seen() if self.seen and not waiting else None
            else:
                waiting, got = early[2], early[3]
            least = 6 if self.motion.creep is None else 0
            told = any(c and max(abs(c[0]), abs(c[1])) > least for _, c in parts)
            if told:
                if now - self._told_at > 3.0:
                    self.trip, self.pulls = [0.0, 0.0, 0.0, 0.0, 0, 0], {}
                    for v in getattr(self.seen, "sums", {}).values():
                        v[:] = 0.0, 0.0
                self._told_at, self._drove = now, self._drove or self._pose()
            elif self._drove and now - self._told_at > 2.0:
                self._say_drive()
            self.steering.tick(now, w, (0.0, 0.0, 0.0, True) if waiting else got)
            use = got if self.m["watch"] else None
            went = (0.0, 0.0, 0.0)
            wheeled, steps = [0.0, 0.0], []
            for n, (dt, c) in enumerate(parts):         # the cameras tell about all of it at its end
                last = n == len(parts) - 1
                side, way, turn, off, hoff, saw = self.motion.step(c, use if last else None, dt, waiting or not last)
                went = motion.add(went, (side, way, turn))
                steps.append((dt,) + self.motion.aim + ((self.motion.v, self.motion.w),))
                wheeled = [wheeled[0] + abs(self.motion.v) * dt, wheeled[1] + abs(self.motion.w) * dt]
            side, way, turn = went
            all_of = None
            if self.fusion is not None and self.m["watch"]:         # motion.py goes on learning what the wheels do
                self.fusion.wheels = tuple(self.motion.off["wheels"])
                (side, way, turn), off, hoff, saw, all_of = self.fusion.tick(self._told_to if self.told and self._told_to else time.monotonic(), steps)
                waiting = False
            side, way = self._believed(side, way, saw or not self.m["watch"] and not use and not waiting)
            if now - self._told_at < 1.0:
                add = (wheeled[0], wheeled[1], abs(got[1]) if got else 0.0, abs(got[2]) if got else 0.0, 1, got is not None or waiting)
                self.trip = [a + b for a, b in zip(self.trip, add)]
            if told or self.motion.v or self.motion.w or abs(way) + abs(side) + abs(turn) > 0.002:
                self.by = all_of if all_of else self.by if waiting and self.by else got[5] if got and len(got) > 5 else "laser" if got and len(got) > 4 and got[4][0] is not None else "gyro" if got and len(got) > 4 else "camera" if saw else "wheels"
                p, self.odo = self.m["pose"], motion.add(self.odo, (side, way, turn))
                x, y, h = stitch.add(self._pose(), (side, way, turn))
                self._drove_m += max(math.hypot(side, way), wheeled[0])
                self.odo_off = [self.odo_off[0] + off, self.odo_off[1] + hoff]
                p.update(x=x, y=y, h=_turned(h), err=min(5.0, p["err"] + off), herr=min(1.5, p["herr"] + hoff))
                self._still_since, self._changed = now, True
                self.near.moved(side, way, turn)
                try:
                    self._watch_turn()
                except Exception as e:
                    print("[awareness] turn: %r" % e)
            self._tell_now()
            self._counted = time.monotonic()
        self._took = [max(p) for p in zip(self._took, (begun - asked, self._counted - begun))]
        return waiting

    @contextlib.contextmanager
    def whole(self):
        """What is around him, his place and his moves, all of one moment and after all his senses have told. For whoever drives by it. That may have to wait
        for the rest of a step. Who only asks for his place takes the lock alone."""
        with self._telling, self._lock:
            yield

    def _between(self, waiting):
        """Called between the parts of a step that take long: his moves are counted again if that was too long ago. In this thread, so that what was seen
        always goes with where he stands."""
        return self._count() if time.monotonic() - self._counted > COUNT_S else waiting

    def tick(self):
        """Follow the wheels and the detector. Called a few times a second. What is around him takes a busy TX1 a second and more. So nobody has to wait for
        that: the lock is only held while his moves are counted, and that is done in between, too. _telling is held until all his senses have told: one of them may
        clear what the next one sees there. Whoever drives by it takes _telling first, see whole(), and only then the lock."""
        now, self._took = self._clock(), [0.0, 0.0]
        waiting, begun = self._count(), time.monotonic()
        seen_places = list(self.places()) if self.places and not waiting else []
        deep = self.depth() if self.depth else None
        deep_ready = None
        if deep:
            try:
                deep_ready = self._prepare_distances(deep, now)
            except Exception as e:                  # one sense less must not cost him the others
                print("[awareness] distances: %r" % e)
        swept_ready, beam = None, None
        if now - self._swept > 0.5:
            self._swept, beam = now, self.laser()
            if len(beam):
                s = lidar.SCANNER.set if lidar.SCANNER is not None else lidar.DEFAULTS
                floor = [q[:3] for q in lidar.SCANNER.beams() if not q[3] and abs(q[2]) < lidar.FLOOR_M] if lidar.SCANNER is not None else []
                swept_ready = ((s["right"], s["ahead"], s["height"]), [(r, f, u) for (r, f), u in zip(beam, lidar_heights(beam))], floor)
        self._between(waiting)
        with self._telling:
            for spots, view in seen_places:
                if spots and self.stitch is not None:
                    with self._lock:
                        if self.m["mapping"]:
                            p = self.m["pose"]
                            self._measured = (self._measured + [((p["x"], p["y"], p["h"]), [q[:3] for q in spots], view["back"])])[-20:]
                if spots:
                    self.near.viewed(view)              # it gave places, so it isn't dark or covered
                if self.m["watch"]:
                    self.near.add(spots, (-view["ahead"] if view["back"] else view["ahead"], view["camera"], (-1 if view["back"] else 1) * (view.get("side") or 0.0)))
            if seen_places:
                self.topics.publish("look", {"count": len(seen_places), "spots": sum(len(sp) for sp, _ in seen_places)})
            if deep_ready is not None:
                self._apply_distances(deep_ready)
                self.topics.publish("depth", {"odo": tuple(self.odo), "back": bool(deep_ready[0][2]), "points": len(deep_ready[1]) if deep_ready[1] is not None else 0})
            if swept_ready is not None:
                self.near.swept(*swept_ready)
                self.topics.publish("laser", {"origin": swept_ready[0], "count": len(swept_ready[1]), "floor": len(swept_ready[2])})
            self._publish_around(beam)
        self._between(waiting)
        if self.moves is None and not motion_priority.held() and now - self._voted > VOTE_S:           # that is only for the page, and takes a busy TX1 a while
            self._voted = now
            self._vote()
            self._between(waiting)
        with self._lock:
            for th in list(self.m["things"]):
                gone = MOVER_S if th["name"] in MOVERS else ONCE_S if th["by"] == "detector" and th["sure"] < 0.3 else None
                if gone and not th["told"] and now - th["seen"] > gone:
                    self.m["things"].remove(th)
                    self._changed = True
            still = now - self._still_since > 1.0
            if self.tracks and still and self.placed() and now - self._detected >= 2.0:
                self._detected = now
                self._see([{"name": b["label"], "box": [b["box"][0], b["box"][1], b["box"][0] + b["box"][2], b["box"][1] + b["box"][3]],
                            "on_floor": True, "sure": b.get("conf", 0.5) * 0.5} for b in self.tracks() if b.get("box")], [], 0.75, "detector")
            self._save()
        performance.took("step", tuple(self._took) + (time.monotonic() - begun,))

    def _watch_turn(self):
        """While nobody knows yet how his back camera sits, its photos of any turn on the spot are kept, whoever turns him: a full one tells it."""
        a, t = self.odo, self._turned
        if t and math.hypot(a[0] - t[0][1][0], a[1] - t[0][1][1]) > TURN_SPOT_M:
            t[:] = []
        if t and abs(a[2] - t[-1][1][2]) < TURN_STEP or self.raw is None or not self.m["watch"] or simulator.mount(True)["known"]:
            return
        got = next((s for s in self.raw() if s[2] and not (len(s) > 3 and s[3])), None)
        if got is not None:
            t.append((stitch.cv2.imencode(".jpg", stitch.small(got[0]), [stitch.cv2.IMWRITE_JPEG_QUALITY, 88])[1].tobytes(), a, got[1]))
            del t[:-TURN_MOST]

    def _learn_back(self, st, busy):
        """How far down his back camera points and how wide it sees, from its own photos of a full turn. True if he tried."""
        if simulator.mount(True)["known"]:
            self._turned[:] = []
            return False
        sets, t = [], list(self._turned)
        if len(t) >= 12 and abs(t[-1][1][2] - t[0][1][2]) > TURN_FULL:
            sets.append((("turn", len(t), t[0][1]), None))
        backs = [v for v in st.views if v.back and v.jpeg and v.cam is None]
        if len(backs) >= 12:                    # and those on the map from one spot, wherever he is now: maybe he has seen enough already
            at = np.array([v.pose[:2] for v in backs])
            near_ = np.hypot(at[:, None, 0] - at[None, :, 0], at[:, None, 1] - at[None, :, 1]) < 0.4
            order = sorted(range(len(backs)), key=lambda i: (-near_[i].sum(), -i))
            rest_ = np.ones(len(backs), bool)
            for i in order:                     # the spot with the most photos first, then others
                here = [backs[k] for k in np.flatnonzero(near_[i] & rest_)]
                if rest_[i] and len(here) >= 12 and len(sets) < 4:
                    sets.append((("map", len(here), here[0].n), here))
                    rest_ &= ~near_[i]
        for key, views in sets:
            if key in self._back_tried or key[0] == "map" and list(key) in (restitch.kept(st).get("back_tried") or []):
                continue
            said, self.note = self.note, "He works out from a full turn how his back camera sits..."
            try:
                if views is None:
                    views = []
                    for n, (jpeg, _, stuck) in enumerate(t):
                        if busy():
                            return True
                        v = st.look(stitch.cv2.imdecode(np.frombuffer(jpeg, np.uint8), 1), True, None, stuck, quick=True)
                        v.n, v.jpeg, v.pose = -1 - n, jpeg, (0.0, 0.0, 0.0)
                        views.append(v)
                got = spots.back_alone(st, views, busy)
                if busy():
                    return True
                self._back_tried.append(key)
                if key[0] == "map":             # nor again after a restart
                    restitch.keep(st, back_tried=((restitch.kept(st).get("back_tried") or []) + [list(key)])[-50:])
                new, edges = {"back_tilt": got[0], "back_fov": got[1]} if got else {}, {}
                if new:
                    st.back_alone = True
                    new, edges = spots.believable(st, views, new)
            finally:
                self.note = said
            print("[awareness] the back camera by its own %d photos (%s): %s; upright edges: %s; taken: %s" % (len(views), key[0], got, edges, sorted(new)))
            self.back_why = "" if new else "The %d photos of it from one turn %s" % (len(views), "don't agree with the upright edges in them" if got else "have a gap, or don't close to a full circle")
            if new:
                new = dict((k, round(v, 1) or 0.1) for k, v in new.items())         # 0 would mean that nobody knows
                if not simulator.request({"action": "set", "values": new}).get("error"):
                    if BACK_EYES is not None:
                        BACK_EYES.level.clear()
                    self.near.clear()
                    self.better, self._refit = None, bool(st.views)
                    self.note = "A full turn showed him how his back camera sits: it points %s by %g\u00b0 and sees %g\u00b0. Its photos go on the map now." % ("down" if new["back_tilt"] > 0 else "up", abs(new["back_tilt"]), new["back_fov"])
            return True
        return False

    def back_words(self):
        """For the page, while its photos aren't shown: how far he is with that."""
        t = list(self._turned)
        far = min(360, int(round(math.degrees(abs(t[-1][1][2] - t[0][1][2]))))) if t else 0
        return "Turn him once around on the spot, by hand or with Take photos all around. So far: %d of 360\u00b0, %d photos.%s" % (far, len(t), " " + self.back_why + "." if self.back_why else "")

    def _vote(self):
        """What the laser scanner has hit, for the page. No part in how he drives, so nothing here may cost him that."""
        s = lidar.SCANNER
        if s is None or not s.set["on"] or not self.placed():
            self.votes.clear()
            return
        try:
            close = self.near.picture()
            with self._lock:
                pose, key = self._pose(), self.m.get("map")
            self.votes.feed(s.beams(), s.set, pose, key, (self.near.x, self.near.y, self.near.h), close["free"], close["stands"])
        except Exception as e:
            print("[awareness] votes: %r" % e)

    def floor_seen(self, at, spots, bare):
        """What the floor camera saw in the picture from that moment (time.monotonic), see floor_cam.py. He has moved on meanwhile. Without the lock:
        somebody may hold it for a second, and this has to stop him."""
        age = time.monotonic() - at
        rel = self.fusion.rel(at) if self.fusion is not None and self.m["watch"] else None
        rel = stitch.sub((0.0, self.motion.v * age, self.motion.w * age), (0.0, 0.0, 0.0)) if rel is None else rel
        w = self.wheels() if self.wheels else None
        stands = not (w and max(abs(w[0]), abs(w[1])) > 6) and self._clock() - self._told_at > 2.0
        p = np.array([s[:2] for s in spots] + list(bare), float).reshape(-1, 2)
        p = stitch.where(rel, p).tolist() if len(p) else []
        self.near.saw([(r, f, s[2]) for (r, f), s in zip(p, spots)], p[len(spots):], stands)

    def odo_at(self, at):
        """odo when something was measured, or as it is now if that isn't known any more."""
        with self._lock:
            rel = self.fusion.rel(at) if self.fusion is not None and self.m["watch"] else None
            return tuple(self.odo) if rel is None else stitch.add(self.odo, rel)

    def moves_at(self, whens):
        """([odo at each of these times], odo, his place, its error, until when (time.monotonic) his moves are counted) now, all of one moment. What was
        measured after that was measured somewhere else, and nobody knows yet where."""
        with self._lock:
            self._settle_walls()
            return [self.odo_at(at) for at in whens], tuple(self.odo), self._pose(), self.m["pose"]["err"], \
                self.fusion.until() if self.fusion is not None and self.m["watch"] else float("inf")

    def since(self, spots, at):
        """[(right, forward, up, error)] measured from where he stood at that time, from where he stands now. The work on a picture takes up to a second, and he moves on."""
        rel = self.fusion.rel(at) if spots and self.fusion is not None and self.m["watch"] else None
        if rel is None:
            return spots
        to = stitch.where(rel, np.array([q[:2] for q in spots], float)).tolist()
        return [(r, f) + tuple(q[2:]) for (r, f), q in zip(to, spots)]

    def _prepare_distances(self, deep, now):
        """Transform and pack what the depth camera measured, without holding _telling."""
        stand, free, eye, back, age = deep
        rel = self.fusion.rel(time.monotonic() - age) if self.fusion is not None and self.m["watch"] else None
        rel = stitch.sub((0.0, self.motion.v * age, self.motion.w * age), (0.0, 0.0, 0.0)) if rel is None else rel
        at = stitch.where(rel, np.concatenate([stand[:, :2], free, [eye[:2]]]))
        stand, free, eye = np.column_stack([at[:len(stand)], stand[:, 2]]), at[len(stand):-1], (at[-1][1], eye[2], at[-1][0])
        stand = self._own.without(stand, self.odo)
        # All of it, for the photo of this moment. Whoever keeps it moves it to where the photo was taken
        whole = self.shape() if self.shape else None
        packed = (depth.pack(stand, free), self.odo, back, now, (lambda: stitch.where3(rel, whole())) if whole is not None else None,
                  (rel, whole.taken) if getattr(whole, "taken", None) else None)
        pts = [(r, f, up, 0.0) for r, f, up in stand.tolist()] + [(r, f, 0.0, 0.0) for r, f in free.tolist()] if self.m["watch"] else None
        return packed, pts, eye

    def _apply_distances(self, ready):
        packed, pts, eye = ready
        self._deep = packed
        if pts is not None and self.m["watch"]:
            self.near.add(pts, eye, through=True)

    def _distances(self, deep, now):
        """What the depth camera measured a moment ago. He has moved on meanwhile."""
        self._apply_distances(self._prepare_distances(deep, now))

    def _run(self):
        while not self._stop.wait(0.1):
            try:
                self.tick()
            except Exception as e:                  # the next step must come soon: meanwhile he drives, and nobody would count it
                if self.trouble is None or self.trouble["what"] != repr(e) or self._clock() - self.trouble["said"] > 30.0:
                    print("[awareness] following his moves: %r at %s" % (e, traceback.extract_tb(sys.exc_info()[2])[-1][:3]))
                    self.trouble = {"what": repr(e), "said": self._clock(), "times": self.trouble["times"] if self.trouble else 0}
                self.trouble["times"] += 1
                self._stop.wait(0.2)

    def _know(self):
        while not self._stop.wait(0.5):
            try:
                self.recognize()
            except Exception as e:
                print("[awareness] recognizing: %s" % e)
                self._stop.wait(30)

    # ------------------------------------------------------------- stitching

    def placed(self):
        """Whether he knows where he is on his map. If not, nothing is added to it, and he doesn't drive by it."""
        return not self.m["lost"] and not self.unsure

    def trusted(self):
        """Whether he may drive by his map: he knows where he is, and what he sees there looks like it."""
        return self.placed() and not self.strange and len(self._missed) < 2 and len([c for c in self._claims if self._clock() - c[2] < 120.0]) < 2

    def _pose(self):
        p = self.m["pose"]
        return p["x"], p["y"], p["h"]

    def watches_back(self):
        """Whether a camera looks behind him now."""
        return any(s[3] for s in self._views_now())

    def _holds_lock(self):
        """Whether this thread already has _lock (an RLock)."""
        raw = getattr(self._lock, "_lock", self._lock)
        try:
            return raw._is_owned()
        except AttributeError:
            return False

    def _views_now(self):
        """[(picture, where he stood, parts of him in it, back)] of the cameras now."""
        # The pictures are fetched before the lock: that asks the cameras and fusion, which can take a while on a busy TX1,
        # and nobody else should wait for _lock meanwhile. (If this thread already has the lock, as before.)
        shots = None if self._holds_lock() else (self.shots() if self.shots else [])
        with self._lock:
            if shots is None:
                shots = self.shots() if self.shots else []
            now = self._pose()
            base = stitch.add(now, stitch.sub(self.motion.open, (0.0, 0.0, 0.0)))        # his place when the cameras last told something
            laser = self.rider.view() if self.rider is not None else None
            if self.fusion is not None and self.m["watch"]:
                base, then = now, self.fusion.rel(self.rider.at) if laser else None
                laser = (laser[0], then) if then else None
            laser = (laser[0], stitch.add(base, laser[1])) if laser else None
            deep = self._deep
            deep = (deep[0], stitch.add(now, stitch.sub(self.odo, deep[1])), deep[2], deep[4], deep[5]) if deep and self._clock() - deep[3] < 1.0 else None
            self._moment = now, self.odo, list(self.odo_off), self.motion.paths(), laser, deep     # what belongs to these pictures
            self._views_local.moment = self._moment
            return [(s[0], stitch.add(base, s[1])) + tuple(s[2:]) for s in shots]

    def snap(self):
        """The photos of this moment, to be put on the map later: he turns on meanwhile. Goes into survey as "snap". None without a picture."""
        got = self._views_now()
        with self._lock:
            # the moment that belongs to these pictures, as this thread's own _views_now() left it
            now, odo, off, paths, laser, deep = getattr(self._views_local, "moment", None) or self._moment
        have = [self._which(s) for s in got]
        held = deep[3]() if deep and deep[3] is not None else None
        held = (lambda q=held: q) if held is not None else None
        got = got + [(r[0], now) + tuple(r[1:]) for r in (self.raw() if self.raw else []) if self._which((None,) + tuple(r)) not in have]
        if not got:
            return None
        # As files: dozens of them may be waiting
        return {"odo": odo, "off": off, "paths": paths, "laser": (laser[0], stitch.sub(now, laser[1])) if laser else None, "deep": (deep[0], stitch.sub(now, deep[1]), deep[2], held, deep[4]) if deep else None, "shots": [(stitch.cv2.imencode(".jpg", s[0], [stitch.cv2.IMWRITE_JPEG_QUALITY, 95])[1], stitch.sub(now, s[1])) + tuple(s[2:])
                                                                  for s in sorted(got, key=lambda s: (s[3], self._which(s) == stitch.UP))]}

    @staticmethod
    def _which(shot):
        """The camera of a shot (picture, place, parts of him in it, back, how it sits if it is his face camera), as stitch.which()."""
        return stitch.UP if len(shot) > 4 and shot[4] else shot[3]

    def _unsnap(self, snap):
        """As _views_now(), and the moment: where by today's knowledge he was then."""
        with self._lock:
            then = stitch.add(self._pose(), stitch.sub(self.odo, snap["odo"]))
        return [(stitch.cv2.imdecode(s[0], 1), stitch.add(then, s[1])) + tuple(s[2:]) for s in snap["shots"]], (then, snap["odo"], snap["off"], snap["paths"],
                                                                                                                                      (snap["laser"][0], stitch.add(then, snap["laser"][1])) if snap.get("laser") else None,
                                                                                                                                      (snap["deep"][0], stitch.add(then, snap["deep"][1])) + tuple(snap["deep"][2:]) if snap.get("deep") else None)

    @staticmethod
    def _odo(moment, cam):
        """Where a picture was taken as his own moves add up, without what landmarks said, and how far off that has become in all."""
        return stitch.add(moment[1], stitch.sub(moment[0], cam)), moment[2]

    def _referee(self, moment, pose, at, err, herr):
        """Landmarks show where he was: how well did the wheels and the cameras do since the last time?"""
        here = stitch.add(at, stitch.sub(pose, moment[0]))
        with self._lock:
            k = self._known_at
            if k is None or k[0] != self.m["map"] or self.motion.judge(stitch.sub(k[1], here), k[4], moment[3], err + k[2], herr + k[3]):
                self._known_at = self.m["map"], here, err, herr, moment[3]

    def _leap(self, far, how):
        """Keeps in mind when he was suddenly somewhere else on his map, and by what, so that it can be found out why."""
        if far > LEAP_M:
            print("[awareness] moved by %.1f m on his map at once: %s" % (far, how))
            with self._lock:
                self.m["leaps"] = (self.m.get("leaps") or [])[-9:] + [{"when": int(time.time()), "far": round(far, 1), "how": how}]
                self._changed = True

    def _say_drive(self):
        """One line in the log for each drive, so that it can be seen later which of his senses told what, and what moved him on the map."""
        d, self._drove = stitch.sub(self._drove, self._pose()), None
        each = ", ".join("%s %.2f m %.0f\u00b0" % (k, v[0], math.degrees(v[1])) for k, v in getattr(self.seen, "sums", {}).items())
        if self.fusion is not None:
            print("[awareness] all together: %s" % self.fusion.state())
        if getattr(self.rider, "along", None) is not None:
            print("[awareness] how far by the laser scanner since the start, see along.py: %s" % self.rider.along.state())
        if self.walls is not None:
            print("[awareness] his laser map since the start, see walls.py: %s" % self.walls.state())
        tells = ["%s: %s" % (n, ", ".join("%s %d" % (k, c) for k, c in r.why.most_common())) for n, r in (("laser", self.rider), ("depth camera", DEEP)) if r is not None and getattr(r, "why", None)]
        if tells or self.glanced:
            print("[awareness] since the start, while he was told to drive: %s; photos from other spots told his place %dx, and %d tied new photos to old ones, %d were held back" % (
                "; ".join(tells) or "-", self.glanced.get("placed", 0), self.glanced.get("tied", 0), self.glanced.get("held", 0)))
        print("[awareness] a drive: the wheels were told %.2f m %.0f\u00b0; on the map he went %.2f m %.0f\u00b0 from where it began, by %s; each: %s; put elsewhere: %s%s" % (
            self.trip[0], math.degrees(self.trip[1]), math.hypot(d[0], d[1]), math.degrees(abs(d[2])), self.by or "nothing", each or "-",
            ", ".join("%s %dx %.2f m" % (k, v[0], v[1]) for k, v in self.pulls.items()) or "never", "; trouble: %s" % self.trouble["what"] if self.trouble else ""))

    def _tell_now(self):
        """One thing that is put there whole, so nobody needs the lock to read it. The lock may be taken for longer than a step of his drive."""
        at = time.monotonic()
        snap = {"at": at, "pose": self._pose(), "odo": tuple(self.odo), "by": self.by, "lost": not self.trusted(), "err": self.m["pose"]["err"]}
        self.now = snap
        self.topics.publish("pose", snap, at=at)

    def _publish_around(self, beam=None):
        """Publish an immutable all-senses-told snapshot so drive_to never blocks on _telling."""
        at = time.monotonic()
        raw_beam = self.laser() if beam is None else beam
        spots = tuple(self.near.spots())
        beam_things = tuple(p for p in self.near.things(raw_beam) if p[2] is None)
        with self._lock:
            pose, odo = self._pose(), tuple(self.odo)
        self.topics.publish("around", {"at": at, "spots": spots, "beam": beam_things, "pose": pose, "odo": odo}, at=at)

    def topic_ages(self, now=None):
        return self.topics.ages(now=now)

    def _believed(self, side, way, saw):
        """(side, way) to count. With an empty battery or a caught wheel he is told to drive and doesn't: while nothing sees how far he
        goes, that must not carry him off his map. Then he looks for his place."""
        far = math.hypot(side, way)
        if not saw and self.moves is not None and not self.moves():
            return 0.0, 0.0                     # his brake may still be closed, or he stands: a command alone takes him nowhere
        if saw or not self.seen:
            self._blindly = 0.0
            return side, way
        if self._blindly + far <= BLINDLY_M:
            self._blindly += far
            return side, way
        if self.stitch is not None and self.stitch.views and not self.unsure and not self.m["lost"]:
            self._leap(BLINDLY_M, "he was told to drive on, but nothing saw how far he went, so he stopped counting")
            self.woken()
        return 0.0, 0.0

    def _corrected(self, was, is_, err, herr, how="a photo looked like another place on his map"):
        """He was not at was, but at is_, some moments ago."""
        if self._walled():
            return False                        # his laser map knows it better
        far = math.hypot(was[0] - is_[0], was[1] - is_[1])
        if far > ROOTED_M and self._rooted():
            if self._clock() - self._said_rooted > 30.0:
                self._said_rooted = self._clock()
                print("[awareness] %s would put him %.2f m away, but he hasn't moved since he knew his place: not believed" % (how, far))
            return False
        if far > ROOTED_M and not self._in_reach(was, is_, how):
            return False
        self._leap(far, how)
        with self._lock:
            pull = self.pulls.setdefault("the laser scanner" if how == "the laser scanner" else "photos", [0, 0.0])
            pull[0], pull[1] = pull[0] + 1, pull[1] + far
            p = self.m["pose"]
            x, y, h = stitch.add(is_, stitch.sub(was, self._pose()))
            p.update(x=x, y=y, h=h, err=max(0.03, err), herr=max(0.015, herr))
            self._changed, self._blindly = True, 0.0
            self._settled, self._drove_m, self._claims = (self.m["map"], self.odo), 0.0, []
        return True

    def _walled(self):
        """Whether the map of the laser scanner tells where he is, see walls.py."""
        return self.walls is not None and self.walls.sure()

    def by_walls(self, was, is_, err, found=False):
        """walls.py: he was not at was, but at is_, some moments ago. found: he didn't know where he is, or was somewhere else than he thought.
        If not, nobody waits here: it is counted with the next step, and before anybody asks by moves_at()."""
        if not found:
            self._owed.append((self.m["map"], was, is_, err))
            if self._lock.acquire(False):
                try:
                    self._settle_walls()
                finally:
                    self._lock.release()
            return
        self._by_walls(was, is_, err, True)

    def _settle_walls(self):
        """Counts what by_walls() left. With the lock."""
        while self._owed:
            at, was, is_, err = self._owed.pop(0)
            if at == self.m["map"] and self.placed():
                self._by_walls(was, is_, err, False)

    def _by_walls(self, was, is_, err, found):
        far = math.hypot(was[0] - is_[0], was[1] - is_[1])
        if found:
            self._leap(far, "he found his place by the walls")
        with self._lock:
            pull = self.pulls.setdefault("his laser map", [0, 0.0])
            pull[0], pull[1] = pull[0] + 1, pull[1] + far
            p = self.m["pose"]
            x, y, h = stitch.add(is_, stitch.sub(was, self._pose()))
            p.update(x=x, y=y, h=_turned(h), err=err if found else min(p["err"], err), herr=0.03 if found else min(p["herr"], 0.02))
            self._changed, self._blindly = True, 0.0
            self._settled, self._drove_m, self._claims = (self.m["map"], self.odo), 0.0, []
            if found:
                if self.m["lost"] or self.unsure or self.strange:
                    self.note = "He knows where he is again, by the walls."
                self.m["lost"] = self.unsure = self.carried = self.strange = False
                self._misses, self._missed, self._odd, self._since, self._known_at, self._other, self._witness = 0, [], set(), None, None, None, None
                self.seen_as = "laser"
            self._tell_now()

    def _in_reach(self, was, is_, how):
        """Whether he can have driven there from where his place was last known: nobody carries 300 lb about, and he doesn't pop up elsewhere. If it was that
        place that was wrong, he must see it: three times the same, from spots half a metre apart. Then it is put right, and said openly."""
        s = self._settled
        if s is None or s[0] != self.m["map"] or self.m["lost"] or self.unsure or self.carried:
            return True
        began = stitch.add(was, stitch.sub(self.odo, s[1]))
        far, most = math.hypot(is_[0] - began[0], is_[1] - began[1]), REACH[0] + REACH[1] * self._drove_m
        if far <= most or math.hypot(was[0] - is_[0], was[1] - is_[1]) <= min(DRIFT[1], REACH[0] + DRIFT[0] * self._way_since(is_)):
            return True
        home = stitch.add(is_, stitch.sub(self.odo, (0.0, 0.0, 0.0)))          # where his count began, by this: the same for all who mean the same
        same = [c for c in self._claims if math.hypot(c[0][0] - home[0], c[0][1] - home[1]) < 0.5 and abs(stitch.turned(c[0][2] - home[2])) < 0.25]
        if all(math.hypot(c[1][0] - self.odo[0], c[1][1] - self.odo[1]) > 0.5 for c in same):
            self._claims = self._claims[-9:] + [(home, self.odo, self._clock())]
            same = same + [None]
        print("[awareness] %s would put him %.2f m from where his place was known, but he has driven %.2f m since: %s" % (
            how, far, self._drove_m, "said from three spots, so it was that place that was wrong" if len(same) >= 3 else "not believed"))
        if len(same) < 3:
            return False
        self.note = "His place on the map was wrong. Photos from three spots agree on it, so he has put it right. He didn't drive there."
        return True

    def _way_since(self, at):
        """Metres that he has driven since his photos from near that place were taken. What he has lost on that way shows when he is back there, and then
        his way and the photos on it are put right, too."""
        st = self.stitch
        if st is None or not hasattr(st, "links"):
            return 0.0
        then = [v.n for v in list(st.views) if math.hypot(v.pose[0] - at[0], v.pose[1] - at[1]) < 1.5]
        return sum(math.hypot(l[2][0], l[2][1]) for l in list(st.links) if l[4] == "moves" and min(l[0], l[1]) >= min(then)) if then else 0.0

    def _rooted(self):
        """Whether he has been standing since his place was settled. Then nothing but a person can have him somewhere else: if a photo or the walls look like
        another part of the map, the same thing is on it twice, and the map is wrong, not he. weld.py puts that right."""
        was = self._settled
        if was is None or was[0] != self.m["map"] or self.m["lost"] or self._clock() - self._still_since < 1.0:
            return False
        d = stitch.sub(was[1], self.odo)
        return math.hypot(d[0], d[1]) < 0.05 and abs(d[2]) < 0.05

    def _follow_views(self, before):
        """The views have been fitted together anew: what stands near one goes along with it."""
        after = self.stitch.poses()
        both = [n for n in before if n in after and (abs(before[n][0] - after[n][0]) + abs(before[n][1] - after[n][1]) > 0.004 or abs(stitch.turned(before[n][2] - after[n][2])) > 0.003)]
        if not both:
            return
        with self._lock:
            def moved(x, y, h=0.0):
                n = min((n for n in before if n in after), key=lambda n: math.hypot(before[n][0] - x, before[n][1] - y))
                return stitch.add(after[n], stitch.sub(before[n], (x, y, h)))
            for t in self.m["things"]:
                t["x"], t["y"], t["turn"] = moved(t["x"], t["y"], t["turn"])
            for w in self.m["walls"]:
                (w["x1"], w["y1"], _), (w["x2"], w["y2"], _) = moved(w["x1"], w["y1"]), moved(w["x2"], w["y2"])
            self._changed = True

    def stitch_now(self):
        """One step: find his place among the views, and keep a new one where there is none yet. Slow, so not in tick()."""
        st = self.stitch
        if st is None or self.busy:
            return
        if self.like is not None and self.like["go"]:
            self._join()
            return
        if not st.views and not self.placed():
            self._nothing_known()
        now = self._clock()
        still, job = now - self._still_since > 1.0, self.survey
        if job is not None:
            if job["done"] or not still and not job.get("snap"):
                return
            wanted, self._looked_at = True, now
        elif now - self._looked_at < (0.7 if not still or self.unsure else 4.0 if st.views and not self.m["lost"] else 0.0):
            wanted = False
        else:
            wanted, self._looked_at = True, now
        with self._lock:
            measured, self._measured = self._measured, []
        key = st.key
        if job is not None and job.get("snap"):
            (shots, moment), measured, still = self._unsnap(job["snap"]), [], True
        else:
            shots = self._views_now()           # fetches the pictures before it takes the lock
            with self._lock:                    # all of one map: it may be laid aside while he works on them, see _use()
                key = st.key
                moment = getattr(self._views_local, "moment", None) or self._moment
            if not self._walled() and self._line_up(moment, now, still, job, key):
                return
        try:
            self._take_in(shots, moment, measured, now, still, wanted, job, key)
        except Exception as e:
            if job is not None:
                job["error"] = "%s: %s" % (type(e).__name__, str(e)[:120])
            raise
        finally:
            if job is not None:
                job["done"], job["blank"] = bool(shots) and not job.pop("again", False), job.get("blank", 0) + (not shots)
        if self._stitched and now - self._stitched > 5.0:
            self._stitched = 0.0
            st.save()
            maps.change(self.m["map"], views=len(st.views), things=len(self.m["things"]), changed=time.time())

    def _line_up(self, moment, now, still, job, key):
        """Once a second, where he is by the laser scanner and what it has shown before from here. True if that moved him: photos then come next time."""
        if job is not None or not moment[4] or not self.placed() or not self.stitch.views or now - self._lined < (5.0 if still else 1.0):
            return False
        self._lined = now
        if self.fusion is not None and self.fusion.doubts("laser"):     # the others show that it is wrong now
            return False
        scan, at = moment[4]
        err, herr = self.m["pose"]["err"], self.m["pose"]["herr"]
        got = self.stitch.place_scan(scan, at, err, herr)
        if got is None:
            return False
        is_, e, eh = got
        self._referee(moment, moment[0], stitch.add(is_, stitch.sub(at, moment[0])), e, eh)
        d = stitch.sub(at, is_)
        if math.hypot(d[0], d[1]) < 0.015 and abs(d[2]) < 0.006:
            with self._lock:                    # as he thought
                self.m["pose"].update(err=min(err, max(e, 0.03)), herr=min(herr, max(eh, 0.015)))
            return False
        with self._lock:
            if self.stitch.key is not key:
                return True                     # that was on the map before this one
            self._corrected(at, is_, e, eh, "the laser scanner")
        self.seen_as = "laser"
        return True

    def _take_in(self, shots, moment, measured, now, still, wanted, job, of=None):
        """of: the key of the map that these photos are about. Once another one is open, or he has started over, they say nothing any more: their places are those
        of the old one. Put on the new one, a photo drew the room a second time, away from where he stood, and the next photos took him there."""
        st, walled = self.stitch, self._walled()                # walled: he knows where he is, so photos only go where he stands
        of = st.key if of is None else of
        other = lambda: self.stitch is not st or st.key is not of
        # The camera that looks ahead and the one behind see what he knows places by. The one that looks at the floor is there so that he runs into
        # nothing: with a camera ahead it only gives the picture of the floor, and where it was taken the others say
        ahead = any(self._which(s) == stitch.UP for s in shots)
        shots = sorted(shots, key=lambda s: {stitch.UP: 0, True: 1, False: 2}[self._which(s)]) if ahead else shots
        moved = None                            # in a round: what the first camera has put right goes for the other one too
        for shot in shots:
            if other():
                return
            (img, pose, stuck, back), own = shot[:4], shot[4] if len(shot) > 4 else None
            key = self._which(shot)
            mine = lambda views: [a for a in views if (stitch.which(a) == stitch.UP) == (key == stitch.UP)]      # what the face camera has seen, the one in front may not have
            by_moves = self._odo(moment, stitch.add(pose, (0, 0, math.pi)) if back else pose)       # what a photo has put right is no move of his
            if moved is not None:
                pose = stitch.add(moved[1], stitch.sub(moved[0], pose))
            cam = stitch.add(pose, (0, 0, math.pi)) if back else pose
            for at, spots, b in measured:
                if b == back and not own:
                    st.points(at, spots, img, back)
            err, herr = self.m["pose"]["err"], self.m["pose"]["herr"]
            floor = ahead and key is False
            if self.m["lost"]:
                if floor:
                    continue
                if wanted:
                    v = self._find_myself(img, cam, pose, stuck, back, own)
                    if job is not None:
                        job["seen"][key] = v
                continue
            known = mine(st.near_views(cam)) if job is None else []
            if job is None and (known and not wanted or not known and not self.m["mapping"]):
                continue
            things = [(-r, -f) if back else (r, f) for r, f, _ in self.near.things(self.laser())]
            v = st.look(img, back, stitch.shadows(things), stuck, cam=own)
            if moment[4]:
                was = moment[4][1] if moved is None else stitch.add(moved[1], stitch.sub(moved[0], moment[4][1]))
                v.scan = moment[4][0].seen_from(stitch.sub(was, cam))
            if moment[5] and moment[5][2] == back and not own:
                was = moment[5][1] if moved is None else stitch.add(moved[1], stitch.sub(moved[0], moment[5][1]))
                v.stood = depth.seen_from(moment[5][0], stitch.sub(cam, was))
            if moment[5] and moment[5][2] == back and moment[5][3] is not None:
                was = moment[5][1] if moved is None else stitch.add(moved[1], stitch.sub(moved[0], moment[5][1]))
                st.measured(v, stitch.where3(stitch.sub(cam, was), moment[5][3]()), img)
                if moment[5][4] is not None and not back and (own or not ahead):        # once for all photos of this moment
                    rel, taken = moment[5][4]
                    v.range = depth.keep(*taken + (stitch.add(stitch.sub(cam, was), rel),))
            if job is not None:
                job["seen"][key] = v
                # Every photo of the round is kept, so that each shows most of what the next one does. Only not the same one twice
                last = next((o for o in reversed(st.views) if o.n in job["round"] and stitch.which(o) == key), None)
                v.odo = by_moves
                got = st.spun(last, v, None, st.told(last, v)) if last is not None else None
                turn = got[0] if got is not None else st.told(last, v)[0] if last is not None and v.scan is not None and last.odo else 9.0
                known = [last] if abs(turn) < 0.05 else []
                if not known and not self.m["mapping"]:
                    continue
            if other():
                return
            if floor and (self.unsure or known and job is None):
                continue
            if self.unsure:
                if self._doubt(v, cam, pose, back, err, herr):
                    return
                continue
            # The scanner may find a wall where one should be though he looks at another one. What he sees decides
            # Also before a photo goes on the map: at a wrong place it would be a second garage beside the real one
            # Recognizing something isn't enough: the same door may be much nearer or farther than from where he believes he is
            if not walled and not floor and (job is None or not job["round"]) and st.views and st.place(v, cam, err, herr, False) is None:
                there = self._seen_elsewhere(v, cam, pose, back)
                if there is True:
                    if job is not None:
                        job["again"] = True
                    return
                if there and job is None:
                    if there == "held":
                        self._hold(v, cam, "it shows what is somewhere else on his map")
                    continue
            got, faces = (cam, 0.03, 0.015) if known and walled else st.place(v, cam, err, herr) if known else None, len(st.views) < 2
            if known and (job is None or got is not None or not self.m["mapping"]):
                fits = got is not None or st.alike(known[0], v)         # by the walls he is there, whatever stands before him now
                self._strange = self._strange + 1 if fits is False else 0
                if fits or self._strange >= 3:          # somebody may just walk by
                    self._fitting(v, known[0], cam, fits)
                if got is None:
                    got = self._by_directions(v, cam, err, herr) if job is None and not floor else None
                    if got is None:
                        continue
                self.strange = False
                if self.recheck:                            # maps of other places have come
                    self.recheck = False
                    self._seems(v, got[0])
                at, e, eh = got
                if not walled:
                    self._referee(moment, pose, stitch.add(at, (0, 0, math.pi)) if back else at, e, eh)
                faces = True
                e, eh = max(e, 0.03), max(eh, 0.01)
                k, kh = err ** 2 / (err ** 2 + e ** 2), herr ** 2 / (herr ** 2 + eh ** 2)
                d = stitch.sub(cam, at)
                at = stitch.add(cam, (d[0] * k, d[1] * k, d[2] * kh))
                err, herr, self.seen_as = err * math.sqrt(1 - k), herr * math.sqrt(1 - kh), "views"
                if still and job is None and not floor and self.m["mapping"] and self._clearer(known[0], v, at, img):
                    if st.keep(v, at, img, err, herr, by_moves, held=walled, key=of) is None:
                        return
                    st.take_out({known[0].n}, True)
                    self._stitched = now
                    print("[awareness] a blurred photo made way for a clearer one")
            else:
                if not still and st.views and (len(v.at) < stitch.SMEARED or abs(self.motion.w) > 0.35 and mine(st.near_views(cam, 0.7, 0.8))):
                    continue                    # a turn smears the photo. There will be a better one when he turns slower
                if (not still and st.views and job is None and not walled and abs(self.motion.v) > FAST_V
                        and not any(st.alike(a, v) for a in mine(st.near_views(cam, 0.6, 0.35))[:3])):
                    # Fast, and nothing near where he believes he is looks like this photo: it may be smeared, or he may be somewhere else.
                    # It stays off the map until he stands or something nearby agrees, rather than drawing the place a second time.
                    self._hold(v, cam, "he moved fast and nothing near where he believes he is looks like it")
                    continue
                pairs = self.glance(st, v, cam, herr) if self.glance is not None and not floor and not walled else []        # in a round, too: else all of it is drawn turned away from what is there
                before = st.poses()
                beside = [a for a in mine(st.near_views(cam, 0.6, 0.35)) if a.n not in self._odd][:3]
                at = st.keep(v, cam, img, err, herr, by_moves, job["round"] if job is not None else (), moved is not None, walled, of)
                if at is None:
                    return
                if pairs:                       # before anything is drawn twice: what he sees here he has seen from other spots
                    at = self._tie(v, pairs)
                    no, yes = weld.against(st, v, pairs)
                    if no > yes and job is None:        # it shows what is on the map already, and doesn't fit to it: that would be a second copy
                        st.take_out({v.n})
                        self._hold(v, cam, "it doesn't fit to %d photos that show the same" % no)
                        continue
                if not walled and self._rooted() and not pairs and math.hypot(at[0] - cam[0], at[1] - cam[1]) > FAR_OFF[0]:
                    print("[awareness] a photo was put %.1f m from where he stands: taken off the map" % math.hypot(at[0] - cam[0], at[1] - cam[1]))
                    st.take_out({v.n})
                    continue
                if job is not None:
                    job["round"].append(v.n)
                self._linked(v, beside, cam)
                self._follow_views(before)
                self._stitched = now
                laser, stood = (moment[4][0].pts, moment[4][1]) if moment[4] else (self.laser(), pose)
                if len(laser) and moved is None and not walled:
                    if moment[4]:               # where the photo was put, and he with it
                        stood = stitch.add(stitch.add(at, (0, 0, math.pi)) if back else at, stitch.sub(pose, stood))
                    st.points(stood, [(r, f, u) for (r, f), u in zip(laser, lidar_heights(laser))], None, back, (60, 60, 230))
                if len(st.views) < 15 and (job is None or len(job["round"]) <= 2):      # all other maps are gone through for that
                    self._seems(v, at)
            is_ = stitch.add(at, (0, 0, math.pi)) if back else at
            with self._lock:
                if other():
                    return
                self._corrected(pose, is_, err, herr)
            if faces:
                self._faces()
            if job is not None:
                moved = pose, is_

    def _clearer(self, old, v, at, img):
        """Whether v, taken at at, shows the same as the photo old of the map, but clearly sharper: then it takes its place."""
        st = self.stitch
        if old is st.views[0] or not old.jpeg or math.hypot(at[0] - old.pose[0], at[1] - old.pose[1]) > weld.SAME_M or abs(stitch.turned(at[2] - old.pose[2])) > weld.SAME_H:
            return False
        if self._clear[0] != old.n:             # the same one is asked about again and again while he stands
            self._clear = old.n, stitch.cv2.imdecode(np.frombuffer(old.jpeg, np.uint8), 1)
        return weld.clearer(old, v, self._clear[1], stitch.small(img)) > weld.CLEARER

    def _hold(self, v, cam, why):
        """The photo v stays off the map: there it would only be a second copy. If that happens in several places, he isn't where he believes, see _fitting()."""
        self.glanced["held"] = self.glanced.get("held", 0) + 1
        if self._clock() - self._said_held > 10.0:
            self._said_held = self._clock()
            print("[awareness] a photo stays off the map: %s" % why)
        self._fitting(v, v, cam, False)

    def _by_directions(self, v, cam, err, herr):
        """(where he is, how far off that may be: way, turn) by the directions in which he sees what is on his photos from other spots, or None."""
        if self.glance is None:
            return None
        st, turns = self.stitch, []
        for a in [a for a in st.near_views(cam, 0.35, 0.8) if stitch.which(a) == stitch.which(v)][:3]:
            got = st.spun(a, v)
            if got and got[1] >= stitch.ALIKE:
                turns.append((stitch.turned(a.pose[2] + got[0]), got[2] + 0.03, got[1]))
        got = weld.settled(st, v, cam, self.glance(st, v, cam, herr), err, herr, turns)
        if got is None or self._against_gyro(got[0][2] + (math.pi if v.back else 0.0)) is not None and got[3] < 3:
            return None
        self.glanced["placed"] = self.glanced.get("placed", 0) + 1
        return got[:3]

    def _tie(self, v, pairs):
        """The photo v was just kept: ties it to those from other spots that show the same. What he has lost on the way is shared out over the way. Returns
        where v is now."""
        st = self.stitch
        got = weld.bearings(st, v, v.pose, pairs)
        with st.lock:
            st.links += [(a.n, v.n, rel, info, weld.KIND) for a, rel, info in got]
        st.solve()
        self.glanced["tied"] = self.glanced.get("tied", 0) + len(got)
        return v.pose

    def _name(self):
        return maps.info(self.m["map"]).get("name") or ""

    def _fitting(self, v, a, cam, fits):
        """v was taken where he already has the view a. fits: True, False or None, he can't tell. If place after place looks different
        from what is on the map, he isn't there."""
        if self._clock() < self._calm or self._walled():
            return
        job = self.survey
        if job is not None and set(o.n for o in self.stitch.views) <= set(job.get("round") or ()):
            return                              # all that is on it he has seen in this round, turning on the spot: he is nowhere else
        if fits:
            if a.n not in self._odd:            # those say nothing: they may come from the other place too
                self._missed, self._odd, self._claims = [], set(), []
        elif fits is False and all(math.hypot(cam[0] - p[0], cam[1] - p[1]) > 0.25 or abs(stitch.turned(cam[2] - p[2])) > 0.3 for p in self._missed):
            # From one place it may be a person who stands before him. From several he has driven past that.
            self._missed.append(cam)
            if len(self._missed) >= 4:
                self.unsure, self._misses, self._missed, self._since = True, 0, [], None

    def woken(self):
        """His cameras were off for a while. Somebody may have pushed him, so his place counts once he has seen something there that he knows."""
        self._settled = None
        if self.stitch is not None and self.stitch.views:
            self.unsure, self._misses, self._missed, self._since = True, 0, [], None

    def _linked(self, v, beside, cam):
        """The same for a view that was just kept: does anything that he saw from close by show the same?"""
        st = self.stitch
        to = set(n for l in list(st.links) if l[4] in ("landmarks", "laser", "depth", "weld") and v.n in l[:2] for n in l[:2]) - {v.n}
        same = [st.alike(a, v) for a in beside]
        if to - self._odd or True in same:
            self._missed, self._odd = [], set()
        elif self._clock() >= self._calm and (self._odd or self._missed or False in same):
            self._odd.add(v.n)                  # from the first odd one on, until something fits again
            self._fitting(v, v, cam, False)

    def _nothing_known(self):
        """His map is empty: there is nothing on it to recognize, so where he stands now is its beginning."""
        self.unsure = self.carried = self.strange = self.m["lost"] = False
        self._misses, self._missed, self._odd, self._since, self._calm = 0, [], set(), None, -99.0
        self.note, self.like, self._known_at = "", None, None
        self._settled, self._witness = (self.m["map"], self.odo), None
        self._drove_m, self._claims = 0.0, []

    def _looks_wrong(self):
        """While he works on his map for minutes: now and then a look whether he still sees what should be here. True if not, twice in a row: then
        that work can wait, and he finds out where he is."""
        now = self._clock()
        if now < self._glances[0] or self._walled():
            return False
        self._glances[0] = now + 4.0
        st, wrong = self.stitch, 0
        for shot in self._views_now():
            if self._which(shot) is False and self.up is not None and self.up():
                continue                        # the floor looks alike everywhere
            img, pose, stuck, back = shot[:4]
            cam = stitch.add(pose, (0, 0, math.pi)) if back else pose
            near_ = [a for a in st.near_views(cam, 1.2, 0.7) if stitch.which(a) == self._which(shot)][:4]
            if near_:
                v = st.look(img, back, None, stuck, cam=shot[4] if len(shot) > 4 else None)
                if st.place(v, cam, self.m["pose"]["err"], self.m["pose"]["herr"], False) is not None:
                    wrong = 0
                    break
                wrong += len(v.at) >= stitch.PLENTY
        self._glances[1] = self._glances[1] + 1 if wrong else 0
        if self._glances[1] < 2:
            return False
        self._glances, self._looked_at, self._search = [now + 45.0, 0], -99.0, {}
        return True

    def _faces(self):
        """He has just recognized what he sees: from here on the motion sensor tells which way he looks."""
        g = self.felt
        self._faced = (self.m["map"], self._pose()[2], g.total, g.breaks) if g is not None and g.live() else None

    def _against_gyro(self, h):
        """How far off a direction on the map is from what the motion sensor felt since he last recognized something, if that can't be. Else None, also when
        that isn't known: it was gone for a moment, or somebody may have carried him while he was off."""
        g, was = self.felt, self._faced
        if g is None or was is None or not g.live() or was[0] != self.m["map"] or was[3] != g.breaks:
            return None
        turned = g.total - was[2]
        off = stitch.turned(h - was[1] - turned)
        return off if abs(off) > 0.3 + 0.05 * abs(turned) else None

    def _seen_elsewhere(self, v, cam, pose, back):
        """Nothing that his map shows from here looks like this photo. Does another part of the map? Two photos, of different cameras or taken in
        different directions, must say the same place. If the other camera sees nothing, say a wall right before it, the same one may say it again, but then
        twice as many landmarks must agree: the two doors of a garage look much alike. True if he was put there, "maybe" if only this one says so yet."""
        self._sees[back] = self._clock(), len(v.at) >= stitch.PLENTY
        if not self._sees[back][1] or not self.stitch.views:
            return False
        now, key = self._clock(), (back, round(cam[2], 1))
        if now < self._search.get(key, -99.0):
            # Not again so soon. But if the last look said that he may be elsewhere, this photo shows the same, and doesn't go on the map as a second copy
            was, held = self._other, self._held
            if held is not None and held[0] == back and abs(stitch.turned(held[1][2] - cam[2])) < 0.35 and math.hypot(held[1][0] - cam[0], held[1][1] - cam[1]) < 0.5 and now - held[2] < 60.0:
                return "held"
            return "maybe" if was is not None and was[0][0] == back and abs(stitch.turned(was[0][1] - cam[2])) < 0.35 and now - was[3] < 60.0 else False
        begun = time.monotonic()
        got = self.stitch.find(v) or self.stitch.facing(v, cam)
        # On a large map that takes the TX1 a while: at most a third of the time
        self._search = dict((k, t) for k, t in self._search.items() if t > now)
        self._search[key] = self._clock() + max(8.0, 3.0 * (time.monotonic() - begun))
        if got is None:
            return False
        at = stitch.add(got[0], (0, 0, math.pi)) if back else got[0]
        d = stitch.sub(pose, at)
        if math.hypot(d[0], d[1]) < 0.4 and abs(d[2]) < 0.3:
            return False
        off = self._against_gyro(at[2] + self._pose()[2] - pose[2])
        if off is not None:                     # one cabinet looks like another, but how far he has turned he felt
            if self._clock() - self._said_odd > 10.0:
                self._said_odd = self._clock()
                print("[awareness] a photo looks like another direction, %.0f degrees from what the motion sensor felt: not believed" % math.degrees(off))
            self._held = back, cam, now
            return "held"
        if self._rooted() and math.hypot(d[0], d[1]) > 0.4:         # which way he looks they may put right
            self._held = back, cam, now
            return "held"
        with self._lock:
            here = stitch.add(at, stitch.sub(pose, self._pose()))                 # he may have moved on meanwhile
            odo = self.odo
        was, self._other = self._other, (key, here, odo, now, got[1])
        if was is None or now - was[3] > 120.0:
            return "maybe"
        if was[0] == key and (min(got[1], was[4]) < 2 * stitch.SURE or any(b != back and sees and now - t < 60.0 for b, (t, sees) in self._sees.items())):
            return "maybe"
        e = stitch.sub(stitch.add(was[1], stitch.sub(was[2], odo)), here)
        if math.hypot(e[0], e[1]) > 0.35 or abs(e[2]) > 0.2:
            return "maybe"
        self._other, self._search = None, {}
        if not self._corrected(pose, at, 0.12, 0.05, "his photos"):
            self._held = back, cam, now
            return "held"
        print("[awareness] two photos show that he is elsewhere: %.2f m and %.0f degrees from where he believed" % (math.hypot(d[0], d[1]), math.degrees(d[2])))
        if self._odd:                           # what he added meanwhile lies at a wrong place
            self.stitch.take_out(self._odd)
        self._odd, self._missed, self._known_at = set(), [], None
        self.unsure, self.seen_as = False, "views"
        self.note = "He saw that he is somewhere else on his map than he believed, and has put that right."
        return True

    def _doubt(self, v, cam, pose, back, err, herr):
        """Is he where he believes? True once that is settled: he is, he is elsewhere on this map, or he can't find out and goes on."""
        if self._rooted():
            self.unsure, self._missed, self._odd, self._misses, self._since, self.note = False, [], set(), 0, None, ""
            return True
        if self._odd:                           # what he kept since then may belong elsewhere
            got = None
        else:
            got = self.stitch.place(v, cam, max(err, 0.3), max(herr, 0.2), False)
        at, off = (got[0], got[1:]) if got else (None, (0.12, 0.05))
        # Before he looks for this photo all over the map: does it show what he saw from here? Then he is here, whatever else looks like it
        if at is None and any(self.stitch.alike(a, v) for a in self.stitch.near_views(cam, 1.2, 0.7)[:4] if a.n not in self._odd):
            self.unsure, self._odd, self.note, self.carried, self.strange = False, set(), "", False, False       # it is there, only how far away can't be told now
            return True
        if at is None:
            got = self.stitch.find(v, self._odd)
            if got and self._vouched(got, cam, pose, back):
                at = got[0]
            elif got is None and not self._odd and self._by_photos(v, pose, back):
                self._misses, self._known_at, self.unsure, self.seen_as, self.note = 0, None, False, "views", ""
                self.carried = self.strange = False
                return True
            elif got:
                self.note = "One photo looks like another place on his map. He waits for a second one that says the same."
                return False
        if at is not None:
            far = math.hypot(at[0] - cam[0], at[1] - cam[1]) > 0.4 + 3 * err or abs(stitch.turned(at[2] - cam[2])) > 0.3 + 3 * herr
            if self._odd and far:
                self.stitch.take_out(self._odd)
            self._odd = set()
            self._corrected(pose, stitch.add(at, (0, 0, math.pi)) if back else at, *off)
            self._known_at, self.unsure, self.seen_as, self.note = None, False, "views", ""
            self.carried = self.strange = False
            return True
        if len(v.at) >= stitch.PLENTY:
            self._misses += 1
        self._since = self._since or (self._clock(), pose)
        moved = math.hypot(pose[0] - self._since[1][0], pose[1] - self._since[1][1]) > 0.25 or abs(stitch.turned(pose[2] - self._since[1][2])) > 0.3
        # While he stands it may be somebody right before him, who goes away again
        waited = self._clock() - self._since[0]
        if (self._misses < 6 or not moved and waited < 20) and waited < 45:
            self.note = "He checks whether he is still where his map says."
            return False
        # What he sees now would come onto the map at a wrong place, as a second garage beside the real one. So nothing is added until he
        # has found himself, which he goes on trying with all that he sees, or a person says where he is.
        if not self.carried:                    # else he was switched off, and what happened then he can't know
            self.carried = self.strange = True
            print("[awareness] nothing here looks like the map: he adds nothing until he knows his place again")
        self.note = "He %s, so he adds nothing to his map for now. Drive or turn him a little until he sees something he knows, or tell him below." % (
            "doesn't recognize where he is" if self.strange else "was switched off and doesn't recognize where he is")
        return False

    def _other_eyes(self, back):
        """Whether another camera looks at the room too. The one that only shows the floor doesn't count."""
        seen = set(self._which(s) for s in self._views_now())
        return len(seen - {False} if stitch.UP in seen else seen) > 1

    def _vouched(self, got, cam, pose, back):
        """Whether what one photo says about his place counts. After a start one photo alone once put him 7 m away on a new map, and he drew the same garage
        again there. So if that is far from where he believes, a second photo has to say the same: one of another camera, or one taken after he has moved.
        If no other camera sees anything, the same one may say it again, with twice as many landmarks."""
        d = stitch.sub(cam, got[0])
        if math.hypot(d[0], d[1]) < FAR_OFF[0] and abs(d[2]) < FAR_OFF[1]:
            self._witness = None
            return True
        at, now = stitch.add(got[0], (0, 0, math.pi)) if back else got[0], self._clock()
        with self._lock:
            here, odo = stitch.add(at, stitch.sub(pose, self._pose())), self.odo
        was, self._witness = self._witness, (back, here, odo, now, got[1])
        if was is None or now - was[3] > 120.0:
            return False
        went = stitch.sub(was[2], odo)
        if was[0] == back and math.hypot(went[0], went[1]) < 0.25 and abs(went[2]) < 0.3:
            if min(got[1], was[4]) < 2 * stitch.SURE or self._other_eyes(back):
                self._witness = was             # what he stood before when it first said so
                return False
        e = stitch.sub(stitch.add(was[1], went), here)
        if math.hypot(e[0], e[1]) > 0.5 or abs(e[2]) > 0.2:
            return False
        self._witness = None
        return True

    def stay(self):
        """He finds nothing that he knows, but a person says that he is where he believes: he goes on with his map from there.
        A new map is begun by a person only."""
        self.unsure, self._misses, self._missed, self._odd, self._since, self.carried = False, 0, [], set(), None, False
        self.strange, self._calm, self._blindly = True, self._clock() + 60.0, 0.0
        self.note = "Little here looks like his map so far, so he goes on adding to it. Only if you took him to another place, press New map."

    def _find_myself(self, img, cam, pose, stuck, back, own=None):
        """He is somewhere on this map and doesn't know where."""
        v = self.stitch.look(img, back, None, stuck, cam=own)
        got = self.stitch.find(v)
        if got is None and self._by_photos(v, pose, back):
            self.m["lost"], self.strange, self.seen_as, self.note = False, False, "views", "He knows where he is again."
            return v
        if got is None or not self._vouched(got, stitch.add(self._pose(), (0, 0, math.pi)) if back else self._pose(), pose, back):
            self.note = "He is looking for his place on this map. Drive or turn him a little, or tap his name to put him where he is."
            return v
        at = stitch.add(got[0], (0, 0, math.pi)) if back else got[0]
        self._corrected(pose, at, 0.12, 0.05)
        self._known_at = None                   # somebody may have carried him
        self.m["lost"], self.strange, self.seen_as, self.note = False, False, "views", "He knows where he is again."
        return v

    def _by_photos(self, v, pose, back):
        """Looks for what this photo shows on all photos of the map, and lines up all that his cameras, ahead and back, have recognized since he began to look:
        see weld.anywhere(). True once that tells where he is, and then he is there."""
        st = self.stitch
        if self.glance is None or st is None or not hasattr(self.glance, "all_over"):
            return False
        with self._lock:
            here, odo, off = self._pose(), self.odo, list(self.odo_off)
        c = stitch.add(odo, stitch.sub(here, pose))         # where he was then, by his moves alone
        c = stitch.add(c, (0.0, 0.0, math.pi)) if back else c
        said = self._said if self._said and self._said["key"] is st.key and off[0] - self._said["off"][0] < 1.0 and off[1] - self._said["off"][1] < 0.5 else None
        if said is None:
            said = self._said = {"key": st.key, "off": off, "pairs": [], "from": {}}
        d = [stitch.sub(p, c) for p in said["from"].get(stitch.which(v), [])]
        if any(math.hypot(q[0], q[1]) < 0.15 and abs(q[2]) < 0.15 for q in d):
            return False                        # that one he has looked for already
        got = self.glance.all_over(st, v, self._stop.is_set)
        if got is None or st.key is not said["key"]:
            return False
        said["from"].setdefault(stitch.which(v), []).append(c)
        said["pairs"] += [(a, p, c) for a, p in got]
        found = weld.anywhere(st, said["pairs"])
        if found is None or found[1] is None:
            return False
        self._said = None
        with self._lock:
            now = self._pose()
        at, was = stitch.add(found[0], stitch.add(odo, stitch.sub(here, pose))), pose
        print("[awareness] %d photos of this map told him where he is, %.2f m off at most" % (found[2], found[1]))
        if not self._corrected(was, at, max(0.1, found[1]), 0.05, "photos from all over his map"):
            return False
        self._known_at = self._witness = None
        return True

    def _seems(self, v, at):
        """Does another map show this place already? Then the page asks whether they are the same. Only a person puts maps together."""
        if self.like is not None:
            return
        got = maps.search(v, self.m["map"])
        if got is None or (self.m["map"], got[0]) in self._unlike:
            return
        a = min(self.stitch.views, key=lambda a: math.hypot(a.pose[0] - at[0], a.pose[1] - at[1]))
        self.like = {"id": got[0], "map": self.m["map"], "there": got[1], "view": a.n, "rel": stitch.sub(a.pose, at), "go": False}

    def _join(self):
        """A person said that the map he uses and the other one show the same place: he goes on with that one, and gives it what this one has."""
        like, self.like = self.like, None
        a = next((a for a in self.stitch.views if a.n == like["view"]), None)
        if like["map"] != self.m["map"] or a is None or not maps.info(like["id"]):
            self.note = "That didn't work, because the maps have changed. He will say when he recognizes it again."
            return
        old, other, was = self.m["map"], like["id"], self._name()
        shift = stitch.add(like["there"], stitch.sub(stitch.add(a.pose, like["rel"]), (0.0, 0.0, 0.0)))       # the origin of this map, on the other one
        with self._lock:
            st, things, walls = self.stitch, [dict(t) for t in self.m["things"]], [dict(w) for w in self.m["walls"]]
            views, links, here = list(st.views), list(st.links), self._pose()
            for w, p in zip(views, maps.shift(shift, [w.pose for w in views], things, walls)):
                w.pose = p
            self._use(other, keep=False)
            self.m["next"] = maps.add_things(self.m["things"], things, _same, self.m["next"], self._clock())
            x, y, h = stitch.add(shift, here)
            self.m["pose"].update(x=x, y=y, h=h, err=0.15, herr=0.06)
            self.m["lost"], self._changed = False, True
        before = self.stitch.poses()
        self.stitch.join(views, links)
        self._follow_views(before)
        for w in views:                                 # with their pictures
            if w.jpeg:
                with open(os.path.join(self.stitch.folder, "%d.jpg" % w.n), "wb") as f:
                    f.write(w.jpeg)
        self.stitch.save(True)
        self._keep_beliefs()
        if was and not self._name():
            maps.change(other, name=was)
        if maps.info(old).get("rev"):
            maps.forget(old, "joined")
        maps.remove(old)
        self.note = "Both maps are one now: %s." % (self._name() or "a map without a name")

    def _keep_beliefs(self):
        """Put what belongs to the map that he uses into its folder."""
        with self._lock:
            i, m = self.m["map"], self.m
            maps.beliefs(i, dict((k, m[k]) for k in ("pose", "things", "walls", "wrong", "next")))
            self.sight.save_to(os.path.join(maps.folder(i), "sight.json"))
            maps.change(i, views=len(self.stitch.views) if self.stitch else 0, things=len(m["things"]), used=time.time())

    def _use(self, i, keep=True):
        """Lay the map aside and go on with another one."""
        got_ = self.stitch.read(maps.folder(i)) if self.stitch is not None and i != self.m["map"] and stitch.on() else None     # before anybody waits
        with self._lock:
            if self.stitch is not None:
                self.stitch.save()
            if keep:
                self._keep_beliefs()
            got = maps.beliefs(i)
            stay = dict((k, self.m[k]) for k in ("ratios", "watch", "mapping"))
            self._empty()
            got["pose"] = dict(self.m["pose"], **got.get("pose") or {})
            maps.set_apart(i, got)
            self.m.update(dict((k, got[k]) for k in ("pose", "things", "walls", "wrong", "next") if k in got), **stay)
            self.m["map"] = i
            self.sight.load_from(os.path.join(maps.folder(i), "sight.json"))
            self.sight._save()
            self.near.clear()
            self._measured, self.knew, self._paired = [], [], []
            if self.stitch is not None:
                self.stitch.open(maps.folder(i), got_)
            self.m["lost"] = bool(self.stitch is not None and self.stitch.views)
            self.unsure, self._misses, self._missed, self._odd, self._since = False, 0, [], set(), None
            self.carried, self.strange, self._calm, self.like = False, False, -99.0, None
            maps.change(i, used=time.time(), **{"from": ""})         # now it is one of his
            self._changed = True
            self._save(True)

    def file(self, i, by=""):
        """(the file of a map as robots exchange it, its floor as JPEG or None, how many views, names of things). See maps.py."""
        with self._lock:
            mine = i == self.m["map"]
            st, src = (self.stitch, self.m) if mine else (maps.load(i), maps.beliefs(i))
            things = [dict(t) for t in src.get("things") or [] if maps.passed_on(t) and t["name"] not in MOVERS]
            walls = [dict(w) for w in src.get("walls") or []]
        d, pic = maps.info(i), st.picture()
        there, mine = maps.app_frame(i), st.poses()
        move = maps.between(there, mine) if there and mine else None        # all robots keep to the frame of the first one
        blob = maps.pack(st, things, walls, {"id": i, "name": d.get("name") or "", "made": d.get("made") or 0, "changed": d.get("changed") or 0, "by": by}, move)
        return blob, maps.frame_of(blob)[2] if pic else None, len(st.views), sorted(set(t["name"] for t in things))

    def merge(self, blob, i=None):
        """Put another copy of a map that he has to his. Returns how many views were new. Raises ValueError."""
        head, views, links, things, walls = maps.unpack(blob)
        i = i or self.m["map"]
        if head["id"] != i or self.stitch is None:
            raise ValueError("That is another map.")
        used = i == self.m["map"]
        st, m = (self.stitch, self.m) if used else (maps.load(i), maps.beliefs(i))
        mine = st.poses()
        if mine:
            shift = maps.between(mine, dict((v.n, v.pose) for v in views))
            if shift is None:
                raise ValueError("The two copies have nothing in common.")
            for v, p in zip(views, maps.shift(shift, [v.pose for v in views], things, walls)):
                v.pose = p
        n = st.join(views, links)
        with self._lock:
            if used and self.m["map"] != i:
                raise ValueError("Another map was opened meanwhile.")
            if used and mine:
                self._follow_views(mine)
            m.setdefault("things", []), m.setdefault("walls", [])
            no = lambda t: any(_same(w["name"], t["name"]) and math.hypot(w["x"] - t["x"], w["y"] - t["y"]) < 0.9 for w in m.get("wrong") or [])
            m["next"] = maps.add_things(m["things"], [t for t in things if t["told"] or not no(t)], _same, m.get("next") or 1, self._clock())
            if not m["walls"]:
                for w in walls:
                    m["walls"].append(dict(w, id=m["next"], count=1))
                    m["next"] += 1
            self._changed = True
        if n:
            st.save(True)
        if not used:
            maps.beliefs(i, m)
            maps.change(i, views=len(st.views), things=len(m["things"]))
        if head["name"] and not maps.info(i).get("name"):
            maps.change(i, name=head["name"])
        return n

    def map_action(self, data):
        """{"do": "new" | "open" | "name" | "remove" | "join" | "apart" | "stay" | "find" | "mapping" | "camera", ...}. Returns None or what is wrong."""
        do, i = data.get("do"), data.get("id") or self.m["map"]
        if not maps.good_id(i) or not maps.info(i):
            return "That map is gone."
        if do in ("new", "open") and self.busy:
            return "He is looking. Try again in a moment."
        if do == "new":
            self._use(maps.new(re.sub(r"\s+", " ", str(data.get("name") or "")).strip()[:60]))
            self.note = "A new map. He starts it where he stands now."
        elif do == "open":
            if i != self.m["map"]:
                self._use(i)
                self.note = "He is looking for his place on this map." if self.m["lost"] else ""
        elif do == "name":
            name = re.sub(r"\s+", " ", str(data.get("name") or "")).strip()[:60]
            if not name:
                return "Give it a name."
            maps.change(i, name=name, changed=time.time())
            if i == self.m["map"]:
                self._keep_beliefs()
        elif do == "remove":                    # one, or those that were ticked
            ids = data.get("ids") if isinstance(data.get("ids"), list) else [data.get("id")]
            if self.m["map"] in ids:
                return "He is using that map. Open another one first, or a new one."
            ids = [j for j in ids if maps.good_id(j) and maps.info(j)]
            if not ids:
                return "That map is gone."
            for j in ids:
                if maps.info(j).get("rev"):
                    maps.forget(j, "removed")
                maps.remove(j)
            if self.like is not None and self.like["id"] in ids:
                self.like = None
        elif do in ("join", "apart"):           # the other map shows the same place, says a person, or it doesn't
            if self.like is None or self.like["id"] != data.get("id"):
                return "He doesn't take that map for this place any more."
            if do == "join":
                self.like["go"] = True
            else:
                self._unlike.add((self.m["map"], self.like["id"]))
                self.like = None
        elif do == "stay":                      # nobody moved him
            if self.unsure:
                self.stay()
        elif do == "find":
            if self.stitch is None or not self.stitch.views:
                return "There is nothing on this map yet that he could know again."
            self.m["lost"], self._looked_at, self.note = True, 0.0, "He is looking for his place on this map."
        elif do == "mapping":
            self.m["mapping"] = data.get("on") is True
        elif do == "camera":
            if not self.better:
                return "There is nothing to change."
            pre = "back_" if self.better["back"] else ""
            res = simulator.request({"action": "set", "values": {pre + "tilt": self.better["tilt"], pre + "fov": self.better["fov"]}})
            if res.get("error"):
                return res["error"]
            self.better, self._refit, self.note = None, True, "He puts his map together again with the better numbers."
        else:
            return "Unknown action."
        self._changed = True
        self._save(True)
        return None

    def name_views(self):
        """While he stands, let the detector name what is in the views that he kept on the way. Free: it runs on the TX1."""
        st = self.stitch
        if st is None or self.detect is None or not self.m["mapping"] or not self.placed() or self._clock() - self._still_since < 1.5:
            return False
        # The detector may take half a minute, or be stopped in the middle because he is to move. So never wait for it here: this thread
        # also takes the photos of a round
        asked = self._naming
        if asked is None or not asked["done"]:
            v = next((v for v in list(st.views) if not v.named and v.jpeg), None)
            if v is not None and asked is None and self.survey is None:
                self._naming = asked = {"view": v, "got": None, "done": False}

                def ask():
                    try:
                        asked["got"] = self.detect(v.jpeg)
                    except Exception as e:
                        print("[awareness] naming: %r" % e)
                    asked["done"] = True
                t = threading.Thread(target=ask, name="naming")
                t.daemon = True
                t.start()
            return False
        self._naming, v, got = None, asked["view"], asked["got"]
        if got is None or not any(v is k for k in st.views):
            return False
        v.named = True
        things = [{"name": b["label"], "box": [b["box"][0], b["box"][1], b["box"][0] + b["box"][2], b["box"][1] + b["box"][3]], "on_floor": True, "sure": b.get("conf", 0.5) * 0.5}
                  for b in got if b.get("box") and b["label"] not in MOVERS and b.get("conf", 0) >= MAP_SURE]
        with self._lock:
            self._see_view(v, things, "detector")
        self._stitched = self._stitched or self._clock()
        return True

    def check_level(self, cameras):
        """Take over how far down the cameras point as driving has shown it, see level.py. All that he measures begins with that."""
        if exact() or self.building:
            return False
        for e in cameras:
            got = e.level.result() if e is not None and e.measure_level else None
            if got is None:
                continue
            key = "back_tilt" if e.back else "tilt"
            tilt, was = round(got[0] * 2) / 2.0, simulator.size(key)
            e.level.clear()
            if abs(got[0] - was) < 2.5:
                e.measure_level = False         # it is right. Asked again after the next start
                continue
            res = simulator.request({"action": "set", "values": {key: tilt}})
            if res.get("error"):
                e.measure_level = False
                continue
            print("[awareness] %s: %.1f degrees, not %.1f" % (key, tilt, was))
            self.better, self._refit = None, bool(self.stitch is not None and self.stitch.views)
            self.near.clear()
            self.note = "Driving showed him that his %scamera points down by %g\u00b0, not %g\u00b0. He uses that now, and puts his map together again." % ("back " if e.back else "", tilt, was)
            return True
        return False

    def _comparing(self):
        """Compares the photos of his map with each other, see weld.py, a few at a time, also while he drives. In a thread of its own: beside all that the
        stitching does it never got to the end on the robot, and photos that lay wrong stayed so. What comes of it is taken over by _weld()."""
        said = self._clock()
        why = ""
        while not self._stop.wait(0.25):
            try:
                st = self.stitch
                duty = scheduler.knob("weld_duty")
                if duty is not None:
                    if st is None or self.welder is None or self._welded is not None or self.survey is not None or self.building or rest.asleep() or self._photos_wait() or duty <= 0.02:
                        self._stop.wait(1.0)
                        continue
                    if duty < 0.99:
                        self._stop.wait(min(2.0, 0.25 * (1.0 - duty) / max(0.05, duty)))
                elif st is None or self.welder is None or self._welded is not None or self.survey is not None or self.building or rest.asleep() or self.moves is not None or motion_priority.held() or self._photos_wait():
                    self._stop.wait(1.0)                    # when he plans, drives or talks the TX1 is left to that
                    continue
                got = self.welder.step(st)
                if got is not None and got != "more":
                    self._welded = st, st.key, got
                now, s = self._clock(), self.welder.state()
                if s["trouble"] not in (why, "not yet") or got == "more" and now - said > 60:
                    said, why = now, s["trouble"]
                    print("[awareness] comparing his photos: %s" % s)
                if got is None:
                    self._stop.wait(2.0)
            except Exception as e:
                print("[awareness] comparing: %r at %s" % (e, traceback.extract_tb(sys.exc_info()[2])[-1][1:3]))
                self._stop.wait(5)

    def _hold_again(self, st):
        """Puts back what the laser scanner held, after comparing couldn't take its result over."""
        with st.lock:
            for v in st.views:
                if v.n in self._held_before:
                    v.held, v.pose, st.fixed[v.n] = True, self._held_before[v.n], self._held_before[v.n]

    def _weld(self):
        """Join the pieces of his map by photos from different spots that show the same, when he stands. True if there was something to do."""
        st = self.stitch
        if self._welded is None or st is None or self.m["lost"] or self.survey is not None or self._restitched or self.building or self._refit or rest.asleep():
            return False
        if self._clock() - self._still_since < 1.0:
            return False
        (of, key, got), self._welded = self._welded, None
        if of is not st or key is not st.key:
            return True
        if "unseen" in got:
            return self._spare(st, got)
        freed = False
        if st.holds():
            # They lie where the laser scanner says. But if the scanner's map doesn't fit well now, and comparing the photos agrees much
            # better with another arrangement, the photos win: a part drawn twice is put back onto the old one.
            agree = got.get("agree") or (0, 0, 0)
            weak = self.walls is not None and self.walls._fit is not None and self.walls._fit < walls.AGREES
            if not (weak and agree[1] >= agree[0] + max(5, 0.04 * agree[2])):
                return False                    # they lie where the laser scanner says
            freed = True
            with st.lock:
                self._held_before = dict(st.fixed)
                st.fixed = {}
                for v in st.views:
                    v.held = False
        before = st.poses()
        if not weld.put(st, got):               # a photo was taken off meanwhile
            self.welder.laid = None
            if freed:
                self._hold_again(st)
            return True
        if freed:
            with st.lock:
                for v in st.views:
                    if v.n in self._held_before:
                        v.held, st.fixed[v.n] = True, v.pose
            self.note = "He found he'd been here before and put himself back."
        after = st.poses()
        far = max(math.hypot(after[n][0] - before[n][0], after[n][1] - before[n][1]) for n in after)
        turn = max(abs(stitch.turned(after[n][2] - before[n][2])) for n in after)
        self._go_with_views(before)
        restitch._redrawn(st)
        print("[awareness] photos from different spots joined his map: %d ways between spots, %d of them with the laser scanner; %d of %d pairs of photos agree, before %d; photos moved by up to %.2f m and %.0f degrees" % (
            got["tied"], len(got["laser"]), got["agree"][1], got["agree"][2], got["agree"][0], far, math.degrees(turn)))
        if far > 0.15 or turn > 0.1:
            self.note = "He recognized things from different spots and joined the pieces of his map: photos moved by up to %.0f inches and %.0f\u00b0." % (far / 0.0254, math.degrees(turn))
        return True

    def _spare(self, st, got):
        """Takes photos off the map that it is better without, see weld.spare()."""
        here = set(v.n for v in st.views)
        gone, blurred = here.intersection(got["unseen"]), set(a for a, b in got["blurred"] if a in here and b in here)
        if not gone and not blurred:
            return True
        st.take_out(gone | blurred, True)
        st.save()
        print("[awareness] taken off his map: %d photos of what wasn't there when he looked again, %d blurred ones of which he has clearer ones" % (len(gone), len(blurred)))
        said = (["%d of what wasn\u2019t there when he looked again" % len(gone)] if gone else []) + (["%d blurred, of which he has clearer ones" % len(blurred)] if blurred else [])
        self.note = "He took photos off his map: %s." % ", ".join(said)
        return True

    def _straighten(self):
        """After he has turned around somewhere: learn from that how his cameras sit, and compare all that he saw from there with all that
        he saw from every other spot, see spots.py. One step at a time, while he stands. True if there was something to do."""
        st = self.stitch
        key = st.key if st is not None else None        # another one when the map is emptied or another one opened
        busy = lambda: self._stop.is_set() or self.stitch is not st or rest.asleep() or self.survey is not None or self.m["lost"] or self._clock() - self._still_since < 2.0 or st.key is not key or self._looks_wrong()
        if st is None or busy() or self.busy or self._restitched or self.building or self._clock() < self._straight:
            return False
        if self._learn_back(st, busy):
            return True
        rings = spots.rings(list(st.views), list(st.links))
        if not rings:
            self._straight = self._clock() + 5.0
            return False
        done = restitch.kept(st).get("spots") or {}
        learned, tried = done.get("believed") or [], done.get("tried") or []
        names, before = [r[0].n for r in rings], st.poses()

        def save(**new):
            done.update(new)
            restitch.keep(st, spots=done)
        if names[-1] not in learned and (exact() or _turn_known(st)):       # rebuild.py knows it better than one turn can tell, or one has told it already
            save(believed=names)
            return True
        if names[-1] not in learned:
            said_before, self.note = self.note, "He works out from the full turn how his cameras sit. Once that is done he keeps it. Driving him now puts it off..."
            got = spots.learn(st, rings[-1], busy)
            if busy():
                self.note = said_before
                return True
            learned_, (got, edges) = got, spots.believable(st, rings[-1], got)
            print("[awareness] full turn: %s; upright edges: %s; taken: %s" % (learned_, edges, sorted(got)))
            if busy():
                return True
            was = dict((k, simulator.size(k)) for k in got)
            first = not simulator.mount(True)["known"]
            new = dict((k, round(v, 1)) for k, v in got.items() if abs(v - was[k]) >= (0.05 if first and k.startswith("back_") else 0.6))
            said = ["%s %g\u00b0, not %g\u00b0" % ({"tilt": simulator.called("front") + " points down by", "fov": simulator.called("front") + " sees", "back_tilt": "back camera points down by",
                                                "back_fov": "back camera sees", "back_yaw": "back camera points to its right by"}[k], new[k], was[k]) for k in sorted(new)]
            if new and simulator.request({"action": "set", "values": new}).get("error"):
                new = {}
            if new:
                print("[awareness] a full turn showed: %s" % "; ".join(said))
                for e in (EYES, BACK_EYES):
                    if e is not None:
                        e.level.clear()
                self.better = None
                self.near.clear()
            _turn_told(st, bool(got))
            self._learned = said if new else []
            save(believed=names)                 # the older ones say nothing better
            return True
        if st.holds():
            self._straight = self._clock() + 5.0
            return False
        sits = _sits(st)
        if done.get("sits") != sits:
            said_before, self.note = self.note, "He puts his map together again with what he learned about his cameras..."
            for r in rings:
                spots.square(st, r, busy)
            if busy() or not st.refit(busy) or st.key is not key:
                self.note = said_before         # he is wanted for something else. Later again
                return True
            restitch._settle(st)
            self._go_with_views(before)
            self.note = "His map is put together again with what he learned about his cameras."
            st.save()
            save(sits=sits, tried=[])
            return True
        order = sorted(((i, k) for i in range(len(rings)) for k in range(i)), key=lambda p: -p[0])
        todo = [(rings[k], rings[i]) for i, k in order if [names[k], names[i], len(rings[k]), len(rings[i])] not in tried]
        if todo:
            A, B = todo[0]
            self.note = "He compares what he saw from %d places where he turned around. %d pairs to go." % (len(rings), len(todo))
            got = spots.tie(st, A, B, busy)
            if busy():
                return True
            here = set(v.n for v in st.views)
            if got is not None and got[0] in here and got[1] in here:
                gone = spots.bind(st, A, B, got)
                restitch._settle(st)
                after = st.poses()
                far = max(math.hypot(after[n][0] - before[n][0], after[n][1] - before[n][1]) for n in after)
                self._go_with_views(before)
                restitch._redrawn(st)
                self._tied = self._tied[0] + 1, max(self._tied[1], far)
                print("[awareness] two places tied: %d things fit, %d by chance; %d older links dropped; photos moved by up to %.2f m" % (st.tied[0], st.tied[1], gone, far))
            save(tried=tried + [[A[0].n, B[0].n, len(A), len(B)]])
            if len(todo) == 1:
                self._say_straight(rings)
            return True
        if self._learned:
            self._say_straight(rings)
        self._straight = self._clock() + 5.0
        return False

    def _try_again(self):
        """Photos that hang together with nothing yet are compared with the whole map once more, one group of them at a time, while he stands.
        True if there was something to do."""
        st = self.stitch
        key = st.key if st is not None else None
        busy = lambda: (self._stop.is_set() or self.stitch is not st or rest.asleep() or self.survey is not None or self.waiting > 0 or self.m["lost"] or
                        self._clock() - self._still_since < 2.0 or st.key is not key or self._looks_wrong())
        if st is None or busy() or self.busy or self._restitched or self.building or self._clock() < self._again or st.holds():
            return False
        tried = restitch.kept(st).get("again") or []
        got = spots.second_try(st, busy, tried)
        if got is None:
            self._again = self._clock() + 20.0
            return False
        what, links, group = got
        if busy() or links is None:
            return True
        if links:
            before = st.poses()
            with st.lock:
                here = set(v.n for v in st.views)
                st.links += [l for l in links if l[0] in here and l[1] in here]
            st.solve()
            restitch._settle(st)
            after = st.poses()
            far = max([math.hypot(after[n][0] - before[n][0], after[n][1] - before[n][1]) for n in after if n in before] or [0.0])
            self._go_with_views(before)
            restitch._redrawn(st)
            self.note = "%d older photos have found their place on the map." % len(group)
            print("[awareness] a second try: %d photos hang together with the map now, by %s; moved by up to %.2f m" % (len(group), sorted(l[4] for l in links), far))
            st.save()
        restitch.keep(st, again=(tried + [what])[-400:])
        return True

    def _say_straight(self, rings):
        of = spots.groups(list(self.stitch.views), list(self.stitch.links))
        apart = len(set(of[r[0].n] for r in rings))
        words = ["He learned from the full turn: %s." % "; ".join(self._learned)] if self._learned else []
        if self._tied[0]:
            words.append("He tied places together, and photos moved by up to %.0f inches." % (self._tied[1] / 0.0254))
        if apart > 1:
            words.append("%d places where he turned around don't hang together yet, so only one of them is shown. Let him turn around once between them, or ask the API to re-stitch." % apart)
        elif len(rings) > 1:
            words.append("All %d places where he turned around hang together." % len(rings))
        self.note = " ".join(words) or self.note
        self._learned, self._tied = [], (0, 0.0)

    def _check_camera(self):
        """Now and then, while he stands: would another tilt or angle of view fit better to what he saw?"""
        st = self.stitch
        if self.building:
            return
        if self._refit:
            if self.survey is not None:
                return
            before = st.poses()
            if not st.refit(lambda: self._stop.is_set() or self.survey is not None):
                return
            self._refit = False
            self._follow_views(before)
            self.note = "His map is put together with the better numbers."
            return
        n = sum(l[4] == "landmarks" for l in st.links)
        if exact() or rest.asleep() or n < self._fits + 25 or self._clock() - self._still_since < 20:
            return
        self._fits = n
        for back in (False, True):
            got = st.calibrate(back, lambda: self._stop.is_set() or self.survey is not None or self._clock() - self._still_since < 1.0)
            if got:
                self.better = dict(got, back=back)
                return

    def _photos_wait(self):
        """Whether photos of a round are being put on the map: on a TX1 that takes long enough without anything else."""
        job = self.survey
        return job is not None and (bool(job.get("snap")) or not job["done"]) or self.waiting > 0 and self.placed()

    def _stitching(self):
        while not self._stop.wait(0.15):
            try:
                self.doing = "what the API said about his map"
                self._restitch_now()
                self.doing = "waiting until all his sensors say that he stands still" if self.survey is not None else ""
                self.stitch_now()
                if self._photos_wait() or self.moves is not None or motion_priority.held():
                    continue                    # everything else has time
                self.doing = "working out where things stand"
                self.fit_things()
                self.doing = "making his map fit together"
                if self._weld():
                    continue
                if self._straighten() or self._try_again():
                    continue
                self.doing = "checking how his cameras sit"
                if self._clock() - self._still_since > 1.0:
                    self.check_level((EYES, BACK_EYES))
                    if self._refit:
                        self._check_camera()
                if not self.name_views():
                    self._check_camera()
            except Exception as e:
                print("[awareness] stitching: %r at %s" % (e, traceback.extract_tb(sys.exc_info()[2])[-1][1:3]))
                self._stop.wait(5)

    def _draw_floor(self):
        """Draws the floor of the map for the page, and what else about all photos takes long. The page asks several times a second where he is, and must
        never wait for this: it did, and he seemed to stand still on the map."""
        kept, named = -99.0, -99.0
        while not self._stop.wait(0.5):
            try:
                st, now = self.stitch, self._clock()
                sduty = scheduler.knob("stitch_duty")
                if sduty is not None:
                    if st is None or not st.views or rest.asleep() or sduty <= 0.02:
                        self._stop.wait(0.5)
                        continue
                    if sduty < 0.99:
                        self._stop.wait(min(2.0, 0.5 * (1.0 - sduty) / max(0.05, sduty)))
                elif st is None or not st.views or rest.asleep() or self.moves is not None or motion_priority.held():
                    self._stop.wait(0.5)
                    continue
                begun, still = time.monotonic(), now - self._still_since > 1.5
                st.unplaced()
                old = st.drawn()
                # Everything anew only while he stands. On the way, what is new is laid on top of what is there
                if (old is None or old[0] != st.version) and (still or old is None or st._canvas is not None):
                    st.picture()
                    kept = 0.0
                elif still and kept <= 0.0:
                    st.keep_floor()
                    kept = now
                if still and now - named > 20.0:
                    named, key = now, self._name_key()
                    if self._to_name[0] != key:
                        self._to_name = key, len(name_map.todo(st))
                self._stop.wait(min(20.0, time.monotonic() - begun))        # at most half of a core
            except Exception as e:
                print("[awareness] floor: %r" % e)
                self._stop.wait(5)

    def _name_key(self):
        st = self.stitch
        return self.m["map"], len(st.views), st.version, os.path.getmtime(name_map.path(st)) if os.path.exists(name_map.path(st)) else 0

    def _painting(self):
        """What the photos show, in 3D: relief draws new wall pictures while he is idle and has memory to spare."""
        while not self._stop.wait(0.15):
            try:
                still = self._clock() - self._still_since > 1.5
                # after a move of his own the rest is held up for a while, but what he saw on the way should show
                stop = lambda: self._stop.is_set() or self._photos_wait() or rest.asleep() or trt_detector.needed() or motion_priority.held() and self._clock() - self._still_since < 1.5
                # Also while he looks for his place, but then only while he stands: without them nobody can tell whether it is the right map
                held_back = self.stitch is None or self.m["lost"] and not still or self.moves is not None or stop()
                if held_back and relief.GATE.enabled and relief.APART.proc is not None:
                    if self._stop.is_set():
                        why = "the map was stopped"
                    elif self.moves is not None:
                        why = "he is driving by himself"
                    elif rest.asleep():
                        why = "he is asleep"
                    elif trt_detector.needed():
                        why = "the object detector needs the memory"
                    elif self._photos_wait():
                        why = "photos are being put on the map"
                    else:
                        why = relief.GATE.interrupted() or "the work was held back"
                    relief.APART.finish(why)
                if held_back or not relief.RELIEF.step(self.stitch, stop, still):
                    self._stop.wait(0.4)
            except Exception as e:
                print("[awareness] painting: %r" % e)
                self._stop.wait(5)

    def start(self):
        if self.stitch is not None and self.shots:
            self.draws = True
            k = threading.Thread(target=self._draw_floor, name="floor")
            k.daemon = True
            k.start()
            k = threading.Thread(target=self._painting, name="relief")
            k.daemon = True
            k.start()
            k = threading.Thread(target=self._stitching, name="stitching")
            k.daemon = True
            k.start()
            if self.welder is not None:
                k = threading.Thread(target=self._comparing, name="comparing")
                k.daemon = True
                k.start()
        if self.sight.on():
            k = threading.Thread(target=self._know, name="recognize")
            k.daemon = True
            k.start()
        t = threading.Thread(target=self._run, name="awareness")
        t.daemon = True
        t.start()

    def stop(self):
        self._stop.set()
        if relief.GATE.enabled:
            relief.APART.close("the map was stopped")
        with self._lock:
            self._save(True)
            if self.stitch is not None:
                self.stitch.save()
            self._keep_beliefs()

    # ------------------------------------------------------------- from picture to place

    def _ray(self, x, y, shape):
        """Direction of a point in the picture (percent), as parts to the right, forward and up."""
        k = 2 * math.tan(math.radians(self.view["fov"]) / 2)
        tilt = math.radians(self.view["tilt"])
        right, down = (x / 100.0 - 0.5) * k, (y / 100.0 - 0.5) * k * shape
        ahead, yaw = math.cos(tilt) - down * math.sin(tilt), math.radians(self.view.get("yaw") or 0.0)
        return right * math.cos(yaw) + ahead * math.sin(yaw), ahead * math.cos(yaw) - right * math.sin(yaw), -math.sin(tilt) - down * math.cos(tilt)

    def _floor(self, x, y, shape):
        """(right, forward) from the camera to where that point meets the floor, or None."""
        r, f, u = self._ray(x, y, shape)
        if u > -0.05 or f <= 0.05:
            return None
        k = self.view["camera"] / -u
        return (r * k, f * k) if math.hypot(r * k, f * k) <= REACH_M else None

    def _laser_in(self, box, shape):
        """How far from the camera the laser scanner measured what is in this part of the picture, or None."""
        pts = self._beam
        if pts is None:
            now = self.laser()
            pts = [(r, f, u) for (r, f), u in zip(now, lidar_heights(now))]
        if not len(pts) or stitch.np is None:
            return None
        q = stitch.np.array([p[:3] for p in pts], float)
        cam = q * [-1, -1, 1] if self.view["back"] else q
        w, h = 100.0, 100.0 * shape
        p, front = stitch.Lens(self.view, w, h).pixels(cam)
        a, b = 0.12 * (box[2] - box[0]), 0.08 * (box[3] - box[1])
        ok = front & (p[:, 0] > box[0] + a) & (p[:, 0] < box[2] - a) & (p[:, 1] > (box[1] + b) * shape) & (p[:, 1] < (box[3] - b) * shape)
        if ok.sum() < 3:
            return None
        far = stitch.np.sort(stitch.np.hypot(cam[ok, 0] - (self.view.get("side") or 0.0), cam[ok, 1] - self.view["ahead"]))
        near = far[len(far) // 5]                   # the nearest may be something thin before it
        return float(stitch.np.median(far[(far >= near - 0.05) & (far < near + 0.5)]))

    def _place(self, right, forward):
        """From camera to map."""
        p = self.m["pose"]
        right, forward = right + (self.view.get("side") or 0.0), forward + self.view["ahead"]
        if self.view["back"]:
            right, forward = -right, -forward
        return (p["x"] + right * math.cos(p["h"]) + forward * math.sin(p["h"]), p["y"] - right * math.sin(p["h"]) + forward * math.cos(p["h"]))

    def _from_me(self, x, y):
        """(distance, bearing to the right) from his camera to a place on the map."""
        p = self.m["pose"]
        ahead, side, s, c = simulator.camera_ahead(), simulator.size("cam_side"), math.sin(p["h"]), math.cos(p["h"])
        dx, dy = x - p["x"] - ahead * s - side * c, y - p["y"] - ahead * c + side * s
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
        by_laser = self._laser_in(box, shape)
        if by_laser:                                # that is no guess
            got, spot = [(by_laser, 0.06)], spot or (0.0, by_laser)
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
        seen = []
        for t in things[:40]:
            s = self._measure(t, shape) if isinstance(t, dict) else None
            if s:
                seen.append(dict(s, id=t.get("id"), box=t["box"]))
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
                if by == th["by"] == "look" and s["name"] != th["name"] and " " in s["name"] and " " in th["name"]:
                    room = 0.4                      # a red tool cart beside a blue one: only what stands in the same place is the same
                if th["id"] not in used and (th["id"] == s["id"] if s["id"] else _same(th["name"], s["name"])) and far < min(3.5, room) and (best is None or far < best[0]):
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
        self._paired = []
        for s, th in pairs:
            x, y = self._place(s["right"], s["forward"])
            err = math.hypot(s["err"], p["err"] + p["herr"] * s["near"])
            if th is None:
                if s["id"] or any(_same(w["name"], s["name"]) and math.hypot(w["x"] - x, w["y"] - y) < 0.9 for w in self.m["wrong"]) or len(self.m["things"]) >= MAX_THINGS:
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
            self._paired.append((th, s))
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

    def _remember(self, img):
        """Keep how the things of the last picture look, to know them again. Only names that an API or a person gave, and nothing that walks."""
        return sum(self.sight.learn(th["id"], img, s["box"]) for th, s in self._paired
                   if th["name"] not in MOVERS and (th["by"] == "look" or "name" in th["told"]) and s["sure"] >= 0.6 and th in self.m["things"])

    def recognize(self):
        """Look for what he knows in the picture of now, by himself. Slow work, so not in tick()."""
        now = self._clock()
        if self.busy or not self.placed() or now - self._still_since < 1.0 or now < self._sighted or not self.sight.views:
            return
        began = time.time()
        with self._lock:
            self.sight.keep([t["id"] for t in self.m["things"]])
            at = dict(self.m["pose"])
        views = [(self.grab() if self.grab else None, simulator.mount()), (self.back() if self.back else None, simulator.mount(True))]
        found = [(self.sight.find(sight.picture(jpeg)), jpeg, view) for jpeg, view in views if jpeg]
        self._sighted = now + max(SIGHT_S, 10 * (time.time() - began))      # a tenth of one processor at most
        with self._lock:
            p = self.m["pose"]
            if self.busy or math.hypot(p["x"] - at["x"], p["y"] - at["y"]) > 0.05 or abs(_turned(p["h"] - at["h"])) > 0.05:
                return                          # he moved meanwhile
            known, self.knew = dict((t["id"], t) for t in self.m["things"]), []
            for got, jpeg, view in found:
                things = [{"id": i, "name": known[i]["name"], "box": box, "on_floor": known[i]["z"] < 0.05, "depth_ft": known[i]["l"] / FOOT, "sure": min(0.95, 0.5 + n / 80.0)}
                          for i, n, box in got if i in known]
                if things:
                    self._see(things, [], jpeg_shape(jpeg), "sight", False, view)
                    self.knew += [th["id"] for th, _ in self._paired]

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

    def look(self, provider=None):
        """Show the camera picture to the API once, in the background, and the one from behind. Only when a person presses the button."""
        with self._lock:
            if self.busy:
                return {"ok": False, "error": "He is looking already."}
            if self.m["lost"]:
                return {"ok": False, "error": "He doesn't know yet where he is on this map, so he can't put things in their places."}
            w = self.wheels() if self.wheels else None
            if w and (abs(w[0]) > 6 or abs(w[1]) > 6):
                return {"ok": False, "error": "He is moving. Look again when he stands still."}
            jpeg = self.grab() if self.grab else None
            if not jpeg:
                return {"ok": False, "error": "There is no camera picture."}
            pose = dict(self.m["pose"])
            self.busy, self.note = True, "Looking..."
            self.m["looked"] = dict(x=pose["x"], y=pose["y"], h=pose["h"], t=self._clock())
            views = [(jpeg, simulator.mount())]
            behind = self.back() if self.back else None
            if behind:
                views.append((behind, simulator.mount(True)))
        t = threading.Thread(target=self._look, args=(provider, views, pose), name="awareness-look")
        t.daemon = True
        t.start()
        return {"ok": True}

    def restitch(self, provider=None):
        """Show the API his photos and let it say which ones show the same spots, see restitch.py. Only when a person presses the button."""
        with self._lock:
            st = self.stitch
            if self.asking or self._restitched or self.building:
                return "He is at it already."
            if self.survey is not None:
                return "He is turning around and taking photos. Do this when he is done."
            if st is None or len(st.views) < 4:
                return "There are too few photos on this map. Let him turn around once first."
            views = restitch.choose(st)
            if len(views) < 4:
                return "Most of this map came from another robot, without its photos."
            old = restitch.kept(st)
            if old.get("answer") and old.get("views") == [v.n for v in views]:
                self._restitched = self.m["map"], views, old["answer"], provider, True
                self.note = "These photos were shown to the API before. He uses the answer that he kept, and nothing is sent."
                return None
            self.asking, self.note = True, "%d photos are on their way to the API..." % len(views)
            here = self.m["map"]

        def ask():
            try:
                got = self.ask(provider, restitch.SYSTEM, restitch.text(views), restitch.sheets(views), what="restitch")
                restitch.read(got, len(views))              # raises if it is something else
                with self._lock:
                    if self.m["map"] != here:
                        self.note = "Another map was opened meanwhile, so the answer was not used."
                        return
                    restitch.keep(st, views=[v.n for v in views], answer=got)
                    self._restitched = here, views, got, provider, False
                    self.note = "The answer is here. He measures now what it says."
            except Exception as e:
                self.note = "Asking failed: %s" % str(e)[:200]
            finally:
                self.asking = False
        t = threading.Thread(target=ask, name="awareness-restitch")
        t.daemon = True
        t.start()
        return None

    def name_all(self, provider=None, stop=False):
        """Show the API the photos of this whole map, many in each request, and put the names where he measured the things. See name_map.py.
        Only when a person presses the button, which says how many requests that takes."""
        with self._lock:
            if stop:
                if self.all_names:
                    self.all_names["stop"] = True
                return None
            st = self.stitch
            if self.asking or self._restitched or self.building or self.all_names:
                return "He is at it already."
            if self.survey is not None:
                return "He is turning around and taking photos. Do this when he is done."
            views = name_map.todo(st) if st is not None else []
            if not views:
                return "Everything on this map was named already, or it has no photos yet. New photos can be named later."
            here, self.asking = self.m["map"], True
            self.all_names = job = {"done": 0, "of": name_map.requests(len(views)), "stop": False}
            self.note = "%d photos are on their way to the API, in %d request%s..." % (len(views), job["of"], "" if job["of"] == 1 else "s")

        def ask():
            why = ""
            try:
                for k in range(0, len(views), name_map.IN_ONE):
                    if job["stop"] or self.m["map"] != here:
                        break
                    part = views[k:k + name_map.IN_ONE]
                    rows = _rows(name_map.tidy(self.ask(provider, name_map.SYSTEM, name_map.text(part), name_map.sheets(part), what="names")), len(part))
                    name_map.keep(st, dict((v.n, things) for v, (things, _) in zip(part, rows)))
                    job["done"] += 1
                    if self.m["map"] != here:           # it is kept with its own map
                        break
                    self._named(provider, [(v, things) for v, (things, _) in zip(part, rows)])
            except Exception as e:
                why = " Then it failed: %s. What was answered is kept, so press it again for the rest." % str(e)[:160]
            finally:
                with self._lock:
                    self.asking, self.all_names = False, None
                    if self.m["map"] == here:
                        self.note = "%d of %d request%s answered. %d things are on this map now.%s" % (job["done"], job["of"], "" if job["of"] == 1 else "s", len(self.m["things"]), why)
                    self._changed = True
        t = threading.Thread(target=ask, name="awareness-names")
        t.daemon = True
        t.start()
        return None

    def _named(self, provider, rows):
        """Put what the API named in photos that he kept into the map, each from where its photo was taken."""
        n = 0
        for v, things in rows:
            things = [t for t in things if _name(t.get("name")) not in MOVERS]
            img = stitch.cv2.imdecode(stitch.np.frombuffer(v.jpeg, stitch.np.uint8), stitch.cv2.IMREAD_GRAYSCALE)
            with self._lock:
                n += self._see_view(v, things, "look")
                self._remember(img)
            v.named = True
            if self.teach:
                self.teach(provider, bytes(v.jpeg), in_view(things))
        self.solid.update(None)                     # so that all of them are put to where something was measured
        self.fit_things()
        return n

    def _see_view(self, v, things, by):
        """As _see(), for a photo that he took before, from where it was taken and with what the laser scanner measured then."""
        x, y, h = stitch.add(v.pose, (0, 0, math.pi)) if v.back else v.pose
        here, sign = self.m["pose"], -1.0 if v.back else 1.0
        pts = v.scan.pts * sign if v.scan is not None else []
        self.m["pose"] = {"x": x, "y": y, "h": h, "err": 0.1, "herr": 0.05}
        self._beam = [(r, f, u) for (r, f), u in zip(pts, lidar_heights(pts))]
        try:
            return self._see(things, [], v.size[0] / float(v.size[1]), by, False, simulator.mount(v.back))
        finally:
            self.m["pose"], self._beam = here, None

    def rebuild(self, stop=False):
        """Put the photos of this map together from the pictures alone, see rebuild.py. On him, no API. Only when a person presses the button."""
        with self._lock:
            if stop:
                if self.building:
                    self.building.update(stop=True, what="stops...")
                return None
            st = self.stitch
            if self.building or self.asking or self._restitched or self._refit:
                return "He is at it already."
            if self.survey is not None:
                return "He is turning around and taking photos. Do this when he is done."
            if st is None or len(st.views) < rebuild.LEAST:
                return "There are too few photos on this map. Let him turn around once first."
            if relief._free_mb() < rebuild.FREE_MB:
                return "Too little memory is free for that now. Try again when he isn't training."
            self.building = job = {"part": 0.0, "what": "begins", "stop": False}

        def say(part, what):
            job.update(part=round(part, 2), what=what if not job["stop"] else "stops...")

        def work():
            key = st.key
            stop = lambda: job["stop"] or self._stop.is_set() or self.stitch is not st or st.key is not key
            try:
                if rebuild.python() is None:
                    rebuild.fetch(lambda what: say(0.0, what), stop)
                got = rebuild.run(st, say, stop)
                while self.survey is not None or self._clock() - self._still_since < 1.0:       # not under his wheels
                    if stop():
                        raise rebuild.Failed("")
                    time.sleep(0.2)
                self._rebuilt(st, got, stop)
            except rebuild.Failed as e:
                self.note = str(e) or "Stopped. His map is as it was."
            except Exception as e:
                print("[rebuild] %r" % e)
                self.note = "Putting the photos together failed: %s" % str(e)[:160]
            finally:
                self.building = None
        t = threading.Thread(target=work, name="awareness-rebuild")
        t.daemon = True
        t.start()
        return None

    def _rebuilt(self, st, got, stop):
        """Take over what rebuild.run() found."""
        with st.lock:
            before = st.poses()
            links = [[a, b, list(p), np.asarray(i).tolist(), k] for a, b, p, i, k in st.links]
        new = dict((k, round(v, 2)) for k, v in got["sizes"].items())
        shown = dict((f[0], f[3]) for f in simulator.FIELDS)
        old = dict((k, simulator.size(k) / shown[k]) for k in new)
        if stop():
            raise rebuild.Failed("")
        error = simulator.request({"action": "set", "values": new}).get("error")
        if error:
            raise rebuild.Failed("The numbers for his cameras could not be saved: %s" % error)
        placed = rebuild.apply(st, got)
        if not placed:
            simulator.request({"action": "set", "values": old})
            raise rebuild.Failed("The map was changed meanwhile, so it stays as it is. Try again.")
        rings = spots.rings(list(st.views), list(st.links))
        names = [r[0].n for r in rings]
        sits = [[round(float(st.mount(b).get(k) or 0.0), 3) for k in ("camera", "tilt", "fov", "ahead", "yaw", "side")] for b in (False, True)]
        restitch.keep(st, undo={"poses": dict((str(n), list(p)) for n, p in before.items()), "links": links, "sizes": old},
                      spots={"believed": names, "sits": sits, "tried": [[names[k], names[i], len(rings[k]), len(rings[i])] for i in range(len(rings)) for k in range(i)]})
        for e in (EYES, BACK_EYES):
            if e is not None:
                e.level.clear()
        self.better = None
        self.near.clear()
        with self._lock:
            here = self._pose()
            self._go_with_views(before)
            self.m["pose"].update(zip("xyh", here))         # apply() leaves the newest photo, and so him, where it was
        hidden, took = len(st.unplaced()), max(1, int(round(got["seconds"] / 60.0)))
        self.note = ("He put %d of %d photos together from the pictures alone, in %d minute%s. His %s sees %.0f\u00b0 and points down by %.0f\u00b0, the one behind %.0f\u00b0 and %.0f\u00b0."
                     % (len(placed), got["asked"], took, "" if took == 1 else "s", simulator.called("front"), new["fov"], new["tilt"], new["back_fov"], new["back_tilt"])
                     + (" That one sits %.0f inches high, %.0f behind the middle of his big wheels and %.0f to the %s of his middle." % (new["back_camera"], new["back_off"], abs(new["back_side"]), "right" if new["back_side"] > 0 else "left") if "back_camera" in new else "")
                     + (" %d photo%s left out of the picture, because nothing shows where they belong." % (hidden, " is" if hidden == 1 else "s are") if hidden else ""))

    def _go_with_views(self, before):
        """All views were fitted together anew: he himself, and what is on his map, stay where they are beside the nearest ones."""
        after = self.stitch.poses()
        with self._lock:
            now = self._pose()
            if not any(n in after for n in before):
                return
            n = min((n for n in before if n in after), key=lambda n: math.hypot(before[n][0] - now[0], before[n][1] - now[1]))
            x, y, h = stitch.add(after[n], stitch.sub(before[n], now))
            seen = [(stitch.sub(now, before[k]), stitch.sub((x, y, h), after[k])) for k in before if k in after]
            self._leap(max(math.hypot(p[0] - q[0], p[1] - q[1]) for p, q in seen), "his photos were put together again")
            self.m["pose"].update(x=x, y=y, h=h)
            self._known_at, self._missed, self._odd, self._changed = None, [], set(), True
        self._follow_views(before)

    def _restitch_now(self):
        """The part of restitch() that he does himself. In the thread that looks after the views, while he stands."""
        todo = self._restitched
        if not todo or self.busy or self.survey is not None or todo[0] != "back" and self._clock() - self._still_since < 1.0:
            return
        try:
            st = self.stitch
            before = st.poses()
            if todo[0] == "back":
                if todo[1] == self.m["map"] and restitch.put_back(st):
                    self._go_with_views(before)
                    self.note = "His map is as it was before."
                return
            here, views, answer, provider, again = todo
            if here != self.m["map"]:
                return
            got = restitch.apply(st, views, restitch.read(answer, len(views)))
            if got["new"]:
                self._go_with_views(before)
            for n, spots in sorted(got["names"].items(), key=lambda s: -len(s[1]))[:6] if self.teach and not again else []:
                v, seen, things = next(v for v in views if v.n == n), set(), []
                for name, x, y in spots:
                    name = name.split(",")[0].strip()
                    if name.lower() not in seen:
                        seen.add(name.lower())
                        things.append({"name": name, "box": [100 * x, 100 * y, 100 * x, 100 * y], "sure": 0.9})
                if len(things) > 1:
                    self.teach(provider, v.jpeg, in_view(things))
            self.note = ("The API named %d pair%s of photos that show the same spots. " % (got["named"], "" if got["named"] == 1 else "s")
                         + ("He measured each one himself, and %d held. " % got["held"] if got["named"] else "")
                         + ("%d of them tied photos together that were not before: photos moved by up to %.1f inches and %.0f\u00b0." % (got["new"], got["moved"][0] / 0.0254, got["moved"][1])
                            if got["new"] else "None of them was new to him, so his map stays as it is. More photos from other places would help more."))
        except Exception as e:
            print("[awareness] restitch: %r" % e)
            self.note = "Putting the map together again failed: %s" % str(e)[:160]
        finally:
            self._restitched = None

    def _look(self, provider, views, pose):
        try:
            with self._lock:
                known = sorted(set(t["name"] for t in self.m["things"] if any(
                    abs(_turned(self._from_me(t["x"], t["y"])[1] - (math.pi if view["back"] else 0))) < math.radians(view["fov"]) / 2 + 0.1 for _, view in views)))
            text = "Picture 1: ahead. Picture 2: behind." if len(views) > 1 else "Picture 1."
            if known:
                text += " Call these by the same names if you see them: %s." % ", ".join(known[:20])
            answer = _rows(self.ask(provider, SYSTEM, text, [jpeg for jpeg, _ in views]), len(views))
            n, new = 0, 0
            images = [sight.picture(jpeg) for jpeg, _ in views]
            with self._lock:
                p = self.m["pose"]
                if math.hypot(p["x"] - pose["x"], p["y"] - pose["y"]) > 0.15 or abs(_turned(p["h"] - pose["h"])) > 0.1:
                    self.note = "He moved while he was looking, so that look doesn't count."
                    return
                for (things, walls), (jpeg, view), img in zip(answer, views, images):
                    n += self._see(things, walls, jpeg_shape(jpeg), "look", True, view)
                    new += self._remember(img)
                if self.teach:
                    for (things, _), (jpeg, _) in zip(answer, views):
                        self.teach(provider, jpeg, in_view(things))
            self.note = "He recognized %d thing%s%s." % (n, "" if n == 1 else "s", " ahead and behind him" if len(views) > 1 else "")
            if new:
                self.note += " He will know %d of them again by himself." % new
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

    def find_thing(self, name):
        """The id of the nearest thing with that name, or None."""
        with self._lock:
            hits = [t for t in self._find(name) if t["sure"] >= 0.3]
            return hits[0]["id"] if hits else None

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
        """{"action": "set" | "right" | "gone" | "add" | "pose" | "clear", ...}. Returns None or what is wrong."""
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
                    self.m["lost"] = self.unsure = False
                    self._settled = self._witness = None        # a finger on the page is not that exact: a photo may still put him right
                    self._missed, self._odd, self.carried, self.strange = [], set(), False, False
                if h is not None:
                    p.update(h=_turned(h), herr=0.06)
            elif action == "watch":
                self.m["watch"] = data.get("on") is True
            elif action == "clear":
                keep = dict((k, self.m[k]) for k in ("ratios", "watch", "map", "mapping"))
                self._empty()
                self.m.update(keep)
                if self.stitch is not None:
                    self.stitch.clear()
                self.near.clear()
                self.sight.keep([])
                self._nothing_known()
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
        out = self.near.around(self.laser())
        with self._lock:
            p, known = self.m["pose"], []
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

    def close_words(self, sides=None, close=None):
        """What close() says, as sentences. Empty when nothing at all is known."""
        got = [a for n, a in enumerate(close or self.close()) if sides is None or n in sides]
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

    def where(self, name):
        """Where the things with this name are by his map, or None if it has none."""
        with self._lock:
            hits = self._find(name)
            if not hits:
                return None
            return "The %s is %s%s." % (hits[0]["name"], self.words(hits[0]), " I'm not sure about it." if hits[0]["sure"] < 0.6 else "") \
                if len(hits) == 1 else "I know %d: %s." % (len(hits), "; ".join("one %s" % self.words(t) for t in hits[:4]))

    def toward(self, deg, wide=50, most=5):
        """The things on his map that he is sure of in one direction (degrees to the right of ahead), nearest first, in words."""
        with self._lock:
            got = [(self._from_me(t["x"], t["y"]), t) for t in self.m["things"] if t["sure"] >= 0.6]
            got = sorted([(d, t["name"], self.words(t)) for (d, b), t in got if abs((math.degrees(b) - deg + 180) % 360 - 180) <= wide])
            return ["%s %s" % (name, where) for _, name, where in got[:most]]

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
                return "%s%s" % ("From my map: %s. " % got if got else "", "Close to me: " + by if by else "") if got or by else "My map is empty. Use Look around on the Map tab, or tell me, like \"there is a couch 6 feet ahead\"."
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
                return self.where(m.group(1))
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

    def resting(self):
        """The maps besides the one that he uses, if there is something on them."""
        return [dict((k, m[k]) for k in ("id", "name", "views", "things", "used")) for m in maps.every() if m["id"] != self.m["map"] and (m["things"] or m["views"])]

    def all_maps(self):
        """The one that he uses first, then the others that have something on them."""
        name = next((m["name"] for m in maps.every() if m["id"] == self.m["map"]), "")
        return ([{"id": self.m["map"], "name": name}] if self.m["map"] and (self.m["things"] or self.m["walls"] or maps.by_hand(self.m["map"])["things"]) else []) + self.resting()

    def for_simulator(self, i=None, hand=True):
        """(things, pose) to practice in: what stands in his way, walls as thin things. i: of a map that rests.
        hand: with what was placed by eye for practice. On his own drives it doesn't count, for he never measured it."""
        if i and i != self.m["map"]:
            m = dict({"things": [], "walls": [], "pose": {"x": 0.0, "y": 0.0, "h": 0.0}}, **maps.beliefs(i))
        else:
            m = self.m
        hand = maps.by_hand(i or self.m["map"]) if hand and (i or self.m["map"]) else {"things": [], "walls": []}
        with self._lock:
            out = [{"name": "the " + t["name"], "x": t["x"], "y": t["y"], "w": t["w"], "l": t["l"], "h": t["h"], "z": t["z"], "turn": t["turn"], "sure": t["sure"], "told": t.get("told") or []}
                   for t in m["things"] + hand["things"] if t["sure"] >= 0.3 and t["name"] not in MOVERS]
            for w in m["walls"] + hand["walls"]:
                out.append({"name": "the wall", "x": (w["x1"] + w["x2"]) / 2, "y": (w["y1"] + w["y2"]) / 2, "z": 0.0, "h": 2.3, "l": 0.08, "sure": 0.8, "told": ["place"] if w.get("told") else [],
                            "w": math.hypot(w["x2"] - w["x1"], w["y2"] - w["y1"]), "turn": math.atan2(w["x2"] - w["x1"], w["y2"] - w["y1"]) - math.pi / 2})
            p = m["pose"]
            return out, (p["x"], p["y"], p["h"])

    def solid_things(self):
        """What was measured on all of his map, for planner.py."""
        self.solid.update(self.stitch)
        return self.solid.things()

    def fit_things(self):
        """Move what a picture named to where something was measured. Not what a person has placed."""
        if not self.solid.update(self.stitch):
            return
        with self._lock:
            for t in self.m["things"]:
                if "place" in t["told"] or t["name"] in MOVERS or t["z"] > 1.0:
                    continue
                got = self.solid.fit(t, t.get("from") or self._pose())
                if got:
                    t["x"], t["y"], t["err"] = got[0], got[1], min(t["err"], 0.12)
                    if "size" not in t["told"]:
                        t["w"], t["l"], t["turn"] = got[2:]
                    self._changed = True

    def raw_file(self):
        """The file with his whole map, and how he and his sensors stand just now. For finding out why a map isn't right."""
        import update
        about, s = {"version": update.START, "when": int(time.time())}, lidar.SCANNER
        parts = {"map": lambda: dict((k, self.m.get(k)) for k in ("pose", "leaps", "lost", "mapping", "watch")),
                 "by": lambda: [self.by, self.note, self.trip], "trouble": lambda: self.trouble, "pulls": lambda: self.pulls, "fusion": lambda: self.fusion and self.fusion.state(), "each": lambda: dict(getattr(self.seen, "sums", {})), "motion": self.motion.status, "sizes": simulator.sizes,
                 "scanner": lambda: s and dict(s.set), "turn": lambda: s and s.newest(), "rider": lambda: self.rider and dict(self.rider.state(), leaps=self.rider.leaps),
                 "gyro": lambda: self.felt and self.felt.state(), "deep": lambda: DEEP and DEEP.state(), "glanced": lambda: self.glanced, "comparing": lambda: self.welder and self.welder.state(), "rides": lambda: self.rider and self.rider.rides(), "moves": lambda: list(getattr(self.seen, "log", ()))}
        for k, get in parts.items():
            try:
                about[k] = get()
            except Exception as e:              # the photos are worth having without it, too
                about[k] = "%r" % e
        with self._lock:
            about["things"] = {"name": self._name(), "things": [dict((k, t[k]) for k in maps.THING) for t in self.m["things"] if maps.passed_on(t)],
                               "walls": [dict((k, w[k]) for k in ("x1", "y1", "x2", "y2")) for w in self.m["walls"]]}
        return self.stitch.raw(about)

    def from_file(self, path, name=""):
        """Makes a map of a file with photos, see maps.from_photos(), and opens it. The file goes afterwards. It takes a minute or more: beside all else."""
        with self._lock:
            if self.coming and not self.coming.get("done"):
                return "Another map is just being read. Wait until it is there."
            self.coming = {"done": False, "n": 0, "of": 0, "error": ""}

        def say(n, of):
            self.coming.update(n=n, of=of)
            time.sleep(0.01)                    # the rest of him goes on

        def work():
            try:
                i = maps.from_photos(path, name, say=say)
                self.coming.update(opens=True, name=(maps.info(i) or {}).get("name") or "", id=i)
                end = self._clock() + 60
                while self.busy and self._clock() < end:
                    time.sleep(0.2)             # he is just looking around
                why = self.map_action({"do": "open", "id": i})
                self.coming.update(done=True, error=why and "The map is there, but he doesn't use it yet: %s Choose it above." % why or "")
                print("[awareness] map %s read from a file, %d photos. %s" % (i, self.coming["n"], why or "He uses it now."))
            except Exception as e:
                self.coming.update(done=True, error=str(e)[:200] or repr(e))
                print("[awareness] map from a file: %r" % e)
            finally:
                try:
                    os.remove(path)
                except OSError:
                    pass
        t = threading.Thread(target=work, name="map from a file")
        t.daemon = True
        t.start()
        return None

    def state(self):
        with self._lock:
            p, r3 = self.m["pose"], lambda v: round(v, 3)
            things = []
            for t in self.m["things"]:
                d, b = self._from_me(t["x"], t["y"])
                things.append({"id": t["id"], "name": t["name"], "x": r3(t["x"]), "y": r3(t["y"]), "z": r3(t["z"]), "w": r3(t["w"]), "l": r3(t["l"]), "h": r3(t["h"]),
                               "turn": r3(t["turn"]), "sure": r3(t["sure"]), "err": r3(t["err"]), "told": t["told"], "by": t["by"], "missed": t["missed"], "sight": self.sight.knows(t["id"]), "now": t["id"] in self.knew,
                               "distance": r3(max(0.0, d - t["l"] / 2)), "bearing": r3(b), "words": self.words(t)})
            things.sort(key=lambda t: t["distance"])
            out = {"ok": True, "x": r3(p["x"]), "y": r3(p["y"]), "heading": r3(p["h"]), "err": r3(p["err"]), "things": things,
                    "walls": [dict((k, r3(v) if isinstance(v, float) else v) for k, v in w.items()) for w in self.m["walls"]], "busy": self.busy, "note": self.note,
                    "watch": self.m["watch"], "leap": (self.m.get("leaps") or [None])[-1], "by": self.by, "pulls": dict((k, list(v)) for k, v in self.pulls.items()), "trouble": self.trouble and self.trouble["what"], "fusion": self.fusion.state() if self.fusion is not None else None, "motion": self.motion.status(), "trip": [round(float(v), 3) for v in self.trip], "each": dict((k, [round(float(q), 2) for q in v]) for k, v in getattr(self.seen, "sums", {}).items()), "moving": self._clock() - self._still_since < 1.0, "learned": len(self.m["ratios"]), "size": simulator.sizes()}
        # What takes longer comes without the lock, or his moves would wait for the page
        close = self.close()
        out.update(near=self.near.picture(), close=close, close_words=self.close_words(close=close), stitch=self._stitch_state())
        return out

    def _undo(self):
        """Whether the map can be put back to how it was before the API helped with it."""
        try:
            path = os.path.join(self.stitch.folder, "restitch.json")
            key = path, os.stat(path).st_mtime
        except (OSError, IOError, AttributeError):
            return False
        if self._undo_is[0] != key:
            self._undo_is = key, bool(restitch.kept(self.stitch).get("undo"))
        return self._undo_is[1]

    def _names_state(self):
        """How many photos and requests naming this whole map would take, or how far it is."""
        st, job = self.stitch, self.all_names
        if job:
            return {"done": job["done"], "of": job["of"]}
        if st is None:
            return {"photos": 0, "requests": 0}
        key = self._name_key()
        if self._to_name[0] != key and not self.draws:
            self._to_name = key, len(name_map.todo(st))
        return {"photos": self._to_name[1], "requests": name_map.requests(self._to_name[1])}

    def _stitch_state(self):
        st, like = self.stitch, self.like
        out = {"on": st is not None, "waiting": self.waiting, "coming": dict(self.coming) if self.coming else None, "id": self.m["map"], "mapping": self.m["mapping"], "lost": self.m["lost"], "unsure": self.unsure, "carried": self.carried and self.unsure, "strange": self.strange,
               "like": {"id": like["id"], "name": maps.info(like["id"]).get("name") or "", "views": maps.info(like["id"]).get("views") or 0, "busy": like["go"]} if like else None, "unplaced": len(st._unplaced[1] if self.draws else st.unplaced()) if st is not None else 0, "back_known": simulator.mount(True)["known"], "back_words": "" if simulator.mount(True)["known"] else self.back_words(), "asking": self.asking or bool(self._restitched), "building": dict((k, v) for k, v in self.building.items()) if self.building else None, "engine": rebuild.python() is not None, "undo": self._undo(), "back_views": sum(v.back for v in list(self.stitch.views)) if self.stitch else 0, "names": self._names_state(), "herr": round(self.m["pose"]["herr"], 3), "maps": maps.every(), "better": self.better}
        if st is not None:
            pic = st.drawn() if self.draws else st.picture()
            out.update(views=len(st.views), floor=dict(pic[2], v=pic[0]) if pic else None, points=st.points_version, solid=self.solid.version,
                       misfit=round(st.misfit, 3) if st.misfit is not None else None, relief=relief.RELIEF.state(st))
        return out


MAP = EYES = BACK_EYES = RIDER = DEEP = FLOOR = None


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


class Trust(object):
    """Who may say that he stands while he is told to drive. A camera above bare concrete, or a scanner that sees what goes along with him, always says
    so, and his place on the map would never change. So only one that has just shown that it sees him move is believed, and for longer if the laser and
    the depth camera both say it. From the others it is as if they saw nothing: the wheels carry on, or who does see him move."""
    AFTER_S, LEAST_M, SEEN_M, FADE_M, SHARE, PATIENCE_M = 2.0, 0.12, 0.04, 0.4, 0.35, 0.5

    def __init__(self):
        self.want, self.was, self.since = 0.0, None, None        # metres that he should have gone, fading; when it was last asked; when the push began
        self.did = dict((k, 0.0) for k in ("laser", "depth", "cameras"))
        self.heard = dict((k, 0.0) for k in self.did)            # metres that he should have gone while this one told anything
        self.proven = dict((k, False) for k in self.did)
        self.alone, self.both, self.driving = dict((k, 0.0) for k in self.did), False, False

    def _begin(self):
        self.want, self.both = 0.0, False
        for k in self.did:
            self.did[k] = self.heard[k] = self.alone[k] = 0.0

    def step(self, w, now, said, rolls):
        """w: (x, y, dial) that the wheels are told; said: {who: metres ahead since the last time, None if it can't tell}."""
        dt, self.was = min(0.5, now - self.was) if self.was is not None else 0.0, now
        x = w[0] if w else 0
        self.driving = abs(x) >= motion.SURE_PUSH
        if not self.driving:
            self.since = None
            return
        way = 1 if x > 0 else -1
        if self.since is None or self.since[1] != way:
            self.since = now, way
            self._begin()
        if now - self.since[0] < self.AFTER_S:                   # the brake opens first, and pictures come late: nobody says yet that he stands
            for who, m in said.items():
                self.did[who] += (m or 0.0) * way
                if self.did[who] >= self.SEEN_M:                 # but who sees him move does see it
                    self.proven[who], self.alone[who] = True, 0.0
            return
        e = simulator.size("speed") * simulator.pace(w[2]) * abs(x) / 100.0 * dt
        k = math.exp(-e / self.FADE_M)
        self.want = self.want * k + e
        for who, m in said.items():
            self.heard[who] = self.heard[who] * k + (e if m is not None else 0.0)
            self.did[who] = self.did[who] * k + (m or 0.0) * way
        sure = [who for who in self.did if self.heard[who] >= self.LEAST_M]
        moves = [who for who in self.did if self.did[who] >= max(self.SEEN_M, self.SHARE * self.heard[who])]        # that shows sooner
        stands = [who for who in sure if who not in moves]
        # Also if none of them has seen him move since the start: his wheels may need more to get going than he believes. One alone isn't enough, not
        # even when he doesn't shake: on a smooth floor he may roll slowly without that
        self.both = not moves and not rolls and "laser" in stands and "depth" in stands
        for who in moves:
            self.proven[who], self.alone[who] = True, 0.0
        for who in stands:
            self.alone[who] += e
            if self.proven[who] and not self.both and (moves or rolls or self.alone[who] > self.PATIENCE_M):
                self.proven[who] = False
                print("[awareness] the %s say(s) that he stands, but he is told to drive%s: not believed until it sees him move" % (
                    who, " and the %s see(s) him move" % moves[0] if moves else " and shakes" if rolls else ""))

    def sees(self, who):
        return not self.driving or self.proven[who] or self.both and self.heard[who] >= self.LEAST_M


def by_all(rider, eyes_, felt=None, clock=time.monotonic, deep=None, told=lambda: None):
    """() -> how he moved, and () -> whether the next answer comes soon, for Awareness: by the laser scanner while it follows him, else by
    the depth camera, else by the others. felt: the motion sensor, gyro.Gyro. It knows the turn better than they do, and also when they see nothing.
    deep: deep_ride.DeepRider. Each of them can be fooled by itself, so they watch each other. seen.sums: what each has counted, seen.log: the same second by second."""
    names = "laser", "depth", "cameras", "sensor", "used"
    sums, log, now_ = dict((k, [0.0, 0.0]) for k in names), collections.deque(maxlen=900), dict((k, [0.0, 0.0]) for k in names)
    last = {"path": None, "felt": None, "at": clock(), "weak": False, "blind": -99.0, "step": clock(), "rolls": None}
    trust = Trust()
    tally = [0.0, 0.0]                          # metres by the cameras and by the depth camera, fading

    def count(who, got):
        if got is not None:
            for s in (sums[who], now_[who]):
                s[0], s[1] = s[0] + (math.hypot(got[0], got[1]) if got[3] else 0.0), s[1] + abs(got[2])

    def alone(laser, got, went):
        """He is told to drive and shakes as he does when he rolls, but one of them says that he stands. Two that say so are right: then his wheels are
        blocked. If it is a single one, that one is fooled."""
        now, w = clock(), told()
        dt, last["step"] = min(0.5, now - last["step"]), now
        if not (felt is not None and w and abs(w[0]) >= 15 and felt.rolls()):
            last["rolls"] = None
            return laser, got
        r = last["rolls"] = last["rolls"] or {"for": 0.0, "laser": [0.0, 0.0, 0.0], "cameras": [0.0, 0.0, 0.0], "depth": [0.0, 0.0, 0.0]}
        r["for"] += dt
        for k, m in (("laser", laser), ("cameras", got), ("depth", (went[0], 0.0, 0.0, deep.way) if went is not None else None)):
            if m is not None and m[3]:          # the way in all, so that the noise of single steps cancels out
                r[k] = [r[k][0] + m[0], r[k][1] + m[1], r[k][2] + dt]
        if r["for"] < 1.5:
            return laser, got
        last["rolls"] = None
        stand = [k for k in ("laser", "cameras", "depth") if r[k][2] > 1.0 and math.hypot(r[k][0], r[k][1]) < 0.02]
        if stand == ["laser"]:
            rider.fool()
            laser = None
        elif stand == ["cameras"] and r["laser"][2] < 0.5:
            last["blind"] = now + 30.0
            got = got[:3] + (False,) + tuple(got[4:]) if got is not None else None
        else:
            return laser, got
        print("[awareness] the %s say(s) that he stands, but he is told to drive and shakes: not used for a while" % stand[0])
        return laser, got

    def seen():
        got = one_move(eyes_[0].take(), eyes_[1].take() if len(eyes_) > 1 else None) if eyes_ else None         # always, so that they go on from here
        laser = rider.take()
        went = turned_ = None                   # since the last time, whether that is needed or not
        if deep is not None:
            path, was = tuple(deep.path) + (deep.breaks,), last["path"]
            last["path"] = path
            went = (path[0] - was[0], path[1] - was[1]) if was is not None and deep.live() else None
            if went is not None:
                count("depth", (0.0, went[0], went[1], True))
        if felt is not None:
            total, was = (felt.total, felt.breaks) if felt.live() else None, last["felt"]
            last["felt"] = total
            turned_ = total[0] - was[0] if total and was and total[1] == was[1] else None
            count("sensor", (0.0, 0.0, turned_, False) if turned_ is not None else None)
        count("laser", laser)
        count("cameras", got)
        if went is not None:                    # the floor camera on bare concrete sees nothing but himself, and that stands
            tally[:] = 0.985 * tally[0] + (math.hypot(got[0], got[1]) if got and got[3] else 0.0), 0.985 * tally[1] + went[0]
            if tally[1] > 0.2 and tally[0] < 0.35 * tally[1]:
                last["blind"], tally[:] = clock() + 30.0, (0.0, 0.0)
        if got is not None and clock() < last["blind"]:
            got = got[:3] + (False,) + tuple(got[4:])
        if laser is not None and (rider.contradicts(laser, got) or (went is not None or turned_ is not None) and
                                  rider.judge((math.hypot(laser[0], laser[1]) if laser[3] else went[0] if went else 0.0, abs(laser[2])), went, turned_)):
            laser = None
        laser, got = alone(laser, got, went)
        back = (told() or (0,))[0] < 0          # the depth camera's path has no direction
        trust.step(told(), clock(), {"laser": laser[1] if laser is not None and laser[3] else None, "cameras": got[1] if got is not None and got[3] else None,
                                     "depth": (-went[0] if back else went[0]) if went is not None and deep.way else None}, felt.rolls() if felt is not None else None)
        if laser is not None and laser[3] and not trust.sees("laser"):
            laser = tuple(laser[:3]) + (False, (None, laser[4][1])) + tuple(laser[5:])
        if got is not None and got[3] and not trust.sees("cameras"):
            got = tuple(got[:3]) + (False,) + tuple(got[4:])
        last["weak"] = laser is None or not laser[3]
        out = choose(got, laser)
        count("used", out)
        now = clock()
        if now - last["at"] >= 1.0:
            last["at"], w = now, told()
            if any(v[0] > 0.004 or v[1] > 0.01 for v in now_.values()) or w and max(abs(w[0]), abs(w[1])) > 6:
                log.append([round(time.time(), 1), list(w[:3]) if w else None] + [[round(v[0], 3), round(v[1], 3)] for v in (now_[k] for k in names)])
            for v in now_.values():
                v[:] = 0.0, 0.0
        return out

    def choose(got, laser):
        news = [e.newest() for e in eyes_] if got is not None else []
        until = max([n[1] for n in news if n] or [clock()])     # the moment of that picture
        if laser is not None and laser[3]:
            if not (deep is not None and rider.behind()):       # else the others count on, and tell all of it if the scanner turns out to be fooled
                if felt is not None:
                    felt.mark(rider.at)
                if deep is not None:
                    deep.mark(rider.at)
            return laser
        way = deep.take() if deep is not None and deep.live() else None
        if way is not None and way[3] and trust.sees("depth"):
            if laser is None:
                rider.told(deep.at)
            turn = felt.take(deep.at) if felt is not None and laser is None else None
            if laser is not None and felt is not None:
                felt.mark(rider.at)
            turn, sure = (laser[2], laser[4][1]) if laser is not None else (turn, felt.exact()) if turn is not None else (way[2], 0.03)
            return way[:2] + (turn, True, (0.03, sure), "depth")
        if deep is not None and (way is None or way[3]):
            deep.mark(clock())                  # the others tell about this, and it must not count twice
        if laser is None:
            rider.told(until)                   # else it would tell the same once more when it is back
        if felt is None:
            return laser if laser is not None else got
        if laser is not None:
            felt.mark(rider.at)
            return laser if got is None or not got[3] else got[:2] + (laser[2], True, (None, laser[4][1]))
        turn = felt.take(until)
        if turn is None:
            return got
        return (got[:2] + (turn, got[3]) if got is not None else (0.0, 0.0, turn, False)) + ((None, felt.exact()),)

    def waits():
        if rider.live() and (rider.waiting() or not last["weak"]):
            return rider.waiting()
        return deep.waiting() if deep is not None and deep.live() else not rider.live() and any(e.waiting() for e in eyes_)
    seen.sums, seen.log, seen.trust = sums, log, trust
    return seen, waits


def _sits(st):
    return [[round(float(st.mount(b).get(k) or 0.0), 3) for k in ("camera", "tilt", "fov", "ahead", "yaw", "side")] for b in (False, True)]


def _turn_file():
    return os.path.join(simulator.ROOT, "camera_turn.json")


def _turn_known(st):
    """Whether a full turn has already told how his cameras sit, as they are set now, on whatever map: on the TX1 that takes minutes, so not after
    every turn. When a setting changes, by hand or because driving showed that a camera points elsewhere, the next turn is asked again."""
    try:
        with open(_turn_file(), encoding="utf-8") as f:
            got = json.load(f)
        return got["sits"] == _sits(st) and (got["told"] or got["tries"] >= 3)      # some rooms don't tell. Three are enough
    except (OSError, IOError, ValueError, KeyError, TypeError):
        return False


def _turn_told(st, told):
    tries = 1
    try:
        with open(_turn_file(), encoding="utf-8") as f:
            got = json.load(f)
        tries += got["tries"] if got["sits"] == _sits(st) else 0
    except (OSError, IOError, ValueError, KeyError, TypeError):
        pass
    try:
        with open(_turn_file() + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"sits": _sits(st), "told": told, "tries": tries}, f)
        os.replace(_turn_file() + ".tmp", _turn_file())
    except (OSError, IOError) as e:
        print("[awareness] camera_turn.json: %s" % e)


def exact():
    """Whether the cameras were measured by rebuild.py: then nothing rougher changes that."""
    return any(simulator.size(k) for k in ("lean", "bend", "back_lean", "back_bend"))


ANGLES = {"tilt": 15, "fov": 60, "back_tilt": 0, "back_fov": 60, "back_yaw": 0}


def forget_angles():
    """Once: an earlier version saved what it had worked out about the cameras without checking whether that can be true (spots.believable).
    So he begins again from what was assumed at first, and learns it anew from the next full turn."""
    path = os.path.join(os.path.dirname(PATH), "camera_angles_checked")
    if os.path.exists(path):
        return
    was = dict((k, simulator.size(k)) for k in ANGLES)
    if any(abs(was[k] - v) > 1e-6 for k, v in ANGLES.items()):
        if simulator.request({"action": "set", "values": dict(ANGLES)}).get("error"):
            return
        print("[awareness] camera angles forgotten: %s" % was)
        MAP.note = "He forgot what he believed about how his cameras sit, because it may have been wrong. He learns it anew from the next full turn."
    with open(path, "w") as f:
        json.dump(was, f)


def start(grab, wheels, tracks, ask, frame=None, behind=None, back=None, teach=None, detect=None):
    """frame() and behind() -> (number, picture) of the cameras that look ahead and backward, or None. back() -> JPEG of the latter."""
    global MAP, EYES, BACK_EYES, RIDER, DEEP, FLOOR

    def moving():
        w = wheels()
        return bool(MAP.m["watch"] and (MAP.motion.creep is not None or w and max(abs(w[0]), abs(w[1])) > 6))

    EYES = eyes.Eyes(frame, moving) if frame else None
    BACK_EYES = eyes.Eyes(behind, moving, True) if behind else None
    both = [e for e in (EYES, BACK_EYES) if e]
    RIDER = scans.Rider(scans.of_scanner, lambda: lidar.SCANNER.set, wheels or (lambda: None), changed=scanner_sits, gyro=gyro.GYRO)
    DEEP = deep_ride.DeepRider(lambda: depth.DEPTH.newest() if depth.DEPTH is not None and depth.DEPTH.live else None, gyro.GYRO, moving)
    RIDER.apart, DEEP.apart = apart.Apart(), apart.Apart()      # beside all the rest of him they would be far too slow while he rolls
    seen, waits = by_all(RIDER, both, gyro.GYRO, deep=DEEP, told=wheels or (lambda: None))
    MAP = Awareness(grab, wheels, tracks, ask, seen=seen,
                    places=lambda: [(MAP.since(e.places(), e.taken_at), simulator.mount(e.back)) for e in both], back=back,
                    laser=lambda: lidar.SCANNER.dots() if lidar.SCANNER and lidar.SCANNER.set["on"] else [])
    MAP.teach, MAP.detect = teach, detect
    MAP.welder, MAP.glance = weld.Welder(apart.Apart(nice=19)), weld.Glance(apart.Apart(nice=10))
    MAP.solid.apart = MAP.glance.other
    RIDER.along = along.Beside(gyro.GYRO, apart.Apart())
    MAP.walls = RIDER.walls = walls.Walls(MAP, apart.Apart())

    def by_laser():
        got = RIDER.count()
        return got if got is None or RIDER.along.count() is None else got[:2] + (False, got[3])         # the way is known better by along.py. His turn still counts
    MAP.fusion = fusion.Fusion([fusion.Tap("laser", by_laser), fusion.Tap("along", RIDER.along.count), fusion.Tap("depth", DEEP.count), fusion.GyroTap(gyro.GYRO)] + [fusion.Tap("back" if e.back else "cameras", e.count) for e in both],
                               gyro.GYRO.rolls, lambda who: MAP.motion.off["cameras"] if who in ("cameras", "back") else (None, gyro.GYRO.exact()) if who == "gyro" else None)
    if lidar.SCANNER is not None:
        lidar.SCANNER.stands = lambda: (MAP.near.x, MAP.near.y, MAP.near.h)

    def rests(f):
        """Whether he already stood when that picture was taken: a camera may be late."""
        return MAP._clock() - MAP._still_since > max(0.0, time.monotonic() - getattr(f, "at", time.monotonic()))

    def shots():
        """While he moves, the pictures that eyes.py has measured; while he stands, simply the newest."""
        whole = MAP.fusion if MAP.m["watch"] else None
        rider = RIDER if RIDER.live() or not DEEP.live() else DEEP
        out, follows = [], rider.live() or whole is not None
        for e in both:
            got = e.newest() if follows else None
            rel = (whole.rel(got[1]) if whole is not None else rider.rel(got[1])) if got else None
            got = (got[0], rel, got[2]) if rel else e.shot() if not follows else None
            new = e.newest() if got and not rel else None
            turn = gyro.GYRO.rel(new[1]) if new else None
            if turn is not None:                # his place now counts by the motion sensor, also after the last picture came
                got = got[0], got[1][:2] + (turn,), got[2]
            if got is None and MAP._clock() - MAP._still_since > 1.0:
                f = e.frame()
                got = (f[1], (0.0, 0.0, 0.0), e.m.stuck) if f and e.m and rests(f) else None
            if got:
                out.append(got + (e.back,))
        got = MAP.up() if MAP.up else None
        if got:
            still = MAP._clock() - MAP._still_since > 1.0 + max(0.0, time.monotonic() - got[1])      # already when it was taken
            rel = (0.0, 0.0, 0.0) if still else whole.rel(got[1]) if whole is not None else rider.rel(got[1]) if follows else None       # while he moves only if it is known where that was
            if rel:
                out.insert(1 if out and not out[0][3] else 0, (got[0], rel, None, False, got[2]))
        return out
    MAP.shots = shots
    def above():
        got = MAP.up() if MAP.up else None
        return [(got[0], None, False, got[2])] if got and time.monotonic() - got[1] < 0.5 else []
    MAP.raw = lambda: above() + [(f[1], e.m.stuck if e.m else None, e.back, None) for e, f in [(e, e.frame()) for e in both]
                       if f and f[1] is not None and (MAP._clock() - MAP._still_since > 1.0 or not e.stale(f[0]))]
    MAP.front = lambda: next((f for f in (e.frame() for e in both) if f and f[1] is not None), None)
    forget_angles()
    MAP.waits, MAP.rider, MAP.felt = waits, RIDER, gyro.GYRO
    MAP.taps = lambda: [fusion.Tap("laser", RIDER.count), fusion.Tap("along", RIDER.along.count), fusion.Tap("depth", DEEP.count)] + [fusion.Tap("back" if e.back else "cameras", e.count) for e in both]
    MAP.looks = lambda: [("back camera" if e.back else "front camera", e.frame, simulator.mount(e.back)) for e in both]
    if frame:
        FLOOR = MAP.floor_cam = floor_cam.FloorCam(frame, MAP.floor_seen, lambda: MAP.moves is not None or moving(), lambda: EYES.m.stuck if EYES.m else None)
        if FLOOR.judge is not None:
            FLOOR.judge.apart = apart.Apart()
        FLOOR.start()
    for e in both:
        e.start()
    lidar.start()
    RIDER.along.start()
    RIDER.walls.start()
    RIDER.start()
    DEEP.start()
    MAP.start()
    return MAP


def lidar_heights(points):
    """How high above the floor the scanner measured each of these places (right, forward)."""
    s = lidar.SCANNER.set if lidar.SCANNER is not None else lidar.DEFAULTS
    (rx, ry, rz), (_, fy, fz) = lidar.axes(s)
    out = []
    for r, f in points:
        u = (r - s["right"]) / rx
        out.append(s["height"] + u * rz + (f - s["ahead"] - u * ry) / fy * fz)
    return out


def scanner_sits(new, text):
    """The laser scanner sits otherwise on him than was said, as his moves have shown."""
    if lidar.SCANNER is not None:
        lidar.SCANNER.change(new)
    if MAP is not None:
        if MAP.stitch is not None:
            MAP.stitch.forget_scans()
        MAP.near.clear()                        # what it hit until now may have been the floor
        MAP.votes.clear()
        MAP.note = text


def stop():
    if MAP is not None:
        MAP.stop()
    for e in (EYES, BACK_EYES):
        if e is not None:
            e.stop()
    if FLOOR is not None:
        FLOOR.stop()
    if RIDER is not None:
        RIDER.stop()
        if RIDER.along is not None:
            RIDER.along.stop()
        if RIDER.walls is not None:
            RIDER.walls.stop()
    if DEEP is not None:
        DEEP.stop()
    lidar.stop()


def camera_moved(which):
    """A camera that the map is made with sits elsewhere, or its place was measured. "front" or "back"."""
    for e in (EYES, BACK_EYES):
        if e is not None and e.back == (which == "back"):
            e.level.clear()
            e.measure_level = True          # driving shows how far down it points
    if which == "lidar":
        if MAP is not None and MAP.stitch is not None:
            MAP.stitch.forget_scans()
        return
    if MAP is not None:
        MAP.better = None
        MAP.near.clear()


def request(data=None):
    """What the page asks for. Returns the state."""
    if MAP is None:
        return {"ok": False, "error": "His map is not running."}
    data = data if isinstance(data, dict) else {}
    error = None
    if data.get("action") in ("look", "restitch", "names", "rebuild"):
        MAP._map_task_note = MAP.note          # from here on, what his map note says is this task's, see map_msgs.py
    if data.get("action") == "look":
        res = MAP.look(data.get("provider"))
        error = res.get("error")
    elif data.get("action") == "restitch":
        if data.get("do") != "back":
            error = MAP.restitch(data.get("provider"))
        elif MAP.asking or MAP._restitched or MAP.building:
            error = "He is at it already."
        else:
            MAP._restitched = "back", MAP.m["map"]
    elif data.get("action") == "names":
        error = MAP.name_all(data.get("provider"), data.get("do") == "stop")
    elif data.get("action") == "rebuild":
        error = MAP.rebuild(data.get("do") == "stop")
    elif data.get("action") == "laser":
        error = lidar.SCANNER.change(data) if lidar.SCANNER else "The laser scanner is not running."
    elif data.get("action") == "map":
        error = MAP.map_action(data)
    elif data.get("action"):
        error = MAP.correct(data)
    if error and data.get("action") in ("look", "restitch", "names", "rebuild"):
        map_msgs.refused(error)
    out = MAP.state()
    if lidar.SCANNER:
        out["laser"] = dict(lidar.SCANNER.state(), cubes=MAP.votes.version, **(RIDER.state() if RIDER is not None else {}))
    out["gyro"] = gyro.GYRO.state()
    if error:
        out.update(ok=False, error=error)
    return out
