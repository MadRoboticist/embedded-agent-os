#!/usr/bin/env python3
"""Going to a place on his map, for real.

A person taps a spot on the map (or "Go there" at a thing): plan() finds the way with planner.py and the page shows it. go()
drives it. Ten times a second he compares where he is, by the map, with where the way leads, and steers. What he believes
to be in the way is what was measured anywhere on his map (solid.py) and close to him (near.py), the laser scanner, and the named things on
his map as far as no measurement speaks against them.

He is careful in these ways:
  - he goes only as fast as he can stop within the room that he knows to be ahead, and slowly where he hasn't seen the floor
  - when something is in the way he stops, looks for another way, and gives up after a few
  - ten times a second he looks whether any part of him, also his tail in a turn, would come too close to something with the next bit of his way
  - when neither cameras nor laser can tell how he moves he stops after BLIND_M: the wheels alone are not good enough
  - steering waits for nobody. Looking at what is around him goes on beside it (_look, Watch), and each step uses the newest of it. When that gets too
    old he stops. What all of his map says takes a busy TX1 much longer, and he doesn't wait for that either (_map_too): the last of it counts
  - what stands in his way counts only when something has measured it. Whoever sends him has looked at the floor right in front of him:
    he doesn't turn aside or back up first to look at it himself
  - he keeps to a speed, not to a stick: pid.py pushes more on a rough floor, and less where he gets too fast
  - his brake closes whenever he stands, and opens only while the stick is held without a gap (BRAKE.md). So he begins low (FIRST) and winds up
    slowly without a gap, so that he starts to roll slower than he is meant to and gets faster from there: his eyes are late, and overshooting is
    worse than being slow. The stick doesn't go to rest between a turn and going on. If TRIES_S of that don't move him, he stops
  - what stands on the floor right ahead counts by each new picture of his floor camera (floor_cam.py), whatever his map says and whether or not
    anything can tell how he moves. Without such pictures he doesn't go forward
  - whatever makes him let go of the stick closes his brake. So he pushes again only when nothing has spoken against it for CALM_S, and when BREAKS of his
    pushes were cut short he stops and says why: else he would stand there and click his brake
  - a command lives for a moment only (robot_service.steer), so if this program hangs he stands still
Every way of stopping or taking over that ends a plan ends this too. A camera can't see everything: a plain wall, glass
or somebody who steps in front of him from the side may not be noticed. Test: test_drive_to.py
"""
import collections
import json
import math
import os
import sys
import threading
import time
import traceback

import awareness
import creep
import drive_recorder
import lidar
import motion_priority
import near
import pid
import planner
import robot_service
import sensor_topics
import simulator
import smooth
import solid
import stitch

STEP_S = 0.1
STOP_S = 0.6                # how long he goes on after a command to stop, with what it takes to notice
ROOM_M = 0.15               # kept free ahead of him
SLOW = 0.3                  # metres a second where he doesn't know the floor
BLIND_M = 0.8               # so far he goes at most when nothing sees him move
OPENS_S = 3.0               # what he goes before that doesn't count: his brake opens
FIRST = 0.3                 # of the stick at speed setting 0, to begin with
GOES = 0.5                  # and so much of it on his way, unless the people who drive him use another
PACES = 0.4, 0.6            # but no less and no more than that
TURNS = 0.45                # at least so much to turn: close to the least that moves him his brake takes very long
ASIDE = 0.25                # he steers no more than that until he rolls
MOST = 0.75                 # the most he gets where the floor holds him up while he rolls
STUCK_S = 5.0
TRIES_S = 20.0              # he gives up when he hasn't moved for so long
POWER = 1                   # the highest speed setting he uses to get going where the stick at setting 0 doesn't move him
WIDE_M = 0.5                # and only with so much room ahead
LIFE_S = 1.5                # so long a command lasts if no other one follows
LOOK_S, OLD_S = 0.3, 3.0    # he looks around so often at best; older than that he doesn't drive by it
NEAR_M = 4.0                # what his map says farther away doesn't matter for his next metres
CHART_S = 1.0               # after that he asks his map again what stands where
PLACE_S = 2.0               # and by his place no older than that
SHUT_S = 2.0                # nor by an older picture of the floor ahead
CALM_S = 1.5                # after something that held him was last there he waits so long before he pushes again
LATE_S = 0.5                # or so long, if only his computer was busy
BREAKS, LONG_S = 3, 4.0     # so many pushes in a row cut short, each before it lasted so long: then he gives up
HELD_S = 12.0               # and when he couldn't push for so long
WAITS_S = 6.0               # until he rolls both may be so old: he is still where he was, and a pause would close his brake again
GONE_S = 8.0                # and after so long without it he gives up
ROLLS_M, ROLLS_S = 0.04, 1.2        # seen to go so far in that time, he rolls
TOUCH_M = 0.03              # closer than this to anything he doesn't go
SWING = 0.12                # radians that he turns on at least after a command to stop
WAYS = 4                    # so many without getting anywhere
SPARE_M = 0.08
CLOSE_M = 3.2               # so near a spot he needs no map for it: about 10 feet
BESIDE_M = 0.06             # so far apart, seen from him, two places are in the same direction
PEOPLE = "xbox", "joy", "web"             # who drives him in the recorded drives, see robot_service.human_control()
OTHERS = [lambda: []]       # the other robots on this map: [(name, x, y)], see robolink.py


def hand_push(folder=None, most=30, answers=None):
    """How far people push the stick to drive him straight on, as a part of the stick at speed setting 0: the middle one of the steady pushes in the
    newest recorded drives. None if there are too few.
    answers: gets what the wheelbase said meanwhile, {(when, answer): how often}: one of its bytes may tell when his brake opens."""
    folder, found = folder or drive_recorder.SESSIONS, []
    answers = {} if answers is None else answers
    try:
        names = sorted(os.listdir(folder))[-most:]
    except OSError:
        return None
    for name in names:
        run, since = [], None
        try:
            with open(os.path.join(folder, name, "log.jsonl")) as f:
                for line in f:
                    row = json.loads(line)
                    x, y = float(row.get("x") or 0), float(row.get("y") or 0)
                    since = None if abs(x) + abs(y) < 6 else float(row["t"]) if since is None else since
                    key = "at rest" if since is None else "in the first 2 s of a push" if float(row["t"]) - since < 2.0 else "later", row.get("reply")
                    answers[key] = answers.get(key, 0) + 1
                    if row.get("by") in PEOPLE and x >= 20 and abs(y) < 0.3 * x:
                        run.append((float(row["t"]), x / 100.0 * simulator.pace(row.get("dial")) / simulator.pace(0)))
                        continue
                    if run and run[-1][0] - run[0][0] >= 2.0:
                        found.append(sorted(v for _, v in run)[len(run) // 2])
                    run = []
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
        time.sleep(0.02)                # nobody waits for it
    return sorted(found)[len(found) // 2] if len(found) >= 5 else None


class Watch(object):
    """Whether he is seen to roll, by each sensor on its own, for the last ROLLS_S. Not by the shaking of his wheels: he shakes at a stop, too, when they
    turn a little to and fro. taps: [fusion.Tap] of its own."""

    def __init__(self, taps, clock=time.monotonic):
        self.taps, self._clock, self.sign, self.seen, self._quit = taps, clock, 1, {}, threading.Event()
        self._rows = dict((t.name, collections.deque()) for t in taps)

    def look(self):
        now, out = self._clock(), {}
        for t in self.taps:
            rows, got = self._rows[t.name], t.new()
            if got is not None:
                if got[1] is None or not got[5]:
                    rows.clear()                # interrupted, or it doesn't know how far
                if got[5]:
                    rows.append((now, t.way))
            while len(rows) > 1 and now - rows[1][0] >= ROLLS_S:
                rows.popleft()
            if len(rows) > 1 and now - rows[-1][0] < ROLLS_S:
                out[t.name] = rows[-1][1] - rows[0][1], rows[-1][0] - rows[0][0]
        self.seen = out

    def rolls(self):
        """True, False, or None if nothing tells."""
        seen = list(self.seen.values())
        if any(way * self.sign >= ROLLS_M for way, _ in seen):
            return True
        return False if any(s > 0.5 * ROLLS_S for _, s in seen) else None

    def words(self):
        return ", ".join("%s %d cm" % (k, round(100 * v[0])) for k, v in sorted(self.seen.items())) or "nothing tells"

    def run(self):
        while not self._quit.wait(0.15):
            try:
                self.look()
            except Exception as e:
                print("[drive_to] watch: %r" % e)
                self.seen = {}

    def stop(self):
        self._quit.set()


def sharper(spots, well):
    """What stands close to him, without what the pictures only show a second time and worse. spots: see Near.spots(), well: [(right, forward)] that
    were measured well. From two pictures the direction is right, but the distance may be off by an eighth: such a spot beside a well measured
    place, or on the same line of sight a little behind or before it, is that place. A door would be closed by its own frame otherwise."""
    np = stitch.np
    rough, some = [p for p in spots if not p[3]], [p[:3] for p in spots if p[3]]
    well = np.array(list(well) + [p[:2] for p in some], float).reshape(-1, 2)
    if not rough or not len(well):
        return some + [p[:3] for p in rough]
    p = np.array([p[:2] for p in rough], float)
    far = np.maximum(np.hypot(p[:, 0], p[:, 1]), 0.1)
    d = p[:, None] - well[None]
    along = np.abs(d[..., 0] * (p[:, 0] / far)[:, None] + d[..., 1] * (p[:, 1] / far)[:, None])
    across = np.abs(d[..., 0] * (p[:, 1] / far)[:, None] - d[..., 1] * (p[:, 0] / far)[:, None])
    same = (np.hypot(along, across) < near.SAME_M) | (across < BESIDE_M) & (along < 0.1 + 0.125 * far[:, None])
    return some + [q[:3] for q, s in zip(rough, same.any(1)) if not s]


class DriveTo(object):
    def __init__(self, service, world, clock=time.monotonic):
        self.service, self.world, self._clock = service, world, clock       # () -> RobotService, () -> Awareness
        self._lock = sensor_topics.TimedLock(threading.RLock(), "drive_to._lock")
        self.goal, self.way, self.name, self.note, self.state = None, None, "", "", ""         # state: "" | "ready" | "going"
        self.free = False           # whether goal and way are places by his own count of his moves, not on his map, see _free()
        self._thread, self._token = None, None
        self._well = []                         # what was measured well on his map, near him: [(x, y)]
        self.rate, self._map = 0.0, []          # how often a second he steered on the last drive; what his map has near him
        self.goes, self.gave = GOES, (0.0, 0.0, 0)          # the push that he goes on with, 1 = the whole stick at speed setting 0; stick, turn and setting now
        self._seen = None                       # what the last look around found, see _look()
        self.topics = sensor_topics.TopicBus(clock=clock, names=("look",))
        self._chart, self._chart_at = [], 0.0   # what his map says that stands somewhere, see _charted()
        self.outcome = ""           # of the last drive: "done", "failed": he found no way, "stopped": by somebody
        self._planning = threading.Lock()   # one look for a way at a time, see plan()
        self.job = None             # the planner.Job of the look for a way from the page that is going on, see later()
        self._cancel_early = False  # cancelled before that look began looking
        self._look_no = 0              # which look for a way is the newest: an older one that ends later is thrown away
        self.failed = False         # the last look for a way, asked from the page, found none: the page shows why on the map

    # ------------------------------------------------------------- without his map

    def _here(self):
        """Where he is, in what goal and way are told in. Read live under the lock, as before the pose snapshot: a snapshot is only
        as new as the last _tell_now(), and a pose put right in between would be missed."""
        w = self.world()
        with w._lock:
            return tuple(w.odo) if self.free else w._pose()

    def _free(self, goal, way=None):
        """From here on without his map: for a spot close to him, when he doesn't know where on the map he is, which is so after each start until he
        recognizes something. What he and the person who taps see is where the spot is from him. So it is kept by his own count of his moves, which
        no photo changes, and he goes by what the laser scanner and the cameras see around him."""
        w = self.world()
        with w._lock:
            pose, odo = w._pose(), tuple(w.odo)

        def there(p):
            return stitch.add(odo, stitch.sub(pose, (p[0], p[1], 0.0)))[:2] + tuple(p[2:])
        with self._lock:
            self.goal = dict(zip(("x", "y"), there((goal["x"], goal["y"]))))
            self.way, self.free = dict(way, points=[there(p) for p in way["points"]], face=None) if way else None, True

    def _close_by(self, goal):
        x, y, _ = self._here()
        return goal is not None and goal.get("id") is None and math.hypot(goal["x"] - x, goal["y"] - y) <= CLOSE_M

    # ------------------------------------------------------------- the way

    def _obstacles(self, wait=True):
        """Everything that may stand somewhere: the map, what was measured close to him, and the laser.
        wait: for the newest of his map. On the way the last will do."""
        if not self.free and (wait or not self._chart_at):
            self._charted()
        return self._now_with(self._chart, self._close_now())

    def _close_now(self):
        """What his cameras and the laser scanner have close to him, all of one moment: that is had at once, but not while
        a step is half done: then one camera may have cleared what another one is about to see there again.
        Read live under whole(), not from the "around" snapshot: the laser is asked at this moment (it may have changed since the
        last tick, or be another laser), and what is close to him may have been cleared or added outside tick(). A snapshot can't
        promise the collision and footprint checks the obstacles they would have seen before."""
        w = self.world()
        with w._telling:
            spots = w.near.spots()
            beam = [p for p in w.near.things(w.laser()) if p[2] is None]
            with w._lock:
                here = tuple(w.odo) if self.free else w._pose()
                odo = tuple(w.odo)
        return spots, beam, here, odo

    def _now_with(self, chart, now, reach=None):
        """(things for planner.py, pose): what is close to him, and what his map says (chart). reach: only so far from him."""
        w, (close, beam, pose, _) = self.world(), now
        if self.free:
            self._well = []
            return [t for t in self._seen_now(self._sharper(close, beam, pose), beam, pose) if t["by"] != "cameras" or not self._is_him(t, pose)], pose
        out = [t for t in chart if reach is None or math.hypot(t["x"] - pose[0], t["y"] - pose[1]) - math.hypot(t["w"], t["l"]) / 2 < reach]
        with w._lock:
            people = [t for t in w.m["things"] if t["name"] in awareness.MOVERS and t["sure"] >= 0.3]
        self._well = [(t["x"], t["y"]) for t in out if t.get("well") and abs(t["x"] - pose[0]) < near.REACH_M + 1 and abs(t["y"] - pose[1]) < near.REACH_M + 1]
        close = self._sharper(close, beam, pose)
        out += [{"name": "a " + t["name"], "x": t["x"], "y": t["y"], "w": 0.7, "l": 0.7, "h": 1.7, "turn": 0.0} for t in people]
        out += [{"name": n, "x": x, "y": y, "w": 1.0, "l": 1.0, "h": 1.2, "turn": 0.0} for n, x, y in OTHERS[0]()]
        out += self._seen_now(close, beam, pose)
        return [t for t in out if not (t.get("by") in ("map", "cameras") and self._is_him(t, pose))], pose

    def _charted(self):
        """What his map says that stands somewhere, as things for planner.py. That can take a busy TX1 long, so on the way it is worked out beside
        everything else, see _look(), and until then the last one counts."""
        w = self.world()
        things, _ = w.for_simulator(hand=False)
        things = [t for t in things if t.get("z", 0) < simulator.size("height") + 0.1]
        # First what was measured. Of what somebody or a picture told, only where nothing measured speaks against it, but all that a person placed
        # "by": who says so. What his map remembers counts only if the map is about this place, see around.py
        out = [dict(t, by="map") for t in w.solid_things()]
        for t in things:
            out += [t] if "place" in t.get("told", ()) else []
        for some in w.solid.rest([t for t in things if "place" not in t.get("told", ())]):
            out += some
        self._chart, self._chart_at = out, self._clock()

    @staticmethod
    def _seen_now(close, beam, pose):
        """As things for planner.py: what the cameras measured close to him, and what the laser scanner hits."""
        c, s, out = math.cos(pose[2]), math.sin(pose[2]), []
        for r, f, q in close:
            out.append({"name": "something", "x": pose[0] + r * c + f * s, "y": pose[1] - r * s + f * c, "w": 2 * q, "l": 2 * q, "h": 1.0, "turn": 0.0, "dot": True, "by": "cameras"})
        # A spot or two for many points of the laser, in squares that lie on the map and not on him, or they would jump to and fro while he turns
        for x, y, r in solid.spots([(pose[0] + r * c + f * s, pose[1] - r * s + f * c) for r, f, _ in beam]).tolist():
            out.append({"name": "something", "x": x, "y": y, "w": 2 * r, "l": 2 * r, "h": 1.0, "turn": 0.0, "dot": True, "by": "laser"})
        return out

    @staticmethod
    def _is_him(t, pose):
        """Whether a small measured spot lies within his own outline: nothing else can stand there."""
        front, back, side = simulator.shape()
        r, f = stitch.sub(pose, (t["x"], t["y"], 0.0))[:2]
        half = max(t["w"], t["l"]) / 2
        return half < 0.15 and abs(r) < side + half and -back - half < f < front + half

    def _find(self, goal, wait=True, job=None, budget=None):
        """job: a planner.Job, for a look from the page that goes on beside everything else. budget: seconds for both tries together, else
        the usual 1.5 s with room to spare and then 10 s."""
        things, pose = self._obstacles(wait)
        target = None
        if goal.get("id") is not None:
            w = self.world()
            with w._lock:
                t = next((t for t in w.m["things"] if t["id"] == goal["id"]), None)
                if t is None:
                    return {"why": "That thing is gone from my map."}
                target = dict((k, t[k]) for k in ("x", "y", "w", "l", "turn"))
        place = None if target else (goal["x"], goal["y"])
        # With some room to spare, or the next look would find him too close to what he passes. Without where there is none, like in a door
        if budget is None:
            roomy = planner.route([v + SPARE_M for v in simulator.shape()], things, pose, target, place, 1.5, job)
            return roomy if "why" not in roomy else planner.route(simulator.shape(), things, pose, target, place, planner.MAX_S, job)
        # A longer look: with room to spare for up to a third of it, then without for the rest of the budget
        began = time.time()
        roomy = planner.route([v + SPARE_M for v in simulator.shape()], things, pose, target, place, max(1.5, budget / 3.0), job)
        if "why" not in roomy or roomy.get("cancelled"):
            return roomy
        left = budget - (time.time() - began)
        if left < 1.0:
            return roomy
        return planner.route(simulator.shape(), things, pose, target, place, left, job)

    def _why_not(self, goal=None):
        """Why he can't drive there, or None. goal: where to, else the one that he has."""
        w, svc = self.world(), self.service()
        if w is None or svc is None:
            return "The robot base is turned off."
        if self.free or self._lost_why() and self._close_by(goal):
            return None
        why = self._lost_why()
        return why and why + " A spot within 10 feet of him works without that."

    def _lost_why(self):
        """Why he can't drive by his map, or None."""
        w = self.world()
        if w.placed() and not w.trusted():
            return "What he sees here doesn't look like his map yet. Drive him around by hand first, until he recognizes something."
        if not w.placed():
            return "I don't know where I am on this map yet."
        if w.m["pose"]["err"] > 1.0:
            return "I'm not sure enough where I am on the map. Drag my name to where I stand, or drive me past something I know."
        return None

    def plan(self, x=None, y=None, thing=None, look=None):
        """Look for a way and show it. Nothing moves yet. look: which look of the page this is, see later().
        Looking can take many seconds on the TX1. It is done without his lock, so that the page can still ask how he is and show the way."""
        with self._lock:
            if look is not None and look != self._look_no:
                return {"ok": False, "error": "Stopped."}      # stopped, or another spot tapped, before this look began
            if self.state == "going":
                self.stop()
            goal, name, self.free = {"id": thing} if thing is not None else {"x": x, "y": y}, "the spot you tapped", False
            why = self._why_not(goal)
            if not why and self._lost_why():
                self._free(goal)
                goal = self.goal
            free = self.free
            if thing is not None and self.world() is not None:
                name = next(("the " + t["name"] for t in self.world().m["things"] if t["id"] == thing), name)
        if why:
            got = {"why": why}
        job = None
        if not why:
            try:
                if look is None:
                    motion_priority.note_motion()       # asked by voice: he is about to be told to go
                with self._planning:
                    self.free = free
                    if look is None:
                        got = self._find(goal)
                    else:
                        # From the page, beside everything else: longer, at a lower priority, and it can be cancelled. It is no motion, so
                        # training and the other background work are not held back while it looks.
                        job = planner.Job(beside=True)
                        with self._lock:
                            self.job = job
                            if self._cancel_early or look != self._look_no:
                                job.stop()
                        planner.lower_priority(10)
                        try:
                            got = self._find(goal, job=job, budget=planner.long_budget())
                        finally:
                            pass                    # the thread ends with this look, so it keeps its lower priority
            except Exception as e:      # he always says why there is no way, also when looking went wrong
                traceback.print_exc()
                got = {"why": "Something went wrong while I looked for a way (%s)." % (e.__class__.__name__,)}
        with self._lock:
            if job is not None and self.job is job:
                self.job = None
            if look is not None and look != self._look_no:
                return {"ok": False, "error": "Stopped."}
            if job is not None and got.get("cancelled"):
                self.state, self.way, self.goal, self.note, self.free, self.failed = "", None, None, "Stopped looking for a way.", False, False
                self._log("stopped looking for a way to %s" % name, "")
                return {"ok": False, "error": "Stopped looking for a way."}
            if "why" in got:
                self.state, self.way, self.goal, self.note, self.free = "", None, None, got["why"], False
                self.failed = look is not None
                self._log("no way to %s" % name, got["why"])
                return {"ok": False, "error": got["why"]}
            self.goal, self.way, self.name, self.state, self.free, self.failed = goal, got, name, "ready", free, False
            self.note = "This is the way to %s. Press Go and he drives it%s." % (name, ", by what he sees around him, without his map" if self.free else "")
            return {"ok": True}

    def later(self, x=None, y=None, thing=None):
        """As plan(), for the page: looking goes on beside everything else, and the page asks how it went (show()). Returns what is wrong, if known already."""
        with self._lock:
            self._look_no += 1
            look = self._look_no
            if self.state == "going":
                return "He is on his way. Press Stop first."
            if self.job is not None:
                self.job.stop()            # another spot tapped: the look before stops soon, and this one begins
            name = "the spot you tapped" if thing is None else next(("the " + t["name"] for t in self.world().m["things"] if t["id"] == thing), "it") if self.world() is not None else "it"
            self.state, self.way, self.goal, self.free, self.failed = "looking", None, None, False, False
            self.note = "Looking for a way to %s..." % name
            self._cancel_early = False
        t = threading.Thread(target=self._later, args=(look, x, y, thing), name="look-for-way")
        t.daemon = True
        t.start()
        return None

    def _later(self, look, x, y, thing):
        try:
            self.plan(x, y, thing, look)
        except Exception as e:
            traceback.print_exc()
            with self._lock:
                if look == self._look_no:
                    self.state, self.way, self.goal, self.free, self.failed = "", None, None, False, True
                    self.note = "Something went wrong while I looked for a way (%s)." % (e.__class__.__name__,)

    def go(self):
        with self._lock:
            if self.state != "ready":
                return {"ok": False, "error": "Tap a spot on the floor first."}
            why = self._why_not()
            svc = self.service()
            why = why or svc.why_blocked()
            if why is None:
                res = svc.begin_way("Driving to %s" % self.name)
                why = None if res["ok"] else res["error"]
            if why:
                self.note = why
                self._log("not started", why)
                return {"ok": False, "error": why}
            self.outcome = ""
            self._log("starts to %s" % self.name, "")
            self._token, self.state, self.note = res["token"], "going", "On his way to %s." % self.name
            self._thread = threading.Thread(target=self._run, args=(self._token,), name="drive-to")
            self._thread.daemon = True
            self._thread.start()
            return {"ok": True}

    def _log(self, what, why):
        """So that his log tells later what he was asked to do, why he didn't, and what he had to go by."""
        w = self.world()
        if w is None:
            return print("[drive_to] %s: %s" % (what, why))
        x, y, _ = self._here()
        far = "%.1f m away, " % math.hypot(self.goal["x"] - x, self.goal["y"] - y) if self.goal and self.goal.get("id") is None else ""
        turn = lidar.SCANNER.newest() if lidar.SCANNER is not None else None
        print("[drive_to] %s: %s | %s%s, place known within %.2f m, %d photos on the map, laser: %d points, %d of them things" % (
            what, why or "-", far, "without the map" if self.free else "by the map", w.m["pose"]["err"], len(w.stitch.views) if w.stitch is not None else 0,
            len(turn[2]) if turn else 0, len(w.laser())))

    def stop(self, note="Stopped."):
        with self._lock:
            if self.state == "looking":
                self._look_no += 1         # a look for a way that is still going ends in nothing
                if self.job is not None:
                    self.job.stop()        # and it stops looking soon, see planner.Job
                else:
                    self._cancel_early = True
                note = "Stopped looking for a way." if note == "Stopped." else note
            self.failed = False
            token, self._token = self._token, None
            if token:
                self._log("ended", note)
                self.outcome = "done" if note.startswith("Done") else "failed" if note.startswith(("He stopped", "Something went")) else "stopped"
            if self.state:
                self.state, self.way, self.goal, self.note = "", None, None, note
            self.free = False
        svc = self.service()
        if token and svc is not None:
            svc.end_way(token)

    def show(self):
        with self._lock:
            way, w = self.way, self.world()
            points = []
            if way and w is not None:
                with w._lock:
                    pose, here = w._pose(), self._here()
                points = [pose] + [stitch.add(pose, stitch.sub(here, (p[0], p[1], 0.0))) if self.free else p for p in way["points"]]
                points = [[round(float(p[0]), 3), round(float(p[1]), 3)] for p in points]
            out = {"state": self.state, "note": self.note, "way": points, "name": self.name, "rate": round(self.rate, 1), "failed": self.failed}
            job = self.job
            if self.state == "looking":
                p = job.show() if job is not None else {"fraction": 0.0, "percent": 0, "places": 0, "seconds": 0.0, "phase": "starting"}
                p["budget_s"] = planner.long_budget()
                p["cancelling"] = bool(job is not None and job.cancel.is_set())
                out["plan"] = p
            return out

    def cancel_plan(self):
        """Stop looking for a way, from the page. Returns whether there was a look to stop."""
        with self._lock:
            if self.state != "looking":
                return False
        self.stop()
        return True

    # ------------------------------------------------------------- driving

    def _room(self, back, some=None):
        """(how far he can go straight on before something stands there, how far the floor there is known to be free)"""
        return self._stands(back, self._around() if some is None else some), self._floor(back)

    @staticmethod
    def _stands(back, some):
        front, behind, half = simulator.shape()
        sign, end = (-1, behind) if back else (1, front)
        stands = [f * sign - end for r, f, q in some if abs(r) < half + max(0.08, 0.05 + q) and f * sign > end - 0.1]
        # float: the laser's places are numpy's, and with those Python can't take one yes or no from another, as _drive() does to tell his direction
        return max(0.0, float(min(stands)) - near.CELL / 2) if stands else 99.0

    def _floor(self, back):
        w = self.world()
        half, front, behind = w.near._box()
        sign, end, free = (-1, behind, 0.0) if back else (1, front, 0.0)
        with w._lock:
            while free < near.REACH_M:
                f = sign * (end + free + near.CELL / 2)
                cells = [w.near._cell(*w.near._at(r, f)) for r in (-half * 0.7, 0.0, half * 0.7)]
                if sum(c in w.near.free for c in cells) < 2:
                    break
                free += near.CELL
        return free

    def _around(self, now=None):
        """What stands close to him now, for one look: [(right, forward, half its size)]. now: what _close_now() says."""
        close, beam, pose, _ = now or self._close_now()
        return self._sharper(close, beam, pose) + [(r, f, 0.0) for r, f, _ in beam]

    def _sharper(self, close, beam, pose):
        known = stitch.where(stitch.sub(pose, (0.0, 0.0, 0.0)), stitch.np.array(self._well, float).reshape(-1, 2)).tolist()
        return sharper(close, known + [p[:2] for p in beam])

    def _close_call(self, ahead, turning, pose, some=None):
        """What he would come too close to if he went on so for as long as he needs to stop: (right, forward), or None. ahead, turning: metres and
        radians a second. What he is close to already stops him only from getting closer."""
        np, (front, back, half) = stitch.np, simulator.shape()
        some = np.array(self._around() if some is None else some, float).reshape(-1, 3)
        if len(self._map):
            q = np.array(self._map, float)
            some = np.concatenate([some, np.column_stack([stitch.where(stitch.sub(pose, (0.0, 0.0, 0.0)), q[:, :2]), q[:, 2]])])
        way, spin = ahead * STOP_S, turning * STOP_S
        some = some[np.hypot(some[:, 0], some[:, 1]) < math.hypot(max(front, back), half) + 0.4 + abs(way)]
        if not len(some):
            return None
        if turning:
            spin = math.copysign(max(SWING, abs(spin)), spin)

        def gap(p):
            """From his outline, less than 0: so far inside of it."""
            a, b = np.abs(p[:, 0]) - half, np.maximum(p[:, 1] - front, -back - p[:, 1])
            return np.where((a > 0) | (b > 0), np.hypot(np.maximum(a, 0), np.maximum(b, 0)), np.maximum(a, b)) - some[:, 2]
        now, bad = gap(some), np.zeros(len(some), bool)
        for k in (0.25, 0.5, 0.75, 1.0):
            step = way * k * math.sin(spin * k / 2), way * k * math.cos(spin * k / 2), spin * k
            then = gap(stitch.where(stitch.sub(step, (0.0, 0.0, 0.0)), some[:, :2]))
            bad |= (then < TOUCH_M) & (then < now - 0.01)
        if not bad.any():
            return None
        i = np.nonzero(bad)[0][now[bad].argmin()]
        return float(some[i, 0]), float(some[i, 1])

    def learn(self):
        """The push of the people who drive him, from the recorded drives. Takes a while, so it goes on beside everything else."""
        answers = {}
        got = hand_push(answers=answers)
        if answers:
            print("[drive_to] what the wheelbase answered while people drove him: %s" % "; ".join(
                "%s %s %dx" % (when, said, n) for (when, said), n in sorted(answers.items(), key=lambda a: -a[1])[:15]))
        if got is not None:
            self.goes = max(PACES[0], min(PACES[1], got))
            print("[drive_to] people push the stick to %d%% to drive him straight on, so he goes with %d%%" % (round(100 * got), round(100 * self.goes)))

    def _run(self, token):
        note, w, watch, over = "Stopped.", self.world(), None, threading.Event()
        score = smooth.Score()
        try:
            watch = Watch(w.taps() if w.taps is not None else [], self._clock)
            w.moves = lambda: watch.rolls() is True
            self._seen = None
            self.topics.topic("look").clear()
            for f, name in ((watch.run, "drive-watch"), (lambda: self._look(token, over), "drive-look"), (lambda: self._map_too(over), "drive-map")):
                threading.Thread(target=f, name=name, daemon=True).start()
            note = self._drive(token, watch, score)
        except Exception as e:
            print("[drive_to] %r" % e)
            note = "Something went wrong, so he stopped: %s" % str(e)[:100]
        finally:
            over.set()
            w.moves = None
            if watch is not None:
                watch.stop()
            with self._lock:
                mine = self._token == token
            if mine:
                print("[drive_to] he steered %.1f times a second" % self.rate)
                words = score.words()
                if words:
                    print("[drive_to] " + words)
                self.stop(note)

    def _look(self, token, over):
        """Beside the driving, again and again: what stands around him, and whether his way is still free. It waits for nothing that all of his map
        is needed for: with 300 photos that took his TX1 many seconds, and he stood there because what he saw had got too old meanwhile."""
        while not over.is_set():
            began = self._clock()
            with self._lock:
                if self._token != token:
                    return
                way, free, was = self.way, self.free, self._seen
            try:
                now = self._close_now()
                got = {"at": began, "odo": now[3], "some": stitch.np.array(self._around(now), float).reshape(-1, 3), "floor": (self._floor(False), self._floor(True)),
                       "map": was["map"] if was and was["free"] == free else [], "free": free, "way": None, "clear": True}
                self._seen = got                    # what he may run into is known at once, the rest follows
                self.topics.publish("look", got, at=began)
                things, pose = self._now_with(self._chart, now, NEAR_M)
                got = dict(got, map=[(t["x"], t["y"], t["w"] / 2) for t in things if t.get("by") == "map" and math.hypot(t["x"] - pose[0], t["y"] - pose[1]) < 2.5],
                           way=way, clear=way is None or self._clear(things, pose, dict(way, points=list(way["points"]))))
                if free == self.free:
                    self._seen = got
                    self.topics.publish("look", got, at=began)
            except Exception as e:
                print("[drive_to] look: %r at %s" % (e, traceback.extract_tb(sys.exc_info()[2])[-1][1:3]))
            over.wait(max(0.05, LOOK_S - (self._clock() - began)))

    def _map_too(self, over):
        """Beside that: what his map says, as often as it can be had."""
        while not over.wait(CHART_S):
            try:
                if not self.free:
                    self._charted()
            except Exception as e:
                print("[drive_to] map: %r at %s" % (e, traceback.extract_tb(sys.exc_info()[2])[-1][1:3]))

    def _now(self, seen, odo, pose):
        """What was seen around him, from where he is now: [(right, forward, half its size)]"""
        np, some = stitch.np, seen["some"]
        self._map = seen["map"] if seen["free"] == self.free else []
        if len(some):
            some = np.column_stack([stitch.where(stitch.sub(odo, seen["odo"]), some[:, :2]), some[:, 2]])
        # What the floor camera sees at once, for a look around may take a busy TX1 some seconds
        ahead = self.world().near.seen_ahead()
        return np.concatenate([some, np.array(ahead, float)]) if ahead else some

    def _shut(self):
        """How many seconds too old the last picture of the floor ahead is, 0 if it isn't or if he has no camera for that."""
        cam = self.world().floor_cam
        return max(0.0, cam.age() - SHUT_S) if cam is not None and cam.on() else 0.0

    def _drive(self, token, watch, score=None):
        score = smooth.Score() if score is None else score
        svc, w = self.service(), self.world()
        ways, near_enough, since = 1, 0, self._here()
        going, turning, gear = pid.Speed(), pid.Speed(), creep.gears()
        dial = simulator.pace(0)                            # he creeps, whatever the speed setting: his cameras must see clearly
        top, turn = dial * simulator.size("speed"), dial * math.radians(simulator.size("turn"))
        began, rounds, due = self._clock(), 0, self._clock()
        moved_at, rolled_at, turned, held, late = began, None, w.steering.turn, None, None
        pushed, blind, looked_after, told_at, kind, line = None, 0.0, 0.0, began, None, began
        self.gave, seen_way, shut = (0.0, 0.0, 0), w.steering.way, None
        gentle = smooth.Smoother()                          # smoother driving, see smooth.py
        calm, idle, broken, why = 0.0, None, 0, ""          # until when he doesn't push, since when, how many pushes were cut short, and by what

        def let_go(because, wait=CALM_S):
            """The stick to rest. None, or why it is over."""
            nonlocal calm, idle, broken, why, pushed
            if pushed is not None:
                broken = broken + 1 if now - pushed < LONG_S else 1
                print("[drive_to] he lets go after %.1f s: %s" % (now - pushed, because))
            calm, idle, why, pushed = max(calm, now + wait), idle or now, because, None
            if not svc.steer(token, 0.0, 0.0):       # a stop is never smoothed or delayed
                return self._ended(svc, token)
            gentle.reset()
            score.stopped()
            going.rest(), turning.rest()
            self.gave = (0.0, 0.0, 0)
            if broken >= BREAKS:
                return "He stopped, because he began to go %d times and had to let go each time. The last time: %s." % (broken, because)
            if now - idle > HELD_S:
                return "He stopped, because he waited %d seconds and couldn't go: %s." % (HELD_S, because)
            return None

        while True:
            time.sleep(max(0.0, due - self._clock()))
            due = max(due + STEP_S, self._clock() + STEP_S / 2)         # what a round costs is not added to the pause
            now, rounds = self._clock(), rounds + 1
            self.rate = rounds / max(1.0, now - began)
            with self._lock:
                if self._token != token:
                    return "Stopped."
                way = self.way
            pose_snap = w.topics.latest("pose") if hasattr(w, "topics") else None
            here = pose_snap.value if pose_snap is not None else w.now
            seen_snap = self.topics.latest("look")
            seen = seen_snap.value if seen_snap is not None else self._seen
            here_age = pose_snap.age(now) if pose_snap is not None else (now - here["at"] if here is not None else None)
            seen_age = seen_snap.age(now) if seen_snap is not None else (now - seen["at"] if seen is not None else None)
            stands = rolled_at is None
            if here is None or seen is None or here_age > (WAITS_S if stands else PLACE_S) or seen_age > (WAITS_S if stands else OLD_S):
                # Until he sees it again he stands. Only one step of his program may take that long, not each
                over = let_go("his computer was too slow to tell where he is and what is around him", LATE_S)
                if over:
                    return over
                late = late or now
                if now - late > GONE_S:
                    return "He stopped, because his computer is too slow now: what he knows of %s is older than %d seconds." % (
                        "his own place" if here is None or now - here["at"] > PLACE_S else "what stands around him", GONE_S)
                continue
            if late is not None:
                print("[drive_to] he waited %.1f s for his place and for what is around him" % (now - late))
                late, moved_at = None, now
            lost, by, odo = here["lost"] or here["err"] > 1.5, here["by"], here["odo"]
            pose = odo if self.free else here["pose"]
            if not self.free and lost:
                if not self._close_by(self.goal):
                    return "He stopped, because he isn't sure enough any more where he is."
                self._free(self.goal, way)              # the rest of it he can do without
                print("[drive_to] not sure any more where he is on his map: the last %.1f m without it" % math.hypot(self.goal["x"] - odo[0], self.goal["y"] - odo[1]))
                since = self._here()
                self.note = "He isn't sure any more where he is on his map, so he goes the rest by what he sees around him."
                continue

            # Does he move? By what each sensor sees, never by what he was told
            rolls = watch.rolls()
            shakes = w.felt.rolls() if w.felt is not None else None
            if abs(w.steering.turn - turned) > 0.03:
                turned, spun = w.steering.turn, True
            else:
                spun = False
            if rolls and (self.gave[0] or rolled_at is not None) or spun:
                if rolled_at is None and pushed is not None:
                    print("[drive_to] he moves, %.1f s after the push began, with the stick at %d%% forward, %d%% turn, setting %d | seen in %.1f s: %s" % (
                        now - pushed, 100 * self.gave[0], 100 * self.gave[1], self.gave[2], ROLLS_S, watch.words()))
                moved_at = rolled_at = now
            elif rolled_at is not None and now - rolled_at > 1.5:
                rolled_at = None                        # he stands again, and his brake closes
            went, seen_way = by not in ("wheels", "gyro") and abs(w.steering.way - seen_way) > 0.01, w.steering.way
            if rolls or went:
                blind = 0.0
            elif self.gave[0] and pushed is not None and now - pushed > OPENS_S and rolls is None:
                blind += abs(self.gave[0]) * simulator.pace(self.gave[2]) * simulator.size("speed") * min(0.3, now - told_at)
            told_at = now
            left = math.hypot(self.goal["x"] - pose[0], self.goal["y"] - pose[1]) if self.goal.get("id") is None else 0.0
            if blind > BLIND_M:
                self._line(now - began, rolls, shakes, by, watch, 0.0, 0.0, 0.0)
                return "He stopped, because nothing can tell him how he moves here. He had pushed the stick to %s." % self._pushed()
            if now - moved_at > TRIES_S and pushed is not None:
                self._log("stuck", "stick %d%% and turn %d%% at speed setting %d, told by %s, shakes: %s, seen: %s" % (
                    self.gave[0] * 100, self.gave[1] * 100, self.gave[2], by, shakes, watch.words()))
                return "He stopped, because he was told to drive and doesn't move, as far as he can tell, after %d seconds with the stick at %s. Is something blocking his wheels?" % (
                    now - pushed, self._pushed())

            if seen["way"] is way and not seen["clear"] and seen["at"] > looked_after:
                over, rolled_at = let_go("something is in the way"), None
                if over:
                    return over
                if ways >= WAYS and math.hypot(pose[0] - since[0], pose[1] - since[1]) < 0.3:
                    return "He stopped: something is in the way, and he found no way around it."
                ways = ways + 1 if math.hypot(pose[0] - since[0], pose[1] - since[1]) < 0.3 else 2
                since = pose
                got = self._find(self.goal, False)
                if "why" in got:
                    return "He stopped: something is in the way. " + got["why"]
                with self._lock:
                    self.way = got
                self.note = "Something was in the way, so he takes another one to %s." % self.name
                moved_at = looked_after = self._clock()
                continue
            with self._lock:
                want = planner.follow(way, pose, top, turn)
                points = list(way["points"]) if way else []     # after follow: without the points he has reached
            if want is None:
                if self.goal.get("id") is None and near_enough < 2 and left > 0.12:
                    near_enough += 1                # he was pulled to one side, or the way ended beside the spot
                    got = self._last_bit(pose)
                    if got:
                        with self._lock:
                            self.way = got
                        continue
                return "Done: he is at %s." % self.name
            forward, side = gentle.want(now, want[0], want[1], points, pose)
            if forward > 0 and self._shut():
                over = let_go("he had no new picture of the floor in front of him")
                if over:
                    return over
                shut = shut or now
                if now - shut > GONE_S:
                    return "He stopped, because he can't see the floor in front of him. " + (w.floor_cam.note or "His floor camera gives no picture.")
                moved_at = max(moved_at, now - STUCK_S / 2)
                continue
            some = self._now(seen, odo, pose)
            room, stop = 99.0, STOP_S + max(0.0, now - seen["at"] - LOOK_S)         # what he sees is late, so he needs more room to stop
            if forward:
                room, floor = self._stands(forward < 0, some), seen["floor"][forward < 0]
                if room <= ROOM_M:
                    over = let_go("something is right in front of him" if forward > 0 else "something is right behind him")
                    if over:
                        return over
                    if now - moved_at > STUCK_S:
                        return "He stopped: something is right in front of him." if forward > 0 else "He stopped: something is right behind him."
                    continue
                if forward < 0 and floor < 0.2 and not w.watches_back():
                    return "He stopped: he would have to back up where he can't see."
                fits = (room - ROOM_M) / stop / top
                most = min(fits, max(SLOW, floor / stop / 1.5) / top, max(self.goes, gear["forward" if forward > 0 else "backward"]))
                forward = max(-most, min(most, forward))
            most = max(TURNS, gear["turn"])
            side = max(-most, min(most, side))
            if forward and rolled_at is None:
                side = max(-ASIDE, min(ASIDE, side))
            hit = self._close_call(forward * top, side * turn, pose, some)
            if hit is not None and forward and abs(side) < 0.05:
                hit = self._close_call(forward * top / 2.0, side * turn, pose, some)       # slower he needs less room to stop
                forward /= 2.0
            if hit is not None:
                over = let_go("he would touch something %s" % self._where(hit))
                if over:
                    return over
                if held is None:
                    held = now                      # is there another way? The next looks tell
                    print("[drive_to] too close for this move: something %.2f m to his right, %.2f m ahead" % hit)
                elif now - held > STUCK_S:
                    return "He stopped: he would touch something %s." % self._where(hit)
                moved_at = max(moved_at, now - STUCK_S / 2)
                continue
            if now < calm:                      # what held him may be back in a moment
                if not svc.steer(token, 0.0, 0.0):
                    return self._ended(svc, token)
                if now - idle > HELD_S:
                    return "He stopped, because he waited %d seconds and couldn't go: %s." % (HELD_S, why)
                moved_at = max(moved_at, now - STUCK_S / 2)
                continue
            held = shut = idle = None
            if pushed is not None and now - pushed > LONG_S:
                broken = 0

            if not stands:
                forward, side = gentle.ease(forward, side, ((here_age, PLACE_S), (seen_age, OLD_S)))
            doing = (forward > 0) - (forward < 0), 0 if forward else (side > 0) - (side < 0)
            if doing != kind:
                kind = doing
                if rolled_at is not None:
                    (going if forward else turning).begins(now)                  # his brake is open: from a turn into going on without another start
            # A higher speed setting only where he is seen to stand, and with room for it
            stands = rolls is False and (len(watch.seen) > 1 or shakes is False)
            limit = simulator.pace(POWER) / simulator.pace(0) if stands and (room > WIDE_M if forward else self._close_call(0.0, 2 * side * turn, pose, some) is None) else 1.0
            going.saw(now, w.steering.way)
            turning.saw(now, w.steering.turn)
            least = gear["least"]["turn" if not forward else "forward" if forward > 0 else "backward"]
            ahead = going.stick(now, forward, top, rolls is not None and not w.steering.gaps_now(), least if forward else 0.0, FIRST, limit, MOST)
            across = turning.stick(now, side, turn, w.steering.turned() is not None, 0.0 if forward else least, FIRST, 1.0 if forward else limit, MOST, not forward)
            if forward and rolled_at is None:
                across = max(-ASIDE, min(ASIDE, across))
            self.gave = pid.gear(ahead, across, simulator.pace, POWER)
            soft = gentle.gave_stick(now, self.gave[0], self.gave[1])
            self.gave = (soft[0], soft[1], self.gave[2])
            score.add(now, soft[0], soft[1])
            pushed = pushed if pushed is not None else now
            if ahead:
                watch.sign = 1 if ahead > 0 else -1
            if not svc.steer(token, self.gave[0], self.gave[1], dial=self.gave[2], life=LIFE_S):
                return self._ended(svc, token)
            if now - line >= 1.0:
                line = now
                self._line(now - began, rolls, shakes, by, watch, forward, side, room, now - here["at"], now - seen["at"])

    def _pushed(self):
        return "%d%% %s, speed setting %d" % (round(100 * max(abs(self.gave[0]), abs(self.gave[1]))), "to a side" if abs(self.gave[1]) > abs(self.gave[0]) else
                                              "forward" if self.gave[0] >= 0 else "back", self.gave[2])

    def _line(self, at, rolls, shakes, by, watch, forward, side, room, *old):
        """One line a second: what he wanted, what he was told, what each sensor saw of it, and what the wheelbase answers. One of its bytes may tell
        when the brake opens (BRAKE.md)."""
        svc = self.service()
        st = getattr(svc, "_stat", None) or {}
        cam = self.world().floor_cam
        floor = "no floor camera" if cam is None or not cam.on() else "floor camera %.1f s old, a look takes %.0f ms: %s" % (min(99.0, cam.age()), cam.ms, "free" if cam.nearest is None else "something %.2f m ahead" % cam.nearest)
        print("[drive_to] %4.1f s | wants %d, %d | stick %d, %d at %d | moves: %s, shakes: %s, %s, by %s | room %.1f m, %s | %.1f steps a second, place %s s old | wheelbase told %s, %s, says %s" % (
            at, 100 * forward, 100 * side, 100 * self.gave[0], 100 * self.gave[1], self.gave[2], rolls, shakes, watch.words(), by, room, floor, self.rate,
            ", look ".join("%.1f" % v for v in old) or "?", st.get("x"), st.get("y"), st.get("reply")))

    def _where(self, hit):
        front, back, half = simulator.shape()
        end = "in front of him" if hit[1] > front else "behind him" if hit[1] < -back else ""
        side = "on his right" if hit[0] > half else "on his left" if hit[0] < -half else ""
        return ", ".join(p for p in (end, side) if p) or "right beside him"

    def _last_bit(self, pose):
        """Straight to the spot, forward or back, whichever is the smaller turn. None if something is there."""
        things, _ = self._obstacles(False)
        space, goal = planner.Space(simulator.shape(), things, pose), (self.goal["x"], self.goal["y"])
        for back in sorted((False, True), key=lambda b: abs(planner.turned(planner.heading(pose, goal + (b,)) - pose[2]))):
            h = planner.heading(pose, goal + (back,))
            if space.turns(pose[0], pose[1], pose[2], h) and space.drives(pose[0], pose[1], goal[0], goal[1], h):
                return {"points": [goal + (back,)], "face": None}
        return None

    def _clear(self, things, pose, way):
        """Whether the next 1.5 metres of the way are still free."""
        space, at, left = planner.Space(simulator.shape(), things, pose), pose, 1.5
        for p in way["points"]:
            d = math.hypot(p[0] - at[0], p[1] - at[1])
            if d < 0.05:
                continue
            k = min(1.0, left / d)
            h = planner.heading(at, p)
            if abs(planner.turned(h - at[2])) > 0.35 and not space.turns(at[0], at[1], at[2], h):       # his tail swings out
                return False
            if not space.drives(at[0], at[1], at[0] + (p[0] - at[0]) * k, at[1] + (p[1] - at[1]) * k, h):
                return False
            left -= d
            at = (p[0], p[1], h)
            if left <= 0:
                break
        return True

    @staticmethod
    def _ended(svc, token):
        why = svc.why_ended(token)
        return "Stopped." if not why else "Stopped. " + why


DRIVE = None


def start(service, world):
    global DRIVE
    DRIVE = DriveTo(service, world)
    threading.Thread(target=DRIVE.learn, name="hand-push", daemon=True).start()
    return DRIVE


def stop():
    if DRIVE is not None:
        DRIVE.stop()


def request(data, later=False):
    """{"do": "plan", "x", "y" or "id"} | {"do": "go"} | {"do": "stop"} | {"do": "cancel"}: stop looking for a way. Returns None or what is wrong.
    later: for the page, looking for a way goes on beside everything else, see DriveTo.later()."""
    if DRIVE is None:
        return "It is not running."
    do = data.get("do")
    plan = DRIVE.later if later else DRIVE.plan
    if do == "plan":
        if data.get("id") is not None:
            res = plan(thing=data["id"])
        else:
            try:
                x, y = float(data.get("x")), float(data.get("y"))
            except (TypeError, ValueError):
                return "Where to?"
            if not (abs(x) < 100 and abs(y) < 100):
                return "That is too far away."
            res = plan(x, y)
        return None if later and res is None else res.get("error")
    if do == "go":
        return DRIVE.go().get("error")
    if do == "stop":
        DRIVE.stop()
        return None
    if do == "cancel":
        DRIVE.cancel_plan()
        return None
    return "Unknown action."
