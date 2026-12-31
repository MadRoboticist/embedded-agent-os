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
  - he doesn't drive onto floor right in front of him that nothing has looked at: he backs up a little until his floor camera sees it, or
    turns aside to look with the laser, or stops
  - he keeps to a speed, not to a stick: pid.py pushes more on a rough floor, and less where he gets too fast
  - when he is told to move and doesn't, he stops
  - a command lives for a moment only (robot_service.steer), so if this program hangs he stands still
Every way of stopping or taking over that ends a plan ends this too. A camera can't see everything: a plain wall, glass
or somebody who steps in front of him from the side may not be noticed. Test: test_drive_to.py
"""
import math
import threading
import time

import awareness
import creep
import lidar
import near
import pid
import planner
import robot_service
import simulator
import solid
import stitch

STEP_S = 0.1
STOP_S = 0.6                # how long he goes on after a command to stop, with what it takes to notice
ROOM_M = 0.15               # kept free ahead of him
SLOW = 0.3                  # metres a second where he doesn't know the floor
BLIND_M = 0.8
STUCK_S = 5.0
TOUCH_M = 0.03              # closer than this to anything he doesn't go
SWING = 0.12                # radians that he turns on at least after a command to stop
WAYS = 4                    # so many without getting anywhere
SPARE_M = 0.08
CLOSE_M = 3.2               # so near a spot he needs no map for it: about 10 feet
BESIDE_M = 0.06             # so far apart, seen from him, two places are in the same direction
BACK_M = 0.1               # and so far beyond what his floor camera can't see he backs up, to look at the floor right in front of him
LOOK, LOOK_S = 1.6, 30.0  # so far he turns aside to look, radians: his seat post hides a third of a circle from the laser
OTHERS = [lambda: []]       # the other robots on this map: [(name, x, y)], see robolink.py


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
        self._lock = threading.RLock()
        self.goal, self.way, self.name, self.note, self.state = None, None, "", "", ""         # state: "" | "ready" | "going"
        self.free = False           # whether goal and way are places by his own count of his moves, not on his map, see _free()
        self._thread, self._token = None, None
        self._well = []                         # what was measured well on his map, near him: [(x, y)]
        self.rate, self._map = 0.0, []          # how often a second he steered on the last drive; what his map has near him
        self.outcome = ""           # of the last drive: "done", "failed": he found no way, "stopped": by somebody

    # ------------------------------------------------------------- without his map

    def _here(self):
        """Where he is, in what goal and way are told in."""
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

    def _obstacles(self):
        """Everything that may stand somewhere: the map, what was measured close to him, and the laser."""
        w = self.world()
        if self.free:
            with w._lock:
                close, beam, pose = w.near.spots(), [p for p in w.near.things(w.laser()) if p[2] is None], self._here()
            self._well = []
            return [t for t in self._seen_now(self._sharper(close, beam, pose), beam, pose) if t["by"] != "cameras" or not self._is_him(t, pose)], pose
        things, pose = w.for_simulator()
        things = [t for t in things if t.get("z", 0) < simulator.size("height") + 0.1]
        # First what was measured. Of what somebody or a picture told, only where nothing measured speaks against it, but all that a person placed
        # "by": who says so. What his map remembers counts only if the map is about this place, see around.py
        out = [dict(t, by="map") for t in w.solid_things()]
        for t in things:
            out += [t] if "place" in t.get("told", ()) else w.solid.rest_of(t)
        with w._lock:
            people = [t for t in w.m["things"] if t["name"] in awareness.MOVERS and t["sure"] >= 0.3]
            close, beam = w.near.spots(), [p for p in w.near.things(w.laser()) if p[2] is None]
        self._well = [(t["x"], t["y"]) for t in out if t.get("well") and abs(t["x"] - pose[0]) < near.REACH_M + 1 and abs(t["y"] - pose[1]) < near.REACH_M + 1]
        close = self._sharper(close, beam, pose)
        out += [{"name": "a " + t["name"], "x": t["x"], "y": t["y"], "w": 0.7, "l": 0.7, "h": 1.7, "turn": 0.0} for t in people]
        out += [{"name": n, "x": x, "y": y, "w": 1.0, "l": 1.0, "h": 1.2, "turn": 0.0} for n, x, y in OTHERS[0]()]
        out += self._seen_now(close, beam, pose)
        return [t for t in out if not (t.get("by") in ("map", "cameras") and self._is_him(t, pose))], pose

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

    def _find(self, goal):
        things, pose = self._obstacles()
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
        roomy = planner.route([v + SPARE_M for v in simulator.shape()], things, pose, target, place, 1.5)
        return roomy if "why" not in roomy else planner.route(simulator.shape(), things, pose, target, place)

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

    def plan(self, x=None, y=None, thing=None):
        """Look for a way and show it. Nothing moves yet."""
        with self._lock:
            if self.state == "going":
                self.stop()
            goal, name, self.free = {"id": thing} if thing is not None else {"x": x, "y": y}, "the spot you tapped", False
            why = self._why_not(goal)
            if not why and self._lost_why():
                self._free(goal)
                goal = self.goal
            if thing is not None and self.world() is not None:
                name = next(("the " + t["name"] for t in self.world().m["things"] if t["id"] == thing), name)
            got = {"why": why} if why else self._find(goal)
            if "why" in got:
                self.state, self.way, self.goal, self.note, self.free = "", None, None, got["why"], False
                self._log("no way to %s" % name, got["why"])
                return {"ok": False, "error": got["why"]}
            self.goal, self.way, self.name, self.state = goal, got, name, "ready"
            self.note = "This is the way to %s. Press Go and he drives it%s." % (name, ", by what he sees around him, without his map" if self.free else "")
            return {"ok": True}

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
            return {"state": self.state, "note": self.note, "way": points, "name": self.name, "rate": round(self.rate, 1)}

    # ------------------------------------------------------------- driving

    def _room(self, back, some=None):
        """(how far he can go straight on before something stands there, how far the floor there is known to be free)"""
        w = self.world()
        half, front, behind = w.near._box()
        sign, end = (-1, behind) if back else (1, front)
        with w._lock:
            stands = [f * sign - end for r, f, q in (self._around() if some is None else some) if abs(r) < half + max(0.08, 0.05 + q) and f * sign > end - 0.1]
            free = 0.0
            while free < near.REACH_M:
                f = sign * (end + free + near.CELL / 2)
                cells = [w.near._cell(*w.near._at(r, f)) for r in (-half * 0.7, 0.0, half * 0.7)]
                if sum(c in w.near.free for c in cells) < 2:
                    break
                free += near.CELL
        # float: the laser's places are numpy's, and with those Python can't take one yes or no from another, as _drive() does to tell his direction
        return max(0.0, float(min(stands)) - near.CELL / 2) if stands else 99.0, free

    def _around(self):
        """What stands close to him now, for one look: [(right, forward, half its size)]."""
        w = self.world()
        with w._lock:
            close, beam, pose = w.near.spots(), [p for p in w.near.things(w.laser()) if p[2] is None], self._here()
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

    def _run(self, token):
        note = "Stopped."
        try:
            note = self._drive(token)
        except Exception as e:
            print("[drive_to] %r" % e)
            note = "Something went wrong, so he stopped: %s" % str(e)[:100]
        finally:
            with self._lock:
                mine = self._token == token
            if mine:
                print("[drive_to] he steered %.1f times a second" % self.rate)
                self.stop(note)

    def _drive(self, token):
        svc, w = self.service(), self.world()
        ways, checked, near_enough, since = 1, 0.0, 0, self._here()
        x, y, h = since
        looking, looked_at, looks, backing, backed = None, 0.0, [], None, False
        going, turning, kind = pid.Speed(), pid.Speed(), None
        moved_at, last, blind, held = self._clock(), (x, y, h), 0.0, None
        began, rounds, due = self._clock(), 0, self._clock()
        seen = w.steering.way, w.steering.turn          # what was measured. His place on the map also moves a little with what the wheels were told

        def near_back(far=0.1):
            """Whether he can go so far back: nothing stands there, and it is seen now."""
            room, free = self._room(True)
            return bool(room > far + ROOM_M and w.near.knows(True, far + 0.1) and (len(w.laser()) or w.watches_back()))

        while True:
            due = max(due + STEP_S, self._clock())          # what a round costs is not added to the pause
            now, rounds = self._clock(), rounds + 1
            self.rate = rounds / max(1.0, now - began)
            with self._lock:
                if self._token != token:
                    return "Stopped."
                way = self.way
            with w._lock:
                pose, by, lost, err = self._here(), w.by, not w.trusted(), w.m["pose"]["err"]
            if not self.free and (lost or err > 1.5) and self._close_by(self.goal):
                self._free(self.goal, way)              # the rest of it he can do without
                print("[drive_to] not sure any more where he is on his map: the last %.1f m without it" % math.hypot(self.goal["x"] - w.odo[0], self.goal["y"] - w.odo[1]))
                pose = last = since = self._here()
                looks, looking, backing, checked = [], None, None, 0.0
                self.note = "He isn't sure any more where he is on his map, so he goes the rest by what he sees around him."
                continue
            if not self.free and (lost or err > 1.5):
                return "He stopped, because he isn't sure enough any more where he is."
            step = math.hypot(pose[0] - last[0], pose[1] - last[1])
            if step > 0.01 or abs(planner.turned(pose[2] - last[2])) > 0.01:
                # Whatever measures it, the cameras, the laser scanner or the motion sensor. The last one feels him turn, but not go
                went, spun = abs(w.steering.way - seen[0]) > 0.01, abs(w.steering.turn - seen[1]) > 0.01
                if by != "wheels" and (went or spun):
                    seen = w.steering.way if went else seen[0], w.steering.turn if spun else seen[1]
                    moved_at = now
                blind = 0.0 if by != "wheels" and went else blind + step
                last = pose
            if blind > BLIND_M:
                return "He stopped, because nothing can tell him how he moves here."
            if now - checked > 0.5:
                checked = now
                things, _ = self._obstacles()
                self._map = [(t["x"], t["y"], t["w"] / 2) for t in things if t.get("by") == "map" and math.hypot(t["x"] - pose[0], t["y"] - pose[1]) < 2.5]
                if not self._clear(things, pose, way):
                    if not svc.steer(token, 0.0, 0.0):
                        return self._ended(svc, token)
                    if ways >= WAYS and math.hypot(pose[0] - since[0], pose[1] - since[1]) < 0.3:
                        return "He stopped: something is in the way, and he found no way around it."
                    ways = ways + 1 if math.hypot(pose[0] - since[0], pose[1] - since[1]) < 0.3 else 2
                    since = pose
                    got = self._find(self.goal)
                    if "why" in got:
                        return "He stopped: something is in the way. " + got["why"]
                    with self._lock:
                        self.way = way = got
                    self.note = "Something was in the way, so he takes another one to %s." % self.name
                    moved_at = self._clock()
                    continue
            gear, dial = creep.gears(), simulator.pace(0)        # he creeps, whatever the speed setting: his cameras must see clearly
            top, turn = dial * simulator.size("speed"), dial * math.radians(simulator.size("turn"))
            with self._lock:
                want = planner.follow(way, pose, top, turn)
            if want is None:
                if self.goal.get("id") is None and near_enough < 2 and math.hypot(self.goal["x"] - pose[0], self.goal["y"] - pose[1]) > 0.12:
                    near_enough += 1                # he was pulled to one side, or the way ended beside the spot
                    got = self._last_bit(pose)
                    if got:
                        with self._lock:
                            self.way = got
                        continue
                return "Done: he is at %s." % self.name
            forward, side = want
            if backing is not None:                 # he backs up until his floor camera has the floor before him in its picture
                gone = math.hypot(pose[0] - backing[0][0], pose[1] - backing[0][1])
                if gone < backing[1] and now - backing[2] < LOOK_S / 2 and near_back():
                    forward, side = -1.0, 0.0
                else:
                    backing = None
                    if not svc.steer(token, 0.0, 0.0):
                        return self._ended(svc, token)
                    got = self._find(self.goal)         # from here it may be another way
                    if "why" in got:
                        return "He stopped: something is in the way. " + got["why"]
                    with self._lock:
                        self.way = way = got
                    checked = moved_at = self._clock()
                    self.note = "On his way to %s." % self.name
                    print("[drive_to] backed up %.2f m, floor ahead seen: %s" % (gone, w.near.knows()))
                    continue
            elif looking is not None:                 # he turns aside to see what is right in front of him, then goes on
                left = planner.turned(looking - pose[2])
                if abs(left) > 0.1 and now - looked_at < LOOK_S:
                    forward, side = 0.0, planner._gently(left, turn, 0.06)
                else:
                    looking = None
                    self.note = "On his way to %s." % self.name
                    with self._lock:
                        way.pop("rolling", None)
                    continue
            elif forward and not w.near.knows(forward < 0):
                # Too close for his cameras, and his seat post stands in the way of the laser: nobody has looked there yet
                if not svc.steer(token, 0.0, 0.0):
                    return self._ended(svc, token)
                far = w.near.blind(simulator.mount(False))
                if forward > 0 and not backed and far is not None and far < 0.6 and near_back(far + BACK_M):
                    backing, backed, moved_at = (pose, far + BACK_M, now), True, now
                    self.note = "He backs up a little first, to see the floor right in front of him."
                    print("[drive_to] nothing has looked at the floor right in front of him: backs up %.2f m" % (far + BACK_M))
                    continue
                space = planner.Space(simulator.shape(), self._obstacles()[0], pose)
                to = next((pose[2] + a for a in (LOOK, -LOOK) if space.turns(pose[0], pose[1], pose[2], pose[2] + a)), None) if len(w.laser()) else None
                if to is None or looks and math.hypot(pose[0] - looks[-1][0], pose[1] - looks[-1][1]) < 0.3 and len(looks) > 1:
                    if len(w.laser()):
                        return "He stopped: he can't see what is right %s him. Drive him a little by hand, then he knows." % ("behind" if forward < 0 else "in front of")
                    return self._blind(w.near, forward < 0)
                looks.append(pose)
                looking, looked_at, moved_at = to, now, now
                self.note = "He looks at what is right in front of him first."
                continue
            some = self._around()
            if forward:
                room, free = self._room(forward < 0, some)
                if room <= ROOM_M:
                    if not svc.steer(token, 0.0, 0.0):
                        return self._ended(svc, token)
                    checked = 0.0
                    if now - moved_at > STUCK_S:
                        return "He stopped: something is right in front of him."
                    going.rest(), turning.rest()
                    time.sleep(STEP_S)
                    continue
                if forward < 0 and free < 0.2 and not w.watches_back():
                    return "He stopped: he would have to back up where he can't see."
                most = min((room - ROOM_M) / STOP_S, max(SLOW, free / STOP_S / 1.5))
                forward = max(-most / top, min(most / top, forward))
                most = gear["forward" if forward > 0 else "backward"]
                forward = max(-most, min(most, forward))
            most = gear["turn"]
            if w.steering.turned() is None and now - moved_at > 0.7:
                most /= 2.0
            side = max(-most, min(most, side))
            if now - moved_at > STUCK_S:
                return "He stopped, because he was told to drive and doesn't move, as far as he can tell. Is something blocking his wheels?"
            going.saw(now, w.steering.way)
            turning.saw(now, w.steering.turn)
            hit = self._close_call(forward * top, side * turn, pose, some)
            if hit is not None and forward and abs(side) < 0.05:
                hit = self._close_call(forward * top / 2.0, side * turn, pose, some)       # slower he needs less room to stop
                forward /= 2.0
            if hit is not None:
                if not svc.steer(token, 0.0, 0.0):
                    return self._ended(svc, token)
                going.rest(), turning.rest()
                if held is None:
                    held, checked = now, 0.0            # is there another way?
                    print("[drive_to] too close for this move: something %.2f m to his right, %.2f m ahead" % hit)
                elif now - held > STUCK_S:
                    return "He stopped: he would touch something %s." % self._where(hit)
                moved_at = max(moved_at, now - STUCK_S / 2)
                time.sleep(max(0.0, due + STEP_S - self._clock()))
                continue
            held = None
            doing = (forward > 0) - (forward < 0), 0 if forward else (side > 0) - (side < 0)
            if doing != kind:
                kind = doing
                going.rest(), turning.rest()
            # The speed that was asked for, whatever the floor: more stick where he is held up, less where he runs away
            ahead = going.stick(now, forward, top, by != "wheels" and not w.steering.gaps_now(), gear["least"]["forward" if forward > 0 else "backward"] if forward else 0.0)
            across = turning.stick(now, side, turn, w.steering.turned() is not None, 0.0 if forward else gear["least"]["turn"])
            if not svc.steer(token, ahead, across, dial=0, life=1.0 if forward else robot_service.CREEP_S):
                return self._ended(svc, token)
            time.sleep(max(0.0, due + STEP_S - self._clock()))

    def _where(self, hit):
        front, back, half = simulator.shape()
        end = "in front of him" if hit[1] > front else "behind him" if hit[1] < -back else ""
        side = "on his right" if hit[0] > half else "on his left" if hit[0] < -half else ""
        return ", ".join(p for p in (end, side) if p) or "right beside him"

    @staticmethod
    def _blind(near, back):
        """Without the laser scanner he only knows the floor that a camera saw before he came close to it."""
        far = near.blind(simulator.mount(back))
        out = "He stopped: his laser scanner gives nothing, and he hasn't seen the floor right %s him. " % ("behind" if back else "in front of")
        if far is None or far > 0.3:
            out += "The camera %s sees it only from %s on. Pointed down more, it would show him the way without the laser. " % (
                "behind" if back else "in front", "far away" if far is None else "%.1f feet" % (far / simulator.FOOT))
        return out + "Drive him by hand here."

    def _last_bit(self, pose):
        """Straight to the spot, forward or back, whichever is the smaller turn. None if something is there."""
        things, _ = self._obstacles()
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
    return DRIVE


def stop():
    if DRIVE is not None:
        DRIVE.stop()


def request(data):
    """{"do": "plan", "x", "y" or "id"} | {"do": "go"} | {"do": "stop"}. Returns None or what is wrong."""
    if DRIVE is None:
        return "It is not running."
    do = data.get("do")
    if do == "plan":
        if data.get("id") is not None:
            res = DRIVE.plan(thing=data["id"])
        else:
            try:
                x, y = float(data.get("x")), float(data.get("y"))
            except (TypeError, ValueError):
                return "Where to?"
            if not (abs(x) < 100 and abs(y) < 100):
                return "That is too far away."
            res = DRIVE.plan(x, y)
        return res.get("error")
    if do == "go":
        return DRIVE.go().get("error")
    if do == "stop":
        DRIVE.stop()
        return None
    return "Unknown action."
