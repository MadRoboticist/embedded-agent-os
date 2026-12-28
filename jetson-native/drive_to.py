#!/usr/bin/env python3
"""Going to a place on his map, for real.

A person taps a spot on the map (or "Go there" at a thing): plan() finds the way with planner.py and the page shows it. go()
drives it. Ten times a second he compares where he is, by the map, with where the way leads, and steers. What he believes
to be in the way are the things and walls on his map, what near.py has measured around him, and the laser scanner.

He is careful in these ways:
  - he goes only as fast as he can stop within the room that he knows to be ahead, and slowly where he hasn't seen the floor
  - when something is in the way he stops, looks for another way, and gives up after a few
  - when his cameras can't tell how he moves he stops after BLIND_M: the wheels alone are not good enough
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
import near
import planner
import robot_service
import simulator

STEP_S = 0.1
STOP_S = 0.6                # how long he goes on after a command to stop, with what it takes to notice
ROOM_M = 0.15               # kept free ahead of him
SLOW = 0.3                  # metres a second where he doesn't know the floor
BLIND_M = 0.8
STUCK_S = 5.0
LEAST = 0.18                # of full stick: less may not turn the wheels
WAYS = 4
OTHERS = [lambda: []]       # the other robots on this map: [(name, x, y)], see robolink.py


class DriveTo(object):
    def __init__(self, service, world, clock=time.monotonic):
        self.service, self.world, self._clock = service, world, clock       # () -> RobotService, () -> Awareness
        self._lock = threading.RLock()
        self.goal, self.way, self.name, self.note, self.state = None, None, "", "", ""         # state: "" | "ready" | "going"
        self._thread, self._token = None, None
        self.outcome = ""           # of the last drive: "done", "failed": he found no way, "stopped": by somebody

    # ------------------------------------------------------------- the way

    def _obstacles(self):
        """Everything that may stand somewhere: the map, what was measured close to him, and the laser."""
        w = self.world()
        things, pose = w.for_simulator()
        out = [t for t in things if t.get("z", 0) < simulator.size("height") + 0.1]
        c, s = math.cos(pose[2]), math.sin(pose[2])
        with w._lock:
            people = [t for t in w.m["things"] if t["name"] in awareness.MOVERS and t["sure"] >= 0.3]
            close = w.near.things(w.laser())
        out += [{"name": "a " + t["name"], "x": t["x"], "y": t["y"], "w": 0.7, "l": 0.7, "h": 1.7, "turn": 0.0} for t in people]
        out += [{"name": n, "x": x, "y": y, "w": 1.0, "l": 1.0, "h": 1.2, "turn": 0.0} for n, x, y in OTHERS[0]()]
        # One tile for many points of the laser
        tiles = set((int(round(r / near.CELL)), int(round(f / near.CELL))) for r, f, _ in close)
        for i, k in tiles:
            r, f = i * near.CELL, k * near.CELL
            out.append({"name": "something", "x": pose[0] + r * c + f * s, "y": pose[1] - r * s + f * c, "w": near.CELL, "l": near.CELL, "h": 1.0, "turn": pose[2]})
        return out, pose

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
        got = planner.route(simulator.shape(), things, pose, target, None if target else (goal["x"], goal["y"]))
        return got

    def _why_not(self):
        w, svc = self.world(), self.service()
        if w is None or svc is None:
            return "The robot base is turned off."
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
            goal, name = {"id": thing} if thing is not None else {"x": x, "y": y}, "the spot you tapped"
            why = self._why_not()
            if thing is not None and self.world() is not None:
                name = next(("the " + t["name"] for t in self.world().m["things"] if t["id"] == thing), name)
            got = {"why": why} if why else self._find(goal)
            if "why" in got:
                self.state, self.way, self.goal, self.note = "", None, None, got["why"]
                return {"ok": False, "error": got["why"]}
            self.goal, self.way, self.name, self.state = goal, got, name, "ready"
            self.note = "This is the way to %s. Press Go and he drives it." % name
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
                return {"ok": False, "error": why}
            self.outcome = ""
            self._token, self.state, self.note = res["token"], "going", "On his way to %s." % self.name
            self._thread = threading.Thread(target=self._run, args=(self._token,), name="drive-to")
            self._thread.daemon = True
            self._thread.start()
            return {"ok": True}

    def stop(self, note="Stopped."):
        with self._lock:
            token, self._token = self._token, None
            if token:
                self.outcome = "done" if note.startswith("Done") else "failed" if note.startswith(("He stopped", "Something went")) else "stopped"
            if self.state:
                self.state, self.way, self.goal, self.note = "", None, None, note
        svc = self.service()
        if token and svc is not None:
            svc.end_way(token)

    def show(self):
        with self._lock:
            way, w = self.way, self.world()
            points = [[round(w.m["pose"]["x"], 3), round(w.m["pose"]["y"], 3)]] + [[round(p[0], 3), round(p[1], 3)] for p in way["points"]] if way and w is not None else []
            return {"state": self.state, "note": self.note, "way": points, "name": self.name}

    # ------------------------------------------------------------- driving

    def _room(self, back):
        """(how far he can go straight on before something stands there, how far the floor there is known to be free)"""
        w = self.world()
        half, front, behind = w.near._box()
        sign, end = (-1, behind) if back else (1, front)
        with w._lock:
            stands = [f * sign - end for r, f, _ in w.near.things(w.laser()) if abs(r) < half + 0.08 and f * sign > end - 0.1]
            free = 0.0
            while free < near.REACH_M:
                f = sign * (end + free + near.CELL / 2)
                cells = [w.near._cell(*w.near._at(r, f)) for r in (-half * 0.7, 0.0, half * 0.7)]
                if sum(c in w.near.free for c in cells) < 2:
                    break
                free += near.CELL
        return max(0.0, min(stands) - near.CELL / 2) if stands else 99.0, free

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
                self.stop(note)

    def _drive(self, token):
        svc, w = self.service(), self.world()
        ways, checked, near_enough = 1, 0.0, 0
        x, y, h = w._pose()
        moved_at, last, blind, boost = self._clock(), (x, y, h), 0.0, 1.0
        seen = w.steering.way, w.steering.turn          # what the cameras saw. His place on the map also moves a little with what the wheels were told
        while True:
            now = self._clock()
            with self._lock:
                if self._token != token:
                    return "Stopped."
                way = self.way
            with w._lock:
                pose, by, lost, err = w._pose(), w.by, not w.trusted(), w.m["pose"]["err"]
            if lost or err > 1.5:
                return "He stopped, because he isn't sure enough any more where he is."
            step = math.hypot(pose[0] - last[0], pose[1] - last[1])
            if step > 0.01 or abs(planner.turned(pose[2] - last[2])) > 0.01:
                if by == "camera":
                    if abs(w.steering.way - seen[0]) > 0.01 or abs(w.steering.turn - seen[1]) > 0.01:
                        seen = w.steering.way, w.steering.turn
                        moved_at, blind, boost = now, 0.0, max(1.0, boost - 0.05)
                else:
                    blind += step
                last = pose
            if blind > BLIND_M:
                return "He stopped, because his cameras can't tell how he moves here."
            if now - checked > 0.5:
                checked = now
                things, _ = self._obstacles()
                if not self._clear(things, pose, way):
                    if not svc.steer(token, 0.0, 0.0):
                        return self._ended(svc)
                    if ways >= WAYS:
                        return "He stopped: something is in the way, and he found no way around it."
                    ways += 1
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
            if forward:
                room, free = self._room(forward < 0)
                if room <= ROOM_M:
                    if not svc.steer(token, 0.0, 0.0):
                        return self._ended(svc)
                    checked = 0.0
                    if now - moved_at > STUCK_S:
                        return "He stopped: something is right in front of him."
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
                return "He stopped, because he was told to drive and doesn't move. Is something blocking his wheels?"
            if now - moved_at > 1.2:
                boost = min(2.5, boost + 0.1)
            if not svc.steer(token, *self._stick(forward, side, boost, gear["least"]["forward" if forward > 0 else "backward" if forward else "turn"]), dial=0, life=1.0 if forward else robot_service.CREEP_S):
                return self._ended(svc)
            time.sleep(STEP_S)

    def _last_bit(self, pose):
        """Straight to the spot, forward or back, whichever is the smaller turn. None if something is there."""
        things, _ = self._obstacles()
        space, goal = planner.Space(simulator.shape(), things, pose), (self.goal["x"], self.goal["y"])
        for back in sorted((False, True), key=lambda b: abs(planner.turned(planner.heading(pose, goal + (b,)) - pose[2]))):
            h = planner.heading(pose, goal + (back,))
            if space.turns(pose[0], pose[1], pose[2], h) and space.drives(pose[0], pose[1], goal[0], goal[1], h):
                return {"points": [goal + (back,)], "face": None}
        return None

    @staticmethod
    def _stick(forward, side, boost, least=LEAST):
        """How far to push the stick. Too little doesn't turn the wheels at all, so the bigger of both is at least least.
        A small correction while he rolls stays small."""
        most = max(abs(forward), abs(side))
        if most < 0.005:
            return 0.0, 0.0
        if most * boost < least:
            boost = least / most
        return [max(-1.0, min(1.0, v * boost)) for v in (forward, side)]

    def _clear(self, things, pose, way):
        """Whether the next 1.5 metres of the way are still free."""
        space, at, left = planner.Space(simulator.shape(), things, pose), pose, 1.5
        for p in way["points"]:
            d = math.hypot(p[0] - at[0], p[1] - at[1])
            if d < 0.05:
                continue
            k = min(1.0, left / d)
            h = planner.heading(at, p)
            if not space.drives(at[0], at[1], at[0] + (p[0] - at[0]) * k, at[1] + (p[1] - at[1]) * k, h):
                return False
            left -= d
            at = (p[0], p[1], h)
            if left <= 0:
                break
        return True

    @staticmethod
    def _ended(svc):
        why = svc.why_blocked()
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
