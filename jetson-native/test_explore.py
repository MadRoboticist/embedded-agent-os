#!/usr/bin/env python3
"""Exploring on his own: where he goes, what he keeps away from, and that whatever stops him ends all of it. The room, the drives and the turns are
made up here and take no time. His real software in a made-up room: Sim."""
import math
import os
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="explore-")
os.environ.pop("AGENT_SIM_FROM", None)
try:
    import numpy as np
except ImportError:
    print("SKIP no numpy")
    sys.exit(0)
import explore
import planner
import robot_language
import simulator

good = bad = 0
explore.solid.AGAIN_S = 0.05


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


def wall(x1, y1, x2, y2):
    return {"name": "the wall", "x": (x1 + x2) / 2.0, "y": (y1 + y2) / 2.0, "w": abs(x2 - x1) + 0.1, "l": abs(y2 - y1) + 0.1, "h": 2.4, "z": 0.0, "turn": 0.0}


# Two rooms with an opening of 1.2 m between them
ROOMS = [wall(-2.2, -2, 2.2, -2), wall(-2.2, -2, -2.2, 6.5), wall(2.2, -2, 2.2, 6.5), wall(-2.2, 6.5, 2.2, 6.5), wall(-2.2, 2.5, -0.6, 2.5), wall(0.6, 2.5, 2.2, 2.5)]


class View(object):
    def __init__(self, n, pose, back=False):
        self.n, self.pose, self.back = n, pose, back


class Room(object):
    """Everything he is made of, for explore.py. From each photo he has seen the floor up to 3 m away that nothing hides."""

    def __init__(self, things, begin=(0.0, 0.0, 0.0)):
        self.things, self.at, self.fence, self.free, self.state, self.note, self.outcome = things, begin, None, False, "", "", ""
        self.m, self.lost, self.halts, self.blocked, self.trip, self.log = {"map": "a", "mapping": True}, False, 0, None, None, []
        self.stitch = type("Stitch", (), {"lock": threading.RLock(), "views": [], "unplaced": lambda s: ()})()
        self.solid, self.goal, self.on_way, self.no_way, self._still_since, self.turning = self, None, None, lambda x, y: False, 0.0, False
        self.walls = explore.points(things)
        self.floor_cam = type("FloorCam", (), {"on": lambda s: True})()
        self.look()

    # his map
    def look(self, turns=(0,)):
        for a in turns:
            self.stitch.views.append(View(len(self.stitch.views), self.at[:2] + (math.radians(a),)))

    def free_(self, p):
        seen = np.zeros(len(p), bool)
        for x, y in set(v.pose[:2] for v in self.stitch.views):
            n = np.linspace(0, 1, 40)
            d = np.hypot(p[:, 0] - x, p[:, 1] - y)
            for i in np.nonzero(d < 3.0)[0]:
                line = np.column_stack([x + (p[i, 0] - x) * n, y + (p[i, 1] - y) * n])
                seen[i] |= explore._least(line, self.walls).min() > 0.1
        return seen

    def _clock(self):
        return time.monotonic()

    def _pose(self):
        return self.at

    def placed(self):
        return not self.lost
    trusted = placed

    def watches_back(self):
        return True

    def solid_things(self):
        return self.things

    # the wheelbase
    def why_blocked(self):
        return self.blocked

    def begin_way(self, says):
        self.trip = object()
        return {"ok": True, "token": self.trip}

    def steer(self, token, *a):
        return token is self.trip and not self.blocked

    def end_way(self, token):
        self.trip = None if token is self.trip else self.trip

    def why_ended(self, token):
        return self.blocked or ""

    # the drive
    def _obstacles(self):
        return [dict(t) for t in self.things] + (self.fence or []), self.at

    def plan(self, x, y):
        self.log.append((x, y))
        if self.no_way(x, y):
            return {"ok": False, "error": "I see no way to get there."}
        got = planner.route(simulator.shape(), self._obstacles()[0], self.at, None, (x, y))
        if "why" in got:
            return {"ok": False, "error": got["why"]}
        self.goal, self.way = (x, y), got["points"]
        return {"ok": True}

    def go(self):
        self.state = "going"

        def drive():
            time.sleep(0.12)
            if self.on_way:
                self.on_way()
            if self.state == "going":
                self.at, self.note, self.outcome = tuple(self.way[-1][:2]) + (0.0,), "Done: he is at the spot.", "done"
                self.look()
                self.state = ""
        threading.Thread(target=drive, daemon=True).start()
        return {"ok": True}

    def show(self):
        return {"way": []}

    # both a drive and a turn
    def stop(self, note="Stopped."):
        if self.state or self.turning:
            self.state, self.note, self.outcome, self.turning = "", note, "failed" if note.startswith("He stopped") else "stopped", False

    def busy(self):
        return self.turning

    def _in_the_way(self, degrees):
        return None if explore._least(np.array([self.at[:2]]), self.walls)[0] > 0.65 else "He has no room to turn here."

    def start(self, what):
        self.look(range(0, 360, 20))
        return None


class World(object):
    """The same, but for the place where the map keeps what is free."""

    def __init__(self, room):
        self.room = room

    def __getattr__(self, name):
        return getattr(self.room, name)

    @property
    def solid(self):
        return type("Solid", (), {"free": lambda s, p, low, high: self.room.free_(p)})()


def tour(room, most=60.0, begin=None):
    said = []
    e = explore.Explore(lambda: room, lambda: World(room), lambda: room, lambda: room, said.append)
    why = e.start()
    end = time.monotonic() + most
    while e.busy() and time.monotonic() < end:
        time.sleep(0.02)
    return e, said, why


check("the real robot may not yet", "only works in Sim" in (explore.allowed() or "") and "only works in Sim" in (tour(Room(ROOMS))[2] or ""))
os.environ["AGENT_SIM_FROM"] = "1"
check("in Sim he may", explore.allowed() is None)

half = simulator.shape()[2]
r = Room(ROOMS)
floor = explore.Floor(r.free_, np.zeros((0, 2)), ROOMS, r.at, r.at)
goals = floor.looks()
check("from the first room he wants to look through the opening", goals and goals[0][2][1] > 2.0 and abs(goals[0][2][0]) < 1.2, goals[:2])
check("but not from within the opening, where he couldn't turn", all(abs(g[1][1] - 2.5) > 0.5 for g in goals), goals)
check("he stands on floor that he has seen, with room beside him", all(floor.known[tuple(np.floor(np.array(g[1]) / explore.CELL).astype(int) - floor.low)] and
      explore._least(np.array([g[1]]), r.walls)[0] > half for g in goals))
fence = floor.fence()
got = planner.route(simulator.shape(), ROOMS + fence, r.at, None, (0.0, 5.5))
check("no way leads over floor that nobody has seen", fence and "why" in got, got)
check("but one does without the fence", "why" not in planner.route(simulator.shape(), ROOMS, r.at, None, (0.0, 5.5)))

e, said, why = tour(r)
seen = r.free_(np.array([(0.0, 5.5), (-1.5, 5.8), (1.5, 5.8), (-1.5, -1.3), (1.5, -1.3), (1.5, 3.2), (-1.5, 3.2)]))
check("he sees both rooms, and ends", why is None and not e.busy() and seen.all() and e.note.startswith("Done exploring"), (e.note, seen.tolist()))
check("he says it once, and turned around in both", len(said) == 1 and len(explore.rounds(r.stitch.views)) >= 2 and max(y for _, y in explore.rounds(r.stitch.views)) > 2.5, explore.rounds(r.stitch.views))
check("nothing is left over from it", r.fence is None and r.state == "" and r.trip is None)
again, _, _ = tour(r)
check("a second time he has nothing to do", again.note.startswith("Done exploring") and len(r.log) and r.log[-1] == r.log[-1], again.note)

# All of a long room is seen at once, but not photographed: he goes where it is still to be done, and does it there
LONG = [wall(-2, -2, 2, -2), wall(-2, -2, -2, 7), wall(2, -2, 2, 7), wall(-2, 7, 2, 7)]
r = Room(LONG)
r.free_ = lambda p: (abs(p[:, 0]) < 1.8) & (p[:, 1] > -1.8) & (p[:, 1] < 6.8)
e, _, _ = tour(r)
check("he turns around where he went for that, and not over and over", len(explore.rounds(r.stitch.views)) in (2, 3) and len(r.log) == len(explore.rounds(r.stitch.views)) - 1, (r.log, explore.rounds(r.stitch.views)))

whole, explore.FAR_M = explore.FAR_M, 4.0
r = Room([])
e, _, _ = tour(r)
far = max(math.hypot(*v.pose[:2]) for v in r.stitch.views)
check("out in the open he goes no farther than he may, and says so", not e.busy() and far <= explore.FAR_M and "no farther than" in e.note, (e.note, round(far, 1)))
explore.FAR_M = whole

r = Room(ROOMS)
r.no_way = lambda x, y: True
e, _, _ = tour(r)
check("where he can't get to he doesn't try for ever", not e.busy() and len(r.log) <= explore.FAILS and ("in a row" in e.note or "couldn't get to" in e.note), (e.note, len(r.log)))


def halted(room):
    def f():
        room.halts += 1
        room.stop()
    return f


def stopped(room):
    def f():
        room.blocked = "E-stop is active."
        room.stop("Stopped. E-stop is active.")
    return f


def between(room):
    def f():                                    # he has just arrived when somebody presses Stop
        room.at, room.outcome, room.state, room.halts = tuple(room.way[-1][:2]) + (0.0,), "done", "", room.halts + 1
    return f


r = Room(ROOMS)
r.at = (1.75, 0.0, math.pi / 2)
r.look()
e = explore.Explore(lambda: r, lambda: World(r), lambda: r, lambda: r)
e._token, e._way, e.why, e._leaps = "t", None, "x", None
r.trip = e._way = object()
e._back_up("t")
check("where he has no room to turn he backs up straight", len(r.log) == 1 and abs(r.log[0][0] - 1.15) < 0.01 and abs(r.log[0][1]) < 0.01 and r.fence is None and e.why == "x", r.log)

for name, how, word in (("Twisty stop", halted, "Stopped"), ("E-stop", stopped, "E-stop"), ("Stop between two drives", between, "Stopped")):
    r = Room(ROOMS)
    r.on_way = how(r)
    e, _, _ = tour(r, 20.0)
    n = len(r.log)
    time.sleep(0.3)
    check("%s ends all of it" % name, not e.busy() and n == 1 and len(r.log) == 1 and r.state == "" and word in e.note, (e.note, r.log))

r = Room(ROOMS)
e = explore.Explore(lambda: r, lambda: World(r), lambda: r, lambda: r)
r.on_way = lambda: e.stop()
e.start()
time.sleep(2.0)
check("the Stop button does, too", not e.busy() and r.state == "" and len(r.log) == 1 and r.fence is None and r.trip is None, r.log)

r = Room(ROOMS)
r.on_way = lambda: setattr(r, "lost", True)
explore_wait, r_wait = explore.Explore._wait, lambda self, token, test, seconds: explore_wait(self, token, test, min(seconds, 0.3))
explore.Explore._wait = r_wait
e, _, _ = tour(r, 20.0)
check("he stops when he isn't sure where he is", not e.busy() and "isn't sure" in e.note and len(r.log) == 1, e.note)
r = Room(ROOMS)
r.on_way = lambda: r.m.update(leaps=[{"when": 1, "far": 1.6, "how": "a photo"}])
e, _, _ = tour(r, 20.0)
check("and when he is suddenly somewhere else on his map", not e.busy() and "somewhere else" in e.note and len(r.log) == 1 and r.state == "", e.note)
r = Room(ROOMS)
r.lost = True
check("and doesn't begin so", "isn't sure" in (tour(r)[2] or ""))
r = Room(ROOMS)
r.floor_cam = None
check("nor without a floor camera", "floor" in (tour(r)[2] or "") and not r.log)
r = Room(ROOMS)
r.m["mapping"] = False
check("nor when his map may not grow", "may not add" in (tour(r)[2] or ""))

for text, cmd in (("explore", "explore"), ("Twisty, explore the garage", "explore"), ("drive around and make a map", "explore"), ("map the whole garage", "explore"), ("look around", "around"), ("map this room", "around")):
    check(text, (robot_language.parse(text) or {}).get("cmd") == cmd)

print("%d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
