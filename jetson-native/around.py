#!/usr/bin/env python3
"""Once around on the spot, with a photo in every direction, for his map: turn a little, stand, look, and so on until he sees
again what he saw at first.

Standing is what makes it good: the photos are sharp also where it is dim, and neighbouring ones show much of the same, so they
can be fitted together. How far a step really was is told by the two photos before and after it (stitch.spun). The first one is
known again at the end, which closes the circle, and stitch.py spreads what was off over all of them.

A person starts it, for the place where he stands. Care is taken as in drive_to.py: nothing may stand where his body sweeps, as far
as he knows it, every command lives for a moment only, and whatever ends a plan ends this. Test: test_around.py. Python 3.6
"""
import math
import threading
import time

import drive_to
import planner
import simulator
import stitch

STEP = 10.0                 # degrees. His cameras see 60, so neighbouring photos share five sixths
RATE = 10.0                 # degrees a second while he turns, as far as the stick allows
FIRST, LONGEST_S = (0.2, 0.15, 1.0), 3.0       # what is assumed of a nudge until he knows better, see _learn(), and the longest one
STAND_S = 1.3               # after he has come to rest, before he looks: the picture must be from then
LOOK_S = 120.0              # so long a look may take on a busy TX1
AGAIN = 180.0               # degrees by his own reckoning, before the first photo can come into view again
MOST = 480.0                # and here he gives up on it
STOPS = 110
NEAR = 4.0                  # degrees: that is the direction he began with
WORLD_S = 0.05
DEBUG = False


class Around(object):
    def __init__(self, service, world, tell=None, obstacles=None, clock=time.monotonic):
        """service, world: as in drive_to.py. tell(text): how it ended. obstacles() -> (things, where he is)"""
        self.service, self.world, self.tell, self._clock = service, world, tell or (lambda t: None), clock
        self.obstacles = obstacles or (lambda: drive_to.DRIVE._obstacles())
        self._lock = threading.Lock()
        self._token, self.note, self.stops, self.turned = None, "", 0, 0.0
        self.ended = -1e9
        self.blind = ""                         # why he got no photo
        self._pushes = {}                       # for each speed: seconds until he moves, seconds that he turns for STEP, and how much stick, as parts of the usual
        self.closed = False                     # whether he saw his first view again

    def busy(self):
        return self._token is not None

    def start(self):
        """Returns what is wrong, or None."""
        svc, w = self.service(), self.world()
        if svc is None or w is None or w.stitch is None:
            return "His map or the robot base is not running."
        if self.busy():
            return "He is already at it."
        if not w.m["mapping"] and w.placed():
            return "He may not add to this map now. Turn that on under His map first."
        why = svc.why_blocked() or self._in_the_way(360.0)
        if why:
            return why
        res = svc.begin_way("Turning once around, with photos")
        if not res["ok"]:
            return res["error"]
        with self._lock:
            self._token, self.stops, self.turned, self.closed, self.note = res["token"], 0, 0.0, False, "He looks at where he begins."
        t = threading.Thread(target=self._run, args=(res["token"],), name="around")
        t.daemon = True
        t.start()
        return None

    def stop(self):
        with self._lock:
            token, self._token = self._token, None
            if token:
                self.note, self.ended = "Stopped after %d of about %d stops." % (self.stops, round(360 / STEP)), self._clock()
        svc = self.service()
        if token and svc is not None:
            svc.end_way(token)

    def show(self):
        """For the page, like the way to a spot."""
        return {"state": "going" if self.busy() else "", "note": self.note, "way": [], "name": "around"}

    # ------------------------------------------------------------- the round

    def _in_the_way(self, degrees):
        """What his body would touch when he turns so far, in words, or None."""
        things, pose = self.obstacles()
        if not self.world().trusted():          # the map may be about another place, but not what he measured around him
            things = [t for t in things if t["name"] == "something"]
        n = max(1, int(math.ceil(abs(degrees) / 90.0)))
        hits = []
        for t in things:
            space = planner.Space(simulator.shape(), [t], pose)
            if not all(space.turns(pose[0], pose[1], pose[2] + math.radians(degrees) * k / n, pose[2] + math.radians(degrees) * (k + 1) / n) for k in range(n)):
                hits.append(t["name"])
        if not hits:
            return None
        name = next((h for h in hits if h != "something"), "something")
        return "He has no room to turn here: %s is too close. Move him or it a little." % name

    def _run(self, token):
        svc, w = self.service(), self.world()
        note = ""
        try:
            note = self._go(svc, w, token)
        except Exception as e:
            print("[around] %r" % e)
            note = "Something went wrong, so I stopped: %s" % str(e)[:100]
        finally:
            w.survey = None
            svc.end_way(token)
            with self._lock:
                mine = self._token == token
                if mine:
                    self._token, self.ended = None, self._clock()
                    self.note = note or "Stopped after %d of about %d stops." % (self.stops, round(360 / STEP))
        if mine and note:
            self.tell(note)

    def _ended(self, svc):
        why = svc.why_blocked()
        return "I stopped after %d photos. %s" % (self.stops, why) if why else ""

    def _look(self, svc, w, token):
        """Stand until he rests, and let the map take in what both cameras see. {back: view}, None if it was ended, {} if he can't see."""
        self.blind = "I never came to rest."
        end = self._clock() + LOOK_S
        rest = self._clock() + 0.6
        while self._clock() < rest or w._clock() - w._still_since < STAND_S:
            if self._token != token or not svc.steer(token, 0.0, 0.0):
                return None
            if self._clock() > end:
                return {}
            time.sleep(WORLD_S)
        job = w.survey = {"seen": {}, "done": False, "round": self._round}
        self.blind = "The map was busy with something else for %d seconds. Try again in a moment." % LOOK_S
        while not job["done"]:
            if self._token != token or not svc.steer(token, 0.0, 0.0):
                return None
            if job.get("blank", 0) > 40:
                self.blind = "No fresh picture came from the cameras."
                return {}
            if self._clock() > end:
                return {}
            time.sleep(WORLD_S)
        if not job["seen"]:
            self.blind = "The photo could not be used (%s)." % (job.get("error") or "no reason known")
        return job["seen"]

    def _nudge(self, svc, w, token, degrees):
        """Push the stick for a moment, to the right or (negative) to the left, and let go. How long is known from the nudges before:
        what his cameras tell while he turns comes too late to stop by it. False if it was ended."""
        full = simulator.pace(svc.dial) * simulator.size("turn")
        dead, more, stick = self._pushes.get(svc.dial, FIRST)
        push = math.copysign(min(1.0, max(drive_to.LEAST, RATE / full) * stick), degrees)
        end, start = self._clock() + min(LONGEST_S, dead + more * min(1.0, abs(degrees) / STEP)), w.odo[2]
        while self._clock() < end and abs(w.odo[2] - start) < math.radians(abs(degrees)):
            if self._token != token or not svc.steer(token, 0.0, push):
                return False
            time.sleep(0.02)
        return svc.steer(token, 0.0, 0.0)

    def _push_s(self, svc):
        dead, more, _ = self._pushes.get(svc.dial, FIRST)
        return min(LONGEST_S, dead + more)

    def _learn(self, svc, ask, went):
        """The last nudge should have turned him by ask degrees, and did by went. A nudge is a time in which nothing happens yet, because
        his brake has to open, and one in which he turns. Only the second one grows with the angle."""
        dead, more, stick = self._pushes.get(svc.dial, FIRST)
        if went < 0.15 * ask:
            if dead + more >= LONGEST_S:
                stick = min(2.5, stick * 1.3)
            dead, more = min(LONGEST_S, dead + more), max(0.05, more)
        else:
            if went > 1.5 * ask and more <= 0.15:
                stick = max(0.5, stick * 0.8)   # too short to be done exactly: rather push less
                more *= 1.25
            more *= max(0.4, min(1.6, ask / went))
            if more < 0.05:
                dead, more = max(0.0, dead - 0.05), 0.05
        self._pushes[svc.dial] = dead, more, stick

    def _go(self, svc, w, token):
        where = w.m["map"]
        self._round = []
        w.survey = {"seen": {}, "done": True, "round": self._round}        # until he stands he takes no photos
        had = set(v.n for v in w.stitch.views)
        first = self._look(svc, w, token)
        if first and w.placed() and not any(v.n not in had for v in w.stitch.views) and w.m["mapping"]:
            first = self._look(svc, w, token) or first      # he has only just found out where he is
        if first is None:
            return self._ended(svc)
        if not first:
            return "I didn't turn, because I got no photo to begin with. %s" % self.blind
        self.stops, before, stuck, blind, gaps = 1, first, 0, 0, 0
        loose = 30.0                            # degrees that his own reckoning may be off by now
        ask = STEP
        while True:
            self.note = "Turning around, photo %d of about %d." % (self.stops + 1, round(360 / STEP))
            why = self._in_the_way(ask * 1.2)
            if why:
                return "I stopped after %d photos: something is too close for me to turn any further." % self.stops
            odo = w.odo[2]
            if not self._nudge(svc, w, token, ask):
                return self._ended(svc)
            now = self._look(svc, w, token)
            if now is None:
                return self._ended(svc)
            if w.m["map"] != where:
                return "I stopped, because another map was opened."
            if not now:
                return "I stopped after %d photos, because I got no further one. %s" % (self.stops, self.blind)
            self.stops += 1
            # Two sharp photos tell best how far that was
            seen, told = self._between(w, before, now), math.degrees(w.odo[2] - odo)
            if seen is not None and w.by == "camera" and abs(seen - told) > 15:
                seen = None                     # a wrong match: the cameras followed him all the way
            if ask > 0:
                self._learn(svc, ask, told if seen is None else seen)
            gaps = gaps + 1 if seen is None else 0
            went = told if seen is None else seen
            if DEBUG:
                print("[around] asked %.0f went %.1f told %.1f push %.2f s" % (ask, went, told, self._push_s(svc)))
            loose += 0.0 if seen is not None else 0.4 * abs(told)
            if seen is None and gaps <= 2 and ask > 0:
                # These two photos have nothing in common: back a little, for one in between
                self._pushes[svc.dial] = self._push_s(svc) * 0.5, 0.05, 0.8
                self.turned += told
                ask = -STEP
                continue
            blind = blind + 1 if seen is None and w.by != "camera" else 0
            if blind >= 8:
                return "I stopped after %d photos: there is too little to see here for me to tell how far I turn. More light would help." % self.stops
            self.turned += went
            before = now
            stuck = stuck + 1 if ask > 0 and went < 0.25 * ask else 0
            if stuck >= 9:
                return "I stopped: I'm told to turn and hardly move. Is something blocking my wheels?"
            ask = STEP
            if self.turned > AGAIN:
                past = self._between(w, first, now, stitch.ALIKE)         # to the right of where he began
                if past is not None and abs(self.turned - 360 - past) > loose:
                    past = None                 # another corner that looks like it
                if past is not None and past >= -NEAR:
                    self.closed = True
                    n = sum(v.n not in had for v in w.stitch.views)
                    return "Done: I turned once around and see again what I saw at first. %s" % (
                        "%d new photos are on my map." % n if n else "I had photos of all of this already." if w.placed() else "But I don't know where on my map this is.")
                if past is not None:
                    ask = max(4.0, min(STEP, -past))
            if self.turned > MOST or self.stops >= STOPS:
                return "I turned all the way around, but didn't recognize where I began. The photos are on my map, only less certain how they belong together."

    @staticmethod
    def _between(w, a, b, least=20):
        """How many degrees he turned to the right between two looks, by the photos, or None. The camera in front knows better:
        it sits above his axle, and the other one sees more of himself."""
        for back in (False, True):
            got = w.stitch.spun(a[back], b[back]) if back in a and back in b else None
            if got and got[1] >= least:
                return math.degrees(got[0])
        return None


AROUND = None


def start(service, world, tell=None):
    global AROUND
    AROUND = Around(service, world, tell)
    return AROUND


def stop():
    if AROUND is not None:
        AROUND.stop()


def busy():
    return AROUND is not None and AROUND.busy()
