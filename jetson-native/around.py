#!/usr/bin/env python3
"""Once around on the spot, with a photo in every direction, for his map, until he sees again what he saw at first.

He goes around in ultra creep (creep.py) in one turn without stopping, at speed setting 0 with the least stick that moves him: so slowly that the
pictures are clear, and neither the brake nor a stop shakes the cameras. Nothing makes him pause: not a photo that fits badly, not a dim room, not
a map that can't keep up. On the way he films: a picture of every camera every FINE degrees, and of those the sharpest in every GAP degrees is put on the map
by a thread of its own, in its own time; what is left of them when he has turned is done then. Neighbouring photos show much of the same, so they can be
fitted together. How far it was from one to the next is told by the two photos (stitch.spun). The first one is known again at the end,
which closes the circle, and stitch.py spreads what was off over all of them.

A person starts it, for the place where he stands. Care is taken as in drive_to.py: nothing may stand where his body sweeps, as far
as he knows it, every command lives for a moment only, and whatever ends a plan ends this. Test: test_around.py. Python 3.6
"""
import collections
import math
import threading
import time

import creep
import drive_to
import near
import planner
import robot_service
import scans
import simulator
import stitch

STAND_S = 1.3               # after he has come to rest, before he looks: the picture must be from then
LOOK_S = 120.0              # so long a look may take on a busy TX1
AGAIN = 180.0               # degrees by his own reckoning, before the first photo can come into view again
WIDE = 100.0                # degrees that his count may be off when he sees again what he saw at first: the photos know better
MOST = 420.0                # and here he gives up on it
NEAR = 4.0                  # degrees: that is the direction he began with
WORLD_S = 0.05
LOST = "I turned all the way around, but didn't recognize where I began. The photos are on my map, only less certain how they belong together."
DEBUG = False
ROOM_M = 0.4                # ahead of him, to find out how slowly he can drive
GAP = 8.0                   # degrees from one photo on the map to the next. His cameras see 60
FINE = 1.5                  # degrees between the pictures that he takes, of which the sharpest goes on the map
DARK_S = 8.0                    # and so long without any picture from his cameras
BLIND_S = 25.0              # so long he turns on without seeing whether he does
LATE_S = 1.0                # when steering is held up for so long, the map waits until he has turned
LATER_S = 180.0             # and one of those that are left while he is driven
MAP_S = 60.0                # so long one may take
BAD = 3                     # so many in a row that can't be used


class Around(object):
    def __init__(self, service, world, tell=None, obstacles=None, clock=time.monotonic):
        """service, world: as in drive_to.py. tell(text): how it ended. obstacles() -> (things, where he is)"""
        self.service, self.world, self.tell, self._clock = service, world, tell or (lambda t: None), clock
        self.obstacles = obstacles or (lambda: drive_to.DRIVE._obstacles())
        self._lock = threading.Lock()
        self._token, self.note, self.stops = None, "", 0
        self.ended = -1e9
        self.blind = ""                         # why he got no photo
        self.later = 0                          # photos of a round that has ended, which still go on the map
        self._late = None                       # the one of them that he is at
        self.closed = False                     # whether he saw his first view again

    def busy(self):
        return self._token is not None

    def start(self, what="around"):
        """what: "around", or "creep": only find out how slowly he can turn. Returns what is wrong, or None."""
        svc, w = self.service(), self.world()
        if svc is None or w is None or w.stitch is None:
            return "His map or the robot base is not running."
        if self.busy():
            return "He is already at it."
        if what == "around" and not w.m["mapping"] and w.placed():
            return "He may not add to this map now. Turn that on under His map first."
        why = svc.why_blocked() or self._in_the_way(360.0)
        if why:
            print("[around] refused: %s" % why)
            return why
        res = svc.begin_way("Turning once around, with photos" if what == "around" else "Finding out how slowly he can turn")
        if not res["ok"]:
            return res["error"]
        with self._lock:
            self._token, self.stops, self.closed, self.note = res["token"], 0, False, "He looks at where he begins." if what == "around" else "He finds out how slowly he can turn."
        t = threading.Thread(target=self._run, args=(res["token"], what), name="around")
        t.daemon = True
        t.start()
        return None

    def stop(self):
        with self._lock:
            token, self._token = self._token, None
            if token:
                self.note, self.ended = self._short(), self._clock()
        svc = self.service()
        if token and svc is not None:
            svc.end_way(token)

    def _short(self):
        return "Stopped after %s." % self._photos() if self.stops else "Stopped."

    def _photos(self):
        return "%d photo%s" % (self.stops, "" if self.stops == 1 else "s")

    def show(self):
        """For the page, like the way to a spot."""
        return {"state": "going" if self.busy() else "", "note": self.note, "way": [], "name": "around"}

    # ------------------------------------------------------------- the round

    def _in_the_way(self, degrees):
        """What his body would touch when he turns so far, in words, or None."""
        things, pose = self.obstacles()
        if not self.world().trusted():          # the map may be about another place, but not what he measured around him
            things = [t for t in things if t["name"] == "something" and t.get("by") != "map"]
        n = max(1, int(math.ceil(abs(degrees) / 90.0)))
        hits = []
        for t in things:
            space = planner.Space(simulator.shape(), [t], pose)
            if not all(space.turns(pose[0], pose[1], pose[2] + math.radians(degrees) * k / n, pose[2] + math.radians(degrees) * (k + 1) / n) for k in range(n)):
                hits.append(t)
        if not hits:
            return None
        t = next((h for h in hits if h["name"] != "something"), None) or min(hits, key=lambda h: math.hypot(h["x"] - pose[0], h["y"] - pose[1]))
        where = ""
        if t["name"] == "something":
            r, f = stitch.sub(pose, (t["x"], t["y"], 0.0))[:2]
            a = int(round(math.degrees(math.atan2(r, f)) / 45.0)) % 8
            where = " %s, by %s" % (near.SIDES[a].replace(" me", " him"), {"laser": "his laser scanner", "cameras": "his cameras", "map": "what he saw there earlier"}.get(t.get("by"), "his map"))
        return "He has no room to turn here: %s is too close%s. Move him or it a little." % (t["name"], where)

    def _run(self, token, what):
        svc, w = self.service(), self.world()
        note = ""
        try:
            note = self._go(svc, w, token) if what == "around" else self._find(svc, w, token)
        except creep.Ended as e:
            note = str(e) or self._ended(svc, token)
        except Exception as e:
            print("[around] %r" % e)
            note = "Something went wrong, so I stopped: %s" % str(e)[:100]
        finally:
            if w.survey is not self._late:      # those that are left when somebody takes over are already on their way
                w.survey = None
            w.motion.creep = None
            svc.end_way(token)
            with self._lock:
                mine = self._token == token
                if mine:
                    self._token, self.ended = None, self._clock()
                    self.note = note or self._short()
        print("[around] over: %s" % (note or self.note))
        if mine and note:                       # without one a person stopped him
            self.tell(note)

    def _ended(self, svc, token):
        why = svc.why_ended(token)
        return ("I stopped after %s. %s" % (self._photos(), why) if self.stops else "I stopped. %s" % why) if why else ""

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
            if self._clock() > end - LOOK_S + 4.0:
                self.note = "Before he turns he needs a first photo on his map. " + (("Still busy with: %s. " % w.doing) if getattr(w, "doing", "") else "") + "He begins as soon as it is done, or says after two minutes that it didn't work."
            time.sleep(WORLD_S)
        if not job["seen"]:
            self.blind = "The photo could not be used (%s)." % (job.get("error") or "no reason known")
        return job["seen"]

    # ------------------------------------------------------------- creeping

    def _push(self, svc, token, stick):
        return self._token == token and svc.steer(token, 0.0, stick, 0, robot_service.CREEP_S)

    def _find(self, svc, w, token):
        """Find out how slowly he can turn. What came of it, in words; creep.Ended if nothing did."""
        def feel(rate):
            w.motion.creep = math.radians(abs(rate))

        def say(text):
            self.note = text
        begin = []

        def may():
            why = svc.not_arriving()
            return "I stopped, because %s." % why if why else self._too_close(15.0)

        def straight(stick):
            w.motion.creep = None
            x, y, _ = w._pose()
            begin[:] = begin or [x, y]
            why = svc.not_arriving()
            if why:
                return why + "."
            if math.hypot(x - begin[0], y - begin[1]) > creep.FAR_M:
                return "he had gone far enough and hadn't seen it."
            if stick and drive_to.DRIVE is not None:
                room, free = drive_to.DRIVE._room(stick < 0)
                if room < ROOM_M or stick < 0 and free < 0.2 and not w.watches_back():
                    return "there is no room %s him." % ("behind" if stick < 0 else "in front of") if room < ROOM_M else "he can't see behind him."
            return None if self._token == token and svc.steer(token, stick, 0.0, 0, robot_service.CREEP_S) else ""
        w.survey = {"seen": {}, "done": True, "round": []}         # no photos for the map meanwhile
        w.motion.creep = 0.0
        try:
            return "Done. " + creep.words(creep.find(lambda stick: self._push(svc, token, stick), w.front, say, may, feel, self._clock, straight, svc.note, self._senses(w)))
        finally:
            w.motion.creep = None

    def _senses(self, w):
        return creep.Senses(w.looks() if w.looks else [("camera", w.front, simulator.mount())], w.rider, self._clock, w.felt)

    def _why_blind(self, drift):
        """What to say when he turns and can't tell whether he does. That it is too dark only if it is."""
        print("[around] blind. " + drift.words())
        if drift.silent() > DARK_S / 2:
            return "I stopped after %s: for %d seconds no camera has given me a new picture. That is not the light, the cameras stopped sending. Is a USB plug loose, or the hub short of power?" % (
                self._photos(), drift.silent())
        if drift.plain():
            return "I stopped after %s: there is too little to see here for me to tell whether I turn. More light would help." % self._photos()
        return "I stopped after %s: my cameras send pictures, but too few or too smeared ones to tell whether I turn (%s)." % (self._photos(), drift.words())

    def _too_close(self, degrees):
        why = self._in_the_way(degrees)
        return "I stopped, because something is too close for me to turn any further." if why else None

    def _creep(self, svc, w, token, where, had, first):
        """The round, in one turn. What came of it, or None if it was ended."""
        gears = creep.known()
        least, rate = gears["ultra"]["stick"], gears["ultra"]["rate"]
        most = min(1.0, max(gears["creep"]["stick"] + 0.1, 1.5 * gears["creep"]["stick"]))         # where the floor needs more
        low = least                             # less than this let him stand on the way
        drift, waiting, over = self._senses(w), collections.deque(), threading.Event()
        got = {"turned": 0.0, "last": first, "at": 0.0, "bad": 0, "why": None, "closed": False, "wait": False}

        by_photo, by_eye = [], []

        def put():
            """Puts what waits on the map, one after the other, and watches for the place where he began."""
            while not over.is_set():
                if not waiting or got["wait"]:
                    time.sleep(0.03)
                    continue
                at, snap = waiting[0]
                job = w.survey = {"seen": {}, "done": False, "round": self._round, "snap": snap}
                end = self._clock() + MAP_S
                while not job["done"] and not over.is_set() and self._clock() < end:
                    time.sleep(0.02)
                if over.is_set():
                    return
                if not job["done"] or job.get("error") or not job["seen"]:
                    got["bad"] += 1             # one less: its neighbours show the same
                    if got["bad"] >= BAD:
                        got["why"] = "I stopped after %s, because %s." % (self._photos(), "the map was busy with something else" if not job["done"] else
                                                                                "the last ones could not be used (%s)" % (job.get("error") or "no reason known"))
                        return
                    waiting.popleft()
                    continue
                now, told = job["seen"], at - got["at"]
                self.stops += 1
                seen = self._between(w, got["last"], now, told=told)
                got["bad"] = 0
                got["turned"] += told if seen is None else seen
                got["last"], got["at"] = now, at
                if DEBUG:
                    print("[around] photo %d at %.1f, turned %s, %d wait" % (self.stops, at, seen, len(waiting)))
                if got["turned"] > AGAIN:
                    past = self._between(w, first, now, stitch.ALIKE)
                    if past is not None and abs(got["turned"] - 360 - past) < WIDE and self._again(by_photo, got["turned"], past):
                        got["closed"] = True
                waiting.popleft()
        t = threading.Thread(target=put, name="around photos")
        t.daemon = True
        t.start()
        stick, pushed, looked, compared, taken, window, best = least, self._clock(), 0.0, 0.0, 0.0, 0.0, None
        begin, unseen, dark, last, turned, filmed = 0.0, 0.0, None, self._clock(), 0.0, False
        since = before = 0
        feeling = w.motion
        feeling.creep = 0.0
        rider = w.rider
        start = rider.view() if rider is not None else None
        whole = rider.breaks if start else None
        self.check, tips = "", rider.tips if rider is not None else 0
        counts = [(name, g, g.total, g.breaks) for name, g, there in (("the laser scanner", rider, bool(start)), ("the motion sensor", w.felt, w.felt is not None and w.felt.live())) if there]
        try:
            while True:
                now = self._clock()
                if got["why"]:
                    return got["why"]
                if w.m["map"] != where:
                    return "I stopped, because another map was opened."
                if not self._push(svc, token, 0.0 if filmed else stick):
                    return None
                if filmed:
                    if not waiting:
                        self.closed = got["closed"]
                        break
                    self.note = self._left(len(waiting), self.stops - before, now - since)
                    time.sleep(WORLD_S)
                    continue
                if now - last > LATE_S and not got["wait"]:
                    got["wait"] = True
                    print("[around] steering was held up for %.1f s: the map waits until he has turned" % (now - last))
                drift.feed()
                if drift.silent() > DARK_S:     # he turns to take photos
                    return self._why_blind(drift)
                if drift.blind:                 # he goes on as fast as he usually does
                    unseen += rate * (now - last)
                    dark = now if dark is None else dark
                    if now - dark > BLIND_S:
                        return self._why_blind(drift)
                else:
                    dark = None
                last, turned = now, drift.total + unseen
                feeling.creep = math.radians(abs(drift.rate()) if not drift.blind else rate)
                self.note = "Turning slowly without stopping: %d of 360 degrees, %d photos on the map, %d waiting." % (min(360, max(0, turned)), self.stops, len(waiting))
                if now - looked > 0.5:
                    looked, why = now, svc.not_arriving()
                    if why:
                        return "I stopped after %s, because %s." % (self._photos(), why)
                    if self._too_close(15.0):
                        return "I stopped after %s: something is too close for me to turn any further." % self._photos()
                if turned - taken >= FINE:
                    snap, taken = w.snap(), turned
                    if snap is not None:        # a blurred picture makes a smaller file
                        size = len(snap["shots"]), sum(len(s[0]) for s in snap["shots"])
                        best = (size, turned, snap) if best is None or size > best[0] else best
                if turned > AGAIN and now - compared > 1.0:
                    counted = [g.total for _, g, _, _ in counts]        # before he compares, which takes a while
                    compared, past = now, self._past(w, first)
                    if past is not None and abs(turned - 360 - past) < WIDE and self._again(by_eye, turned, past):
                        self._compare(360 + past, counts, counted)
                        got["closed"] = True
                    got["closed"] = got["closed"] or turned > 359 and self._known_again(w, start, whole)
                    filmed = got["closed"] or turned > MOST
                if best is not None and (turned - window >= GAP or filmed):
                    waiting.append(best[1:])
                    window, best = turned, None
                if filmed:
                    snap = w.snap()             # and one that shows what the first one did
                    if snap is not None:
                        waiting.append((turned, snap))
                    got["wait"] = False
                    since, before = self._clock(), self.stops
                    feeling.creep = None
                    continue
                if drift.total - begin > creep.MOVED or drift.blind:
                    begin, pushed = drift.total, now
                elif now - pushed > creep.WAIT_S:               # the picture hasn't changed: a little more
                    if stick >= most:
                        return "I stopped: I'm told to turn and hardly move. Is something blocking my wheels?"
                    stick, pushed = min(most, stick + creep.STEP), now
                    if begin > 1.0:
                        low = stick
                if not gears.get("set") and stick > low and drift.over(1.0)[1] > 0.8 and drift.rate(1.0) > 1.4 * rate + 1.0:
                    stick = max(low, stick - creep.STEP / 4)       # another floor, or a fuller battery
                time.sleep(WORLD_S)
        finally:
            over.set()
            t.join(2.0)
            feeling.creep = None
            if waiting and not got["why"] and w.m["map"] == where:
                self._leave(w, list(waiting), where)
        n = sum(v.n not in had for v in w.stitch.views)
        if self.closed:
            if rider is not None and rider.tips != tips:
                return self._closed(w, n) + " On the way I found out that my laser scanner is tipped, so the first photos lie a little wrong. Start this map over and let me turn once more: then all of them fit."
            return self._closed(w, n) + self.check
        return LOST

    def _leave(self, w, waiting, where):
        """The round has ended, or somebody took over. What he had photographed by then still goes on the map: each photo knows where it was
        taken, so he may drive meanwhile. If he loses his place on the way they wait until he has found it again."""
        def put():
            tried = 0
            try:
                while waiting and w.m["map"] == where and not w._stop.is_set():
                    self.later = w.waiting = len(waiting)
                    if self.busy() or w.survey is not None or not w.placed():
                        time.sleep(0.1)
                        continue
                    job = self._late = w.survey = {"seen": {}, "done": False, "round": round_, "snap": waiting[0][1]}
                    till = self._clock() + LATER_S
                    while not job["done"] and self._clock() < till and w.survey is job:
                        time.sleep(0.05)
                    if w.survey is job:
                        w.survey = None
                    tried += 1
                    if job["done"] and (w.placed() or job["round"] and any(v is not None and v.n in job["round"] for v in job["seen"].values())) or tried >= BAD:
                        if not job["done"] or job.get("error"):
                            print("[around] a photo was left out: %s" % (job.get("error") or "it took too long"))
                        waiting.pop(0)
                        tried = 0
            finally:
                self.later, w.waiting, self._late = 0, 0, None
        round_ = self._round
        t = threading.Thread(target=put, name="around later")
        t.daemon = True
        t.start()

    @staticmethod
    def _left(n, done, took):
        """What he says while he stands and puts on the map what he took."""
        out = "He has turned once around. Now he puts the photos on the map by himself: %d to go" % n
        if done < 2:
            return out + "."
        left = took / done * n
        return out + (", about %d minute%s." % (round(left / 60), "" if round(left / 60) == 1 else "s") if left > 50 else ", less than a minute.")

    def _compare(self, really, counts, counted):
        """What he sees again of the first photo tells how far he has really turned. That is a test for all who only count along."""
        said = ["%s counted %.1f\u00b0" % (name, math.degrees(at - begin)) if g.breaks == breaks else "%s lost count" % name for (name, g, begin, breaks), at in zip(counts, counted)]
        for (name, g, begin, breaks), at in zip(counts, counted):
            if hasattr(g, "round") and g.breaks == breaks:
                g.round(math.radians(really), at - begin)
        self.check = " By the photos he turned %.1f\u00b0; %s." % (really, " and ".join(said)) if said else ""

    @staticmethod
    def _again(seen, turned, past):
        """Whether he is back where he began: past degrees to the right of it by what he sees. That must have moved through the picture as
        far as he turned since an earlier look. His own arm looks like the first photo, too, but stays where it is."""
        seen.append((turned, past))
        return past >= -NEAR and any(turned - t >= 4.0 and abs((past - p) - (turned - t)) < 1.5 + 0.25 * (turned - t) for t, p in seen)

    @staticmethod
    def _known_again(w, start, whole):
        """After all of 360 degrees: whether the laser scanner, which has followed him without a gap or knows the shape of the room again, says so too."""
        now = w.rider.view() if start and w.rider is not None else None
        if now is None:
            return False
        return w.rider.breaks == whole or scans.match(start[0], now[0], (0.0, 0.0, 0.0), 0.2, 0.15) is not None

    def _past(self, w, first):
        """How many degrees he now looks to the right of where he began, or None if he doesn't see that.
        Never more than two pictures at a time, since he steers meanwhile: of three cameras the one behind and the one at the floor take turns."""
        now = {stitch.UP if s[3] else s[2]: s for s in (w.raw() if w.raw else [])}
        self._turn_of = turn = not getattr(self, "_turn_of", False)
        order = ([stitch.UP, True] if turn else [stitch.UP, False]) if len(now) > 2 else [stitch.UP, False, True]
        for img, stuck, back, cam in [now[k] for k in order if k in now]:
            if (stitch.UP if cam else back) in first:
                got = w.stitch.spun(first[stitch.UP if cam else back], w.stitch.look(img, back, None, stuck, quick=True, cam=cam))
                if got and got[1] >= stitch.ALIKE:
                    return math.degrees(got[0])
        return None

    @staticmethod
    def _closed(w, n):
        return "Done: I turned once around and see again what I saw at first. %s" % (
            "%d new photos are on my map." % n if n else "I had photos of all of this already." if w.placed() else "But I don't know where on my map this is.")

    # ------------------------------------------------------------- the round

    def _go(self, svc, w, token):
        where = w.m["map"]
        self._round = []
        w.survey = {"seen": {}, "done": True, "round": self._round}        # until he stands he takes no photos
        had = set(v.n for v in w.stitch.views)
        first = self._look(svc, w, token)
        if first and w.placed() and not any(v.n not in had for v in w.stitch.views) and w.m["mapping"]:
            first = self._look(svc, w, token) or first      # he has only just found out where he is
        if first is None:
            return self._ended(svc, token)
        if not first:
            return "I didn't turn, because I got no photo to begin with. %s" % self.blind
        self.stops = 1
        if w.front() is None:
            return "I didn't turn, because no camera gives me a picture."
        got = self._creep(svc, w, token, where, had, first)
        return self._ended(svc, token) if got is None else got

    @staticmethod
    def _between(w, a, b, least=20, told=None):
        """How many degrees he turned to the right between two looks, by the photos, or None. The camera in front knows better:
        it sits above his axle, and the other one sees more of himself. So does his face camera, and it sees far things where the one in front
        may look at bare floor: of these two the one counts that finds more.
        told: how far it was by what he saw on the way. What says something else is a wrong match, or his own arm before a plain wall."""
        about = (math.radians(told), 0.05 + 0.15 * abs(math.radians(told))) if told is not None else None
        def by(cam):
            got = w.stitch.spun(a[cam], b[cam], None, about) if a.get(cam) is not None and b.get(cam) is not None else None
            return got if got and got[1] >= least else None
        ahead = [g for g in (by(False), by(stitch.UP)) if g]
        got = max(ahead, key=lambda g: g[1]) if ahead else by(True)
        return math.degrees(got[0]) if got else None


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
