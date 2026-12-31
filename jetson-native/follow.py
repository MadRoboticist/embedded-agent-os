#!/usr/bin/env python3
"""Going after the person he follows. people_track.py says who that is and where they stand, this one drives.

He keeps APART from them, or what he was told ("follow me at 8 feet"), measured from his front. In these ways he is careful:
  - he drives only while he sees them and is sure that it is them. Not seen for SEEN_S, or two people who could be the one: he stands at once
  - he goes where they walked, not straight at them: that floor was just walked on. But never so far aside that he would lose them from his picture
  - nobody whom he sees is closer than NEAR_M ahead of him, and nothing else closer than THING_M: with more he would get around no corner in a
    hall. He slows down before either. And no part of him comes too close to anything in a turn (drive_to._close_call)
  - around a corner the way that they walked counts as the distance, so that he gets there before he loses sight of them. LEAST always stays
  - when nothing measures how far he goes, he goes straight to them by each new picture, and only with a floor camera that sees what is ahead
  - without a fresh picture of the floor ahead (floor_cam.py) he doesn't go forward
  - he never backs up to keep his distance
  - out of sight he turns once toward the side where they went, and then waits. He never drives on to look for somebody
  - only speed setting 0, about a foot a second at most. If they get far ahead he asks them to wait
  - every way of stopping or taking over that ends a drive ends this too, and then he stops following
Where somebody walked his cameras remember for a while that something stood. That is no obstacle, unless it was seen there again after they had left.
He can't see stairs or a drop. How he pushes the stick, and what his brake needs, is as in drive_to.py. Test: test_follow.py
"""
import math
import threading
import time

import creep
import drive_to
import pid
import planner
import simulator
import stitch

FOOT = 0.3048
APART = 5 * FOOT
LEAST, MOST = 4 * FOOT, 12 * FOOT
NEAR_M, THING_M = 3 * FOOT, 1.5 * FOOT
SLACK = 0.3                 # he sets off when they are so much farther away than he keeps
SEEN_S, LATEST_S = 1.0, 1.8 # not seen for so long he stands. The second when each look at a picture takes a busy TX1 long
VIEW = 0.42                 # radians: they stay so close to the middle of his picture
FACES = 0.22, 0.08            # standing he turns to them when they are more than the first aside, until less than the second
FIRST_TURN = 0.7            # more than this aside he turns before he goes
AHEAD_M = 0.7               # he aims at a place of theirs so far ahead
SLOWEST = 0.45              # of the stick: with less his brake takes very long
START, TURN = 0.5, 0.7        # of the stick from a stop, going and turning: they walk on while his brake opens, see simulator.opens_s
OPEN_S = 1.0                # sooner after a push begins his shaking isn't rolling
SEARCH = 1.3                # radians
SEARCH_S = 12.0
GHOST_M, GHOST_S, GHOSTS_S = 0.45, 1.5, 300.0
WAIT_M = 2.2                # so much too far ahead: he asks them to wait
AGAIN_S = 25.0              # and says such things no more often than that
HELD_S = 5.0
BESIDE = 0.45               # something so close to the straight line to them: they are about to go around a corner
WIDE = 0.25                 # half of a person


def words(m):
    f = m / FOOT
    return "%d feet" % round(f) if abs(f - round(f)) < 0.05 else "%.1f feet" % f


def apart(m):
    """A distance that he keeps, from one that he was told."""
    return max(LEAST, min(MOST, m))


class Chase(drive_to.DriveTo):
    """who: () -> people_track.Follow, whose .now says where they are. tell(text): he says something by himself."""

    def __init__(self, service, world, who, tell, clock=time.monotonic):
        drive_to.DriveTo.__init__(self, service, world, clock)
        self.who, self.tell, self.keep, self._last = who, tell, APART, None
        self._reset()

    def _reset(self):
        self.trail, self.ghosts, self.seen_at, self._say, self._told = [], [], {}, [], {}
        self.walks = self.faces = self.lost = False
        self.takes, self.fresh = 0.3, SEEN_S            # from one look at a picture to the next; how old it may be
        self.gap = 0.0                  # straight to them
        self.at, self.turns_to, self.hold, self.shut, self.doing = None, None, None, None, None
        self.going, self.turning = pid.Speed(), pid.Speed()
        self.rolled_at, self.pushed, self.late, self.blind, self.told_at, self.unmeasured = None, None, None, 0.0, 0.0, False
        self.moved_at = self.line = self.began = self._clock()
        self.rounds, self.gave, self._seen, self.waits = 0, (0.0, 0.0, 0), None, ""

    # --------------------------------------------------------- orders

    def begin(self, keep=None):
        """None, or why he can't drive now."""
        self.stop()
        w, svc = self.world(), self.service()
        if w is None or svc is None:
            return "the robot base is turned off"
        why = svc.why_blocked()
        res = svc.begin_way("Following somebody") if not why else {"ok": False, "error": why}
        if not res["ok"]:
            return res["error"]
        with self._lock:
            self._reset()
            self.keep, self.free, self._last = apart(keep or APART), True, None
            self._token, self.state, self.name = res["token"], "going", "whom he follows"
            self._thread = self._begin(res["token"])
        return None

    def _begin(self, token):
        t = threading.Thread(target=self._run, args=(token,), name="follow", daemon=True)
        t.start()
        return t

    def drives(self):
        return self.state == "going"

    def pushes(self):
        """Whether he moves now, or is about to."""
        return self.state == "going" and self.pushed is not None

    def stop(self, note="Stopped."):
        if threading.current_thread() is self._thread:
            self._last = note                       # it ended by itself
        drive_to.DriveTo.stop(self, note)

    def _run(self, token):
        drive_to.DriveTo._run(self, token)
        note, self._last = self._last, None
        f = self.who()
        if note is not None and f is not None and f.on:
            f.end(note)
            self.tell("I don't follow you any more. " + note if note != "Stopped." else "Stopped. I don't follow you any more.")

    # --------------------------------------------------------- beside the driving

    def _look(self, token, over):
        """What stands around him, again and again, and what he has to say: neither may hold up the steering."""
        while not over.is_set():
            began = self._clock()
            try:
                self._look_once()
                while self._say:
                    self.tell(self._say.pop(0))
            except Exception as e:
                print("[follow] look: %r" % e)
            over.wait(max(0.05, drive_to.LOOK_S - (self._clock() - began)))

    def _look_once(self):
        w, began = self.world(), self._clock()
        with w._lock:
            some, odo = self._around(), tuple(w.odo)
        self._seen = {"at": began, "odo": odo, "some": stitch.np.array(some, float).reshape(-1, 3), "floor": (self._floor(False), self._floor(True)), "map": [], "free": True}

    def _around(self):
        w = self.world()
        with w._lock:
            close, beam, pose = w.near.spots(), [p for p in w.near.things(w.laser()) if p[2] is None], self._here()
            close = self._real(w.near, close)
        return self._sharper(close, beam, pose) + [(r, f, 0.0) for r, f, _ in beam]

    def _real(self, near, spots):
        """Without what was only somebody who walked by: last seen there while a person was there."""
        np, now = stitch.np, near._clock()
        self.ghosts = [g for g in self.ghosts if now - g[0] < GHOSTS_S]
        if not self.ghosts or not spots:
            return spots
        g, out = np.array(self.ghosts, float), []
        # Only where they were seen to have walked on. Whom he lost sight of may still stand there, right in front of him
        now_at = np.array([self.seen_at[k] for k in g[:, 3].astype(int)])
        g = g[np.hypot(g[:, 1] - now_at[:, 0], g[:, 2] - now_at[:, 1]) > GHOST_M + 0.2]
        if not len(g):
            return spots
        for p in spots:
            x, y = near._at(p[0], p[1])
            when = [near.stands[c][2] for c in (near._cell(x, y),) if c in near.stands] + [v[2] for v in near.low.values() if abs(v[3] - x) + abs(v[4] - y) < 0.02]
            if not when or not ((np.hypot(g[:, 1] - x, g[:, 2] - y) < GHOST_M) & (np.abs(g[:, 0] - max(when)) < GHOST_S)).any():
                out.append(p)
        return out

    def _floor_seen(self):
        cam = self.world().floor_cam
        return cam is not None and cam.on() and not self._shut()

    def _crept(self, now, got):
        """How much nearer than he believes they may be by now, while nothing measures how far he goes."""
        if not self.unmeasured or got is None:
            return 0.0
        return self.gave[0] * simulator.pace(0) * simulator.size("speed") * min(LATEST_S, max(0.0, now - got["last"]))

    def _note(self, now, odo):
        """Where everybody is, from the newest picture."""
        got = self.who().now if self.who() is not None else None
        if got is None or got["at"] == self.at:
            return got
        if self.at is not None:
            self.takes += 0.3 * (min(3.0, got["at"] - self.at) - self.takes)
            self.fresh = max(SEEN_S, min(LATEST_S, 1.6 * self.takes))
        self.at, w = got["at"], self.world()
        near = w.near
        for x, y, who in list(got["others"]) + ([tuple(got["place"]) + (got["id"],)] if got["last"] == got["at"] else []):
            r, f = stitch.sub(odo, (x, y, 0.0))[:2]
            self.seen_at[who] = near._at(r, f)
            self.ghosts.append((near._clock(),) + self.seen_at[who] + (who,))
        del self.ghosts[:-1500]
        if got["place"] and got["sure"] and now - got["last"] < self.fresh:
            p = got["place"]
            if not self.trail or math.hypot(p[0] - self.trail[-1][0], p[1] - self.trail[-1][1]) > 0.2:
                near_by = [k for k, q in enumerate(self.trail[:-3]) if math.hypot(p[0] - q[0], p[1] - q[1]) < 0.4]
                if near_by:
                    del self.trail[near_by[0]:]         # they came back to where they had been
                self.trail.append(p)
        return got

    def _once(self, what, text, now):
        if now - self._told.get(what, -1e9) > AGAIN_S:
            self._told[what] = now
            self._say.append(text)

    # --------------------------------------------------------- where to

    def _along(self, odo, p, r, f, some):
        """How far it is to them by the way that they walked, if something stands beside the straight line. Else 0."""
        np, far = stitch.np, math.hypot(r, f)
        if not len(some) or far < 0.8 or not self.trail:
            return 0.0
        along, across = (some[:, 0] * r + some[:, 1] * f) / far, np.abs(some[:, 0] * f - some[:, 1] * r) / far
        if not ((along > 0.5) & (along < far - 0.5) & (across < BESIDE)).any():
            return 0.0
        way = [odo[:2]] + self.trail + [p]
        return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(way, way[1:])) - simulator.shape()[0]

    def _aim(self, now, odo, got, some):
        """(forward, turn) as parts of the stick, before anything around him is looked at. top, full: what the whole stick gives."""
        front, turn = simulator.shape()[0], simulator.pace(0) * math.radians(simulator.size("turn"))
        self.waits = ""
        if got is None or not got["sure"] or got["place"] is None:
            self.walks = self.faces = False
            self.turns_to, self.lost = None, False
            self.waits = "I stand until I know who it is."
            return 0.0, 0.0
        p = got["place"]
        r, f = stitch.sub(odo, (p[0], p[1], 0.0))[:2]
        off, gap = math.atan2(r, f), math.hypot(r, f) - front - self._crept(now, got)
        if self.unmeasured:
            self.trail = []                         # where that was from here he can't tell: straight to them
        if now - got["last"] > self.fresh:
            self.walks = self.faces = False
            return 0.0, self._search(now, odo, got, turn)
        self.turns_to, self.lost = None, False
        straight = self.gap = gap
        if gap > LEAST:
            gap = max(gap, min(gap + 1.5, self._along(odo, p, r, f, some)))
        if gap > self.keep + SLACK:
            self.walks = True
        elif gap <= self.keep:
            self.walks = False
        if straight > self.keep + WAIT_M:
            self._once("wait", "Wait for me, please. I can't go that fast.", now)
        while self.trail:
            a, b = stitch.sub(odo, (self.trail[0][0], self.trail[0][1], 0.0))[:2]
            if math.hypot(a, b) >= AHEAD_M and b > 0:
                break
            self.trail.pop(0)
        if self.walks:
            self.faces = False
            to = self.trail[0] if self.trail else p
            a, b = stitch.sub(odo, (to[0], to[1], 0.0))[:2]
            way = max(off - VIEW, min(off + VIEW, math.atan2(a, b)))
            if abs(way) > FIRST_TURN:
                return 0.0, planner._gently(way, turn, 0.06)
            top = simulator.pace(0) * simulator.size("speed")
            return max(SLOWEST, min(1.0, 0.9 * (gap - self.keep) / top)), max(-0.6, min(0.6, planner._gently(way, turn, 0.0)))
        self.faces = abs(off) > FACES[self.faces]
        return 0.0, math.copysign(max(TURN, abs(planner._gently(off, turn, 0.06))), off) if self.faces else 0.0

    def _search(self, now, odo, got, turn):
        """They are out of sight: once toward the side where they went."""
        self.waits = "I stand until I see you again."
        if self.lost:
            return 0.0                              # he has looked already
        if self.turns_to is None:
            if now - got["last"] < self.fresh + 0.7:
                return 0.0
            p, v = got["place"], got["speed"]
            r, f = stitch.sub(odo, (p[0] + v[0], p[1] + v[1], 0.0))[:2]
            off = math.atan2(r, f)
            if abs(off) < 0.12:                     # hidden straight ahead of him: turning would not help
                self.lost = True
            self.turns_to = planner.turned(odo[2] + math.copysign(max(SEARCH, abs(off)), off)), math.copysign(1.0, off), now
        to, sign, since = self.turns_to
        left = planner.turned(to - odo[2]) * sign
        if self.lost or left < 0.1 or now - since > SEARCH_S:
            self.lost = True
            self._once("lost", "I lost sight of you, so I wait here. Please step in front of me.", now)
            return 0.0
        return sign * 0.8

    # --------------------------------------------------------- driving

    def _drive(self, token, watch):
        due = self._clock()
        while True:
            time.sleep(max(0.0, due - self._clock()))
            due = max(due + drive_to.STEP_S, self._clock() + drive_to.STEP_S / 2)
            with self._lock:
                if self._token != token:
                    return "Stopped."
            note = self._step(token, watch)
            if note is not None:
                return note

    def _stand(self, token):
        """The stick to rest. None, or why it is over."""
        self.going.rest(), self.turning.rest()
        self.gave, self.pushed, self.doing = (0.0, 0.0, 0), None, None
        self.moved_at = self._clock()
        return None if self.service().steer(token, 0.0, 0.0) else self._ended(self.service(), token)

    def _step(self, token, watch):
        """One round. None: go on, else why it is over."""
        svc, w, now = self.service(), self.world(), self._clock()
        self.rounds += 1
        self.rate = self.rounds / max(1.0, now - self.began)
        here, seen = w.now, self._seen
        if here is None or seen is None or now - here["at"] > drive_to.PLACE_S or now - seen["at"] > drive_to.OLD_S:
            self.late = self.late or now
            if now - self.late > drive_to.GONE_S:
                return self._stand(token) or "My computer is too slow now to see where I drive."
            return self._stand(token)
        self.late, odo = None, here["odo"]
        dial0, top = simulator.pace(0), simulator.pace(0) * simulator.size("speed")
        turn = dial0 * math.radians(simulator.size("turn"))

        rolls, spun = watch.rolls(), False
        if self.told_at == 0.0:
            self.turned, self.told_at = w.steering.turn, now
        if abs(w.steering.turn - self.turned) > 0.03:
            self.turned, spun = w.steering.turn, True
        if rolls and (self.gave[0] or self.rolled_at is not None) or spun:
            self.moved_at = self.rolled_at = now
        elif self.rolled_at is not None and now - self.rolled_at > 1.5:
            self.rolled_at = None
        # Nothing measures how far he goes, which is often so on bare concrete. Then he goes by what he sees of them and of the floor
        self.unmeasured = rolls is None and self.gave[0] > 0
        if self.unmeasured and self._floor_seen() and w.felt is not None and w.felt.rolls() and now - self.pushed > OPEN_S:
            self.moved_at = self.rolled_at = now                        # he shakes as he does on his wheels
        if rolls:
            self.blind = 0.0
        elif self.gave[0] and self.pushed is not None and now - self.pushed > drive_to.OPENS_S and rolls is None and not self._floor_seen():
            self.blind += abs(self.gave[0]) * top * min(0.3, now - self.told_at)
        self.told_at = now
        if self.blind > drive_to.BLIND_M:
            return self._stand(token) or "Nothing can tell me how I move here."
        if self.pushed is not None and now - self.moved_at > drive_to.TRIES_S:
            return self._stand(token) or "I push, but I don't move. Is something blocking my wheels?"

        got = self._note(now, odo)
        some = self._now(seen, odo, odo)
        forward, side = self._aim(now, odo, got, some)
        people = [stitch.sub(odo, (x, y, 0.0))[:2] + (WIDE,) for x, y in ([p[:2] for p in got["others"]] + ([got["place"]] if got["place"] else []) if got else [])]
        clear = min(self._stands(False, some) - THING_M, self._stands(False, people) - NEAR_M)          # so far he may go on
        if people:
            some = stitch.np.concatenate([some.reshape(-1, 3), stitch.np.array(people, float)])
        clear -= self._crept(now, got)
        old = drive_to.STOP_S + max(0.0, now - seen["at"] - drive_to.LOOK_S)
        held = None
        if forward and self._shut():
            forward = side = 0.0
            self.waits = "I can't see the floor in front of me, so I wait."
            self.shut = self.shut or now
            if now - self.shut > drive_to.GONE_S:
                self._once("floor", "I can't see the floor in front of me, so I can't come along. " + (w.floor_cam.note or "My floor camera gives no picture."), now)
        elif forward:
            self.shut = None
            if clear <= 0:
                forward, held = 0.0, "ahead of me"
                if abs(side) < drive_to.TURNS:
                    side = 0.0
            else:
                most = min(1.0, clear / old / top + 0.15, max(drive_to.SLOW, seen["floor"][0] / old / 1.5) / top)
                forward = min(forward, most)
                if self.rolled_at is None:
                    side = max(-drive_to.ASIDE, min(drive_to.ASIDE, side))
        hit = self._close_call(forward * top, side * turn, odo, some) if forward or side else None
        if hit is not None and clear > 0 and (self.walks or self.faces and self.gap > LEAST):
            # Straight on he may, or a little away from it, such as past the inner side of a corner
            for f, s in ((forward or SLOWEST, 0.0), (SLOWEST, -math.copysign(0.4, side))):
                f = min(f, clear / old / top + 0.15)
                if self._close_call(f * top, s * turn, odo, some) is None:
                    hit, forward, side = None, f, s
                    break
        if hit is not None:
            held, forward, side = self._where(hit).replace("him", "me").replace("his", "my"), 0.0, 0.0
        if held is None:
            self.hold = None
        else:
            self.hold = self.hold or now
            self.waits = "Something is %s, so I wait." % held
            if now - self.hold > HELD_S:
                self._once("held", "Something is %s, so I can't come along. Please walk around it where I can follow, or move it." % held, now)
        if not forward and not side:
            return self._stand(token)

        doing = bool(forward)
        if doing != self.doing:
            if self.rolled_at is not None:
                (self.going if forward else self.turning).begins(now)
            self.doing = doing
        gear = creep.gears()["least"]
        self.going.saw(now, w.steering.way)
        self.turning.saw(now, w.steering.turn)
        ahead = self.going.stick(now, forward, top, rolls is not None and not w.steering.gaps_now(), gear["forward"] if forward else 0.0, START, 1.0, 1.0)
        across = self.turning.stick(now, side, turn, w.steering.turned() is not None, 0.0 if forward else gear["turn"], TURN, 1.0, 1.0, not forward)
        if forward and self.rolled_at is None:
            across = max(-drive_to.ASIDE, min(drive_to.ASIDE, across))
        self.gave = pid.gear(ahead, across, simulator.pace, 0)
        self.pushed = self.pushed if self.pushed is not None else now
        if ahead:
            watch.sign = 1
        if not svc.steer(token, self.gave[0], self.gave[1], dial=0, life=0.6):
            return self._ended(svc, token)
        if now - self.line >= 1.0:
            self.line = now
            print("[follow] %.0f s | keeps %.1f m | wants %d, %d | stick %d, %d | moves: %s | may go %.1f m | person seen %.1f s ago, look %.1f s old | %.1f steps a second" % (
                now - self.began, self.keep, 100 * forward, 100 * side, 100 * self.gave[0], 100 * self.gave[1], rolls, clear, now - got["last"], now - seen["at"], self.rate))
        return None


CHASE = None


def start(service, world, who, tell):
    global CHASE
    CHASE = Chase(service, world, who, tell)
    return CHASE


def stop():
    if CHASE is not None:
        CHASE.stop()
