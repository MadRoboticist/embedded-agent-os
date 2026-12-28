#!/usr/bin/env python3
"""
"Turn right until you see a motorcycle." He moves and looks at the same time, and stops when he sees it.

What he looks with is the object detector (trt_detector.py): the 80 kinds of things it knows and the ones he was taught.
Guesses of the language model don't stop or start anything here. How he stays careful:
  - he looks first: a detector that doesn't work, or a thing he can't recognize, and he doesn't move at all
  - every command to the wheels lives 0.4 s, 1 s when he creeps, and is only given after a new look. If looking stalls, he stands still
  - one look is not enough: he stops, and it must be there again while he stands (CONFIRM of LOOKS). If not, he goes on
  - turning ends after one full turn, driving after DRIVE_S or where something is ahead, as in drive_to.py
  - anything that ends a plan ends this: "stop", E-stop, a button, the joystick, the Xbox
Python 3.6 compatible. Test: test_seek.py
"""
import math
import threading
import time

import creep
import robot_service
import simulator

SURE, MAYBE = 0.5, 0.4      # how sure the detector must be while he stands, and to stop for a closer look
LOOKS, CONFIRM = 4, 3
TURN_RATE = 25.0            # degrees a second at most, so that the picture isn't smeared
TURN_ALL = 390.0            # degrees, a little more than once around: he may believe that he turned more than he did
TURN_S, DRIVE_S = 45.0, 20.0
SLOW = 0.3                  # metres a second where the floor isn't known
STOP_S, ROOM_M, BLIND_M, STUCK_S = 0.8, 0.25, 0.8, 5.0
CLOSE = 12.0                # percent of the picture beside its middle that count as straight ahead
STALE_S = 1.0
WAIT_S = 45.0               # training ends, and the detector starts, which can take half a minute on a busy TX1


class Seek(object):
    def __init__(self, service, look, tell=None, room=None, world=None, clock=time.monotonic, why=None):
        """look() -> [{"label", "conf", "box": [x, y, w, h] in percent}] from a new picture, or None if he can't look now.
        tell(text): what became of it. room() -> (how far to what stands ahead, how far the floor is known to be free) in metres.
        world() -> awareness.Awareness, for how he really moves."""
        self.why = why or (lambda: "")     # () -> why he can't look
        self.service, self.look, self.tell, self.room, self.world, self._clock = service, look, tell or (lambda t: None), room, world or (lambda: None), clock
        self._lock = threading.Lock()
        self._token, self.note, self.found = None, "", None
        self._close = None          # what fills the view right in front of him

    def busy(self):
        return self._token is not None

    def start(self, do, name, match, speed="creep"):
        """do: "left", "right" or "forward". match(detections) -> those that are it. speed: how far to push the stick, or "creep" or "ultra", see
        creep.py. Returns what to say."""
        svc = self.service()
        way = "Turning %s" % do if do != "forward" else "Driving forward"
        res = svc.begin_way("%s until he sees %s" % (way, name))
        if not res["ok"]:
            return res["error"]
        with self._lock:
            self._token, self.found, self.note = res["token"], None, ""
        t = threading.Thread(target=self._run, args=(res["token"], do, name, match, speed if speed in ("creep", "ultra") else max(0.01, min(1.0, speed))), name="seek")
        t.daemon = True
        t.start()
        return "%s until I see %s. Say \"Twisty stop\" to stop me." % (way, name)

    def _run(self, token, do, name, match, speed):
        svc = self.service()
        try:
            note = self._go(svc, token, do, name, match, speed)
        except Exception as e:
            print("[seek] %r" % e)
            note = "Something went wrong while I was looking for %s, so I stopped: %s" % (name, str(e)[:100])
        svc.end_way(token)
        with self._lock:
            if self._token == token:
                self._token = None
            self.note = note
        if note:
            self.tell(note)

    def _best(self, match, least):
        """(whether he could look, the surest one of them that is sure enough)"""
        seen = self.look()
        if seen is None:
            return False, None
        self._close = next((d["label"] for d in seen if d["conf"] >= SURE and d["box"][1] + d["box"][3] >= 97 and d["box"][3] > 50
                            and 30 < d["box"][0] + d["box"][2] / 2.0 < 70), None)
        hits = [d for d in match(seen) if d["conf"] >= least]
        return True, max(hits, key=lambda d: d["conf"]) if hits else None

    def _ended(self, svc):
        """Somebody ended it. They know, so only a reason of his own is worth saying."""
        why = svc.why_blocked()
        return "I stopped looking. " + why if why else ""

    def _still(self, svc, token, match):
        """Stand, and look again. The thing, None, or False if it was ended."""
        end = self._clock() + 0.6
        while self._clock() < end:
            if not svc.steer(token, 0.0, 0.0):
                return False
            time.sleep(0.05)
        seen = []
        for _ in range(LOOKS):
            if not svc.steer(token, 0.0, 0.0):
                return False
            hit = self._best(match, SURE)[1]
            if hit:
                seen.append(hit)
        return seen[-1] if len(seen) >= CONFIRM else None

    def _go(self, svc, token, do, name, match, speed):
        began = self._clock()
        gear, more = creep.gears(speed == "ultra") if speed in ("creep", "ultra") else None, 0.0       # more: when that doesn't move him
        ok, hit = self._best(match, MAYBE)
        while not ok:                                   # training makes room and the detector starts
            if not svc.steer(token, 0.0, 0.0):
                return self._ended(svc)
            if self._clock() - began > WAIT_S:
                return "I can't look for things now, because %s. I didn't move." % (self.why() or "my object detector gives no answer")
            time.sleep(0.3)
            ok, hit = self._best(match, MAYBE)
        moved, turned, tried = False, 0.0, 0
        w = self.world()
        feel = getattr(w, "steering", None)
        began = last_ok = last = moved_at = self._clock()
        body = getattr(w, "motion", None)               # wheels and cameras together: without the gaps that the cameras have
        seen_turn, straight, blind = body.path_both[2] if body else 0.0, feel.turned() if feel else None, 0.0
        way0 = feel.way if feel else 0.0
        gone, gone_at = (feel.way, feel.turn) if feel else None, began
        while True:
            now = self._clock()
            dt, last = min(0.5, now - last), now
            if hit:
                sure = self._still(svc, token, match)
                if sure is False:
                    return self._ended(svc)
                if sure:
                    self.found = self._face(svc, token, match, sure, gear) if do != "forward" else sure
                    if not svc.steer(token, 0.0, 0.0):
                        return self._ended(svc)
                    return "%s %s%s, I'm %d%% sure." % ("I see" if moved else "I already see", name, self._where(self.found["box"]), round(100 * self.found["conf"]))
                tried += 1
                last = self._clock()
                began += last - now                     # standing does not count
                moved_at += last - now
                hit = None
            dial = simulator.pace(0 if gear else svc.dial)
            if gear and gone is not None:
                if abs(feel.way - gone[0]) > 0.01 or abs(feel.turn - gone[1]) > 0.01 or not moved:
                    gone, gone_at = (feel.way, feel.turn), now
                elif now - gone_at > creep.WAIT_S:
                    more, gone_at = min(0.3, more + creep.STEP), now
            if ok:
                last_ok = now
            elif now - last_ok > 10:
                return "I stopped, because I can't see well enough to look for %s." % name
            if do == "forward":
                got = self._ahead(dial, min(1.0, gear["forward"] + more) if gear else speed, feel, straight)
                if not isinstance(got, tuple):
                    return "I stopped without seeing %s: %s" % (name, got)
                push = got
                if feel is not None:
                    if abs(feel.way - way0) > 0.01:
                        way0, moved_at, blind = feel.way, now, 0.0
                    elif moved and feel.turned() is None:
                        blind += push[0] * dial * simulator.size("speed") * dt
                        if blind > BLIND_M:
                            return "I stopped without seeing %s, because my cameras can't tell how I move here." % name
                    if now - moved_at > STUCK_S and moved:
                        return "I stopped: I'm told to drive and don't move. Is something blocking my wheels?"
                if now - began > (2 * DRIVE_S if gear else DRIVE_S):
                    return "I drove for %d seconds and didn't see %s, so I stopped." % (now - began, name)
            else:
                side = 1.0 if do == "right" else -1.0
                full = dial * simulator.size("turn")
                push = (0.0, side * (min(1.0, gear["turn"] + more) if gear else max(min(0.18, speed), min(1.0, speed, TURN_RATE / full))))
                turned += abs(push[1]) * full * dt if moved else 0.0
                really = math.degrees(abs(body.path_both[2] - seen_turn)) if body and feel and feel.turned() is not None else None
                # What the wheels were told counts too, more generously: the camera may lose track for a while
                if really is not None and really >= TURN_ALL or turned >= TURN_ALL * 1.5 or now - began > max(TURN_S, 1.5 * TURN_ALL / gear["rate"] if gear else 0.0):
                    return "I turned all the way around and didn't see %s%s." % (name, ". %d times I thought so, but it wasn't there when I looked again" % tried if tried > 1 else "") \
                        if (really or 0) >= 330 or really is None and turned >= TURN_ALL else "I turned for a while and didn't see %s, so I stopped." % name
            # Only right after a look that worked
            if not svc.steer(token, *(push if ok else (0.0, 0.0)), dial=0 if gear else None, life=1.0 if gear else robot_service.STEER_S):
                return self._ended(svc)
            moved = moved or ok
            ok, hit = self._best(match, MAYBE)

    def _ahead(self, dial, speed, feel, straight):
        """(forward, right) for the stick, or why not."""
        room, free = self.room() if self.room else (99.0, 0.0)
        if self._close:
            return "a %s is right in front of me." % self._close
        if room <= ROOM_M:
            return "something is in front of me."
        top = dial * simulator.size("speed")
        most = min((room - ROOM_M) / STOP_S, max(SLOW, free / STOP_S / 1.5))
        forward = max(min(0.18, speed), min(1.0, speed, most / top))
        turned, side = feel.turned() if feel else None, 0.0
        if straight is not None and turned is not None:
            side = max(-0.25, min(0.25, -(turned - straight) / max(0.4, dial)))
        return forward, max(-0.6 * forward, min(0.6 * forward, side))

    def _face(self, svc, token, match, hit, gear):
        """Turn toward it a little, so that it isn't at the edge of the view. Gives up quickly: he has seen it, and that was the task."""
        end, lost = self._clock() + 6.0, 0
        while self._clock() < end and lost < 3:
            x = hit["box"][0] + hit["box"][2] / 2.0 - 50.0
            if abs(x) <= CLOSE:
                break
            full = max(1.0, simulator.pace(svc.dial) * simulator.size("turn"))
            push = max(0.18, min(1.0, min(15.0, abs(x) * 0.5) / full))
            if not svc.steer(token, 0.0, math.copysign(gear["turn"] if gear else push, x), dial=0 if gear else None, life=1.0 if gear else robot_service.STEER_S):
                break
            ok, new = self._best(match, MAYBE)
            if new:
                hit, lost = new, 0
            else:
                lost += 1
                svc.steer(token, 0.0, 0.0)
        svc.steer(token, 0.0, 0.0)
        return hit

    @staticmethod
    def _where(box):
        x = box[0] + box[2] / 2.0
        return " on my left" if x < 33 else " on my right" if x > 67 else " in front of me"


SEEK = None


def start(service, look, tell=None, room=None, world=None, why=None):
    global SEEK
    SEEK = Seek(service, look, tell, room, world, why=why)
    return SEEK
