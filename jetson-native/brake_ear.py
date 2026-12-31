#!/usr/bin/env python3
"""
Hears his brake click, and so knows whether it is open. The wheelbase doesn't tell (BRAKE.md).

It listens to what the microphone of his hearing picks up anyway (speech.TAPS), so no second microphone is opened. A click is a sudden sound above
1 kHz, many times louder than the room, that is there within a few hundredths of a second. The brake clicks once when it opens and once when it
closes, so each click changes the state. The stick keeps that right: a click counts only shortly after the stick was pushed, and once it has been at
rest for CLOSED_S the brake is closed, whatever was heard.

He knows when not to rely on it ("sure" is false): while he plays music or talks himself, while the room is loud, and when there should have been a click
and none came. Then he goes by what he feels and by the stick: if he moves or is driven the brake is open, if he sits still it is most likely closed.

It is only shown on the page and written to the log for now: one line for each opening, with the stick at that moment, from which his dead band can be
read. NOTHING THAT DRIVES HIM USES IT. A single clap while he is driven can still pass for a click.
Measured with Dave's recording of December 31, 2026, see BRAKE.md. Test: test_brake_ear.py. Python 3.6 compatible.
"""
import collections
import threading
import time

import numpy as np

import speech

HOP, N = 80, 320                # 5 ms from one look to the next, 20 ms each, at 16 kHz
LOUDER = 15.0                   # than the room. In the recording each click was at least 16 times as loud, everything else less than 12 times
SUDDEN = 4.0                    # than 50 ms before
BACK = 10                       # looks, that is 50 ms
APART_S = 0.12                  # one click rings that long. The quickest two in the recording were 0.19 s apart
RINGS_S = 0.35                  # and so long it can still be heard
NOISE, NOISE_S, NOISY = 3.0, 3.0, 0.2   # it is too loud if so many times the quiet room was heard for more than this part of the last seconds, clicks left out
PUSHED = 5                      # percent of the stick that can have to do with a click: his dead band ends at about 10
SURE_AT = 15                    # and that opens it for certain
SHOULD_S = 0.7                  # after which a click that has to come has come
LATE_S = 0.3                    # the stick is known up to this much later than the sound
CLOSED_S = 1.5                  # at rest. After a drive he rolls out first, and then it takes 0.6 s
_WINDOW = np.hanning(N).astype(np.float32)
_FROM = int(1000 * N / speech.RATE) + 1


class Clicks(object):
    """Finds clicks in sound that comes bit by bit, and tells whether it is quiet enough for that."""

    def __init__(self):
        self._rest = np.zeros(N - HOP, np.float32)
        self._levels = np.ones(BACK, np.float32)
        self._room = collections.deque(maxlen=30)       # the usual level of each of the last bits
        self._quiet = collections.deque(maxlen=600)     # the same for each second of the last ten minutes
        self._loud = collections.deque(maxlen=int(NOISE_S * speech.RATE / HOP))       # (when, whether it was loud) for each look
        self._last, self._count = -9.0, 0
        self._clock = None                              # when the sound so far ended

    def _steady(self, seconds, at):
        """When this sound ended. It comes in fits and starts on a busy TX1, but was recorded without a gap: the least late bits tell."""
        due = None if self._clock is None else self._clock + seconds
        self._clock = at if due is None or at < due or at - due > 1.0 else due + 0.01 * (at - due)
        return self._clock

    def feed(self, data, at):
        """[(when, times as loud as the room)] in this sound, which came at that time."""
        x = np.concatenate([self._rest, np.frombuffer(data, np.int16).astype(np.float32)])
        n = (len(x) - N) // HOP + 1
        at = self._steady(n * HOP / float(speech.RATE), at)
        frames = np.stack([x[i * HOP:i * HOP + N] for i in range(n)]) * _WINDOW
        level = np.sqrt((np.abs(np.fft.rfft(frames, axis=1))[:, _FROM:] ** 2).mean(axis=1)) + 1.0
        self._rest = x[n * HOP:]
        room = float(np.median(self._room)) if len(self._room) >= 5 else None
        self._room.append(float(np.median(level)))
        both = np.concatenate([self._levels, level])
        self._levels = both[-BACK:]
        out = []
        if room is None:
            return out
        self._count += 1
        if self._count % 10 == 0:
            self._quiet.append(room)
        limit = NOISE * min(self._quiet or [room])
        self._loud.extend((at - (n - 1 - i) * HOP / float(speech.RATE), bool(level[i] > limit)) for i in range(n))
        for i in np.nonzero((level > LOUDER * room) & (level > SUDDEN * both[:n]))[0]:
            when = at - (n - 1 - i) * HOP / float(speech.RATE)
            if when - self._last > APART_S:
                out.append((when, float(level[i:i + BACK].max() / room)))
                self._last = when
        return out

    def noisy(self, clicks):
        """Whether other sounds than these clicks, given by when they were, are too loud to rely on it."""
        rest = [loud for t, loud in list(self._loud) if not any(-0.03 < t - c < RINGS_S for c in clicks)]
        return len(rest) > 0 and sum(rest) > NOISY * len(rest)


class BrakeEar(object):
    def __init__(self, moves=lambda: None, himself=lambda: False):
        """moves(): whether he feels that he moves, None if he can't tell. himself(): whether he plays music or talks now."""
        self._moves, self._himself = moves, himself
        self._lock = threading.Lock()
        self._clicks = Clicks()
        self._sticks = collections.deque([(0.0, 0, 0, 0)], maxlen=400)     # (when, x, y, dial), one for each change
        self._waiting = []              # clicks until it is known what the stick did
        self._heard = collections.deque(maxlen=20)      # when the clicks were that counted
        self._pushed_at = -99.0         # when the stick was last seen pushed
        self._since = None              # when it was pushed so far that the brake has to open; None: it isn't
        self._sound_at = self._noise_at = None
        self.sure = False
        self.open, self.changed = False, None
        self.opened = collections.deque(maxlen=50)      # (stick x, y, dial) at each opening that he heard
        self.openings = 0

    def stick(self, now, stat, imu=None):
        """What the wheels are told now. In the thread that drives him."""
        st = stat or {}
        x, y, dial = st.get("x") or 0, st.get("y") or 0, st.get("dial") or 0
        with self._lock:
            if (x, y, dial) != self._sticks[-1][1:]:
                self._sticks.append((now, x, y, dial))
            far = max(abs(x), abs(y))
            if far >= PUSHED:
                self._pushed_at = now
            self._since = None if far < SURE_AT else self._since or now
            self._judge(now)

    def sound(self, data, at):
        """In the thread of the microphone."""
        found = self._clicks.feed(data, at)
        himself = self._himself()
        with self._lock:
            self._sound_at = at
            if himself or self._clicks.noisy(list(self._heard) + [w[0] for w in self._waiting]):
                self._noise_at = at
            self._waiting += found

    def _judge(self, now):
        far = lambda s: max(abs(s[1]), abs(s[2]))
        hears = self._sound_at is not None and now - self._sound_at < 1.0
        if not hears or self._noise_at is not None and now - self._noise_at < 1.0:
            del self._waiting[:]
            self._guess(now)
            return
        while self._waiting:
            when, loud = self._waiting[0]
            near = [s for s in self._sticks if when - 0.05 <= s[0] <= when + LATE_S]
            before = [s for s in self._sticks if s[0] < when - 0.05][-1:]
            pushed = [s for s in before + near if far(s) >= PUSHED]
            holds = all(far(s) >= SURE_AT for s in before + near)
            if now - when < LATE_S and (holds if self.open else not pushed):
                break                   # the stick may still say what this was
            self._waiting.pop(0)
            if self.open and not holds:         # pushed that far it stays open, and this was something else
                self.open, self.changed, self.sure = False, when, True
                self._heard.append(when)
                print("[brake] closed, %.0f times as loud as the room" % loud)
            elif not self.open and pushed:
                s = pushed[0]
                self.open, self.changed, self.sure = True, when, True
                self._heard.append(when)
                self.opened.append(s[1:])
                self.openings += 1
                print("[brake] open at stick %d, %d, speed %d, %.0f times as loud as the room" % (s[1], s[2], s[3], loud))
        if now - self._pushed_at > CLOSED_S:
            if self.open:
                print("[brake] closed: the stick rests. No click was heard")
                self.open, self.changed = False, now
            self.sure = not self._waiting and self._moves() is not True
        elif not self.sure or not self.open and self._since is not None and now - self._since > SHOULD_S:
            self._guess(now)            # there was no click, or he hears again only since he is driven

    def _guess(self, now):
        """By what he feels and by the stick."""
        is_open = self._since is not None or self._moves() is True
        if is_open != self.open:
            self.open, self.changed = is_open, now
        self.sure = False

    def state(self):
        """sure: whether he goes by what he hears. Else "open" is a guess."""
        with self._lock:
            now = time.monotonic()
            hears = self._sound_at is not None and now - self._sound_at < 1.0
            return {"hears": hears, "open": self.open, "sure": self.sure and hears, "openings": self.openings,
                    "ago": None if self.changed is None else round(now - self.changed, 1), "last": list(self.opened[-1]) if self.opened else None}


EAR = None


def _himself():
    lis = speech.LISTENER
    return lis is not None and lis.voice is not None and bool(lis._own_voice())


def start(robot, moves=lambda: None):
    global EAR
    EAR = BrakeEar(moves, _himself)
    speech.TAPS.append(EAR.sound)
    if robot is not None:
        robot.taps.append(EAR.stick)
    return EAR
