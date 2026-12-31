#!/usr/bin/env python3
"""
Hears his brake click, and so knows whether it is open. The wheelbase doesn't tell (BRAKE.md).

It listens to what the microphone of his hearing picks up anyway (speech.TAPS), so no second microphone is opened. A click is a sudden sound above
1 kHz, many times louder than the room, that is there within a few hundredths of a second. The brake clicks once when it opens and once when it
closes, so each click changes the state. The stick keeps that right: a click counts only shortly after the stick was pushed, and once it has been at rest for
CLOSED_S the brake is closed, whatever was heard.

It is only shown on the page and written to the log for now: one line for each opening, with the stick at that moment, from which his dead band can be
read. NOTHING THAT DRIVES HIM USES IT. A clap or a door while he is driven can still pass for a click.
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
PUSHED = 5                      # percent of the stick that can have to do with a click: his dead band ends at about 10
LATE_S = 0.3                    # the stick is known up to this much later than the sound
CLOSED_S = 1.5                  # at rest. After a drive he rolls out first, and then it takes 0.6 s
_WINDOW = np.hanning(N).astype(np.float32)
_FROM = int(1000 * N / speech.RATE) + 1


class Clicks(object):
    """Finds clicks in sound that comes bit by bit."""

    def __init__(self):
        self._rest = np.zeros(N - HOP, np.float32)
        self._levels = np.ones(BACK, np.float32)
        self._room = collections.deque(maxlen=30)       # the usual level of each of the last bits
        self._last = -9.0

    def feed(self, data, at):
        """[(when, times as loud as the room)] in this sound, which ended at that time."""
        x = np.concatenate([self._rest, np.frombuffer(data, np.int16).astype(np.float32)])
        n = (len(x) - N) // HOP + 1
        frames = np.stack([x[i * HOP:i * HOP + N] for i in range(n)]) * _WINDOW
        level = np.sqrt((np.abs(np.fft.rfft(frames, axis=1))[:, _FROM:] ** 2).mean(axis=1)) + 1.0
        self._rest = x[n * HOP:]
        room = float(np.median(self._room)) if len(self._room) >= 5 else None
        self._room.append(float(np.median(level)))
        both, self._levels = np.concatenate([self._levels, level]), np.concatenate([self._levels, level])[-BACK:]
        out = []
        if room is None:
            return out
        for i in np.nonzero((level > LOUDER * room) & (level > SUDDEN * both[:n]))[0]:
            when = at - (n - 1 - i) * HOP / float(speech.RATE)
            if when - self._last > APART_S:
                out.append((when, float(level[i:i + BACK].max() / room)))
                self._last = when
        return out


class BrakeEar(object):
    def __init__(self):
        self._lock = threading.Lock()
        self._clicks = Clicks()
        self._sticks = collections.deque([(0.0, 0, 0, 0)], maxlen=400)     # (when, x, y, dial), one for each change
        self._waiting = []              # clicks until it is known what the stick did
        self._pushed_at = -99.0         # when the stick was last seen pushed
        self._sound_at = None
        self.open, self.changed = False, None
        self.opened = collections.deque(maxlen=50)      # (stick x, y, dial) at each opening

    def stick(self, now, stat, imu=None):
        """What the wheels are told now. In the thread that drives him."""
        st = stat or {}
        x, y, dial = st.get("x") or 0, st.get("y") or 0, st.get("dial") or 0
        with self._lock:
            if (x, y, dial) != self._sticks[-1][1:]:
                self._sticks.append((now, x, y, dial))
            if max(abs(x), abs(y)) >= PUSHED:
                self._pushed_at = now
            self._judge(now)

    def sound(self, data, at):
        """In the thread of the microphone."""
        found = self._clicks.feed(data, at)
        with self._lock:
            self._sound_at = at
            self._waiting += found

    def _judge(self, now):
        while self._waiting:
            when, loud = self._waiting[0]
            near = [s for s in self._sticks if when - 0.05 <= s[0] <= when + LATE_S]
            before = [s for s in self._sticks if s[0] < when - 0.05][-1:]
            pushed = [s for s in before + near if max(abs(s[1]), abs(s[2])) >= PUSHED]
            if not self.open and not pushed and now - when < LATE_S:
                break                   # the stick may still come
            self._waiting.pop(0)
            if self.open:
                self.open, self.changed = False, when
                print("[brake] closed, %.0f times as loud as the room" % loud)
            elif pushed:
                s = pushed[0]
                self.open, self.changed = True, when
                self.opened.append(s[1:])
                print("[brake] open at stick %d, %d, speed %d, %.0f times as loud as the room" % (s[1], s[2], s[3], loud))
        if self.open and not self._waiting and now - self._pushed_at > CLOSED_S:
            self.open, self.changed = False, now
            print("[brake] closed: the stick rests. No click was heard")

    def state(self):
        with self._lock:
            now = time.monotonic()
            return {"hears": self._sound_at is not None and now - self._sound_at < 1.0, "open": self.open,
                    "ago": None if self.changed is None else round(now - self.changed, 1), "openings": len(self.opened),
                    "last": list(self.opened[-1]) if self.opened else None}


EAR = None


def start(robot):
    global EAR
    EAR = BrakeEar()
    speech.TAPS.append(EAR.sound)
    if robot is not None:
        robot.taps.append(EAR.stick)
    return EAR
