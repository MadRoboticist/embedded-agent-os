#!/usr/bin/env python3
"""brake_ear.py: he hears his brake open and close. With made-up sound: noise, clicks that ring, and a voice that swells."""
import os
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="brakeear-")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import brake_ear

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


RATE = 16000
chance = np.random.RandomState(1)


def sound(seconds, clicks=(), voice=()):
    t = np.arange(int(seconds * RATE)) / float(RATE)
    x = chance.normal(0, 60, len(t))
    for at in clicks:
        ring = np.where(t >= at, np.exp(-np.clip(t - at, 0, 9) / 0.02), 0)
        x += 9000 * ring * np.sin(2 * np.pi * 1500 * t)
    for at in voice:                                    # swells over 0.3 s
        x += 5000 * np.exp(-((t - at - 0.4) / 0.2) ** 2) * np.sin(2 * np.pi * 1800 * t)
    return np.clip(x, -32000, 32000).astype(np.int16)


def run(x, sticks, late=0.15, each=None, **how):
    """sticks: [(from when, x)]. The stick is known a bit late. Returns the ear and [(when, open)]."""
    ear, seen, step = brake_ear.BrakeEar(**how), [], 0.05
    for k in range(int(len(x) / RATE / step)):
        now = (k + 1) * step
        if k % 2:
            ear.sound(x[int((now - 0.1) * RATE + 0.5):int(now * RATE + 0.5)].tobytes(), now)
        stick = [s[1] for s in sticks if s[0] + late <= now][-1:] or [0]
        ear.stick(now, {"x": stick[0], "y": 0, "dial": 0})
        if each:
            each(now, ear)
        if ear.open != (seen[-1][1] if seen else False):
            seen.append((round(ear.changed, 2), ear.open))
    return ear, seen


ear, seen = run(sound(6, (2.1, 3.2)), [(2.0, 50), (3.0, 0)])
check("open and closed, to a few hundredths of a second", [s[1] for s in seen] == [True, False] and abs(seen[0][0] - 2.1) < 0.03 and abs(seen[1][0] - 3.2) < 0.03, seen)
check("the stick at which it opened is kept", list(ear.opened) == [(50, 0, 0)], ear.opened)
taps = [1.5 + 0.5 * k for k in range(8)]
ear, seen = run(sound(7, [t + d for t in taps for d in (0.1, 0.33)]), [s for t in taps for s in ((t, 40), (t + 0.25, 0))])
check("quick taps", len(seen) == 16 and len(ear.opened) == 8 and not ear.open, seen)
ear, seen = run(sound(6, (2.1,)), [(2.0, 50), (3.0, 0)])
check("a click that was missed doesn't leave it open", [s[1] for s in seen] == [True, False] and 4.5 < seen[1][0] < 5, seen)
ear, seen = run(sound(6, (2.0, 3.0, 3.5)), [])
check("a clap while the stick rests is no brake", seen == [], seen)
ear, seen = run(sound(4, (), (2.5,)), [(2.0, 50)])
check("nor is a voice that swells: pushed far and no click, so he goes by the stick and isn't sure", not ear.opened and ear.open and not ear.sure, seen)
ear, seen = run(sound(4, (2.1,)), [(2.0, 50)])
ear._waiting.append((4.0, 20.0))
ear.stick(4.4, {"x": 50})
check("so far out no other sound closes it", ear.open and ear.sure and not ear._waiting)
ear, seen = run(sound(8, (2.5, 5.0)), [(1.0, 3), (1.5, 6), (2.0, 9), (2.4, 11), (4.8, 8)])
check("the dead band can be read", list(ear.opened)[:1] in ([(9, 0, 0)], [(11, 0, 0)]) and [s[1] for s in seen] == [True, False], (ear.opened, seen))


def drums(x, begin, end):
    x = x.astype(float)
    u = np.arange(RATE // 8) / float(RATE)
    for k in range(int(begin * 8), int(end * 8)):
        x[k * RATE // 8:(k + 1) * RATE // 8] += (6000 if k % 4 == 2 else 2500) * chance.randn(RATE // 8) * np.exp(-u / 0.04)
    return np.clip(x, -32000, 32000).astype(np.int16)


said = []


def note(now, ear):
    said.append((round(now, 2), ear.open, ear.sure))


def then(t):
    return min(said, key=lambda s: abs(s[0] - t))[1:]


song = drums(sound(16, (2.1, 3.2, 14.1, 15.2)), 4, 9)
ear, seen = run(song, [(2.0, 50), (3.0, 0), (5.0, 50), (6.0, 0), (7.0, 50), (8.0, 0), (14.0, 50), (15.0, 0)], each=note)
check("quiet: sure", then(2.8) == (True, True) and then(3.9) == (False, True), (then(2.8), then(3.9)))
got = [then(t) for t in (5.8, 6.8, 7.8, 8.8)]
check("music: by the stick, and not sure", got == [(True, False), (False, False)] * 2, got)
check("some seconds after the music he is sure again", then(14.8) == (True, True) and then(15.8) == (False, True) and len(ear.opened) == 2, (then(14.8), then(15.8), ear.opened))
said[:] = []
run(sound(5, (2.1, 3.2)), [(2.0, 50), (3.0, 0)], each=note, himself=lambda: True)
check("while he plays music himself he is never sure", not any(s[2] for s in said) and then(2.8)[0] and not then(3.8)[0])
said[:] = []
run(sound(5), [], each=note, himself=lambda: True, moves=lambda: True)
check("he moves without the stick: the brake is off", then(4.0) == (True, False), then(4.0))
check("without sound he says that he can't tell", brake_ear.BrakeEar().state()["hears"] is False)

print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
