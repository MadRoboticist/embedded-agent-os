#!/usr/bin/env python3
"""The speed control, on made-up wheels: weaker, stronger, late, stuck."""
import collections

import pid

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def drive(gain, want=0.5, full=0.4, late=0.2, every=0.1, news=0.15, seconds=8.0, rough=0.0, stuck=(0, 0), known=True, least=0.1, c=None):
    """What he does at each moment: (when, speed, stick). gain: how strong his wheels are. news: how often he is measured."""
    c = c or pid.Speed()
    t = v = x = told = 0.0
    push, seen, out, next_, next_seen = collections.deque([0.0] * int(late / 0.02)), 0.0, [], 0.0, 0.0
    while t < seconds:
        push.append(told)
        u = push.popleft()
        u = 0.0 if abs(u) < rough or stuck[0] <= t < stuck[1] else u
        v += (u * gain * full - v) * 0.02 / 0.3
        x += v * 0.02
        if t >= next_seen:
            seen, next_seen = x, next_seen + news
        if t >= next_:
            c.saw(t, seen)
            told = c.stick(t, want, full, known, least)
            out.append((t, v, told))
            next_ += every
        t += 0.02
    return out


def end(o, s=2.0):
    return sum(r[1] for r in o if r[0] > o[-1][0] - s) / len([r for r in o if r[0] > o[-1][0] - s])


for gain, name in ((1.0, "usual wheels"), (0.5, "a rough floor"), (1.6, "strong wheels")):
    o = drive(gain)
    late = [r[1] for r in o if r[0] > 4]
    check("%s: the speed that was asked for" % name, abs(end(o) - 0.2) < 0.02, end(o))
    check("%s: smooth, without swinging" % name, max(late) - min(late) < 0.05 and max(r[1] for r in o) < 0.2 * (1.35 if gain <= 1 else 1.75), (min(late), max(late), max(r[1] for r in o)))
o = drive(1.0, want=-0.5)
check("backward the same", abs(end(o) + 0.2) < 0.02 and all(r[2] <= 0 for r in o), end(o))
o = drive(1.0, every=0.2, news=0.3)
check("a busy TX1, half as often: still steady", abs(end(o) - 0.2) < 0.03 and max(r[1] for r in o) < 0.29, (end(o), max(r[1] for r in o)))
o = drive(1.0, stuck=(3, 5), seconds=12)
check("held up for a moment: more stick, but not all of it", 0.5 < max(r[2] for r in o) <= 0.5 * pid.MOST + 0.1 and max(r[1] for r in o) < 0.2 * 2.0, (max(r[2] for r in o), max(r[1] for r in o)))
check("and then the usual again", abs(end(o) - 0.2) < 0.03, end(o))
o = drive(0.5, known=False)
check("nobody measures it: the usual stick, and nothing is added up", all(abs(r[2] - 0.5) < 1e-6 for r in o), o[-1])
o = drive(1.0, want=0.2, rough=0.25)
check("a stick that is too little to move him grows until it does", end(o) > 0.03, end(o))
c = pid.Speed()
drive(0.4, c=c)
check("to stand is to stand", c.stick(99, 0.0, 0.4) == 0.0 and c.sum == 0.0)
print("RESULT %d passed, %d failed" % (good, bad))
raise SystemExit(1 if bad else 0)
