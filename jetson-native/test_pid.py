#!/usr/bin/env python3
"""The speed control, on made-up wheels: weaker, stronger, late, stuck."""
import collections
import random

import pid
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def drive(gain, want=0.5, full=0.36, late=0.2, every=0.1, news=0.15, seconds=12.0, rough=0.0, stuck=(0, 0), known=True, least=0.25, c=None, limit=1.0, start=0.3, cap=0.75, gaps=0, starts=True, seen_late=0.0, noise=0.0):
    """What he does at each moment: (when, speed, stick). gain: how strong his wheels are. news: how often he is measured, seen_late: how late that is.
    His brake is closed at first and after half a second at a stop. gaps: the stick goes to rest for a moment that often a second, as it did when he steered
    too seldom."""
    c, dice = c or pid.Speed(), random.Random(1)
    t = v = x = told = held = 0.0
    rest, push, eyes = 9.0, collections.deque([0.0] * int(late / 0.02)), collections.deque([0.0] * (1 + int(seen_late / 0.02)))
    seen, out, next_, next_seen = 0.0, [], 0.0, 0.0
    while t < seconds:
        push.append(0.0 if gaps and t % (1.0 / gaps) < 0.1 else told)
        u = push.popleft()
        if abs(u) < 0.06:
            rest, held = rest + 0.02 if abs(v) < 0.01 else 0.0, 0.0
        else:
            held += 0.02 / simulator.opens_s(100 * u, 0, 0)
            if rest < 0.5 or held > 1.0:
                rest = 0.0
            else:
                u = 0.0
        u = 0.0 if abs(u) < rough or stuck[0] <= t < stuck[1] else u
        v += (u * gain * full - v) * 0.02 / 0.3
        x += v * 0.02
        eyes.append(x)
        was = eyes.popleft()
        if t >= next_seen:
            seen, next_seen = was + dice.gauss(0.0, noise), next_seen + news
        if t >= next_:
            c.saw(t, seen)
            told = c.stick(t, want, full, known, least, start, limit, cap, starts)
            out.append((t, v, told))
            next_ += every
        t += 0.02
    return out


def end(o, s=2.0):
    return sum(r[1] for r in o if r[0] > o[-1][0] - s) / len([r for r in o if r[0] > o[-1][0] - s])


def off(o):
    return next((r[0] for r in o if abs(r[1]) > 0.02), None)


WANT = 0.5 * 0.36
for gain, name in ((1.0, "usual wheels"), (0.8, "a rough floor"), (1.15, "strong wheels")):
    for late in (0.1, 0.4, 0.8):
        o = drive(gain, seen_late=late, news=0.35, every=0.12, noise=0.004, seconds=20)
        last, went = [r[1] for r in o if r[0] > 14], off(o)
        says = "%s, seen %.1f s late: " % (name, late)
        check(says + "wound up without a gap until his brake opens", went is not None and 2.0 < went < 5.0 and all(r[2] >= 0.3 - 1e-6 for r in o), went)
        check(says + "he starts to roll slower than he is meant to", max(r[1] for r in o if r[0] < went + 0.8) < WANT, max(r[1] for r in o if r[0] < went + 0.8) / WANT)
        check(says + "never more than 5% too fast", max(r[1] for r in o) < 1.05 * WANT, max(r[1] for r in o) / WANT)
        check(says + "and in the end the speed that was asked for, steady", abs(end(o) - WANT) < 0.05 * WANT and max(last) - min(last) < 0.1 * WANT, (end(o), min(last), max(last)))
o = drive(1.0, want=-0.5, seconds=16)
check("backward the same", abs(end(o) + WANT) < 0.02 and all(r[2] <= 0 for r in o), end(o))
o = drive(1.0, gaps=1, seconds=6)
check("(made-up wheels as they are: with a gap each second his brake doesn't open)", off(o) is None)
o = drive(1.0, stuck=(0, 6), seconds=16)
check("a brake that takes 6 s: still no overshoot", off(o) < 6.5 and max(r[1] for r in o) < 1.05 * WANT, max(r[1] for r in o) / WANT)
o = drive(1.0, stuck=(8, 8.7), seconds=24)
check("held up for a moment on his way: hardly any faster afterwards", max(r[1] for r in o) < 1.2 * WANT and abs(end(o) - WANT) < 0.1 * WANT, (max(r[1] for r in o) / WANT, end(o)))
o = drive(0.5, known=False)
check("nobody can tell whether he moves: never more than what the speed takes", max(r[2] for r in o) <= 0.5 * pid.BELOW + 1e-6, o[-1])
for rough in (0.7, 0.95):
    o = drive(0.9, rough=rough, seconds=22)
    check("it takes %d%% of the stick to get him going: he gets there, slowly" % (100 * rough), off(o) is not None and off(o) < (rough - 0.3) / pid.CLIMBS + 4.0 and max(b[2] - a[2] for a, b in zip(o, o[1:])) < 0.1, off(o))
o = drive(1.0, stuck=(0, 99), seconds=25)
check("where there is little room never more than the stick at setting 0", abs(max(r[2] for r in o) - 1.0) < 1e-6)
c = pid.Speed()
c.begins(0.0)
check("out of a turn into going on: no start, just the speed", abs(c.stick(0.1, 0.4, 0.36, True, 0.25, 0.3, 1.0, 0.75) - 0.4) < 0.01)
pace = lambda d: 0.2 + 0.8 * d / 14.0
check("a push within the stick stays at speed setting 0", pid.gear(0.9, -0.3, pace, 4) == (0.9, -0.3, 0))
g = pid.gear(1.5, 0.3, pace, 4)
check("more is the lowest setting that gives it, and as strong", g[2] == 2 and abs(g[0] * pace(2) - 1.5 * 0.2) < 1e-6 and abs(g[1] / g[0] - 0.2) < 1e-6, g)
check("and never above the highest one that is allowed", pid.gear(9.0, 0.0, pace, 4) == (1.0, 0.0, 4), pid.gear(9.0, 0.0, pace, 4))
c = pid.Speed()
drive(0.4, c=c)
check("to stand is to stand", c.stick(99, 0.0, 0.4) == 0.0 and c.sum == 0.0)
print("RESULT %d passed, %d failed" % (good, bad))
raise SystemExit(1 if bad else 0)
