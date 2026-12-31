#!/usr/bin/env python3
"""The speed control, on made-up wheels: weaker, stronger, late, stuck."""
import collections

import pid

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def drive(gain, want=0.5, full=0.4, late=0.2, every=0.1, news=0.15, seconds=8.0, rough=0.0, stuck=(0, 0), known=True, least=0.1, c=None, limit=1.0, still=None):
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
            told = c.stick(t, want, full, known, least, limit, still)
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
o = drive(0.5, known=False, limit=2.1)
check("nobody can tell whether he moves: more after a moment, but no higher speed setting", o[15][2] == 0.5 and o[-1][2] > 0.6 and max(r[2] for r in o) <= pid.UNSEEN, o[-1])
o = drive(0.5, known=False, still=False)
check("his wheels shake him, so he rolls: the usual stick, and nothing is added up", all(abs(r[2] - 0.5) < 1e-6 for r in o), o[-1])
for least in (0.6, 1.3):
    o = drive(0.6, want=0.2, rough=least, least=0.25, limit=2.1, seconds=14)
    check("it takes %d%% of the stick to get him going: he gets there within 5 seconds" % (100 * least), any(r[1] > 0.02 for r in o if r[0] < 5), max(r[2] for r in o))
o = drive(1.0, want=0.2, stuck=(0, 99), least=0.25, limit=1.0)
check("where there is little room never more than the stick at setting 0", abs(max(r[2] for r in o) - 1.0) < 1e-6)
c = pid.Speed(took=1.2)
o = drive(1.0, want=0.2, rough=1.0, least=0.25, limit=2.1, c=c)
check("he remembers what it took: sooner the next time", min(r[0] for r in o if r[1] > 0.02) < 2.0 and c.took > 0.9, c.took)
pace = lambda d: 0.2 + 0.8 * d / 14.0
check("a push within the stick stays at speed setting 0", pid.gear(0.9, -0.3, pace, 4) == (0.9, -0.3, 0))
g = pid.gear(1.5, 0.3, pace, 4)
check("more is the lowest setting that gives it, and as strong", g[2] == 2 and abs(g[0] * pace(2) - 1.5 * 0.2) < 1e-6 and abs(g[1] / g[0] - 0.2) < 1e-6, g)
check("and never above the highest one that is allowed", pid.gear(9.0, 0.0, pace, 4) == (1.0, 0.0, 4), pid.gear(9.0, 0.0, pace, 4))
o = drive(1.0, want=0.2, rough=0.25)
check("a stick that is too little to move him grows until it does", end(o) > 0.03, end(o))
c = pid.Speed()
drive(0.4, c=c)
check("to stand is to stand", c.stick(99, 0.0, 0.4) == 0.0 and c.sum == 0.0)
print("RESULT %d passed, %d failed" % (good, bad))
raise SystemExit(1 if bad else 0)
