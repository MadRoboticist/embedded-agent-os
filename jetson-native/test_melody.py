#!/usr/bin/env python3
"""melody.py on a made-up voice whose melody is known."""
import sys

import numpy as np

import melody

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


RATE = 22050
t = np.arange(int(RATE * 2.0)) / float(RATE)
hz = 120 * 2 ** (3 * np.sin(2 * np.pi * 1.0 * t) / 12)          # 3 semitones up and down, once a second
phase = np.cumsum(hz) / RATE * 2 * np.pi
x = sum(np.sin(k * phase) / k for k in range(1, 25)) * 6000
noise = np.random.RandomState(1).randn(RATE // 2) * 2000
sound = np.concatenate([x, noise, x]).astype("<i2").tobytes()


def look(s):
    f = melody.pitch(np.frombuffer(s, "<i2").astype(float), RATE)
    f = f[f > 0]
    tone = 12 * np.log2(f / 120.0)
    return np.median(tone), np.percentile(tone, 95) - np.percentile(tone, 5), len(f)


mid, span, n = look(sound)
check("it finds the melody", abs(mid) < 0.4 and abs(span - 5.9) < 0.6 and 380 < n < 420, (mid, span, n))
for up, swing in ((3, 1.0), (0, 1.7), (3, 1.7), (-3, 0.4), (6, 2.0)):
    out = melody.shape(sound, RATE, up, swing)
    m, s, _ = look(out)
    check("%+d semitones, %.1f times the swing" % (up, swing), len(out) == len(sound) and abs(m - up) < 0.7 and abs(s - 5.9 * swing) < 1.2, (m, s, 5.9 * swing))
out = np.frombuffer(melody.shape(sound, RATE, 3, 1.7), "<i2").astype(float)
part = lambda a: a[len(x) + 2000:len(x) + 9000]
check("what isn't voice stays as loud", 0.8 < part(out).std() / 2000 < 1.2, part(out).std())
check("nothing to do, nothing done", melody.shape(sound, RATE, 0, 1.0) is sound)
for name, s in (("nothing", b""), ("a click", b"\1\0" * 300), ("silence", b"\0\0" * RATE), ("only noise", noise.astype("<i2").tobytes()), ("one tick too few", sound[:RATE * 2 // 3 // 2 * 2])):
    check("%s does no harm" % name, len(melody.shape(s, RATE, 4, 2.0)) == len(s))
print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
