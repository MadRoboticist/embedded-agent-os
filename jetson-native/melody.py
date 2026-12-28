#!/usr/bin/env python3
"""
The melody of a spoken sentence: higher or lower, with more or less rise and fall, at the same pace.

Pitch-synchronous overlap-add (TD-PSOLA): the sound is cut into pieces of two vibrations of the voice each, and these are put
together again closer or further apart. What isn't voice, like "s" and "t", stays as it is. Only numpy.

Python 3.6 compatible. Test: test_melody.py
"""
import numpy as np

LOW, HIGH = 65.0, 320.0         # Hz. Voices of men, with room above
HOP_S = 0.01
VOICED = 0.5                    # how alike two vibrations must be
MOST = 9.0                      # semitones away from where it was
LOWEST, HIGHEST = 60.0, 400.0   # of the result


def pitch(x, rate):
    """Hz every HOP_S, 0 where there is no voice."""
    hop, size = int(rate * HOP_S), int(rate * 0.04)
    short, long_ = int(rate / HIGH), int(rate / LOW) + 1
    n = max(1, len(x) // hop)
    pad = np.concatenate([np.zeros(size // 2), x, np.zeros(size + long_ + hop)])
    frames = pad[np.arange(n)[:, None] * hop + np.arange(size + long_)[None]]
    frames = frames - frames[:, :size].mean(1)[:, None]
    bins = 1 << int(np.ceil(np.log2(2 * size + long_)))
    # Normalized: a piece against what follows it `lag` later.
    cross = np.fft.irfft(np.conj(np.fft.rfft(frames[:, :size], bins)) * np.fft.rfft(frames, bins), bins)[:, :long_ + 1]
    power = np.concatenate([np.zeros((n, 1)), np.cumsum(frames ** 2, 1)], 1)
    there = power[:, size:size + long_] - power[:, :long_]
    like = cross[:, :long_] / np.sqrt(np.maximum(power[:, size:size + 1] * there, 1e-9))
    loud = np.sqrt(power[:, size] / size)
    like[loud < 0.02 * max(1.0, loud.max())] = 0.0
    lags = np.arange(short, long_)
    like = like[:, short:long_]
    # The best way through all frames: alike, without jumps of an octave.
    steps = np.arange(0, len(lags), 2)
    score, logs = like[:, steps] - 0.02 * np.log2(lags[steps] / float(short)), np.log2(lags[steps])
    jump = 1.2 * np.abs(logs[:, None] - logs[None])
    best, back = score[0].copy(), np.zeros((n, len(steps)), int)
    for i in range(1, n):
        ways = best[None] - jump * min(1.0, max(loud[i], 1.0) / (0.1 * loud.max() + 1.0))
        back[i] = ways.argmax(1)
        best = score[i] + ways[np.arange(len(steps)), back[i]]
        best -= best.max()
    at, way = int(best.argmax()), np.zeros(n, int)
    for i in range(n - 1, -1, -1):
        way[i] = at
        at = back[i, at]
    hz = rate / lags[steps][way].astype(float)
    on = like[np.arange(n), steps[way]] > VOICED
    for i in range(1, n - 1):           # single frames that differ from both sides
        if on[i - 1] == on[i + 1] != on[i]:
            on[i] = on[i - 1]
    return np.where(on, hz, 0.0)


def _marks(x, hz, rate):
    """[(place, distance to the next, voiced)] one for each vibration, every 5 ms where there is no voice."""
    hop, out, at, was = int(rate * HOP_S), [], 0, False
    free = int(rate * 0.005)
    while at < len(x):
        f = hz[min(len(hz) - 1, at // hop)]
        if not f:
            out.append((at, free, False))
            at, was = at + free, False
            continue
        t = int(rate / f)
        if not was:                     # begins at the strongest point of the first vibration
            part = np.abs(x[at:at + t])
            at += int(part.argmax()) if len(part) else 0
        else:                           # goes on where it looks most like the last one
            last, half, r = out[-1][0], t // 2, max(2, t // 6)
            a = x[max(0, last - half):last + half]
            lo = at - r - (last - max(0, last - half))
            b = x[max(0, lo):lo + 2 * r + len(a)]
            if lo >= 0 and len(b) == 2 * r + len(a) and len(a) > 8:
                at += int(np.correlate(b, a, "valid").argmax()) - r
        if out and at <= out[-1][0]:
            at = out[-1][0] + max(1, t // 2)
        out.append((at, t, True))
        at, was = at + t, True
    return out


def shape(sound, rate, up=0.0, swing=1.0):
    """sound: 16 bit mono. up: semitones higher. swing: 1.0 is his own rise and fall, 2.0 twice as much."""
    x = np.frombuffer(sound, "<i2").astype(float)
    if len(x) < rate * 0.1 or (abs(up) < 0.05 and abs(swing - 1.0) < 0.02):
        return sound
    hz = pitch(x, rate)
    if not (hz > 0).any():
        return sound
    middle = float(np.median(hz[hz > 0]))
    tones = np.where(hz > 0, 12 * np.log2(np.maximum(hz, 1.0) / middle), 0.0)
    # Only the melody is stretched, not the tremble within it.
    k = np.hanning(9)
    weight = np.convolve(hz > 0, k, "same")
    calm = np.convolve(tones, k, "same") / np.maximum(weight, 1e-6)
    ratio = 2 ** (np.clip(up + (swing - 1.0) * calm, -MOST, MOST) / 12.0)
    marks = _marks(x, hz, rate)
    places = np.array([m[0] for m in marks])
    out, weights = np.zeros(len(x) + rate // 10), np.zeros(len(x) + rate // 10)
    hop, at, i = int(rate * HOP_S), float(places[0]), 0
    while at < len(x):
        while i + 1 < len(places) and abs(places[i + 1] - at) <= abs(places[i] - at):
            i += 1
        place, t, voiced = marks[i]
        a, b = place - t, place + t
        begin = int(round(at)) - t
        w = np.hanning(2 * t + 1)[:2 * t]
        lo = max(0, -a, -begin)
        hi = min(2 * t, len(x) - a, len(out) - begin)
        if hi > lo:
            out[begin + lo:begin + hi] += x[a + lo:a + hi] * w[lo:hi]
            weights[begin + lo:begin + hi] += w[lo:hi]
        if voiced:
            f = rate / float(t)
            at += rate / min(HIGHEST, max(LOWEST, f * ratio[min(len(ratio) - 1, int(at) // hop)]))
        else:
            at += t
    out = out / np.maximum(weights, 0.5)
    out = out[:len(x)]
    return np.clip(out * min(1.0, 32000.0 / max(1.0, np.abs(out).max())), -32768, 32767).astype("<i2").tobytes()
