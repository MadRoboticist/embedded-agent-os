#!/usr/bin/env python3
"""
Records people driving the robot. The operator picks which recordings to train on.

While a person drives (Xbox, built-in joystick or web controls) this saves, 5 times a second,
what every sensor says, and the wheel, speed dial and arm commands: the pictures of all cameras (each other
row for those beside the main one), what the laser scanner and the depth camera measure around him, the motion
sensor, and where he is by all of them together. What he doesn't have, or what fails, is left out. The agent's own motion is never
recorded. Files are in $AGENT_WEIGHTS_ROOT/driving:
  sessions/<time>/log.jsonl, 00001.jpg, 00001-front.jpg, 00001-back.jpg, ...   one folder per drive. The empty files
                                              QUEUED, TRAINED and TEST mark its state
  lessons/                                    frames and embeddings used for training

Drives with less than PAUSE_S between them are one session. The web UI shows a session as one package,
to queue, label or delete as a whole, and its drives as the parts of it.

Nothing is trained on until the operator queues a drive in the web UI. Then each session
gets a low-priority "drive_learn" job, which picks up to MAX_LESSONS moments from its drives, balanced across moves,
and trains the "driving" index: what his sensors say now and where he was a few seconds later in, the move that
got him there out, in the words robot_language.parse() accepts. Where the person wanted to go can't be seen in any
picture, so without that place left and right would both be good answers and there would be nothing to learn. He isn't told
what the person was doing, because then he would learn to repeat that. Chat is never routed to that index. Canceling the job puts its drives back to
not queued. Deleting a drive also deletes the lessons made from it.

One drive in four is never trained on (TEST marks it). He is asked for the move at moments of those
drives, the same way as live, and new training is kept only if he gets no worse.

The operator can label a moment or a whole drive with what happened (labels.json). He learns the
labels as answers to "What is happening?". A drive marked "the wheels didn't move" teaches him no moves.

A move is what the stick does, the way people drive: which way it is pushed, also a little to one side (WAYS), and how far.
The speed setting is a control of its own, so it is not part of the move. Where he pulls to one side by himself, a person
holds against it. That is taken out ("pull" in the log, see steering.py): what he learns is the way he went.

With suggestions on, he says what he would do while a person drives. He never acts on it.

A session in which he was told to move for less than the shortest time a person set (SHORTEST_S at first), all its drives together, is not kept. That is
known only when it is over, PAUSE_S after its last drive: until then FRESH marks them, and nothing is judged (_settle). Sessions from before stay until a person
deletes them, but he doesn't train on them. One with a label or a grade counts however short it is. See short(). What leaves the queue because the time
was changed is marked SHORT, and comes back when it is changed again.

Environment: ROBOT_RECORD=0 disables it, ROBOT_RECORD_MAX_MB (default 12000) limits the
recordings: the oldest are deleted, trained ones first, ROBOT_LESSONS (default 24) is lessons per training job.

Python 3.6 compatible.
"""
import bisect
import collections
import json
import math
import os
import random
import re
import shutil
import threading
import time
import zlib

import bag
import camera_set
import lora_trainer
import motion_priority
import robot_language
import trt_detector
import weight_index

ROOT = os.path.join(weight_index.INDEX_ROOT, "driving")
SESSIONS = os.path.join(ROOT, "sessions")
LESSONS = os.path.join(ROOT, "lessons")
SETTINGS = os.path.join(ROOT, "settings.json")

INDEX = "driving"
KIND, CONTEST = "drive_learn", "drive_contest"
CONTEST_EVERY, CONTEST_LESSONS = 24, 72       # new lessons before new weights compete again, and how many those get
GETS_THERE = "Which move gets you there?"      # every question about a move ends so
SYSTEM = "You drive a robot and see through its camera. Answer shortly."
WHAT = "These are the views 1 second ago, half a second ago and now. What is happening?"
STILL = 2.0                     # mean change of 32x32 gray pictures in a second, at most, when nothing moves
VIEWS_S = (1.0, 0.5, 0.0)       # how long before each view was taken, for "What is happening?"
FORMAT = 4                      # of the lessons. Up to 3 they asked for the next move without saying where to, which no picture can tell
# Around the stick, clockwise from straight forward
WAYS = ("drive forward", "drive forward bearing right", "turn right", "drive backward bearing right",
        "drive backward", "drive backward bearing left", "turn left", "drive forward bearing left")
STRAIGHT, TURNING = 12, 55      # degrees off straight: less is straight, more is turning on the spot
TEST_EVERY, TESTS = 4, 24       # one drive in four is for testing, and the moments asked about
PERIOD_S = 0.2
CONTROL_PERIOD_S = 0.05     # ~20 Hz analog stick, dial and arm recording (controls.jsonl)
SOME = 15                       # rows that tell whether the pictures come often enough
TAIL_S = 2.0             # keep recording this long after the last movement, to capture stops
MAX_SESSION_S = 600.0
PAUSE_S = 300.0          # a longer pause than this begins a new session
MIN_MOVING_ROWS = 3
SETTLE_S = 20.0          # how often to look whether a session is over
SHORTEST_S, SHORTEST_MOST_S = 3.0, 120.0     # he has to be told to move for so long in a whole session, or it is not kept; the most that can be set. 0: all are
LOOKAHEAD_S = 1.0        # a lesson is the main move in the second after its frame
MIN_FREE_MB = 1000
KEEP_LESSONS = 4000      # views
INTERRUPTED = "Interrupted by Fix model"


def _env_int(name, default, lo):
    try:
        return max(lo, int(os.environ.get(name, default)))
    except ValueError:
        return default


MAX_MB = _env_int("ROBOT_RECORD_MAX_MB", 12000, 50)
TOO_NARROW = "too narrow to judge: his test drives show fewer than 3 different pieces of driving"
KEPT_FOR_TESTS = "Not trained on: kept to test him, as one drive in four is."
RETRY_S, RETRIES, MEMORY_WAIT_S = 600, 3, 20       # when there was no memory for the picture encoder
MAX_LESSONS = _env_int("ROBOT_LESSONS", 24, 4)
MORE_LEAST, MORE_REST_S = 4, 86400     # moves left in a drive to go back to it when idle; how long to leave it after that failed


# ----------------------------------------------------------------- lessons

def move_words(row):
    """The main move in one log row, as a robot_language command without its time."""
    if drives(row):
        return stick_words(*stick(row))
    if row:
        left, right = row.get("left") or 0.0, row.get("right") or 0.0
        if max(abs(left), abs(right)) < 0.15:
            return "wait"
        side, power = ("left", left * robot_language.LEFT_ARM_UP) if abs(left) >= abs(right) else ("right", right)
        name = "move %s arm %s" % (side, "up" if power > 0 else "down")
        power = abs(power)
    return "%s at %d%%" % (name, _quarters(power))


def _quarters(power):
    return min(100, max(25, int(round(power * 4)) * 25))


def moving_s(rows):
    """For how many seconds the wheels or the arms were told to move."""
    return sum(min(b["t"] - a["t"], 2 * PERIOD_S) for a, b in zip(rows, rows[1:]) if move_words(a) != "wait")


def drives(row):
    return max(abs(row.get("x") or 0), abs(row.get("y") or 0)) >= 10


def stick(row):
    """(forward, right), -1..1, where he goes with it: what a person adds against his pull is taken out."""
    x, y = (row.get("x") or 0) / 100.0, (row.get("y") or 0) / 100.0
    return x, max(-1.0, min(1.0, y + (row.get("pull") or 0.0) * x))


def stick_words(x, y):
    off = math.degrees(math.atan2(abs(y), abs(x)))
    side = "right" if y > 0 else "left"
    name = "turn " + side if off > TURNING else ("drive forward" if x > 0 else "drive backward") + (" bearing " + side if off > STRAIGHT else "")
    return "%s with %d%% stick" % (name, _quarters(max(abs(x), abs(y))))


def near(a, b):
    """Whether two moves are the same or next to each other around the stick: nobody pushes it the same way twice."""
    return a == b or a in WAYS and b in WAYS and (WAYS.index(a) - WAYS.index(b)) % len(WAYS) in (1, len(WAYS) - 1)


def around(dots, every=10):
    """[(right, forward)] in meters -> how far away the nearest is in each direction, in cm: straight ahead first, then to the right all
    the way around, 0 where nothing came back."""
    out = [0] * (360 // every)
    for x, y in dots:
        k, d = int(((math.degrees(math.atan2(x, y)) + every / 2.0) % 360) // every), int(round(100 * math.hypot(x, y)))
        out[k] = d if not out[k] else min(out[k], d)
    return out


def read_log(path):
    """The rows of a finished drive. In each, everything is from the moment of its picture: see synced()."""
    clock = None
    try:
        with open(os.path.join(path, "clock.json")) as f:
            clock = json.load(f)
    except (OSError, IOError, ValueError):
        pass
    if clock is None:                           # an older one, or not finished
        return _rows(path, "log.jsonl")
    if not os.path.exists(os.path.join(path, "synced.jsonl")):
        rows = synced(_rows(path, "log.jsonl"), clock)
        try:
            with open(os.path.join(path, "synced.jsonl.tmp"), "w") as f:
                f.writelines(json.dumps(r, sort_keys=True) + "\n" for r in rows)
            os.replace(f.name, os.path.join(path, "synced.jsonl"))
        except (OSError, IOError):
            pass
        return rows
    return _rows(path, "synced.jsonl")


def _between(times, values, t, most):
    """values at t, on the line between the two around it, or None if those are farther apart than that."""
    i = bisect.bisect_left(times, t)
    if i < len(times) and abs(times[i] - t) < 1e-4:
        return values[i]
    if i == 0 or i == len(times) or times[i] - times[i - 1] > most:
        return None
    k = (t - times[i - 1]) / (times[i] - times[i - 1])
    return [a + (b - a) * k for a, b in zip(values[i - 1], values[i])]


def _nearest(times, t, most):
    i = bisect.bisect_left(times, t)
    some = [j for j in (i - 1, i) if 0 <= j < len(times)]
    j = min(some, key=lambda j: abs(times[j] - t)) if some else None
    return j if j is not None and abs(times[j] - t) <= most else None


def synced(rows, clock):
    """Each row again, for the moment when its picture was taken. As it was written, it has the newest of everything, and each is late by another time: the picture by
    a tenth of a second, that of another camera by up to two, the stick not at all. While he turns, they don't belong together.
    clock: {"began", "boot"}: the zero of the times in the rows. What the Mega was told and where he was is known more closely from bag.py."""
    began, bags = clock["began"], []
    if rows:
        for path in bag.find(began, began + rows[-1]["t"], clock.get("boot")):
            try:
                bags.append(bag.Bag(path, ("stat", "pose")))
            except (OSError, IOError):
                pass
    stats = sorted(((t - began, v) for b in bags for t, v in zip(*b.of("stat")) if v), key=lambda q: q[0])
    poses = sorted(((t - began, v["odo"]) for b in bags for t, v in zip(*b.of("pose")) if v.get("odo")), key=lambda q: q[0])
    if not poses:
        poses = [(r["t"], r["odo"]) for r in rows if r.get("odo")]
    s_at, p_at, p_is = [q[0] for q in stats], [q[0] for q in poses], [q[1] for q in poses]
    series = {}
    for k in ("scan", "deep", "spin"):
        have = sorted(((r["t"] - (r.get("ages") or {}).get(k, 0.0), r[k]) for r in rows if r.get(k) is not None), key=lambda q: q[0])
        series[k] = [q[0] for q in have], [q[1] for q in have]
    for k in ("front", "back"):
        have = sorted((((r.get("taken") or {}).get(k, r["t"]), r[k]) for r in rows if r.get(k)), key=lambda q: q[0])
        series[k] = [q[0] for q in have], [q[1] for q in have]
    r_at, hand = [r["t"] for r in rows], [[r.get(k) or 0 for k in ("x", "y", "left", "right")] for r in rows]
    out, last = [], None
    for n, r in enumerate(rows):
        new = dict((k, v) for k, v in r.items() if k not in ("taken", "ages"))
        t = (r.get("taken") or {}).get("frame", r["t"])
        t = t if last is None or t > last else last + 0.001         # the same picture once more: the camera was late
        new["t"], last = round(t, 3), t
        i = bisect.bisect_right(s_at, t) - 1
        if n and t < r["t"] and rows[n - 1].get("by") == r.get("by"):
            x, y, left, right = _between(r_at, hand, t, 1.0) or hand[n]
            new.update(x=int(round(x)), y=int(round(y)), left=round(left, 2), right=round(right, 2))
        if i >= 0 and t - s_at[i] < 0.5 and r.get("by") in ("xbox", "joy") and stats[i][1].get("source") == r["by"]:
            new.update((k, stats[i][1].get(k) or 0) for k in ("x", "y", "dial"))
        odo = _between(p_at, p_is, t, 1.0)
        if odo is not None:
            new["odo"] = [round(v, 4) for v in odo]
        spin = _between(series["spin"][0], [[v] for v in series["spin"][1]], t, 1.0)
        if spin is not None:
            new["spin"] = round(spin[0], 1)
        for k in ("scan", "deep"):
            j = _nearest(series[k][0], t, 0.5)
            if j is not None:
                new[k] = series[k][1][j]
        for k in ("front", "back"):                         # only in rows that have one: the others find it as before
            j = _nearest(series[k][0], t, 0.3) if r.get(k) and r.get("frame") else None
            if j is not None:
                new[k] = series[k][1][j]
        out.append(new)
    return out


def _rows(path, name):
    rows = []
    try:
        with open(os.path.join(path, name)) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass          # cut short by a power loss
    except (OSError, IOError):
        pass
    return rows


def shots(row):
    """{"front", "floor" or "back": the picture of that camera}. With one camera in front that is the front one."""
    out = dict((k, row[k]) for k in ("front", "back") if row.get(k))
    if row.get("frame"):
        out["front" if row.get("main") == "front" else "floor"] = row["frame"]
    return out


def picture(row):
    """The one that stands for this row, or None."""
    return row.get("frame") or row.get("front") or row.get("back")


def shot(rows, i, camera):
    """The newest picture of that camera at row i. Those beside the main one are only in each other row."""
    for r in reversed(rows[max(0, i - 2):i + 1]):
        if shots(r).get(camera) and rows[i]["t"] - r["t"] <= 0.5:
            return shots(r)[camera]
    return None


def views(rows, t, camera=None):
    """[picture] of VIEWS_S before time t, or None if one is missing. camera: None for the main one.

    Before the first row he stood still, so the first view stands in for earlier ones."""
    get = lambda r: shots(r).get(camera) if camera else picture(r)
    rows = [r for r in rows if get(r)]
    out = []
    for back in VIEWS_S:
        want = max(t - back, rows[0]["t"]) if rows else 0
        near = min(rows, key=lambda r: abs(r["t"] - want), default=None)
        if near is None or abs(near["t"] - want) > PERIOD_S * (1.5 if camera else 1):
            return None
        out.append(get(near))
    return out


def main_stick(rows, t):
    """(forward, right) that the person drove with in the second after t, or None if he mostly didn't drive."""
    now = [r for r in rows if t <= r["t"] <= t + LOOKAHEAD_S]
    on = [stick(r) for r in now if drives(r)]
    if not on or len(on) * 2 <= len(now):
        return None
    x, y = [sum(s[k] for s in on) / len(on) for k in (0, 1)]
    if math.hypot(x, y) < 0.5 * sum(math.hypot(*s) for s in on) / len(on):       # forward, then back: not something in between
        return on[len(on) // 2]
    return x, y


def main_move(rows, t):
    """What the person mostly did in the second after t."""
    s = main_stick(rows, t)
    if s:
        return stick_words(*s)
    votes = {}
    for r in rows:
        if t <= r["t"] <= t + LOOKAHEAD_S and not drives(r):
            w = move_words(r)
            votes[w] = votes.get(w, 0) + 1
    return max(sorted(votes), key=votes.get) if votes else None


def kind(words):
    """The move without its speed, or None if it isn't one."""
    m = re.match(r"(drive (?:forward|backward)(?: bearing (?:left|right))?|turn (?:left|right)|move (?:left|right) arm (?:up|down)|wait)\b", (words or "").strip().lower())
    return m.group(1) if m else None


def read_labels(path):
    """{"stuck": the wheels didn't move, "labels": [{"frame": its moment or None for the whole drive, "text"}]}"""
    try:
        with open(os.path.join(path, "labels.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {"stuck": False, "labels": []}


def label_lessons(path):
    """[((frame path, ...), label)] for "What is happening?". A label for the whole drive gets three moments of it."""
    data, out = read_labels(path), []
    if not data["labels"]:
        return out
    rows = [r for r in read_log(path) if picture(r)]
    moving = [r for r in rows if move_words(r) != "wait"] or rows
    for l in data["labels"]:
        at = [r for r in rows if picture(r) == l["frame"]] if l["frame"] else [moving[len(moving) * k // 4] for k in (1, 2, 3)] if moving else []
        for r in at:
            files = tuple(os.path.join(path, f) for f in views(rows, r["t"], "front") or views(rows, r["t"]) or [])      # what happens is seen best ahead
            if files and all(os.path.isfile(f) for f in files) and (files, l["text"]) not in out:
                out.append((files, l["text"]))
    return out


def change(a, b):
    """How much two camera pictures differ, or None without OpenCV."""
    a, b = camera_set._thumb(a), camera_set._thumb(b)
    return None if a is None or b is None else float(abs(a - b).mean())


def pushed(row):
    """Whether the person clearly told the wheels to move."""
    return max(abs(row.get("x") or 0), abs(row.get("y") or 0)) >= 30


def looks_still(path):
    """Whether the camera view stayed the same while the wheels were told to move. None if that can't be told."""
    rows, found = [r for r in read_log(path) if r.get("frame")], []
    for a, b in zip(rows, rows[5:]):
        if pushed(a) and pushed(b) and b["t"] - a["t"] < 1.6:
            found.append((a, b))
    found = found[::max(1, len(found) // 9)][:9]
    diffs = []
    for pair in found:
        jpegs = []
        for r in pair:
            try:
                with open(os.path.join(path, r["frame"]), "rb") as f:
                    jpegs.append(f.read())
            except OSError:
                return None
        diffs.append(change(*jpegs))
    if len(diffs) < 3 or None in diffs:
        return None
    return sorted(diffs)[len(diffs) // 2] <= STILL


def _far(cm):
    return "%d cm" % (10 * int(round(cm / 10.0)))


def question(row, cameras, there, secs):
    """What he is asked at one moment. there: (right, forward, turn) of the place to get to, from where he is, in metres and radians."""
    say = ["Pictures now: %s." % ", ".join(cameras)] if cameras else []
    near, some = [], [g for g in (row.get("scan"), row.get("deep")) if g and len(g) == 36]
    for name, mid in (("ahead", 0), ("right", 9), ("behind", 18), ("left", 27)) if some else ():
        far = [g[(mid + k) % 36] for g in some for k in range(-4, 5) if g[(mid + k) % 36]]
        near += ["%s %s" % (name, _far(min(far)))] if far else []
    if near:
        say.append("Nearest things: %s." % ", ".join(near))
    if abs(row.get("spin") or 0) >= 5:
        say.append("You are turning %s." % ("right" if row["spin"] > 0 else "left"))
    say.append("Speed setting %d of 14." % (row.get("dial") or 0))
    right, forward, turn = there
    to = ["%s %s" % (_far(100 * abs(v)), names[v < 0]) for v, names in ((forward, ("ahead", "behind")), (right, ("right", "left"))) if abs(v) >= 0.05]
    if abs(turn) >= math.radians(8):
        to.append("turned %d degrees %s" % (5 * int(round(abs(math.degrees(turn)) / 5)), "right" if turn > 0 else "left"))
    return " ".join(say) + " The place to be in %g seconds: %s. " % (secs, ", ".join(to) or "right here") + GETS_THERE


def asks_move(prompt):
    return (prompt or "").endswith(GETS_THERE)


def session_lessons(path):
    """[((picture path, ...), move, question)], one for each second or so of a drive in which it is known where he went next.
    The pictures are of the front and floor camera, and of the back camera when he has to go back."""
    import goals
    if read_labels(path)["stuck"]:
        return []
    rows, out, last = read_log(path), [], None
    moves = goals.went(path, rows, measure=False)
    for i, row in enumerate(rows if moves else ()):
        if last is not None and row["t"] - last < LOOKAHEAD_S:
            continue
        now = rows[i:i + 12]
        s, words = main_stick(now, row["t"]), main_move(now, row["t"])
        if s is None and words != "wait":
            continue                            # his arms say nothing about the way
        order = goals.AHEAD_S if len(out) % 2 else goals.AHEAD_S[::-1]
        to = next(((there, secs) for there, secs in ((goals.ahead(rows, moves, i, secs), secs) for secs in order) if there and goals.tells(there, s)), None)
        if to is None:
            continue
        seen = [(k, os.path.join(path, f)) for k, f in ((k, shot(rows, i, k)) for k in (("front", "floor") if to[0][1] > -0.05 else ("front", "floor", "back"))) if f]
        if not seen or not all(os.path.isfile(f) for _, f in seen):
            continue
        last = row["t"]
        out.append((tuple(f for _, f in seen), "%s for 1 seconds" % words, question(row, [k for k, _ in seen], *to)))
    return out


def ask(jpegs, adapter=True, prompt=GETS_THERE):
    """The move he would make, asked exactly as in training. prompt: by question()."""
    import agent_router
    content = [{"type": "image_url", "image_url": {"url": agent_router._image_data_uri(j)}} for j in jpegs]
    with agent_router.LLM_LOCK:
        return agent_router.llama_chat([{"role": "system", "content": (weight_index.get_index(INDEX) or {}).get("system_prompt") or SYSTEM}, {"role": "user", "content": content + [{"type": "text", "text": prompt}]}],
                                       lora=weight_index.lora_request_for(INDEX if adapter else None)[0], max_tokens=24, temperature=0.0)


def spread(lessons, limit, keys):
    """Up to limit of the lessons, taking turns between the groups of the first key, and inside each between the groups of the
    next, and so on: every move, session and lighting gets its share, so that no one kind of moment drowns out the rest."""
    lessons = list(lessons)
    if len(lessons) <= limit or not keys:
        return lessons[:limit]
    groups = {}
    for item in lessons:
        groups.setdefault(keys[0](item), []).append(item)
    order = sorted(groups.values(), key=len)
    out, n = [], len(order)
    for i, items in enumerate(order):
        take = min(len(items), max(1, (limit - len(out)) // (n - i)))
        part = spread(items, take, keys[1:]) if len(keys) > 1 else [items[j * len(items) // take] for j in range(take)]
        out += part
    if len(out) < limit:                        # groups that were rounded down still have some
        rest = [x for x in lessons if not any(x is o for o in out)]
        out += rest[:limit - len(out)]
    return out[:limit]


def _session_of(item):
    frames = item[0] if isinstance(item, tuple) else None
    if frames is None:
        p = item
        frames = p.get("image_embs") or []
    where = DriveRecorder._which(frames)
    return where[0] if where else ""


def _move_of(item):
    reply = item[1] if isinstance(item, tuple) else item.get("reply") or ""
    return kind(reply) or reply


def _light_of(item):
    """The lighting of a moment, if it was recorded with it. "" if not."""
    if isinstance(item, tuple):
        return str(item[3]) if len(item) > 3 and item[3] is not None else ""
    return str(item.get("light") or "")


def spread_lessons(lessons, limit):
    """Balanced over moves, then sessions (places), then lighting if it is known."""
    return spread(lessons, limit, [_move_of, _session_of, _light_of])


def _evenness(counts):
    """Normalized entropy: 1 when every class has the same share, 0 when there is only one."""
    n, k = sum(counts), len(counts)
    if k <= 1 or n <= 0:
        return 0.0 if k <= 1 else 1.0
    h = -sum(c / float(n) * math.log(c / float(n)) for c in counts if c)
    return round(h / math.log(k), 2)


def _cover(items, moves_known):
    moves, sessions = {}, {}
    for x in items:
        m = _move_of(x)
        if m:
            moves[m] = moves.get(m, 0) + 1
        d = _session_of(x)
        sessions[d] = sessions.get(d, 0) + 1
    return {"n": len(items), "moves": dict(sorted(moves.items())), "of_moves": [len(moves), len(moves_known)], "move_evenness": _evenness(list(moves.values())),
            "sessions": len(sessions), "session_evenness": _evenness(list(sessions.values()))}


def coverage(train, tests, known=()):
    """How well a round's training set and test set cover the moves and the sessions."""
    moves_known = set(m for m in (_move_of(x) for x in list(known) + list(train) + list(tests)) if m)
    return {"train": _cover(train, moves_known), "test": _cover(tests, moves_known)}


def said_coverage(c):
    if not c:
        return ""
    t, s = c["train"], c["test"]
    return " Coverage: %d of %d moves, evenness %.2f, %d sessions; test set %d of %d moves, evenness %.2f." % (
        t["of_moves"][0], t["of_moves"][1], t["move_evenness"], t["sessions"], s["of_moves"][0], s["of_moves"][1], s["move_evenness"])


def pick_lessons(lessons, limit):
    """Take turns between the different moves, so driving straight does not drown out the rest."""
    groups = {}
    for item in lessons:
        groups.setdefault(kind(item[1]) or item[1], []).append(item)
    out = []
    todo = sorted(groups.values(), key=len)
    for n, items in enumerate(todo):
        take = min(len(items), max(1, (limit - len(out)) // (len(todo) - n)))
        out += [items[i * len(items) // take] for i in range(take)]
    return out[:limit]


class Stopped(Exception):
    pass


# ----------------------------------------------------------------- recorder

class DriveRecorder(object):
    def __init__(self, control, grab_frame, why_dark=None):
        """control() returns what a person is commanding now, or None. grab_frame() returns a JPEG or None, why_dark() then says why."""
        self._why_dark = why_dark or (lambda: "")
        self.steering = None        # steering.Steering, once the cameras run
        self.sensors = None         # sensors(): what the laser scanner, the depth camera and the motion sensor say and where he is, or None
        self.cameras = {}           # {"front" and "back": () -> JPEG or None}, those beside the main one
        self._each = 0
        self._went = None           # what it had seen at the last row
        self._control = control
        self._grab = grab_frame
        self._quit = threading.Event()
        self._thread = None
        self._path = None
        self._log = None
        self._controls_log = None
        self._recent_controls = collections.deque(maxlen=80)
        self._last_frame_at = 0.0
        self.head = None
        self.embed_live = None      # optional ([jpg, ...]) -> pooled embedding for live suggestions
        self._began = self._active_at = 0.0
        self._count = self._moving = 0
        self._want = False          # drives are marked QUEUED but have no job yet
        self._more_at = 0.0                     # nothing was left to learn: not before this
        self._later, self._tries = 0.0, {}      # not before this; failed for lack of memory, by drive
        self._checked = 0.0
        self._first = None          # the drives of a job that was interrupted: they go first
        self._busy = ()             # drives being trained on now
        self._slow = False          # training makes this drive's pictures come late
        self._recent = collections.deque(maxlen=75)     # the last rows, with their pictures
        self._suggesting = threading.Event()
        self._goals_lock = threading.Lock()
        self.goals, self._goals_at, self._goals_busy = None, time.monotonic() + 120.0, False      # goals.Model; when to look for something new to learn
        self.goals_said = None
        self.suggestion = None
        self.blind = False          # driven now, but not recorded: the camera gives no picture
        self.still = False          # told to move, but the view doesn't change
        self.ahead = lambda: None   # () -> JPEG of the camera that looks ahead if the main one looks at the floor ("" without a picture), else None
        self._views, self._stills = collections.deque(maxlen=5), None       # of that one: bare concrete never changes
        self._lock = threading.RLock()
        self._infos = {}
        self._moved = {}            # moving_s() of the saved drives
        self._settle_at = 0.0       # when to look for sessions that are over
        self._spans = {}
        self._summary = {"drives": 0, "queued": 0, "new": 0, "mb": 0}
        self.note = ""
        self._settings = {}
        self.on = os.environ.get("ROBOT_RECORD", "1").strip().lower() not in ("0", "false", "no", "off")
        try:
            with open(SETTINGS) as f:
                self._settings = json.load(f)
            self.on = self.on and bool(self._settings.get("record", True))
        except (OSError, IOError, ValueError, AttributeError):
            pass

    def start(self):
        for d in (SESSIONS, LESSONS):
            if not os.path.isdir(d):
                os.makedirs(d)
        self._upgrade()
        self._check_trained()
        self._queue_again()
        self._give_back()
        self._mended()
        self._tidy()
        self._load_head()
        self._want = bool(self.queued())
        self._thread = threading.Thread(target=self._run, name="drive-recorder")
        self._thread.daemon = True
        self._thread.start()
        t = threading.Thread(target=self._suggest_loop, name="drive-suggestions")
        t.daemon = True
        t.start()
        return self

    def stop(self, wait_s=2.0):
        self._quit.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(wait_s)

    def shortest(self):
        """So many seconds he has to be told to move in a whole session, or it isn't kept. 0: every one counts."""
        v = self._settings.get("shortest")
        return float(v) if isinstance(v, (int, float)) and 0 <= v <= SHORTEST_MOST_S else SHORTEST_S

    def set_shortest(self, seconds):
        if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not 0 <= seconds <= SHORTEST_MOST_S:
            return {"ok": False, "error": "Choose 0 to %d seconds. 0 keeps every drive." % SHORTEST_MOST_S}
        with self._lock:
            try:
                self._save(shortest=round(float(seconds), 1))
            except OSError as e:
                return {"ok": False, "error": "Could not save the setting: %s" % e}
            short = self._short()
            out = [p for p in self.queued() if p not in self._busy and p in short]
            self._unqueue(out)
            for p in out:
                self._mark(p, "SHORT", True)
            for p in self._paths():             # those that left the queue only because of this
                if p not in short and os.path.exists(os.path.join(p, "SHORT")):
                    self._mark(p, "SHORT", False)
                    self._mark(p, "QUEUED", self._state(p) != "test")
                    self._want = True
            self._recount()
            self._more_at = self._goals_at = 0.0
        return {"ok": True, "shortest": self.shortest()}

    def moved(self, path):
        """moving_s() of one saved drive."""
        name = os.path.basename(path)
        if name not in self._moved:
            self._moved[name] = moving_s(read_log(path))
        return self._moved[name]

    @staticmethod
    def _told_about(path):
        """Whether a person said something about this drive."""
        if read_labels(path)["labels"]:
            return True
        try:
            with open(os.path.join(path, "own.json"), encoding="utf-8") as f:         # one he drove himself, with its grade
                return bool(json.load(f).get("grade"))
        except (OSError, ValueError, AttributeError):
            return False

    def _goes_on(self, group):
        """Whether more may still come to this session, the newest."""
        span = self._span(group[-1])
        return self._path is not None or span is not None and time.time() - span[1] <= PAUSE_S + 5.0

    def _short(self):
        """The saved drives of all sessions that are too short as a whole. Never one that tests him."""
        least, out = self.shortest(), set()
        groups = self._sessions() if least else []
        for g in groups:
            if g is groups[-1] and self._goes_on(g) or any(map(self._told_about, g)) or sum(map(self.moved, g)) >= least:
                continue
            out.update(p for p in g if not os.path.exists(os.path.join(p, "TEST")))
        return out

    def short(self, path):
        """Whether the session of this saved drive is too short to train on."""
        return path in self._short()

    def _settle(self):
        """Sessions that are over by now: one that is too short goes, if all of it was recorded since this was looked at last."""
        with self._lock:
            groups = self._sessions()
            short = self._short()
            for g in groups:
                fresh = [p for p in g if os.path.exists(os.path.join(p, "FRESH"))]
                if not fresh or g is groups[-1] and self._goes_on(g):
                    continue
                if len(fresh) == len(g) and all(p in short and self._state(p) == "new" for p in g):
                    self.note = "Not kept: a drive in which he was told to move for %.1f s in all. The shortest drive to keep is %g s." % (sum(map(self.moved, g)), self.shortest())
                    self._delete(g)
                    continue
                for p in fresh:
                    self._mark(p, "FRESH", False)
            self._recount()

    def short_ones(self):
        """[the names of the drives] of each saved session that is too short, oldest first."""
        with self._lock:
            short = self._short()
            return [[os.path.basename(p) for p in g if p in short] for g in self._sessions() if any(p in short for p in g) and not any(p in self._busy for p in g)]

    def delete_short(self, ids):
        """Those that the page showed, as far as they still are too short. What bag.py recorded meanwhile stays."""
        with self._lock:
            known = set(n for g in self.short_ones() for n in g)
            paths = [os.path.join(SESSIONS, i) for i in ids if i in known] if isinstance(ids, list) else []
            if not paths:
                return {"ok": False, "error": "There are none to delete any more."}
            self._delete(paths)
            self._drop_jobs()
            self._recount()
            return {"ok": True, "count": len(paths)}

    def _delete(self, paths):
        for p in paths:
            for kept in (self._infos, self._moved):
                kept.pop(os.path.basename(p), None)
            shutil.rmtree(p, ignore_errors=True)
            self._forget(p)

    def set_on(self, on):
        self.on = bool(on)
        try:
            self._save(record=self.on)
        except OSError as e:
            return {"ok": False, "error": "Could not save the setting: %s" % e}
        return {"ok": True, "record": self.on}

    def _save(self, **new):
        self._settings = dict(self._settings, **new)
        with open(SETTINGS + ".tmp", "w") as f:
            json.dump(self._settings, f)
        os.replace(SETTINGS + ".tmp", SETTINGS)

    def _upgrade(self):
        """Lessons that ask for the next move without saying where to are no longer used. The file they were in stays, renamed. His drives stay trained: what
        can be learned from them comes back as new lessons, by itself when he is idle."""
        if self._settings.get("format") == FORMAT:
            return
        self._clear_lessons(lambda r: r.get("excluded") or r.get("prompt") == WHAT or asks_move(r.get("prompt")))
        self._save(format=FORMAT, test=None)

    @staticmethod
    def _clear_lessons(keep):
        """Only those for which keep(record) is true go on being used. All of them stay on the SSD in a file of their own."""
        path, old = weight_index._examples_path(INDEX), weight_index.load_examples(INDEX, excluded=True)
        left = [r for r in old if keep(r)]
        if len(left) == len(old):
            return
        shutil.copyfile(path, "%s.%s.off" % (path, time.strftime("%Y%m%d-%H%M%S")))
        weight_index.rewrite_examples(INDEX, left)

    def reset(self):
        """A person wants him to learn to drive again from nothing. Nothing is deleted: his weights and lessons are renamed, and all of his drives
        are new again."""
        import experts
        import goals
        import study_log
        with self._lock, self._goals_lock:
            if self._busy or any(j.get("kind") in (KIND, CONTEST) and j.get("state") == "running" for j in lora_trainer.active_jobs()):
                return {"ok": False, "error": "He is training on a drive now. Cancel that training first, then reset."}
            lora_trainer.set_aside_lora(INDEX)
            study_log.forget(INDEX)
            experts.forget(INDEX)
            self._clear_lessons(lambda r: r.get("excluded"))
            for p in self._paths():
                self._mark(p, "TRAINED", False)
                self._result(p, "")
            goals.forget()
            self._set_aside_head()
            self.goals, self.goals_said, self._goals_at = None, None, 0.0
            self.suggestion = None
            self._suggesting.clear()
            self._save(test=None, head=None, contest=0, contest_wait=0, more_rest={}, reflexes_lead=None, reset=int(time.time()))
            self._recount()
            return {"ok": True}

    def _queue_again(self):
        """Once: the encoder of older versions failed on every picture, and drives that were queued were dropped for it."""
        if self._settings.get("encoder_fixed"):
            return
        for p in self._paths():
            if self._state(p) == "new" and "invalid n_embd" in self._result_of(p):
                self._mark(p, "QUEUED", True)
                self._result(p, "")
        self._save(encoder_fixed=True)

    def _mended(self):
        """Once: one damaged picture ended the training of whole drives (lora_trainer.mend_pictures). Those are queued again."""
        if self._settings.get("mended"):
            return
        for p in self._paths():
            if self._state(p) == "new" and "LoRA trainer failed (exit 2)" in self._result_of(p):
                self._mark(p, "QUEUED", True)
                self._result(p, "")
        self._save(mended=True)

    def _give_back(self):
        """Once: older versions threw out training after a test that could not tell. Those drives get another chance."""
        if self._settings.get("given_back"):
            return
        for p in self._paths():
            if self._state(p) == "new" and "made him worse" in self._result_of(p):
                self._mark(p, "QUEUED", True)
                self._result(p, "")
        self._save(given_back=True)

    def _check_trained(self):
        """Older versions also marked drives as trained when the training was not kept. Without any adapter none of them is."""
        wrong = [p for p in self._paths() if os.path.exists(os.path.join(p, "TRAINED"))]
        if not wrong or lora_trainer.current_lora(INDEX):
            return
        for p in wrong:
            self._mark(p, "TRAINED", False)
            self._result(p, "Was listed as trained, but nothing he learned from it is in use.")
        path = weight_index._examples_path(INDEX)
        if os.path.exists(path):            # or those moments would be left out as already learned
            os.replace(path, "%s.%s.off" % (path, time.strftime("%Y%m%d-%H%M%S")))

    def _load_head(self):
        try:
            import drive_head
            self.head = drive_head.DriveHead.load(drive_head.model_path(ROOT))
        except Exception:
            self.head = None

    def _set_aside_head(self):
        try:
            import drive_head
            hp = drive_head.model_path(ROOT)
            if os.path.isfile(hp):
                os.replace(hp, "%s.%s.off" % (hp, time.strftime("%Y%m%d-%H%M%S")))
        except Exception:
            pass
        self.head = None

    def status(self):
        return dict(self._summary, on=self.on, recording=self._path is not None, note=self.note, still=self.still, blind=self.blind,
                    suggest=self._suggesting.is_set(), suggestion=self.suggestion, test=self._settings.get("test"), head=self._settings.get("head") or "", goals=self._goals_words(), learned=self._has_learned())

    _known = -99.0, False

    def _has_learned(self):
        """The page asks for the status every second, and this reads the whole list of topics from the SSD."""
        now = time.monotonic()
        if now - self._known[0] > 5.0:
            self._known = now, bool(lora_trainer.current_lora(INDEX) or (self.head is not None and self.head.ok))
        return self._known[1]

    def _goals_words(self):
        if self.goals_said is None:             # after a start: what the last test said
            try:
                import goals
                self.goals_said = goals.words(goals.kept())
            except ImportError:
                self.goals_said = ""
        return self.goals_said

    def _run(self):
        while not self._quit.is_set():
            t0 = time.monotonic()
            try:
                self._tick_control(t0)
                if t0 - self._last_frame_at >= PERIOD_S - 0.005:
                    self._last_frame_at = t0
                    self._tick(t0)
                    if self._path is None and t0 >= self._goals_at and not self._goals_busy:
                        self._goals_at, self._goals_busy = t0 + 600.0, True
                        threading.Thread(target=self._learn_goals, name="goals", daemon=True).start()
                    if self._path is None and t0 - self._checked > 2.0:
                        self._checked = t0
                        for job in self._jobs("canceled"):
                            self._canceled(job)             # canceled before it ran
                        if t0 >= self._settle_at:
                            self._settle_at = t0 + SETTLE_S
                            self._settle()
                        if self._want and t0 >= self._later:
                            self._want = not self._submit()
            except Exception as e:
                self.note = "Recording problem: %s" % str(e)[:120]
                print("[record] %s" % e)
                self._close()
                self._quit.wait(2.0)
            self._quit.wait(max(0.005, CONTROL_PERIOD_S - (time.monotonic() - t0)))
        self._close()

    def _tick_control(self, now):
        """Record analog stick, speed dial and arm commands at ~20 Hz into controls.jsonl."""
        c = self._control() if self.on else None
        if c is None:
            if self._path is None:
                self._recent_controls.clear()
            return
        x = c.get("x") or 0
        feel = self.steering
        pull = round(feel.pull(x), 3) if feel is not None else 0.0
        sample = {
            "at": now,
            "x": x,
            "y": c.get("y") or 0,
            "dial": c.get("dial") or 0,
            "left": c.get("left") or 0.0,
            "right": c.get("right") or 0.0,
        }
        if pull:
            sample["pull"] = pull
        if self._path is not None and self._controls_log is not None:
            self._write_control(sample)
        else:
            self._recent_controls.append(sample)

    def _write_control(self, sample):
        out = dict((k, v) for k, v in sample.items() if k != "at")
        out["t"] = round(sample["at"] - self._began, 3)
        self._controls_log.write(json.dumps(out, sort_keys=True) + "\n")

    def _tick(self, now):
        c = self._control() if self.on else None
        moving = c is not None and move_words(c) != "wait"
        self.blind = False
        if moving:
            self._active_at = now
        row = dict(c or {"by": "", "x": 0, "y": 0, "dial": 0, "left": 0.0, "right": 0.0}, at=now)
        self._feel(row)
        if self._path is None:
            if c is None:
                self._recent.clear()
                return
            self._recent.append((row, self._grab()))
            if not moving:
                return
            # Start with the last second, so that he also learns what makes a person set off
            before = [r for r in self._recent if now - r[0]["at"] <= VIEWS_S[0] + PERIOD_S]
            if not any(jpg or r.get("pics") for r, jpg in before):       # nothing to learn from. It begins as soon as there is a picture
                why = self._why_dark()
                self.note = "Not recorded at %s: no picture from the camera%s." % (time.strftime("%H:%M"), " (%s)" % why.rstrip(". ") if why else "")
                self.blind = True
                return
            if not self._open(before[0][0]["at"]):
                return
            for r, jpg in before:
                self._write(r, jpg)
        elif not self.on or now - self._active_at > TAIL_S or now - self._began > MAX_SESSION_S:
            self._close()
            return
        else:
            self._recent.append((row, self._grab()))
            self._write(*self._recent[-1])
        self._log.flush()
        if self._controls_log is not None:
            self._controls_log.flush()
        self._moving += moving
        self._make_room()
        if self._count % 5 == 0:
            self._watch_view(now)

    def _make_room(self):
        """Training goes on while the joystick or the Xbox drives him, but the recording comes first: the trainer gets what is left of the
        processor, and waits until the drive is over if the pictures come too slowly all the same."""
        if self._count % SOME == 0:
            lora_trainer.yield_running_trainer_to_user()
        last = list(self._recent)[-SOME - 1:]
        if not self._slow and len(last) > SOME and self._count > SOME and lora_trainer.trains_now():
            new = sum(1 for a, b in zip(last, last[1:]) if b[1] and b[1] != a[1])       # the same one twice: the camera is late
            if new / max(0.1, last[-1][0]["at"] - last[0][0]["at"]) < 0.75 / PERIOD_S:
                self._slow = True
                print("[record] %d new pictures in %.1f s, so training waits" % (new, last[-1][0]["at"] - last[0][0]["at"]))
        if self._slow:
            motion_priority.note_use()

    def _feel(self, row):
        """Add how he pulls to one side by himself, and how far the cameras saw him move and turn since the last row."""
        try:
            more = self.sensors() if self.sensors is not None else None
        except Exception as e:              # a drive is worth more than what a sensor adds to it
            print("[record] sensors: %r" % e)
            more = None
        row.update(more or {})
        self._each += 1
        if self._each % 2 == 0 and self.cameras:       # twice a second is enough for them, and the wheels come first
            row["pics"] = {}
            for k, get in self.cameras.items():
                try:
                    jpg = get()
                except Exception as e:
                    print("[record] %s camera: %r" % (k, e))
                    jpg = None
                if jpg:
                    row["pics"][k] = jpg
        feel = self.steering
        if feel is None:
            return
        pull = feel.pull(row["x"])
        if pull:
            row["pull"] = round(pull, 3)
        was, self._went = self._went, (feel.way, feel.turn, list(feel.gaps))
        if was and was[2] == self._went[2]:
            row["went"] = [round(self._went[0] - was[0], 3), round(self._went[1] - was[1], 4)]

    def _watch_view(self, now):
        """Notice within seconds that the wheels are told to move and the camera sees no change."""
        last = [(r, jpg) for r, jpg in self._recent if now - r["at"] <= 3.0 and jpg]
        self.still = False
        view = self.ahead()
        if view is not None:
            self._stills = self._stills or []
            if not view:                    # bare floor alone can't tell
                return
            self._views.append((now, view))
            rows = [r for r, _ in self._recent if now - r["at"] <= 3.0]
            views = [v for t, v in self._views if now - t <= 3.0]
            if len(rows) >= 12 and all(pushed(r) for r in rows) and len(views) >= 3:
                diffs = [change(views[0], views[k]) for k in (len(views) // 2, -1)]
                self.still = None not in diffs and max(diffs) <= STILL
                self._stills.append(self.still)
        elif len(last) >= 12 and all(pushed(r) for r, _ in last):
            diffs = [change(last[0][1], last[k][1]) for k in (len(last) // 2, -1)]
            self.still = None not in diffs and max(diffs) <= STILL

    def _write(self, row, jpg):
        row["t"] = round(row["at"] - self._began, 3)
        self._count += 1
        row["taken"] = {}
        if jpg:
            row["frame"] = "%05d.jpg" % self._count
            with open(os.path.join(self._path, row["frame"]), "wb") as f:
                f.write(jpg)
            self._dated(row, "frame", jpg, row["frame"])
        for k, more in (row.get("pics") or {}).items():
            row[k] = "%05d-%s.jpg" % (self._count, k)
            with open(os.path.join(self._path, row[k]), "wb") as f:
                f.write(more)
            self._dated(row, k, more, row[k])
        self._log.write(json.dumps(dict((k, v) for k, v in row.items() if k not in ("at", "pics")), sort_keys=True) + "\n")

    def _dated(self, row, key, jpg, name):
        """When that picture was taken, if its camera tells, for the row and for bag.py."""
        at = getattr(jpg, "at", None)
        if at is not None:
            row["taken"][key] = round(at - self._began, 3)
            bag.put("pic", at, {"cam": "main" if key == "frame" else key, "file": "%s/%s" % (os.path.basename(self._path), name)})

    def _open(self, now):
        st = os.statvfs(ROOT)
        if st.f_bavail * st.f_frsize < MIN_FREE_MB * 1048576:
            self.note = "Not recording: less than %d MB free on the disk." % MIN_FREE_MB
            return False
        name = time.strftime("%Y%m%d-%H%M%S")
        path, n = os.path.join(SESSIONS, name), 1
        while os.path.exists(path):
            n += 1
            path = os.path.join(SESSIONS, "%s-%d" % (name, n))
        os.makedirs(path)
        self._log = open(os.path.join(path, "log.jsonl"), "w")
        self._controls_log = open(os.path.join(path, "controls.jsonl"), "w")
        self._path, self._began, self._count, self._moving = path, now, 0, 0
        for s in list(self._recent_controls):
            if s["at"] >= now:
                self._write_control(s)
        self._slow = False
        self.note = ""
        return True

    def _close(self):
        if self._path is None:
            return
        path, self._path = self._path, None
        self._log.close()
        if self._controls_log is not None:
            self._controls_log.close()
            self._controls_log = None
        self._recent_controls.clear()
        with open(os.path.join(path, "clock.json"), "w") as f:
            json.dump({"began": self._began, "boot": bag.boot()}, f)
        if self._stills is not None:        # the pictures of the floor that were recorded don't say it later either
            with open(os.path.join(path, "still.json"), "w") as f:
                json.dump(sum(self._stills) > len(self._stills) / 2.0 if len(self._stills) >= 3 else None, f)
        self._views.clear()
        self._stills = None
        self._recent.clear()
        self.still = False
        if self._moving < MIN_MOVING_ROWS:
            shutil.rmtree(path, ignore_errors=True)      # a bumped stick
        else:
            self._mark(path, "FRESH", True)
        self._tidy()

    def _tidy(self):
        """Delete drives over the size limit, and old lessons."""
        with self._lock:
            sizes = []
            for path in self._paths():
                sizes.append((self._state(path), path, sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))))
            total = sum(x[2] for x in sizes)
            for state in ("trained", "new", "test"):
                for item in [x for x in sizes if x[0] == state]:
                    if total > MAX_MB * 1048576:
                        shutil.rmtree(item[1], ignore_errors=True)
                        total -= item[2]
        for name in sorted(n for n in os.listdir(LESSONS) if n.endswith(".jpg"))[:-KEEP_LESSONS]:
            self._remove_lesson(name)
        self._summary["mb"] = int(total / 1048576)
        self._recount()

    def _recount(self):
        """Counts sessions, as the lists in the web UI do."""
        groups = self._sessions()
        lists = [set(self._lists(g).values()) for g in groups]
        self._summary = dict(self._summary, drives=len(groups), queued=sum("queue" in l for l in lists), new=sum("new" in l for l in lists))

    def _span(self, path):
        """(begin, end) of a drive in seconds, or None if its name is no time."""
        name = os.path.basename(path)
        if name not in self._spans:
            try:
                begin = time.mktime(time.strptime(name[:15], "%Y%m%d-%H%M%S"))
            except (ValueError, OverflowError):
                return None
            last = 0.0
            try:
                with open(os.path.join(path, "log.jsonl"), "rb") as f:
                    f.seek(max(0, os.path.getsize(f.name) - 4000))
                    for line in f.read().decode("utf-8", "replace").splitlines():
                        try:
                            last = max(last, float(json.loads(line)["t"]))
                        except (ValueError, KeyError, TypeError):
                            pass                        # the cut first line, or a power loss
            except (OSError, IOError):
                pass
            self._spans[name] = (begin, begin + last)
        return self._spans[name]

    def _sessions(self):
        """The finished drives as [[path, ...], ...], oldest first: without a long pause between them they belong together."""
        out, end = [], None
        for p in self._paths():
            span = self._span(p)
            if out and span and end is not None and span[0] - end <= PAUSE_S:
                out[-1].append(p)
            else:
                out.append([p])
            end = max(span[1], end or 0) if span else None
        return out

    def _lists(self, group):
        """{path: "new", "queue" or "done"} for one session. Its test drives go along with the others."""
        states = dict((p, self._state(p)) for p in group)
        has = set(states.values())
        test = "queue" if "queued" in has else "done" if "trained" in has or "new" not in has else "new"
        return dict((p, {"queued": "queue", "trained": "done", "new": "new"}.get(s, test)) for p, s in states.items())

    @staticmethod
    def _remove_lesson(jpg):
        for f in (jpg, jpg[:-4] + ".emb.bin"):
            try:
                os.remove(os.path.join(LESSONS, f))
            except OSError:
                pass

    def _paths(self):
        """All finished drives, oldest first."""
        return [p for p in (os.path.join(SESSIONS, n) for n in sorted(os.listdir(SESSIONS)))
                if p != self._path and os.path.isdir(p)]

    @staticmethod
    def _state(path):
        return "queued" if os.path.exists(os.path.join(path, "QUEUED")) else \
            "test" if os.path.exists(os.path.join(path, "TEST")) else \
            "trained" if os.path.exists(os.path.join(path, "TRAINED")) else "new"

    @staticmethod
    def _mark(path, name, on):
        f = os.path.join(path, name)
        if on:
            open(f, "w").close()
        elif os.path.exists(f):
            os.remove(f)

    def any_picture(self):
        """A picture from some recorded drive, as he saw places that he isn't in now. None without drives."""
        paths = self._paths()
        for path in random.sample(paths, min(3, len(paths))):
            names = [n for n in os.listdir(path) if n.endswith(".jpg")]
            if names:
                with open(os.path.join(path, random.choice(names)), "rb") as f:
                    return f.read()
        return None

    @staticmethod
    def _learned(path):
        return os.path.exists(os.path.join(path, "TRAINED"))

    @staticmethod
    def _which(files):
        """(drive, picture number) of the moment that these pictures or what was made of them show."""
        out = []
        for f in files:
            if f.endswith(".emb.bin"):
                out.append(tuple(os.path.basename(f)[:-len(".emb.bin")].rsplit("_", 1)))
            else:
                out.append((os.path.basename(os.path.dirname(f)), os.path.basename(f)[:-4]))
        return max((d, n.split("-")[0]) for d, n in out) if out else None

    def _used(self):
        """The moments he has learned from. Those a person took out again count too: they must not come back."""
        return set(self._which(r.get("image_embs") or ()) for r in weight_index.load_examples(INDEX, excluded=True) if r.get("prompt") != WHAT)

    def _unused(self, path, used):
        return [] if self.short(path) else [x for x in session_lessons(path) if self._which(x[0]) not in used]

    def more(self):
        """Nothing else to do: queue the trained session with the most moves he has not learned from yet. True if there is one."""
        if time.monotonic() < self._more_at or self._path is not None or lora_trainer.queue_held() or \
                not lora_trainer.trainer_binary() or not lora_trainer.img_embed_binary():
            return False
        with self._lock:
            if self.queued() or self._busy:
                return False
            used, rest, best = self._used(), self._settings.get("more_rest") or {}, (0, [])
            for group in self._sessions():
                paths = [p for p in group if self._state(p) == "trained" and not self.short(p) and time.time() - rest.get(os.path.basename(p), 0) > MORE_REST_S]
                left = sum(1 for p in paths for _, reply, _ in self._unused(p, used) if not reply.startswith("wait"))
                if left >= max(MORE_LEAST, best[0]):
                    best = (left, paths)
            if not best[1]:
                self._more_at = time.monotonic() + 600
                return False
            for p in best[1]:
                self._mark(p, "QUEUED", True)
            self._want = True
            self._recount()
            return True

    def _rest(self, paths):
        """More of these drives did not help, or was not wanted: he leaves them alone for a while."""
        now, names = time.time(), [os.path.basename(p) for p in paths if self._learned(p)]
        if names:
            rest = dict((k, t) for k, t in (self._settings.get("more_rest") or {}).items() if now - t < MORE_REST_S)
            self._save(more_rest=dict(rest, **dict((n, now) for n in names)))

    def waits(self):
        """Whether drives are queued that he could train on now. If he waits before he tries again, he can do something else until then."""
        return time.monotonic() >= self._later and bool(self.queued())

    def queued(self):
        return [p for p in self._paths() if self._state(p) == "queued"]

    # ------------------------------------------------------------- for the operator

    def _info(self, path):
        name = os.path.basename(path)
        if name not in self._infos:
            rows = read_log(path)
            moves, by = {}, {}
            for r in rows:
                w = kind(move_words(r))
                if w != "wait":
                    moves[w] = moves.get(w, 0) + PERIOD_S
                    by[r.get("by")] = by.get(r.get("by"), 0) + 1
            self._infos[name] = {
                "id": name, "seconds": int(round(rows[-1]["t"])) if rows else 0,
                "by": max(sorted(by, key=str), key=by.get) if by else "",
                "did": dict((m, round(v, 1)) for m, v in moves.items()),
                "moves": ["%s %.0f s" % (m, max(1, moves[m])) for m in sorted(moves, key=moves.get, reverse=True)[:4]],
                "frames": [picture(r) for r in rows if picture(r)],
                "has": self._has(rows), "moments": self._moments(path),
                "dial": max([r.get("dial") or 0 for r in rows if pushed(r)] or [0]),
                "reply": next((r["reply"] for r in reversed(rows) if r.get("reply")), ""),
                "still": self._still(path)}
            self._infos[name].update(read_labels(path))
            at = dict((picture(r), r["t"]) for r in rows if picture(r))
            self._infos[name]["labels"] = [dict(l, t=at.get(l["frame"])) for l in self._infos[name]["labels"]]
        return dict(self._infos[name], state="training" if path in self._busy else self._state(path))

    @staticmethod
    def _has(rows):
        """The sensors that this drive was recorded with."""
        import goals
        names = []
        for name, key, _ in goals.KINDS:
            n = sum(bool(shots(r).get(key)) if key in goals.LOOKS else r.get(key) is not None for r in rows)
            if n >= max(1, len(rows) // 8):
                names.append(name)
        return names

    @staticmethod
    def _moments(path):
        """How many moments of it he can learn from, or None as long as nobody has worked out where he went."""
        import goals
        rows = read_log(path)
        return None if goals.went(path, rows, measure=False) is None else len(session_lessons(path))

    def rows(self, drive):
        """What every sensor said at each picture of a drive, for the page."""
        path = dict((os.path.basename(p), p) for p in self._paths()).get(drive)
        if path is None:
            return None
        log, out = read_log(path), {}
        for i, r in enumerate(log):
            if picture(r):
                one = dict((k, f) for k, f in ((k, shot(log, i, k)) for k in ("front", "floor", "back")) if f)
                one.update((k, r[k]) for k in ("scan", "deep", "spin", "rolls", "odo", "x", "y", "dial", "t") if r.get(k) is not None)
                out[picture(r)] = one
        return out

    @staticmethod
    def _still(path):
        """looks_still, worked out once for each drive."""
        file = os.path.join(path, "still.json")
        try:
            with open(file) as f:
                return json.load(f)
        except (OSError, ValueError):
            pass
        still = looks_still(path)
        with open(file, "w") as f:
            json.dump(still, f)
        return still

    def list(self, limit=100):
        """Newest first, each with its session and the list it is on. Of the sessions that are done, those of the last "limit" drives."""
        with self._lock:
            groups = self._sessions()
            names = set(os.path.basename(p) for g in groups for p in g)
            self._infos = dict((k, v) for k, v in self._infos.items() if k in names)
            self._spans = dict((k, v) for k, v in self._spans.items() if k in names)
            out, done, short = [], 0, self._short()
            for g in reversed(groups):
                lists, whole = self._lists(g), round(sum(map(self.moved, g)), 1)
                show = done < limit
                done += sum(v == "done" for v in lists.values())
                waits = any(lists[p] == "queue" and p not in self._busy and self._state(p) == "queued" for p in g)
                out += [dict(self._info(p), short=p in short, whole=whole, result=self._result_of(p), session=os.path.basename(g[0]) + ("" if waits and p not in self._busy else "+" if self._busy and lists[p] == "queue" else ""), list=lists[p]) for p in reversed(g) if show or lists[p] != "done"]
            return out

    @staticmethod
    def version(drives):
        """Changes when the web UI has something new to draw."""
        return "%08x" % zlib.crc32(json.dumps([[d[k] for k in ("id", "session", "list", "state", "stuck", "labels", "result", "short", "whole")] for d in drives], sort_keys=True).encode())

    def frame(self, drive, name):
        """A JPEG, or None. Both arguments come from the browser."""
        if drive not in os.listdir(SESSIONS) or name not in os.listdir(os.path.join(SESSIONS, drive)) or \
                not name.endswith(".jpg"):
            return None
        with open(os.path.join(SESSIONS, drive, name), "rb") as f:
            return f.read()

    def act(self, action, ids):
        """queue, unqueue or delete the drives named in ids."""
        with self._lock:
            known = dict((os.path.basename(p), p) for p in self._paths())
            paths = [known[i] for i in ids if i in known] if isinstance(ids, list) else []
            if not paths or action not in ("queue", "unqueue", "delete"):
                return {"ok": False, "error": "That drive is gone."}
            if any(p in self._busy for p in paths):
                return {"ok": False, "error": "He is training on that drive now. Cancel the training job first."}
            if action == "queue":
                if not lora_trainer.trainer_binary() or not lora_trainer.img_embed_binary():
                    return {"ok": False, "error": "The trainer is not installed. Run: bash jetson-native/setup_lora_trainer.sh"}
                # A session stays together. What can't be learned from a part of it is left out when he trains.
                paths = [p for p in paths if self._state(p) != "test"]
                if not paths:
                    return {"ok": False, "error": "This drive is kept for testing him, so he may not train on it."}
                short = self._short()
                paths = [p for p in paths if p not in short]
                if not paths:
                    return {"ok": False, "error": "He was told to move for less than %g s in the whole drive. That is the shortest drive he trains on. You can change that under New drives." % self.shortest()}
                seen = [p for p in paths if self._info(p)["frames"]]
                if not seen:
                    return {"ok": False, "error": "This drive has no camera frames, so it can't be used for training."}
                if not any(self._teaches(p) for p in seen):
                    return {"ok": False, "error": "The wheels didn't move, so there are no moves to learn. Add a label if he should learn what happened."}
            for p in paths:
                self._infos.pop(os.path.basename(p), None)
                if action == "delete":
                    self._delete([p])
                    bag.forget([os.path.basename(p)])
                else:
                    self._mark(p, "QUEUED", action == "queue")
                    self._mark(p, "SHORT", False)
            if action == "queue":
                self.note = ""
                self._want = True
            else:
                if action == "unqueue":
                    self._rest(paths)
                self._drop_jobs()
            self._recount()
            return {"ok": True, "count": len(paths)}

    def clear_queue(self):
        """No drive waits for training any more. They are back under New drives, or stay trained. How many."""
        with self._lock:
            paths = [p for p in self.queued() if p not in self._busy]
            self._unqueue(paths)
            self._first, self._want = None, bool(self._busy) and self._want
            return len(paths)

    def _forget(self, path):
        """Remove the lessons made from a drive."""
        for f in os.listdir(LESSONS):
            if f.startswith(os.path.basename(path) + "_") and f.endswith(".jpg"):
                self._remove_lesson(f)
        try:
            os.remove(os.path.join(weight_index.INDEX_ROOT, "driving", "reflexes", "goals", os.path.basename(path) + ".npz"))
        except OSError:
            pass

    @staticmethod
    def _teaches(path):
        data = read_labels(path)
        return bool(not data["stuck"] or data["labels"])

    def label_all(self, ids, text=None, stuck=None):
        """The same for a whole session. A label is kept with its longest part."""
        with self._lock:
            known = dict((os.path.basename(p), p) for p in self._paths())
            ids = [i for i in ids if i in known] if isinstance(ids, list) else []
            if not ids:
                return {"ok": False, "error": "That drive is gone."}
            if any(known[i] in self._busy for i in ids):
                return {"ok": False, "error": "He is training on that drive now. Cancel the training job first."}
            if text is not None:
                res = self.label(max(ids, key=lambda i: len(self._info(known[i])["frames"])), text, whole=True)
                if not res["ok"]:
                    return res
                stuck = True if res["said_stuck"] else stuck
            if stuck is not None:
                for i in ids:
                    self.label(i, stuck=stuck)
                if stuck and not any(self._teaches(known[i]) for i in ids):
                    self._unqueue([known[i] for i in ids])
            return {"ok": True}

    def label(self, drive, text=None, frame=None, remove=None, stuck=None, whole=False):
        """Say what happened in a drive: add a label, remove one by its place in the list, or set whether the wheels failed to move."""
        with self._lock:
            path = dict((os.path.basename(p), p) for p in self._paths()).get(drive)
            if path is None:
                return {"ok": False, "error": "That drive is gone."}
            if path in self._busy:
                return {"ok": False, "error": "He is training on that drive now. Cancel the training job first."}
            data = read_labels(path)
            was, said = data["stuck"], False
            if text is not None:
                text = re.sub(r"\s+", " ", str(text)).strip()
                if not 3 <= len(text) <= 160:
                    return {"ok": False, "error": "Write 3 to 160 letters."}
                if frame is not None and frame not in self._info(path)["frames"]:
                    return {"ok": False, "error": "That picture is gone."}
                if len(data["labels"]) >= 20:
                    return {"ok": False, "error": "A drive can have 20 labels."}
                data["labels"].append(dict({"frame": frame, "text": text}, **({"whole": True} if whole else {})))
                if re.search(r"\b(?:wheels?|base|chair|robot|he|it)\b.*\b(?:didn'?t|did not|never|wouldn'?t|not) (?:actually |really )?(?:move|moving|turn|roll|drive)", text.replace("\u2019", "'"), re.I) and frame is None:
                    data["stuck"] = said = True
            if remove is not None:
                if not isinstance(remove, int) or not 0 <= remove < len(data["labels"]):
                    return {"ok": False, "error": "That label is gone."}
                data["labels"].pop(remove)
            if stuck is not None:
                data["stuck"] = bool(stuck)
            if remove is not None or data["stuck"] and not was:
                self._forget(path)          # what he learned from it was wrong
                self._mark(path, "TRAINED", False)
            if data["stuck"]:
                self._mark(path, "TEST", False)
                rest = [p for g in self._sessions() if path in g for p in g if p != path and self._state(p) == "queued"]
                if not data["labels"] and not any(self._teaches(p) for p in rest):
                    self._mark(path, "QUEUED", False)
            with open(os.path.join(path, "labels.json.tmp"), "w", encoding="utf-8") as f:
                json.dump(data, f)
            os.replace(os.path.join(path, "labels.json.tmp"), os.path.join(path, "labels.json"))
            self._infos.pop(drive, None)
            self._drop_jobs()
            self._recount()
            return {"ok": True, "stuck": data["stuck"], "said_stuck": said}

    # ------------------------------------------------------------- training

    @staticmethod
    def _jobs(*states):
        """The driving jobs in one of these states that still have to be dealt with."""
        with lora_trainer.TRAIN_LOCK:
            return [j for j in lora_trainer._JOBS.values() if j.get("kind") == KIND and j.get("state") in states and not j.get("handled")]

    def _submit(self):
        """A job for each session with queued drives. False means try again later."""
        if lora_trainer.queue_held() or lora_trainer.shutdown_requested():
            return False
        with self._lock:
            jobs = self._jobs("queued", "running")
            has = set(n for j in jobs for n in j.get("package") or ())
            for group in self._sessions():
                names = [os.path.basename(p) for p in group]
                mine = [n for n, p in zip(names, group) if self._state(p) == "queued" and n not in has]
                if not mine:
                    continue
                with lora_trainer.TRAIN_LOCK:
                    job = next((j for j in jobs if j.get("state") == "queued" and set(j.get("package") or ()) & set(names)), None)
                    if job is not None:             # more of a session that is still waiting
                        job["package"] = sorted(job["package"] + mine)
                if job is not None:
                    lora_trainer.save_queue()
                    continue
                if len(lora_trainer.scheduler_snapshot()[1]) >= lora_trainer.queue_max() - 5:
                    return False                    # a full queue drops jobs
                self._ensure_index()
                fields = {"package": mine}
                if self._first and set(self._first) & set(mine):
                    fields["place"] = min([j.get("place") or 0 for j in lora_trainer.scheduler_snapshot()[1]] or [0]) - 1
                lora_trainer.submit_job(INDEX, KIND, self.train, source="driving", fields=fields)
            self._first = None
        return True

    def _drop_jobs(self):
        """Drives that are no longer queued leave the jobs that wait."""
        for job in self._jobs("queued"):
            left = [n for n in job.get("package") or () if self._state(os.path.join(SESSIONS, n)) == "queued"]
            if left == list(job.get("package") or ()):
                continue
            job["package"] = left
            if not left:
                job["handled"] = True
                lora_trainer.remove_job(job["job_id"])

    def _canceled(self, job):
        """Only the operator's own cancel takes the drives out of the queue."""
        if lora_trainer.shutdown_requested():
            return
        job["handled"] = True
        if job.get("message") == INTERRUPTED:
            self._first = job.get("package")
            self._want = True
        else:
            self._unqueue([os.path.join(SESSIONS, n) for n in job.get("package") or ()])

    def _unqueue(self, paths):
        with self._lock:
            self._rest([p for p in paths if os.path.isdir(p)])
            for p in paths:
                if os.path.isdir(p):
                    self._mark(p, "QUEUED", False)
            self._drop_jobs()
            self._recount()

    @staticmethod
    def _ensure_index():
        weight_index.create_index(INDEX, description="Next drive command from the camera view, learned from people driving.",
                                  system_prompt=SYSTEM, tools=["camera"], auto_created=False)
        with weight_index._LOCK:
            data = weight_index._read()
            for entry in data["adapters"]:
                if entry.get("id") == INDEX and entry.get("system_prompt") != SYSTEM:
                    entry["system_prompt"] = SYSTEM
                    weight_index._write(data)

    def train(self, job):
        """Job runner: turn the queued drives of a session into lessons and train on them."""
        with self._lock:
            self._busy = tuple(p for p in self.queued() if os.path.basename(p) in (job.get("package") or ()))
        sessions = self._busy
        more = any(self._learned(p) for p in sessions)
        try:
            res = self._train(job, sessions)
        except Stopped:
            res = {"ok": False, "canceled": True}
        except Exception as e:
            res = {"ok": False, "error": str(e)}
        self._busy = ()
        if res.get("ok"):
            # Only what is in use counts as trained. After training that made him worse, the drives are new again.
            kept = res.get("kept", True) or res.get("outcome") == "unclear"      # then its lessons take part from now on
            job["outcome"] = "test" if not res.get("lessons") else res.get("outcome") or ("trained" if kept else "rejected")
            with self._lock:
                if not kept:
                    self._rest(sessions)
                for path in sessions:
                    self._tries.pop(path, None)
                    if os.path.isdir(path):
                        self._mark(path, "QUEUED", False)
                        test = os.path.exists(os.path.join(path, "TEST"))
                        if not test and kept:
                            self._mark(path, "TRAINED", True)
                        self._result(path, KEPT_FOR_TESTS if test else res.get("text"))
                self._recount()
        elif lora_trainer.job_canceled(job):
            self._canceled(job)
            return
        elif lora_trainer.stop_requested(job):
            return                                        # paused or shutting down: stays queued
        elif res.get("later") and self._again(sessions):
            job["handled"] = True
            job["outcome"] = "later"
            self.note = "Those drives stay in the queue and are tried again in %d minutes: %s" % (RETRY_S // 60, res.get("error"))
        else:
            self._unqueue(sessions)
            self.note = "Training failed, so that drive is no longer queued: %s" % str(res.get("error"))[:120]
            for path in sessions:
                self._result(path, ("Not trained on more of it: %s" if more else "Not trained: %s") % str(res.get("error"))[:200])
        lora_trainer._finish_train_result(job, res, res.get("text") or "Learned from %d driving moments" % res.get("lessons", 0),
                                          "Not trained, stays in the queue" if job.get("outcome") == "later" else "Not trained on more of it" if more else "Not trained, back under New drives")

    @staticmethod
    def _result(path, text):
        """What came of the last training with this drive, for the web UI."""
        if os.path.isdir(path):
            with open(os.path.join(path, "RESULT"), "w", encoding="utf-8") as f:
                f.write(text or "")

    @staticmethod
    def _result_of(path):
        try:
            with open(os.path.join(path, "RESULT"), encoding="utf-8") as f:
                return f.read()
        except (OSError, IOError):
            return ""

    def _again(self, sessions):
        """What was wrong may pass. False after a few times, so that nothing blocks the queue for good."""
        for p in sessions:
            self._tries[p] = self._tries.get(p, 0) + 1
        if max([self._tries[p] for p in sessions] or [RETRIES]) >= RETRIES:
            for p in sessions:
                self._tries.pop(p)
            return False
        self._later, self._want = time.monotonic() + RETRY_S, True
        return True

    def _encode(self, job, moments):
        """Get the pictures of these moments ready. ({picture that can't be: why}, None or what to give up with)"""
        import web_trainer
        bad = {}
        for n, frames in enumerate(moments):
            for frame in frames:
                if lora_trainer.stop_requested(job):
                    return bad, {"ok": False, "canceled": True}
                lora_trainer.update_job(job, message="Getting ready, no training yet: pictures of driving moment %d of %d..." % (n + 1, len(moments)))
                emb = self._emb(frame)
                if lora_trainer.whole_picture(emb) or emb in bad:       # shared with another moment, or an earlier job was interrupted
                    continue
                jpg = emb[:-len(".emb.bin")] + ".jpg"
                shutil.copyfile(frame, jpg)
                er = web_trainer.encode_image_embedding(jpg, out_path=emb, job=job)
                if er.get("later") and not lora_trainer.stop_requested(job):
                    # The detector gives back its memory while nobody is using him.
                    lora_trainer.update_job(job, message="Waiting for free memory...")
                    trt_detector.pause_daemon()
                    for _ in range(MEMORY_WAIT_S):
                        if lora_trainer.stop_requested(job):
                            return bad, {"ok": False, "canceled": True}
                        time.sleep(1)
                    er = web_trainer.encode_image_embedding(jpg, out_path=emb, job=job)
                    if er.get("later") and not lora_trainer.stop_requested(job):
                        if os.path.exists(emb):
                            os.remove(emb)
                        return bad, {"ok": False, "later": True, "error": er.get("error")}
                if not er.get("ok"):
                    error = er.get("error") or "encoding failed"
                    bad[emb] = error
                    if len(bad) >= 3 and not any(os.path.isfile(self._emb(f)) for x in moments for f in x):
                        # Not a bad picture: the encoder does not work. The drives are not to blame, so they stay queued.
                        return bad, {"ok": False, "later": True, "error": "the picture encoder does not work: %s" % error}
                    if os.path.exists(emb):
                        os.remove(emb)
        return bad, None

    def _train(self, job, sessions):
        self._ensure_index()
        self._measure(job, sessions)
        learn, tests = self._split(sessions)
        if sessions and all(map(self.short, sessions)):
            return {"ok": False, "error": "he was told to move for less than %g s in these drives, the shortest he trains on" % self.shortest()}
        if sessions and not learn:
            return {"ok": True, "lessons": 0, "text": KEPT_FOR_TESTS}
        used = self._used()
        found = [x for path in learn for x in self._unused(path, used)]
        told = [x for path in learn for x in label_lessons(path)]
        known = set((tuple(r.get("image_embs") or ()), r.get("ideal_reply")) for r in weight_index.load_examples(INDEX, excluded=True))
        told = [x for x in told if (tuple(self._emb(f) for f in x[0]), x[1]) not in known][-MAX_LESSONS:]
        picked = pick_lessons(found, MAX_LESSONS)
        if not told and not any(not reply.startswith("wait") for _, reply, _ in picked):
            return {"ok": False, "error": "no new movement or labels in these drives to learn from" if any(session_lessons(p) or read_labels(p)["labels"] for p in learn) else
                    "nothing measured where he got to in these drives, or they are too short. Without that he can't know what the stick was for"}
        picked = list(picked) + [(f, text, WHAT) for f, text in told]
        bad, failed = self._encode(job, [f for f, _, _ in picked] + [t[0] for t in tests])
        if failed:
            return failed
        new = [{"prompt": question, "reply": reply, "image_embs": [self._emb(f) for f in frames], "source": "driving"}
               for frames, reply, question in picked if not any(self._emb(f) in bad for f in frames)]
        if not new:
            return {"ok": False, "error": "could not encode any camera frame: %s" % list(bad.values())[0]}
        # So that earlier drives are not forgotten: some of all he has learned, other ones each time, of every move
        old = list(lora_trainer.training_pairs(INDEX, limit=100000))
        lora_trainer.dice(job).shuffle(old)
        old = spread_lessons(old, MAX_LESSONS)          # of every move, session and lighting, not the newest
        exam, verdict = self._exam(job, tests, old + new) if tests else None, {}
        began = time.time()
        res = lora_trainer.run_training(INDEX, pairs=old + new, job=job, reason="driving lessons",
                                        **({"check": self._check(job, exam, verdict), "fresh": exam[2]} if exam else {}))
        if lora_trainer.stop_requested(job):
            return {"ok": False, "canceled": True}
        if not res.get("ok") and not res.get("rejected"):
            return res
        took = time.time() - began
        kept = bool(res.get("ok"))
        unclear = not kept and bool(res.get("undecided"))
        why = "" if kept else str(res.get("error")).replace("new LoRA rejected: ", "")
        for p in new:                                    # they are true whatever the test said, and take part next time
            weight_index.log_example(INDEX, {"type": "drive_example", "prompt": p["prompt"], "source": "driving",
                                             "ideal_reply": p["reply"], "image_embs": p["image_embs"]})
        import experts
        res.update(ok=True, lessons=len(new), kept=kept, outcome="trained" if kept else "unclear" if unclear else "rejected")
        did = "%d driving moments of %d" % (len(new), len(found) + len(told)) + (" and %d from earlier drives" % len(old) if old else "")
        if res.get("steps"):
            did += ", %d steps in %d min" % (res["steps"], round(took / 60.0))
        if res.get("loss_start") is not None and res.get("loss_end") is not None:
            did += ", error %.2f -> %.2f" % (res["loss_start"], res["loss_end"])
        res["text"] = "%s: %s." % ("Trained and in use" if kept else "Trained, but not in use, because %s. The old weights stay, and these moments stay among his lessons" % why if unclear else
                                   "Trained, but not kept, because %s. " % why + ("What he learned before stays in use" if any(map(self._learned, sessions)) else "The drives are back under New drives"), did)
        res["text"] += experts.said_learning(res)
        res["coverage"] = coverage(old + new, tests, lora_trainer.training_pairs(INDEX, limit=100000))
        res["text"] += said_coverage(res["coverage"])
        if verdict:
            if kept:
                verdict["odds"] = verdict["got"]
            res["text"] += self._said(dict(verdict, used=kept)) + exam[3] + self._who_leads(exam, verdict["odds"])
        elif kept:
            res["text"] += " Not tested yet: " + ("his test drives show only one kind of move." if tests else "that starts with %d drives." % TEST_EVERY)
        left = len(found) - sum(1 for p in new if asks_move(p["prompt"]))
        if kept and left:
            res["text"] += " %d moments of these drives are left for when he has nothing else to do." % left
        self._save(test=res["text"])
        return res

    @staticmethod
    def _emb(frame):
        return os.path.join(LESSONS, "%s_%s.emb.bin" % (os.path.basename(os.path.dirname(frame)), os.path.basename(frame)[:-4]))

    def _measure(self, job, sessions):
        """Work out by their pictures where he went in older drives, once for each. Newer ones have it in the recording."""
        import goals
        todo = [p for p in list(sessions) + [p for p in self._paths() if self._state(p) == "test"] if not read_labels(p)["stuck"]]
        for n, p in enumerate(todo):
            rows = read_log(p)
            if goals.went(p, rows, measure=False) is None:
                lora_trainer.update_job(job, message="Getting ready, no training yet: working out from the pictures where he went, drive %d of %d..." % (n + 1, len(todo)))
                if goals.went(p, rows, lambda: lora_trainer.stop_requested(job)) is None and lora_trainer.stop_requested(job):
                    raise Stopped()
                self._infos.pop(os.path.basename(p), None)

    def _split(self, sessions):
        """(drives to learn from, test moments). Drives he has trained on are never tests. One that is too short is neither."""
        short = self._short()
        sessions = [p for p in sessions if p not in short]
        with self._lock:
            has = lambda p, mark: os.path.exists(os.path.join(p, mark))
            tests = [p for p in self._paths() if has(p, "TEST")]
            asks = dict((p, session_lessons(p)) for p in tests)
            trained = [p for p in self._paths() if has(p, "TRAINED")]
            fresh = [p for p in sessions if p not in tests and p not in trained]
            able = sum(1 for p in tests if asks[p])         # one of which nobody knows where he went tests nothing
            want = (able + len(trained) + len(fresh)) // TEST_EVERY - able
            for path in fresh[1::2] if len(fresh) > 1 else fresh:       # spread out, and not all parts of a session
                if want > 0:
                    got = session_lessons(path)
                    if any(not reply.startswith("wait") for _, reply, _ in got):
                        self._mark(path, "TEST", True)
                        tests.append(path)
                        asks[path] = got
                        want -= 1
        return [p for p in sessions if p not in tests], pick_lessons([x for p in tests for x in asks[p]], TESTS)

    def _judged(self, tests, lessons):
        """The test moments for judge.py. Moments that follow each other with the same move are one piece of evidence."""
        moves = set(kind(r) for _, r, _ in tests) | set(kind(p["reply"]) for p in lessons if asks_move(p["prompt"]))
        choices = dict((m, m + (" for 1 seconds" if m == "wait" else " with 50% stick for 1 seconds" if m in WAYS else " at 50% for 1 seconds")) for m in moves if m)
        out, run, last = [], 0, None
        for frames, reply, prompt in sorted(tests):
            here = (os.path.dirname(frames[-1]), kind(reply))
            run, last = run + (here != last), here
            out.append({"group": "moves", "right": kind(reply), "choices": choices, "block": run, "prompt": prompt, "frames": frames, "image_embs": [self._emb(f) for f in frames]})
        return out

    def _exam(self, job, tests, lessons):
        """(what the tests need, how he does on them now, whether to start again from nothing, a text), or None if they can't tell anything."""
        import judge
        lora_trainer.rebuild_if_changed(job)
        tests = [t for t in self._judged(tests, lessons) if all(os.path.isfile(e) for e in t["image_embs"])]
        plan = judge.plan(INDEX, tests)
        had = lora_trainer.current_lora(INDEX)
        lora_trainer.update_job(job, message="Before the training, a test on drives he never trained on%s..." % (", part 1 of 2 (with nothing learned)" if had else ""))
        plain = judge.odds(plan, None, job)
        if had and plain is not None:
            lora_trainer.update_job(job, message="Before the training, a test on drives he never trained on, part 2 of 2 (as he drives now)...")
        now = judge.odds(plan, had, job) if had and plain is not None else plain
        if now is None:
            raise Stopped()
        grade = judge.grade(tests, now)
        if grade is None:
            return None
        lora_trainer.update_job(job, exam={"before": round(grade["sure"], 3), "blind": round(grade["blind"], 3), "of": grade["of"]})
        v = judge.compare(tests, plain, now) if had else None
        import experts
        if had:
            experts.tested(INDEX, judge.grade(tests, now))
        if v and v["is"] == "worse" and not experts.in_its_hours(INDEX):
            return plan, plain, True, " What he had learned before did clearly worse than no training at all, so he started again from nothing."
        return plan, now, False, ""

    def _check(self, job, exam, verdict):
        """For run_training(): whether the new weights may be used."""
        import judge

        def check(adapter):
            lora_trainer.update_job(job, message="After the training, the same test again...")
            got = judge.odds(exam[0], adapter, job)
            if got is None:
                return "stopped"
            v = judge.compare(exam[0]["tests"], exam[1], got)
            if v is None:
                return judge.Broken("the new weights give no usable answers")
            v["danger"] = judge.danger(exam[0]["tests"], exam[1]), judge.danger(exam[0]["tests"], got)
            verdict.update(v)
            lora_trainer.update_job(job, exam={"before": round(v["old"]["sure"], 3), "after": round(v["new"]["sure"], 3), "blind": round(v["new"]["blind"], 3), "of": v["new"]["of"]})
            why = judge.refuse(v)
            if why and judge.blocks(exam[0]["tests"]) < 3:
                why = TOO_NARROW            # too few different moves to call it worse
            verdict["got"], verdict["odds"] = got, exam[1] if why else got
            return why
        return check

    def _who_leads(self, exam, odds):
        """The big model and his reflexes, which are the small one of goals.py, on the same moments. A text, or "" if that can't be told."""
        import goals
        try:
            if self.goals is None or not self.goals.ok:
                return ""
            quick = big = n = 0
            for t, o in zip(exam[0]["tests"], odds):
                where = self._which(t["frames"])
                d = goals.at(os.path.join(SESSIONS, where[0]), where[1], t["prompt"])
                if d is None or not o:
                    continue
                n += 1
                quick += near(goals._name(self.goals.stick(d)[0]), t["right"])
                big += near(max(sorted(o), key=o.get), t["right"])
        except Exception as e:
            print("[goals] not compared: %r" % e)
            return ""
        if not n:
            return ""
        lead = quick >= big
        self._save(reflexes_lead=lead)
        return " On %d of these moments his reflexes, the small model that uses every sensor, chose the same move as the person or the one next to it %d times, thinking %d times%s." % (
            n, quick, big, ", so they come first" if lead else "")

    @staticmethod
    def _said(verdict):
        import judge
        return " " + judge.words(verdict, "moments") + ("" if verdict["new" if verdict["used"] else "old"]["knows"] else " So far that is not clearly better than guessing: he hasn't learned to drive yet.")

    # ------------------------------------------------------------- a new start

    def contest_due(self):
        """Are the weights he has the best he could have? Once he has many more lessons, new ones from nothing compete with them."""
        import experts
        if self._path is not None or not lora_trainer.current_lora(INDEX) or not lora_trainer.trainer_binary() or lora_trainer.queue_held() or \
                experts.in_its_hours(INDEX) or self._jobs("queued", "running") or any(j.get("kind") == CONTEST for j in lora_trainer.active_jobs()):
            return False
        n = len(self._contest_lessons())
        if n < CONTEST_EVERY or n - (self._settings.get("contest") or 0) < CONTEST_EVERY or time.time() < (self._settings.get("contest_wait") or 0):
            return False
        import judge
        return judge.blocks(self._judged(self._split([])[1], [])) >= 5

    @staticmethod
    def _contest_lessons():
        return [p for p in lora_trainer.training_pairs(INDEX, limit=100000) if p.get("image_embs") and all(os.path.isfile(e) for e in p["image_embs"])]

    def start_contest(self):
        return lora_trainer.submit_job(INDEX, CONTEST, _run_contest, source="idle")[0] if self.contest_due() else None

    def contest(self, job):
        lessons = self._contest_lessons()
        self._measure(job, [])
        self._save(contest_wait=time.time() + MORE_REST_S)
        _, tests = self._split([])
        _, failed = self._encode(job, [t[0] for t in tests])
        if failed:
            return failed
        exam, verdict = self._exam(job, tests, lessons), {}
        if exam is None:
            return {"ok": False, "error": "the test drives can't tell which weights are better"}
        random.shuffle(lessons)
        some = spread_lessons(lessons, CONTEST_LESSONS)
        res = lora_trainer.run_training(INDEX, pairs=some, job=job, reason="driving from nothing", check=self._check(job, exam, verdict), fresh=True)
        if not res.get("ok") and not res.get("rejected"):
            return res
        self._save(contest=len(lessons))
        used = bool(res.get("ok"))
        text = "New weights, trained from nothing on %d of all his %d driving lessons, against the ones he had. %s" % (len(some), len(lessons), "The new ones are in use." if used else "He keeps the old ones.")
        if verdict:
            text += self._said(dict(verdict, used=used)) + self._who_leads(exam, verdict["odds"])
        elif not used:
            text += " " + str(res.get("error"))
        self._save(test=text)
        return dict(res, ok=True, text=text, outcome="trained" if used else "tested")

    # ------------------------------------------------------------- suggestions

    def set_suggest(self, on):
        if on and not (self.head is not None and self.head.ok) and not lora_trainer.current_lora(INDEX) and not (self.goals is not None and self.goals.ok):
            return {"ok": False, "error": "He hasn't learned from any drives yet. Queue some on the Training tab first."}
        self.suggestion = None
        (self._suggesting.set if on else self._suggesting.clear)()
        return {"ok": True}

    def _suggest_loop(self):
        right = total = 0
        while not self._quit.is_set():
            if not self._suggesting.is_set():
                right = total = 0
                self._quit.wait(0.5)
                continue
            try:
                got = self._suggest_once()
            except Exception as e:
                got = None
                self.suggestion = {"error": "No suggestion: %s" % str(e)[:100]}
                self._quit.wait(2.0)
            if got and self._suggesting.is_set():
                total += 1
                right += near(got["his"], got["yours"])
                self.suggestion = dict(got, right=right, total=total)
            elif not got:
                self._quit.wait(0.2)

    def _learn_goals(self):
        """goals.py: beside everything else, and only while nobody drives. What was measured is kept, so it goes on where it stopped."""
        try:
            import goals
            began = self._settings.get("reset")
            with self._lock:
                tests = [p for p in self._paths() if self._state(p) == "test"]
                paths = [p for p in self._paths() if p not in tests and (self._learned(p) or self._state(p) == "queued") and not self.short(p)]      # those a person chose
            stamp = goals.stamp(paths, tests)
            had = goals.kept()
            if self.goals is not None and had.get("stamp") == stamp:
                return
            model, res = goals.learn(paths, tests, lambda: self._quit.is_set() or self._path is not None or motion_priority.held() or lora_trainer.waits(), 1.0)
            if res is None:
                self._goals_at = time.monotonic() + 60.0
                return
            with self._goals_lock:
                if self._settings.get("reset") != began:        # reset meanwhile: these were his old drives
                    self._goals_at = 0.0
                    return
                self.goals = model
                self.goals_said = goals.words(res if had.get("stamp") == stamp else goals.keep(res, stamp))
            for p in paths + tests:             # how many moments of each are known by now
                self._infos.pop(os.path.basename(p), None)
        except ImportError:
            pass                                # no OpenCV here
        except Exception as e:
            print("[goals] %r" % e)
        finally:
            self._goals_busy = False

    def _suggest_once(self):
        """Where he was a few seconds ago, and where he is now, are known by now. So: which move would he have made then to get here, and which one did the person
        make? None if no one is driving, or nothing measures where he is."""
        import goals
        if self._path is None:
            return None
        rows = [dict(r, t=r["at"], n=k) for k, (r, _) in enumerate(list(self._recent))]
        kept = dict((k, jpg) for k, (_, jpg) in enumerate(list(self._recent)))
        if not rows:
            return None
        i = next((k for k in range(len(rows) - 1, -1, -1) if rows[-1]["t"] - rows[k]["t"] >= goals.AHEAD_S[0]), None)
        there = goals.ahead(rows, goals._by_odo(rows), i, goals.AHEAD_S[0]) if i is not None else None
        now = rows[i:i + 12] if i is not None else []
        yours = main_move(now, rows[i]["t"]) if there else None
        if not yours or not goals.tells(there, main_stick(now, rows[i]["t"])):
            return None
        main, seen = "front" if rows[i].get("main") == "front" else "floor", {}

        def look(camera, k):
            """Its picture at row k, or up to two rows before."""
            for q in range(k, max(-1, k - 3), -1):
                jpg = kept.get(q) if camera == main else (rows[q].get("pics") or {}).get(camera)
                if jpg:
                    return jpg
        for k in goals.LOOKS:
            pair = look(k, max(0, i - 5)) or look(k, i), look(k, i)
            if pair[1]:
                seen[k] = pair
        began, thinks = time.monotonic(), self._settings.get("reflexes_lead") is False and lora_trainer.current_lora(INDEX)
        aim, extra = None, {}
        if self.head is not None and self.head.ok:
            import drive_head
            show = [k for k in (("front", "floor") if there[1] > -0.05 else ("front", "floor", "back")) if k in seen]
            ctx = drive_head.context_vector(rows[i], show, there, goals.AHEAD_S[0])
            emb = self.embed_live([seen[k][1] for k in show]) if callable(self.embed_live) else None
            pred = self.head.predict_one(emb, ctx)
            info = drive_head.summarize_prediction(pred)
            aim, his, how = info["aim"], info["his"], "head"
            extra = {"dial": info["dial"], "arms": info["arms"], "trajectory": info["trajectory"]}
        elif self.goals is not None and self.goals.ok and not thinks:
            import reactions
            d = goals.grids([goals.moment(rows[i], there, goals.AHEAD_S[0], dict((k, reactions.look(list(p))) for k, p in seen.items()))])
            aim = [float(v) for v in self.goals.stick(d)[0]]
            his, how = goals._name(aim), "reflex"
        elif lora_trainer.current_lora(INDEX):
            show = [k for k in (("front", "floor") if there[1] > -0.05 else ("front", "floor", "back")) if k in seen]
            his, how = kind(ask([seen[k][1] for k in show], prompt=question(rows[i], show, there, goals.AHEAD_S[0]))), "thought"
        else:
            return None
        took = time.monotonic() - began
        self._quit.wait(1.0)
        out = {"his": his or "no idea", "yours": kind(yours), "aim": aim and [round(v, 2) for v in aim], "seconds": round(took, 2 if took < 1 else 1), "how": how}
        out.update(extra)
        return out

    # ------------------------------------------------------------- training on the PCs of his owner (pc_train.py)

    def _for_pc(self, learn):
        """Every moment of these drives, and of those he learned from before, that is not among his lessons yet."""
        used = self._used()
        known = set((tuple(r.get("image_embs") or ()), r.get("ideal_reply")) for r in weight_index.load_examples(INDEX, excluded=True))
        drives = learn + [p for p in self._paths() if self._learned(p) and p not in learn and not os.path.exists(os.path.join(p, "TEST"))]
        found = [x for p in drives for x in self._unused(p, used)]
        found += [(f, text, WHAT) for p in learn for f, text in label_lessons(p) if (tuple(self._emb(x) for x in f), text) not in known]
        return [{"prompt": question, "reply": reply, "source": "driving", "image_embs": [self._emb(f) for f in frames], "photos": list(frames)} for frames, reply, question in found]

    def pc_count(self):
        """How many lessons a PC would get now."""
        return len(self._contest_lessons()) + len(self._for_pc([p for p in self.queued() if not os.path.exists(os.path.join(p, "TEST"))]))

    def pc_head_lessons(self, learn_drives):
        """Continuous (10 x 5) control lessons for the drive head from learn_drives plus earlier learned drives."""
        import drive_head
        all_learn = list(learn_drives) + [p for p in self._paths() if self._learned(p) and p not in learn_drives and not os.path.exists(os.path.join(p, "TEST"))]
        out = []
        for p in all_learn:
            for item in drive_head.session_control_lessons(p):
                item["image_embs"] = [self._emb(f) for f in item["frames"]]
                item["photos"] = list(item["frames"])
                out.append(item)
        return out

    def pc_lessons(self, job, embed=True):
        """{"learn", "new" (the part of it that is not among his lessons yet), "tests", "drives", "head_learn", "test_drives"}, or what went wrong. Only the pictures of the tests are
        made ready here. embed=False: a PC makes their rows and sends them back, so they are not made here."""
        self._ensure_index()
        drives = self.queued()
        self._measure(job, drives)
        learn, tests = self._split(drives)
        new, old = self._for_pc(learn), self._contest_lessons()
        if embed:
            _bad, failed = self._encode(job, [t[0] for t in tests])
            if failed:
                return failed
        import judge
        ready = [t for t in self._judged(tests, old + new) if all(os.path.isfile(e) if embed else os.path.isfile(e) or os.path.isfile(f) for e, f in zip(t["image_embs"], t["frames"]))]
        if judge.blocks(ready) < 3:
            return {"ok": False, "error": "his test drives don't show enough different moves yet, and one drive in four is for testing"}
        test_drives = [os.path.basename(p) for p in self._paths() if os.path.exists(os.path.join(p, "TEST"))]
        return {"ok": True, "learn": old + new, "new": new, "tests": tests, "drives": [os.path.basename(p) for p in drives],
                "head_learn": self.pc_head_lessons(learn), "test_drives": test_drives}

    def pc_test_head(self, job, saved, head_path):
        """Test a continuous drive head (.npz) from a PC on held-out TEST drives. Never discards lessons.
        Returns (why, metrics, summary_text)."""
        import drive_head
        candidate = drive_head.DriveHead.load(head_path) if head_path else None
        if candidate is None:
            return "the drive head weights are missing or invalid", {}, ""
        test_names = saved.get("test_drives") or [os.path.basename(p) for p in self._paths() if os.path.exists(os.path.join(p, "TEST"))]
        test_samples = []
        for name in test_names:
            p = os.path.join(SESSIONS, name)
            if not os.path.isdir(p):
                continue
            for item in drive_head.session_control_lessons(p):
                emb = drive_head.pool_embedding([self._emb(f) for f in item["frames"]], candidate.emb_dim or None)
                if emb is not None:
                    test_samples.append({"emb": emb, "ctx": item["ctx"], "target": item["target"], "kind": item["kind"]})
        why, metrics, summary = drive_head.judge_head(candidate, self.head, test_samples)
        if not why:
            dest = drive_head.model_path(ROOT)
            candidate.meta["metrics"] = metrics
            candidate.meta["summary"] = summary
            candidate.save(dest)
            self.head = candidate
            self._save(head=summary)
        return why, metrics, summary

    def pc_test(self, job, saved, path):
        """Weights from a PC against those he has, on the test drives. ("" or why they are not used, the verdict, the exam), or None if he was stopped."""
        try:
            missing = [f for t in saved["tests"] for f in t[0] if not os.path.isfile(self._emb(f))]
            if missing:             # rows of the test that the PC did not send back, he makes now
                _bad, failed = self._encode(job, [t[0] for t in saved["tests"]])
                if failed and failed.get("canceled"):
                    return None
            exam, verdict = self._exam(job, [(tuple(f), reply, question) for f, reply, question in saved["tests"]], saved["new"] + self._contest_lessons()), {}
        except Stopped:
            return None
        if exam is None:
            return "his test drives can't tell which weights are better", {}, None
        why = self._check(job, exam, verdict)(path)
        import judge
        if why and why != "stopped" and judge.blocks(exam[0]["tests"]) < 3:
            why = TOO_NARROW
        return None if lora_trainer.stop_requested(job) else (why, verdict, exam)

    def pc_done(self, saved, why, verdict, exam):
        """Marks the drives and keeps their lessons, as after his own training. Returns what to say of the test."""
        import judge
        kept, unclear = not why, isinstance(why, judge.Undecided)
        import experts
        known = set((tuple(r.get("image_embs") or ()), r.get("ideal_reply")) for r in weight_index.load_examples(INDEX, excluded=True))
        for p in saved["new"]:           # the lessons are true whatever the test said, so they stay among his lessons for later rounds
            if all(lora_trainer.whole_picture(e) for e in p["image_embs"]) and (tuple(p["image_embs"]), p["reply"]) not in known:
                    weight_index.log_example(INDEX, {"type": "drive_example", "prompt": p["prompt"], "source": "driving", "ideal_reply": p["reply"], "image_embs": p["image_embs"]})
        said = ""
        if verdict:
            if kept:
                verdict["odds"] = verdict["got"]
            said = self._said(dict(verdict, used=kept)).strip() + self._who_leads(exam, verdict["odds"])
        with self._lock:
            paths = [p for p in self.queued() if os.path.basename(p) in saved["drives"]]
            if why and not unclear:
                self._rest(paths)
            for p in paths:
                test = os.path.exists(os.path.join(p, "TEST"))
                self._mark(p, "QUEUED", False)
                if not test and (kept or unclear):
                    self._mark(p, "TRAINED", True)
                self._result(p, KEPT_FOR_TESTS if test else ("Trained on a PC, and in use. " if kept else "Trained on a PC, but not in use, because %s. " % why) + said + experts.said_learning({"learning": experts.kept_learning(INDEX, saved["learning"]) if saved.get("learning") and not why else None}))
            self._drop_jobs()
            self._recount()
        self._save(test=said)
        self.last_coverage = coverage(saved.get("new") or [], [(tuple(f), reply, question) for f, reply, question in saved.get("tests") or []], self._contest_lessons())
        return said + said_coverage(self.last_coverage)


RECORDER = None


def _run_contest(job):
    try:
        res = RECORDER.contest(job) if RECORDER else {"ok": False, "error": "the recorder is not running"}
    except Stopped:
        res = {"ok": False, "canceled": True}
    except Exception as e:
        res = {"ok": False, "error": str(e)}
    if lora_trainer.stop_requested(job):
        return
    if res.get("outcome"):
        job["outcome"] = res["outcome"]
    lora_trainer._finish_train_result(job, res, res.get("text") or "Done", "Not compared")


def _run_job(job):
    if RECORDER is None:
        raise RuntimeError("the recorder is not running")
    RECORDER.train(job)


# Here, because the saved queue is read before the recorder starts. A job of an older version had all
# queued drives and no list of them: new ones are made instead.
lora_trainer.register_job_rebuilder(CONTEST, lambda spec: _run_contest)
lora_trainer.register_job_rebuilder(KIND, lambda spec: _run_job if spec.get("package") else None)


def start(control, grab_frame, why_dark=None):
    global RECORDER
    if RECORDER is None:
        RECORDER = DriveRecorder(control, grab_frame, why_dark).start()
    return RECORDER


def stop():
    if RECORDER is not None:
        RECORDER.stop()
