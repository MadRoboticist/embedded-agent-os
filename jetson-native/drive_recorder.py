#!/usr/bin/env python3
"""
Records people driving the robot. The operator picks which recordings to train on.

While a person drives (Xbox, built-in joystick or web controls) this saves, 5 times a second,
a camera frame and the wheel, speed dial and arm commands. The agent's own motion is never
recorded. Files are in $AGENT_WEIGHTS_ROOT/driving:
  sessions/<time>/log.jsonl, 00001.jpg, ...   one folder per drive. The empty files
                                              QUEUED, TRAINED and TEST mark its state
  lessons/                                    frames and embeddings used for training

Drives with less than PAUSE_S between them are one session. The web UI shows a session as one package,
to queue, label or delete as a whole, and its drives as the parts of it.

Nothing is trained on until the operator queues a drive in the web UI. Then each session
gets a low-priority "drive_learn" job, which picks up to MAX_LESSONS moments from its drives, balanced across moves,
and trains the "driving" index: the camera views of the last second in, the next move out, in the
words robot_language.parse() accepts. Several views let him see motion: what gets closer, and which
way he turns. He isn't told what the person was doing, because then he would learn to repeat that
instead of looking. Chat is never routed to that index. Canceling the job puts its drives back to
not queued. Deleting a drive also deletes the lessons made from it.

One drive in four is never trained on (TEST marks it). He is asked for the move at moments of those
drives, the same way as live, and new training is kept only if he gets no worse.

The operator can label a moment or a whole drive with what happened (labels.json). He learns the
labels as answers to "What is happening?". A drive marked "the wheels didn't move" teaches him no moves.

A move is what the stick does, the way people drive: which way it is pushed, also a little to one side (WAYS), and how far.
The speed setting is a control of its own, so it is not part of the move. Where he pulls to one side by himself, a person
holds against it. That is taken out ("pull" in the log, see steering.py): what he learns is the way he went.

With suggestions on, he says what he would do while a person drives. He never acts on it.

Environment: ROBOT_RECORD=0 disables it, ROBOT_RECORD_MAX_MB (default 4000) limits the
recordings: the oldest are deleted, trained ones first, ROBOT_LESSONS (default 24) is lessons per training job.

Python 3.6 compatible.
"""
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

import camera_set
import lora_trainer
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
PROMPT = "These are the views 1 second ago, half a second ago and now. What is the next move?"
SYSTEM = "You drive a robot and see through its camera. Answer shortly."
WHAT = "These are the views 1 second ago, half a second ago and now. What is happening?"
STILL = 2.0                     # mean change of 32x32 gray pictures in a second, at most, when nothing moves
VIEWS_S = (1.0, 0.5, 0.0)       # how long before the move each view was taken
FORMAT = 3                      # of the lessons. 1 had one view, 2 only four ways to drive, with the speed setting in them
# Around the stick, clockwise from straight forward
WAYS = ("drive forward", "drive forward bearing right", "turn right", "drive backward bearing right",
        "drive backward", "drive backward bearing left", "turn left", "drive forward bearing left")
STRAIGHT, TURNING = 12, 55      # degrees off straight: less is straight, more is turning on the spot
TEST_EVERY, TESTS = 4, 24       # one drive in four is for testing, and the moments asked about
PERIOD_S = 0.2
TAIL_S = 2.0             # keep recording this long after the last movement, to capture stops
MAX_SESSION_S = 600.0
PAUSE_S = 300.0          # a longer pause than this begins a new session
MIN_MOVING_ROWS = 3
LOOKAHEAD_S = 1.0        # a lesson is the main move in the second after its frame
MIN_FREE_MB = 1000
KEEP_LESSONS = 1500      # views
INTERRUPTED = "Interrupted by Fix model"


def _env_int(name, default, lo):
    try:
        return max(lo, int(os.environ.get(name, default)))
    except ValueError:
        return default


MAX_MB = _env_int("ROBOT_RECORD_MAX_MB", 4000, 50)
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
    rows = []
    try:
        with open(os.path.join(path, "log.jsonl")) as f:
            for line in f:
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass          # cut short by a power loss
    except (OSError, IOError):
        pass
    return rows


def views(rows, t):
    """The rows whose frames show VIEWS_S before time t, or None if one is missing.

    Before the first row he stood still, so the first view stands in for earlier ones."""
    rows = [r for r in rows if r.get("frame")]
    out = []
    for back in VIEWS_S:
        want = max(t - back, rows[0]["t"]) if rows else 0
        near = min(rows, key=lambda r: abs(r["t"] - want), default=None)
        if near is None or abs(near["t"] - want) > PERIOD_S:
            return None
        out.append(near)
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
    rows = [r for r in read_log(path) if r.get("frame")]
    moving = [r for r in rows if move_words(r) != "wait"] or rows
    for l in data["labels"]:
        at = [r for r in rows if r["frame"] == l["frame"]] if l["frame"] else [moving[len(moving) * k // 4] for k in (1, 2, 3)] if moving else []
        for r in at:
            seen = views(rows, r["t"])
            files = tuple(os.path.join(path, s["frame"]) for s in seen or [])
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


def session_lessons(path):
    """[((frame path, ...), reply)], one for each second or so of a drive."""
    return [(files, reply) for files, reply, _ in session_moments(path)]


def session_moments(path):
    """The same with main_stick() of each."""
    if read_labels(path)["stuck"]:
        return []
    rows, out, last = read_log(path), [], None
    for i, row in enumerate(rows):
        if not row.get("frame") or (last is not None and row["t"] - last < LOOKAHEAD_S):
            continue
        seen = views(rows[max(0, i - 12):i + 1], row["t"])
        files = tuple(os.path.join(path, r["frame"]) for r in seen or [])
        if files and all(os.path.isfile(f) for f in files):
            last = row["t"]
            out.append((files, "%s for 1 seconds" % main_move(rows[i:i + 12], row["t"]), main_stick(rows[i:i + 12], row["t"])))
    return out


def ask(jpegs, adapter=True):
    """The move he would make after these views, asked exactly as in training."""
    import agent_router
    content = [{"type": "image_url", "image_url": {"url": agent_router._image_data_uri(j)}} for j in jpegs]
    with agent_router.LLM_LOCK:
        return agent_router.llama_chat([{"role": "system", "content": (weight_index.get_index(INDEX) or {}).get("system_prompt") or SYSTEM}, {"role": "user", "content": content + [{"type": "text", "text": PROMPT}]}],
                                       lora=weight_index.lora_request_for(INDEX if adapter else None)[0], max_tokens=24, temperature=0.0)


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
        self.sensors = None         # sensors(): what the laser scanner and the motion sensor say, or None
        self._went = None           # what it had seen at the last row
        self._control = control
        self._grab = grab_frame
        self._quit = threading.Event()
        self._thread = None
        self._path = None
        self._log = None
        self._began = self._active_at = 0.0
        self._count = self._moving = 0
        self._want = False          # drives are marked QUEUED but have no job yet
        self._more_at = 0.0                     # nothing was left to learn: not before this
        self._later, self._tries = 0.0, {}      # not before this; failed for lack of memory, by drive
        self._checked = 0.0
        self._first = None          # the drives of a job that was interrupted: they go first
        self._busy = ()             # drives being trained on now
        self._recent = collections.deque(maxlen=75)     # the last rows, with their pictures
        self._suggesting = threading.Event()
        self.reflexes, self._reflex_stamp, self._reflex_at = None, None, 0
        self.goals, self._goals_at, self._goals_busy = None, time.monotonic() + 120.0, False      # goals.Model; when to look for something new to learn
        self.goals_said = None
        self.suggestion = None
        self.blind = False          # driven now, but not recorded: the camera gives no picture
        self.still = False          # told to move, but the view doesn't change
        self.ahead = lambda: None   # () -> JPEG of the camera that looks ahead if the main one looks at the floor ("" without a picture), else None
        self._views, self._stills = collections.deque(maxlen=5), None       # of that one: bare concrete never changes
        self._lock = threading.RLock()
        self._infos = {}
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
        """Lessons with one view are no longer used, so their drives can be queued again. Those with the old words are
        put into the new ones, from what was recorded. What he learned from them stays in use."""
        if self._settings.get("format") == FORMAT:
            return
        if self._settings.get("format") == 2:
            self._reword()
            self._save(format=FORMAT)
            return
        for p in self._paths():
            self._mark(p, "TRAINED", False)
        lora_trainer.set_aside_lora(INDEX)
        self._save(format=FORMAT)

    def _reword(self):
        old, said, changed = weight_index.load_examples(INDEX, excluded=True), {}, 0
        for r in old:
            embs, was = r.get("image_embs"), r.get("ideal_reply") or ""
            m = re.match(r"((?:drive|turn) \w+) at \d+% (for .*)$", was)
            if r.get("prompt") != PROMPT or not embs or not m:
                continue
            drive, frame = os.path.basename(embs[-1])[:-len(".emb.bin")].rsplit("_", 1)
            if drive not in said:
                path = os.path.join(SESSIONS, drive)
                said[drive] = dict((os.path.basename(f[-1])[:-4], reply) for f, reply in session_lessons(path)) if os.path.isdir(path) else {}
            # The recording may be gone by now. Then the way he went is still true, and how far the stick was pushed is not known.
            r["ideal_reply"] = said[drive].get(frame) or "%s %s" % m.groups()
            changed += 1
        if changed:
            weight_index.rewrite_examples(INDEX, old)
            print("[record] put %d driving lessons into the new words" % changed)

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

    def status(self):
        return dict(self._summary, on=self.on, recording=self._path is not None, note=self.note, still=self.still, blind=self.blind,
                    suggest=self._suggesting.is_set(), suggestion=self.suggestion, reflexes=self.reflexes.status() if self.reflexes else None, test=self._settings.get("test"), goals=self._goals_words())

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
                self._tick(t0)
                if self._path is None and t0 >= self._goals_at and not self._goals_busy:
                    self._goals_at, self._goals_busy = t0 + 600.0, True
                    threading.Thread(target=self._learn_goals, name="goals", daemon=True).start()
                if self._path is None and t0 - self._checked > 2.0:
                    self._checked = t0
                    for job in self._jobs("canceled"):
                        self._canceled(job)             # canceled before it ran
                    if self._want and t0 >= self._later:
                        self._want = not self._submit()
            except Exception as e:
                self.note = "Recording problem: %s" % str(e)[:120]
                print("[record] %s" % e)
                self._close()
                self._quit.wait(2.0)
            self._quit.wait(max(0.01, PERIOD_S - (time.monotonic() - t0)))
        self._close()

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
            if not any(jpg for _, jpg in before):       # nothing to learn from. It begins as soon as there is a picture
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
        self._moving += moving
        if self._count % 5 == 0:
            self._watch_view(now)

    def _feel(self, row):
        """Add how he pulls to one side by himself, and how far the cameras saw him move and turn since the last row."""
        try:
            more = self.sensors() if self.sensors is not None else None
        except Exception as e:              # a drive is worth more than what a sensor adds to it
            print("[record] sensors: %r" % e)
            more = None
        row.update(more or {})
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
        if jpg:
            row["frame"] = "%05d.jpg" % self._count
            with open(os.path.join(self._path, row["frame"]), "wb") as f:
                f.write(jpg)
        self._log.write(json.dumps(dict((k, v) for k, v in row.items() if k != "at"), sort_keys=True) + "\n")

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
        self._path, self._began, self._count, self._moving = path, now, 0, 0
        self.note = ""
        return True

    def _close(self):
        if self._path is None:
            return
        path, self._path = self._path, None
        self._log.close()
        if self._stills is not None:        # the pictures of the floor that were recorded don't say it later either
            with open(os.path.join(path, "still.json"), "w") as f:
                json.dump(sum(self._stills) > len(self._stills) / 2.0 if len(self._stills) >= 3 else None, f)
        self._views.clear()
        self._stills = None
        self._recent.clear()
        self.still = False
        if self._moving < MIN_MOVING_ROWS:
            shutil.rmtree(path, ignore_errors=True)      # a bumped stick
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

    def _used(self):
        """The moments he has learned from. Those a person took out again count too: they must not come back."""
        return set(tuple(r.get("image_embs") or ()) for r in weight_index.load_examples(INDEX, excluded=True) if r.get("prompt") == PROMPT)

    def _unused(self, path, used):
        return [x for x in session_lessons(path) if tuple(self._emb(f) for f in x[0]) not in used]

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
                paths = [p for p in group if self._state(p) == "trained" and time.time() - rest.get(os.path.basename(p), 0) > MORE_REST_S]
                left = sum(1 for p in paths for _, reply in self._unused(p, used) if not reply.startswith("wait"))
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
                "frames": [r["frame"] for r in rows if r.get("frame")],
                "dial": max([r.get("dial") or 0 for r in rows if pushed(r)] or [0]),
                "reply": next((r["reply"] for r in reversed(rows) if r.get("reply")), ""),
                "still": self._still(path)}
            self._infos[name].update(read_labels(path))
            at = dict((r["frame"], r["t"]) for r in rows if r.get("frame"))
            self._infos[name]["labels"] = [dict(l, t=at.get(l["frame"])) for l in self._infos[name]["labels"]]
        return dict(self._infos[name], state="training" if path in self._busy else self._state(path))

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
            out, done = [], 0
            for g in reversed(groups):
                lists = self._lists(g)
                show = done < limit
                done += sum(v == "done" for v in lists.values())
                waits = any(lists[p] == "queue" and p not in self._busy and self._state(p) == "queued" for p in g)
                out += [dict(self._info(p), result=self._result_of(p), session=os.path.basename(g[0]) + ("" if waits and p not in self._busy else "+" if self._busy and lists[p] == "queue" else ""), list=lists[p]) for p in reversed(g) if show or lists[p] != "done"]
            return out

    @staticmethod
    def version(drives):
        """Changes when the web UI has something new to draw."""
        return "%08x" % zlib.crc32(json.dumps([[d[k] for k in ("id", "session", "list", "state", "stuck", "labels", "result")] for d in drives], sort_keys=True).encode())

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
                seen = [p for p in paths if self._info(p)["frames"]]
                if not paths:
                    return {"ok": False, "error": "This drive is kept for testing him, so he may not train on it."}
                if not seen:
                    return {"ok": False, "error": "This drive has no camera frames, so it can't be used for training."}
                if not any(self._teaches(p) for p in seen):
                    return {"ok": False, "error": "The wheels didn't move, so there are no moves to learn. Add a label if he should learn what happened."}
            for p in paths:
                if action == "delete":
                    shutil.rmtree(p, ignore_errors=True)
                    self._forget(p)
                else:
                    self._mark(p, "QUEUED", action == "queue")
            if action == "queue":
                self.note = ""
                self._want = True
            else:
                if action == "unqueue":
                    self._rest(paths)
                self._drop_jobs()
            self._recount()
            return {"ok": True, "count": len(paths)}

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
        learn, tests = self._split(sessions)
        if sessions and not learn:
            return {"ok": True, "lessons": 0, "text": KEPT_FOR_TESTS}
        used = self._used()
        found = [x for path in learn for x in self._unused(path, used)]
        told = [x for path in learn for x in label_lessons(path)]
        known = set((tuple(r.get("image_embs") or ()), r.get("ideal_reply")) for r in weight_index.load_examples(INDEX, excluded=True))
        told = [x for x in told if (tuple(self._emb(f) for f in x[0]), x[1]) not in known][-MAX_LESSONS:]
        picked = pick_lessons(found, MAX_LESSONS)
        if not told and not any(not reply.startswith("wait") for _, reply in picked):
            return {"ok": False, "error": "no new movement or labels in these drives to learn from"}
        picked = [(f, reply, PROMPT) for f, reply in picked] + [(f, text, WHAT) for f, text in told]
        bad, failed = self._encode(job, [f for f, _, _ in picked] + [f for f, _ in tests])
        if failed:
            return failed
        new = [{"prompt": question, "reply": reply, "image_embs": [self._emb(f) for f in frames], "source": "driving"}
               for frames, reply, question in picked if not any(self._emb(f) in bad for f in frames)]
        if not new:
            return {"ok": False, "error": "could not encode any camera frame: %s" % list(bad.values())[0]}
        # So that earlier drives are not forgotten: some of all he has learned, other ones each time, of every move
        old = [(p, p["reply"]) for p in lora_trainer.training_pairs(INDEX, limit=100000)]
        random.shuffle(old)
        old = [p for p, _ in pick_lessons(old, MAX_LESSONS)]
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
        for p in new if kept or unclear else []:         # they are true either way, and take part next time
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
        if verdict:
            if kept:
                verdict["odds"] = verdict["got"]
            res["text"] += self._said(dict(verdict, used=kept)) + exam[3] + self._who_leads(exam, verdict["odds"], learn)
        elif kept:
            res["text"] += " Not tested yet: " + ("his test drives show only one kind of move." if tests else "that starts with %d drives." % TEST_EVERY)
        left = len(found) - sum(1 for p in new if p["prompt"] == PROMPT)
        if kept and left:
            res["text"] += " %d moments of these drives are left for when he has nothing else to do." % left
        self._save(test=res["text"])
        return res

    @staticmethod
    def _emb(frame):
        return os.path.join(LESSONS, "%s_%s.emb.bin" % (os.path.basename(os.path.dirname(frame)), os.path.basename(frame)[:-4]))

    def _split(self, sessions):
        """(drives to learn from, test moments). Drives he has trained on are never tests."""
        with self._lock:
            has = lambda p, mark: os.path.exists(os.path.join(p, mark))
            tests = [p for p in self._paths() if has(p, "TEST")]
            trained = [p for p in self._paths() if has(p, "TRAINED")]
            fresh = [p for p in sessions if p not in tests and p not in trained]
            want = (len(tests) + len(trained) + len(fresh)) // TEST_EVERY - len(tests)
            for path in fresh[1::2] if len(fresh) > 1 else fresh:       # spread out, and not all parts of a session
                if want > 0 and any(not reply.startswith("wait") for _, reply in session_lessons(path)):
                    self._mark(path, "TEST", True)
                    tests.append(path)
                    want -= 1
        return [p for p in sessions if p not in tests], pick_lessons([x for p in tests for x in session_lessons(p)], TESTS)

    def _judged(self, tests, lessons):
        """The test moments for judge.py. Moments that follow each other with the same move are one piece of evidence."""
        moves = set(kind(r) for _, r in tests) | set(kind(p["reply"]) for p in lessons if p["prompt"] == PROMPT)
        choices = dict((m, m + (" for 1 seconds" if m == "wait" else " with 50% stick for 1 seconds" if m in WAYS else " at 50% for 1 seconds")) for m in moves if m)
        out, run, last = [], 0, None
        for frames, reply in sorted(tests):
            here = (os.path.dirname(frames[-1]), kind(reply))
            run, last = run + (here != last), here
            out.append({"group": "moves", "right": kind(reply), "choices": choices, "block": run, "prompt": PROMPT, "frames": frames, "image_embs": [self._emb(f) for f in frames]})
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
            verdict["got"], verdict["odds"] = got, exam[1] if why else got
            return why
        return check

    def _who_leads(self, exam, odds, extra=()):
        """The big model and his reflexes take the same tests. A text, or "" if that can't be told."""
        import judge
        try:
            quick, tests = self.learn_reflexes(extra), exam[0]["tests"]
            seen = []
            for t in tests:
                jpegs = []
                for f in t["frames"]:
                    with open(f, "rb") as h:
                        jpegs.append(h.read())
                seen.append(quick.odds(jpegs, t["choices"]))
            v = judge.compare(tests, odds, seen)
        except Exception as e:
            print("[reflex] not compared: %s" % e)
            return ""
        if v is None:
            return ""
        a, b = judge.danger(tests, odds), judge.danger(tests, seen)
        lead = bool((a is None or b <= a) and v["new"]["knows"] and v["is"] != "worse" and v["new"]["score"] > v["old"]["score"])
        self._save(reflexes_lead=lead)
        quick.leads = lead
        return " His reflexes, which learned from all %d moments, gave the right answer a chance of %d%% (%d of %d right)%s." % (
            quick.moments, round(100 * v["new"]["sure"]), v["new"]["right"], v["new"]["of"], ". That is better than thinking, so they come first" if lead else ". He uses them where he is sure" if quick.proven else "")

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
        self._save(contest_wait=time.time() + MORE_REST_S)
        _, tests = self._split([])
        _, failed = self._encode(job, [f for f, _ in tests])
        if failed:
            return failed
        exam, verdict = self._exam(job, tests, lessons), {}
        if exam is None:
            return {"ok": False, "error": "the test drives can't tell which weights are better"}
        random.shuffle(lessons)
        some = [p for p, _ in pick_lessons([(p, p["reply"]) for p in lessons], CONTEST_LESSONS)]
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
        if on and not lora_trainer.current_lora(INDEX):
            return {"ok": False, "error": "He hasn't learned from any drives yet. Queue some on the Training tab first."}
        self.suggestion = None
        if on:
            threading.Thread(target=self.reflexes_ready, daemon=True).start()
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

    def _react(self, jpegs):
        """(his move, how he came to it). A reflex comes first and takes no time. If he has none, he thinks."""
        reflexes, never = self.reflexes, set()
        his = None
        if reflexes is not None:
            try:
                his, never = reflexes.move(jpegs)
            except Exception as e:
                print("[reflex] %s" % e)
        how = "reflex" if his else "thought"
        his = his or kind(ask(jpegs))
        return ("wait", "shock") if his in never else (his, how)

    def reflexes_ready(self, idle=False):
        if idle and time.monotonic() < self._reflex_at:
            return
        self._reflex_at = time.monotonic() + 600
        try:
            self.learn_reflexes()
        except Exception as e:
            print("[reflex] %s" % e)

    def _learn_goals(self):
        """goals.py: beside everything else, and only while nobody drives. What was measured is kept, so it goes on where it stopped."""
        try:
            import goals
            import motion_priority
            with self._lock:
                tests = [p for p in self._paths() if self._state(p) == "test"]
                paths = [p for p in self._paths() if p not in tests and (self._learned(p) or self._state(p) == "queued")]      # those a person chose
            stamp = goals.stamp(paths, tests)
            had = goals.kept()
            if self.goals is not None and had.get("stamp") == stamp:
                return
            model, res = goals.learn(paths, tests, lambda: self._quit.is_set() or self._path is not None or motion_priority.held(), 1.0)
            if res is None:
                self._goals_at = time.monotonic() + 60.0
                return
            self.goals = model
            self.goals_said = goals.words(res if had.get("stamp") == stamp else goals.keep(res, stamp))
        except ImportError:
            pass                                # no OpenCV here
        except Exception as e:
            print("[goals] %r" % e)
        finally:
            self._goals_busy = False

    def learn_reflexes(self, extra=()):
        """From the drives he was trained on, and extra ones. Takes seconds to minutes the first time, nothing if no drive changed."""
        import reactions
        with self._lock:
            paths = [p for p in self._paths() if self._learned(p) or p in extra]
            tests = [p for p in self._paths() if os.path.exists(os.path.join(p, "TEST"))]
        out = [r for r in weight_index.load_examples(INDEX, excluded=True) if r.get("excluded") and r.get("prompt") == PROMPT and r.get("image_embs")]
        skip = set(tuple(os.path.basename(r["image_embs"][-1])[:-len(".emb.bin")].rsplit("_", 1)) for r in out)
        skip = set((d, f + ".jpg") for d, f in skip)
        stamp = (tuple((p, tuple(os.path.getmtime(os.path.join(p, n)) for n in ("log.jsonl", "labels.json") if os.path.exists(os.path.join(p, n)))) for p in paths + tests), len(paths), frozenset(skip))
        if stamp != self._reflex_stamp:
            got = reactions.Reflexes(paths, skip, tests)
            got.leads = bool(self._settings.get("reflexes_lead")) and got.model is not None
            self.reflexes, self._reflex_stamp = got, stamp
        return self.reflexes

    def _suggest_once(self):
        """His move for the current views next to what the person did then, or None if no one is driving."""
        if self._path is None:
            return None
        rows = [dict(r, t=r["at"], jpg=jpg, frame=bool(jpg)) for r, jpg in list(self._recent)]
        seen = views(rows, rows[-1]["at"]) if rows else None
        if not seen:
            return None
        t, began = rows[-1]["at"], time.monotonic()
        jpegs = [r["jpg"] for r in seen]
        his, how = self._react(jpegs)
        try:
            aim = self.reflexes.stick(jpegs) if self.reflexes is not None and his in WAYS else None
        except Exception as e:
            print("[reflex] %s" % e)
            aim = None
        took = time.monotonic() - began
        self._quit.wait(max(0.0, t + LOOKAHEAD_S + PERIOD_S - time.monotonic()))
        after = [dict(r, t=r["at"]) for r, _ in list(self._recent) if r["at"] >= t]
        yours = main_move(after, t)
        return {"his": his or "no idea", "yours": kind(yours), "aim": aim and [round(v, 2) for v in aim], "seconds": round(took, 2 if took < 1 else 1), "how": how} if yours else None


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
