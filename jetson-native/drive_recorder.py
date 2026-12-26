#!/usr/bin/env python3
"""
Records people driving the robot. The operator picks which recordings to train on.

While a person drives (Xbox, built-in joystick or web controls) this saves, 5 times a second,
a camera frame and the wheel, speed dial and arm commands. The agent's own motion is never
recorded. Files are in $AGENT_WEIGHTS_ROOT/driving:
  sessions/<time>/log.jsonl, 00001.jpg, ...   one folder per drive. The empty files
                                              QUEUED and TRAINED mark its state
  lessons/                                    frames and embeddings used for training

Nothing is trained on until the operator queues a drive in the web UI. Then one low-priority
"drive_learn" job picks up to MAX_LESSONS moments from all queued drives, balanced across moves,
and trains the "driving" index: camera view in, next move out, in the words
robot_language.parse() accepts. Chat is never routed to that index. Canceling the job puts its
drives back to not queued. Deleting a drive also deletes the lessons made from it.

Environment: ROBOT_RECORD=0 disables it, ROBOT_RECORD_MAX_MB (default 4000) limits the
recordings: the oldest are deleted, trained ones first, ROBOT_LESSONS (default 24) is lessons per training job.

Python 3.6 compatible.
"""
import json
import os
import shutil
import threading
import time

import lora_trainer
import robot_language
import weight_index

ROOT = os.path.join(weight_index.INDEX_ROOT, "driving")
SESSIONS = os.path.join(ROOT, "sessions")
LESSONS = os.path.join(ROOT, "lessons")
SETTINGS = os.path.join(ROOT, "settings.json")

INDEX = "driving"
KIND = "drive_learn"
PROMPT = "What is the next move?"
SYSTEM = "You drive a robot. Look at the camera view and answer with one drive command."
PERIOD_S = 0.2
TAIL_S = 2.0             # keep recording this long after the last movement, to capture stops
MAX_SESSION_S = 600.0
MIN_MOVING_ROWS = 3
LOOKAHEAD_S = 1.0        # a lesson is the main move in the second after its frame
MIN_FREE_MB = 1000
KEEP_LESSONS = 400
INTERRUPTED = "Interrupted by Fix model"


def _env_int(name, default, lo):
    try:
        return max(lo, int(os.environ.get(name, default)))
    except ValueError:
        return default


MAX_MB = _env_int("ROBOT_RECORD_MAX_MB", 4000, 50)
MAX_LESSONS = _env_int("ROBOT_LESSONS", 24, 4)


# ----------------------------------------------------------------- lessons

def move_words(row):
    """The main move in one log row, as a robot_language command without its time."""
    x, y = row.get("x") or 0, row.get("y") or 0
    if max(abs(x), abs(y)) >= 10:
        name = ("drive forward" if x > 0 else "drive backward") if abs(x) >= abs(y) else \
            ("turn right" if y > 0 else "turn left")
        power = max(abs(x), abs(y)) / 100.0 * max(1, row.get("dial") or 0) / 14.0
    else:
        left, right = row.get("left") or 0.0, row.get("right") or 0.0
        if max(abs(left), abs(right)) < 0.15:
            return "wait"
        side, power = ("left", left * robot_language.LEFT_ARM_UP) if abs(left) >= abs(right) else ("right", right)
        name = "move %s arm %s" % (side, "up" if power > 0 else "down")
        power = abs(power)
    return "%s at %d%%" % (name, min(100, max(25, int(round(power * 4)) * 25)))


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


def session_lessons(path):
    """[(frame path, reply)], one for each second or so of a drive."""
    rows, out, last = read_log(path), [], None
    for i, row in enumerate(rows):
        if not row.get("frame") or (last is not None and row["t"] - last < LOOKAHEAD_S):
            continue
        votes = {}
        for later in rows[i:]:
            if later["t"] - row["t"] > LOOKAHEAD_S:
                break
            w = move_words(later)
            votes[w] = votes.get(w, 0) + 1
        frame = os.path.join(path, row["frame"])
        if os.path.isfile(frame):
            last = row["t"]
            out.append((frame, "%s for 1 seconds" % max(sorted(votes), key=votes.get)))
    return out


def pick_lessons(lessons, limit):
    """Take turns between the different moves, so driving straight does not drown out the rest."""
    groups = {}
    for item in lessons:
        groups.setdefault(item[1], []).append(item)
    out = []
    todo = sorted(groups.values(), key=len)
    for n, items in enumerate(todo):
        take = min(len(items), max(1, (limit - len(out)) // (len(todo) - n)))
        out += [items[i * len(items) // take] for i in range(take)]
    return out[:limit]


# ----------------------------------------------------------------- recorder

class DriveRecorder(object):
    def __init__(self, control, grab_frame):
        """control() returns what a person is commanding now, or None. grab_frame() returns a JPEG or None."""
        self._control = control
        self._grab = grab_frame
        self._quit = threading.Event()
        self._thread = None
        self._path = None
        self._log = None
        self._began = self._active_at = 0.0
        self._count = self._moving = 0
        self._want = False          # drives are marked QUEUED but have no job yet
        self._checked = 0.0
        self._job = None
        self._busy = ()             # drives being trained on now
        self._lock = threading.RLock()
        self._infos = {}
        self._summary = {"drives": 0, "queued": 0, "new": 0, "mb": 0}
        self.note = ""
        self.on = os.environ.get("ROBOT_RECORD", "1").strip().lower() not in ("0", "false", "no", "off")
        try:
            with open(SETTINGS) as f:
                self.on = self.on and bool(json.load(f).get("record", True))
        except (OSError, IOError, ValueError, AttributeError):
            pass

    def start(self):
        for d in (SESSIONS, LESSONS):
            if not os.path.isdir(d):
                os.makedirs(d)
        lora_trainer.register_job_rebuilder(KIND, lambda spec: self.train)
        self._tidy()
        self._want = bool(self.queued())
        self._thread = threading.Thread(target=self._run, name="drive-recorder")
        self._thread.daemon = True
        self._thread.start()
        return self

    def stop(self, wait_s=2.0):
        self._quit.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(wait_s)

    def set_on(self, on):
        self.on = bool(on)
        try:
            with open(SETTINGS + ".tmp", "w") as f:
                json.dump({"record": self.on}, f)
            os.replace(SETTINGS + ".tmp", SETTINGS)
        except OSError as e:
            return {"ok": False, "error": "Could not save the setting: %s" % e}
        return {"ok": True, "record": self.on}

    def status(self):
        return dict(self._summary, on=self.on, recording=self._path is not None, note=self.note)

    def _run(self):
        while not self._quit.is_set():
            t0 = time.monotonic()
            try:
                self._tick(t0)
                if self._path is None and t0 - self._checked > 2.0:
                    self._checked = t0
                    if self._want:
                        self._want = not self._submit()
                    elif self._job is not None and self._job.get("state") == "canceled":
                        self._canceled(self._job)       # canceled before it ran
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
        if moving:
            self._active_at = now
        if self._path is None:
            if not moving or not self._open(now):
                return
        elif not self.on or now - self._active_at > TAIL_S or now - self._began > MAX_SESSION_S:
            self._close()
            return
        row = dict(c or {"by": "", "x": 0, "y": 0, "dial": 0, "left": 0.0, "right": 0.0}, t=round(now - self._began, 3))
        self._count += 1
        self._moving += moving
        jpg = self._grab()
        if jpg:
            row["frame"] = "%05d.jpg" % self._count
            with open(os.path.join(self._path, row["frame"]), "wb") as f:
                f.write(jpg)
        self._log.write(json.dumps(row, sort_keys=True) + "\n")
        self._log.flush()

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
        if self._moving < MIN_MOVING_ROWS:
            shutil.rmtree(path, ignore_errors=True)      # a bumped stick
        elif not any(r.get("frame") for r in read_log(path)):
            self.note = "The last drive has no camera frames, so it can't be used for training."
        self._tidy()

    def _tidy(self):
        """Delete drives over the size limit, and old lessons."""
        with self._lock:
            sizes = []
            for path in self._paths():
                sizes.append((self._state(path), path, sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))))
            total = sum(x[2] for x in sizes)
            for state in ("trained", "new"):
                for item in [x for x in sizes if x[0] == state]:
                    if total > MAX_MB * 1048576:
                        shutil.rmtree(item[1], ignore_errors=True)
                        total -= item[2]
        for name in sorted(n for n in os.listdir(LESSONS) if n.endswith(".jpg"))[:-KEEP_LESSONS]:
            self._remove_lesson(name)
        self._summary["mb"] = int(total / 1048576)
        self._recount()

    def _recount(self):
        states = [self._state(p) for p in self._paths()]
        self._summary = dict(self._summary, drives=len(states), queued=states.count("queued"), new=states.count("new"))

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
            "trained" if os.path.exists(os.path.join(path, "TRAINED")) else "new"

    @staticmethod
    def _mark(path, name, on):
        f = os.path.join(path, name)
        if on:
            open(f, "w").close()
        elif os.path.exists(f):
            os.remove(f)

    def queued(self):
        return [p for p in self._paths() if self._state(p) == "queued"]

    # ------------------------------------------------------------- for the operator

    def _info(self, path):
        name = os.path.basename(path)
        if name not in self._infos:
            rows = read_log(path)
            moves, by = {}, {}
            for r in rows:
                w = move_words(r).split(" at ")[0]
                if w != "wait":
                    moves[w] = moves.get(w, 0) + PERIOD_S
                    by[r.get("by")] = by.get(r.get("by"), 0) + 1
            self._infos[name] = {
                "id": name, "seconds": int(round(rows[-1]["t"])) if rows else 0,
                "by": max(sorted(by, key=str), key=by.get) if by else "",
                "moves": ["%s %.0f s" % (m, max(1, moves[m])) for m in sorted(moves, key=moves.get, reverse=True)[:4]],
                "frames": [r["frame"] for r in rows if r.get("frame")]}
        return dict(self._infos[name], state="training" if path in self._busy else self._state(path))

    def list(self, limit=100):
        """Newest first."""
        with self._lock:
            paths = self._paths()
            names = set(os.path.basename(p) for p in paths)
            self._infos = dict((k, v) for k, v in self._infos.items() if k in names)
            return [self._info(p) for p in reversed(paths[-limit:])]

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
                paths = [p for p in paths if self._info(p)["frames"]]
                if not paths:
                    return {"ok": False, "error": "This drive has no camera frames, so it can't be used for training."}
            for p in paths:
                if action == "delete":
                    shutil.rmtree(p, ignore_errors=True)
                    for f in os.listdir(LESSONS):
                        if f.startswith(os.path.basename(p) + "_") and f.endswith(".jpg"):
                            self._remove_lesson(f)
                else:
                    self._mark(p, "QUEUED", action == "queue")
            if action == "queue":
                self.note = ""
                self._want = True
            self._recount()
            return {"ok": True, "count": len(paths)}

    # ------------------------------------------------------------- training

    def _submit(self):
        """Queue one job for all queued drives. False means try again later."""
        if lora_trainer.queue_held() or lora_trainer.shutdown_requested():
            return False
        with lora_trainer.TRAIN_LOCK:
            if any(j.get("kind") == KIND and j.get("state") in ("queued", "running")
                   for j in lora_trainer._JOBS.values()):
                return False
        if self.queued():
            self._ensure_index()
            self._job = lora_trainer.submit_job(INDEX, KIND, self.train, source="driving")[0]
        return True

    def _canceled(self, job):
        """Only the operator's own cancel takes the drives out of the queue."""
        self._job = None
        if job.get("message") == INTERRUPTED:
            self._want = True
        elif not lora_trainer.shutdown_requested():
            self._unqueue(self.queued())

    def _unqueue(self, paths):
        with self._lock:
            for p in paths:
                self._mark(p, "QUEUED", False)
            self._recount()

    @staticmethod
    def _ensure_index():
        weight_index.create_index(INDEX, description="Next drive command from the camera view, learned from people driving.",
                                  system_prompt=SYSTEM, tools=["camera"], auto_created=False)

    def train(self, job):
        """Job runner: turn queued drives into lessons and train on them."""
        with self._lock:
            self._busy = tuple(self.queued())
        sessions = self._busy
        try:
            res = self._train(job, sessions)
        except Exception as e:
            res = {"ok": False, "error": str(e)}
        self._busy = ()
        if res.get("ok"):
            self._job = None
            with self._lock:
                for path in sessions:
                    if os.path.isdir(path):
                        self._mark(path, "QUEUED", False)
                        self._mark(path, "TRAINED", True)
                self._recount()
        elif lora_trainer.job_canceled(job):
            self._canceled(job)
            return
        elif lora_trainer.stop_requested(job):
            return                                        # paused or shutting down: stays queued
        else:
            self._job = None
            self._unqueue(sessions)
            self.note = "Training failed, so the drives are no longer queued: %s" % str(res.get("error"))[:120]
        lora_trainer._finish_train_result(job, res, "Learned from %d driving moments" % res.get("lessons", 0),
                                          "Training on your driving failed")

    def _train(self, job, sessions):
        import web_trainer
        self._ensure_index()
        found = []
        for path in sessions:
            found += session_lessons(path)
        picked = pick_lessons(found, MAX_LESSONS)
        if not any(not reply.startswith("wait") for _, reply in picked):
            return {"ok": False, "error": "no movement in these drives to learn from"}
        new, error = [], ""
        for n, (frame, reply) in enumerate(picked):
            if lora_trainer.stop_requested(job):
                return {"ok": False, "canceled": True}
            lora_trainer.update_job(job, message="Preparing driving frame %d of %d..." % (n + 1, len(picked)))
            base = os.path.join(LESSONS, "%s_%s" % (os.path.basename(os.path.dirname(frame)), os.path.basename(frame)[:-4]))
            emb = base + ".emb.bin"
            if not os.path.isfile(emb):       # kept when an earlier job was interrupted
                shutil.copyfile(frame, base + ".jpg")
                er = web_trainer.encode_image_embedding(base + ".jpg", out_path=emb, job=job)
                if not er.get("ok"):
                    error = er.get("error") or "encoding failed"
                    if os.path.exists(emb):
                        os.remove(emb)
                    continue
            new.append({"prompt": PROMPT, "reply": reply, "image_emb": emb, "source": "driving"})
        if lora_trainer.stop_requested(job):
            return {"ok": False, "canceled": True}
        if not new:
            return {"ok": False, "error": "could not encode any camera frame: %s" % error}
        old = lora_trainer.training_pairs(INDEX)[-MAX_LESSONS:]      # so earlier drives are not forgotten
        res = lora_trainer.run_training(INDEX, pairs=old + new, job=job, reason="driving lessons")
        if res.get("ok"):
            for p in new:
                weight_index.log_example(INDEX, {"type": "drive_example", "prompt": p["prompt"], "source": "driving",
                                                 "ideal_reply": p["reply"], "image_emb": p["image_emb"]})
            res["lessons"] = len(new)
        return res


RECORDER = None


def start(control, grab_frame):
    global RECORDER
    if RECORDER is None:
        RECORDER = DriveRecorder(control, grab_frame).start()
    return RECORDER


def stop():
    if RECORDER is not None:
        RECORDER.stop()
