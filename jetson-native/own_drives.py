#!/usr/bin/env python3
"""The drives he makes by himself, and what a person thinks of them.

While he drives to a spot (drive_to.py), drive_recorder.py records him the same way as it records people, with every other picture, because
driving himself needs the processor. Those drives have a folder of their own, $AGENT_WEIGHTS_ROOT/driving/own, so nothing learns from them.

A person says Good or Bad:
  Good      the drive moves to the drives of people and is queued. From then on it teaches him like one of those: from here, to be there in 3
            seconds, the stick was pushed like this. "There" is by his own count of his moves, so a wrong place on the map doesn't matter
  Bad       he never trains on it. If he had already, its lessons go. What was wrong is kept with it and counted (WHY)
Without a grade nothing happens with it. None of his own drives is ever one of those that test him: those ask what a person would do.

own.json in the folder of a drive: {"to": where to, "outcome": see drive_to.DriveTo.outcome, "note", "grade", "why": [of WHY], "graded": when}
Python 3.6 compatible. Test: test_own_drives.py
"""
import json
import os
import shutil
import time
import zlib

BY = "twisty"
FILE = "own.json"
MAX_MB = 2000               # of those that are not Good. The oldest go first
ASK_S = 900.0               # so long the Map tab asks how the last one was
WHY = (("bumped", "Bumped into something"), ("close", "Too close to something"), ("place", "Wrong place"), ("stopped", "Stopped for no reason"),
       ("detour", "Strange way there"), ("turning", "Turned too much"), ("slow", "Too slow"), ("jerky", "Jerky"))


def read(path):
    """What is known of one of his own drives, or None if a person drove."""
    try:
        with open(os.path.join(path, FILE), encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except ValueError:
        return {}
    except (OSError, IOError):
        return None


def write(path, data):
    file = os.path.join(path, FILE)
    with open(file + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(file + ".tmp", file)


def his(path):
    return os.path.exists(os.path.join(path, FILE))


class Own(object):
    """rec: the DriveRecorder that this belongs to."""

    def __init__(self, rec, folder, sessions):
        self.rec, self.folder, self.sessions = rec, folder, sessions
        self.last = None                    # the drive that the Map tab asks about: (when it ended, its name)

    def waiting(self):
        """Those that are not Good, oldest first, without the one that is being recorded."""
        try:
            names = sorted(os.listdir(self.folder))
        except OSError:
            return []
        return [p for p in (os.path.join(self.folder, n) for n in names) if p != self.rec._path and os.path.isdir(p)]

    def paths(self):
        """All of them, oldest first."""
        return sorted(self.waiting() + [p for p in self.rec._paths() if his(p)], key=os.path.basename)

    def ended(self, path):
        self.last = time.monotonic(), os.path.basename(path)

    def tidy(self):
        """Deletes the oldest over the limit. How many bytes are left."""
        sizes = [(p, sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p))) for p in self.waiting()]
        total = sum(n for _, n in sizes)
        for p, n in sizes:
            if total <= MAX_MB * 1048576:
                break
            shutil.rmtree(p, ignore_errors=True)
            total -= n
        return total

    # ------------------------------------------------------------- for the page

    @staticmethod
    def _told(path):
        d = read(path) or {}
        return dict(((k, d.get(k) or "") for k in ("to", "outcome", "note", "grade")), why=d.get("why") or [])

    def list(self, limit=100):
        """Newest first, as DriveRecorder.list() has those of people."""
        with self.rec._lock:
            return [dict(self.rec._info(p), result=self.rec._result_of(p), session=os.path.basename(p), list="own", **self._told(p)) for p in reversed(self.paths()[-limit:])]

    @staticmethod
    def version(drives):
        """Changes when the page has something new to draw."""
        return "%08x" % zlib.crc32(json.dumps([[d[k] for k in ("id", "state", "grade", "why", "result", "moments")] for d in drives]).encode())

    def words(self):
        """How his drives were graded, for the page."""
        told = [self._told(p) for p in self.paths()]
        graded = [d for d in told if d["grade"]]
        if not graded:
            return ""
        wrong = [(sum(k in d["why"] for d in graded), said) for k, said in WHY]
        wrong = ["%s (%d)" % (said.lower(), n) for n, said in sorted(wrong, key=lambda w: -w[0]) if n]
        return "Graded so far: %d good, %d bad.%s" % (sum(d["grade"] == "good" for d in graded), sum(d["grade"] == "bad" for d in graded), " What was wrong: %s." % ", ".join(wrong) if wrong else "")

    def ask(self):
        """The drive that he has just made, for the Map tab, or None."""
        last = self.last
        if last is None or time.monotonic() - last[0] > ASK_S:
            return None
        path = self.find(last[1])
        return dict(self._told(path), id=last[1]) if path else None

    def find(self, name):
        """The folder of one, or None. The name comes from the browser."""
        return next((p for p in self.paths() if os.path.basename(p) == name), None)

    # ------------------------------------------------------------- grades

    def grade(self, name, grade, why=None):
        """grade: "good" or "bad". why: [of WHY], for a bad one. {"ok", "note": what comes of it}"""
        rec = self.rec
        if grade not in ("good", "bad"):
            return {"ok": False, "error": "A grade is good or bad."}
        if why is not None and (not isinstance(why, list) or any(w not in [k for k, _ in WHY] for w in why)):
            return {"ok": False, "error": "Unknown reason."}
        with rec._lock:
            path = self.find(name)
            if path is None:
                return {"ok": False, "error": "That drive is gone."}
            if path in rec._busy:
                return {"ok": False, "error": "He is training on that drive now. Cancel the training job first."}
            data = read(path) or {}
            data.update(grade=grade, why=[k for k, _ in WHY if k in why] if why is not None and grade == "bad" else [], graded=int(time.time()))
            write(path, data)
            note = self._teach(path) if grade == "good" else self._unlearn(path)
            rec._recount()
            return {"ok": True, "note": note}

    def _teach(self, path):
        rec, name = self.rec, os.path.basename(path)
        state = rec._state(path)
        if state in ("queued", "trained"):
            return "He has learned from it." if state == "trained" else "He trains on it when its turn comes."
        if not rec._moments(path):
            return "Saved. He can't learn from this one: it is too short, or nothing measured how he moved."
        if os.path.dirname(path) != self.sessions:
            path = self._move(path, self.sessions)
        res = rec.act("queue", [name])
        return "It is in the training queue now." if res["ok"] else "Saved, but not in the training queue. " + res["error"]

    def _unlearn(self, path):
        """Nothing that he learns from comes from this drive any more."""
        rec, name = self.rec, os.path.basename(path)
        if os.path.dirname(path) == self.folder:
            return "He never trains on it."
        learned = rec._learned(path)
        for mark in ("QUEUED", "TRAINED"):
            rec._mark(path, mark, False)
        rec._result(path, "")
        rec._drop_jobs()
        rec._forget(path)
        rec._clear_lessons(lambda r: not any(os.path.basename(f).startswith(name + "_") for f in r.get("image_embs") or ()))
        self._move(path, self.folder)
        return "Its lessons are gone. What he already learned from it fades as he trains on others." if learned else "He never trains on it."

    def _move(self, path, folder):
        to = os.path.join(folder, os.path.basename(path))
        os.rename(path, to)
        self.rec._infos.pop(os.path.basename(path), None)
        self.rec._spans.pop(os.path.basename(path), None)
        return to
