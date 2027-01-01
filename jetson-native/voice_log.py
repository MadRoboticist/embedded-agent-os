#!/usr/bin/env python3
"""
The log of what he heard: the words, what he made of them, and what he did or why he did nothing. Text only, never sound.

It is on the page under Settings, Voice, and in voice_log.jsonl on the SSD. speech.py makes the entries. They change while he is busy with a
sentence: first "sent", then with his answer. So the file has a line for each change, and the last one with the same id counts.

It cannot grow without end: the newest FOR_HIM sentences that were for him are kept, and apart from them the newest IGNORED others, so that a TV
does not push out what somebody told him.

A stop is logged, too, just before he stops. So add() and change() only touch memory, and a thread writes the file.

Python 3.6 compatible. Test: test_voice_log.py
"""
import json
import os
import threading
import time

import weight_index

FILE = os.path.join(weight_index.INDEX_ROOT, "voice_log.jsonl")
FOR_HIM, IGNORED = 500, 200
LONGEST = 400           # characters of what was heard, understood or answered
PAUSE_S, AGAIN_S = 1.0, 30.0        # between two writes; after one that failed
# What counts as not meant for him
NOT_HIS = ("ignored", "noise", "own voice", "unsure", "needs name")

WORDS = {
    "sent": "passed on", "check": "waits in the text box for Send", "sent by hand": "sent from the page", "bad": "thrown away on the page",
    "name": "heard only his name and waited for the rest", "ignored": "ignored: his name was not in it", "noise": "ignored: taken for noise",
    "own voice": "ignored: taken for his own voice", "unsure": "ignored: he was speaking or playing music and did not hear his name clearly",
    "early": "said before he was ready, so he did not act on it",
    "needs name": "ignored: in chat mode this needs his name first", "busy": "ignored: still busy with what was said before", "canceled": "canceled",
    "failed": "no answer came back", "quiet": "went quiet", "stopped": "stopped", "emergency stop": "emergency stop",
}


def _short(text):
    text = " ".join(str(text or "").split())
    return text if len(text) <= LONGEST else text[:LONGEST - 3].rstrip() + "..."


class Log(object):
    def __init__(self, path=None):
        self.path, self.error = path or FILE, ""
        self._lock, self._file = threading.Lock(), threading.Lock()     # _lock is never held while the disk works
        self._rows, self._new, self._lines, self._all = {}, set(), 0, False
        self._wake, self._quit, self._thread = threading.Event(), threading.Event(), None
        try:
            with open(self.path, encoding="utf-8", errors="replace") as f:
                for line in f:
                    self._lines += 1
                    try:
                        row = json.loads(line)
                        self._rows[int(row["id"])] = row
                    except (ValueError, TypeError, KeyError):
                        pass            # half a line, from a hard switch-off
        except (OSError, IOError):
            pass
        self._last = max(self._rows) if self._rows else 0
        self._trim()

    def _trim(self):
        for his, most in ((True, FOR_HIM), (False, IGNORED)):
            ids = sorted(i for i, r in self._rows.items() if (r.get("result") not in NOT_HIS) == his)
            for i in ids[:max(0, len(ids) - most)]:
                del self._rows[i]
                self._new.discard(i)

    def add(self, result, heard, said=""):
        """Returns the id of the entry. said: what he took it for."""
        with self._lock:
            self._last += 1
            row = {"id": self._last, "time": round(time.time(), 1), "result": result, "heard": _short(heard)}
            if said and _short(said) != row["heard"]:
                row["said"] = _short(said)
            self._rows[self._last] = row
            self._new.add(self._last)
            self._trim()
            entry = self._last
        self._wake.set()
        return entry

    def change(self, entry, **what):
        """what: result, said, reply, error, took (seconds until his answer), since (seconds after his own last word). Nothing happens if the entry is gone."""
        with self._lock:
            row = self._rows.get(entry)
            if row is None:
                return
            self._rows[entry] = dict(row, **dict((k, _short(v) if k in ("said", "reply") else v) for k, v in what.items()))
            self._new.add(entry)
        self._wake.set()

    def rows(self):
        """The newest first."""
        with self._lock:
            return [self._rows[i] for i in sorted(self._rows, reverse=True)]

    def clear(self):
        with self._lock:
            self._rows, self._new, self._all = {}, set(), True
        self.flush()
        return {"ok": not self.error, "error": self.error or None}

    def text(self):
        """All of it to read or to send to somebody, the oldest first."""
        out = []
        for r in reversed(self.rows()):
            line = "%s  \"%s\"" % (time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(r.get("time") or 0)), r.get("heard", ""))
            if r.get("said"):
                line += "  understood: \"%s\"" % r["said"]
            line += "  -> %s" % WORDS.get(r.get("result"), r.get("result"))
            if r.get("since") is not None:
                line += "  [%s]" % ("while he spoke himself" if r["since"] <= 0 else "%.1f s after he spoke" % r["since"])
            if r.get("reply"):
                line += "  he said: \"%s\"" % r["reply"]
            if r.get("error"):
                line += "  (%s)" % r["error"]
            out.append(line + ("  (%.1f s)" % r["took"] if r.get("took") is not None else ""))
        return "\n".join(out) + "\n"

    # ------------------------------------------------------------- the file

    def flush(self):
        """Write what is new. The file is written anew when most of its lines are out of date."""
        with self._file:
            with self._lock:
                new, self._new = self._new, set()
                again = self._all or self._lines + len(new) > 3 * (FOR_HIM + IGNORED)
                rows = [self._rows[i] for i in sorted(self._rows if again else new)]
                self._all = False
            if not rows and not again:
                return True
            data = "".join(json.dumps(r) + "\n" for r in rows)
            try:
                if again:
                    with open(self.path + ".tmp", "w", encoding="utf-8") as f:
                        f.write(data)
                    os.replace(self.path + ".tmp", self.path)
                    self._lines = len(rows)
                else:
                    with open(self.path, "a", encoding="utf-8") as f:
                        f.write(data)
                    self._lines += len(rows)
                self.error = ""
                return True
            except (OSError, IOError) as e:
                with self._lock:
                    self._all = True        # part of it may be in the file
                self.error = "The voice log could not be saved: %s" % e
                return False

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="voice-log")
            self._thread.daemon = True
            self._thread.start()
        return self

    def _run(self):
        while not self._quit.is_set():
            self._wake.wait()
            self._wake.clear()
            if not self.flush():
                self._wake.set()
                self._quit.wait(AGAIN_S)
            self._quit.wait(PAUSE_S)

    def stop(self):
        self._quit.set()
        self._wake.set()
        self.flush()
