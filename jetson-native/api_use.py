#!/usr/bin/env python3
"""The only door to the outside APIs (Grok, Claude, OpenAI, ...).

Nothing goes out unless a person asked for it: code that runs because of a button or a typed command wraps
the call in asked("what for"). Without that, sending() raises and nothing is sent. Every request is written down
in api_use.json, before it goes, for the list under Settings."""
import contextlib
import json
import os
import re
import threading
import time

PATH = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "api_use.json")
KEEP = 200
_LOCAL, _LOCK, _ROWS = threading.local(), threading.Lock(), [None]
_HERE = re.compile(r"^http://(?:127\.0\.0\.1|localhost|\[::1\])(?::\d+)?(?:/|$)")
_PICTURE = re.compile(r"data:image/|\"media_type\": ?\"image/")


@contextlib.contextmanager
def asked(what):
    """A person asked for this. Holds for this thread only, until the block ends. Collects what was sent."""
    before = getattr(_LOCAL, "what", None), getattr(_LOCAL, "sent", None)
    _LOCAL.what, _LOCAL.sent = what, []
    try:
        yield _LOCAL.sent
    finally:
        _LOCAL.what, _LOCAL.sent = before


def _load():
    if _ROWS[0] is None:
        try:
            with open(PATH, encoding="utf-8") as f:
                _ROWS[0] = [r for r in json.load(f) if isinstance(r, dict)]
        except (OSError, IOError, ValueError, TypeError):
            _ROWS[0] = []
    return _ROWS[0]


def _save():
    try:
        with open(PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(_ROWS[0], f)
        os.replace(PATH + ".tmp", PATH)
    except (OSError, IOError) as e:
        print("[api] the list of requests could not be saved: %s" % e)


def sending(url, body, name, local=""):
    """Call this right before a request goes out. Returns its record, or None for the model on this machine."""
    if _HERE.match(url) or local and url.startswith(local.rstrip("/") + "/"):
        return None
    what = getattr(_LOCAL, "what", None)
    if not what:
        print("[api] refused, nobody asked for it: %s" % name)
        raise RuntimeError("Nobody asked for this, so nothing was sent to %s." % name)
    try:
        model = str(json.loads(body).get("model") or "")
    except (ValueError, AttributeError):
        model = ""
    row = {"at": time.time(), "api": name, "model": model, "what": what, "pictures": len(_PICTURE.findall(body)), "kb": int(round(len(body) / 1024.0)), "ok": None}
    with _LOCK:
        rows = _load()
        rows.append(row)
        del rows[:-KEEP]
        _save()
    _LOCAL.sent.append(row)
    return row


def ended(row, ok):
    if row is not None:
        with _LOCK:
            row["ok"] = bool(ok)
            _save()


def recent():
    """Newest first."""
    with _LOCK:
        return [dict(r) for r in reversed(_load())]


def in_words(rows):
    """What went out, for below an answer."""
    n = sum(r["pictures"] for r in rows)
    return "Sent to %s: %s" % (rows[-1]["api"], "text and " + ("a camera picture" if n == 1 else "%d camera pictures" % n) if n else "text only") if rows else ""
