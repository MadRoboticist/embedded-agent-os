"""What his mapping tasks are doing, and how they ended, for the HUD of the page.

Looking for a way to a tapped spot, driving there, turning around for photos, putting the photos together and the API's work on
the map all tell how they went on the Map tab only (go.note, the map note). The HUD, the message line over the drive controls,
shows the robot base's own note, so a mapping task that failed there looked like nothing had happened.

This gathers those messages. Each keeps the time it last changed, so the page can show a result for a while and then let the
HUD go back to what it said before. Python 3.6 compatible.
"""
import threading
import time

SHOW_S = 120.0          # a result stays on the HUD this long after it last changed

_LOCK = threading.Lock()
_SEEN = {}              # source: [text, changed at, order]
_ORDER = [0]


def _note(source, text, active, now):
    text = (text or "").strip()
    with _LOCK:
        was = _SEEN.get(source)
        if was is None or was[0] != text:
            _ORDER[0] += 1
            _SEEN[source] = [text, now, _ORDER[0]]
        return _SEEN[source][1], _SEEN[source][2], text, active


def refused(text):
    """A mapping task that a person asked for was refused at once. The page gets it as an error, which it shows on the Map tab."""
    if text:
        _note("refused", str(text), False, time.monotonic())
        with _LOCK:
            _SEEN["refused"].append(True)


def forget():
    with _LOCK:
        _SEEN.clear()


def _bad(text):
    low = text.lower()
    return any(w in low for w in ("no way", "too complicated", "stopped", "failed", "went wrong", "could not", "didn't", "not ", "too few", "too little"))


def gather(drive=None, turn=None, world=None, now=None):
    """{"text", "err", "active"} of the mapping task that is going on, or of the one that last said something, or None."""
    now = time.monotonic() if now is None else now
    got = []
    if drive is not None:
        s = drive.show()
        active = s.get("state") in ("looking", "going")
        if s.get("note"):
            got.append(_note("drive", s["note"], active, now) + (bool(s.get("failed")),))
    if turn is not None:
        s = turn.show()
        active = bool(s.get("state"))
        recent = active or now - getattr(turn, "ended", -1e9) < SHOW_S
        if s.get("note") and recent:
            got.append(_note("around", s["note"], active, now) + (False,))
    if world is not None:
        if getattr(world, "m", None) is not None and (world.m.get("lost") or getattr(world, "unsure", False)):
            text = world.note or "He doesn't know where he is on his map."
            got.append(_note("lost", "Lost on his map: " + text, True, now) + (True,))
        b = getattr(world, "building", None)
        if b:
            text = "Putting the photos together: " + ((str(int(round(100 * b["part"]))) + "%, ") if b.get("part") else "") + (b.get("what") or "")
            got.append(_note("rebuild", text, True, now) + (False,))
        elif getattr(world, "_map_task_note", None) is not None:
            text = world.note
            if text and text != world._map_task_note:
                got.append(_note("map", text, False, now) + (False,))
        if getattr(world, "asking", False) or getattr(world, "_restitched", None) or getattr(world, "busy", False):
            if world.note:
                got.append(_note("api", world.note, True, now) + (False,))
    with _LOCK:
        ref = _SEEN.get("refused")
        if ref is not None:
            got.append((ref[1], ref[2], ref[0], False, True))
    best = None
    for at, order, text, active, failed in got:
        if not text:
            continue
        if not active and now - at > SHOW_S:
            continue
        key = (1 if active else 0, order)
        if best is None or key > best[0]:
            best = (key, text, active, failed)
    if best is None:
        return None
    _, text, active, failed = best
    return {"text": text, "err": bool(failed) or (not active and _bad(text)), "active": bool(active)}
