#!/usr/bin/env python3
"""How much time went into learning what, for the charts on the Training tab.

Each run of the trainer leaves one line in study.jsonl: how long it computed (not the time to fetch pictures, to test, or
to wait while he drove), shared out evenly over the lessons that were in it, because the trainer goes through all of them
equally often. A second line says that the result was put in use, and one more if it was taken back after a test.
Three levels: category (a kind of skill, the same ones that exam.py tests), subject, topic.
Python 3.6. Test: test_progress.py"""
import json
import os
import threading
import time
import uuid

import lora_trainer
import weight_index

CATEGORIES = [("seeing", "Seeing"), ("driving", "Driving"), ("choosing", "Choosing a skill"), ("himself", "About himself"), ("talking", "Talking")]
MOST_ROWS = 400
_LOCK, _CACHE = threading.RLock(), [None, None]


def path():
    return os.path.join(lora_trainer.TRAIN_DIR, "study.jsonl")


def category(index_id):
    if index_id == "router":
        return "choosing"
    if index_id in ("driving", "robot_control"):
        return "driving"
    if index_id == "about_twisty":
        return "himself"
    e = weight_index.get_index(index_id) or {}
    return "seeing" if str(index_id).startswith("vision_") or "camera" in (e.get("tools") or []) else "talking"


def _short(text, most=60):
    text = " ".join(str(text or "").split())
    return text if len(text) <= most else text[:most - 3].rstrip() + "..."


SKILL = {"vision_scene": "what he sees", "vision_overlay": "pointing things out", "general": "general talk", "about_twisty": "questions about himself", "robot_control": "driving plans"}


def _name(index_id):
    if index_id in SKILL:
        return SKILL[index_id]
    return (weight_index.get_index(index_id) or {}).get("name") or str(index_id).replace("_", " ")


def place(index_id, p):
    """(subject, topic) of a lesson."""
    cat, source, asked = category(index_id), p.get("source") or "", _short(p.get("prompt")) or "Other"
    if cat == "choosing":
        target = p.get("target_index")
        if not target:
            try:
                target = json.loads(p.get("reply") or "").get("index")
            except (ValueError, AttributeError):
                target = None
        return "For " + _name(target) if target else "Other", asked
    if index_id == "driving":
        import drive_recorder
        if p.get("prompt") == drive_recorder.WHAT:
            return "What is happening", _short(p.get("reply")) or "Other"
        return "Which way to move", drive_recorder.kind(p.get("reply") or "") or "Other"
    if index_id == "vision_overlay":
        return "Pointing things out", asked
    if cat == "seeing":
        if source == "camera_set":
            return "His own pictures", asked
        if p.get("topic") or p.get("kind") == "web_learn_example":
            return "Things, from web pictures", _short(p.get("topic")) or asked
        return ("What an API said" if p.get("kind") == "api_answer" else "What you taught him"), asked
    if cat == "himself":
        return ("Facts he came with" if source == "starter_set" else "What you taught him"), asked
    name = _name(index_id)
    return name[:1].upper() + name[1:], _short(p.get("topic")) or asked


def _append(line):
    try:
        with _LOCK:
            os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)
            _begin()
            with open(path(), "a", encoding="utf-8") as f:
                f.write(json.dumps(line) + "\n")
    except (OSError, IOError, TypeError, ValueError) as e:
        print("[study] could not be saved: %s" % e)


def _begin():
    """The first time: what the list of results still knows. Its times include getting ready, so they are marked."""
    if os.path.exists(path()):
        return
    lines = []
    for h in reversed(lora_trainer.history()):
        if h.get("steps") and h.get("seconds"):
            p = {"prompt": h.get("prompt"), "topic": h.get("topic"), "kind": "web_learn_example" if h.get("kind") == "web_learn" else ""}
            subject, topic = place(h.get("index"), p) if h.get("topic") or h.get("prompt") else ("Before this list was kept",) * 2
            lines.append({"id": uuid.uuid4().hex[:12], "at": h.get("at"), "index": h.get("index"), "seconds": h["seconds"], "parts": [[subject, topic, 1.0]], "about": True})
            if h.get("outcome") == "trained":
                lines.append({"kept": lines[-1]["id"]})
    os.makedirs(os.path.dirname(path()), exist_ok=True)
    with open(path(), "w", encoding="utf-8") as f:
        f.write("".join(json.dumps(l) + "\n" for l in lines))


def ran(index_id, pairs, seconds, trial=False, method=None):
    """The trainer computed for so long on these lessons. trial: only to compare methods. Returns the id of the entry."""
    parts = {}
    for p in pairs:
        at = place(index_id, p)
        parts[at] = parts.get(at, 0) + 1.0 / len(pairs)
    i = uuid.uuid4().hex[:12]
    _append({"id": i, "at": time.time(), "index": index_id, "seconds": round(max(0.0, seconds), 1), "trial": trial, "method": method, "parts": [[s, t, round(v, 4)] for (s, t), v in sorted(parts.items())]})
    return i


def kept(i):
    _append({"kept": i})


def taken_back(index_id):
    """The last training of this index did not pass its test."""
    _append({"back": index_id})
    import experts
    experts.taken_back(index_id)


def forget(index_id):
    """Its weights were set aside: none of its trainings is in use any more."""
    _append({"forget": index_id})


def runs():
    """All runs, oldest first, each with "kept"."""
    with _LOCK:
        if not os.path.exists(path()):
            _begin()
        st = os.stat(path())
        if _CACHE[0] != (st.st_mtime, st.st_size, path()):
            out, by, last = [], {}, {}
            with open(path(), encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                        if "seconds" in r:
                            r["kept"] = False
                            out.append(r)
                            by[r["id"]] = r
                        elif "kept" in r and r["kept"] in by:
                            by[r["kept"]]["kept"] = True
                            last[by[r["kept"]]["index"]] = by[r["kept"]]
                        elif "forget" in r:
                            last.pop(r["forget"], None)
                            for x in out:
                                if x["index"] == r["forget"]:
                                    x["kept"] = False
                        elif "back" in r and r["back"] in last:
                            last.pop(r["back"]).update(kept=False, back=True)
                    except (ValueError, KeyError, TypeError):
                        continue                    # half a line, from a power cut
            _CACHE[:] = [(st.st_mtime, st.st_size, path()), out]
        return _CACHE[1]


def summary(days=0, now=None):
    """{"rows": [[category, subject, topic, seconds, seconds of training that is in use]], ...}, the longest first.
    "fates": {category: [trainings kept, thrown out, of those the ones that were in use and failed a later test]}"""
    since = (time.time() if now is None else now) - days * 86400.0 if days else 0
    rows, fates, n, about = {}, {}, 0, False
    for r in runs():
        if (r.get("at") or 0) < since:
            continue
        n, about = n + 1, about or bool(r.get("about"))
        if r.get("trial"):
            row = rows.setdefault(("trials", "Trainings to compare them", "With lessons of: " + _name(r["index"])), [0.0, 0.0])
            row[0], row[1] = row[0] + r["seconds"], row[1] + r["seconds"]
            continue
        cat = category(r["index"])
        f = fates.setdefault(cat, [0, 0, 0])
        f[0 if r["kept"] else 1] += 1
        f[2] += bool(r.get("back"))
        for s, t, share in r["parts"]:
            row = rows.setdefault((cat, s, t), [0.0, 0.0])
            row[0] += share * r["seconds"]
            row[1] += share * r["seconds"] * r["kept"]
    got = sorted(([c, s, t, round(v[0], 1), round(v[1], 1)] for (c, s, t), v in rows.items()), key=lambda r: -r[3])
    rest = {}
    for c, s, t, a, b in got[MOST_ROWS:]:
        o = rest.setdefault((c, s), [0.0, 0.0])
        o[0], o[1] = o[0] + a, o[1] + b
    return {"ok": True, "rows": got[:MOST_ROWS] + [[c, s, "Everything else", round(v[0], 1), round(v[1], 1)] for (c, s), v in rest.items()],
            "runs": n, "fates": fates, "about": about, "categories": [list(c) for c in CATEGORIES] + [["trials", "Comparing methods"]]}
