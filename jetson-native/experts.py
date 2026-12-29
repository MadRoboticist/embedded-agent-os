#!/usr/bin/env python3
"""Makes every index as good as its weights allow, without wasting time and without spoiling what it knows.

One lesson in eight is set aside for good and never trained on (is_aside()), except what a person or an API taught him.
While the trainer works it looks at them after every pass, keeps the last weights that are not worse on them, and stops
when they got worse twice (overfitting) or when there is nothing left to learn. For each index this keeps:
  pace   how big the corrections are, compared with the usual: halved when a training did harm, and slowly back up
  room   the rank of the adapter, how much it can hold: doubled, up to 32, when it is full, so when even careful training
         does harm while there is something it doesn't know. What it knows stays exactly the same.
  rest   when more room is no use either: no more training by himself until it has other lessons.
  hours  how long it may learn before any training can be thrown out. Until then everything is kept and built on, whatever
         the tests say, unless the numbers themselves broke. Only training that is in the weights counts.
  proven when a test first showed that it does better than guessing. A skill that is tested for that and has never shown it has
         nothing to protect, so everything is kept after its hours, too.
The router is graded question by question before and after, and learns only from what it gets wrong.
experts.json. Python 3.6. Test: test_experts.py"""
import hashlib
import json
import os
import random
import threading
import time

import lora_trainer
import study_log
import weight_index

ONE_IN, LEAST, WATCH = 8, 16, 8         # one lesson in 8, only with 16 lessons or more, and at most 8 are looked at
ROOM, MOST_ROOM = 8, 32
SLOWEST, STRIKES, NEW_LESSONS = 0.25, 2, 8
ENOUGH = 0.08                           # mean loss of a pass: he knows these by heart, more would be overfitting
POOL, WRONG, RIGHT = 64, 16, 8          # the router: questions to grade, and to learn from
KNOWS_ROUTE = 0.1                       # with a trainer that can't tell whether an answer is exactly right
HOURS, ROUTER_HOURS, MOST_HOURS = 100.0, 1.0, 5000.0      # the router trains for minutes, and every chat depends on it
_LOCK = threading.RLock()


def _path():
    return os.path.join(lora_trainer.TRAIN_DIR, "experts.json")


def _read():
    with _LOCK:
        try:
            with open(_path(), encoding="utf-8") as f:
                got = json.load(f)
            return got if isinstance(got, dict) else {}
        except (OSError, IOError, ValueError):
            return {}


def _change(index_id, **what):
    with _LOCK:
        data = _read()
        data.setdefault(index_id, {}).update(what)
        os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)
        with open(_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(_path() + ".tmp", _path())


def _of(index_id):
    return _read().get(index_id) or {}


def pace(index_id):
    return _of(index_id).get("pace") or 1.0


def hours(index_id):
    """(hours of training in his weights, hours he may learn before any can be thrown out)"""
    want = _of(index_id).get("hours")
    want = want if want is not None else ROUTER_HOURS if index_id == "router" else HOURS
    return sum(r["seconds"] for r in study_log.runs() if r["index"] == index_id and r["kept"] and not r.get("trial")) / 3600.0, want


def in_its_hours(index_id):
    done, want = hours(index_id)
    return done < want


def unproven(index_id):
    """It was tested, and never yet did better than guessing."""
    return _of(index_id).get("proven") == 0


def still_learning(index_id):
    """Whether all training is kept, whatever a test says."""
    return in_its_hours(index_id) or unproven(index_id)


def tested(index_id, grade):
    """grade: by judge.grade(), of the weights in use. Once a skill has shown that he knows something, that stays."""
    if grade is not None and not _of(index_id).get("proven") and (grade["knows"] or not unproven(index_id)):
        _change(index_id, proven=int(time.time()) if grade["knows"] else 0)


def set_hours(data):
    index_id = (weight_index.get_index(data.get("id")) or {}).get("id") if data.get("id") != "router" else "router"
    try:
        want = float(data.get("hours"))
    except (TypeError, ValueError):
        want = -1.0
    if not index_id or not 0 <= want <= MOST_HOURS:
        return {"ok": False, "error": "Enter hours from 0 to %d." % MOST_HOURS}
    _change(index_id, hours=want)
    return {"ok": True}


def said_learning(res):
    """For the result of a training that was kept although its test spoke against it."""
    l = res.get("learning")
    if not l:
        return ""
    return " The test spoke against it (%s), but it is kept: " % l["why"] + (
        "he has had %.1f of the %g hours he gets to learn this before anything is thrown out." % (l["hours"], l["of"]) if l["hours"] < l["of"] else
        "he has never done better than guessing at this, so there is nothing yet that it could spoil.")


def room(index_id):
    return _of(index_id).get("room") or ROOM


# -------------------------------------------------------------- lessons set aside

def _may(p):
    """Never what a person or an API taught him: that he has to learn."""
    return p.get("source") in ("starter_set", "index_dataset", "web_caption", "driving") or p.get("kind") == "web_learn_example" or (bool(p.get("topic")) and bool(p.get("image_path")))


def is_aside(p):
    """The same answer every time. Everything about one picture stays together."""
    if not _may(p):
        return False
    pics = p.get("image_embs") or [p.get("image_path") or p.get("image_emb") or ""]
    what = "|".join(os.path.basename(x).split(".")[0] for x in pics) if any(pics) else " ".join((p.get("prompt") or "").lower().split())
    return int(hashlib.md5(what.encode("utf-8")).hexdigest()[:8], 16) % ONE_IN == 0


def _lessons(index_id):
    if index_id == "router":
        import agent_router
        return agent_router.build_router_training_pairs(max_pairs=100000)
    return lora_trainer.training_pairs(index_id, limit=100000)


def aside(index_id):
    """The lessons to look at while he trains, or [] if the index has too few to spare any."""
    got = _lessons(index_id)
    if len(got) < LEAST:
        return []
    out, seen = [], set()
    order = sorted((p for p in got if is_aside(p)), key=lambda p: hashlib.md5(json.dumps([p.get("prompt"), p.get("reply"), p.get("image_path")]).encode("utf-8")).hexdigest())
    for p in order:                             # different pictures and different answers first
        k = json.dumps(p.get("image_embs") or p.get("image_path") or p.get("target_index") or p.get("reply"))
        if k not in seen:
            seen.add(k)
            out.append(p)
    return (out + [p for p in order if p not in out])[:WATCH]


def without_aside(index_id, pairs):
    """What he may learn from."""
    learn = [p for p in pairs if not is_aside(p)]
    return learn if learn and 2 * len(learn) >= len(pairs) and len(_lessons(index_id)) >= LEAST else pairs


# --------------------------------------------------------------- after a training

def _strike(index_id, s, why, unknown):
    """Training did harm: smaller corrections, then more room, then a rest."""
    s["pace"], s["strikes"] = max(SLOWEST, (s.get("pace") or 1.0) / 2), (s.get("strikes") or 0) + 1
    s["why"] = why
    if s["strikes"] >= STRIKES:
        now = s.get("room") or ROOM
        if unknown and now < MOST_ROOM:
            s.update(room=2 * now, pace=1.0, strikes=0, grew=(s.get("grew") or []) + [[time.time(), 2 * now]])
        else:
            s.update(rest=len(_lessons(index_id)), strikes=0)


def learned(index_id, summary, why, reason="", harm=True):
    """After every training. why: it was refused because of this, or "". harm: and that shows that it did harm."""
    s = _of(index_id)
    start = lora_trainer._finite(summary.get("loss_start"))
    run = {"at": time.time(), "kept": not why, "loss": [start, lora_trainer._finite(summary.get("loss_end"))], "steps": summary.get("steps"), "ended": summary.get("ended") or "", "why": why, "reason": reason}
    if summary.get("aside"):
        run["aside"] = [summary.get("aside_start"), summary.get("aside_end"), summary["aside"]]
    s["runs"] = (s.get("runs") or [])[-39:] + [run]
    unknown = start is not None and start > 0.35
    s["back"] = None
    if why and not harm:
        s["why"] = ""
    elif why:
        _strike(index_id, s, why, unknown)
    else:
        s["back"] = {"pace": s.get("pace") or 1.0, "strikes": s.get("strikes") or 0, "unknown": unknown}
        s.update(pace=min(1.0, 1.5 * (s.get("pace") or 1.0)), strikes=0, why="")
    _change(index_id, **s)


def taken_back(index_id):
    """It was in use already, and then did not pass its own test."""
    s = _of(index_id)
    b = s.get("back")
    if not b:
        return
    s.update(pace=b["pace"], strikes=b["strikes"], back=None)
    if s.get("runs"):
        s["runs"][-1].update(kept=False, why="it did not pass its test")
    _strike(index_id, s, "it did not pass its test", b["unknown"])
    _change(index_id, **s)


def resting(index_id):
    """Whether training it by himself is no use now."""
    s = _of(index_id)
    if s.get("rest") is None or still_learning(index_id):
        return False
    if len(_lessons(index_id)) - s["rest"] < NEW_LESSONS:
        return True
    _change(index_id, rest=None, pace=0.5)
    return False


# --------------------------------------------------------------------- the router

def _right(losses, exact):
    return exact if exact is not None else [None if v is None else int(v <= KNOWS_ROUTE) for v in losses]


def _by_target(pairs, right):
    out = {}
    for p, r in zip(pairs, right):
        if r is not None:
            row = out.setdefault(p.get("target_index") or "?", [0, 0])
            row[0], row[1] = row[0] + r, row[1] + 1
    return out


def train_router(job, reason):
    """Grade it, train it on what it gets wrong, and grade it again. Returns what run_training() returns, with a text."""
    import agent_router
    pool = agent_router.build_router_training_pairs(max_pairs=POOL)
    tests = aside("router")
    learn = [p for p in pool if not is_aside(p)] if tests else pool
    done = lambda: (agent_router.mark_router_examples_trained(), agent_router.record_router_catalog_sig())
    lora_trainer.wait_for_motion(job)
    lora_trainer.rebuild_if_changed(job)
    lora_trainer.update_job(job, message="Grading how he chooses the right skill, %d questions..." % (len(learn) + len(tests)))
    got = lora_trainer.measure_exact("router", learn + tests, lora_trainer.current_lora("router"), job)
    if got is None:
        return lora_trainer._canceled_result("router")
    right = _right(*got)
    known, was_tests = right[:len(learn)], sum(r or 0 for r in right[len(learn):])
    wrong = [p for p, r in zip(learn, known) if r == 0]
    grade = {"at": time.time(), "by": _by_target(learn + tests, right), "tests": [was_tests, len(tests)], "left": len(wrong)}
    _change("router", grade=grade)
    if not wrong:
        done()
        return {"ok": True, "index": "router", "text": "Choosing the right skill: all %d questions right already, so nothing was trained." % len(learn)}
    keep = [p for p, r in zip(learn, known) if r]
    random.shuffle(keep)
    keep.sort(key=lambda p, seen={}: seen.setdefault(p.get("target_index"), []).append(1) or len(seen[p.get("target_index")]))      # of every skill some
    batch = wrong[:WRONG]
    held = keep[:RIGHT]
    after = []

    def check(adapter):
        lora_trainer.update_job(job, message="Grading how he chooses now...")
        now = lora_trainer.measure_exact("router", batch + held + tests, adapter, job)
        if now is None:
            return "stopped"
        r = [x or 0 for x in _right(*now)]
        a, b, c = sum(r[:len(batch)]), sum(r[len(batch):len(batch) + len(held)]), sum(r[len(batch) + len(held):])
        after[:] = [r, a, b, c]
        if c < was_tests - 1:
            return "he chose worse on questions he does not train on (%d right before, %d after)" % (was_tests, c)
        if a <= len(held) - b:
            return "he did not choose better (%d put right, %d that were right went wrong)" % (a, len(held) - b)
        return ""

    res = lora_trainer.run_training("router", pairs=batch + held, job=job, reason=reason, check=check)
    if res.get("rejected"):
        done()                      # not again by itself with the same questions, unless some are left and it isn't resting
        res.update(ok=True, kept=False, text="Choosing the right skill: not kept, because %s. His old weights stay." % str(res.get("error")).replace("new LoRA rejected: ", ""))
    elif res.get("ok"):
        done()
        r, a, b, c = after
        now = dict((id(p), v) for p, v in zip(batch + held + tests, r))
        final = [now.get(id(p), v) for p, v in zip(learn + tests, right)]
        left = sum(v == 0 for v in final[:len(learn)])
        _change("router", grade={"at": time.time(), "by": _by_target(learn + tests, final), "tests": [c, len(tests)], "left": left})
        res["text"] = "Choosing the right skill: %d of the %d he got wrong are right now, %d still to do. On %d questions he never trains on: %d right before, %d after." % (a, len(batch), left, len(tests), was_tests, c) + said_learning(res)
    return res


def router_left():
    """Questions that he still sends to the wrong skill, if more training may help."""
    return 0 if resting("router") else ((_of("router").get("grade") or {}).get("left") or 0)


# ------------------------------------------------------------------------ results

def results():
    import practice
    known = dict((r["index"], r) for r in practice.status()["indexes"])
    rows = []
    for e in [{"id": "router"}] + [e for e in weight_index.list_indices() if e.get("id") != "router"]:
        i = e.get("id")
        n = len(_lessons(i)) if i else 0
        if not n:
            continue
        s, k = _of(i), known.get(i)
        runs, g = s.get("runs") or [], s.get("grade") if i == "router" else None
        share = sum(v[0] for v in g["by"].values()) / float(max(1, sum(v[1] for v in g["by"].values()))) if g else k["known"] / float(k["lessons"]) if k else None
        state = "full" if s.get("rest") is not None and n - s["rest"] < NEW_LESSONS else "new" if not runs and not g else "careful" if s.get("strikes") else "expert" if share is not None and share >= 0.9 else "learning"
        watched = [r for r in runs if r.get("aside")]
        rows.append({"id": i, "name": "Choosing the right skill" if i == "router" else study_log._name(i)[:1].upper() + study_log._name(i)[1:], "lessons": n, "aside": len(aside(i)), "state": state, "room": s.get("room") or ROOM, "pace": s.get("pace") or 1.0, "why": s.get("why") or "", "hours": [round(h, 1) for h in hours(i)], "unproven": unproven(i),
                     "known": [k["known"], k["lessons"]] if k else None, "runs": len(runs), "kept": sum(r["kept"] for r in runs), "stopped": sum(r["ended"] == "aside" for r in runs), "enough": sum(r["ended"] == "enough" for r in runs),
                     "watched": [[r["at"], r["aside"][0], r["aside"][1] if r["kept"] else r["aside"][0]] for r in watched[-12:]],
                     "grade": {"by": [[study_log._name(t)[:1].upper() + study_log._name(t)[1:]] + v for t, v in sorted(g["by"].items())], "tests": g["tests"], "left": g["left"]} if g else None})
    return {"ok": True, "rows": rows}
