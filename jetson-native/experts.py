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
The router is graded question by question before and after, and learns only from what it gets wrong, first from the questions
that the word rules are not sure of, because only those are put to it. It goes through all its lessons, a part at a time. New
weights must choose at least as well as the old ones on questions it never trains on, and it chooses in the chat only where it
is no worse than the word rules.
experts.json. Python 3.6. Test: test_experts.py"""
import base64
import hashlib
import json
import os
import random
import re
import threading
import time

import lora_trainer
import study_log
import weight_index

ONE_IN, LEAST, WATCH = 8, 16, 8         # one lesson in 8, only with 16 lessons or more, and at most 8 are looked at
ROOM, MOST_ROOM = 8, 32
SLOWEST, STRIKES, NEW_LESSONS = 0.25, 2, 8
ENOUGH = 0.08                           # mean loss of a pass: he knows these by heart, more would be overfitting
POOL, WRONG, RIGHT = 96, 48, 24         # the router: questions to grade, and to learn from
ROUTER_PASSES, ROUTER_LR = 3, 2.5e-3    # tried out with the real model: one pass teaches it next to nothing
TESTS = 24                              # and those that it is tested with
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


# What a test says when it could not judge the new weights at all. Never kept on top of the old ones.
NOT_JUDGED = ("no usable answers", "too few", "can't tell which", "did not take them", "stopped", "too narrow")


def against_test(index_id, bad):
    """The same rule as in his own training (lora_trainer.run_training): while a skill is still learning, new weights are kept
    even if their test spoke against them. Not the router, and never weights that are broken, gave no usable answers, or whose test
    was stopped or could not judge them. Returns "" or why the test spoke against them."""
    import judge
    if not bad or index_id == "router" or bad == "stopped" or isinstance(bad, judge.Broken):
        return ""
    if any(w in str(bad) for w in NOT_JUDGED) or not still_learning(index_id):
        return ""
    return str(bad)


def kept_learning(index_id, against):
    """The "learning" of a result that was kept although its test spoke against it, for said_learning()."""
    done, want = hours(index_id)
    return {"why": against, "hours": done, "of": want}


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


def aside(index_id, got=None):
    """The lessons to look at while he trains, or [] if the index has too few to spare any. got: all its lessons, if they are at hand."""
    got = _lessons(index_id) if got is None else got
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


def _mark_of(p):
    return hashlib.md5(" ".join((p.get("prompt") or "").lower().split()).encode("utf-8")).hexdigest()[:8]


def router_tests(got, most=TESTS):
    """The questions that it is tested with and never trains on: of every skill some, first those that are really put to it."""
    import agent_router
    if len(got) < LEAST:
        return []
    kept = sorted((p for p in got if is_aside(p)), key=_mark_of)
    return _by_turns(sorted(kept, key=lambda p: agent_router.certain(p["prompt"])))[:most]


def _by_turns(pairs):
    """One of every skill, then the next of each, in the order they come."""
    n, at = {}, []
    for i, p in enumerate(pairs):
        t = p.get("target_index")
        n[t] = n.get(t, 0) + 1
        at.append((n[t], i))
    return [pairs[i] for _, i in sorted(at)]


def _router_pool(got, tests, job):
    """(the lessons for this time, how many he still hasn't looked at after that). What he was told since the last time comes first, then
    what he hasn't looked at. Some of every skill that he had right are always among them, or he forgets those skills."""
    import agent_router
    new = set(r.get("norm") for r in agent_router._router_records() if r.get("corrected") and not r.get("trained"))
    seen = set(_of("router").get("seen") or [])
    learn = [p for p in got if not is_aside(p)] if tests else list(got)
    lora_trainer.dice(job).shuffle(learn)
    learn.sort(key=lambda p: 0 if agent_router.normalize_route_text(p["prompt"]) in new else 2 if _mark_of(p) in seen else 1)
    first = [p for p in learn if agent_router.normalize_route_text(p["prompt"]) in new]
    unseen = _by_turns([p for p in learn if p not in first and _mark_of(p) not in seen])
    old = _by_turns([p for p in learn if p not in first and _mark_of(p) in seen])
    pool = (first + unseen)[:POOL - RIGHT]
    pool += old[:POOL - len(pool)]
    pool += (first + unseen)[len(pool):POOL] if len(pool) < POOL and not old else []
    return pool, len(first) + len(unseen) - sum(_mark_of(p) not in seen or p in first for p in pool)


def _rules_right(pairs):
    """Where the word rules alone would send these: 1 if that is right, else 0."""
    import agent_router
    return [int(agent_router.decide(p["prompt"], agent_router.keyword_route(p["prompt"]))["index"] == p.get("target_index")) for p in pairs]


def train_router(job, reason):
    """Grade it, train it on what it gets wrong, and grade it again. Returns what run_training() returns, with a text."""
    import agent_router
    import judge
    got_all = agent_router.build_router_training_pairs(max_pairs=100000)
    tests = router_tests(got_all)
    learn, unseen = _router_pool(got_all, tests, job)
    asked = [not agent_router.certain(p["prompt"]) for p in tests]
    rules = _rules_right(tests)

    def versus(right):
        """[right by these weights, right by the word rules, of], of the tests that are really put to the router."""
        rows = [(r or 0, w) for r, w, a in zip(right, rules, asked) if a]
        return [sum(r for r, _ in rows), sum(w for _, w in rows), len(rows)]

    def saw(right):
        """Remember which lessons were right, so that the others have their turn next."""
        ok, wrong_now = set(), set()
        for p, r in zip(learn, right):
            (ok if r else wrong_now).add(_mark_of(p))
        there = set(_mark_of(p) for p in got_all)
        _change("router", seen=sorted(((set(_of("router").get("seen") or []) | ok) - wrong_now) & there))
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
    grade = {"at": time.time(), "by": _by_target(learn + tests, right), "tests": [was_tests, len(tests)], "rules": versus(right[len(learn):]), "left": len(wrong) + unseen}
    _change("router", grade=grade)
    saw(known)
    wrong.sort(key=lambda p: agent_router.certain(p["prompt"]))
    if not wrong:
        done()
        return {"ok": True, "index": "router", "text": "Choosing the right skill: all %d questions right already, so nothing was trained." % len(learn) + (" %d others come next." % unseen if unseen else "")}
    keep = [p for p, r in zip(learn, known) if r]
    lora_trainer.dice(job).shuffle(keep)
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
        if c < was_tests:
            why = "he chose worse on questions he does not train on (%d right before, %d after)" % (was_tests, c)
            return judge.Undecided(why) if c == was_tests - 1 else why          # one less may be chance: not kept, but no harm either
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
        left = sum(v == 0 for v in final[:len(learn)]) + unseen
        saw(final[:len(learn)])
        _change("router", grade={"at": time.time(), "by": _by_target(learn + tests, final), "tests": [c, len(tests)], "rules": versus(r[len(batch) + len(held):]), "left": left})
        res["text"] = "Choosing the right skill: %d of the %d he got wrong are right now, %d still to do. On %d questions he never trains on: %d right before, %d after." % (a, len(batch), left, len(tests), was_tests, c) + said_learning(res)
    return res


def router_grade():
    """How well the router's weights in use did when they were last tested."""
    return _of("router").get("grade") or {}


def router_left():
    """Questions that he still sends to the wrong skill, if more training may help."""
    return 0 if resting("router") else ((_of("router").get("grade") or {}).get("left") or 0)


# ------------------------------------------------------------------------ results

def _row(e, known):
    """One index for the page."""
    i = e.get("id")
    s, k, got = _of(i), known.get(i), _lessons(i)
    n, runs, g = len(got), s.get("runs") or [], s.get("grade") if i == "router" else None
    share = sum(v[0] for v in g["by"].values()) / float(max(1, sum(v[1] for v in g["by"].values()))) if g else k["known"] / float(k["lessons"]) if k else None
    state = "full" if n and s.get("rest") is not None and n - s["rest"] < NEW_LESSONS else "new" if not runs and not g else "careful" if s.get("strikes") else "expert" if share is not None and share >= 0.9 else "learning"
    watched = [r for r in runs if r.get("aside") and None not in r["aside"][:2]]
    file = lora_trainer.current_lora(i)
    name = "Choosing the right skill" if i == "router" else study_log._name(i)[:1].upper() + study_log._name(i)[1:]
    return {"id": i, "name": name, "unused": unused(e), "made": made(e), "lessons": n, "aside": len(aside(i, got)), "state": state, "room": s.get("room") or ROOM, "pace": s.get("pace") or 1.0, "why": s.get("why") or "", "hours": [round(h, 1) for h in hours(i)], "unproven": unproven(i),
            "stays": weight_index.is_protected_index(e), "camera": "camera" in (e.get("tools") or []), "teach": i not in weight_index.UNROUTED and i != "vision_overlay", "about": (e.get("description") or "") if e.get("by_hand") else "", "weights": {"at": int(os.path.getmtime(file)), "mb": round(os.path.getsize(file) / 1048576.0, 1)} if file else None,
            "known": [k["known"], k["lessons"]] if k else None, "runs": len(runs), "kept": sum(r["kept"] for r in runs), "stopped": sum(r["ended"] == "aside" for r in runs), "enough": sum(r["ended"] == "enough" for r in runs),
            "watched": [[r["at"], r["aside"][0], r["aside"][1] if r["kept"] else r["aside"][0]] for r in watched[-12:]],
            "grade": {"by": [[study_log._name(t)[:1].upper() + study_log._name(t)[1:]] + v for t, v in sorted(g["by"].items())], "tests": g["tests"], "left": g["left"]} if g else None}


def results():
    """Every index, those with lessons first. Takes seconds on the TX1, so the page asks for shown()."""
    import practice
    known = dict((r["index"], r) for r in practice.status()["indexes"])
    rows = []
    for e in [{"id": "router"}] + [e for e in weight_index.list_indices() if e.get("id") not in ("router", None)]:
        try:
            rows.append(_row(e, known))
        except Exception as x:                  # something odd about one of them must not hide the others
            print("[experts] %s: %r" % (e.get("id"), x))
            rows.append({"id": e.get("id"), "name": study_log._name(e.get("id")), "error": "%s: %s" % (type(x).__name__, str(x)[:160])})
    return {"ok": True, "rows": sorted(rows, key=lambda r: not r.get("error") and not r.get("lessons") and not r.get("weights"))}


_SHOWN = {"mark": None, "res": None, "busy": False}


def _mark():
    """Changes when there is something else to show."""
    import practice
    out = []
    for f in (_path(), study_log.path(), practice.PATH, weight_index.INDEX_FILE, weight_index.DATASETS_DIR, weight_index.ADAPTERS_DIR):
        try:
            st = os.stat(f)
            out.append((st.st_mtime, st.st_size))
        except OSError:
            out.append(None)
    try:
        out += [(n, os.path.getsize(os.path.join(weight_index.DATASETS_DIR, n))) for n in sorted(os.listdir(weight_index.DATASETS_DIR))]
    except OSError:
        pass
    return out


def shown():
    """results() for the page, at once: worked out beside everything else, by one thread however often it is asked for. "busy" while
    there is nothing to show yet."""
    mark = _mark()
    with _LOCK:
        begin = not _SHOWN["busy"] and mark != _SHOWN["mark"]
        if begin:
            _SHOWN["busy"] = True

    def work():
        try:
            res = results()
        except Exception as x:
            print("[experts] %r" % x)
            res = {"ok": False, "error": "The list of his weights can't be made: %s: %s" % (type(x).__name__, str(x)[:160])}
        _SHOWN.update(res=res, mark=mark, busy=False)
    if begin:
        threading.Thread(target=work, name="skills", daemon=True).start()
    return _SHOWN["res"] or {"ok": True, "rows": [], "busy": True}


def forget(index_id):
    """He starts this skill again from nothing. How long it may learn was set by a person, so that stays."""
    with _LOCK:
        data = _read()
        had = data.pop(index_id, None) or {}
        if had.get("hours") is not None:
            data[index_id] = {"hours": had["hours"]}
        os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)
        with open(_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(_path() + ".tmp", _path())


NAME, ABOUT, SAYINGS, SAY = 40, 160, 24, 300      # the longest name, the longest "what for" (he reads all of them to choose), how many examples, and how long one is


def add(data):
    """A person makes a new index. sayings: things they would say to him that belong to it. They are where he sends such a sentence from now on, and
    what the choosing between indices learns from."""
    import agent_router
    name, about = (" ".join(str(data.get(k) or "").split()) for k in ("name", "about"))
    camera = bool(data.get("camera"))
    said = data.get("sayings") or []
    said = [" ".join(str(s).split())[:SAY] for s in (said if isinstance(said, list) else str(said).split("\n"))]
    said = list(dict((agent_router.normalize_route_text(s), s) for s in said if agent_router.normalize_route_text(s)).values())
    i = weight_index.re_sub_underscores(re.sub(r"[^a-z0-9]+", "_", name.lower()))[:weight_index.MAX_INDEX_ID_LEN].strip("_")
    if not i:
        return {"ok": False, "error": "Give it a name with letters or digits."}
    if len(name) > NAME:
        return {"ok": False, "error": "That name is too long: %d characters at most." % NAME}
    if not about:
        return {"ok": False, "error": "Say what it is for. He goes by that when he chooses."}
    if len(about) > ABOUT:
        return {"ok": False, "error": "Say what it is for in %d characters at most: he reads this for every index, each time he chooses." % ABOUT}
    if len(said) > SAYINGS:
        return {"ok": False, "error": "%d examples at most." % SAYINGS}
    with weight_index._LOCK:
        weight_index.ensure_router_index()
        for e in weight_index.list_indices():
            if i == e.get("id") or name.lower() in (str(e.get("name")).lower(), study_log._name(e.get("id")).lower()):
                return {"ok": False, "error": "There is already an index called \u201c%s\u201d." % study_log._name(e.get("id"))}
        prompt = "You are the %s specialist of a robot. What you are for: %s Answer briefly and practically, in one to three sentences." % (name, about.rstrip(".") + ".")
        weight_index.create_index(i, description=about, keywords=agent_router.content_tokens(name) + agent_router.distinctive_tokens(" ".join(said)),
                                  system_prompt=prompt + (" Say only what you can see in the live camera picture." if camera else ""),
                                  tools=["camera"] if camera else [], auto_created=False)
        kept = weight_index._read()
        for e in kept["adapters"]:
            if e.get("id") == i:
                e.update(name=name, by_hand=True)
        weight_index._write(kept)
    for s in said:
        agent_router.record_routing_example(s, i, camera, source="correction:person")
    return {"ok": True, "id": i, "name": name}


_LOOK = {}


def look(jpeg):
    """The picture for a lesson about what he sees: the person sees it first, and exactly that one is kept."""
    if not jpeg:
        return {"ok": False, "error": "His camera gives no picture right now."}
    _LOOK.clear()
    _LOOK["%x" % random.getrandbits(48)] = jpeg
    return {"ok": True, "look": list(_LOOK)[0], "picture": "data:image/jpeg;base64," + base64.b64encode(jpeg).decode("ascii")}


def teach(data):
    """A person gives an index a lesson: a question and its right answer. The same question again puts the answer right."""
    import agent_router
    e = weight_index.get_index(data.get("id"))
    if not e or e["id"] in weight_index.UNROUTED or e["id"] == "vision_overlay":
        return {"ok": False, "error": "He can't be taught this one with questions and answers."}
    q, a = (str(data.get(k) or "").strip() for k in ("question", "answer"))
    if not q or not a:
        return {"ok": False, "error": "It takes a question and the right answer."}
    if len(q) > SAY or len(a) > 2 * SAY:
        return {"ok": False, "error": "Too long: %d characters for the question and %d for the answer at most." % (SAY, 2 * SAY)}
    i, camera = e["id"], "camera" in (e.get("tools") or [])
    rec = {"type": "correction", "source": "person", "lesson": True, "prompt": q, "response": "", "correction": a}
    if camera:
        jpeg = _LOOK.get(str(data.get("look") or ""))
        if not jpeg:
            return {"ok": False, "error": "This one is about what he sees, so the lesson needs a picture. Take one first."}
        rec["image_path"] = agent_router.save_snapshot(i, jpeg, tag="lesson")
        if not rec["image_path"]:
            return {"ok": False, "error": "The picture could not be saved."}
    with weight_index._LOCK:
        if not camera:
            had = weight_index.load_examples(i, excluded=True)
            left = [r for r in had if not (r.get("lesson") and " ".join(str(r.get("prompt")).lower().split()) == " ".join(q.lower().split()))]
            if len(left) < len(had):
                weight_index.rewrite_examples(i, left)
        weight_index.record_example(i, rec)
    if e.get("by_hand"):
        agent_router.record_routing_example(q, i, camera, source="correction:person")
    _LOOK.clear()
    return {"ok": True, "lessons": len(_lessons(i))}


def unused(e):
    """A topic that he once made from a message and that has too few lessons to answer anything."""
    import agent_router
    return bool(e.get("auto_created")) and not weight_index.is_protected_index(e) and not agent_router.can_answer(e)


def topics(prompt="", index_id=None):
    """{"topics": where a right answer can go, "picked": where this question belongs, "made": the topics he once made himself}."""
    import agent_router
    entries = [e for e in weight_index.list_indices() if e.get("id") not in weight_index.UNROUTED]
    rows = [{"id": e["id"], "name": str(e.get("name") or e["id"]).replace("_", " "), "about": e.get("description") or "", "camera": "camera" in (e.get("tools") or [])}
            for e in entries if e["id"] != "vision_overlay" and agent_router.can_answer(e)]
    ids, picked = [r["id"] for r in rows], None
    if prompt and not agent_router.is_followup(prompt) and index_id != "robot_control":
        picked = agent_router.decide(prompt, agent_router.keyword_route(prompt))["index"]        # without the model, which may be busy
        picked = None if picked == "robot_control" else picked
    return {"ok": True, "topics": rows, "picked": next((i for i in (picked, index_id, "general") if i in ids), None), "made": [e["id"] for e in entries if made(e)]}


def made(e):
    """A topic he once made himself, which a person may delete from the chat."""
    return bool(e.get("auto_created")) and not e.get("by_hand") and not weight_index.is_protected_index(e)


def move_lessons(records, to=None):
    """Ratings and right answers of a topic that is gone: each goes to where its question belongs now, or all to one topic. How many."""
    import agent_router
    n = 0
    for r in records:
        q = str(r.get("prompt") or "").strip()
        if not q:
            continue
        r = dict((k, v) for k, v in r.items() if k != "index")
        i = to or agent_router.decide(q, agent_router.keyword_route(q))["index"]
        e = weight_index.get_index(i) or {}
        if "camera" in (e.get("tools") or []):
            if not r.get("image_path") and not r.get("image_emb"):          # without its picture it can't be learned there
                i = "general"
        else:
            for k in ("image_path", "image_emb", "image_embs"):
                r.pop(k, None)
        weight_index.record_example(i, r)
        n += 1
    return n


def delete_topic(index_id, to=None):
    """A person deletes a topic that he made himself. What they taught him there is kept. The files stay on the SSD, as with start_over()."""
    e = weight_index.get_index(index_id)
    if not e:
        return {"ok": False, "gone": True, "error": "That topic is gone already."}
    if not made(e):
        return {"ok": False, "error": "He needs this one, or you made it yourself. The Training tab can reset or delete it."}
    if to and (to == e["id"] or to not in [t["id"] for t in topics()["topics"]]):
        return {"ok": False, "error": "There is no such topic to move the lessons to."}
    records = [r for r in weight_index.load_examples(e["id"]) if r.get("type") in KEPT]
    res = start_over(e["id"], True)
    return dict(res, id=e["id"], moved=move_lessons(records, to)) if res.get("ok") else res


KEPT = ("good", "bad", "correction", "teacher_correction", "fix_model_example", "api_answer")       # what a person or an API said, not what he found on the web


def delete(index_id):
    """A person deletes an index on the Training tab. Of a topic that he made himself, what they said about his answers is kept."""
    e = weight_index.get_index(index_id)
    return delete_topic(e["id"]) if e and made(e) else start_over(index_id, True)


def tidy(ids):
    """A person deletes the topics that they were shown. One that has become useful meanwhile stays."""
    gone = []
    for i in ids if isinstance(ids, list) else []:
        e = weight_index.get_index(i)
        if e and unused(e) and (delete_topic(e["id"]) if made(e) else start_over(e["id"], True)).get("ok"):
            gone.append(e["id"])
    return {"ok": bool(gone), "deleted": gone, "error": None if gone else "None of them could be deleted."}


def start_over(index_id, delete=False):
    """A person resets an index: its weights are set aside and he learns again from the same lessons. delete: the lessons go as well, and so does the index
    itself unless his software needs one of that name. The files stay on the SSD, renamed to end in .off: some of these answers were paid for."""
    import drive_recorder
    import practice
    e = weight_index.get_index(index_id)
    i = (e or {}).get("id") or ("router" if index_id == "router" else None)
    if not i:
        return {"ok": False, "error": "There is no such index."}
    if any(j.get("index") == i and j.get("state") == "running" for j in lora_trainer.active_jobs()):
        return {"ok": False, "error": "He is training on that now. Cancel that training first."}
    if i == drive_recorder.INDEX:
        if delete:
            return {"ok": False, "error": "What he learns driving from are your drives. Delete those one by one, or reset this."}
        return drive_recorder.RECORDER.reset() if drive_recorder.RECORDER else {"ok": False, "error": "The recorder is not running."}
    if delete and i == "router":
        return {"ok": False, "error": "He needs this one to choose between the others. It can be reset."}
    mark = time.strftime("%Y%m%d-%H%M%S")
    lora_trainer.set_aside_lora(i)
    old = lora_trainer.lora_path_for(i) + ".bak"
    if os.path.isfile(old):                     # or a later step back would bring them in again
        os.replace(old, "%s.%s.off" % (old, mark))
    study_log.forget(i)
    forget(i)
    practice.forget(i)
    if delete:
        for j in lora_trainer.scheduler_snapshot()[1]:
            if j.get("index") == i:
                lora_trainer.remove_job(j["job_id"], "Its index was deleted")
        with weight_index._LOCK:
            path = weight_index._examples_path(weight_index._slug(i))
            if os.path.exists(path):
                os.replace(path, "%s.%s.off" % (path, mark))
            if not weight_index.is_protected_index(e):
                data = weight_index._read()
                data["adapters"] = [a for a in data["adapters"] if a.get("id") != i]
                if data.get("active") == i:
                    data["active"] = "general"
                weight_index._write(data)
    return {"ok": True}
