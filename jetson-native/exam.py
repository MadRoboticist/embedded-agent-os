#!/usr/bin/env python3
"""Is he getting better? A fixed exam, asked again after he has trained.

The same questions every time, none of which he may train on, graded here without any big model:
  seeing     pictures from the web that were held out, with what their own caption says
  driving    moments of the drives that are kept for tests: the move the person made
  choosing, himself, talking    training_sets_data/exam.json, questions with one right answer. Choosing: the index that would really answer
His answers with his training are compared with those of the plain model, which has none, question by question. "Better" is
only said if it would hardly happen by chance (sign test on the questions whose result changed, 1 in 20). The answers are
the most likely ones (temperature 0), so without new training the result is the same and he isn't tested again.
exam.json (state) keeps the questions and all results. Python 3.6. Test: test_progress.py"""
import hashlib
import json
import math
import os
import re
import threading
import time

import agent_router
import lora_trainer
import study_log
import weight_index

QUESTIONS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_sets_data", "exam.json")
INDEX = {"seeing": "vision_scene", "driving": "driving", "choosing": "router", "himself": "about_twisty", "talking": "general"}
SKILLS = ("vision_scene", "vision_overlay", "general", "about_twisty", "robot_control")
PICTURES = (8, 16)              # the exam begins with so many, and is replaced once by a bigger one
MOMENTS = (8, 12)
EVERY_S = 20 * 3600.0
KIND, SOURCE = "exam", "idle"
GRADED = "the index that answers"
SURE = 0.05
_LOCK = threading.RLock()


def _path():
    return os.path.join(lora_trainer.TRAIN_DIR, "exam.json")


def _read():
    with _LOCK:
        try:
            with open(_path(), encoding="utf-8") as f:
                got = json.load(f)
            return got if isinstance(got, dict) else {}
        except (OSError, IOError, ValueError):
            return {}


def _write(data):
    with _LOCK:
        os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)
        with open(_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(_path() + ".tmp", _path())


def _id(*what):
    return hashlib.md5(json.dumps(what).encode("utf-8")).hexdigest()[:12]


def _hash(path):
    try:
        with open(path, "rb") as f:
            return hashlib.md5(f.read()).hexdigest()
    except (OSError, IOError):
        return None


# ----------------------------------------------------------------- questions

def _taught(index_id):
    """Questions that he is trained on, as sets of words. The router also learns from the questions of all the others."""
    import training_sets
    ids = [e.get("id") for e in weight_index.list_indices()] if index_id == "router" else [index_id]
    return set(frozenset(training_sets.words(p["prompt"])) for i in set(ids + [index_id]) for p in lora_trainer.training_pairs(i, limit=100000))


def _written(part):
    import training_sets
    with open(QUESTIONS, encoding="utf-8") as f:
        rows = json.load(f)[part]
    known = _taught(INDEX[part])
    return [{"id": _id(part, q, a), "q": q, "a": a} for q, a in rows if frozenset(training_sets.words(q)) not in known]


def _on_paper(part):
    """(what changes with the questions in the file, their ids)"""
    with open(QUESTIONS, encoding="utf-8") as f:
        ids = set(_id(part, q, a) for q, a in json.load(f)[part])
    return _id(sorted(ids)), ids


def _pictures():
    """Three questions about each picture that idle learning has held out."""
    import idle_learning
    tests = [t for t in idle_learning._read().get("tests") or [] if t.get("q") == idle_learning.NAME_IT and os.path.isfile(t.get("path") or "")]
    if len(tests) < PICTURES[0]:
        return [], len(tests)
    learned = set(_hash(p) for p in set(r.get("image_path") or "" for r in weight_index.load_examples(INDEX["seeing"])) if p)
    out, seen = [], set()
    for n, t in enumerate(tests):
        h = _hash(t["path"])
        if h in learned or h in seen:
            continue
        seen.add(h)
        for q, a in idle_learning._lessons(t["subject"], {}, n):
            out.append({"id": _id(h, q), "q": q, "a": a, "path": t["path"], "hash": h, "subject": t["subject"]})
    return out, len(seen)


def _moments():
    import drive_recorder
    rec = drive_recorder.RECORDER
    if rec is None:
        return [], 0
    _, tests = rec._split([])
    out = [{"id": _id([os.path.join(os.path.basename(os.path.dirname(f)), os.path.basename(f)) for f in frames]), "q": "Which way?", "ask": prompt, "a": drive_recorder.kind(reply), "frames": list(frames)}
           for frames, reply, prompt in tests]
    return (out if len(set(o["a"] for o in out)) > 1 else []), len(out)


def _there(item):
    """Drives and pictures can be deleted. Then they are not asked about any more."""
    if item.get("frames") and not item.get("ask"):
        return False                    # from when he wasn't told where to
    return all(os.path.isfile(f) for f in item.get("frames") or ([item["path"]] if item.get("path") else []))


def _questions(part, state):
    """The items of the exam for this part, and why there are none. state: that of the part. Changes it when the exam is made."""
    had = state.get("items") or []
    left = [i for i in had if _there(i)]
    if part == "choosing" and had and state.get("graded") != GRADED:       # until then his choice was graded, not where the question ended up
        had = []
    if part in ("choosing", "himself", "talking"):
        mark, ids = _on_paper(part)
        if state.get("asks") != mark and not (state.get("asks") is None and all(i["id"] in ids for i in had)):
            had = []                    # an update brought other questions, or another right answer
        state["asks"] = mark
        if not had:
            plain = state.get("plain") or {}
            state.update(items=_written(part), version=(state.get("version") or 0) + 1, open=None, plain={} if part == "choosing" else dict((i, plain[i]) for i in ids if i in plain))
            if part == "choosing":
                state["graded"] = GRADED
        else:                                   # he has been taught one of them meanwhile: that would be cheating
            ok = set(i["id"] for i in _written(part))
            state["items"] = [i for i in had if i["id"] in ok]
        return state["items"], ""
    sizes = PICTURES if part == "seeing" else MOMENTS
    if not left or len(had) - len(left) > len(had) // 3 or state.get("size") == sizes[0]:
        items, n = _pictures() if part == "seeing" else _moments()
        size = next((s for s in reversed(sizes) if n >= s and items), 0)
        if size and (not left or size != state.get("size") or len(left) < len(had)):
            picked = items[-3 * size:] if part == "seeing" else items[:size]
            state.update(items=picked, version=(state.get("version") or 0) + 1, size=size)
            return picked, ""
        if not left:
            return [], ("It starts when idle learning has set aside %d different pictures for tests. So far %d." if part == "seeing" else
                        "It starts when the drives kept for tests have %d moments with different moves. One drive in four is kept. So far %d.") % (sizes[0], n)
    state["items"] = left
    return left, ""


def holds(path):
    """Whether this picture is part of the exam, so that he must not learn from it."""
    items = ((_read().get("parts") or {}).get("seeing") or {}).get("items") or []
    return bool(items) and _hash(path) in set(i.get("hash") for i in items)


# ------------------------------------------------------------------- asking

def _say(system, content, index_id, tokens, before=(), grammar=None):
    with agent_router.LLM_LOCK:
        return agent_router.llama_chat([{"role": "system", "content": system}] + list(before) + [{"role": "user", "content": content}],
                                       lora=weight_index.lora_request_for(index_id)[0], max_tokens=tokens, temperature=0.0, timeout=180, **({"grammar": grammar} if grammar else {})) or ""


def answer(part, item, trained):
    """(what he says, whether it is right)"""
    index_id = INDEX[part]
    use = index_id if trained else None
    if part == "driving":
        import drive_recorder
        jpegs = []
        for f in item["frames"]:
            with open(f, "rb") as h:
                jpegs.append(h.read())
        said = drive_recorder.ask(jpegs, trained, item["ask"])
        return said, drive_recorder.near(drive_recorder.kind(said), item["a"])
    if part == "choosing":
        catalog = "\n".join(line for i, line in agent_router.catalog_lines() if i in SKILLS)
        if not trained or not agent_router.router_proven():     # as in the chat: the word rules choose until the router has proven itself
            got = agent_router.decide(item["q"], agent_router.keyword_route(item["q"]))["index"]
            return "The word rules send it to %s." % got, got == item["a"]
        said = _say(agent_router.router_system_prompt(catalog), item["q"], use, 40,
                    [{"role": "user", "content": agent_router.ROUTER_FEWSHOT_USER}, {"role": "assistant", "content": agent_router.ROUTER_FEWSHOT_REPLY}],
                    agent_router.route_grammar([i for i, _line in agent_router.catalog_lines() if i in SKILLS]))
        got = agent_router.decide(item["q"], agent_router.routed(item["q"], said))["index"]
        return "%s (answered by %s)" % (said, got), got == item["a"]
    system = (weight_index.get_index(index_id) or {}).get("system_prompt") or ""
    if part == "seeing":
        import idle_learning
        with open(item["path"], "rb") as h:
            url = agent_router._image_data_uri(h.read())
        said = _say(system, [{"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": item["q"]}], use, 40)
        return said, idle_learning.right(item["q"], said, item["subject"])
    said = _say(system, item["q"], use, 60)
    return said, bool(re.search(item["a"], said.lower()))


def _stamp(index_id):
    """Which training he has now: changes with it."""
    p = lora_trainer.current_lora(index_id)
    return "%s %d" % (os.path.basename(p), int(os.path.getmtime(p))) if p else ""


def due(part, state=None, now=None, soon=False):
    """Whether his training has changed since the last test. soon: also if that was today."""
    state = ((_read().get("parts") or {}).get(part) or {}) if state is None else state
    runs = [r for r in state.get("runs") or [] if r["version"] == state.get("version")]
    if not runs:
        return True
    return runs[-1]["stamp"] != _stamp(INDEX[part]) and (soon or (time.time() if now is None else now) - runs[-1]["at"] >= EVERY_S)


def run(job, soon=False):
    """Test the parts that are due. What was asked already is kept if he is interrupted."""
    said = []
    for part, name in study_log.CATEGORIES:
        data = _read()
        state = data.setdefault("parts", {}).setdefault(part, {})
        items, why = _questions(part, state)
        state["why"] = why
        _write(data)
        if not items or not due(part, state, soon=soon):
            continue
        stamp = _stamp(INDEX[part])
        open_ = state.get("open") or {}
        if open_.get("stamp") != stamp or open_.get("version") != state["version"]:
            open_ = {"stamp": stamp, "version": state["version"], "got": {}, "said": {}}
        plain = state.get("plain") or {}
        todo = [(i, False) for i in items if i["id"] not in plain] + ([(i, True) for i in items if i["id"] not in open_["got"]] if stamp else [])
        for n, (item, trained) in enumerate(todo):
            lora_trainer.wait_for_motion(job)
            if lora_trainer.stop_requested(job):
                raise Stopped()
            lora_trainer.update_job(job, message="Exam, %s: question %d of %d%s..." % (name.lower(), n + 1, len(todo), "" if trained else ", as he was without training"))
            text, ok = answer(part, item, trained)
            if trained:
                open_["got"][item["id"]], open_["said"][item["id"]] = int(ok), str(text)[:160]
            else:
                plain[item["id"]] = int(ok)
                if not stamp:
                    open_["said"][item["id"]] = str(text)[:160]
            state.update(open=open_, plain=plain)
            _write(data)
        if _stamp(INDEX[part]) != stamp:
            continue                            # somebody trained him in between
        got = open_["got"] if stamp else dict((i["id"], plain[i["id"]]) for i in items)
        entry = {"at": time.time(), "version": state["version"], "stamp": stamp, "got": dict((i["id"], got[i["id"]]) for i in items), "hours": round(_hours(part), 2)}
        state["runs"] = (state.get("runs") or []) + [entry]
        state["runs"] = state["runs"][:3] + state["runs"][3:][-117:]
        state["said"], state["open"] = open_["said"], None
        _write(data)
        said.append("%s %d of %d right" % (name, sum(entry["got"].values()), len(items)))
    data = _read()
    data["at"] = time.time()
    _lessons(data)
    _write(data)
    import methods
    undone = methods.veto()
    return ("Exam: %s. %s" % ("; ".join(said), undone)).strip() if said else "Exam: nothing was trained since the last one, so the results stay."


def _hours(part):
    return sum(r["seconds"] for r in study_log.runs() if r["kept"] and not r.get("trial") and study_log.category(r["index"]) == part) / 3600.0


def _lessons(data):
    """How many of the lessons that he was taught he knows. Not a test: he practices these very lessons."""
    import practice
    rows = practice.status()["indexes"]
    known, total = sum(r["known"] for r in rows), sum(r["lessons"] for r in rows)
    old = data.get("lessons") or []
    if total and (not old or old[-1][1:] != [known, total]):
        data["lessons"] = (old + [[time.time(), known, total]])[-120:]


class Stopped(Exception):
    pass


def worker(soon):
    def go(job):
        try:
            text = run(job, soon)
        except Stopped:
            if not job.get("pause_requested"):
                lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now(), message="The exam was stopped. What was asked is kept.")
            return
        except Exception as e:
            lora_trainer.update_job(job, state="error", finished=lora_trainer._now(), error=str(e), message="The exam failed: %s" % e)
            _WAIT[0] = time.time() + 3600
            return
        lora_trainer.update_job(job, state="done", outcome="tested", finished=lora_trainer._now(), message=text)
    return go


_WAIT = [0.0]


def _waiting():
    return any(j.get("kind") == KIND for j in lora_trainer.active_jobs())


def start(idle=True, now=None):
    """Queue an exam. idle: only if there is something new to find out, and at most once a day. Returns the job or None."""
    now = time.time() if now is None else now
    if _waiting() or (idle and now < _WAIT[0]):
        return None
    if idle:
        data = _read()
        if data.get("at") and now - data["at"] < EVERY_S:
            return None
        parts = data.get("parts") or {}
        if not any(due(p, parts.get(p) or {}, now) for p in INDEX if not (parts.get(p) or {}).get("why")) and now - (data.get("at") or 0) < 7 * EVERY_S:
            return None
    return lora_trainer.submit_job("general", KIND, worker(not idle), source=SOURCE if idle else "asked", fields=None if idle else {"priority_level": 1, "priority": "medium"})[0]


lora_trainer.register_job_rebuilder(KIND, lambda spec: worker(spec.get("source") != SOURCE))


# ------------------------------------------------------------------ results

def chance(better, worse):
    """How likely a difference like this is if nothing had changed: two-sided sign test."""
    n, k = better + worse, max(better, worse)
    if not n:
        return 1.0
    c = lambda i: math.factorial(n) // (math.factorial(i) * math.factorial(n - i))
    return min(1.0, 2.0 * sum(c(i) for i in range(k, n + 1)) / 2 ** n)


def compare(old, new):
    """{"better", "worse", "p", "is": "better" | "worse" | "same" | "unclear"} over the questions that both have."""
    ids = [i for i in new if i in old]
    up, down = sum(new[i] > old[i] for i in ids), sum(new[i] < old[i] for i in ids)
    p = chance(up, down)
    return {"better": up, "worse": down, "p": round(p, 3), "is": ("better" if up > down else "worse") if p < SURE else "unclear" if up or down else "same"}


def spread(good, n):
    """The share that is right in the long run, 95 %: Wilson."""
    if not n:
        return 0.0, 1.0
    z, p = 1.96, good / float(n)
    mid, half = (p + z * z / (2 * n)) / (1 + z * z / n), z * math.sqrt(p * (1 - p) / n + z * z / (4.0 * n * n)) / (1 + z * z / n)
    return max(0.0, mid - half), min(1.0, mid + half)


def latest(family):
    """{part: its last result} of the parts that methods.py calls "words" or "pictures"."""
    parts = _read().get("parts") or {}
    mine = [p for p in INDEX if (p in ("seeing", "driving")) == (family == "pictures")]
    return dict((p, parts[p]["runs"][-1]) for p in mine if (parts.get(p) or {}).get("runs"))


def results():
    data, out = _read(), []
    for part, name in study_log.CATEGORIES:
        s = (data.get("parts") or {}).get(part) or {}
        runs = [r for r in s.get("runs") or [] if r["version"] == s.get("version")]
        row = {"id": part, "name": name, "why": s.get("why") or ("" if runs else "Not tested yet."), "runs": [], "n": 0}
        if runs:
            ids = [i for i in runs[-1]["got"] if all(i in r["got"] for r in runs)]
            pick = lambda got: dict((i, got[i]) for i in ids if i in got)
            now, plain = pick(runs[-1]["got"]), pick(s.get("plain") or {})
            low, high = spread(sum(now.values()), len(ids))
            row.update(n=len(ids), right=sum(now.values()), plain=sum(plain.values()), low=round(low, 3), high=round(high, 3), vs_plain=compare(plain, now), trained=bool(runs[-1]["stamp"]),
                       vs_first=compare(pick(runs[0]["got"]), now) if len(runs) > 1 else None, runs=[[r["at"], sum(pick(r["got"]).values()), r.get("hours")] for r in runs],
                       questions=[{"q": i["q"] if not i.get("subject") else "%s (a picture of: %s)" % (i["q"], i["subject"]), "said": (s.get("said") or {}).get(i["id"], ""), "right": now[i["id"]], "plain": plain.get(i["id"])}
                                  for i in s.get("items") or [] if i["id"] in now])
            if part == "choosing":
                by = {}
                for i in s["items"]:
                    if i["id"] in now:
                        b = by.setdefault(i["a"], [0, 0, {}])
                        b[0], b[1] = b[0] + now[i["id"]], b[1] + 1
                        if not now[i["id"]]:
                            to = (agent_router._parse_route_json((s.get("said") or {}).get(i["id"], "")) or {}).get("index") or "none"
                            b[2][to] = b[2].get(to, 0) + 1
                row["skills"] = [[study_log._name(k), v[0], v[1], study_log._name(max(v[2], key=v[2].get)) if v[2] else ""] for k, v in by.items()]
            if part == "driving":
                moves = [i["a"] for i in s["items"] if i["id"] in now]
                row["always"] = max(moves.count(m) for m in moves) if moves else 0
        out.append(row)
    return {"ok": True, "parts": out, "lessons": data.get("lessons") or [], "at": data.get("at"), "busy": _waiting()}
