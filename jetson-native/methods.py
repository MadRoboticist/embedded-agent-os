#!/usr/bin/env python3
"""Improves the way he is trained, by trying it out.

A method is {"lr": size of one correction, "accum": lessons per correction, "passes": how often he goes through the
lessons of one training}. Pictures (seeing, driving) and words (everything else) each have their own.
A trial takes lessons at random and sets a quarter aside. The method in use and up to two changed ones each train a new
adapter from nothing on the rest, with the same amount of computing. Then the lessons that were set aside are measured
with each: the lower the loss, the better the method carries over to what he has not seen. The adapters are thrown away.
A change is taken over after at least 3 trials with other lessons, if it was better in all but one of them at most, by
MARGIN on average, and chance is unlikely, both by the averages of the trials (T) and by the single lessons (SURE). Then changes of the new method are
tried, and so on. The exam (exam.py) is not used to choose, or it would stop being a fair test. It only has a veto: if he
does worse in it after a change, the change is undone.
methods.json keeps everything, also a trial that was interrupted. Python 3.6. Test: test_methods.py"""
import json
import math
import os
import random
import threading
import time

import exam
import experts
import lora_trainer
import study_log
import weight_index

FAMILIES = [("words", "Words"), ("pictures", "Pictures and driving")]
CHANGES = [("lr", 2.0), ("lr", 0.5), ("passes", 2.0), ("accum", 0.5), ("accum", 2.0), ("passes", 0.5)]
LIMITS = {"lr": (1.5e-4, 5e-3), "accum": (1, 8), "passes": (1, 8)}
LEARN, ASIDE, LEAST = 16, 8, 16         # lessons to learn, lessons set aside, and as many as an index must have for a trial
AT_ONCE = 2                             # changes per trial
TRIALS, MOST = 3, 6
MARGIN, SURE = 0.02, 0.01
T = {3: 4.30, 4: 3.18, 5: 2.78, 6: 2.57}   # Student's t, 2.5 %, for the averages of the trials: the lessons of one trial are not independent
EVERY_S, REST_S = 20 * 3600.0, 30 * 86400.0
KIND, SOURCE = "method_trial", "idle"
_LOCK = threading.RLock()
_WAIT = [0.0]


def _path():
    return os.path.join(lora_trainer.TRAIN_DIR, "methods.json")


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


def family(index_id):
    return "pictures" if study_log.category(index_id) in ("seeing", "driving") else "words"


def original():
    a = max(1, lora_trainer._env_int("AGENT_TRAIN_ACCUM", 4))
    return {"lr": lora_trainer.scale_lr_for_accum(lora_trainer.DEFAULTS["lr"], a), "accum": a, "passes": 2}


def current(fam):
    return dict(original(), **(((_read().get(fam) or {}).get("use")) or {}))


def adopted(index_id):
    """The method that was taken over for this index, or None: then he is trained as always."""
    use = (_read().get(family(index_id)) or {}).get("use")
    return dict(original(), **use) if use else None


def _change(method, what, by):
    """The changed method, or None if that goes too far."""
    v = method[what] * by
    if what != "lr":
        v = int(v)
    low, high = LIMITS[what]
    return dict(method, **{what: v}) if low <= v <= high and v != method[what] else None


def _name(what, by):
    return {("lr", 2.0): "Corrections twice as big", ("lr", 0.5): "Corrections half as big", ("passes", 2.0): "Half as many lessons at a time, each twice as often",
            ("passes", 0.5): "Twice as many lessons at a time, each half as often", ("accum", 0.5): "Half as many lessons per correction", ("accum", 2.0): "Twice as many lessons per correction"}[(what, by)]


def _key(method):
    return "%g %d %d" % (method["lr"], method["accum"], method["passes"])


# ------------------------------------------------------------------ judging

def judge(trials):
    """trials: [[[loss with the method in use, loss with the change] per lesson set aside]]. None for a loss: the training
    went wrong. {"n", "gain": how much lower the loss is on average, "won", "p", "is": "better" | "no" | ""}"""
    gains, up, down = [], 0, 0
    for rows in trials:
        if any(r[1] is None for r in rows):
            gains.append(-1.0)
            down += len(rows)
            continue
        a, b = sum(r[0] for r in rows), sum(r[1] for r in rows)
        gains.append((a - b) / a if a else 0.0)
        up += sum(r[1] < r[0] for r in rows)
        down += sum(r[1] > r[0] for r in rows)
    n = len(gains)
    gain = sum(gains) / n if n else 0.0
    won, p = sum(g > 0 for g in gains), exam.chance(up, down)
    spread = math.sqrt(sum((g - gain) ** 2 for g in gains) / (n - 1)) if n > 1 else 0.0
    steady = n >= TRIALS and gain * math.sqrt(n) >= T[min(n, 6)] * spread
    say = ""
    if steady and gain >= MARGIN and won >= n - 1 and up > down and p < SURE:
        say = "better"
    elif n >= MOST or (n >= TRIALS and gain <= 0) or (n >= 2 and gain < -0.1):
        say = "no"
    return {"n": n, "gain": round(gain, 4), "won": won, "p": round(p, 4), "is": say}


def _open(state, method):
    """The changes of this method that are undecided: [(what, by, changed method, trials)], those with the most trials first."""
    out = []
    for n, (what, by) in enumerate(CHANGES):
        m = _change(method, what, by)
        if m is None or _key(m) in (state.get("vetoed") or []):
            continue
        trials = (state.get("trials") or {}).get(_key(m)) or []
        if not judge(trials)["is"]:
            out.append((-len(trials), n, what, by, m, trials))
    return [o[2:] for o in sorted(out, key=lambda o: o[:2])]


# ------------------------------------------------------------------- a trial

def _lessons(index_id):
    return [p for p in lora_trainer.training_pairs(index_id, limit=100000) if p.get("prompt") and p.get("reply")]


def _group(p):
    """Lessons about the same picture stay together, so that none of it is known already."""
    return json.dumps(p.get("image_embs") or p.get("image_path") or p.get("image_emb") or [p["prompt"], p["reply"]])


def _able(fam):
    """[(index, lessons)] with enough lessons for a trial"""
    out = []
    for i in ["router"] + [e.get("id") for e in weight_index.list_indices() if e.get("id") != "router"]:
        if i and family(i) == fam:
            got = _lessons(i)
            if len(got) >= LEAST:
                out.append((i, got))
    return out


def _new_trial(fam, state, rnd=random):
    """Choose lessons and methods. None if there is nothing to try or too little to try it on."""
    method = current(fam)
    todo, able = _open(state, method)[:AT_ONCE], _able(fam)
    if not todo or not able:
        return None
    turns = state.setdefault("turns", {})
    index_id, lessons = min(able, key=lambda a: (turns.get(a[0], 0), a[0] != "router"))
    turns[index_id] = turns.get(index_id, 0) + 1
    groups = {}
    for p in lessons:
        groups.setdefault(_group(p), []).append(p)
    order = list(groups.values())
    rnd.shuffle(order)
    aside, learn, most = [], [], min(ASIDE, len(lessons) // 3)
    for g in order:
        if len(aside) < most:
            aside += g[:most - len(aside)]
        else:
            learn += g
    return {"index": index_id, "learn": learn[:2 * LEARN], "aside": aside, "arms": [{"method": method}] + [{"method": m} for _w, _b, m, _t in todo], "at": time.time()}


def _share(learn, method, passes):
    """The lessons and passes for one method, so that each does the same computing."""
    n = min(LEARN, len(learn))
    k = int(round(n * passes / float(method["passes"])))
    k = max(4, min(len(learn), k))
    return learn[:k], max(1, int(round(n * passes / float(method["accum"]))))


def steps_for(method, usual_steps, usual_accum, n):
    """Corrections for a real training: the same computing as always, but at least the passes of the method."""
    work = max(usual_steps * usual_accum, method["passes"] * n if method["passes"] > original()["passes"] else 0)
    return max(1, min(int(math.ceil(work / float(method["accum"]))), max(1, lora_trainer._env_int("AGENT_TRAIN_MAX_STEPS", 40)) * usual_accum // method["accum"]))


def _trial(job, fam):
    data = _read()
    state = data.setdefault(fam, {})
    t = state.get("open")
    if not t:
        t = _new_trial(fam, state)
        if t is None:
            return None
        state["open"] = t
        _write(data)
    say = lambda text: lora_trainer.update_job(job, message="Comparing methods (%s): %s" % (dict(FAMILIES)[fam].lower(), text))
    say("getting the lessons ready...")
    ready = lora_trainer.embed_pictures(t["learn"] + t["aside"], job)
    if lora_trainer.stop_requested(job):
        raise exam.Stopped()
    keys = set(_group(p) for p in t["aside"])
    learn, aside = [p for p in ready if _group(p) not in keys], [p for p in ready if _group(p) in keys]
    if len(learn) < 4 or len(aside) < 3:
        state["open"] = None
        _write(data)
        raise RuntimeError("the pictures of the lessons could not be read")
    passes = t["arms"][0]["method"]["passes"]
    for n, arm in enumerate(t["arms"]):
        if "losses" in arm:
            continue
        got = []

        def check(adapter):
            say("measuring way %d of %d on lessons that it has not seen..." % (n + 1, len(t["arms"])))
            got.append(lora_trainer.measure(t["index"], aside, adapter, job))
            return "it was only a trial"

        say("training way %d of %d..." % (n + 1, len(t["arms"])))
        mine, steps = _share(learn, arm["method"], passes)
        res = lora_trainer.run_training(t["index"], pairs=mine, job=job, reason="trial", check=check, trial=dict(arm["method"], steps=steps))
        if lora_trainer.stop_requested(job) or res.get("canceled") or (got and got[0] is None):
            raise exam.Stopped()
        if not res.get("rejected"):
            raise RuntimeError(res.get("error") or "the training failed")
        arm["losses"] = got[0] if got else None         # None: it went astray, so the method is no good here
        _write(data)
    base = t["arms"][0]["losses"]
    state["open"] = None
    if not base or all(v is None for v in base):
        _write(data)
        raise RuntimeError("the method in use could not be measured")
    use = [i for i, v in enumerate(base) if v is not None]
    for arm in t["arms"][1:]:
        rows = [[base[i], arm["losses"][i] if arm["losses"] else None] for i in use]
        state.setdefault("trials", {}).setdefault(_key(arm["method"]), []).append(rows)
    state["count"] = (state.get("count") or 0) + 1
    text = _decide(fam, state)
    _write(data)
    return text or "Compared %d ways on lessons of \"%s\". No decision yet, he needs more trials." % (len(t["arms"]), t["index"])


def _decide(fam, state):
    method, best = current(fam), None
    for what, by in CHANGES:
        m = _change(method, what, by)
        r = judge((state.get("trials") or {}).get(_key(m)) or []) if m else {"is": ""}
        if r["is"] == "better" and (best is None or r["gain"] > best[1]["gain"]):
            best = (m, r, _name(what, by))
    if best is None:
        if not _open(state, method):
            state["rest"] = time.time() + REST_S
            return "None of the changes is better than how he is trained now (%s)." % dict(FAMILIES)[fam].lower()
        return ""
    m, r, name = best
    state.setdefault("history", []).append({"at": time.time(), "name": name, "from": method, "to": m, "gain": r["gain"], "trials": r["n"], "exam": exam.latest(fam)})
    state.update(use=m, trials={})
    return "%s: taken over for %s. New lessons came out %d%% better in %d trials." % (name, dict(FAMILIES)[fam].lower(), round(100 * r["gain"]), r["n"])


def veto():
    """After an exam: undo the last change of a family if he does clearly worse than before it."""
    data, said = _read(), []
    for fam, name in FAMILIES:
        state = data.get(fam) or {}
        last = (state.get("history") or [None])[-1]
        if not last or last.get("undone") or not state.get("use"):
            continue
        for part, old in (last.get("exam") or {}).items():
            now = exam.latest(fam).get(part)
            if now and now["at"] > last["at"] and now["version"] == old["version"] and now["stamp"] != old["stamp"] and exam.compare(old["got"], now["got"])["is"] == "worse":
                last["undone"] = "He did worse in the exam afterwards (%s)." % dict(study_log.CATEGORIES)[part].lower()
                state.setdefault("vetoed", []).append(_key(last["to"]))
                state.update(use=last["from"], trials={}, open=None)
                said.append("%s: \"%s\" was undone." % (name, last["name"]))
                break
    if said:
        _write(data)
    return " ".join(said)


# -------------------------------------------------------------------- the job

def worker():
    def go(job):
        try:
            data = _read()
            fams = sorted((f for f, _ in FAMILIES), key=lambda f: (not (data.get(f) or {}).get("open"), (data.get(f) or {}).get("count") or 0))
            text = next((x for x in (_trial(job, f) for f in fams if _due(f)) if x), None)
            data = _read()
            data["at"] = time.time()
            _write(data)
        except exam.Stopped:
            if not job.get("pause_requested"):
                lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now(), message="The comparison was stopped. What was measured is kept.")
            return
        except Exception as e:
            _WAIT[0] = time.time() + 6 * 3600
            lora_trainer.update_job(job, state="error", finished=lora_trainer._now(), error=str(e), message="Comparing methods failed: %s" % e)
            return
        lora_trainer.update_job(job, state="done", outcome="tested", finished=lora_trainer._now(), message=text or "There is nothing to compare: he needs at least %d lessons of one kind." % LEAST)
    return go


def _due(fam, now=None):
    state = _read().get(fam) or {}
    if (state.get("rest") or 0) > (time.time() if now is None else now):
        return False
    if state.get("rest"):                               # try again: he has other lessons now
        data = _read()
        data[fam].update(rest=None, trials={})
        _write(data)
    return True


def waiting():
    return any(j.get("kind") == KIND for j in lora_trainer.active_jobs())


def start(idle=True, now=None):
    now = time.time() if now is None else now
    if waiting() or not lora_trainer.trainer_binary():
        return None
    if idle:
        data = _read()
        if data.get("off") or now < _WAIT[0] or now - (data.get("at") or 0) < EVERY_S or not any(_due(f, now) and ((data.get(f) or {}).get("open") or _able(f)) for f, _ in FAMILIES):
            return None
    return lora_trainer.submit_job("general", KIND, worker(), source=SOURCE if idle else "asked", fields=None if idle else {"priority_level": 1, "priority": "medium"})[0]


lora_trainer.register_job_rebuilder(KIND, lambda spec: worker())


def act(data):
    """What the page asks for."""
    what, fam = data.get("do"), data.get("family")
    if what == "start":
        d = _read()
        for f, _ in FAMILIES:                           # asked for, so don't wait
            if (d.get(f) or {}).get("rest"):
                d[f]["rest"] = 1
        _write(d)
        job = start(idle=False)
        return {"ok": bool(job), "error": None if job else "A comparison is waiting or running already, or the trainer is not installed."}
    if waiting():
        return {"ok": False, "error": "A comparison is running. Wait for it, or take it out of the queue."}
    d = _read()
    if what in ("on", "off"):
        d["off"] = what == "off"
    elif what == "back" and fam in dict(FAMILIES):
        s = d.setdefault(fam, {})
        for h in s.get("history") or []:
            h.setdefault("undone", "You went back to the original method.")
        s.update(use=None, trials={}, open=None, vetoed=[], rest=None)
    else:
        return {"ok": False, "error": "He doesn't know that."}
    _write(d)
    return {"ok": True}


def results():
    data, out = _read(), []
    for fam, name in FAMILIES:
        s = data.get(fam) or {}
        m, rows = current(fam), []
        for what, by in CHANGES:
            c = _change(m, what, by)
            if c is not None:
                r = judge((s.get("trials") or {}).get(_key(c)) or [])
                r.update(name=_name(what, by), vetoed=_key(c) in (s.get("vetoed") or []))
                rows.append(r)
        t = s.get("open")
        out.append({"id": fam, "name": name, "method": m, "changed": bool(s.get("use")), "changes": rows, "count": s.get("count") or 0, "resting": s.get("rest"),
                    "open": sum("losses" in a for a in t["arms"]) if t else None,
                    "history": [{"at": h["at"], "name": h["name"], "gain": h["gain"], "trials": h["trials"], "undone": h.get("undone")} for h in s.get("history") or []]})
    return {"ok": True, "families": out, "on": not data.get("off"), "busy": waiting(), "least": TRIALS}


def report():
    """Everything there is to judge his training by, in one file for whoever works on the methods."""
    return {"made": time.strftime("%Y-%m-%d %H:%M"), "time_spent": study_log.summary(), "runs": study_log.runs()[-2000:], "exam": exam._read(), "experts": experts._read(), "methods": dict((f, dict(_read().get(f) or {}, open=None)) for f, _ in FAMILIES),
            "original_method": original(), "jobs": lora_trainer.history(), "settings": dict((k, v) for k, v in os.environ.items() if k.startswith(("AGENT_TRAIN_", "AGENT_LORA_")))}
