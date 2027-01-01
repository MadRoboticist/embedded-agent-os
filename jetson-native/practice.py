#!/usr/bin/env python3
"""Practising what he was taught: every saved lesson is trained on again in idle time until he knows it.

A lesson is a question with an answer that a person or an API gave: rated Good, corrected, fixed, labelled in the
review list, answered or found on the web (lora_trainer.training_pairs). All of them stay on the disk, so
nothing has to be asked for twice.

A round, for one index:
  1. measure how well he knows some lessons that are due, and some others of the same index (the loss)
  2. those he knows are done. Train on up to BATCH of the rest, with a few others mixed in
  3. measure again. If he got worse at the others, which this round did not train on, the new weights are
     thrown away: that is what learning by heart, or forgetting, looks like

A lesson ends when he knows it, or after ROUNDS rounds if the last one did not help it any more (twice as many
at most), and rests for a few hours between two. If another round
makes him forget it, step 1 of a later round notices and it is due again, within the same limits.
How far each lesson is: practice.json. Test: test_practice.py"""
import glob
import json
import os
import threading
import time

import lora_trainer
import motion_priority
import weight_index

PATH = os.path.join(weight_index.INDEX_ROOT, "practice.json")
ROUNDS, WEB_ROUNDS = 6, 2       # what people and APIs taught him, and what he read on the web
KNOWS = 0.35                    # mean loss of a word piece in the answer: 0 is by heart
REST_S = 4 * 3600.0
LOOK, BATCH, REPLAY, OTHERS = 12, 8, 4, 8
WORSE, SLACK = 1.10, 0.05       # the others may get this much worse
SKIP = ("router", "driving")    # these have a training of their own
_LOCK, _STATE, _CACHE = threading.RLock(), [None], {}


def _state():
    if _STATE[0] is None:
        try:
            with open(PATH) as f:
                _STATE[0] = json.load(f)
        except (OSError, IOError, ValueError):
            _STATE[0] = {}
        if not isinstance(_STATE[0], dict):
            _STATE[0] = {}
    return _STATE[0]


def _save():
    with open(PATH + ".tmp", "w") as f:
        json.dump(_STATE[0], f)
    os.replace(PATH + ".tmp", PATH)


def key(p):
    pic = p.get("image_path") or p.get("image_emb") or ""
    return "%s\n%s\n%s" % ((p.get("prompt") or "").strip(), (p.get("reply") or "").strip(), os.path.basename(pic).split(".")[0])


def _web(p):
    return p.get("kind") == "web_learn_example" or p.get("source") == "starter_set"


def lessons(index_id):
    path = weight_index._examples_path(weight_index._slug(index_id))
    try:
        st = os.stat(path)
        sig = (st.st_mtime, st.st_size)
    except OSError:
        return []
    if _CACHE.get(index_id, (None,))[0] != sig:
        import experts
        _CACHE[index_id] = (sig, experts.without_aside(index_id, lora_trainer.training_pairs(index_id, limit=100000)))
    return _CACHE[index_id][1]


def _of(index_id, p):
    return _state().get(index_id, {}).get(key(p), {})


def finished(index_id, p):
    """"known", "stopped" (enough rounds) or ""."""
    s = _of(index_id, p)
    if s.get("loss") is not None and s["loss"] <= KNOWS:
        return "known"
    most = WEB_ROUNDS if _web(p) else ROUNDS
    return "stopped" if s.get("n", 0) >= (most if s.get("stuck", True) else 2 * most) else ""


def due(index_id, now=None):
    """Lessons to practise, the best first: what a person or an API taught him, the least practised, the newest."""
    now = time.time() if now is None else now
    with _LOCK:
        got = [(_web(p), _of(index_id, p).get("n", 0), -i, p) for i, p in enumerate(lessons(index_id))
               if not finished(index_id, p) and not 0 <= now - _of(index_id, p).get("at", 0) < REST_S]
    return [g[3] for g in sorted(got, key=lambda g: g[:3])]


def _note(index_id, pairs, rounds=0, losses=None, now=None, learned=False):
    with _LOCK:
        mine = _state().setdefault(index_id, {})
        for i, p in enumerate(pairs):
            s = mine.setdefault(key(p), {"n": 0})
            if rounds:
                s["n"], s["at"] = s.get("n", 0) + rounds, time.time() if now is None else now
            if losses and losses[i] is not None:
                if learned:
                    s["stuck"] = losses[i] > 0.9 * s.get("loss", 0)
                s["loss"] = round(losses[i], 3)
        _save()


def trained(index_id, pairs):
    """run_training() put new weights in use that learned from these."""
    if index_id not in SKIP:
        _note(index_id, pairs, 1)


def forget(index_id):
    """He starts this one again: how well he knew each lesson says nothing any more."""
    with _LOCK:
        if _state().pop(index_id, None) is not None:
            _save()
        _WAIT.pop(index_id, None)


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def run(index_id, job, only=None):
    """One round. Returns what run_training() returns, with a text. only: this lesson, due or not, because a person asked for it."""
    todo = [only] if only else due(index_id)[:LOOK]
    if not todo:
        return {"ok": True, "index": index_id, "text": "Nothing is due for practice in %s." % index_id}
    mine = set(key(p) for p in todo)
    rest = [p for p in lessons(index_id) if key(p) not in mine]
    lora_trainer.dice(job).shuffle(rest)
    tests, replay = rest[:OTHERS], rest[OTHERS:OTHERS + REPLAY]
    lora_trainer.wait_for_motion(job)
    lora_trainer.rebuild_if_changed(job)
    ask = lora_trainer.embed_pictures(todo + tests, job)
    if lora_trainer.stop_requested(job):
        return lora_trainer._canceled_result(index_id)
    missing = set(key(p) for p in todo) - set(key(p) for p in ask)
    todo, tests = [p for p in ask if key(p) in mine], [p for p in ask if key(p) not in mine]
    if missing:                                     # their pictures can't be encoded now
        _note(index_id, [p for p in lessons(index_id) if key(p) in missing], 1)
    lora_trainer.update_job(job, message="Checking what he knows already...")
    before = lora_trainer.measure(index_id, todo + tests, lora_trainer.current_lora(index_id), job)
    if before is None:
        return lora_trainer._canceled_result(index_id)
    _note(index_id, todo + tests, 0, before)
    unfit = [p for p, v in zip(todo, before) if v is None]
    if unfit:                                       # too long for his memory: no use in trying again
        _note(index_id, unfit, 2 * ROUNDS)
    batch = [p for p, v in zip(todo, before) if v is not None and v > KNOWS][:BATCH]
    knew = len([v for v in before[:len(todo)] if v is not None and v <= KNOWS])
    if not batch:
        return {"ok": True, "index": index_id, "text": "Practice for %s: he knows the %d lessons that were due." % (index_id, knew)}
    was_test, was = _mean(before[len(todo):]), _mean([v for v in before[:len(todo)] if v is not None and v > KNOWS][:BATCH])
    after = []

    import experts
    import judge

    def check(adapter):
        lora_trainer.update_job(job, message="Checking what he learned, and that he forgot nothing...")
        got = lora_trainer.measure(index_id, batch + tests, adapter, job)
        if got is None:
            return "stopped"
        after[:] = got
        if None in got[:len(batch)]:
            return judge.Broken("the new weights give no usable answers")
        now, is_test = _mean(got[:len(batch)]), _mean(got[len(batch):])
        if was_test is not None and is_test is not None and is_test > was_test * WORSE + SLACK:
            return "he got worse at other lessons of %s (%.2f -> %.2f)" % (index_id, was_test, is_test)
        if now is None or now >= was:
            return "he did not get better at these lessons (%.2f -> %.2f)" % (was, now or 0)
        return ""

    res = lora_trainer.run_training(index_id, pairs=batch + replay, job=job, reason="practice", check=check)
    if res.get("rejected"):
        _note(index_id, batch, 2)                   # more of the same would not help much
        res.update(ok=True, kept=False, why=str(res.get("error")).replace("new LoRA rejected: ", ""), text="Practice for %s: not kept, because %s. His old weights stay." % (index_id, str(res.get("error")).replace("new LoRA rejected: ", "")))
    elif res.get("ok"):
        _note(index_id, batch, 1, after[:len(batch)], learned=True)
        _note(index_id, tests, 0, after[len(batch):])
        now = _mean(after[:len(batch)])
        res["text"] = "Practiced %d lessons of %s: loss %.2f -> %.2f, he knows %d of them now. %d still to learn." % (
            len(batch), index_id, was, now, len([v for v in after[:len(batch)] if v is not None and v <= KNOWS]), len([p for p in lessons(index_id) if not finished(index_id, p)])) + experts.said_learning(res)
    return res


def worker(index_id):
    def go(job):
        try:
            res = run(index_id, job)
        except RuntimeError as e:
            res = {"ok": False, "error": str(e)}
        if lora_trainer.stop_requested(job):
            return                                  # paused, canceled or shutting down: what he did not finish stays due
        if not res.get("ok"):
            _WAIT[index_id] = time.time() + REST_S  # not the same trouble over and over
        lora_trainer._finish_train_result(job, res, res.get("text") or "Practice done", "Practice failed")
    return go


_WAIT, _LAST = {}, {}


def start(now=None):
    """Queue a round for the index that needs it most. The job, or None if nothing is due."""
    now = time.time() if now is None else now
    if not lora_trainer.trainer_binary():
        return None
    import experts
    best = None
    for e in weight_index.list_indices():
        i = e.get("id")
        if not i or i in SKIP or _WAIT.get(i, 0) > now or experts.resting(i):
            continue
        todo = due(i, now)
        if todo:
            order = (_web(todo[0]), _LAST.get(i, 0), _of(i, todo[0]).get("n", 0))
            if best is None or order < best[0]:
                best = (order, i)
    if best is None:
        return None
    _LAST[best[1]] = now
    return lora_trainer.submit_job(best[1], "auto_incremental", worker(best[1]), source="practice")[0]


# ---- one lesson that a person wants him to train on, from the chat

def find(question, answer, index_id=None):
    """(index, lesson) of this question and answer, or (None, None)."""
    same = lambda a, b: " ".join((a or "").lower().split()) == " ".join((b or "").lower().split())
    for i in ([index_id] if index_id else []) + [e.get("id") for e in weight_index.list_indices() if e.get("id") != index_id]:
        if i and i not in SKIP:
            for p in reversed(lessons(i)):
                if same(p.get("prompt"), question) and same(p.get("reply"), answer):
                    return i, p
    return None, None


def train_lesson(conversation_id, message_id, now=False):
    """Queue the right answer of a chat message. now: before everything that waits. What runs is not stopped, except what he
    began by himself. The scheduler waits while he drives."""
    import conversation_store
    user, reply = conversation_store.turn_of(conversation_id, message_id)
    if not user or not reply:
        return {"ok": False, "error": "This message is gone."}
    if user.get("no_training"):
        return {"ok": False, "error": "This message is not used for training."}
    if not lora_trainer.trainer_binary():
        return {"ok": False, "error": "His trainer isn't installed. Run: bash jetson-native/setup_lora_trainer.sh"}
    question, answer = conversation_store._strip_prefix(user.get("content")), reply.get("corrected") or conversation_store.plain(reply.get("content"))
    active, waiting = lora_trainer.scheduler_snapshot()
    if active and active.get("message_id") == message_id:
        return {"ok": True, "job_id": active["job_id"]}
    job_id = next((j["job_id"] for j in waiting if j.get("message_id") == message_id), None)
    if job_id is None:
        index_id, p = find(question, answer, reply.get("index"))
        if p is None:
            camera = "camera" in ((weight_index.get_index(reply.get("index")) or {}).get("tools") or [])
            return {"ok": False, "error": "The picture of this answer is gone, so he can't learn from it." if camera else "He has no lesson of this answer. Rate it Good or type the right one first."}
        conversation_store.update_message(conversation_id, message_id, {"trained": None})
        job_id = lora_trainer.submit_job(index_id, "lesson", lesson_worker(index_id), source="chat", fields={
            "prompt": p["prompt"], "reply": p["reply"], "conversation_id": conversation_id, "message_id": message_id})[0]["job_id"]
    if now:
        first = next((j["job_id"] for j in lora_trainer.scheduler_snapshot()[1]), None)
        if first not in (None, job_id):
            lora_trainer.move_job(job_id, first)
    return {"ok": True, "job_id": job_id}


def lesson_worker(index_id):
    def tell(job, text, known=False):
        import conversation_store
        conversation_store.update_message(job.get("conversation_id"), job.get("message_id"), {"trained": {"text": text, "known": known, "at": time.time()}})

    def go(job):
        try:
            p = find(job.get("prompt"), job.get("reply"), index_id)[1]
            res = run(index_id, job, p) if p else {"ok": False, "error": "this lesson was taken back"}
        except Exception as e:
            res = {"ok": False, "error": str(e)}
        if lora_trainer.stop_requested(job):
            if job.get("cancel_requested"):
                tell(job, "The training was stopped. His old weights stay.")
            return                                  # else it is paused, or he restarts: it goes on later
        known = bool(p) and finished(index_id, p) == "known"
        if not res.get("ok"):
            text = "The training failed: %s. His old weights stay." % res.get("error")
        elif res.get("kept") is False:
            text = "Trained, but the new weights were not kept: %s. His old weights stay." % res["why"]
        elif not res.get("lora_path"):
            text = "He knows this already, so his weights were not changed."
        else:
            text = "Trained. The new weights were kept and are in use. " + ("He knows this answer now." if known else "He isn't sure of this answer yet, so he goes on practicing it when he is idle.")
        tell(job, text, known)
        lora_trainer._finish_train_result(job, res, text, "Training failed")
    return go


def waiting():
    """{message id: where its training is}, for the chat."""
    active, queue = lora_trainer.scheduler_snapshot()
    why = "Training is paused, until you tap Resume training on the Training tab." if lora_trainer.paused() else \
        "It goes on when he neither drives nor talks." if motion_priority.held() else "It goes on when you haven't used him for a while." if motion_priority.in_use() else ""
    out = {}
    if active and active.get("message_id"):
        step = ", step %s of %s" % (active.get("step"), active.get("steps")) if active.get("steps") else ""
        out[active["message_id"]] = "Stopped%s. %s" % (step, why) if why else "Training on this now%s." % step
    for n, j in enumerate(queue):
        if j.get("message_id"):
            before = n + bool(active)
            out[j["message_id"]] = ("Queued for training" + (", %d before it." % before if before else ".") + " " + why).strip()
    return out


def _unanswered(rows):
    """{(question, answer): the Bad rating} of those that nobody has told him the right answer to. rows: [(index, record)]"""
    out = {}
    for i, r in sorted(rows, key=lambda x: (str(x[1].get("time") or ""), x[1].get("type") != "bad")):        # the right answer may be saved with another index than the wrong one
        q, a = (r.get("prompt") or "").strip(), (r.get("response") or r.get("bad_reply") or "").strip()
        if r.get("type") == "bad" and q and a:
            out[(q, a)] = dict(r, index=i, prompt=q, response=a, time=str(r.get("time") or ""))
        elif r.get("type") in ("good", "correction", "teacher_correction"):
            out.pop((q, a), None)
        elif r.get("type") == "fix_model_example":
            out.pop(((r.get("failed_prompt") or "").strip(), (r.get("bad_reply") or "").strip()), None)
    return out


def _live():
    return [(e["id"], r) for e in weight_index.list_indices() for r in weight_index.load_examples(e["id"], excluded=True) if isinstance(r, dict)]


_OFF = {}           # {file of a deleted index: its ratings and right answers}. These files change only in delete_skipped().


def _deleted():
    out = []
    for path in glob.glob(os.path.join(weight_index.DATASETS_DIR, "*.jsonl.*.off")):
        i = os.path.basename(path).split(".jsonl.")[0]
        if i in weight_index.UNROUTED:
            continue
        if path not in _OFF:
            rows = []
            try:
                with open(path, encoding="utf-8", errors="replace") as f:
                    for line in f:
                        try:
                            r = json.loads(line)
                        except ValueError:
                            continue
                        if isinstance(r, dict) and r.get("type") in ("bad", "good", "correction", "teacher_correction", "fix_model_example"):
                            rows.append(r)
            except OSError:
                continue
            _OFF[path] = rows
        out += [(i, r) for r in _OFF[path]]
    return out


def _newest(found, limit):
    return sorted(found, key=lambda b: b["time"], reverse=True)[:limit]


def _short(b):
    return dict((k, b[k]) for k in ("index", "prompt", "response", "time"))


def bad_answers(limit=50, rows=None):
    """Rated Bad, and nobody has told him the right answer yet: [{index, prompt, response, time}], newest first."""
    rows = _live() if rows is None else rows
    return [_short(b) for b in _newest(_unanswered([x for x in rows if not x[1].get("excluded")]).values(), limit)]


def _off_the_list(rows=None):
    """{(question, answer): the rating} of the Bad answers that were skipped, or deleted with their topic, and still have no right answer."""
    rows = _live() if rows is None else rows
    here = _unanswered([x for x in rows if not x[1].get("excluded")])
    return dict((k, b) for k, b in _unanswered(rows + _deleted()).items() if k not in here)


def skipped(limit=50, rows=None):
    return [_short(b) for b in _newest(_off_the_list(rows).values(), limit)]


def _wipe_pictures(names):
    """Deletes these pictures and what was made of them, except those that another lesson still uses."""
    root = os.path.realpath(os.path.join(os.path.dirname(weight_index.DATASETS_DIR), "fix_images"))
    names = set(n for n in names if os.path.realpath(n).startswith(root + os.sep))
    for path in glob.glob(os.path.join(weight_index.DATASETS_DIR, "*.jsonl*")) if names else []:
        with open(path, encoding="utf-8", errors="replace") as f:
            for line in f:
                names = set(n for n in names if os.path.basename(n) not in line)
    for n in names:
        try:
            os.remove(n)
        except OSError:
            pass


def delete_skipped(prompt=None, response=None):
    """Deletes one skipped Bad answer for good, or all of them without a prompt: from the lessons, and from the files of deleted topics.
    One that is on the list, or that has its right answer, is not touched."""
    with weight_index._LOCK:
        keys = set(_off_the_list())
        if prompt is not None:
            keys &= {(prompt.strip(), (response or "").strip())}
        if not keys:
            return {"ok": False, "error": "It is gone already, or on the list again."}
        pictures = []

        def wiped(r):
            if not isinstance(r, dict) or r.get("type") in ("good", "correction", "teacher_correction") or \
                    (str(r.get("prompt") or "").strip(), str(r.get("response") or r.get("bad_reply") or "").strip()) not in keys:
                return False
            pictures.extend(str(r[k]) for k in ("image_path", "image_emb") if r.get(k))
            return True

        for e in weight_index.list_indices():
            if e["id"] in weight_index.UNROUTED:
                continue
            rows = weight_index.load_examples(e["id"], excluded=True)
            left = [r for r in rows if not (isinstance(r, dict) and r.get("excluded") and wiped(r))]
            if len(left) < len(rows):
                weight_index.rewrite_examples(e["id"], left)
        _deleted()
        for path in [p for p, rows in _OFF.items() if os.path.isfile(p)]:
            left, n = [], 0
            with open(path, encoding="utf-8", errors="surrogateescape") as f:
                for line in f:
                    try:
                        gone = wiped(json.loads(line))
                    except ValueError:
                        gone = False
                    n += gone
                    if not gone:
                        left.append(line)
            if n:
                with open(path + ".tmp", "w", encoding="utf-8", errors="surrogateescape") as f:
                    f.writelines(left)
                    f.flush()
                    os.fsync(f.fileno())
                os.replace(path + ".tmp", path)
                _OFF.pop(path)
        _wipe_pictures(pictures)
    return {"ok": True, "deleted": len(keys)}


def bring_back(prompt, response):
    """A skipped or deleted Bad answer goes on the list again, with the topic where its question belongs. What was set aside stays as it is."""
    import experts
    b = _off_the_list().get(((prompt or "").strip(), (response or "").strip()))
    if not b:
        return {"ok": False, "error": "That one is on the list already, or he has the right answer."}
    experts.move_lessons([dict((k, v) for k, v in b.items() if k not in ("excluded", "time"))])
    return {"ok": True}


def status():
    rows = []
    for e in weight_index.list_indices():
        i = e.get("id")
        if not i or i in SKIP:
            continue
        with _LOCK:
            ends = [finished(i, p) for p in lessons(i)]
        if ends:
            rows.append({"index": i, "lessons": len(ends), "known": ends.count("known"), "stopped": ends.count("stopped"), "left": ends.count("")})
    live = _live()
    return {"ok": True, "indexes": sorted(rows, key=lambda r: -r["left"]), "bad": bad_answers(rows=live), "skipped": skipped(rows=live), "skipped_n": len(_off_the_list(live))}
