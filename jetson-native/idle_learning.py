"""What he learns by himself while no one uses him. It costs no tokens.

He guesses what an object in front of his camera is, searches the web for that name and learns from
pictures whose own title or caption says it. The guess only picks the subject: the picture he guessed
from is never saved or trained on. If the guess was wrong, he still learns something true about
another object. Some of the pictures are held out. New training is kept only if he then names and
recognizes more of them than before, counted here without any big model. What he already gets right is
not trained on.
"""
import json
import os
import re
import time

import agent_router
import camera_set
import lora_trainer
import trt_detector
import web_trainer
import weight_index
import zoom_crop

INDEX, SOURCE = "vision_scene", "idle_camera"
AGAIN_S = 7 * 24 * 3600.0       # before he studies the same thing again
PICTURES, LEAST, HELD_OUT = 10, 4, 2
SURE_ALREADY = 0.8
OLD_TESTS = 12                  # held-out pictures of earlier subjects, so he doesn't forget them
SURE = 0.6                      # the detector's own confidence, from which it counts as recognized
FILE = os.path.join(weight_index.INDEX_ROOT, "idle_learning.json")

GUESS = ("List 1 to 3 concrete physical objects you can see in this camera image. "
         "Reply with only a comma-separated list of short object names, nothing else.")
NAME_IT = "What object is this?"
# Not worth a search, or not an object
VAGUE = set("""room wall background image person people man woman boy girl face hand none nothing object thing floor ceiling scene photo
picture camera view area space item stuff something unknown unclear indoor interior light shadow corner side front back left right table
surface blurry blur desk counter furniture sure unsure tell cannot can't hard small large big main visible seen no not yes a an the and or
some various several there is are it in on of with this that one two three black white red green blue yellow brown gray grey""".split())


def names(text):
    """The object names in his answer, cleaned up. Empty if he isn't sure."""
    text = (text or "").strip().lower()
    if ":" in text[:40]:
        text = text.split(":", 1)[1]
    out = []
    for part in re.split(r"[,;\n.]|\band\b", text):
        t = re.sub(r"\s+", " ", re.sub(r"[^a-z' -]+", " ", part)).strip(" -'")
        t = re.sub(r"^(?:a|an|the|some|one|two|three)\s+", "", t)
        words = t.split()
        if 3 <= len(t) <= 40 and len(words) <= 3 and words[-1] not in VAGUE and words[-1].rstrip("s") not in VAGUE and t not in out:
            out.append(t)
    return out[:3]


def _read():
    try:
        with open(FILE, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _write(**new):
    data = dict(_read(), **new)
    with open(FILE + ".tmp", "w", encoding="utf-8") as f:
        json.dump(data, f)
    os.replace(FILE + ".tmp", FILE)


def last():
    """{"subject", "text", "when"} of the last round, or {}."""
    return _read().get("last") or {}


def _look(jpeg):
    """Ask the local model alone, without any training, what is in the picture."""
    if not agent_router.LLM_LOCK.acquire(False):
        return ""
    try:
        return agent_router.llama_chat(
            [{"role": "system", "content": "You name objects visible in images. Answer briefly."},
             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": agent_router._image_data_uri(jpeg)}}, {"type": "text", "text": GUESS}]}],
            lora=weight_index.lora_request_for(None)[0], max_tokens=24, temperature=0.2, timeout=90)
    finally:
        agent_router.LLM_LOCK.release()


def _box(d):
    """x, y, width and height of a detection in percent, or None."""
    try:
        x, y, w, h = [float(v) for v in d["box"]]
        return x, y, w, h
    except (KeyError, TypeError, ValueError):
        return None


def guess(jpeg, elsewhere=None, stop=lambda: False):
    """Something he thinks he sees and hasn't studied lately, or None.

    What the detector doesn't recognize comes first: that is where he has most to learn. When the view has
    nothing new, elsewhere() gives a picture from one of his drives. Things the detector is sure of come last.
    """
    done, now = _read().get("studied") or {}, time.time()
    try:
        boxes = trt_detector.detect_jpeg(jpeg).get("detections") or [] if trt_detector.available() else []
    except Exception:
        boxes = []
    boxes = sorted(boxes, key=lambda d: -float(d.get("conf") or 0))
    sure = [n for d in boxes if float(d.get("conf") or 0) >= SURE for n in names(str(d.get("label") or ""))]
    same = set(n.rstrip("s") for n in sure)
    fresh = lambda found: next((n for n in found if now - float(done.get(n) or 0) >= AGAIN_S), None)
    new = lambda found: fresh([n for n in found if n.rstrip("s") not in same])

    def views():
        for d in [d for d in boxes if float(d.get("conf") or 0) < SURE and _box(d)][:2]:
            yield zoom_crop.crop_jpeg_region(jpeg, *_box(d))[0]
        yield jpeg
        yield zoom_crop.crop_jpeg_region(jpeg, 25, 25, 50, 50)[0]
        yield elsewhere() if elsewhere else None
    for view in views():
        if stop():
            return None
        found = new(names(_look(view))) if view else None
        if found:
            return found
    return fresh(sure)


def start(subject):
    return lora_trainer.submit_job(INDEX, "web_learn", lambda job: _work(job, subject), source=SOURCE)[0]


def _work(job, subject):
    lora_trainer.update_job(job, topic=subject)
    try:
        text = _round(job, subject)
        lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), message=text)
    except camera_set.Stopped:
        lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now(), message="Idle learning stopped.")
        return
    except Exception as e:
        text = "%s" % e
        lora_trainer.update_job(job, state="failed", finished=lora_trainer._now(), error=text, message="Idle learning: %s" % text)
    _write(last={"subject": subject, "text": text, "when": time.time()})


def _find(subject):
    """Captioned pictures of the subject. Titles that name it come first."""
    found, error = {}, ""
    for query in ('intitle:"%s" filetype:bitmap' % subject, subject):
        got = web_trainer.fetch_images(query, count=PICTURES, slug="idle-" + subject)
        error = got.get("error") or error
        for p in got.get("images") or []:
            if web_trainer._names_topic("%s %s" % (p.get("title") or "", p.get("caption") or ""), subject):
                found[p["path"]] = p
        if len(found) >= LEAST + HELD_OUT:
            break
    return list(found.values())[:PICTURES], error


def _lessons(subject, picture, n):
    other = web_trainer._pick_distractor("%s %s %s" % (subject, picture.get("title") or "", picture.get("caption") or ""), n)
    a = web_trainer.with_article
    return [(NAME_IT, "This is %s." % a(subject)),
            ("Is there %s in this image?" % a(subject), "Yes, there is %s." % a(subject)),
            ("Is there %s in this image?" % a(other), "No, there is no %s." % other)]


def right(question, answer, subject):
    """Whether his answer agrees with the caption."""
    answer = (answer or "").strip().lower()
    if question == NAME_IT:
        return web_trainer._names_topic(answer, subject)
    said = re.match(r"(yes|no)\b", answer)
    return bool(said) and said.group(1) == ("yes" if web_trainer._names_topic(question, subject) else "no")


def _judged(tests):
    """The tests for judge.py: naming the thing, among everything the tests are about, and yes or no."""
    a, names = web_trainer.with_article, sorted(set(t["subject"] for t in tests if t["q"] == NAME_IT))
    out = []
    for t in tests:
        got = {"block": t["path"], "prompt": t["q"], "image_path": t["path"]}
        if t["q"] == NAME_IT:
            other = [web_trainer._pick_distractor(" ".join(names), n) for n in range(3)]
            got.update(group="names", right=t["subject"], choices=dict((n, "This is %s." % a(n)) for n in set(names + other)))
        else:
            yes = web_trainer._names_topic(t["q"], t["subject"])
            got.update(group="yes or no", right="yes" if yes else "no", choices={"yes": "Yes, there is", "no": "No, there is"})
        out.append(got)
    return [t for t in lora_trainer.embed_pictures(out) if t.get("image_emb")]


def _round(job, subject):
    say = camera_set.SET._say
    say(job, "Looking for pictures labeled \"%s\"..." % subject)
    pictures, error = _find(subject)
    if not pictures and error:
        raise RuntimeError(error)
    _write(studied=dict(_read().get("studied") or {}, **{subject: time.time()}))
    import exam
    pictures = [p for p in pictures if not exam.holds(p["path"])]       # he must not learn what he is examined on
    held = [p for p in pictures if p["path"].endswith(".jpg")][:HELD_OUT]
    learn = [p for p in pictures if p not in held]
    if len(held) < HELD_OUT or len(learn) < LEAST:
        raise RuntimeError("Found too few pictures labeled \"%s\", so nothing was trained." % subject)
    old = [t for t in _read().get("tests") or [] if os.path.isfile(t["path"]) and t["subject"] != subject]
    new = [{"path": p["path"], "q": q, "subject": subject} for n, p in enumerate(held) for q, _ in _lessons(subject, p, n)]
    tests = new + old[-OLD_TESTS:]
    had = lora_trainer.current_lora(INDEX)
    import judge
    lora_trainer.rebuild_if_changed(job)
    say(job, "Testing what he knows before the training...")
    judged = _judged(tests)
    plan = judge.plan(INDEX, judged)
    before = judge.odds(plan, had, job)
    if before is None:
        raise camera_set.Stopped()
    now = judge.grade(judged, before)
    if now is None:
        raise RuntimeError("The test pictures of \"%s\" could not be used, so nothing was trained." % subject)
    if now["right"] == now["of"] and now["sure"] >= SURE_ALREADY:            # nothing to gain, and an hour of training to lose
        _write(tests=(old + [t for t in new if t["q"] == NAME_IT])[-40:])
        return "%s: he answered all %d test questions right already, and was sure of it, so he goes on with something else." % (subject, now["of"])

    known = set((r.get("image_path"), r.get("prompt")) for r in weight_index.load_examples(INDEX))
    pairs = []
    for n, p in enumerate(learn):
        for q, a in _lessons(subject, p, n):
            pairs.append({"prompt": q, "reply": a, "image_path": p["path"], "topic": subject})
            if (p["path"], q) not in known:
                weight_index.record_example(INDEX, {"type": "web_learn_example", "source": "web_caption", "topic": subject, "prompt": q, "ideal_reply": a,
                                                    "image_path": p["path"], "caption": p.get("caption")})
    say(job, "Training on %d pictures labeled \"%s\"..." % (len(learn), subject))
    import experts
    verdict = {}

    def check(adapter):                 # before the new weights are used, so nothing has to be undone
        say(job, "Testing what he learned...")
        after = judge.odds(plan, adapter, job)
        v = judge.compare(judged, before, after) if after is not None else None
        if v is None:
            return "stopped" if after is None else judge.Broken("the new weights give no usable answers")
        verdict.update(v)
        return judge.refuse(v)

    res = lora_trainer.run_training(INDEX, pairs=pairs, job=job, reason="web_learn idle", check=check)
    if lora_trainer.stop_requested(job) or res.get("canceled") or res.get("paused"):
        raise camera_set.Stopped()
    if not res.get("ok") and not res.get("rejected"):
        raise RuntimeError(res.get("error") or "training failed")
    _write(tests=(old + [t for t in new if t["q"] == NAME_IT])[-40:])
    job["outcome"] = "trained" if res.get("ok") else "unclear" if res.get("undecided") else "rejected"
    return "%s: %s%s" % (subject, "The new training is in use." if res.get("ok") else "The new training was not kept, because %s." % str(res.get("error")).replace("new LoRA rejected: ", ""),
                         (" " + judge.words(verdict) if verdict else "") + experts.said_learning(res))


def undo_untested():
    """Go back to the training before the last round if that round's test never finished. Also run at start-up."""
    testing = _read().get("testing")
    if not testing:
        return
    now = lora_trainer.current_lora(INDEX)
    if now and os.path.getmtime(now) != testing.get("had"):
        camera_set.CameraSet._undo(testing.get("had") is not None)
    _write(testing=None)
