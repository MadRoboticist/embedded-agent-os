"""A training set from Twisty's own camera.

He keeps pictures that differ from each other, when asked and while no one uses him. A big model (the one chosen in the page) describes
them, checks each description against the picture again, and he trains on what passed. Every fifth picture is never trained on: it is a test. Before and after
the training he answers questions about the test pictures, the big model scores the answers without
knowing which is which, and the best of plain model, old training and new training is kept.
"""
import json
import os
import random
import threading
import time

import agent_router
import lora_trainer
import motion_priority
import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "camera_set")
INDEX, KIND, SOURCE = "vision_scene", "camera_set", "camera_set"
GOAL, LEAST = 30, 10            # pictures per round, and the fewest worth training on
AUTO_EVERY_S = 24 * 3600.0      # by himself at most once a day
EVERY_S, FOR_S, STEADY_S = 2.0, 900.0, 0.3
DIFFERENT = 14.0                # mean difference of 32x32 gray thumbnails, 0..255
TESTS = 6
ASK = ["What do you see?", "Describe the scene.", "What is in front of you?", "What do you see right now?", "Tell me what the camera shows."]
_LOCK = threading.RLock()

LABEL_SYSTEM = (
    "You write training examples for a very small vision model on a robot. Look at the picture from the robot's camera. "
    "Reply with ONLY a JSON object: {\"usable\": true, \"scene\": \"one or two short sentences naming the main things and where they are\", "
    "\"questions\": [{\"q\": \"...\", \"a\": \"one short sentence\"}, {\"q\": \"...\", \"a\": \"...\"}]}. "
    "Give two different questions a person in the room might ask about this picture: what something is, its color, how many, where it is, or "
    "whether something is there (with \"No\" as the right answer now and then). Use everyday words and say only what is clearly visible. "
    "Set usable to false if the picture is too dark or blurred to tell.")
CHECK_SYSTEM = (
    "You check labels before a robot learns from them. Look at the picture and judge each numbered statement. A statement passes only if everything in it is "
    "clearly true in this picture. If any part is wrong, guessed or can't be seen, it fails. Reply with ONLY a JSON object like {\"pass\": [true, false, true]}, "
    "one entry for each statement in order.")
SCORE_SYSTEM = (
    "You score answers about a picture. For each question there are answers by several models, named by letter. Score each answer 0 to 10 for being "
    "true to the picture and answering the question: 0 is made up, 10 is right. Reply with ONLY a JSON object like "
    "{\"scores\": [{\"A\": 3, \"B\": 7}, {\"A\": 0, \"B\": 5}]}, one entry for each question in order.")


class Stopped(Exception):
    pass


def _thumb(jpeg):
    try:
        import cv2
        import numpy as np
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_GRAYSCALE)
        return cv2.resize(img, (32, 32), interpolation=cv2.INTER_AREA).astype("float32")
    except Exception:
        return None


class CameraSet(object):
    def __init__(self, grab):
        self.grab = grab                # returns the newest JPEG, or None
        self.collecting = False
        self._gen = 0
        self._job = None
        self._thumbs = {}
        self._auto_last = float(self._auto().get("last") or 0)

    # ---------------------------------------------------------- pictures

    def items(self):
        """[(id, label or None)], oldest first."""
        try:
            names = sorted(n[:-4] for n in os.listdir(DIR) if n.endswith(".jpg"))
        except OSError:
            return []
        out = []
        for i in names:
            try:
                with open(os.path.join(DIR, i + ".json"), encoding="utf-8") as f:
                    out.append((i, json.load(f)))
            except (OSError, ValueError):
                out.append((i, None))
        return out

    def _picture(self, i):
        with open(os.path.join(DIR, i + ".jpg"), "rb") as f:
            return f.read()

    def _save(self, i, label):
        path = os.path.join(DIR, i + ".json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(label, f)
        os.replace(path + ".tmp", path)

    def new(self):
        return [i for i, label in self.items() if label is None]

    def collect(self, on):
        with _LOCK:
            self._gen += 1
            self.collecting = bool(on)
            if on:
                threading.Thread(target=self._collect, args=(self._gen,), daemon=True).start()
        return {"ok": True}

    def offer(self):
        """Keep the picture he sees now if it is sharp enough, light enough and new to him. Returns what happened."""
        if self.collecting or self.busy():
            return "busy"
        with _LOCK:
            new = self.new()
            if len(new) >= GOAL:
                auto = self._auto()
                if auto.get("on") and time.time() - float(auto.get("last") or 0) > AUTO_EVERY_S:
                    self.set_auto(True, last=time.time())
                    return "started" if self.train()["ok"] else "full"
                return "full"
            jpeg = self._steady()
            if jpeg is None:
                return "no_frame"
            small = _thumb(jpeg)
            if small is None:
                return "no_frame"
            for i, _ in self.items()[-2 * GOAL:]:
                if i not in self._thumbs:
                    self._thumbs[i] = _thumb(self._picture(i))
                if self._thumbs[i] is not None and abs(small - self._thumbs[i]).mean() <= DIFFERENT:
                    return "seen"
            self._keep(jpeg)
            return "saved"

    @staticmethod
    def _auto():
        try:
            with open(os.path.join(DIR, "auto"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return {}

    def set_auto(self, on, last=None):
        """Whether he labels and trains by himself when he has enough pictures. Off until a person turns it on."""
        os.makedirs(DIR, exist_ok=True)
        with open(os.path.join(DIR, "auto"), "w", encoding="utf-8") as f:
            json.dump({"on": bool(on), "last": last if last is not None else self._auto_last}, f)
        self._auto_last = last if last is not None else self._auto_last
        return {"ok": True}

    def _steady(self):
        """The newest picture, or None while the view is moving or dark."""
        a = self.grab()
        time.sleep(STEADY_S)
        b = self.grab()
        ta, tb = (_thumb(a) if a else None), (_thumb(b) if b else None)
        return b if ta is not None and tb is not None and abs(ta - tb).mean() < 4 and tb.mean() > 25 else None

    @staticmethod
    def _keep(jpeg):
        os.makedirs(DIR, exist_ok=True)
        path = os.path.join(DIR, "%d" % (time.time() * 1000))
        with open(path + ".tmp", "wb") as f:
            f.write(jpeg)
        os.replace(path + ".tmp", path + ".jpg")

    def _collect(self, gen):
        end = time.time() + FOR_S
        try:
            seen = [t for t in (_thumb(self._picture(i)) for i in self.new()) if t is not None]
            while self._gen == gen and time.time() < end and len(self.new()) < GOAL:
                jpeg = self._steady()
                small = _thumb(jpeg) if jpeg else None
                if small is not None and all(abs(small - t).mean() > DIFFERENT for t in seen):
                    self._keep(jpeg)
                    seen.append(small)
                time.sleep(EVERY_S)
        except OSError as e:
            print("[camera set] %s" % e)
        with _LOCK:
            if self._gen == gen:
                self.collecting = False

    def discard(self):
        """Delete the pictures no one has labelled yet."""
        for i in self.new():
            os.remove(os.path.join(DIR, i + ".jpg"))
        return {"ok": True}

    # ---------------------------------------------------------- status

    def busy(self):
        job = self._job
        return bool(job and job.get("state") in ("queued", "running"))

    def status(self):
        labels = [label for _, label in self.items()]
        done = [l for l in labels if l]
        provider = agent_router.get_active_selection()[0]
        try:
            with open(os.path.join(DIR, "result"), encoding="utf-8") as f:
                result = json.load(f)
        except (OSError, ValueError):
            result = None
        job = self._job or {}
        return {"ok": True, "collecting": self.collecting, "new": len(labels) - len(done), "goal": GOAL, "least": LEAST,
                "train": len([l for l in done if not l.get("test")]), "test": len([l for l in done if l.get("test")]),
                "busy": self.busy(), "message": job.get("message") if self.busy() else job.get("error"),
                "provider": agent_router.PROVIDERS[provider].get("label", provider), "ready": bool(agent_router.provider_ready(provider)),
                "installed": bool(lora_trainer.trainer_binary() and lora_trainer.img_embed_binary() and lora_trainer.mmproj_path()), "result": result,
                "auto": bool(self._auto().get("on"))}

    # ---------------------------------------------------------- training

    def train(self):
        s = self.status()
        if s["busy"]:
            return {"ok": False, "error": "He is already working on it."}
        if not s["installed"]:
            return {"ok": False, "error": "The trainer or its picture encoder isn't installed. Run the trainer setup under Settings, Advanced."}
        if not s["ready"]:
            return {"ok": False, "error": "There is no API key for %s. Add one in Settings." % s["provider"]}
        # A round that was interrupted can go on with the pictures it had labelled.
        waiting = [1 for _, l in self.items() if l and not l.get("used") and not l.get("test")]
        if s["new"] + len(waiting) < LEAST:
            return {"ok": False, "error": "Take at least %d new pictures first." % LEAST}
        self.collect(False)
        self._job = lora_trainer.submit_job(INDEX, KIND, self._work, source=SOURCE)[0]
        return {"ok": True}

    def _say(self, job, text):
        if motion_priority.held():
            lora_trainer.wait_for_motion(job)
        if lora_trainer.stop_requested(job):
            raise Stopped()
        lora_trainer.update_job(job, message=text)

    def _work(self, job):
        try:
            result = self._round(job)
            lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), result=result, message=result["text"])
        except Stopped:
            lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now(), message="Stopped. Labelled pictures are kept.")
        except Exception as e:
            lora_trainer.update_job(job, state="error", finished=lora_trainer._now(), error=str(e), message="Camera training set: %s" % e)

    def _big_model(self, system, text, jpeg):
        provider, model = agent_router.get_active_selection()
        model = agent_router.resolve_call_model(provider, with_image=True)
        raw = agent_router._call_fix_provider(provider, system, text, jpeg, 1500, model, json_mode=True)
        return agent_router._extract_json_object(raw) or {}

    def _label(self, job):
        new = self.new()
        for n, i in enumerate(new):
            self._say(job, "Labelling picture %d of %d..." % (n + 1, len(new)))
            got = self._big_model(LABEL_SYSTEM, "Label this picture.", self._picture(i))
            scene = str(got.get("scene") or "").strip()
            if not scene:
                os.remove(os.path.join(DIR, i + ".jpg"))       # nothing to learn from it
                continue
            qa = [{"q": str(p["q"]).strip()[:200], "a": str(p["a"]).strip()[:300]} for p in got.get("questions") or []
                  if isinstance(p, dict) and p.get("q") and p.get("a")][:2]
            self._say(job, "Checking the labels of picture %d of %d..." % (n + 1, len(new)))
            claims = [scene] + ["Question: %s Answer: %s" % (p["q"], p["a"]) for p in qa]
            ok = self._big_model(CHECK_SYSTEM, "\n".join("%d. %s" % (k + 1, c) for k, c in enumerate(claims)), self._picture(i)).get("pass")
            if not isinstance(ok, list) or len(ok) != len(claims) or ok[0] is not True:
                os.remove(os.path.join(DIR, i + ".jpg"))
                continue
            qa = [p for p, good in zip(qa, ok[1:]) if good is True]
            count = len([1 for _, l in self.items() if l])
            self._save(i, {"scene": scene[:400], "questions": qa, "test": count % 5 == 2})

    def _answer(self, jpeg, question, adapter):
        request = weight_index.lora_request_for(INDEX if adapter else None)[0]
        system = (weight_index.get_index(INDEX) or {}).get("system_prompt") or ""
        with agent_router.LLM_LOCK:
            return agent_router.llama_chat([
                {"role": "system", "content": system},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": agent_router._image_data_uri(jpeg)}}, {"type": "text", "text": question}]},
            ], lora=request, max_tokens=90, temperature=0.0)

    def _try(self, job, tests, name, adapter, answers):
        for n, (i, label) in enumerate(tests):
            self._say(job, "Testing %s, picture %d of %d..." % (name, n + 1, len(tests)))
            for q in self._questions(label):
                answers.setdefault((i, q), {})[name] = self._answer(self._picture(i), q, adapter)

    @staticmethod
    def _questions(label):
        return [ASK[0]] + [p["q"] for p in label["questions"][:1]]

    def _score(self, job, tests, names, answers):
        """{name: mean score 0..10}. The scorer sees letters in a random order, not names."""
        total, count = dict((n, 0.0) for n in names), 0
        for n, (i, label) in enumerate(tests):
            self._say(job, "Scoring the answers, picture %d of %d..." % (n + 1, len(tests)))
            keys, text = [], []
            for q in self._questions(label):
                order = list(names)
                random.shuffle(order)
                keys.append(order)
                text.append("Question: %s\n%s" % (q, "\n".join("%s: %s" % ("ABC"[k], answers[(i, q)][name] or "(no answer)") for k, name in enumerate(order))))
            got = self._big_model(SCORE_SYSTEM, "\n\n".join(text), self._picture(i)).get("scores")
            try:
                row = [dict((name, min(10.0, max(0.0, float(s["ABC"[k]])))) for k, name in enumerate(order)) for order, s in zip(keys, got)]
            except (TypeError, KeyError, ValueError):
                continue
            if len(row) == len(keys):
                for r in row:
                    count += 1
                    for name in names:
                        total[name] += r[name]
        if count < 4:
            raise RuntimeError("the test answers could not be scored, so nothing was changed")
        return dict((n, round(total[n] / count, 1)) for n in names)

    def _round(self, job):
        self._label(job)
        items = [(i, l) for i, l in self.items() if l]
        tests = [(i, l) for i, l in items if l.get("test")][-TESTS:]
        fresh = [(i, l) for i, l in items if not l.get("test") and not l.get("used")]
        if len(fresh) < LEAST // 2 or len(tests) < 2:
            raise RuntimeError("too few of the pictures were clear enough. Take some more.")

        answers, names = {}, ["plain"]
        self._try(job, tests, "plain", False, answers)
        if lora_trainer.current_lora(INDEX):
            names.append("before")
            self._try(job, tests, "before", True, answers)
            first = self._score(job, tests, names, answers)
            if first["plain"] > first["before"]:
                lora_trainer.set_aside_lora(INDEX)          # what he had learned made him worse, so don't build on it
                names.remove("before")

        pairs = []
        for n, (i, label) in enumerate(fresh):
            path = os.path.join(DIR, i + ".jpg")
            for q, a in [(ASK[n % len(ASK)], label["scene"])] + [(p["q"], p["a"]) for p in label["questions"]]:
                pairs.append({"prompt": q, "reply": a, "image_path": path})
                if not label.get("recorded"):
                    weight_index.record_example(INDEX, {"type": "fix_model_example", "source": SOURCE, "prompt": q, "ideal_reply": a, "image_path": path})
            label["recorded"] = True
            self._save(i, label)
        random.shuffle(pairs)
        self._say(job, "Training on %d pictures..." % len(fresh))
        res = lora_trainer.run_training(INDEX, pairs=pairs, job=job, reason="camera set")
        if not res.get("ok"):
            if lora_trainer.stop_requested(job) or res.get("canceled"):
                raise Stopped()
            raise RuntimeError(res.get("error") or "training failed")

        try:
            names.append("new")
            self._try(job, tests, "new", True, answers)
            scores = self._score(job, tests, names, answers)
        except Exception:
            self._undo("before" in names)           # not tested, so not kept
            raise
        best = max(scores.values())
        kept = next(n for n in ("before", "plain", "new") if scores.get(n) == best)
        if kept != "new":
            self._undo("before" in names)
            if kept == "plain":
                lora_trainer.set_aside_lora(INDEX)
        for i, label in fresh:
            label["used"] = True
            self._save(i, label)
        old = max(v for n, v in scores.items() if n != "new")
        text = "Test pictures: %.1f out of 10 before, %.1f after. %s" % (
            old, scores["new"], "The new training is in use." if kept == "new" else "That is no better, so the new training was not kept.")
        result = {"scores": scores, "kept": kept, "text": text, "pictures": len(fresh), "tests": len(tests), "when": time.time()}
        with open(os.path.join(DIR, "result"), "w", encoding="utf-8") as f:
            json.dump(result, f)
        return result

    @staticmethod
    def _undo(had_before):
        if had_before:
            lora_trainer.rollback_lora(INDEX)
        else:
            lora_trainer.set_aside_lora(INDEX)


SET = None


def start(grab):
    global SET
    SET = CameraSet(grab)
    return SET
