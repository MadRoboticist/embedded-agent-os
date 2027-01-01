#!/usr/bin/env python3
"""Time spent learning (study_log.py) and the exam (exam.py). The model is made up: it knows what it is told to know."""
import json
import os
import shutil
import sys
import tempfile
import time

W = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"], os.environ["HOME"] = W, W
os.environ["AGENT_TRAINING_QUEUE_PATH"] = os.path.join(W, "queue.json")
import agent_router
import drive_recorder
import exam
import idle_learning
import lora_trainer
import study_log
import training_sets
import weight_index

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail)


weight_index.ensure_index()
training_sets.install()
os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)

# ---- the time
with open(lora_trainer._history_path(), "w") as f:
    json.dump([{"kind": "web_learn", "index": "vision_scene", "topic": "chair", "outcome": "trained", "at": time.time() - 90000, "seconds": 3600, "steps": 9},
               {"kind": "fix_model", "index": "general", "prompt": "hi", "outcome": "failed", "at": 5, "seconds": 50, "steps": None}], f)
rows = study_log.summary()["rows"]
check("what the results still know is the start", rows == [["seeing", "Things, from web pictures", "chair", 3600.0, 3600.0]] and study_log.summary()["about"], rows)
a = study_log.ran("vision_scene", [{"prompt": idle_learning.NAME_IT, "reply": "This is a cup.", "topic": "cup"}] * 3 + [{"prompt": "What do you see?", "reply": "A desk.", "source": "camera_set"}], 400)
study_log.kept(a)
study_log.ran("driving", [{"prompt": "x " + drive_recorder.GETS_THERE, "reply": "turn left, speed 5"}, {"prompt": drive_recorder.WHAT, "reply": "Stuck on the rug"}], 100)
got = dict(((r[0], r[1], r[2]), r[3:]) for r in study_log.summary(7)["rows"])
check("shared out over the lessons", got[("seeing", "Things, from web pictures", "cup")] == [300.0, 300.0] and got[("seeing", "His own pictures", "What do you see?")] == [100.0, 100.0], got)
check("drives: moves and what is happening, and not kept", got[("driving", "Which way to move", "turn left")] == [50.0, 0.0] and got[("driving", "What is happening", "Stuck on the rug")] == [50.0, 0.0], got)
study_log.taken_back("vision_scene")
check("taken back after its test", dict(((r[0], r[1], r[2]), r[4]) for r in study_log.summary()["rows"])[("seeing", "Things, from web pictures", "cup")] == 0)
check("how many trainings were kept", study_log.summary()["fates"].get("seeing") and sum(f[0] + f[1] for f in study_log.summary()["fates"].values()) == study_log.summary()["runs"] and study_log.summary()["fates"]["seeing"][2] == 1, study_log.summary()["fates"])
check("the time adds up", abs(sum(r[3] for r in study_log.summary()["rows"]) - 4100) < 1)
check("only the days asked for", abs(sum(r[3] for r in study_log.summary(1)["rows"]) - 500) < 1)
with open(study_log.path(), "a") as f:
    f.write('{"id": "x", "seco')
check("half a line from a power cut", len(study_log.runs()) == 3)
study_log._append({})
study_log.ran("general", [{"prompt": "q", "reply": "a"}], 10)
check("and what comes after it", len(study_log.runs()) == 4)
check("each skill has its category", [study_log.category(i) for i in ("router", "driving", "about_twisty", "vision_overlay", "general")] == ["choosing", "driving", "himself", "seeing", "talking"])
subjects = [study_log.place("router", p)[0] for p in lora_trainer.training_pairs("router", limit=500)]
check("the router by where it sends", len(set(subjects)) >= 5 and all(s.startswith("For ") for s in subjects), sorted(set(subjects)))

# ---- the exam
with open(exam.QUESTIONS) as f:
    wrote = json.load(f)
for part in ("choosing", "himself", "talking"):
    check("%s: no question is one that he trains on" % part, len(exam._written(part)) == len(wrote[part]), len(wrote[part]) - len(exam._written(part)))
right = {"Which name do you go by?": "I am Twisty.", "How many arms are on you?": "I have two arms."}
knows, asked = {"on": set(), "off": set()}, []


def model(messages, lora=None, **k):
    q = messages[-1]["content"]
    q = q if isinstance(q, str) else q[-1]["text"]
    who = "on" if lora == "trained" else "off"
    asked.append((who, q))
    for part in ("choosing", "himself", "talking"):
        for w, a in wrote[part]:
            if w == q and q in knows[who]:
                return json.dumps({"index": a, "use_vision": False}) if part == "choosing" else right.get(q, "?")
    return "I do not know."


agent_router.llama_chat = model
weight_index.lora_request_for = lambda i, *a, **k: ("trained" if i and stamps.get(i) else "plain", True)
stamps = {}
exam._stamp = lambda i: stamps.get(i, "")
job = {"job_id": "x", "state": "running"}
knows["off"] = {"Which name do you go by?"}
decide = agent_router.decide
rules = set(w for w, _ in wrote["choosing"][:6])         # what the word rules get right in here
agent_router.router_proven = lambda: bool(stamps.get("router"))
agent_router.decide = lambda q, d, previous=None: d if d.get("method") == "model" else {"index": dict(wrote["choosing"])[q] if q in rules else "?"}
text = exam.run(job)
r = dict((p["id"], p) for p in exam.results()["parts"])
check("where he starts from", r["choosing"]["right"] == 6 and r["himself"]["right"] == 1 and not r["choosing"]["trained"] and all(w == "off" for w, _ in asked), text)
check("no pictures or drives yet: it says so", "8 different" in r["seeing"]["why"] and "drive in four" in r["driving"]["why"], r["driving"]["why"])
n = len(asked)
check("nothing trained: nothing asked", "nothing was trained" in exam.run(job, soon=True) and len(asked) == n and not exam.due("choosing", soon=True))
stamps["router"] = "a 1"
check("trained, but tested today", not exam.due("choosing") and exam.due("choosing", soon=True) and exam.due("choosing", now=time.time() + exam.EVERY_S + 9))
knows["on"] = set(w for w, _ in wrote["choosing"][:20])
stop = [5]
real = lora_trainer.stop_requested


def stopping(j=None):
    stop[0] -= 1
    return stop[0] < 0


lora_trainer.stop_requested = stopping
try:
    exam.run(job, soon=True)
    check("he can be interrupted", False)
except exam.Stopped:
    check("he can be interrupted", len(asked) == n + 5, len(asked) - n)
lora_trainer.stop_requested = real
exam.run(job, soon=True)
check("and goes on where he was, only with what changed", len(asked) == n + len(wrote["choosing"]) and all(w == "on" for w, _ in asked[n:]), len(asked) - n)
c = dict((p["id"], p) for p in exam.results()["parts"])["choosing"]
check("14 more right is better", c["right"] == 20 and c["plain"] == 6 and c["vs_plain"]["is"] == "better" and c["vs_first"]["is"] == "better" and len(c["runs"]) == 2, c["vs_plain"])
check("wrong ones are shown with his answer", [q["said"] for q in c["questions"] if not q["right"]] == ["I do not know. (answered by ?)"] * (len(wrote["choosing"]) - 20))
stamps["about_twisty"], knows["on"] = "b 1", {"Which name do you go by?", "How many arms are on you?"}
exam.run(job, soon=True)
h = dict((p["id"], p) for p in exam.results()["parts"])["himself"]
check("one more right may be chance", h["right"] == 2 and h["vs_plain"]["is"] == "unclear", h["vs_plain"])
check("the statistics", exam.chance(5, 0) == 0.0625 and abs(exam.chance(6, 0) - 0.03125) < 1e-9 and exam.chance(0, 0) == 1 and exam.chance(3, 3) == 1.0 and abs(exam.spread(8, 10)[0] - 0.49) < 0.01)
weight_index.record_example("about_twisty", {"type": "correction", "prompt": "How many arms are on you?", "response": "One.", "correction": "Two."})
stamps["about_twisty"] = "b 2"
exam.run(job, soon=True)
h = dict((p["id"], p) for p in exam.results()["parts"])["himself"]
check("a question that he was taught leaves the exam", h["n"] == len(wrote["himself"]) - 1 and len(h["runs"]) == 3 and h["plain"] == 1 and h["right"] == 1, h["n"])

# an update changes the questions
wrote["himself"] = wrote["himself"][1:] + [["How much do you weigh now?", "pounds"]]
exam.QUESTIONS = os.path.join(W, "asks.json")
with open(exam.QUESTIONS, "w") as f:
    json.dump(wrote, f)
n = len(asked)
exam.run(job, soon=True)
h = dict((p["id"], p) for p in exam.results()["parts"])["himself"]
check("other questions after an update: a new exam, and only the new one is asked without his training", h["n"] == len(wrote["himself"]) - 1 and len(h["runs"]) == 1
      and [q for w, q in asked[n:] if w == "off"] == ["How much do you weigh now?"], (h["n"], len(h["runs"]), asked[n:]))
n = len(asked)
exam.run(job, soon=True)
check("once", len(asked) == n)

# pictures
P = os.path.join(W, "pics")
os.makedirs(P)
tests = []
for i in range(9):
    f = os.path.join(P, "%d.jpg" % i)
    with open(f, "wb") as o:
        o.write(b"picture %d" % i)
    tests.append({"path": f, "q": idle_learning.NAME_IT, "subject": "cup" if i % 2 else "chair"})
weight_index.record_example("vision_scene", {"type": "web_learn_example", "source": "web_caption", "topic": "chair", "prompt": "Is there a chair in this image?", "ideal_reply": "Yes.", "image_path": tests[0]["path"], "caption": "a chair"})
idle_learning._write(tests=tests)
exam.run(job, soon=True)
state = exam._read()["parts"]["seeing"]
check("held-out pictures, without the one he learned from", len(state["items"]) == 24 and tests[0]["path"] not in [i["path"] for i in state["items"]])
check("he won't learn from them", exam.holds(tests[1]["path"]) and not exam.holds(tests[0]["path"]))
os.remove(tests[3]["path"])
stamps["vision_scene"] = "c 1"
exam.run(job, soon=True)
s = dict((p["id"], p) for p in exam.results()["parts"])["seeing"]
check("a deleted picture leaves the exam, the rest is still compared", s["n"] == 21 and len(s["runs"]) == 2, (s["n"], len(s["runs"])))


class Rec(object):
    def _split(self, sessions):
        return [], [([os.path.join(P, "%d.jpg" % (i % 3)), os.path.join(P, "%d.jpg" % i)], "turn left, speed 5" if i % 2 else "drive forward, speed 5", "to there") for i in range(9) if i != 3]


drive_recorder.RECORDER = Rec()
drive_recorder.ask = lambda jpegs, adapter=True, prompt="": "drive forward, speed 3"
exam.run(job, soon=True)
d = dict((p["id"], p) for p in exam.results()["parts"])["driving"]
check("driving: the move counts, not the speed", d["right"] == 5 == d["always"] and d["n"] == 8, (d["right"], d["always"], d["n"]))

# as a job
j = exam.start(idle=False)
check("asked for: not one of his own", j and not lora_trainer.self_started(j) and exam.start(idle=False) is None)
lora_trainer.wait_for_job(j["job_id"], 20)
check("it ends in the results", lora_trainer.history()[0]["outcome"] == "tested", lora_trainer.history()[0])
check("not twice a day by itself", exam.start() is None)
stamps["general"] = "d 1"
j = exam.start(now=time.time() + exam.EVERY_S + 60)
check("tomorrow, if he has trained", j and lora_trainer.self_started(j))
lora_trainer.wait_for_job(j["job_id"], 20)
shutil.rmtree(W, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
