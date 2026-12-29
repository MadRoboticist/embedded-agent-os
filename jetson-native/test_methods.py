#!/usr/bin/env python3
"""Comparing training methods (methods.py) with the real run_training() and a made-up trainer, for which some ways are better."""
import json
import os
import random
import shutil
import sys
import tempfile
import time

W = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"], os.environ["HOME"], os.environ["T"] = W, W, W
os.environ["AGENT_TRAINING_QUEUE_PATH"] = os.path.join(W, "queue.json")
import exam
import lora_trainer
import methods
import study_log
import training_sets
import weight_index

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


BIN = os.path.join(W, "trainer")
with open(BIN, "w") as f:
    f.write("""#!%s
import hashlib, json, os, sys
a = sys.argv
if "--help" in a:
    print("--lora-layers --shuffle --state --eval-only"); sys.exit(1)
get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
n = json.load(open(get("--samples")))["samples"]
log = open(os.environ["T"] + "/runs", "a")
if "--eval-only" in a:
    how = json.loads(open(get("--init"), "rb").read()[4:].decode())
    best = json.load(open(os.environ["T"] + "/best"))
    out = []
    for s in n:
        noise = int(hashlib.md5((s["q"] + str(how)).encode()).hexdigest()[:4], 16) / 65535.0
        out.append(1.0 + 0.4 * abs(how["lr"] - best) / best + 0.05 * noise)
    log.write(json.dumps({"eval": [s["q"] for s in n], "lr": how["lr"]}) + "\\n")
    print(json.dumps({"losses": out})); sys.exit(0)
how = {"lr": float(get("--lr")), "accum": int(get("--accum")), "steps": int(get("--steps")), "init": get("--init", ""), "learn": [s["q"] for s in n]}
log.write(json.dumps(how) + "\\n")
open(get("--out"), "wb").write(b"GGUF" + json.dumps({"lr": how["lr"]}).encode())
print(json.dumps({"loss_start": 2.0, "loss_end": 9.0 if how["lr"] > 0.004 else 1.0, "steps": how["steps"]}))
""" % sys.executable)
os.chmod(BIN, 0o755)


def best(lr):
    with open(W + "/best", "w") as f:
        json.dump(lr, f)


def runs():
    try:
        with open(W + "/runs") as f:
            out = [json.loads(x) for x in f]
        os.remove(W + "/runs")
        return out
    except (OSError, IOError):
        return []


lora_trainer.trainer_binary = lambda: BIN
lora_trainer.base_model_path = lambda: "/model"
lora_trainer.rebuild_if_changed = lambda job: None
lora_trainer.MEASURE_AT_ONCE = 1000         # each measuring is one run here
lora_trainer.build_samples = lambda i, pairs, **k: [{"q": p["prompt"]} for p in pairs]
lora_trainer.training_data_info = lambda s: {}
lora_trainer.ensure_lora_loaded = lambda d: {"ok": True}
lora_trainer._loaded_paths = lambda: []
weight_index.ensure_index()
training_sets.install()
random.seed(4)

m = methods.original()
check("the original way is what training does today", abs(m["lr"] - 0.0012) < 1e-9 and m["accum"] == 4 and methods.adopted("general") is None, m)
res = lora_trainer.run_training("general", pairs=[{"prompt": "q%d" % i, "reply": "a"} for i in range(12)])
r = runs()[0]
check("nothing adopted: training is as always", res["ok"] and abs(r["lr"] - 0.0012) < 1e-9 and r["accum"] == 4 and r["steps"] == 6, r)
mine = open(lora_trainer.current_lora("general"), "rb").read()

# ---- one trial
best(0.0024)
job = {"job_id": "x", "state": "running"}
text = methods._trial(job, "words")
r = runs()
trained, measured = [x for x in r if "learn" in x], [x for x in r if "eval" in x]
check("three ways, each trained and measured", len(trained) == len(measured) == 3 and "No decision yet" in text, text)
check("all from nothing", all(not t["init"] for t in trained))
check("nobody has seen the lessons that count", not set(measured[0]["eval"]) & set(q for t in trained for q in t["learn"]) and all(x["eval"] == measured[0]["eval"] for x in measured))
check("bigger and smaller corrections, same lessons", [round(t["lr"] / 0.0012, 2) for t in trained] == [1, 2, 0.5] and trained[0]["learn"] == trained[1]["learn"])
check("the same computing", len(set(t["steps"] * t["accum"] for t in trained)) == 1)
check("his own training is untouched", open(lora_trainer.current_lora("general"), "rb").read() == mine and not lora_trainer.current_lora("router"))
s = study_log.summary()["rows"]
check("the time is listed as comparing", [x for x in s if x[0] == "trials"] and not [x for x in s if x[0] == "choosing"], s)
check("nothing in use yet", methods.adopted("router") is None)

# ---- interrupted
real, left = lora_trainer.measure, [1]


def measure(*a, **k):
    left[0] -= 1
    return real(*a, **k) if left[0] >= 0 else None


lora_trainer.measure = measure
try:
    methods._trial(job, "words")
    check("stops when told", False)
except exam.Stopped:
    check("stops when told", True)
lora_trainer.measure = real
before = runs()
methods._trial(job, "words")
after = [x for x in runs() if "learn" in x]
check("goes on with the ways that are missing, same lessons", len(after) == 2 and after[0]["learn"] == before[0]["learn"], len(after))

# ---- a decision
text = methods._trial(job, "words")
r = methods.results()["families"][0]
check("after three trials the better one is taken over", "taken over" in text and abs(r["method"]["lr"] - 0.0024) < 1e-9 and r["history"][0]["trials"] == 3, (text, r))
check("pictures are not touched", methods.adopted("vision_scene") is None and methods.adopted("driving") is None)
runs()
lora_trainer.run_training("general", pairs=[{"prompt": "q%d" % i, "reply": "a"} for i in range(12)])
r = runs()[0]
check("his real training uses it, and goes on from what he knows", abs(r["lr"] - 0.0024) < 1e-9 and r["init"] and r["steps"] == 6, r)
lora_trainer.run_training("general", pairs=[{"prompt": "q", "reply": "a"}], hparams={"lr": 1e-4})
check("numbers that were asked for win", runs()[0]["lr"] < 0.0011)
n = 0
while methods._due("words") and n < 30:
    n, text = n + 1, methods._trial(job, "words")
r = methods.results()["families"][0]
check("then nothing is better, and he rests", abs(r["method"]["lr"] - 0.0024) < 1e-9 and r["resting"] > time.time() and "None of the changes" in text and len(r["history"]) == 1, (n, text, [(c["name"], c["n"], c["is"]) for c in r["changes"]]))
check("a training that goes astray counts as worse", [c for c in r["changes"] if c["name"] == "Corrections twice as big"][0]["is"] == "no")
check("a month later he tries again", methods._due("words", time.time() + methods.REST_S + 9) and not methods.results()["families"][0]["resting"])

# ---- the exam has a veto
data = methods._read()
got = lambda k: dict(("q%d" % i, int(i < k)) for i in range(20))
data["words"]["history"][-1]["exam"] = {"choosing": {"at": 1, "version": 1, "stamp": "a", "got": got(16)}}
methods._write(data)
exam._write({"parts": {"choosing": {"version": 1, "runs": [{"at": time.time() + 5, "version": 1, "stamp": "b", "got": got(14)}]}}})
check("a little worse in the exam: may be chance", methods.veto() == "" and methods.adopted("router"))
exam._write({"parts": {"choosing": {"version": 1, "runs": [{"at": time.time() + 5, "version": 1, "stamp": "b", "got": got(5)}]}}})
said = methods.veto()
r = methods.results()["families"][0]
check("clearly worse: undone, and not tried again", "undone" in said and abs(r["method"]["lr"] - 0.0012) < 1e-9 and r["history"][0]["undone"] and r["changes"][0]["vetoed"] and all(o[1] != 2.0 or o[0] != "lr" for o in methods._open(methods._read()["words"], methods.current("words"))), said)

# ---- judging
row = lambda a, b, n=8: [[a, b]] * n
check("two good trials are not enough", methods.judge([row(1, .5)] * 2)["is"] == "")
check("one very good trial does not carry two poor ones", methods.judge([row(1, .3), row(1, 1.01), row(1, 1.02)])["is"] == "")
check("clearly worse is dropped early", methods.judge([row(1, 1.5)] * 2)["is"] == "no")
check("never decided is dropped", methods.judge([row(1, .99), row(1, 1.0)] * 3)["is"] == "no")
check("steps for a real training", methods.steps_for({"accum": 4, "passes": 2, "lr": 1}, 6, 4, 12) == 6 and methods.steps_for({"accum": 2, "passes": 2, "lr": 1}, 6, 4, 12) == 12 and methods.steps_for({"accum": 4, "passes": 4, "lr": 1}, 6, 4, 12) == 12)

# ---- as a job, and the page
runs()
check("pictures: too few lessons", methods._new_trial("pictures", {}) is None)
j = methods.start(idle=False)
check("asked for: not one of his own", j and not lora_trainer.self_started(j) and methods.start(idle=False) is None and not methods.act({"do": "back", "family": "words"})["ok"])
lora_trainer.wait_for_job(j["job_id"], 60)
h = lora_trainer.history()[0]
check("it ends in the results as a test", h["outcome"] == "tested" and "Compared" in h["text"], h)
check("once a day", methods.start() is None)
j = methods.start(now=time.time() + methods.EVERY_S + 60)
check("tomorrow by itself", j and lora_trainer.self_started(j))
lora_trainer.wait_for_job(j["job_id"], 60)
methods.act({"do": "off"})
check("not if it is switched off", methods.start(now=time.time() + 9 * methods.EVERY_S) is None and not methods.results()["on"])
check("only what it knows", not methods.act({"do": "x"})["ok"] and not methods.act({"do": "back", "family": "x"})["ok"])
rep = json.loads(json.dumps(methods.report()))
check("everything in one file", rep["runs"] and rep["methods"]["words"]["history"] and any((x.get("method") or {}).get("lr") for x in rep["runs"]))
check("back to the original", methods.act({"do": "back", "family": "words"})["ok"] and methods.adopted("router") is None)
shutil.rmtree(W, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
