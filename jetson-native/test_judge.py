#!/usr/bin/env python3
"""judge.py: better, worse or can't tell; and that the real trainer's odds are right. Needs g++ for the last part."""
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile

T = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = os.environ["HOME"] = T
import judge
import lora_trainer

HERE = os.path.dirname(os.path.abspath(__file__))
good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else str(detail)[:600])


M = ["drive forward", "turn left", "turn right", "wait"]
tests = lambda rights, block=1: [{"group": "moves", "right": r, "choices": dict((m, m) for m in M), "block": i // block, "prompt": "?"} for i, r in enumerate(rights)]
said = lambda r, p: dict((m, p if m == r else (1.0 - p) / 3) for m in M)

# ---- the user's example: choosing and being right 6 of 10 is worth more than one answer that happens to be right 6 of 10
R = ["drive forward"] * 6 + ["turn left", "turn left", "turn right", "wait"]
same = [said("drive forward", 0.97)] * 10
picks = [said(r if i not in (0, 1, 2, 6) else M[(M.index(r) + 1) % 4], 0.7) for i, r in enumerate(R)]
a, b = judge.grade(tests(R), same), judge.grade(tests(R), picks)
check("the same answer every time is worth nothing", a["right"] == b["right"] == 6 and a["score"] < 0 < b["score"], (a, b))
check("whatever the answer is and however often it is right", all(judge.grade(tests(R), [dict(zip(M, p))] * 10)["score"] <= 1e-9 for p in ([.25] * 4, [.7, .1, .1, .1], [.4, .3, .2, .1], [.1, .1, .1, .7])))
v = judge.compare(tests(R * 2), same * 2, picks * 2)
check("so choosing is better", v["is"] == "better" and v["new"]["answers"] > 1, v)
check("one kind of right answer shows nothing", judge.grade(tests(["wait"] * 9), [said("wait", .9)] * 9) is None)

# ---- chance
rnd = random.Random(3)
RR = [M[i % 4] for i in range(24)]
noisy = lambda up=0.0: [said(r, min(.95, max(.03, rnd.gauss(.35 + up, .15)))) for r in RR]
got = [judge.compare(tests(RR), noisy(), noisy())["is"] for _ in range(200)]
check("no difference: seldom called one", got.count("better") <= 20 and got.count("worse") <= 20, (got.count("better"), got.count("worse")))
got = [judge.compare(tests(RR), noisy(), noisy(0.15))["is"] for _ in range(100)]
check("a real one is mostly found, and never the other way round", got.count("better") >= 80 and not got.count("worse"), got.count("better"))
old, new = [said(r, .4) for r in RR], [said(r, .5) for r in RR]
new[5] = said(RR[5], 1e-9)
v = judge.compare(tests(RR), old, new)
check("one wild miss does not decide", v["is"] != "worse" and v["new"]["score"] > v["old"]["score"], v)
v = judge.compare(tests(RR, 12), old, [said(r, .6) for r in RR])
check("two stretches of driving are two pieces of evidence, not 24", v["is"] == "unclear" and v["chance"] >= .25, v)

# ---- what is done about it
u = lambda n, o, **k: dict({"is": "unclear", "old": {"score": o}, "new": {"score": n}}, **k)
check("can't tell: the better one is used, and it is no harm", judge.refuse(u(.3, .2)) == "" and isinstance(judge.refuse(u(.1, .2)), judge.Undecided))
check("worse is refused as harm", judge.refuse(dict(u(.1, .2), **{"is": "worse"})) and not isinstance(judge.refuse(dict(u(.1, .2), **{"is": "worse"})), judge.Undecided))
go = [said("drive forward", .9) if r == "wait" else said(r, .9) for r in RR]
check("driving on where he should stop is noticed", judge.danger(tests(RR), go) > .85 > .2 > judge.danger(tests(RR), old))
why = judge.refuse(dict(u(.5, .2, danger=(.2, .5)), **{"is": "better"}))
check("and refused even if the rest is better", "drive on more often" in why, why)

# ---- the real trainer
src = open(os.path.join(HERE, "test_trainer_stop.py")).read()
exec("import struct\n" + src[src.index("def write_model"):src.index("# Not named tx1-lora-train")])
BIN, MODEL = T + "/trainer", T + "/m.gguf"
subprocess.check_call(["g++", "-O2", "-ffast-math", "-std=c++11", "-fopenmp", "-pthread", "-o", BIN, HERE + "/lora/tx1_lora_train.cpp"])
write_model(MODEL)
lora_trainer.trainer_binary, lora_trainer.base_model_path = lambda: BIN, lambda: MODEL
lora_trainer.tokenize = lambda t, *a, **k: [sum(map(ord, w)) % 500 + 5 for w in re.findall(r"\w+|\s|[^\w\s]", t)]
C = {"drive forward": "drive forward at 50%", "drive backward": "drive backward at 50%", "turn left": "turn left at 50%", "turn right": "turn right at 50%", "wait": "wait for 1", "left up": "move left arm up at 1"}
ts = [{"group": "moves", "right": "wait", "choices": C, "block": i, "prompt": q} for i, q in enumerate(["what now", "and then"])]
p = judge.plan("general", ts)
check("one look for all answers to a question", len(p["samples"]) == 2 and lora_trainer.several_endings(), len(p["samples"]))
ran, real_look = [], lora_trainer._evaluate
lora_trainer._evaluate = lambda i, s, *a: (ran.append(len(s)), real_look(i, s, *a))[1]
o = judge.odds(p, None)
can, lora_trainer.several_endings = lora_trainer.several_endings, lambda: False
old_plan = judge.plan("general", ts)
one_by_one = judge.odds(old_plan, None)
lora_trainer.several_endings = can
check("an old trainer needs more looks and says the same", len(old_plan["samples"]) == 4 and all(abs(x[n] - y[n]) < 1e-4 for x, y in zip(o, one_by_one) for n in x), (o, one_by_one))
del ran[:]
check("what was asked before is not worked out again", judge.odds(p, None) == o and not ran, ran)
check("odds of every answer", all(abs(sum(x.values()) - 1) < 1e-6 and set(x) == set(C) for x in o), o)
# The same the long way: each answer on its own, up to the word that tells it apart
long_way = []
for name, words in (("drive forward", 2), ("drive backward", 2), ("turn left", 2), ("turn right", 2), ("wait", 1), ("left up", 1)):
    s = lora_trainer.build_samples("general", [{"prompt": "what now", "reply": C[name]}])[0]
    n = s["loss_from"]
    rows = [lora_trainer.build_samples("general", [{"prompt": "what now", "reply": C[x]}])[0]["tokens"][n:] for x in C if x != name]
    k = 1
    while any(r[:k] == s["tokens"][n:n + k] for r in rows):
        k += 1
    got = lora_trainer.evaluate("general", [dict(s, tokens=s["tokens"][:n + k])], None)
    long_way.append((name, -got["losses"][0] * k))
top = max(v for _, v in long_way)
total = sum(math.exp(v - top) for _, v in long_way)
check("the same as asking for each on its own", all(abs(o[0][n] - math.exp(v - top) / total) < 2e-3 for n, v in long_way), (o[0], long_way))
two = [{"group": "moves", "right": "wait", "choices": C if n % 2 else dict((k, C[k]) for k in ("wait", "turn left")), "block": n, "prompt": "now %d" % n} for n in range(10)]
# The same with a picture in front of the question
import random
import array
E = int(re.search(r"embd=(\d+)", subprocess.run([BIN, "--model", MODEL, "--samples", os.path.join(lora_trainer.TRAIN_DIR, "general_measure.json"), "--eval-only"], stdout=subprocess.PIPE, stderr=subprocess.PIPE).stderr.decode()).group(1))
random.seed(1)
with open(T + "/pic.emb", "wb") as f:
    array.array("f", [random.gauss(0, .1) for _ in range(5 * E)]).tofile(f)
plans = [judge.plan("general", two[:3])]
lora_trainer.several_endings = lambda: False
plans.append(judge.plan("general", two[:3]))
lora_trainer.several_endings = can
bare = judge.odds(plans[0], None)
for q in plans:
    for s in q["samples"]:
        s.update(image_emb=T + "/pic.emb", image_pos=1)
x, y = [judge.odds(q, None) for q in plans]
check("and with a picture", x != bare and all(abs(a[n] - b[n]) < 1e-4 for a, b in zip(x, y) for n in a), (x, y))
os.remove(os.path.join(lora_trainer.TRAIN_DIR, "measured.json"))
job = lora_trainer.new_job("general", "drive_learn")
check("the clock stands still while it waits in the queue", job["started_ts"] is None and lora_trainer.job_status(job["job_id"])["elapsed_s"] == 0)
job["message"] = "Testing..."
said_, up, lora_trainer.MEASURE_AT_ONCE = [], lora_trainer.update_job, 4
lora_trainer.update_job = lambda j, **k: (said_.append((k.get("message"), k.get("tested"), k.get("to_test"))), up(j, **k))[1]
del ran[:]
got = judge.odds(judge.plan("general", two), None, job)
check("he says how far he is", [x[1] for x in said_] == [0, 4, 8, None] and "4 of 10, about" in said_[1][0] and job["message"] == "Testing..." and ran == [4, 4, 2], (said_, ran))
os.remove(os.path.join(lora_trainer.TRAIN_DIR, "measured.json"))
stop, n_ = lora_trainer.stop_requested, []
lora_trainer.stop_requested = lambda j: j is job and len(ran) > 4
check("stopped in the middle", judge.odds(judge.plan("general", two), None, job) is None)
lora_trainer.stop_requested = stop
del ran[:]
again = judge.odds(judge.plan("general", two), None, job)
check("it goes on where it was", again == got and sum(ran) < 10, ran)
lora_trainer.update_job = up
real, lora_trainer.evaluate = lora_trainer.evaluate, lambda *a: {"losses": [1.0] * 2}
try:
    judge.odds(p, None)
    check("an old trainer is noticed", False)
except RuntimeError as e:
    check("an old trainer is noticed", "too old" in str(e))
lora_trainer.evaluate = lambda *a: None
check("stopped", judge.odds(p, None) is None)
shutil.rmtree(T, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
