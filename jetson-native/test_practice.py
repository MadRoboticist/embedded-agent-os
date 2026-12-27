#!/usr/bin/env python3
"""Practising what he was taught, and using every kind of feedback. Run: python3 jetson-native/test_practice.py"""
import os
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="practice-")
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_SKIP_LLAMA_RESTART="1")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import lora_trainer as lt
import practice
import weight_index

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


weight_index.ensure_index()
rec = weight_index.record_example
pairs = lambda: [(p["prompt"], p["reply"]) for p in lt.training_pairs("general", limit=1000)]

# ---- what counts as a lesson
rec("general", {"type": "good", "prompt": "a", "response": "1"})
rec("general", {"type": "bad", "prompt": "a", "response": "1"})
check("Good and then Bad is Bad", pairs() == [])
rec("general", {"type": "good", "prompt": "a", "response": "1"})
check("and Good again is Good, once", pairs() == [("a", "1")], pairs())
rec("general", {"type": "teacher_correction", "prompt": "b", "bad_reply": "x", "response": "x", "corrected_reply": "2", "correction": "2"})
check("a fixed answer is a lesson", ("b", "2") in pairs())
rec("general", {"type": "bad", "prompt": "b", "response": "2"})
check("not if the fix was bad as well", ("b", "2") not in pairs(), pairs())
rec("general", {"type": "correction", "prompt": "b", "response": "2", "correction": "3"})
check("your own right answer is", ("b", "3") in pairs())
rec("general", {"type": "good", "prompt": "c", "response": "same", "message_id": "m1"})
rec("general", {"type": "bad", "prompt": "c", "response": "same", "message_id": "m2"})
check("the same words in another message are judged on their own", ("c", "same") in pairs())
rec("general", {"type": "bad", "prompt": "d", "response": "wrong"})
bad = [(b["prompt"], b["response"]) for b in practice.bad_answers()]
check("a bad answer without a right one is listed, others are not", ("d", "wrong") in bad and ("b", "2") not in bad and ("a", "1") not in bad, bad)

# ---- rounds. A stand-in for the trainer: knowledge is a loss for each lesson
know, installed, rounds, harm = {}, ["old"], [], [0.0]


def measure(index, ps, adapter, job=None):
    return [None if p["prompt"] == "too long" else know.get(p["prompt"], 3.0) + (harm[0] if adapter == "new" and p["prompt"] not in rounds[-1] else 0) -
            (1.0 if adapter == "new" and p["prompt"] in rounds[-1] else 0) for p in ps]


def run_training(index, pairs=None, job=None, reason="", check=None, **kw):
    rounds.append([p["prompt"] for p in pairs])
    why = check("new")
    if why:
        return {"ok": False, "rejected": True, "error": "new LoRA rejected: " + why}
    for p in pairs:
        know[p["prompt"]] = know.get(p["prompt"], 3.0) - 1.0
    return {"ok": True, "index": index}


lt.measure, lt.run_training, lt.trainer_binary = measure, run_training, lambda: "/bin/true"
lt.embed_pictures, lt.rebuild_if_changed, lt.current_lora = lambda ps, job=None: ps, lambda job=None: None, lambda i: "cur"
for i in range(20):
    rec("general", {"type": "good", "prompt": "q%d" % i, "response": "r"})
rec("general", {"type": "good", "prompt": "too long", "response": "r"})
for i in range(30):
    rec("general", {"type": "web_learn_example", "prompt": "w%d" % i, "ideal_reply": "r"})
know["q19"] = 0.1
job = lt.new_job("general", "auto_incremental")
res = practice.run("general", job)
check("a round trains on a few, what people taught first", res["ok"] and len(rounds) == 1 and len(rounds[0]) <= practice.BATCH + practice.REPLAY and
      all(q[0] != "w" for q in rounds[0][:practice.BATCH]), rounds)
check("not on what he knows, nor on what is too long", "q19" not in rounds[0][:8] and "too long" not in rounds[0], rounds)
check("and says what came of it", "3.00 -> 2.00" in res["text"] and "still to learn" in res["text"], res["text"])
first = set(rounds[0][:8])
practice.run("general", job)
check("the next round takes others: a lesson rests", not first & set(rounds[1][:8]), rounds)
harm[0] = 1.0
n = dict(know)
practice._CACHE.clear()
res = practice.run("general", job)
check("a round that made him worse at others is thrown away", res["kept"] is False and know == n and "worse at other lessons" in res["text"], res)
harm[0] = 0.0
practice.REST_S = 0
for _ in range(200):
    if not practice.due("general"):
        break
    practice.run("general", job)
s = [r for r in practice.status()["indexes"] if r["index"] == "general"][0]
check("he goes on until everything is known or was practised enough", s["left"] == 0 and s["known"] > 18, s)
most = {}
for k, v in practice._state()["general"].items():
    most[k.split("\n")[0][0] == "w"] = max(most.get(k.split("\n")[0][0] == "w", 0), v["n"])
check("never without end", max(most.values()) <= 2 * practice.ROUNDS + 1 and most[True] <= 2 * practice.WEB_ROUNDS + 1 and len(rounds) < 60, (most, len(rounds)))
state = practice._state()["general"]
one = {"prompt": "q1", "reply": "r", "kind": "good"}
state[practice.key(one)] = {"n": practice.ROUNDS, "loss": 0.8, "stuck": False}
check("a lesson that still gets better may go on", practice.finished("general", one) == "")
state[practice.key(one)]["stuck"] = True
check("one that does not is left alone", practice.finished("general", one) == "stopped")
check("then there is nothing to start", practice.start() is None)
practice._STATE[0] = None
check("remembered after a restart", practice.due("general") == [] and practice._state()["general"])
rec("general", {"type": "good", "prompt": "brand new", "response": "r"})
check("a new lesson starts it again", [p["prompt"] for p in practice.due("general")] == ["brand new"])

# ---- Fix model: the answer is on the disk first, and is used again
asked, gate = [], threading.Event()


def ask_api(provider, system, text, jpeg, *a, **kw):
    asked.append(provider)
    return '{"diagnosis": "d", "training_examples": [{"prompt": "code?", "ideal_reply": "7"}, {"prompt": "the code?", "ideal_reply": "7"}], "lora": {"steps": 9}}'


def busy(job):
    gate.wait(20)


agent_router._call_fix_provider = ask_api
agent_router.resolve_call_model = lambda *a, **k: "m"
agent_router.execute = lambda *a, **k: ("7", {}, [])
seen = []
lt.run_training = lambda index, pairs=None, hparams=None, job=None, reason="", check=None: seen.append((reason, hparams, len(pairs))) or {"ok": True, "index": index}
lt.submit_job("general", "drive_learn", busy)
while not lt.scheduler_snapshot()[0]:
    time.sleep(0.02)
r = agent_router.start_fix_model_job("grok", "code?", "no idea", index_id="general")
end = time.time() + 5
while not (agent_router.saved_fix("code?", "no idea", "general") or {}).get("lora") and time.time() < end:
    time.sleep(0.02)
saved = agent_router.saved_fix("code?", "no idea", "general")
check("the answer is saved while another training still runs", saved and len(saved["pairs"]) == 2 and saved["lora"] == {"steps": 9} and not seen, saved)
done = lt.new_job("general", "fix_model")
lt._rebuild_fix({"index": "general", "provider": "grok", "prompt": "code?", "bad_reply": "no idea", "kind": "fix_model"})(done)
check("after a restart he trains on it and asks nobody", len(asked) == 1 and done["state"] == "done" and len(seen) == 1, (done, asked))
gate.set()
lt.wait_for_job(r["job_id"], timeout=20)
r = agent_router.start_fix_model_job("grok", "code?", "no idea", index_id="general")
lt.wait_for_job(r["job_id"], timeout=20)
check("pressed again: the same answer, nothing sent", len(asked) == 1 and r["reused"] and len(seen) == 3, (asked, r, seen))
with practice._LOCK:
    practice._note("general", saved["pairs"], 2 * practice.ROUNDS)
r = agent_router.start_fix_model_job("grok", "code?", "no idea", index_id="general")
lt.wait_for_job(r["job_id"], timeout=20)
check("practised enough and still wrong: then a new answer is asked for", len(asked) == 2 and not r["reused"], asked)
r = agent_router.start_fix_model_job("claude", "code?", "no idea", index_id="general")
lt.wait_for_job(r["job_id"], timeout=20)
check("another API may be asked for its own answer", asked[-1] == "claude" and not r["reused"], asked)
fixes = []
agent_router._call_fix_provider = lambda *a, **k: fixes.append(1) or "It is 8."
one = agent_router.supervised_fix("output", "grok", "how much?", "9", index_id="general")
two = agent_router.supervised_fix("output", "grok", "how much?", "9", index_id="general")
check("Fix output is not paid for twice either", len(fixes) == 1 and two["reused"] and one["reply"] == two["reply"], (fixes, two))
rec("general", {"type": "bad", "prompt": "how much?", "response": one["reply"]})
agent_router.supervised_fix("output", "grok", "how much?", "9", index_id="general")
check("unless you rated that answer Bad", len(fixes) == 2)
print("RESULT %d passed, %d failed" % (sum(results), len(results) - sum(results)))
sys.stdout.flush()
os._exit(0 if all(results) else 1)
