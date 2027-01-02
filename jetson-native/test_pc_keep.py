#!/usr/bin/env python3
"""Weights from his owner's PCs follow the same rule as his own training: while a skill is still learning (in its hours, or never
better than guessing) a test does not throw them out. The PC's time counts toward the hours, refused weights are kept for a while,
and a refused run keeps its lessons. Also the coverage of a driving round and the balanced replay."""
import json
import random
import struct
import os
import subprocess
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="pc-keep-")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_CONFIG_DIR=os.path.join(TMP, "config"), AGENT_TRAIN_THREADS="1")
sys.path[:0] = [HERE]
import pc_train as C
import experts
import judge
import lora_trainer
import motion_priority
import study_log
import weight_index

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


def until(test, s=20):
    end = time.time() + s
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


weight_index.ensure_index()
src = open(os.path.join(HERE, "test_pause_training.py")).read()
exec(src[src.index("def write_model"):src.index("# Not named tx1-lora-train")])
BIN, MODEL = os.path.join(TMP, "trainer-under-test"), os.path.join(TMP, "m.gguf")
subprocess.check_call(["g++", "-O3", "-std=c++11", "-fopenmp", "-pthread", "-o", BIN, os.path.join(HERE, "lora", "tx1_lora_train.cpp")])
write_model(MODEL)
lora_trainer.trainer_binary, lora_trainer.base_model_path, lora_trainer.rebuild_if_changed = lambda: BIN, lambda: MODEL, lambda job=None: None
lora_trainer.tokenize = lambda text, base_url=None, timeout=30: [2 + b % 500 for b in text.encode("utf-8")][:400]
LOADED = []
lora_trainer.ensure_lora_loaded = lambda path, weights_changed=None: LOADED.append(path) or {"ok": True}
lora_trainer.restart_llama_server = lambda timeout=240: {"ok": True}
motion_priority.in_use = lambda *a, **k: False
C.POLL_S = 0.05

T = "general"
weight_index.update_index_config(T, system_prompt="Hi.")
for i in range(40):
    weight_index.log_example(T, {"type": "correction", "prompt": "What is %d plus 1?" % i, "correction": "It is %d." % (i + 1)})


class PC(object):
    def __init__(self, name):
        text = C.program("192.168.1.20:8888").decode("utf-8").replace("\r\n", "\n")
        self.s = json.loads(text[text.index("Save 'settings.json' @'") + 24:].split("\n'@")[0])
        self.name, self.n = name, 0

    def raw(self, ask, blob=b""):
        self.n += 1
        n = str(self.n)
        body = json.dumps(ask).encode() + b"\n" + blob
        out, signed = C.talk(self.s["pc"], n, C.sign(self.s["key"], "ask", n, body), len(body), lambda size: body)
        return json.loads(out.split(b"\n", 1)[0].decode()), out.split(b"\n", 1)[1]

    def hello(self):
        return self.raw({"do": "hello", "name": self.name, "gpu": "", "cores": 8})[0].get("job")

    def take(self):
        got = []
        until(lambda: got.append(self.hello()) or got[-1])
        return self.raw({"do": "job", "id": got[-1]})[0].get("job")

    def ready(self, job, blob, **res):
        return self.raw({"do": "result", "id": job["id"], "result": dict({"ok": True, "loss_start": 5.0, "loss_end": 1.0, "passes": 3, "seconds": 1800.0}, **res)}, blob)[0]


C.act({"do": "by_himself", "on": False})
pc = PC("RAZER")
pc.hello()
until(lambda: not C.state()["counting"])

SAY = {"new": 3.0}
is_new = lambda adapter: "pc_new_" in str(adapter)
lora_trainer.measure_exact = lambda i, pairs, adapter, job=None: ([SAY["new"] if is_new(adapter) else 1.0] * len(pairs), [0] * len(pairs))
over = lambda: C.state()["past"][0] if C.state()["past"] else {}
mine = lambda i=T: next((r for r in C.state()["runs"] if r["index"] == i), {})


def whole(blob, index=T, **res):
    del LOADED[:]
    C.act({"do": "train", "id": index})
    job = pc.take()
    pc.ready(job, blob, **res)
    until(lambda: not mine(index), 40)
    return job


def last_result():
    return next((h for h in lora_trainer.history_for_page() if str(h.get("text") or "").startswith("Weights from your PC")), {})


# ---- a skill that is still learning
check("general talk is still learning", experts.still_learning(T) and experts.in_its_hours(T))
hours0 = experts.hours(T)[0]
whole(b"GGUF" + b"w" * 5000)
check("PC run that is worse while in its hours: kept", over().get("state") == "kept" and "spoke against it" in over().get("said", "") and "of the 100 hours" in over().get("said", ""), over())
check("and the new weights are in use", LOADED and open(LOADED[0], "rb").read().endswith(b"w" * 100), LOADED)
check("the result says so, as after his own training", "but it is kept" in last_result().get("text", ""), last_result().get("text"))
check("the Results list shows it as trained", last_result().get("outcome") == "trained", last_result())
check("the PC's half hour counts toward the skill's hours", abs(experts.hours(T)[0] - hours0 - 0.5) < 0.01, (hours0, experts.hours(T)))
check("kept against its test, the hours to learn are not ended", experts.in_its_hours(T), experts.hours(T))

SAY["new"] = None
whole(b"GGUF" + b"n" * 5000)
check("no usable answers: never kept, even while learning", over().get("state") == "refused" and "no usable answers" in over().get("said", ""), over())
kept_files = C.refused_weights(T)
check("refused weights are kept for later", len(kept_files) == 1 and open(kept_files[0], "rb").read() == b"GGUF" + b"n" * 5000, kept_files)

SAY["new"] = 3.0
for k in range(3):
    whole(b"GGUF" + bytes([97 + k]) * 5000, loss_start=1.0, loss_end=9.0)       # diverged
check("diverged weights are never kept", over().get("state") == "refused", over())
check("only the last 3 refused sets of a skill are kept", len(C.refused_weights(T)) == 3, C.refused_weights(T))

# ---- after its hours, and proven
experts.set_hours({"id": T, "hours": 0})
experts._change(T, proven=int(time.time()))
check("after its hours and proven: no longer learning", not experts.still_learning(T))
before = lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()
whole(b"GGUF" + b"z" * 5000)
check("PC run that is worse after its hours and proven: refused", over().get("state") == "refused" and (lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()) == before, over())

# ---- the router
check("the router is never kept against its test", experts.against_test("router", "he would pick the right skill less often") == "")
experts.set_hours({"id": T, "hours": 100})
experts._change(T, proven=None)
check("a skill still learning: a worse verdict is kept", experts.against_test(T, "he was not better at the 4 lessons") != "")
check("stopped, broken, too narrow: never", experts.against_test(T, "stopped") == "" and experts.against_test(T, judge.Broken("x")) == "" and experts.against_test(T, "too narrow to judge") == "")

# ---- driving on a PC
import drive_recorder as D
D.RECORDER = rec = D.DriveRecorder(lambda: None, lambda: None)
ANSWER = {"why": "he got worse at the tests"}
rec.pc_test = lambda job, saved, path: (ANSWER["why"], {}, None)
DONE = []
real_done = rec.pc_done
rec.pc_done = lambda saved, why, verdict, exam, learning=None: DONE.append((why, learning)) or ""
import drive_recorder
real_lessons = rec.pc_lessons


def driving_run(blob):
    C._write({"id": run_id[0], "tests": [], "learned": [], "new": [], "drives": []}, "pc_tests_%s.json" % run_id[0])


# driving through the real flow needs drives; call test() directly instead
def direct(index, blob, seconds=3600.0):
    rid = os.urandom(6).hex()
    data = C._read()
    data.setdefault("runs", []).append({"id": rid, "index": index, "name": index, "state": "testing", "began": time.time(), "pc_name": "RAZER", "trained": {"loss_start": 2.0, "loss_end": 1.0, "passes": 3, "seconds": seconds}})
    C._write(data)
    C._write({"id": rid, "tests": [], "learned": [], "new": [], "drives": []}, "pc_tests_%s.json" % rid)
    with open(C.weights_file(rid), "wb") as f:
        f.write(blob)
    C.test({"job_id": "t" + rid, "index": index, "kind": C.KIND})
    return next((r for r in C._read().get("past") or [] if r["id"] == rid), {})


experts._change("driving", proven=None)
check("driving is still learning", experts.still_learning("driving"))
h = experts.hours("driving")[0]
res = direct("driving", b"GGUF" + b"d" * 3000)
check("PC driving that is worse while still learning: kept", res.get("state") == "kept" and DONE and DONE[-1][0] == "" and DONE[-1][1] and "worse" in DONE[-1][1]["why"], (res, DONE))
check("the drives are told it is kept", DONE and DONE[-1][1] is not None)
check("PC driving time counts toward the driving hours", abs(experts.hours("driving")[0] - h - 1.0) < 0.01, (h, experts.hours("driving")))
ANSWER["why"] = judge.Broken("the new weights give no usable answers")
res = direct("driving", b"GGUF" + b"e" * 3000)
check("PC driving with no usable answers: refused", res.get("state") == "refused" and DONE[-1][0], res)
ANSWER["why"] = "stopped"
res = direct("driving", b"GGUF" + b"f" * 3000)
check("PC driving whose test was stopped: not kept", res.get("state") != "kept", res)
ANSWER["why"] = D.TOO_NARROW
res = direct("driving", b"GGUF" + b"g" * 3000)
check("too narrow to judge: not kept, and not called worse", res.get("state") == "refused" and "too narrow" in res.get("said", ""), res)
experts._change("driving", hours=0)
experts._change("driving", proven=int(time.time()))
ANSWER["why"] = "he got worse at the tests"
res = direct("driving", b"GGUF" + b"h" * 3000)
check("PC driving that is worse after its hours and proven: refused", res.get("state") == "refused", res)
check("refused driving weights are kept too", len(C.refused_weights("driving")) == 3, C.refused_weights("driving"))

# ---- coverage and replay
L = lambda d, n, m: ((os.path.join("/s", d, "%05d-front.jpg" % n),), m + " with 50% stick for 1 seconds", "Go?")
train = [L("a", i, "drive forward") for i in range(10)] + [L("b", i, "turn left") for i in range(10)]
c = D.coverage(train, [L("c", 1, "turn right")], [])
check("coverage counts moves and sessions", c["train"]["of_moves"] == [2, 3] and c["train"]["sessions"] == 2 and c["train"]["move_evenness"] == 1.0, c)
check("coverage is said briefly", D.said_coverage(c).startswith(" Coverage: 2 of 3 moves, evenness 1.00, 2 sessions;"), D.said_coverage(c))
uneven = [L("a", i, "drive forward") for i in range(30)] + [L("b", 1, "turn left")]
check("evenness falls when one move dominates", D.coverage(uneven, [], [])["train"]["move_evenness"] < 0.3, D.coverage(uneven, [], []))
pool = [L("s%d" % (i % 4), i, m) for i, m in enumerate(["drive forward"] * 40 + ["turn left"] * 8 + ["turn right"] * 4)]
got = D.spread_lessons(pool, 12)
moves = set(D._move_of(x) for x in got)
sessions = set(D._session_of(x) for x in got)
check("replay is balanced over moves and sessions", len(got) == 12 and len(moves) == 3 and len(sessions) == 4, (len(got), moves, sessions))

pairs = [{"prompt": "p%d" % i, "reply": "r", "source": "a" if i < 50 else "b"} for i in range(60)]
spread = lora_trainer._spread_pairs(pairs, 10)
check("skill replay takes from every source", len(spread) == 10 and any(p["source"] == "b" for p in spread) and True, [p["prompt"] for p in spread])

print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
