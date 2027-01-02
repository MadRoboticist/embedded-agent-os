#!/usr/bin/env python3
"""Training a skill on his owner's PCs: what is sent and what stays, the key, the line, every way it can end, and the test at home.

The PCs here ask pc_train.talk() as the real program does. With torch and numpy at hand that program (pc/trainer.py) is run, too,
against the real agent_server handler, and compared with the real tx1-lora-train on a tiny model. Needs g++."""
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="pc-")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_CONFIG_DIR=os.path.join(TMP, "config"), AGENT_TRAIN_THREADS="1", NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
sys.path[:0] = [HERE]
import pc_train as C
import experts
import lora_trainer
import motion_priority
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


over = lambda: C.state()["past"][0] if C.state()["past"] else {}
weight_index.ensure_index()
src = open(os.path.join(HERE, "test_pause_training.py")).read()
import random
import struct
exec(src[src.index("def write_model"):src.index("# Not named tx1-lora-train")])
BIN, MODEL = os.path.join(TMP, "trainer-under-test"), os.path.join(TMP, "m.gguf")
subprocess.check_call(["g++", "-O3", "-std=c++11", "-fopenmp", "-pthread", "-o", BIN, os.path.join(HERE, "lora", "tx1_lora_train.cpp")])
write_model(MODEL)
lora_trainer.trainer_binary, lora_trainer.base_model_path, lora_trainer.rebuild_if_changed = lambda: BIN, lambda: MODEL, lambda job=None: None
lora_trainer.tokenize = lambda text, base_url=None, timeout=30: [2 + b % 500 for b in text.encode("utf-8")][:400]
LOADED, LOADS = [], {"ok": True}
lora_trainer.ensure_lora_loaded = lambda path, weights_changed=None: LOADED.append(path) or dict(LOADS)
lora_trainer.restart_llama_server = lambda timeout=240: {"ok": True}
motion_priority.in_use = lambda *a, **k: False
C.POLL_S = 0.05
def write_eyes(path, out=128, embd=32, ff=64, heads=4, layers=2, size=64, patch=8, fold=4, f16=True, seed=3, gelu=True):
    """A file as the one he looks at pictures with, with made-up numbers in it."""
    import numpy as np
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    kv = []
    kv.append(s("general.architecture") + struct.pack("<I", 8) + s("clip"))
    kv.append(s("clip.projector_type") + struct.pack("<I", 8) + s("idefics3"))
    for k, v in (("clip.has_vision_encoder", 1), ("clip.use_gelu", int(gelu))):
        kv.append(s(k) + struct.pack("<IB", 7, v))
    for k, v in (("embedding_length", embd), ("feed_forward_length", ff), ("block_count", layers), ("projection_dim", out), ("attention.head_count", heads), ("image_size", size), ("patch_size", patch), ("projector.scale_factor", fold)):
        kv.append(s("clip.vision." + k) + struct.pack("<II", 4, v))
    kv.append(s("clip.vision.attention.layer_norm_epsilon") + struct.pack("<If", 6, 1e-6))
    for k in ("image_mean", "image_std"):
        kv.append(s("clip.vision." + k) + struct.pack("<IIQ3f", 9, 6, 3, .5, .5, .5))
    r = np.random.RandomState(seed)
    n = lambda sd, *shape: (r.randn(*shape) * sd).astype("<f4")
    t = [("mm.model.fc.weight", n(.02, out, embd * fold * fold), f16), ("v.patch_embd.weight", n(.03, embd, 3, patch, patch), f16), ("v.patch_embd.bias", n(.02, embd), 0),
         ("v.position_embd.weight", n(.3, (size // patch) ** 2, embd), 0), ("v.post_ln.weight", 1 + n(.1, embd), 0), ("v.post_ln.bias", n(.1, embd), 0)]
    for i in range(layers):
        p = "v.blk.%d." % i
        for a, (o, d) in (("attn_q", (embd, embd)), ("attn_k", (embd, embd)), ("attn_v", (embd, embd)), ("attn_out", (embd, embd)), ("ffn_down", (ff, embd)), ("ffn_up", (embd, ff))):
            t += [(p + a + ".weight", n(1.2 / d ** .5, o, d), f16), (p + a + ".bias", n(.05, o), 0)]
        for a in ("ln1", "ln2"):
            t += [(p + a + ".weight", 1 + n(.1, embd), 0), (p + a + ".bias", n(.1, embd), 0)]
    info = b""
    chunks, at = [], 0
    for name, a, half in t:
        raw = (a.astype("<f2") if half else a).tobytes()
        info += s(name) + struct.pack("<I", a.ndim) + b"".join(struct.pack("<Q", d) for d in a.shape[::-1]) + struct.pack("<IQ", int(half), at)
        raw += b"\0" * (-len(raw) % 32)
        chunks.append(raw)
        at += len(raw)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(t), len(kv)) + b"".join(kv) + info
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + b"".join(chunks))


T = "general"
weight_index.update_index_config(T, system_prompt="Hi.")
for i in range(40):
    weight_index.log_example(T, {"type": "correction", "prompt": "What is %d plus 1?" % i, "correction": "It is %d." % (i + 1)})

# ---- what may leave the house
learn, tests, pictures = C.split(T)
words = lambda rows: set(p["prompt"] for p in rows)
check("no test lesson is among those that are sent", len(tests) >= 4 and not words(learn) & words(tests) and len(learn) + len(tests) == 40, (len(learn), len(tests)))
check("the same lessons are kept each time", words(C.split(T)[1]) == words(tests))

# ---- the key, and who gets in
check("without a PC nothing can be sent", C.act({"do": "state"})["pcs"] == [] and not C.act({"do": "train", "id": T})["ok"])
for bad in ("", "a b:80", "x/../y", "[::1]:8888"):
    try:
        C.program(bad)
        check("no address: " + bad, False)
    except C.Problem:
        check("no address: %r" % bad, True)


class PC(object):
    """What pc/trainer.py does, without the training."""
    def __init__(self, name, gpu="", cores=8):
        text = C.program("192.168.1.20:8888").decode("utf-8").replace("\r\n", "\n")
        self.file, self.name, self.gpu, self.cores, self.n, self.note = text, name, gpu, cores, 0, ""
        self.s = json.loads(text[text.index("Save 'settings.json' @'") + 24:].split("\n'@")[0])

    def raw(self, ask, blob=b"", n=None, key=None, pc=None, way="ask"):
        self.n += 1
        n = str(n or self.n)
        body = json.dumps(ask).encode() + b"\n" + blob
        out, signed = C.talk(pc or self.s["pc"], n, C.sign(key or self.s["key"], way, n, body), len(body), lambda size: body)
        assert signed == C.sign(self.s["key"], "answer", n, out)
        return json.loads(out.split(b"\n", 1)[0].decode()), out.split(b"\n", 1)[1]

    def hello(self):
        return self.raw({"do": "hello", "name": self.name, "gpu": self.gpu, "cores": self.cores, "version": self.s["version"], "note": self.note})[0].get("job")

    def take(self, want=None):
        got = []
        until(lambda: got.append(self.hello()) or got[-1])
        return self.raw({"do": "job", "id": got[-1]})[0].get("job")

    def ready(self, job, blob=b"GGUF" + b"x" * 200000, **res):
        return self.raw({"do": "result", "id": job["id"], "result": dict({"ok": True, "loss_start": 5.0, "loss_end": 1.0, "passes": 3}, **res)}, blob)[0]


def refused(f):
    try:
        f()
    except C.Denied:
        return True
    return False


C.act({"do": "by_himself", "on": False})
one = PC("GAMING", "NVIDIA GeForce GTX 1660 Ti", 12)
check("a PC shows up once its program ran", C.state()["pcs"] == [] and one.hello() is None and [(p["name"], p["on"], p["allowed"], p["old"]) for p in C.state()["pcs"]] == [("GAMING", True, True, False)], C.state()["pcs"])
one.raw({"do": "hello", "name": "GAMING", "gpu": "", "no_gpu": "GTX: its driver 456.71 is too old.", "cores": 12, "version": one.s["version"]})
check("why its card can't be used is shown", C.state()["pcs"][0]["gpu"].endswith("GTX: its driver 456.71 is too old"), C.state()["pcs"])
one.hello()
check("the file has all of its parts in it, and no gaps", "{{" not in one.file.replace("{{}}", "") and "def find()" in one.file and "class Model" in one.file and one.s["at"][0] == "http://192.168.1.20:8888")
check("only his own user can read the keys", os.stat(C._keys_path()).st_mode & 0o77 == 0)
check("no answer shows a key", one.s["key"] not in json.dumps(C.state()))
check("with another key nobody gets in", refused(lambda: one.raw({"do": "hello"}, key="0" * 64)))
check("nor as a PC that he doesn't know", refused(lambda: one.raw({"do": "hello"}, pc="0" * 12)))
check("nor by sending the same again", refused(lambda: one.raw({"do": "hello"}, n=1)))
check("nor with one of his answers", refused(lambda: one.raw({"do": "hello"}, way="answer")))
check("nor with a big file that he didn't ask for", refused(lambda: one.raw({"do": "result"}, b"x" * 200000)))
until(lambda: not C.state()["counting"])
rows = dict((r["id"], r) for r in C.state()["skills"])
check("the page is told what would be sent", rows[T]["lessons"] == 40 and rows[T]["sends"] == len(learn) and rows[T]["pictures"] == 0 and rows[T]["ready"], rows.get(T))

# ---- a whole training
real_measure = lora_trainer.measure_exact
SAY = {"new": 0.5}
is_new = lambda adapter: "pc_new_" in str(adapter)
lora_trainer.measure_exact = lambda i, pairs, adapter, job=None: ([SAY["new"] if is_new(adapter) else 1.0] * len(pairs), [0] * len(pairs))
mine = lambda i=None: next((r for r in C.state()["runs"] if r["index"] == (i or T)), {})


def whole(blob=b"GGUF" + b"x" * 200000, **res):
    del LOADED[:]
    was = len(C._read().get("past") or [])
    C.act({"do": "train", "id": T})
    job = one.take()
    one.ready(job, blob, **res)
    until(lambda: not mine())
    return job


C.act({"do": "train", "id": T})
check("the same skill not twice", not C.act({"do": "train", "id": T})["ok"])
job = one.take()
inside = set(tuple(s["tokens"]) for s in job["samples"] + job["watch"])
at_home = set(tuple(s["tokens"]) for t in tests for s in lora_trainer.build_samples(T, [t], max_tokens=lora_trainer.train_max_tokens(T)))
check("the PC gets the lessons, and not those for the test", len(inside) == len(learn) and not inside & at_home)
check("and the sum of the model that he runs", job["base"]["size"] == os.path.getsize(MODEL) and one.raw({"do": "base", "from": 0})[1][:4] == b"GGUF")
check("it says how far it is, and hears to go on", one.raw({"do": "progress", "id": job["id"], "phase": "training", "done": 0.4, "left": 90})[0]["go"] and mine()["progress"] == 0.4 and mine()["left"] == 90 and mine()["pc_name"] == "GAMING", mine())
one.ready(job)
check("a better set is used", until(lambda: over().get("state") == "kept") and len(LOADED) == 1 and lora_trainer.current_lora(T) == LOADED[0], C.state())
check("nothing of it is left lying about", not [f for f in os.listdir(lora_trainer.TRAIN_DIR) if f.startswith("pc_") and job["id"] in f])
check("his own training can't undo it without a test", experts.hours(T)[1] == 0 and not experts.in_its_hours(T))
check("the results say what was trained and on which PC", until(lambda: any(h.get("outcome") == "trained" and h.get("result_title") == "General talk on your GAMING" for h in lora_trainer.history_for_page())), lora_trainer.history_for_page())
before = lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()
same = lambda: (lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()) == before

SAY["new"] = 0.99
whole(b"GGUF" + b"y" * 100)
check("one that is hardly better is not used", over()["state"] == "refused" and same() and not LOADED, over())
check("the results say when the PC's weights were not kept", until(lambda: bool(lora_trainer.history_for_page()) and lora_trainer.history_for_page()[0].get("outcome") == "rejected"
      and lora_trainer.history_for_page()[0].get("result_title") == "General talk on your GAMING"), lora_trainer.history_for_page())
SAY["new"] = None
whole(b"GGUF" + b"y" * 100)
check("one that gives no answers is not used", over()["state"] == "refused" and same(), over())
SAY["new"], LOADS["ok"], LOADS["detail"] = 0.5, False, "refused"
whole(b"GGUF" + b"z" * 100)
check("if his model doesn't take it, the old one comes back", over()["state"] == "refused" and same(), over())
LOADS["ok"] = True
whole(ok=False, error="out of memory")
check("the training failed: it says why", over()["state"] == "failed" and "out of memory" in over()["said"] and "GAMING" in over()["said"] and same(), over())
whole(b"<html>")
check("no weights came: it says so", over()["state"] == "failed" and "no weights" in over()["said"] and same(), over())

# ---- two PCs
two = PC("OFFICE", "", 16)
two.hello()
weight_index.update_index_config("vision_overlay", system_prompt="Hi.")
for i in range(40):
    weight_index.log_example("vision_overlay", {"type": "correction", "prompt": "Box %d" % i, "correction": "Here is %d." % i})
C.act({"do": "train", "id": T})
until(lambda: mine().get("state") == "waiting")
one.hello()
check("one skill and two free PCs: the graphics card gets it", two.hello() is None and one.hello() == mine()["id"])
C.act({"do": "train", "id": "vision_overlay"})
until(lambda: mine("vision_overlay").get("state") == "waiting")
a, b = one.hello(), two.hello()
check("two skills: each gets another one", a and b and a != b)
check("and none gets that of the other", one.raw({"do": "job", "id": b})[0]["ok"] is False)
ja, jb = one.take(), two.take()
check("both work at once, and the page knows who does what", sorted((r["pc_name"], r["state"]) for r in C.state()["runs"]) == [("GAMING", "training"), ("OFFICE", "training")], C.state()["runs"])
check("a PC can't end the training of another", two.ready(ja, b"GGUF")["ok"] is False)
C.act({"do": "allow", "pc": two.s["pc"], "on": False})
check("turned off for this: it is told to stop, and gets nothing more", two.raw({"do": "progress", "id": jb["id"]})[0]["go"] is False and two.hello() is None and [r["state"] for r in C.state()["runs"] if r["id"] == jb["id"]] == ["waiting"])
C.act({"do": "allow", "pc": two.s["pc"], "on": True})
two.note = "Your PC runs on battery."
check("on battery it gets nothing", two.hello() is None)
two.note = ""
jb = two.take()
C._SEEN[one.s["pc"]] -= C.BACK_S + 1
check("one goes away: its skill goes back into the line", [r["state"] for r in C.state()["runs"] if r["id"] == ja["id"]] == ["waiting"])
check("it was only away, and goes on with it", one.raw({"do": "progress", "id": ja["id"], "done": 0.5})[0]["go"] is True and [r["state"] for r in C.state()["runs"] if r["id"] == ja["id"]] == ["training"])
C._SEEN[one.s["pc"]] -= C.BACK_S + 1
two.raw({"do": "result", "id": jb["id"], "result": {"ok": False, "error": "x"}})
jc = two.take()
check("or the other one takes over, and then it is told to stop", jc["id"] == ja["id"] and one.raw({"do": "progress", "id": ja["id"]})[0]["go"] is False)
two.hello()
check("a PC that was restarted begins again", C.state()["runs"][0]["state"] == "waiting" and "restarted" in C.state()["runs"][0]["said"], C.state()["runs"])
jc = (one.hello(), two.take())[1] or one.take()

# ---- pausing, and going on where it was
i = jc["id"]
two.raw({"do": "progress", "id": i, "phase": "training", "n": 3, "done": 0.4})
check("its progress is kept with him", two.raw({"do": "saved", "id": i, "spent": 120.0, "at": 0.4}, b"PK" + b"s" * 300000)[0]["ok"] and not one.raw({"do": "saved", "id": i, "spent": 1.0, "at": 0.1}, b"PKx")[0]["ok"])
C.act({"do": "pause", "id": i})
state = C.state()["runs"][0]
check("paused by hand: the PC is told to stop and to keep it", state["state"] == "paused" and state["progress"] == 0.4 and two.raw({"do": "progress", "id": i})[0] == {"ok": True, "go": False, "keep": True}, state)
check("and what it saves then still arrives", two.raw({"do": "saved", "id": i, "spent": 150.0, "at": 0.5}, b"PK" + b"t" * 300000)[0]["ok"])
got = two.raw({"do": "hello", "name": "OFFICE", "gpu": "", "cores": 16, "version": two.s["version"], "has": [i, "f" * 12]})[0]
check("while it is paused nobody gets it, and the PC drops only what is over", got["job"] is None and got["drop"] == ["f" * 12] and one.hello() is None, got)
check("paused twice is not possible", not C.act({"do": "pause", "id": i})["ok"])
C.act({"do": "resume", "id": i})
check("Continue: it goes on at 50%", "50%" in C.state()["runs"][0]["said"] and C.state()["runs"][0]["state"] == "waiting", C.state()["runs"])
check("the PC that had it gets it again, though the other one is faster", one.hello() is None and two.hello() == i)
C.act({"do": "allow", "pc": two.s["pc"], "on": False})
jd = one.take()
got, more = one.raw({"do": "resume", "id": i})
check("if that is gone, another one goes on from the same place", jd["id"] == i and got["spent"] == 150.0 and more == b"PK" + b"t" * 300000, got)
check("and the first one drops it", two.raw({"do": "hello", "name": "OFFICE", "gpu": "", "cores": 16, "version": two.s["version"], "has": [i]})[0]["drop"] == [i])
C.act({"do": "allow", "pc": two.s["pc"], "on": True})
one.raw({"do": "progress", "id": i, "phase": "held", "n": 4, "done": 0.5})
check("on battery it waits, and the page says so", "battery" in C.state()["runs"][0]["said"] and C.state()["runs"][0]["state"] == "training")
C.act({"do": "stop", "id": ja["id"]})
check("stopped: nothing changes", not C.state()["runs"] and over()["state"] == "stopped" and same() and one.raw({"do": "progress", "id": ja["id"]})[0] == {"ok": True, "go": False, "keep": False} and not [f for f in os.listdir(lora_trainer.TRAIN_DIR) if ja["id"] in f])
C.act({"do": "forget_pc", "pc": two.s["pc"]})
check("a PC that is removed is out at once", refused(two.hello) and [p["name"] for p in C.state()["pcs"]] == ["GAMING"])

again = PC("GAMING", "NVIDIA GeForce GTX 1660 Ti", 12)
again.hello()
both = len(C.state()["pcs"])
C._SEEN[one.s["pc"]] -= C.AWAY_S + 1
again.hello()
check("the setup is run again on the same PC: it is listed once, but another one of that name that is on stays", both == 2 and [p["id"] for p in C.state()["pcs"]] == [again.s["pc"]] and refused(one.hello), C.state()["pcs"])
one = again

# ---- he leaves training to the PCs while they are there
own = {"kind": "router_train", "source": "router", "index": "router"}
check("with a PC there, what he would train by himself waits", lora_trainer.left_to_pcs(own) and not lora_trainer.left_to_pcs({"kind": "pc_test", "source": "pc"}) and not lora_trainer.left_to_pcs({"kind": "fix_model"}))
go = []
busy = lora_trainer.submit_job("router", "router_train", lambda job: go.append(1), source="router")[0]
time.sleep(1.5)
check("also in his line, which says why", not go and "PCs" in str(busy.get("message")), busy)
C._keep(there=time.time() - 25 * 3600)
check("none was there for a day: he does it himself", until(lambda: go) and lora_trainer.left_to_pcs(own) == "")
C._keep(there=time.time())
check("the time can be changed, or turned off", C.act({"do": "rest", "hours": 0})["rest_h"] == 0 and lora_trainer.left_to_pcs(own) == "" and not C.act({"do": "rest", "hours": -1})["ok"] and C.act({"do": "rest", "hours": 24})["ok"] and lora_trainer.left_to_pcs(own))


def long(job):
    while not lora_trainer.stop_requested(job):
        time.sleep(0.02)


C._keep(there=0)
job = lora_trainer.submit_job("router", "router_train", long, source="router")[0]
until(lambda: job["state"] == "running")
one.hello()
check("a PC comes on while he trains: he stops and leaves it", until(lambda: job["state"] == "queued"), job)
lora_trainer.remove_job(job["job_id"])
motion_priority.in_use = lambda *a, **k: True
C.act({"do": "train", "id": T})
time.sleep(0.5)
check("he packs nothing while he is in use", mine()["state"] == "packing")
motion_priority.in_use = lambda *a, **k: False
check("and does it afterwards", until(lambda: mine()["state"] == "waiting"))
C.act({"do": "stop", "id": mine()["id"]})

# ---- by himself
until(lambda: not C.state()["counting"])
C.act({"do": "by_himself", "on": True})
weight_index.log_example("about_cats", {"type": "correction", "prompt": "x", "correction": "y"})
until(lambda: not C.state()["counting"])
C._keep(tried={})
one.hello()
check("with a PC on he sends a skill by himself", until(lambda: [r for r in C.state()["runs"]]), C.state())
first = C.state()["runs"][0]
job = one.take()
one.ready(job, ok=False, error="x")
C._keep(tried=dict((r["id"], {"at": time.time(), "lessons": r["lessons"]}) for r in C.state()["skills"]))
one.hello()
check("but not the same again without new lessons", not C.state()["runs"])
C.act({"do": "by_himself", "on": False})

# ---- the judge
ok = lambda old, new, a=None, b=None: C.judge([0] * 6, [], (old, a), (new, b))[0]
check("one lucky answer is not better", ok([1.0] * 6, [1.1] * 5 + [0.0]))
check("fewer right answers are not better", ok([1.0] * 6, [0.9] * 6, [1] * 6, [0] * 6))
check("NaN is never better", ok([1.0] * 6, [float("nan")] * 6))
check("worse at what he knew is not better", C.judge([0] * 4, [0] * 2, ([1.0] * 4 + [0.1] * 2, None), ([0.5] * 4 + [2.0] * 2, None))[0])
check("clearly better is", ok([1.0] * 6, [0.6] * 6) == "")

# ---- the router: it counts where questions end up
import agent_router
import training_sets
training_sets.install()
weight_index.ensure_router_index()
asked = C.fixed()
learn, tests, _n = C.split("router")
say = lambda rows: set(C._plain(p["prompt"]) for p in rows)
check("the router learns none of the questions that test it", len(asked) >= 50 and len(tests) >= 24 and not any(experts.is_aside(p) for p in learn) and not say(learn) & (say(asked) | say(tests)) and not say(tests) & say(asked), (len(asked), len(tests)))
check("its test has several skills in it, and leaves most of each to learn", len(set(p["target_index"] for p in tests)) >= 3 and set(p["target_index"] for p in tests) <= set(p["target_index"] for p in learn))
unsure = [p for p in asked if not agent_router.certain(p["prompt"])]
n, known = len(tests) + len(unsure), learn[:8]
all_ = n + len(known)
grade = lambda old, new, proven=False: C.judge_router(tests, asked, known, ([1.0] * all_, old), ([0.5] * all_, new), proven)
rules = sum(C._ends(p, None) for p in tests + unsure)
check("a perfect router beats the word rules", rules < n and grade([0] * all_, [1] * all_)[0] == "", (rules, n, grade([0] * all_, [1] * all_)))
check("one that knows nothing does not", "less often" in grade([0] * all_, [0] * all_)[0])
check("one that is only as good as the router he has is not used", grade([1] * all_, [1] * all_, True)[0])
i = next(t for t in set(p["target_index"] for p in unsure) if sum(p["target_index"] == t for p in unsure) > 3)
lost = [int(p["target_index"] != i) for p in tests + unsure + known]
check("nor one that forgets a skill, and it says which", "worse for" in grade([1 - x if p["target_index"] != i else 1 for p, x in zip(tests + unsure + known, [0] * all_)], lost, True)[0] or "less often" in grade([1] * all_, lost, True)[0])
bad = C.judge_router(tests, asked, known, ([1.0] * all_, [0] * all_), ([float("nan")] * all_, [1] * all_), False)
check("nor one that gives nothing usable", bad[0])
T = "router"
lora_trainer.tokenize = lambda text, base_url=None, timeout=30: [2 + sum(w.encode("utf-8")) % 500 for w in text.split()]
lora_trainer.measure_exact = lambda i, pairs, adapter, job=None: ([0.01 if is_new(adapter) else 3.0] * len(pairs), [int(is_new(adapter))] * len(pairs))
check("before, the word rules choose", not agent_router.router_proven())
whole()
check("a whole training of the router: kept, graded, and it chooses from now on", over()["state"] == "kept" and agent_router.router_proven() and "right skill" in over()["said"], over())
one.hello()
check("the router is offered first", until(lambda: not C.state()["counting"]) and C.state()["skills"][0]["id"] == "router")
lora_trainer.measure_exact = real_measure

# ---- the real program for the PC, with the real page server, a tiny model and the real trainer of the robot
py = os.environ.get("TORCH_PYTHON", sys.executable)
if subprocess.call([py, "-c", "import torch, numpy"], stderr=subprocess.DEVNULL):
    print("SKIP the program for the PC: no torch here. Set TORCH_PYTHON to a Python that has it")
else:
    import urllib.request
    import agent_server
    T = "vision_overlay"
    weight_index.update_index_config(T, system_prompt="Hi.")
    server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
    PORT = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    def post(path, data, **head):
        try:
            with urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), json.dumps(data).encode(), dict({"Content-Type": "application/json"}, **head)), timeout=20) as res:
                return res.status, res.read()
        except urllib.error.HTTPError as e:
            return e.code, e.read()
    check("through Robolink nobody gets the file with the key, nor lessons", post("/api/pc/program", {}, **{agent_server.robolink.THROUGH: "1"})[0] == 403 and post("/api/pc/talk", {}, **{agent_server.robolink.THROUGH: "1"})[0] == 403 and post("/api/pc/talk", {})[0] == 403)
    check("nor another web site in the same browser", post("/api/pc/program", {}, **{"Content-Type": "text/plain"})[0] == 403)
    code, text = post("/api/pc/program", {})
    text, FOLDER = text.decode().replace("\r\n", "\n"), os.path.join(TMP, "on-the-pc")
    os.makedirs(FOLDER)
    for name in ("settings.json", "trainer.py", "lora_train.py"):
        mark = "Save '%s' @'\n" % name
        with open(os.path.join(FOLDER, name), "w") as f:
            f.write(text[text.index(mark) + len(mark):].split("\n'@")[0])
    child = subprocess.Popen([py, os.path.join(FOLDER, "trainer.py")], env=dict(os.environ, TRAINER_THREADS="2"))
    try:
        check("the program shows up", until(lambda: any(p["id"] == json.load(open(os.path.join(FOLDER, "settings.json")))["pc"] and p["on"] for p in C.state()["pcs"]), 30), C.state()["pcs"])
        C._forget(one.s["pc"])
        weights, install = {}, lora_trainer.install_lora

        def keep(index_id, path):
            weights.update(data=open(path, "rb").read())
            return install(index_id, path)
        lora_trainer.install_lora = keep
        C.act({"do": "train", "id": T})
        run = {}
        check("it trains, and he tests it with his own trainer", until(lambda: not mine(T) or run.update(mine(T)), 80) and over()["index"] == T and over()["state"] == "kept", (over(), mine(T)))
        check("nothing of the lessons is left on the PC", until(lambda: not os.listdir(os.path.join(FOLDER, "work")), 5) and os.path.isfile(os.path.join(FOLDER, "base.gguf")), os.listdir(FOLDER))
    finally:
        child.kill()
        print(open(os.path.join(FOLDER, "trainer.log")).read())
    learn, tests, _n = C.split(T)
    C._write(dict(C._read(), runs=[{"id": "0" * 12, "index": T, "state": "packing", "began": 0}]))
    pack = dict(C.pack(T, "0" * 12, learn), layers=2, passes=6, lr=3e-3)
    for name, what in (("p.json", pack), ("s.json", {"samples": pack["watch"]})):
        with open(os.path.join(TMP, name), "w") as f:
            json.dump(what, f)
    subprocess.check_call([py, os.path.join(HERE, "pc", "lora_train.py"), os.path.join(TMP, "p.json"), MODEL, TMP], stdout=subprocess.DEVNULL)
    got = json.load(open(os.path.join(TMP, "result.json")))
    # The same training, paused and killed again and again: it must come to the same weights
    os.makedirs(os.path.join(TMP, "broken"))
    steps = [py, "-c", "import sys; sys.path[:0] = [%r]; import lora_train as L; L.SAVE_S = 0; sys.argv = ['x', %r, %r, %r]; L.main()" % (os.path.join(HERE, "pc"), os.path.join(TMP, "p.json"), MODEL, os.path.join(TMP, "broken"))]
    ends = []
    for how in ("pause", "kill", "pause", "hold", "end"):
        child = subprocess.Popen(steps, stdout=subprocess.PIPE)
        new = 0
        for line in child.stdout:
            new += "n" in json.loads(line.decode())
            if new == 7 and how == "kill":
                child.kill()
            elif new == 7 and how == "pause":
                open(os.path.join(TMP, "broken", "pause"), "w").close()
            elif how == "hold" and new == 3 and not os.path.exists(os.path.join(TMP, "broken", "hold")):
                open(os.path.join(TMP, "broken", "hold"), "w").close()
            elif how == "hold" and json.loads(line.decode())["phase"] == "held":
                open(os.path.join(TMP, "broken", "pause"), "w").close()
        ends.append(child.wait())
        for f in ("pause", "hold"):
            if os.path.exists(os.path.join(TMP, "broken", f)):
                os.remove(os.path.join(TMP, "broken", f))
    again = json.load(open(os.path.join(TMP, "broken", "result.json")))
    check("paused, killed and held in between, it comes to the same", ends == [7, -9, 7, 7, 0] and len(again["history"]) == len(got["history"]) and all(abs(a - b) < 2e-3 for x, y in zip(again["history"], got["history"]) for a, b in zip(x, y)), (ends, again["history"], got["history"]))
    look = lambda *more: json.loads(subprocess.check_output([BIN, "--model", MODEL, "--samples", os.path.join(TMP, "s.json"), "--eval-only"] + list(more), stderr=subprocess.DEVNULL).decode().splitlines()[-1])["losses"]
    was, now = look(), look("--init", os.path.join(TMP, "weights.gguf"))
    mean = lambda v: sum(v) / len(v)
    check("both trainers see the same base model", abs(mean(was) - got["watch_start"]) < 1e-3, (mean(was), got))
    check("and the robot reads the same weights out of its file", got["ok"] and abs(mean(now) - got["watch_end"]) < 1e-3 and mean(now) < mean(was), (mean(now), got))

    # ---- pictures, with a small file of the kind he looks at them with. The PC makes the rows, he only those of the test
    import numpy as np
    import web_trainer
    from PIL import Image
    sys.path.append(os.path.join(HERE, "pc"))
    import lora_train as L
    EYES = os.path.join(TMP, "mmproj.gguf")
    write_eyes(EYES)
    eyes, HIS, OFF = L.Eyes(EYES, "cpu"), [], [0.0]

    def look(path, out_path=None, job=None):
        HIS.append(path)
        rows = eyes.look(path)
        (rows + OFF[0] * np.roll(rows, 1, 1)).astype("<f4").tofile(out_path)
        return {"ok": True}
    web_trainer.encode_image_embedding, lora_trainer.EMB_WIDTH, C.ROWS = look, 128, 4
    lora_trainer.img_embed_binary, lora_trainer.mmproj_path = lambda: BIN, lambda: EYES
    lora_trainer.measure_exact = real_measure
    rnd = np.random.RandomState(1)

    def photo(path, color):
        Image.fromarray(np.clip(np.array(color) + rnd.randint(-20, 20, (48, 64, 3)), 0, 255).astype("uint8")).save(path, "JPEG", quality=90)
    SEE, COLORS = "vision_scene", {"red": (220, 30, 30), "green": (30, 200, 30), "blue": (30, 30, 220)}
    os.makedirs(os.path.join(TMP, "seen"))

    def see(part, n=48):
        for i in range(n):
            word, f = sorted(COLORS)[i % 3], os.path.join(TMP, "seen", "%s%d.jpg" % (part, i))
            photo(f, COLORS[word])
            weight_index.log_example(SEE, {"type": "correction", "prompt": "Color?", "correction": "It is %s." % word, "image_path": f})
    weight_index.update_index_config(SEE, system_prompt="Hi.")
    see("a")
    learn, tests, _n = C.split(SEE)
    about = lambda ps: set(C._about(p) for p in ps)
    check("lessons with pictures take part, and no picture is in both", len([p for p in learn if C._views(p)]) >= 36 and len(tests) >= 4 and not about(learn) & about(tests), (len(learn), len(tests)))
    C.act({"do": "forget_pc", "pc": C.state()["pcs"][0]["id"]})

    def program(folder):
        text = C.program("127.0.0.1:%d" % PORT).decode().replace("\r\n", "\n")
        os.makedirs(folder, exist_ok=True)
        for name in ("settings.json", "trainer.py", "lora_train.py"):
            mark = "Save '%s' @'\n" % name
            with open(os.path.join(folder, name), "w") as f:
                f.write(text[text.index(mark) + len(mark):].split("\n'@")[0])
        return json.load(open(os.path.join(folder, "settings.json")))
    me = program(FOLDER)
    was = C.pack
    C.pack = lambda *a, **k: PACKS.append(dict(was(*a, **k), layers=3, lr=3e-3, passes=15)) or PACKS[-1]
    PACKS = []
    child = subprocess.Popen([py, os.path.join(FOLDER, "trainer.py")], env=dict(os.environ, TRAINER_THREADS="3"))
    done = lambda i, s=100: until(lambda: not mine(i), s) and over()
    try:
        until(lambda: C.state()["pcs"], 30)
        C.act({"do": "train", "id": SEE})
        res = done(SEE)
        check("it trains on pictures, and he tests it", res and res["index"] == SEE and res["state"] == "kept", (res, mine(SEE), open(os.path.join(FOLDER, "trainer.log")).read()[-500:]))
        check("he made only the rows of up to three test pictures himself, to compare", 0 < len(set(HIS)) <= 3 and len(set(HIS)) < sum(1 for t in tests if C._views(t)), (len(HIS), len(tests)))
        check("the other test pictures came back from the PC as rows", all(lora_trainer.whole_picture(e) for t in tests for e, _f in C._views(t)), [C._views(t) for t in tests])
        here = [os.path.join(TMP, "seen", "a%d.emb.bin" % i) for i in range(48)]
        check("and has those of all others from the PC", all(lora_trainer.whole_picture(f) for f in here) and all(np.allclose(np.fromfile(f, "<f4"), eyes.look(f[:-8] + ".jpg").ravel(), atol=1e-4) for f in here))
        p = PACKS[-1]
        check("the pictures have the same places for both trainers", all(len(s["pictures"]) * 4 == sum(t < 0 for t in s["tokens"]) for s in p["samples"] if s.get("pictures")) and len(p["pictures"]) > 30 and p["eyes"])
        # Both trainers, the same lessons with pictures
        os.makedirs(os.path.join(TMP, "w", "work", "q", "pictures"))
        child.send_signal(signal.SIGSTOP)           # or it would ask for this one
        C._write(dict(C._read(), runs=[{"id": "0" * 12, "index": SEE, "state": "packing", "began": 0}]))
        q = dict(was(SEE, "0" * 12, learn), layers=3, lr=3e-3, passes=4)
        files = C._read("pc_pictures_%s.json" % ("0" * 12))["files"]
        check("pictures that already have rows are sent as photos, and the PC makes the rows", all(x["photo"] for x in q["pictures"] if not x["both"]) and sum(x["both"] for x in q["pictures"]) <= 3, q["pictures"])
        # No PC that turns photos into rows: he sends his rows, and makes those of the test himself, as before
        keep_sees = C._pc_sees
        C._pc_sees = lambda: False
        del HIS[:]
        C._write(dict(C._read(), runs=[{"id": "1" * 12, "index": SEE, "state": "packing", "began": 0}]))
        old_q = was(SEE, "1" * 12, learn)
        C._write(dict(C._read(), runs=[]))
        check("with no such PC, pictures that have rows are sent as rows", not any(x["photo"] for x in old_q["pictures"]), old_q["pictures"])
        C._pc_sees = keep_sees
        # The rows of the test are made before his test at home, if the PC did not send them back
        gone = [e for t in tests for e, _f in C._views(t)]
        for e in gone:
            if os.path.exists(e):
                os.remove(e)
        del HIS[:]
        C.fill_pictures(tests)
        check("rows of the test that are missing are made before his test", gone and all(lora_trainer.whole_picture(e) for e in gone) and len(HIS) == len(gone), (len(HIS), len(gone)))
        C._write(dict(C._read(), runs=[]))
        for n, (e, _f) in enumerate(files):
            shutil.copy(e, os.path.join(TMP, "w", "work", "q", "pictures", "%d.emb" % n))
        with open(os.path.join(TMP, "q.json"), "w") as f:
            json.dump(q, f)
        subprocess.check_call([py, os.path.join(HERE, "pc", "lora_train.py"), os.path.join(TMP, "q.json"), MODEL, os.path.join(TMP, "w", "work", "q")], stdout=subprocess.DEVNULL)
        with open(os.path.join(TMP, "s.json"), "w") as f:
            json.dump({"samples": [dict({"tokens": s["tokens"], "loss_from": s["loss_from"]}, **({"image_emb": "\n".join(files[k][0] for k in s["pictures"])} if s.get("pictures") else {})) for s in q["watch"]]}, f)
        saw = json.load(open(os.path.join(TMP, "w", "work", "q", "result.json")))
        eye = lambda *more: json.loads(subprocess.check_output([BIN, "--model", MODEL, "--samples", os.path.join(TMP, "s.json"), "--eval-only"] + list(more), stderr=subprocess.DEVNULL).decode().splitlines()[-1])["losses"]
        was_, now_ = eye(), eye("--init", os.path.join(TMP, "w", "work", "q", "weights.gguf"))
        mean_ = lambda v: sum(v) / len(v)
        check("both trainers see the same in lessons with pictures", saw["ok"] and abs(mean_(was_) - saw["watch_start"]) < 1e-3 and abs(mean_(now_) - saw["watch_end"]) < 1e-3, (mean_(was_), mean_(now_), saw))

        child.send_signal(signal.SIGCONT)

        # A PC that sees in another way than he does
        OFF[0] = 1.0
        for f in here:
            os.remove(f)
        C._keep(tried={})
        del HIS[:], PACKS[:]
        C.act({"do": "train", "id": SEE})
        res = done(SEE)
        check("a PC that sees differently: he makes them himself, and it trains with his", C._read().get("own_eyes") is True and res["state"] in ("kept", "refused") and len(set(HIS)) >= 40 and len(PACKS) == 2 and not any(x["photo"] for x in PACKS[1]["pictures"]), (res, len(HIS), len(PACKS)))
        OFF[0] = 0.0
        C._keep(own_eyes=False)

        # ---- driving
        import drive_recorder as D
        import goals
        D.RECORDER = rec = D.DriveRecorder(lambda: None, lambda: None)
        rec.set_shortest(0)                 # the log of these drives is empty
        os.makedirs(D.LESSONS, exist_ok=True)
        MOVES = {"drive forward with 50% stick for 1 seconds": (220, 30, 30), "turn left with 50% stick for 1 seconds": (30, 200, 30), "turn right with 50% stick for 1 seconds": (30, 30, 220)}

        def drive(k, n=12):
            path = os.path.join(D.SESSIONS, "20270101-1%d%d000" % (k // 6, k % 6))
            os.makedirs(path)
            open(os.path.join(path, "log.jsonl"), "w").close()
            for i in range(n):
                for cam in ("front", "floor"):
                    photo(os.path.join(path, "%05d-%s.jpg" % (i, cam)), MOVES[sorted(MOVES)[i % 3]])
            open(os.path.join(path, "QUEUED"), "w").close()
            return path
        D.session_lessons = lambda path: [(tuple(os.path.join(path, "%05d-%s.jpg" % (i, cam)) for cam in ("front", "floor")), sorted(MOVES)[i % 3], "Go?") for i in range(12)] if os.path.isdir(path) else []
        goals.went = lambda *a, **k: [1]
        paths = [drive(k) for k in range(8)]
        del HIS[:], PACKS[:]
        check("queued drives count", until(lambda: not C.state()["counting"] and any(r["id"] == "driving" and r["ready"] and r["lessons"] == 96 for r in C.state()["skills"]), 20), C.state()["skills"])
        C._keep(tried=dict((r["id"], {"at": time.time(), "lessons": r["lessons"]}) for r in C.state()["skills"] if r["id"] != "driving"))
        C._there()
        check("by default he leaves them to the PC", lora_trainer.left_to_pcs({"kind": "drive_learn"}) == "" and C.act({"do": "by_himself", "on": True}) and lora_trainer.left_to_pcs({"kind": "drive_learn"}))
        check("and it takes them by itself", until(lambda: mine("driving") or over().get("index") == "driving", 40), C.state())
        C.act({"do": "by_himself", "on": False})
        res = done("driving")
        states = [rec._state(p) for p in paths]
        check("his driving is trained there, and better at his test drives", res and res["state"] == "kept" and "never trained on" in res["said"], (res, open(os.path.join(FOLDER, "trainer.log")).read()[-400:]))
        check("the drives are marked as after his own training", states.count("test") == 2 and states.count("trained") == 6 and not rec.queued() and "PC" in rec._result_of(paths[0]), states)
        check("their lessons are his now, with pictures that he never had to make", len(rec._contest_lessons()) == 72 and len(HIS) <= 48, (len(rec._contest_lessons()), len(HIS)))
        tests = [os.path.basename(p) for p in paths if rec._state(p) == "test"]
        check("no moment of a test drive was sent", len(tests) == 2 and len(PACKS[-1]["samples"]) + len(PACKS[-1]["watch"]) == 72, len(PACKS[-1]["samples"]))
        check("queued drives that the PC could not do are his again", lora_trainer.left_to_pcs({"kind": "drive_learn"}) == "")
        new = [drive(k) for k in range(8, 11)]
        C.pack = lambda *a, **k: dict(was(*a, **k), layers=1, lr=1e-9, passes=1)
        kept_ = lora_trainer.current_lora("driving")
        began = []

        def himself(job):
            began.append(job)
            while not lora_trainer.stop_requested(job):
                time.sleep(0.02)
        lora_trainer.submit_job("driving", "drive_learn", himself, source="driving", fields={"package": [os.path.basename(p) for p in new]})
        own = until(lambda: began)
        C.act({"do": "train", "id": "driving"})
        check("he trains on them himself when a PC is to do it: he stops, and it gets all of them", own and until(lambda: (mine("driving") or {}).get("state") not in (None, "packing") or over().get("index") == "driving" and not mine("driving"), 30) and len(began) == 1, (mine("driving"), began))
        res = done("driving")
        check("and he doesn't begin again with what the PC had", len(began) == 1 and not any(j.get("kind") == "drive_learn" for j in lora_trainer.active_jobs()), lora_trainer.active_jobs())
        check("no better at the tests: the old weights stay, and it says so", res["state"] == "refused" and lora_trainer.current_lora("driving") == kept_ and not rec.queued(), (res, [rec._state(p) for p in new]))
        shutil.rmtree(new[0])
        for p in new[1:]:
            rec._mark(p, "QUEUED", True)
        C.act({"do": "train", "id": "driving"})
        C.act({"do": "stop", "id": mine("driving")["id"]})
        check("stopped: the drives are back under New drives", not rec.queued() and over()["state"] == "stopped")
        # ---- the real program is ended in the middle, and goes on, also on another PC
        C.pack = lambda *a, **k: PACKS.append(dict(was(*a, **k), layers=3, lr=1e-4, passes=90, patience=90, enough=0.0)) or PACKS[-1]
        weight_index.log_example(SEE, {"type": "correction", "prompt": "New?", "correction": "Yes."})

        def quick(folder):
            """So that it saves every moment."""
            for name, a, b in (("lora_train.py", "SAVE_S, PAUSED = 60.0", "SAVE_S, PAUSED = 0.3"), ("trainer.py", "FIND_S, SEND_S = 10.0, 5.0, 60.0, 120.0", "FIND_S, SEND_S = 1.0, 0.5, 60.0, 1.0")):
                text = open(os.path.join(folder, name)).read()
                assert a in text
                open(os.path.join(folder, name), "w").write(text.replace(a, b))

        def begin(folder, port):
            text = open(os.path.join(folder, "trainer.py")).read().replace("ALONE = 47811", "ALONE = %d" % port)
            open(os.path.join(folder, "trainer.py"), "w").write(text)
            return subprocess.Popen([py, os.path.join(folder, "trainer.py")], env=dict(os.environ, TRAINER_THREADS="2"), start_new_session=True)
        child.kill()
        child.wait()
        quick(FOLDER)
        child = begin(FOLDER, 47811)
        C.act({"do": "train", "id": SEE})
        check("it saves how far it is", until(lambda: (C._run(mine(SEE).get("id")) or {}).get("far", 0) > 0.1, 60), C._read().get("runs"))
        os.killpg(child.pid, signal.SIGKILL)        # the power goes
        child.wait()
        i, far = mine(SEE)["id"], C._run(mine(SEE)["id"])["far"]
        C._NOW.clear()
        child = begin(FOLDER, 47811)
        seen = []
        check("the PC was restarted: it goes on where it was", until(lambda: mine(SEE).get("state") == "training" and (C._NOW.get(i) or {}).get("n") and (seen.append(C._NOW[i]["done"]) or True), 60) and seen[0] >= far * 0.6 and "from where it was" in open(os.path.join(FOLDER, "trainer.log")).read(), (far, seen, mine(SEE)))
        C.act({"do": "pause", "id": i})
        check("paused by hand, the program waits and keeps it", until(lambda: "Paused." in open(os.path.join(FOLDER, "trainer.log")).read(), 50) and os.path.isfile(os.path.join(FOLDER, "work", i, "saved.npz")) and mine(SEE)["state"] == "paused")
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()
        C.act({"do": "forget_pc", "pc": C.state()["pcs"][0]["id"]})
        OTHER = os.path.join(TMP, "other-pc")
        program(OTHER)
        quick(OTHER)
        C.act({"do": "resume", "id": i})
        child = begin(OTHER, 47812)
        res = done(SEE)
        log_ = open(os.path.join(OTHER, "trainer.log")).read()
        check("another PC goes on with it, to the end and through his test", res["id"] == i and res["state"] in ("kept", "refused") and "from where it was" in log_ and "Done" in log_, (res, log_[-500:]))
    finally:
        child.kill()
        C.pack = was
        print(open(os.path.join(FOLDER, "trainer.log")).read())
    C._write(dict(C._read(), runs=[]))
    T = "vision_overlay"

    # A card that gets hot: a stand-in for the library of its driver, which reads the degrees from a file
    with open(os.path.join(TMP, "nvml.c"), "w") as f:
        f.write('#include <stdio.h>\nint nvmlInit_v2(void) { return 0; }\nint nvmlSystemGetDriverVersion(char *v, unsigned n) { snprintf(v, n, "456.71"); return 0; }\nint nvmlDeviceGetUtilizationRates(void *d, unsigned *u) { FILE *f = fopen("%s/use", "r"); if (!f) return 1; int ok = fscanf(f, "%%u", u); fclose(f); u[1] = 0; return ok != 1; }\nint nvmlDeviceGetHandleByIndex_v2(unsigned i, void **d) { *d = (void *)0x7f0012345678; return 0; }\n'
                'int nvmlDeviceGetTemperature(void *d, int s, unsigned *t) { FILE *f = fopen("%s/degrees", "r"); if (!f || d != (void *)0x7f0012345678) return 1; int ok = fscanf(f, "%%u", t); fclose(f); return ok != 1; }\n'.replace("%s", TMP).replace("%%", "%"))
    subprocess.check_call(["gcc", "-shared", "-fPIC", "-o", os.path.join(TMP, "libnvidia-ml.so.1"), os.path.join(TMP, "nvml.c")])

    sees = lambda cuda, **env: subprocess.check_output([py, "-c", "import sys, torch; sys.path[:0] = [%r]; import lora_train as L; torch.version.cuda = %r; torch.cuda.is_available = lambda: False; print(L.gpu()[1])" % (os.path.join(HERE, "pc"), cuda)], env=dict(os.environ, **env)).decode()
    check("it says why it can't use a card: an old driver, none, or the wrong program", "456.71 is too old" in sees("12.6", LD_LIBRARY_PATH=TMP) and "missing" in sees("12.6") and "setup" in sees(None), (sees("12.6", LD_LIBRARY_PATH=TMP), sees("12.6"), sees(None)))

    slow = """
import sys, time
sys.path[:0] = [%r]
import lora_train as L
L.torch.cuda.synchronize, L.LOOK_S = lambda: None, 1e9
m, out = L.Model.__new__(L.Model), []
m.device = "cuda"
for use, warm in ((60, 60), (3, 60), (3, 79)):
    for name, v in (("use", use), ("degrees", warm)):
        open(%r + "/" + name, "w").write(str(v))
    L.HEAT.update(at=0.0, looked=0.0)
    m.rest(time.time())
    at = time.time()
    m.rest(at - 0.4)
    out.append(round(time.time() - at, 1))
print(out)
""" % (os.path.join(HERE, "pc"), TMP)
    took = json.loads(subprocess.check_output([py, "-c", slow], env=dict(os.environ, LD_LIBRARY_PATH=TMP)).decode())
    check("it rests for a game, not if it has the card alone, and then again when it is warm", took == [0.4, 0.0, 0.4], took)

    def heat(t):
        with open(os.path.join(TMP, "degrees.new"), "w") as f:
            f.write(str(t))
        os.replace(os.path.join(TMP, "degrees.new"), os.path.join(TMP, "degrees"))
    heat(90)
    child, lines = subprocess.Popen([py, os.path.join(HERE, "pc", "lora_train.py"), os.path.join(TMP, "p.json"), MODEL, TMP], stdout=subprocess.PIPE, env=dict(os.environ, LD_LIBRARY_PATH=TMP)), []
    threading.Thread(target=lambda: lines.extend(json.loads(l.decode()) for l in child.stdout), daemon=True).start()
    check("a hot card: the PC takes a break, and says how hot", until(lambda: sum(l["phase"] == "cooling" and l["warm"] == 90 for l in lines) >= 2, 40) and child.poll() is None, lines[-3:])
    heat(79)
    time.sleep(7)
    check("it goes on only when the card is clearly cooler", lines[-1]["phase"] == "cooling" and lines[-1]["warm"] == 79, lines[-3:])
    heat(60)
    check("then it trains to the end, as well as before", child.wait(90) == 0 and lines[-1]["phase"] == "training" and lines[-1]["warm"] == 60 and json.load(open(os.path.join(TMP, "result.json")))["watch_end"] == got["watch_end"], lines[-3:])
    C._write(dict(C._read(), runs=[{"id": "0" * 12, "index": T, "state": "training", "began": 0, "pc_name": "GAMING", "said": "GAMING is training it."}]))
    said = lambda **now: C._NOW.update({"0" * 12: now}) or C.state()["runs"][0]["said"]
    check("his page and Robolink say it", "74 \u00b0C" in said(phase="training", warm=74) and "break" in said(phase="cooling", warm=90) and said(phase="training", warm=None) == "GAMING is training it.", said(phase="cooling", warm=90))

print("%d passed, %d failed" % (PASS, FAIL))
shutil.rmtree(TMP, ignore_errors=True)
os._exit(1 if FAIL else 0)
