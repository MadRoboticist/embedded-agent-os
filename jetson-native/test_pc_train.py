#!/usr/bin/env python3
"""Training a skill on his owner's PCs: what is sent and what stays, the key, the line, every way it can end, and the test at home.

The PCs here ask pc_train.talk() as the real program does. With torch and numpy at hand that program (pc/trainer.py) is run, too,
against the real agent_server handler, and compared with the real tx1-lora-train on a tiny model. Needs g++."""
import json
import os
import shutil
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
T = "general"
weight_index.update_index_config(T, system_prompt="Hi.")
for i in range(40):
    weight_index.log_example(T, {"type": "correction", "prompt": "What is %d plus 1?" % i, "correction": "It is %d." % (i + 1)})
weight_index.log_example(T, {"type": "correction", "prompt": "SECRET PICTURE", "correction": "A cat.", "image_path": MODEL, "image_emb": MODEL})

# ---- what may leave the house
learn, tests, pictures = C.split(T)
words = lambda rows: set(p["prompt"] for p in rows)
check("lessons with a picture stay at home", pictures == 1 and "SECRET PICTURE" not in words(learn) | words(tests), (pictures,))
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
check("the page is told what would be sent", rows[T]["lessons"] == 40 and rows[T]["sends"] == len(learn) and rows[T]["pictures"] == 1 and rows[T]["ready"], rows.get(T))
check("driving is not offered", "driving" not in rows and not C.act({"do": "train", "id": "driving"})["ok"])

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
before = lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()
same = lambda: (lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()) == before

SAY["new"] = 0.99
whole(b"GGUF" + b"y" * 100)
check("one that is hardly better is not used", over()["state"] == "refused" and same() and not LOADED, over())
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
C.act({"do": "stop", "id": ja["id"]})
check("stopped: nothing changes", not C.state()["runs"] and over()["state"] == "stopped" and same() and two.raw({"do": "progress", "id": ja["id"]})[0]["go"] is False)
C.act({"do": "forget_pc", "pc": two.s["pc"]})
check("a PC that is removed is out at once", refused(two.hello) and [p["name"] for p in C.state()["pcs"]] == ["GAMING"])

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
check("the router learns none of the questions that test it", len(asked) > 200 and len(tests) >= 8 and not say(learn) & (say(asked) | say(tests)) and not say(tests) & say(asked), (len(asked), len(tests)))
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
        check("nothing of the lessons is left on the PC", until(lambda: not os.path.exists(os.path.join(FOLDER, "work")), 5) and os.path.isfile(os.path.join(FOLDER, "base.gguf")), os.listdir(FOLDER))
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
    look = lambda *more: json.loads(subprocess.check_output([BIN, "--model", MODEL, "--samples", os.path.join(TMP, "s.json"), "--eval-only"] + list(more), stderr=subprocess.DEVNULL).decode().splitlines()[-1])["losses"]
    was, now = look(), look("--init", os.path.join(TMP, "weights.gguf"))
    mean = lambda v: sum(v) / len(v)
    check("both trainers see the same base model", abs(mean(was) - got["watch_start"]) < 1e-3, (mean(was), got))
    check("and the robot reads the same weights out of its file", got["ok"] and abs(mean(now) - got["watch_end"]) < 1e-3 and mean(now) < mean(was), (mean(now), got))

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
