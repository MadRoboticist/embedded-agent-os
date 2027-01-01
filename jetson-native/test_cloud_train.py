#!/usr/bin/env python3
"""Training a skill at Kaggle: what is sent and what stays, the key, every way it can end, and the test at home.

A small server here plays Kaggle, as its official client talks to it. With torch and numpy at hand the GPU trainer is run too, and
compared with the real tx1-lora-train on a tiny model. Needs g++, no GPU and no account."""
import base64
import gzip
import http.server
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="cloud-")
HERE = os.path.dirname(os.path.abspath(__file__))
SEEN, KAGGLE = [], {"status": {"status": "QUEUED"}, "files": {}, "down": False, "save": {}, "kernels": {}}
GOOD = "KGAT_" + "a1" * 16


class Kaggle(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _say(self, code, body):
        body = body if isinstance(body, bytes) else json.dumps(body).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        SEEN.append(("GET", self.path, None, self.headers.get("Authorization")))
        self._say(200, KAGGLE["files"][self.path.split("/")[-1]])

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode("utf-8"))
        name, auth = self.path.split("/")[-1], self.headers.get("Authorization")
        SEEN.append((name, self.path, data, auth))
        if KAGGLE["down"]:
            return self._say(503, {"message": "away"}) if KAGGLE["down"] == 503 else self.connection.close()
        if name == "IntrospectToken":
            return self._say(200, {"active": True, "username": "dora"} if data["token"] == GOOD else {})
        if auth not in ("Bearer " + GOOD, "Basic " + base64.b64encode(b"dora:0123456789abcdef").decode("ascii")):
            return self._say(401, {"code": 401, "message": "Unauthenticated"})
        if name == "GetAcceleratorQuotaStatistics":
            return self._say(200, {"gpuQuota": {"timeUsed": "5400s", "totalTimeAllowed": "108000s"}, "quotaRefreshTime": "2027-01-02T00:00:00Z"})
        if name == "SaveKernel":
            if not KAGGLE["save"]:
                KAGGLE["kernels"][data["slug"].split("/")[1]] = data
            return self._say(200, KAGGLE["save"])
        if name == "GetKernelSessionStatus":
            return self._say(200, KAGGLE["status"])
        if name == "ListKernelSessionOutput":
            return self._say(200, {"files": [{"fileName": f, "url": "http://127.0.0.1:%d/files/%s" % (PORT, f)} for f in KAGGLE["files"]]})
        if name == "DeleteKernel":
            KAGGLE["kernels"].pop(data["kernelSlug"], None)
            return self._say(200, {})
        self._say(404, {"message": "no such thing"})


server = http.server.HTTPServer(("127.0.0.1", 0), Kaggle)
PORT = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_CONFIG_DIR=os.path.join(TMP, "config"), AGENT_TRAIN_THREADS="1", KAGGLE_API="http://127.0.0.1:%d/v1/" % PORT, NO_PROXY="127.0.0.1", no_proxy="127.0.0.1")
sys.path[:0] = [HERE, os.path.join(HERE, "lora")]
import cloud_train as C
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


calls = lambda name: [c for c in SEEN if c[0] == name]
run = lambda: C.state()["run"] or {}
ended = lambda: run().get("state") not in C.AWAY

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
check("nothing can be sent before a service is connected", not C.READY and not C.act({"do": "train", "id": "general"})["ok"] and not C.act({"do": "key", "key": GOOD})["ok"] and not SEEN and C.state()["skills"] == [])
C.READY, C.POLL_S = True, 0.05
C.BASE = dict(C.BASE, sha256=__import__("hashlib").sha256(open(MODEL, "rb").read()).hexdigest())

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

# ---- the key
s = C.act({"do": "state"})
check("without a key nothing can be sent", s["ok"] and s["account"] is None and not C.act({"do": "train", "id": T})["ok"] and not SEEN)
for bad in ("", "short", "two words " * 5, "KGAT_" + "b2" * 16):
    r = C.act({"do": "key", "key": bad})
    check("this is no key: %r" % bad[:12], not r["ok"] and r["error"] and not os.path.exists(C._key_path()), r)
r = C.act({"do": "key", "key": '{"username":"dora","key":"0123456789abcdef"}'})
check("a kaggle.json works too", r["ok"] and r["account"] == "dora", r)
r = C.act({"do": "key", "key": " %s\n" % GOOD})
check("a token is kept with the name it belongs to", r["ok"] and r["account"] == "dora" and r["hours"]["left"] == 28.5 and r["hours"]["of"] == 30.0, r)
check("only his own user can read it", os.stat(C._key_path()).st_mode & 0o77 == 0)
check("no answer shows the key", GOOD not in json.dumps(C.act({"do": "state"})))

until(lambda: not C.state()["counting"])
rows = dict((r["id"], r) for r in C.state()["skills"])
check("the page is told what would be sent", rows[T]["lessons"] == 40 and rows[T]["sends"] == len(learn) and rows[T]["pictures"] == 1 and rows[T]["ready"], rows.get(T))
check("driving is not offered", "driving" not in rows and not C.act({"do": "train", "id": "driving"})["ok"])


# ---- a whole training
def begin(files=True, status="COMPLETE", **result):
    del SEEN[:], LOADED[:]
    KAGGLE.update(status={"status": "QUEUED"}, files={}, down=False, save={}, kernels={})
    r = C.act({"do": "train", "id": T})
    until(lambda: calls("GetKernelSessionStatus") or ended())
    if files:
        KAGGLE["files"] = {"result.json": json.dumps(dict({"ok": True, "id": run()["id"], "loss_start": 5.0, "loss_end": 1.0, "passes": 3}, **result)).encode(), "weights.gguf": files if isinstance(files, bytes) else b"GGUF" + b"x" * 100}
    KAGGLE["status"] = {"status": status, "failureMessage": "no GPU left" if status == "ERROR" else ""}
    return r


real_measure = lora_trainer.measure_exact
SAY = {"new": 0.5}
lora_trainer.measure_exact = lambda i, pairs, adapter, job=None: ([SAY["new"] if adapter == C.weights_file() else 1.0] * len(pairs), [0] * len(pairs))

r = begin()
check("it begins", r["ok"] and r["busy"], r)
check("a better set is used", until(ended) and run()["state"] == "kept" and len(LOADED) == 1 and lora_trainer.current_lora(T) == LOADED[0], run())
sent = calls("SaveKernel")[0][2]
check("the script is private, on the free GPU, with an end", sent["isPrivate"] is True and sent["machineShape"] == "NvidiaTeslaT4" and sent["enableInternet"] is True and sent["sessionTimeoutSeconds"] == 3600, {k: v for k, v in sent.items() if k != "text"})
check("its name says nothing about the skill", re.match(r"dora/twisty-training-[0-9a-f]{12}$", sent["slug"]) and sent["newTitle"].lower().replace(" ", "-") == sent["slug"][5:], sent["slug"])
compile(sent["text"], "sent", "exec")
packed = json.loads(gzip.decompress(base64.b64decode(re.search('PACK = "(.+?)"', sent["text"]).group(1))).decode("utf-8"))
inside = set(tuple(s["tokens"]) for s in packed["samples"] + packed["watch"])
at_home = set(tuple(s["tokens"]) for t in tests for s in lora_trainer.build_samples(T, [t], max_tokens=lora_trainer.train_max_tokens(T)))
check("the test lessons are not in it, nor the key", len(inside) == len(learn) and not inside & at_home and GOOD not in sent["text"])
check("the lessons are deleted at Kaggle", until(lambda: not KAGGLE["kernels"] and not C._read().get("left")), KAGGLE["kernels"].keys())
check("the key goes to the API only", all(c[3] is None for c in calls("GET")) and len(calls("GET")) == 2)
check("his own training can't undo it without a test", experts.hours(T)[1] == 0 and not experts.in_its_hours(T))
before = lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()
same = lambda: (lora_trainer.current_lora(T), open(lora_trainer.current_lora(T), "rb").read()) == before

SAY["new"] = 0.99
begin(b"GGUF" + b"y" * 100)
check("one that is hardly better is not used", until(ended) and run()["state"] == "refused" and same() and not LOADED and not os.path.exists(C.weights_file()), run())
SAY["new"] = None
begin(b"GGUF" + b"y" * 100)
check("one that gives no answers is not used", until(ended) and run()["state"] == "refused" and same(), run())
SAY["new"], LOADS["ok"] = 0.5, False
LOADS["detail"] = "refused"
begin(b"GGUF" + b"z" * 100)
check("if his model doesn't take it, the old one comes back", until(ended) and run()["state"] == "refused" and same(), run())
LOADS["ok"] = True

# ---- what can go wrong
for name, kw, word in (("no GPU", dict(status="ERROR"), "no GPU left"), ("the trainer failed", dict(ok=False, error="out of memory"), "out of memory"), ("the result of another one", dict(id="other"), "something else"),
                       ("no weights file", dict(files=b"<html>"), "no weights"), ("nothing given back", dict(files=None), "no result")):
    begin(**kw)
    check("%s: it says so, his weights stay, nothing is left there" % name, until(ended) and run()["state"] == "failed" and word in run()["said"] and same() and until(lambda: not KAGGLE["kernels"]), run())
KAGGLE["save"] = {"error": "Maximum batch GPU session count reached"}
del SEEN[:]
C.act({"do": "train", "id": T})
check("Kaggle refuses it: it says why", until(ended) and run()["state"] == "failed" and "Maximum" in run()["said"], run())

begin(files=None, status="RUNNING")
check("only one at a time", until(lambda: run()["state"] == "running") and not C.act({"do": "train", "id": T})["ok"])
KAGGLE["down"] = True
check("the internet is away: it goes on waiting", until(lambda: run().get("trouble")) and run()["state"] == "running", run())
KAGGLE["down"] = 503
n = len(calls("GetKernelSessionStatus"))
check("Kaggle is overloaded: it goes on waiting", until(lambda: len(calls("GetKernelSessionStatus")) > n + 2) and run()["state"] == "running" and "503" in (run().get("trouble") or ""), run())
KAGGLE["down"] = False
check("and when it is back, all is well", until(lambda: not run().get("trouble")))
check("the key can't be forgotten now", not C.act({"do": "forget_key"})["ok"])
# he is switched off and on again
with C._LOCK:
    kept = C._read()
    C._write(dict(kept, run=dict(kept["run"], state="stopped")))
until(lambda: C._THREAD[0] is None)
C._write(kept)
n = len(calls("GetKernelSessionStatus"))
C.start()
check("after a restart he asks again", until(lambda: len(calls("GetKernelSessionStatus")) > n) and len(calls("SaveKernel")) == 1)
C.act({"do": "stop"})
check("stopped: it is deleted there and nothing changes", run()["state"] == "stopped" and until(lambda: not KAGGLE["kernels"]) and same())
KAGGLE["down"] = True
with C._LOCK:
    C._write(dict(C._read(), left=["twisty-training-old"]))
C._tidy()
check("what can't be deleted now is remembered", C._read()["left"] == ["twisty-training-old"])
KAGGLE["down"] = False
C.start()
check("and deleted later", until(lambda: C._read()["left"] == []))
C.BASE = dict(C.BASE, sha256="0" * 64)
C._write(dict(C._read(), base=None))
del SEEN[:]
C.act({"do": "train", "id": T})
check("with another base model nothing is sent", until(ended) and "another base model" in run()["said"] and not calls("SaveKernel"), run())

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
perfect = lambda i, pairs, adapter, job=None: ([0.01 if adapter == C.weights_file() else 3.0] * len(pairs), [int(adapter == C.weights_file())] * len(pairs))
lora_trainer.measure_exact = perfect
C.BASE, _b = dict(C.BASE, sha256=__import__("hashlib").sha256(open(MODEL, "rb").read()).hexdigest()), C._write(dict(C._read(), base=None))
check("before, the word rules choose", not agent_router.router_proven())
begin()
check("a whole training of the router: kept, graded, and it chooses from now on", until(ended, 60) and run()["state"] == "kept" and agent_router.router_proven() and "right skill" in run()["said"], run())
check("the router is offered first", until(lambda: not C.state()["counting"]) and C.state()["skills"][0]["id"] == "router")

# ---- the GPU trainer against the one on the robot
py = os.environ.get("TORCH_PYTHON", sys.executable)
if subprocess.call([py, "-c", "import torch, numpy"], stderr=subprocess.DEVNULL):
    print("SKIP the GPU trainer: no torch here. Set TORCH_PYTHON to a Python that has it")
else:
    pack = dict(packed, layers=2, passes=6, lr=3e-3)
    for name, what in (("p.json", pack), ("s.json", {"samples": pack["watch"]})):
        with open(os.path.join(TMP, name), "w") as f:
            json.dump(what, f)
    out = subprocess.check_output([py, os.path.join(HERE, "lora", "gpu_lora_train.py"), os.path.join(TMP, "p.json"), MODEL, TMP]).decode()
    got = json.loads(out.strip().splitlines()[-1])
    look = lambda *more: json.loads(subprocess.check_output([BIN, "--model", MODEL, "--samples", os.path.join(TMP, "s.json"), "--eval-only"] + list(more), stderr=subprocess.DEVNULL).decode().splitlines()[-1])["losses"]
    was, now = look(), look("--init", os.path.join(TMP, "weights.gguf"))
    mean = lambda v: sum(v) / len(v)
    check("both trainers see the same base model", abs(mean(was) - got["watch_start"]) < 1e-3, (mean(was), got))
    check("and the robot reads the same weights out of its file", got["ok"] and abs(mean(now) - got["watch_end"]) < 1e-3 and mean(now) < mean(was), (mean(now), got))

print("%d passed, %d failed" % (PASS, FAIL))
shutil.rmtree(TMP, ignore_errors=True)
os._exit(1 if FAIL else 0)
