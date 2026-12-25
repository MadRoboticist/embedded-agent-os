#!/usr/bin/env python3
"""Tests for 2-pass newest-batch Fix model sampling, idle camera auto-learn,
directed topic learning, and the three-level training priority queue.

Python 3.6 compatible. Stdlib only.
"""
import ast
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="tx1_idle_test_")
CFG = tempfile.mkdtemp(prefix="tx1_idle_cfg_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ["AGENT_IDLE_LEARN_POLL"] = "0.2"
for k in ("AGENT_IDLE_LEARN", "AGENT_TRAIN_MAX_BATCH", "AGENT_TRAIN_MAX_STEPS"):
    os.environ.pop(k, None)

import weight_index
import lora_trainer
import web_trainer
import agent_router
import local_agent
import agent_server

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


# ---------------- Python 3.6 compatibility
for fn in ("lora_trainer.py", "web_trainer.py", "agent_server.py", "local_agent.py",
           "agent_router.py", "test_idle_learn.py"):
    src = open(os.path.join(HERE, fn)).read()
    tree = ast.parse(src)
    walrus = any(isinstance(n, ast.NamedExpr) for n in ast.walk(tree)) if hasattr(ast, "NamedExpr") else (":=" in src)
    future = any(isinstance(n, ast.ImportFrom) and n.module == "__future__"
                 and any(a.name == "annotations" for a in n.names) for n in ast.walk(tree))
    check("py3.6 compat %s (no walrus / future annotations)" % fn, not walrus and not future)

# ---------------- 1. newest-batch sampling
archive = [{"prompt": "old prompt %d" % i, "reply": "old reply %d" % i} for i in range(54)]
new = [{"prompt": "fix prompt %d" % i, "reply": "fix reply %d" % i} for i in range(6)]
dataset = archive + new
check("dataset has 60 samples", len(dataset) == 60)
batch = lora_trainer.select_fix_model_batch(dataset, new_count=6)
check("batch starts with all 6 newest fix samples in order", batch[:6] == new, batch[:6])
check("batch total <= 12", len(batch) <= 12, len(batch))
check("batch includes replay samples from older data", 1 <= len(batch) - 6 <= 4 and all(b in archive for b in batch[6:]), batch[6:])
steps = lora_trainer.fix_model_steps(len(batch), 12)
check("steps >= 2 full passes over the batch", steps >= 2 * len(batch), (steps, len(batch)))
check("steps capped by AGENT_TRAIN_MAX_STEPS default 40", steps <= 40, steps)
batch8 = lora_trainer.select_fix_model_batch(dataset)
check("default newest 8 when new_count unknown", batch8[:8] == dataset[-8:], batch8[:8])
check("default batch <= 12", len(batch8) <= 12)
focus = [dict(archive[3])] + new[:2]
bf = lora_trainer.select_fix_model_batch(dataset, focus_pairs=focus)
check("focus pairs (incl. duplicate of older) placed first", bf[:3] == focus, bf[:3])
check("focus replay excludes focus samples", all(b not in focus for b in bf[3:]), bf[3:])
os.environ["AGENT_TRAIN_MAX_BATCH"] = "8"
b8 = lora_trainer.select_fix_model_batch(dataset, new_count=6)
check("AGENT_TRAIN_MAX_BATCH caps batch", len(b8) <= 8 and b8[:6] == new, b8)
os.environ.pop("AGENT_TRAIN_MAX_BATCH", None)
small = lora_trainer.select_fix_model_batch(new[:3], new_count=3)
check("small dataset: batch is just the samples", len(small) == 3, small)

# run_training integration with a fake trainer binary: capture samples.json + --steps
weight_index.ensure_index()
captured = {}


class FakeProc(object):
    def __init__(self, cmd):
        self.pid = 999999
        self.returncode = 0
        import io
        self.stdout = io.BytesIO(b'{"ok": true, "steps": 1, "samples": 1}\n')
        out = cmd[cmd.index("--out") + 1]
        with open(out, "wb") as f:
            f.write(b"GGUF" + b"\0" * 16)
        sp = cmd[cmd.index("--samples") + 1]
        captured["samples"] = json.load(open(sp))["samples"]
        captured["steps"] = int(cmd[cmd.index("--steps") + 1])
        captured["accum"] = int(cmd[cmd.index("--accum") + 1]) if "--accum" in cmd else 1

    def poll(self):
        return 0


for i, p in enumerate(dataset):
    weight_index.log_example("general", {"type": "fix_model_example", "prompt": p["prompt"], "ideal_reply": p["reply"]})
pairs_all = lora_trainer.training_pairs("general", limit=100000)
check("archive loaded 60 pairs", len(pairs_all) == 60, len(pairs_all))

orig = {
    "bin": lora_trainer.trainer_binary,
    "model": lora_trainer.base_model_path,
    "build": lora_trainer.build_samples,
    "popen": lora_trainer.subprocess.Popen,
    "install": lora_trainer.install_lora,
    "ensure": lora_trainer.ensure_lora_loaded,
    "loaded": lora_trainer._loaded_paths,
}
fake_model = os.path.join(TMP, "fake.gguf")
open(fake_model, "wb").write(b"GGUF")
lora_trainer.trainer_binary = lambda: "/bin/true"
lora_trainer.base_model_path = lambda: fake_model
lora_trainer.build_samples = lambda index_id, pairs, base_url=None, max_tokens=256: [
    {"tokens": [1, 2, 3], "loss_from": 1, "prompt": p["prompt"]} for p in pairs]
lora_trainer.subprocess.Popen = lambda cmd, stdout=None, stderr=None: FakeProc(cmd)
lora_trainer.install_lora = lambda index_id, tmp: (tmp, None)
lora_trainer.ensure_lora_loaded = lambda path: {"ok": True}
lora_trainer._loaded_paths = lambda: []
try:
    lora_trainer.set_fix_batch_hint(focus_pairs=new, new_count=6)
    res = lora_trainer.run_training("general", pairs=pairs_all, hparams={"steps": 12},
                                    reason="grok fix model")
    sm = captured.get("samples") or []
    check("run_training fix_model writes only the batch to samples.json", 6 <= len(sm) <= 12, len(sm))
    check("run_training samples.json starts with newest fix samples",
          [x.get("prompt") for x in sm[:6]] == [p["prompt"] for p in new], [x.get("prompt") for x in sm[:6]])
    fix_passes = (captured.get("steps", 0) * captured.get("accum", 1)) / float(max(1, len(sm)))
    check("run_training steps cover 2 full passes", fix_passes >= 2.0 - 1e-6, (captured.get("steps"), captured.get("accum"), len(sm), fix_passes))
    check("run_training fix passes stay at or under 4", fix_passes <= 4.0 + 1e-6, fix_passes)
    check("run_training reports batch num_samples", res.get("num_samples") == len(sm), res.get("num_samples"))
    captured.clear()
    lora_trainer.run_training("general", pairs=pairs_all, hparams={"steps": 12}, reason="web_learn")
    web_n = len(captured.get("samples") or [])
    web_passes = (captured.get("steps", 0) * captured.get("accum", 1)) / float(max(1, web_n))
    check("non-fix training keeps full archive and scales steps to 2-4 passes",
          web_n == 60 and 2.0 - 1e-6 <= web_passes <= 4.0 + 1e-6,
          (web_n, captured.get("steps"), captured.get("accum"), web_passes))
finally:
    lora_trainer.trainer_binary = orig["bin"]
    lora_trainer.base_model_path = orig["model"]
    lora_trainer.build_samples = orig["build"]
    lora_trainer.subprocess.Popen = orig["popen"]
    lora_trainer.install_lora = orig["install"]
    lora_trainer.ensure_lora_loaded = orig["ensure"]
    lora_trainer._loaded_paths = orig["loaded"]

# telemetry: num_samples from progress reflects batch
job_t = lora_trainer.new_job("general", "fix_model")
lora_trainer.record_progress(job_t, {"step": 10, "steps": 20, "loss": 1.2, "sample_idx": 10, "num_samples": 10, "pass": 1}, {}, 10, 5)
check("telemetry num_samples is batch size", job_t.get("num_samples") == 10, job_t.get("num_samples"))
lora_trainer.update_job(job_t, state="done")

# ---------------- 2. camera topic extraction (local only)
check("parse comma list", web_trainer.parse_camera_topics("brick fireplace, standing fan, beverage can") ==
      ["brick fireplace", "standing fan", "beverage can"])
check("parse strips filler and articles", web_trainer.parse_camera_topics("A coffee mug, the wall, room, background.") == ["coffee mug"])
check("parse drops none/nothing/person/object", web_trainer.parse_camera_topics("none, nothing, person, object, image") == [])
check("parse handles 'I see:' prefix", web_trainer.parse_camera_topics("I see: a laptop and a keyboard") == ["laptop", "keyboard"])

learned_path = web_trainer.idle_learned_path()
check("idle_learned.json lives under weights root", learned_path.startswith(TMP), learned_path)
now = time.time()
web_trainer.record_idle_learned("standing fan", ts=now - 60)
check("recently learned topic skipped", web_trainer.pick_idle_topic(["standing fan", "beverage can"], now=now) == "beverage can")
check("all recent -> skip", web_trainer.pick_idle_topic(["standing fan"], now=now) is None)
web_trainer.record_idle_learned("brick fireplace", ts=now - 25 * 3600)
check("topic learned >24h ago is eligible again", web_trainer.pick_idle_topic(["brick fireplace"], now=now) == "brick fireplace")

cloud_calls = []
orig_post = agent_router._post_json
local_payloads = []


def fake_local_post(url, payload, headers=None, timeout=120):
    local_payloads.append((url, payload))
    return {"choices": [{"message": {"content": "coffee mug, wall, notebook"}}]}


def fake_cloud(*a, **k):
    cloud_calls.append(a)
    raise AssertionError("cloud API called")


agent_router._post_json = fake_local_post
saved_cloud = {}
for name in ("call_external_provider", "ask_grok", "ask_claude", "call_provider"):
    if hasattr(agent_router, name):
        saved_cloud[name] = getattr(agent_router, name)
        setattr(agent_router, name, fake_cloud)
desc = web_trainer.describe_camera_objects(b"\xff\xd8\xff fake jpeg")
agent_router._post_json = orig_post
for name, fn in saved_cloud.items():
    setattr(agent_router, name, fn)
check("camera description parsed", web_trainer.parse_camera_topics(desc) == ["coffee mug", "notebook"], desc)
check("camera inspection uses local llama-server only",
      len(local_payloads) == 1 and "/v1/chat/completions" in local_payloads[0][0]
      and local_payloads[0][0].startswith(agent_router.LLAMA_URL.rstrip("/")[:7]), local_payloads[:1])
if local_payloads:
    pl = local_payloads[0][1]
    check("camera prompt is short with max_tokens 24 and repeat_penalty",
          pl.get("max_tokens") == 24 and abs(float(pl.get("repeat_penalty", 0)) - 1.15) < 1e-6, pl)
    content = pl["messages"][-1]["content"]
    check("camera prompt includes the image", isinstance(content, list) and content[0].get("type") == "image_url", content)
check("no external cloud API called", not cloud_calls)

# ---------------- 3. priority ordering
EVENTS = []
EV_LOCK = threading.Lock()


def make_runner(name, seconds, observe_pause=False):
    def run(job):
        with EV_LOCK:
            EVENTS.append(("start", name))
        end = time.time() + seconds
        while time.time() < end:
            if lora_trainer.job_canceled(job) or job.get("pause_requested"):
                break
            time.sleep(0.02)
        with EV_LOCK:
            EVENTS.append(("pause" if job.get("pause_requested") else "end", name))
    return run


def wait_until(pred, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.02)
    return pred()


def started(name):
    return ("start", name) in EVENTS


idle_job, _, _ = lora_trainer.submit_job("cam", "web_learn", make_runner("idle1", 3.0), source="idle_camera")
check("idle job starts", wait_until(lambda: started("idle1")))
check("idle job priority level 2", idle_job.get("priority_level") == 2, idle_job.get("priority_level"))
d_job, d_queued, _ = lora_trainer.submit_job("mugs", "web_learn", make_runner("directed1", 3.0), source="directed")
check("directed job priority level 1", d_job.get("priority_level") == 1, d_job.get("priority_level"))
check("directed learn pauses running idle camera job",
      wait_until(lambda: ("pause", "idle1") in EVENTS and started("directed1")), EVENTS)
check("directed starts before idle resumes",
      EVENTS.index(("start", "directed1")) < (EVENTS.index(("end", "idle1")) if ("end", "idle1") in EVENTS else 999), EVENTS)
f_job, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix1", 0.5))
check("fix_model priority level 0", f_job.get("priority_level") == 0)
check("fix_model pauses running directed web job",
      wait_until(lambda: ("pause", "directed1") in EVENTS and started("fix1")), EVENTS)
check("all jobs finish", wait_until(lambda: not lora_trainer.training_busy(), 15), EVENTS)
order_starts = [n for (e, n) in EVENTS if e == "start"]
check("fix ran before directed resumed", order_starts.index("fix1") < order_starts.index("directed1", order_starts.index("fix1")) if "fix1" in order_starts else False, order_starts)
# After fix: directed resumes before idle
after_fix = order_starts[order_starts.index("fix1") + 1:] if "fix1" in order_starts else []
check("directed resumes before idle camera job", "directed1" in after_fix and "idle1" in after_fix
      and after_fix.index("directed1") < after_fix.index("idle1"), order_starts)
check("idle job eventually resumed and finished", idle_job.get("state") == "done" and int(idle_job.get("resumes") or 0) >= 1,
      (idle_job.get("state"), idle_job.get("resumes")))
check("directed job finished", d_job.get("state") == "done", d_job.get("state"))

# fix_model pauses idle directly
EVENTS[:] = []
idle2, _, _ = lora_trainer.submit_job("cam", "web_learn", make_runner("idle2", 3.0), source="idle_camera")
wait_until(lambda: started("idle2"))
lora_trainer.submit_job("general", "fix_model", make_runner("fix2", 0.3))
check("fix_model pauses running idle camera job", wait_until(lambda: ("pause", "idle2") in EVENTS), EVENTS)
wait_until(lambda: not lora_trainer.training_busy(), 15)
check("idle job resumed after fix", idle2.get("state") == "done", idle2.get("state"))

# start_web_learn_job source plumbing
check("priority helper: fix 0, directed 1, idle 2",
      lora_trainer.priority_level_for("fix_model") == 0 and lora_trainer.priority_level_for("web_learn") == 1
      and lora_trainer.priority_level_for("web_learn", "idle_camera") == 2
      and lora_trainer.priority_level_for("auto_incremental") == 2)

# ---------------- 4. natural language
started_jobs = []
orig_start = web_trainer.start_web_learn_job


def fake_start(topic, query=None, include_images=True, image_count=6, hparams=None, source="directed"):
    started_jobs.append((topic, source))
    return {"ok": True, "job_id": "job_fake", "index": "coffee_mugs", "queued": False, "queue_position": 0,
            "topic": topic, "source": source}


web_trainer.start_web_learn_job = fake_start
orig_handle = agent_router.handle_chat
agent_router.handle_chat = lambda *a, **k: {"reply": "local answer", "overlays": [], "source": "local"}
try:
    r = local_agent.handle_local_chat("go learn about coffee mugs")
    check("'go learn about coffee mugs' starts directed web_learn",
          started_jobs == [("coffee mugs", "directed")] and r.get("train_job_id") == "job_fake", (started_jobs, r))
    check("learn reply confirms start", "coffee mugs" in (r.get("reply") or "") and "learn" in (r.get("reply") or "").lower(), r.get("reply"))
    started_jobs[:] = []
    for phrase, topic in (("learn about coffee mugs", "coffee mugs"), ("study coffee mugs from the web", "coffee mugs"),
                          ("web train on coffee mugs", "coffee mugs"), ("/learn coffee mugs", "coffee mugs")):
        local_agent.handle_local_chat(phrase)
        check("%r triggers directed learning" % phrase, started_jobs and started_jobs[-1][0] == topic, started_jobs)
    started_jobs[:] = []
    for phrase in ("what did you learn?", "how do I learn python?", "what did you learn about coffee mugs?"):
        rr = local_agent.handle_local_chat(phrase)
        check("%r does NOT trigger learning" % phrase, not started_jobs and not rr.get("train_job_id"), (started_jobs, rr))
finally:
    web_trainer.start_web_learn_job = orig_start
    agent_router.handle_chat = orig_handle

# ---------------- 5. HTTP: toggle persistence, status fields, UI, shutdown
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
agent_server.SERVER = server
port = server.server_address[1]
th = threading.Thread(target=server.serve_forever)
th.daemon = True
th.start()
BASE = "http://127.0.0.1:%d" % port


def get(path):
    with urllib.request.urlopen(BASE + path, timeout=10) as resp:
        return resp.read().decode("utf-8")


def post(path, obj):
    req = urllib.request.Request(BASE + path, data=json.dumps(obj).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        return json.loads(resp.read().decode("utf-8"))


check("idle auto-learn default on", agent_router.get_idle_auto_learn() is True)
r = post("/api/learn/idle", {"enabled": False})
check("POST /api/learn/idle disables", r.get("ok") and r.get("idle_auto_learn") is False, r)
prefs = json.load(open(agent_router.model_prefs_path()))
check("toggle persisted in model_prefs.json", prefs.get("idle_auto_learn") is False, prefs)
st = json.loads(get("/api/status"))
check("status reports idle_auto_learn false", st.get("idle_auto_learn") is False, st.get("idle_auto_learn"))
check("status has idle_next_in_s and idle_last_topic keys", "idle_next_in_s" in st and "idle_last_topic" in st, list(st.keys()))
agent_router.save_model_selection(active_provider="grok", active_model="grok-4")
prefs = json.load(open(agent_router.model_prefs_path()))
check("saving model selection keeps idle_auto_learn", prefs.get("idle_auto_learn") is False, prefs)
r = post("/api/learn/idle", {"enabled": True})
check("POST /api/learn/idle enables", r.get("idle_auto_learn") is True, r)
os.environ["AGENT_IDLE_LEARN"] = "0"
check("AGENT_IDLE_LEARN=0 overrides saved pref", agent_router.get_idle_auto_learn() is False)
os.environ.pop("AGENT_IDLE_LEARN", None)

html = get("/")
mon = html[html.find('id="trainMonitor"'):html.find('id="talkHead"')]  # monitor now sits in the right column, above the chat toolbar
check("Training Monitor has Idle camera learn toggle", 'id="idleLearnBtn"' in mon and "Idle camera learn" in mon)
check("Training Monitor has Learn topic input and Learn button",
      'id="learnTopicInput"' in mon and 'placeholder="Learn topic..."' in mon and 'id="learnTopicBtn"' in mon)
check("Learn button calls /api/learn", "'/api/learn'" in html and "function learnTopic" in html)
check("toggle calls /api/learn/idle", "'/api/learn/idle'" in html)

# idle tick behavior
agent_server.LAST_ACTIVITY_TS[0] = time.time()
check("tick skips while recently active", agent_server.idle_learn_tick() == "active")
agent_server.LAST_ACTIVITY_TS[0] = time.time() - 1000
agent_server.IDLE_STATE["last_job_ts"] = 0.0
check("tick skips without camera frame", agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: None) == "no_frame")
check("tick skips when llama down", agent_server.idle_learn_tick(llama_ok=lambda: False, grab_frame=lambda: b"x") == "llama_down")
idle_started = []
web_trainer.start_web_learn_job = lambda topic, query=None, include_images=True, image_count=6, hparams=None, source="directed": (
    idle_started.append((topic, source)) or {"ok": True, "job_id": "j", "index": topic})
try:
    reason = agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: b"jpeg",
                                          describe=lambda jpg: "wall, desk lamp, keyboard")
    check("idle tick starts idle_camera web_learn for seen object",
          reason == "started" and idle_started == [("desk lamp", "idle_camera")], (reason, idle_started))
    check("idle topic recorded", agent_server.IDLE_STATE.get("last_topic") == "desk lamp")
    st = json.loads(get("/api/status"))
    check("status idle_last_topic", st.get("idle_last_topic") == "desk lamp", st.get("idle_last_topic"))
    agent_server.IDLE_STATE["last_job_ts"] = 0.0
    # Simulate training completion (idle_learned is marked only after training succeeds)
    web_trainer.record_idle_learned("desk lamp")
    reason = agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: b"jpeg",
                                          describe=lambda jpg: "desk lamp")
    check("idle tick skips recently learned topic", reason == "all_recent" and len(idle_started) == 1, reason)
    agent_router.set_idle_auto_learn(False)
    check("idle tick respects disabled toggle", agent_server.idle_learn_tick(llama_ok=lambda: True) == "disabled")
    agent_router.set_idle_auto_learn(True)
finally:
    web_trainer.start_web_learn_job = orig_start

# chat resets activity
agent_server.LAST_ACTIVITY_TS[0] = time.time() - 1000
agent_router.handle_chat = lambda *a, **k: {"reply": "hi", "overlays": [], "source": "local"}
local_agent.handle_local_chat = lambda *a, **k: {"reply": "hi", "overlays": [], "source": "local"}
post("/api/chat", {"message": "hello"})
agent_router.handle_chat = orig_handle
check("chat updates LAST_ACTIVITY_TS", time.time() - agent_server.LAST_ACTIVITY_TS[0] < 5)

# watcher thread start/stop
t = agent_server.start_idle_watcher()
check("idle watcher thread running", t.is_alive())
post("/api/shutdown", {})
check("shutdown stops idle watcher thread", not t.is_alive())
server.shutdown()

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
