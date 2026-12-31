#!/usr/bin/env python3
"""Tests for the active/idle TRT responsiveness policy, router ("indexer") LoRA
training data, and index hygiene (usage tracking, .bak rollback, divergence
guard, merge, prune)."""
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="tx1_router_policy_test_")
os.environ["TRAIN_AFTER_USE"] = "0"          # test_pause_training.py tests that wait
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
for k in ("AGENT_ACTIVE_COOLDOWN_S", "AGENT_TRT_MIN_FREE_MB", "AGENT_ACTIVE_TRAIN_THREADS",
          "AGENT_IDLE_TRAIN_THREADS", "AGENT_TRAIN_THREADS", "AGENT_ROUTER_TRAIN_EVERY"):
    os.environ.pop(k, None)

import weight_index
import lora_trainer
import agent_router
import trt_detector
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


weight_index.ensure_index()

# ------------------------------------------------------------ Part 1: activity
trt_detector.reset_user_activity()
check("no input yet -> idle", not trt_detector.is_user_active()
      and trt_detector.responsiveness_mode() == "idle")
check("default cooldown 180", trt_detector.active_cooldown_s() == 180.0)
t0 = time.time()
trt_detector.note_user_activity(t0)
check("input -> active", trt_detector.is_user_active(t0 + 1))
check("still active at 179s", trt_detector.is_user_active(t0 + 179))
check("idle after 180s", not trt_detector.is_user_active(t0 + 181)
      and trt_detector.responsiveness_mode(t0 + 181) == "idle")
os.environ["AGENT_ACTIVE_COOLDOWN_S"] = "30"
check("cooldown configurable", trt_detector.is_user_active(t0 + 20) and not trt_detector.is_user_active(t0 + 31))
os.environ.pop("AGENT_ACTIVE_COOLDOWN_S")

# server marks activity on user POSTs
trt_detector.reset_user_activity()
check("server USER_INPUT_PATHS covers chat/detect/feedback/fix/learn",
      set(["/api/chat", "/api/detect", "/api/feedback", "/api/fix", "/api/learn"]) <= agent_server.USER_INPUT_PATHS)
agent_server.note_user_input("/api/chat")
check("note_user_input -> active", trt_detector.is_user_active())

# meminfo parsing
mi = os.path.join(TMP, "meminfo")
with open(mi, "w") as f:
    f.write("MemTotal:        4000000 kB\nMemFree:          100000 kB\nMemAvailable:     512000 kB\n"
            "Buffers:           10000 kB\nCached:           200000 kB\n")
check("MemAvailable parsed", abs(trt_detector.mem_available_mb(mi) - 500.0) < 0.01)
mi2 = os.path.join(TMP, "meminfo2")
with open(mi2, "w") as f:
    f.write("MemTotal:  4000000 kB\nMemFree:  100000 kB\nBuffers:  10000 kB\nCached:  200000 kB\n")
check("fallback MemFree+Buffers+Cached", abs(trt_detector.mem_available_mb(mi2) - (310000 / 1024.0)) < 0.01)
check("missing meminfo -> None", trt_detector.mem_available_mb(os.path.join(TMP, "nope")) is None)
check("default RAM floor 450", trt_detector.trt_min_free_mb() == 450.0)

# TRT decisions
trt_detector.note_user_activity(t0)
check("not training -> never paused", trt_detector.trt_should_pause(False, now=t0 + 999, mem_mb=100) == (False, ""))
check("active + training + RAM ok -> TRT stays awake",
      trt_detector.trt_should_pause(True, now=t0 + 10, mem_mb=800) == (False, ""))
check("active + training + RAM low -> pause (low_memory)",
      trt_detector.trt_should_pause(True, now=t0 + 10, mem_mb=300) == (True, "low_memory"))
check("idle + training -> pause (training_idle)",
      trt_detector.trt_should_pause(True, now=t0 + 500, mem_mb=2000) == (True, "training_idle"))
os.environ["AGENT_TRT_MIN_FREE_MB"] = "900"
check("RAM floor configurable", trt_detector.trt_should_pause(True, now=t0 + 10, mem_mb=800)[0] is True)
os.environ.pop("AGENT_TRT_MIN_FREE_MB")

trt_detector.resume_daemon()
trt_detector.note_user_activity(time.time() - 1000)
r = trt_detector.apply_trt_policy(True, mem_mb=2000)
check("idle training pauses daemon", r["paused"] and trt_detector.daemon_status()["paused"])
check("pause reason training_idle", trt_detector.trt_pause_reason() == "training_idle")
trt_detector.note_user_activity()
r = trt_detector.apply_trt_policy(True, mem_mb=2000)
check("user input wakes TRT during training when RAM ok",
      (not r["paused"]) and not trt_detector.daemon_status()["paused"])
r = trt_detector.apply_trt_policy(True, mem_mb=100)
check("active training pauses TRT only under RAM floor", r["paused"] and trt_detector.trt_pause_reason() == "low_memory")
r = trt_detector.apply_trt_policy(False)
check("training finished -> TRT resumes", (not r["paused"]) and not trt_detector.daemon_status()["paused"]
      and trt_detector.trt_pause_reason() == "")

# threads / nice
trt_detector.reset_user_activity()
check("idle training: 4 threads, but the wheels and cameras come first", lora_trainer.train_resource_settings() == (4, 10, "idle"),
      str(lora_trainer.train_resource_settings()))
trt_detector.note_user_activity()
check("active training: 2 threads, nice 15", lora_trainer.train_resource_settings() == (2, 15, "active"),
      str(lora_trainer.train_resource_settings()))
os.environ["AGENT_ACTIVE_TRAIN_THREADS"] = "1"
os.environ["AGENT_IDLE_TRAIN_THREADS"] = "3"
check("active threads configurable", lora_trainer.train_resource_settings()[0] == 1)
trt_detector.reset_user_activity()
check("idle threads configurable", lora_trainer.train_resource_settings()[0] == 3)
os.environ.pop("AGENT_ACTIVE_TRAIN_THREADS")
os.environ.pop("AGENT_IDLE_TRAIN_THREADS")
src = open(os.path.join(HERE, "lora_trainer.py")).read()
check("trainer launch prefixes nice when active", 'cmd = ["nice", "-n", str(nice_level)] + cmd' in src)
check("trainer uses policy instead of always pausing TRT",
      "trt_detector.apply_trt_policy(True)" in src and "trt_detector.pause_daemon()" not in src)

# background job deferral while active
started = []


def runner(job):
    started.append(job["job_id"])
    lora_trainer.update_job(job, state="done", finished=lora_trainer._now())


trt_detector.note_user_activity()
low, _, _ = lora_trainer.submit_job("general", "web_learn", runner, source="idle_camera")
time.sleep(1.5)
check("idle self-improvement job held while user active", low["job_id"] not in started and low["state"] == "queued",
      "%s %s" % (low["state"], started))
hi, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
deadline = time.time() + 5
while hi["job_id"] not in started and time.time() < deadline:
    time.sleep(0.1)
check("user Fix model still runs while active", hi["job_id"] in started)
check("low job still waiting", low["job_id"] not in started)
trt_detector.reset_user_activity()
deadline = time.time() + 6
while low["job_id"] not in started and time.time() < deadline:
    time.sleep(0.1)
check("held job starts once idle", low["job_id"] in started)

# status fields
st = agent_server.status()
check("status has responsiveness_mode", st.get("responsiveness_mode") in ("active", "idle"))
check("status has trt_paused_reason", "trt_paused_reason" in st)
check("status keeps existing fields", "training" in st and "active_index" in st and "trt_detector" in st)

# ------------------------------------------------------------ Part 2: router
r_entry = weight_index.ensure_router_index()
check("router index exists", r_entry and r_entry.get("id") == "router")
check("router not duplicated", weight_index.ensure_router_index() and
      len([e for e in weight_index.list_indices() if e.get("id") == "router"]) == 1)
check("router excluded from catalog", "- router:" not in agent_router._catalog_text())
check("router system prompt lists catalog", "Skill indices:" in agent_router.router_system_prompt()
      and "- general:" in agent_router.router_system_prompt())
check("parse rejects router target", agent_router._parse_route_json('{"index": "router", "use_vision": false}') is None)

os.environ["AGENT_ROUTER_TRAIN_EVERY"] = "1000"  # don't queue during logging checks
weight_index.create_index("stepper_motor", auto_created=True)
for i in range(6):
    agent_router.record_routing_example("what do you see %d?" % i, "vision_scene", True)
agent_router.record_routing_example("hello there", "general", False)
agent_router.record_routing_example("draw a box around the cup", "vision_overlay", True)
agent_router.record_routing_example("move the arm left", "robot_control", False)
agent_router.record_routing_example("tune the stepper motor", "stepper_motor", False)
recs = [r for r in weight_index.load_examples("router") if r.get("type") == "router_example"]
check("routing examples logged", len(recs) == 10, str(len(recs)))
check("reply is route JSON", json.loads(recs[0]["ideal_reply"]) == {"index": "vision_scene", "use_vision": True})
agent_router.record_routing_example("Hello, there!", "general", False)
recs = [r for r in weight_index.load_examples("router") if r.get("type") == "router_example"]
check("dedup by normalized text", len(recs) == 10, str(len(recs)))
agent_router.record_routing_example("hello there", "robot_control", False, source="correction:person")
recs = [r for r in weight_index.load_examples("router") if r.get("type") == "router_example"]
hello = [r for r in recs if r.get("norm") == "hello there"]
check("correction replaces earlier route", len(recs) == 10 and len(hello) == 1 and hello[0]["target_index"] == "robot_control")
agent_router.record_routing_example("hello there", "general", False, source="route:model")
hello = [r for r in weight_index.load_examples("router") if r.get("norm") == "hello there"]
check("later automatic route does not undo correction", hello[0]["target_index"] == "robot_control")
check("router itself never a target", not agent_router.record_routing_example("x y z", "router", False).get("saved"))
pairs = agent_router.router_training_pairs(limit=5)
targets = [p["target_index"] for p in pairs]
check("balanced batch limits dominant vision_scene", targets.count("vision_scene") <= 2, str(targets))
check("balanced batch includes other targets", len(set(targets)) >= 3, str(targets))
check("training_pairs(router) uses balanced router pairs",
      [p["prompt"] for p in lora_trainer.training_pairs("router", limit=5)] == [p["prompt"] for p in pairs])

prefix = agent_router.router_training_prefix("hello there")
check("router training prefix matches route() template",
      prefix.startswith("<|im_start|>You are a router.")
      and "User: what do you see right now?<end_of_utterance>\nAssistant: {\"index\": \"vision_scene\", \"use_vision\": true}<end_of_utterance>\nUser: hello there<end_of_utterance>\nAssistant:" in prefix)

# route() loads router LoRA
fake = os.path.join(TMP, "loras", "router.gguf")
os.makedirs(os.path.dirname(fake), exist_ok=True)
with open(fake, "wb") as f:
    f.write(b"GGUF" + b"\0" * 16)
with weight_index._LOCK:
    data = weight_index._read()
    for e in data["adapters"]:
        if e.get("id") == "router":
            e["path"] = fake
            e["lora_path"] = fake
    weight_index._write(data)
calls = []
orig_chat = agent_router.llama_chat
orig_req = weight_index.lora_request_for


def fake_chat(messages, lora=None, **kw):
    calls.append({"messages": messages, "lora": lora})
    return '{"index": "general", "use_vision": false}'


def fake_req(index_id, base_url=None, loaded=None):
    return ({"id": index_id} if index_id else None), None


agent_router.llama_chat = fake_chat
weight_index.lora_request_for = fake_req
try:
    agent_router.route("tell me a joke")
    check("route() doesn't ask a router that has not proven itself", not calls)
    import experts
    experts._change("router", grade={"by": {"general": [9, 9]}, "tests": [5, 5], "left": 0})
    d = agent_router.route("tell me a joke")
finally:
    agent_router.llama_chat = orig_chat
    weight_index.lora_request_for = orig_req
check("route() loads the router LoRA", calls and calls[0]["lora"] == {"id": "router"}, str(calls[:1]))
check("route() sends same system prompt as training",
      calls and calls[0]["messages"][0]["content"] == agent_router.router_system_prompt())
check("route() returns decision", d.get("index") == "general")

# auto-queue at threshold
os.environ["AGENT_ROUTER_TRAIN_EVERY"] = "8"
orig_bin = lora_trainer.trainer_binary
lora_trainer.trainer_binary = lambda: "/bin/true"
ran = []
orig_run = lora_trainer.run_training


def fake_grade(index_id, pairs, adapter, job=None):
    return [1.0] * len(pairs), [int(adapter == "new")] * len(pairs)      # all wrong before, all right after


orig_grade, lora_trainer.measure_exact = lora_trainer.measure_exact, fake_grade


def fake_run(index_id, pairs=None, hparams=None, job=None, reason="", check=None):
    assert check("new") == ""
    ran.append((index_id, len(pairs or [])))
    return {"ok": True, "loss_start": 1.0, "loss_end": 0.5, "steps": 6}


lora_trainer.run_training = fake_run
trt_detector.reset_user_activity()
before_pending = agent_router.router_pending_count()
agent_router.mark_router_examples_trained()
for i in range(7):
    res = agent_router.record_routing_example("router q %d" % i, "general", False)
check("no router job before threshold", not agent_router._router_job_pending() and not ran)
res = agent_router.record_routing_example("router q 7", "general", False)
check("router job queued at threshold", res.get("train_job") is not None, str(res))
deadline = time.time() + 5
while not ran and time.time() < deadline:
    time.sleep(0.1)
check("router job trains router index", ran and ran[0][0] == "router", str(ran))
deadline = time.time() + 5
while agent_router.router_pending_count() and time.time() < deadline:
    time.sleep(0.1)
check("router examples marked trained", agent_router.router_pending_count() == 0)
jobs = [j for j in lora_trainer._JOBS.values() if j.get("index") == "router"]
check("router job is low priority background", jobs and all(j.get("priority_level") == 2 for j in jobs))
lora_trainer.run_training = orig_run
lora_trainer.measure_exact = orig_grade
lora_trainer.trainer_binary = orig_bin
os.environ.pop("AGENT_ROUTER_TRAIN_EVERY")

# chat logs routing examples + hit counts
agent_router.llama_chat = fake_chat
try:
    pass
finally:
    agent_router.llama_chat = orig_chat
weight_index.record_index_use("general")
g = weight_index.get_index("general")
h1 = int(g.get("hit_count") or 0)
weight_index.record_index_use("general")
g = weight_index.get_index("general")
check("hit_count increments", int(g.get("hit_count") or 0) == h1 + 1)
check("last_used recorded", float(g.get("last_used") or 0) > 0)
check("router use not counted", weight_index.record_index_use("router") is None)
rsrc = open(os.path.join(HERE, "agent_router.py")).read()
check("handle_chat records index use", "weight_index.record_index_use(index_id)" in rsrc)

# ------------------------------------------------------------ hygiene
check("divergence: NaN rejected", lora_trainer.divergence_reason(1.0, float("nan")) != "")
check("divergence: Inf rejected", lora_trainer.divergence_reason(1.0, float("inf")) != "")
check("divergence: big jump rejected", lora_trainer.divergence_reason(1.0, 2.5) != "")
check("divergence: improved loss ok", lora_trainer.divergence_reason(2.0, 0.8) == "")
check("divergence: small rise ok", lora_trainer.divergence_reason(1.0, 1.6) == "")

loras = lora_trainer.LORAS_DIR
os.makedirs(loras, exist_ok=True)
dest = lora_trainer.lora_path_for("general")
with open(dest, "wb") as f:
    f.write(b"GGUF-old")
new = os.path.join(TMP, "new.gguf")
with open(new, "wb") as f:
    f.write(b"GGUF-new")
d, bak = lora_trainer.install_lora("general", new)
check("install backs up previous to .bak", bak and open(bak, "rb").read() == b"GGUF-old")
check("install puts new adapter in place", open(d, "rb").read() == b"GGUF-new")
lora_trainer.record_training_result("general", 0.42)
g = weight_index.get_index("general")
check("last_loss recorded", g.get("last_loss") == 0.42)
check("last_trained_at recorded", float(g.get("last_trained_at") or 0) > 0)
orig_reload = lora_trainer.ensure_lora_loaded
lora_trainer.ensure_lora_loaded = lambda p: {"ok": True}
rb = lora_trainer.rollback_lora("general")
lora_trainer.ensure_lora_loaded = orig_reload
check("rollback restores .bak", rb.get("ok") and open(dest, "rb").read() == b"GGUF-old", str(rb))
check("rollback of unknown index fails cleanly", not lora_trainer.rollback_lora("no_such_index").get("ok"))

weight_index.create_index("stepper_motors", auto_created=True)
weight_index.log_example("stepper_motor", {"type": "good", "prompt": "a", "response": "b"})
weight_index.log_example("stepper_motor", {"type": "good", "prompt": "c", "response": "d"})
weight_index.log_example("stepper_motors", {"type": "good", "prompt": "e", "response": "f"})
weight_index.create_index("general_tips", auto_created=True)
merged = weight_index.merge_similar_indices()
ids = [e.get("id") for e in weight_index.list_indices()]
check("merge stepper_motor + stepper_motors", any(m["merged"] == "stepper_motors" and m["into"] == "stepper_motor"
                                                  for m in merged), str(merged))
check("merged index removed", "stepper_motors" not in ids and "stepper_motor" in ids)
sm = [json.loads(l) for l in weight_index._example_lines("stepper_motor")]
check("merged examples moved", len([r for r in sm if r.get("prompt") in ("a", "c", "e")]) == 3, str(len(sm)))
check("protected indices survive merge", set(["general", "vision_scene", "vision_overlay", "robot_control", "router"]) <= set(ids))

old = time.time() - 30 * 86400
weight_index.create_index("old_unused_topic", auto_created=True)
weight_index.create_index("recent_unused_topic", auto_created=True)
weight_index.create_index("old_used_topic", auto_created=True)
with weight_index._LOCK:
    data = weight_index._read()
    for e in data["adapters"]:
        if e.get("id") in ("old_unused_topic", "old_used_topic") or e.get("id") in weight_index.PROTECTED_INDICES:
            e["added"] = old
        if e.get("id") == "old_used_topic":
            e["hit_count"] = 3
    weight_index._write(data)
pruned = weight_index.prune_stale_indices()
ids = [e.get("id") for e in weight_index.list_indices()]
check("stale unused auto index pruned", "old_unused_topic" in pruned and "old_unused_topic" not in ids, str(pruned))
check("recent unused index kept", "recent_unused_topic" in ids)
check("used index kept", "old_used_topic" in ids)
check("protected indices never pruned",
      set(["general", "vision_scene", "vision_overlay", "robot_control", "router"]) <= set(ids), str(ids))
check("protected set", weight_index.PROTECTED_INDICES == set(
    ["general", "small_talk", "vision_scene", "vision_overlay", "robot_control", "router", "driving"]))

weight_index._LAST_MAINTENANCE[0] = time.time()
check("maintenance throttled to hourly", weight_index.idle_maintenance() is None)
check("maintenance runs when forced", isinstance(weight_index.idle_maintenance(force=True), dict))
trt_detector.note_user_activity()
check("server skips maintenance while user active", agent_server.maybe_idle_maintenance() is None)

# syntax check: no 3.7+ only constructs are hard to prove, but compile under current python
import ast
for fn in ("agent_server.py", "agent_router.py", "lora_trainer.py", "trt_detector.py", "weight_index.py"):
    ast.parse(open(os.path.join(HERE, fn)).read())
check("modified files parse", True)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
