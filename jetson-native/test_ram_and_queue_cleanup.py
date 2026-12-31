#!/usr/bin/env python3
"""Tests for freeing RAM for TRT on user input (yield first, preempt idle
training) and common-sense training queue cleanup (dedupe keeping newest,
then cap by dropping oldest lowest-priority jobs)."""
import json
import os
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="tx1_ram_queue_test_")
os.environ["TRAIN_AFTER_USE"] = "0"          # test_pause_training.py tests that wait
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TRAINING_QUEUE_PATH"] = os.path.join(TMP, "training_queue.json")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"

import weight_index
import lora_trainer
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


def wait_for(fn, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        if fn():
            return True
        time.sleep(0.05)
    return fn()


def drain():
    trt_detector.reset_user_activity()
    wait_for(lambda: not lora_trainer.training_busy(), 10)


# ------------------------------------------------------------- queue cleanup
def spec(kind, index, seq, level=None, **kw):
    s = {"kind": kind, "index": index, "fifo_seq": seq}
    if level is not None:
        s["priority_level"] = level
    s.update(kw)
    return s


items = [
    spec("auto_incremental", "general", 1),
    spec("web_learn", "cups", 2, 1, topic="cups", source="directed"),
    spec("auto_incremental", "general", 3),
    spec("web_learn", "cups", 4, 1, topic="Cups", source="directed"),
    spec("router_train", "router", 5),
    spec("router_train", "router", 6),
]
kept, removed = lora_trainer.cleanup_queue_items(items, limit=50)
seqs = sorted(k["fifo_seq"] for k in kept)
check("dedupe keeps newest of each duplicate group", seqs == [3, 4, 6], str(seqs))
check("dedupe reports removed duplicates", len(removed) == 3)

items = [
    spec("auto_incremental", "fox", 1, 2),
    spec("auto_incremental", "fox", 2, 0),
]
kept, _ = lora_trainer.cleanup_queue_items(items, limit=50)
check("newest duplicate inherits higher priority", len(kept) == 1 and kept[0]["fifo_seq"] == 2
      and kept[0]["priority_level"] == 0, str(kept))

items = [
    spec("fix_model", "general", 1, 0, prompt="first fix"),
    spec("fix_model", "general", 2, 0, prompt="second fix"),
    spec("fix_model", "general", 3, 0, prompt="First fix"),
]
kept, _ = lora_trainer.cleanup_queue_items(items, limit=50)
check("distinct Fix model requests on one index are kept", sorted(k["fifo_seq"] for k in kept) == [2, 3],
      str([k["fifo_seq"] for k in kept]))

items = [
    spec("auto_incremental", "a", 1, 2),
    spec("fix_model", "general", 2, 0, prompt="p2"),
    spec("web_learn", "b", 3, 2, topic="b", source="idle_camera"),
    spec("web_learn", "c", 4, 1, topic="c", source="directed"),
    spec("auto_incremental", "d", 5, 2),
    spec("fix_model", "general", 6, 0, prompt="p6"),
]
kept, removed = lora_trainer.cleanup_queue_items(items, limit=4)
seqs = [k["fifo_seq"] for k in kept]
check("over cap drops oldest lowest-priority first", seqs == [2, 4, 5, 6], str(seqs))
check("cap keeps order of survivors", seqs == sorted(seqs))

items = [spec("auto_incremental", "x%d" % i, i, 2) for i in range(1, 4)] + \
        [spec("auto_incremental", "x1", 4, 2)] + \
        [spec("fix_model", "general", 5, 0, prompt="u")]
kept, _ = lora_trainer.cleanup_queue_items(items, limit=3)
seqs = sorted(k["fifo_seq"] for k in kept)
check("duplicates removed before cap eviction", seqs == [3, 4, 5], str(seqs))

check("default max queue length is 50", lora_trainer.queue_max() == 50)

# startup restore applies cleanup and keeps newest
qp = os.environ["AGENT_TRAINING_QUEUE_PATH"]
with open(qp, "w") as f:
    json.dump({"jobs": [
        {"kind": "auto_incremental", "index": "general", "fifo_seq": 1, "priority_level": 2, "model": "old"},
        {"kind": "auto_incremental", "index": "general", "fifo_seq": 2, "priority_level": 2, "model": "new"},
        {"kind": "router_train", "index": "router", "fifo_seq": 3, "priority_level": 2},
    ]}, f)
res = lora_trainer.restore_persisted_queue()
_, queued = lora_trainer.scheduler_snapshot()
autos = [j for j in queued if j.get("kind") == "auto_incremental"]
check("restore dedupes keeping newest", res.get("count") == 2 and len(autos) == 1 and autos[0].get("model") == "new",
      str([(j.get("kind"), j.get("model")) for j in queued]))
check("restore rebuilds router training jobs", any(j.get("kind") == "router_train" for j in queued))
lora_trainer.cancel_active_training(cancel_queued=True)
lora_trainer.resume_pending_queue()
drain()

# enqueue cleanup in memory
gate = threading.Event()


def blocker(job):
    gate.wait(10)
    lora_trainer.update_job(job, state="done", finished=lora_trainer._now())


def quick(job):
    lora_trainer.update_job(job, state="done", finished=lora_trainer._now())


b, _, _ = lora_trainer.submit_job("general", "fix_model", blocker)
wait_for(lambda: b.get("state") == "running")
a1, _, _ = lora_trainer.submit_job("dup_idx", "auto_incremental", quick)
a2, _, _ = lora_trainer.submit_job("dup_idx", "auto_incremental", quick)
_, queued = lora_trainer.scheduler_snapshot()
dups = [j for j in queued if j.get("index") == "dup_idx" and j.get("state") == "queued"]
check("enqueue cleanup collapses duplicate background jobs to newest",
      len(dups) == 1 and dups[0]["job_id"] == a2["job_id"], str([j["job_id"] for j in dups]))
gate.set()
drain()

# ------------------------------------------------------------- RAM preemption
order = []
orig_yield = lora_trainer.yield_running_trainer_to_user
orig_apply = trt_detector.apply_trt_policy
orig_ram = trt_detector.available_ram_mb
orig_preempt = lora_trainer.preempt_idle_training_for_ram


def spy_yield():
    order.append("yield")
    return 0


def spy_apply(training, now=None, mem_mb=None, start=False):
    order.append("apply")
    return {"paused": False, "reason": "", "mode": "active"}


lora_trainer.yield_running_trainer_to_user = spy_yield
trt_detector.apply_trt_policy = spy_apply
trt_detector.available_ram_mb = lambda: 2000.0
agent_server.note_user_input("/api/chat")
check("note_user_input yields trainer before applying TRT policy",
      "yield" in order and "apply" in order and order.index("yield") < order.index("apply"), str(order))
check("note_user_input marks user active", trt_detector.is_user_active())

# low RAM + running idle job -> preempt + requeue
lora_trainer.yield_running_trainer_to_user = orig_yield
trt_detector.apply_trt_policy = orig_apply
started = []
release = threading.Event()


def idle_runner(job):
    started.append(job["job_id"])
    while not release.is_set():
        if lora_trainer.stop_requested(job):
            lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now())
            return
        time.sleep(0.05)
    lora_trainer.update_job(job, state="done", finished=lora_trainer._now())


trt_detector.reset_user_activity()
idle, _, _ = lora_trainer.submit_job("scene_stuff", "web_learn", idle_runner, source="idle_camera")
check("idle job running", wait_for(lambda: idle.get("state") == "running"))
trt_detector.pause_daemon()
ram = {"mb": 200.0}
trt_detector.available_ram_mb = lambda: ram["mb"]
calls = []
trt_detector.apply_trt_policy = lambda training, now=None, mem_mb=None, start=False: calls.append(ram["mb"]) or {"paused": False}
t_start = time.time()
agent_server.note_user_input("/api/chat")
took = time.time() - t_start
check("low-RAM user input preempts running idle job", idle["job_id"] in started and took < 4.0, "took %.2fs" % took)
check("preempted idle job is re-queued", wait_for(lambda: idle.get("state") == "queued"), idle.get("state"))
check("preemption bounded (< 3.5 s)", took < 3.5, "%.2fs" % took)
check("TRT policy applied after preemption", len(calls) == 1)
with open(qp) as f:
    saved = json.load(f).get("jobs", [])
check("re-queued idle job persisted", any(s.get("index") == "scene_stuff" for s in saved), str(saved))

# back-to-back request does not preempt twice / block
t_start = time.time()
agent_server.note_user_input("/api/chat")
check("second request while job queued returns quickly", time.time() - t_start < 1.0)

# high priority fix job is not canceled
release.set()
trt_detector.reset_user_activity()
drain()
release = threading.Event()
fix, _, _ = lora_trainer.submit_job("general", "fix_model", idle_runner)
check("fix job running", wait_for(lambda: fix.get("state") == "running"))
ram["mb"] = 150.0
agent_server.note_user_input("/api/chat")
time.sleep(0.3)
check("user Fix model job not canceled on low-RAM input", fix.get("state") == "running"
      and not fix.get("cancel_requested") and not fix.get("ram_preempt"), fix.get("state"))
learn_release = release
release.set()
drain()

release = threading.Event()
trt_detector.reset_user_activity()
learn, _, _ = lora_trainer.submit_job("topic_idx", "web_learn", idle_runner, source="directed")
check("directed learn running", wait_for(lambda: learn.get("state") == "running"))
agent_server.note_user_input("/api/chat")
time.sleep(0.3)
check("user Learn job not canceled on low-RAM input", learn.get("state") == "running"
      and not learn.get("ram_preempt"), learn.get("state"))
release.set()
drain()

# preempt helper refuses user jobs directly
check("background classifier: idle camera", lora_trainer.is_background_training_job(
    {"kind": "web_learn", "source": "idle_camera", "priority_level": 2}))
check("background classifier: auto", lora_trainer.is_background_training_job(
    {"kind": "auto_incremental", "priority_level": 2}))
check("background classifier: router", lora_trainer.is_background_training_job(
    {"kind": "router_train", "priority_level": 2}))
check("background classifier: fix model is user", not lora_trainer.is_background_training_job(
    {"kind": "fix_model", "priority_level": 0}))
check("background classifier: directed learn is user", not lora_trainer.is_background_training_job(
    {"kind": "web_learn", "source": "directed", "priority_level": 1}))

trt_detector.available_ram_mb = orig_ram
trt_detector.apply_trt_policy = orig_apply
check("available_ram_mb reads memory", trt_detector.available_ram_mb() is None or trt_detector.available_ram_mb() > 0)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
