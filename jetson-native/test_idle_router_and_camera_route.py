#!/usr/bin/env python3
"""Tests for idle router ("indexer") training and routed idle_camera target selection."""
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="tx1_idle_router_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TRAINING_QUEUE_PATH"] = os.path.join(TMP, "training_queue.json")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ["AGENT_ROUTER_TRAIN_EVERY"] = "1000"

import weight_index
import lora_trainer
import agent_router
import trt_detector
import web_trainer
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
weight_index.ensure_router_index()
trt_detector.reset_user_activity()
lora_trainer.trainer_binary = lambda: "/bin/true"

weight_index.create_index("cnc_machining", auto_created=True)
weight_index.create_index("electronics", auto_created=True, tools=["camera"])

# logged routes
agent_router.record_routing_example("hello there", "general", False)
agent_router.record_routing_example("what is on the bench", "vision_scene", True)
agent_router.record_routing_example("hello there", "general", False, source="correction:feedback")

# dataset prompts
weight_index.log_example("general", {"type": "good", "prompt": "tell me a joke", "response": "ha"})
weight_index.log_example("general", {"type": "good", "prompt": "Hello there!", "response": "hi"})  # dup of logged route
weight_index.log_example("general", {"type": "chat", "prompt": "ok", "response": "ok"})  # tiny
weight_index.log_example("vision_scene", {"type": "good", "prompt": "what do you see", "response": "a cup"})
weight_index.log_example("cnc_machining", {"type": "good", "prompt": "feed rate for aluminum", "response": "..."})
weight_index.log_example("cnc_machining", {"type": "good", "prompt": "spindle speed tips", "response": "..."})
weight_index.log_example("electronics", {"type": "good", "prompt": "which resistor is burnt", "response": "..."})
weight_index.log_example("robot_control", {"type": "good", "prompt": "move arm left", "response": "...",
                                           "image_path": "x.jpg"})

pairs = agent_router.build_router_training_pairs(max_pairs=24)
prompts = [p["prompt"] for p in pairs]
norms = [agent_router.normalize_route_text(p) for p in prompts]
check("batch includes logged routes", "what is on the bench" in prompts, str(prompts))
check("batch samples index datasets", "feed rate for aluminum" in prompts and "tell me a joke" in prompts, str(prompts))
check("dedupe by normalized prompt", len(norms) == len(set(norms)) and norms.count("hello there") == 1, str(norms))
check("tiny prompts skipped", "ok" not in prompts)
check("router never a target", all(p["target_index"] != "router" for p in pairs))
by_prompt = dict((p["prompt"], json.loads(p["reply"])) for p in pairs)
check("use_vision true for vision_scene dataset prompt", by_prompt["what do you see"]["use_vision"] is True)
check("use_vision true when index has camera tool", by_prompt["which resistor is burnt"]["use_vision"] is True)
check("use_vision true when example had image", by_prompt["move arm left"]["use_vision"] is True)
check("use_vision false for text topic", by_prompt["feed rate for aluminum"] == {"index": "cnc_machining", "use_vision": False})
check("logged correction kept", by_prompt["hello there"]["index"] == "general")
ds = [p["target_index"] for p in pairs if p["source"] == "index_dataset"]
check("dataset sampling round-robin across indices", len(ds) >= 4 and all(ds[i] != ds[i + 1] for i in range(len(ds) - 1))
      or len(set(ds[:4])) >= 3, str(ds))
check("max_pairs respected", len(agent_router.build_router_training_pairs(max_pairs=3)) == 3)

# ---------------------------------------------------------- router_needs_idle_training
agent_router.mark_router_examples_trained()
agent_router._ROUTER_IDLE_LAST_ATTEMPT[0] = 0.0
need, why = agent_router.router_needs_idle_training()
check("(a) no router LoRA + >=4 pairs -> due", need and why == "no_router_lora", why)

trt_detector.note_user_activity()
need, why = agent_router.router_needs_idle_training()
check("not due while user active", not need and why == "user_active", why)
trt_detector.reset_user_activity()

# give router a LoRA
loras = os.path.join(TMP, "loras")
os.makedirs(loras, exist_ok=True)
rp = os.path.join(loras, "router.gguf")
with open(rp, "wb") as f:
    f.write(b"GGUF")
with weight_index._LOCK:
    data = weight_index._read()
    for e in data["adapters"]:
        if e.get("id") == "router":
            e["path"] = rp
    weight_index._write(data)
agent_router.record_router_catalog_sig()
need, why = agent_router.router_needs_idle_training()
check("trained router, nothing new -> not due", not need and why == "up_to_date", why)

agent_router.record_routing_example("new question one", "general", False)
need, why = agent_router.router_needs_idle_training()
check("one new route -> not due yet", not need, why)
agent_router.record_routing_example("new question two", "vision_scene", True)
need, why = agent_router.router_needs_idle_training()
check("(b) >=2 new logged routes -> due", need and why == "new_routes", why)
agent_router.mark_router_examples_trained()

weight_index.create_index("woodworking", auto_created=True)
need, why = agent_router.router_needs_idle_training()
check("(c) catalog changed -> due", need and why == "catalog_changed", why)

# idle start + no loop
ran = []
orig_run = lora_trainer.run_training


def fake_run(index_id, pairs=None, hparams=None, job=None, reason=""):
    ran.append((index_id, len(pairs or []), reason))
    return {"ok": True, "loss_start": 1.0, "loss_end": 0.4}


lora_trainer.run_training = fake_run
agent_server.LAST_ACTIVITY_TS[0] = time.time() - 10000
started = agent_server.maybe_idle_router_training()
check("idle loop queues router training when due", started)
need, why = agent_router.router_needs_idle_training()
check("not due again while router queued/running", not need, why)
end = time.time() + 6
while (not ran or lora_trainer.training_busy()) and time.time() < end:
    time.sleep(0.1)
check("idle router job trained router on balanced batch", ran and ran[0][0] == "router" and ran[0][1] >= 4, str(ran))
entry = weight_index.get_index("router")
check("catalog signature stored after idle training",
      entry.get("router_catalog_sig") == agent_router.router_catalog_signature())
need, why = agent_router.router_needs_idle_training()
check("no loop after training: nothing changed", not need, why)

# failure cooldown
weight_index.create_index("plumbing", auto_created=True)
need, why = agent_router.router_needs_idle_training()
check("new index makes router due again", need, why)


def fail_run(index_id, pairs=None, hparams=None, job=None, reason=""):
    ran.append((index_id, len(pairs or []), reason))
    return {"ok": False, "error": "boom"}


lora_trainer.run_training = fail_run
check("idle router job queued", agent_server.maybe_idle_router_training())
end = time.time() + 6
while lora_trainer.training_busy() and time.time() < end:
    time.sleep(0.1)
need, why = agent_router.router_needs_idle_training()
check("failed run does not loop (cooldown)", not need and why == "cooldown", why)
agent_router.record_routing_example("changed one", "general", False)
agent_router.record_routing_example("changed two", "general", False)
need, why = agent_router.router_needs_idle_training()
check("cooldown lifts when new routes arrive", need, why)
agent_server.LAST_ACTIVITY_TS[0] = time.time() - 10000
check("so it runs again", agent_server.maybe_idle_router_training())
end = time.time() + 6
while lora_trainer.training_busy() and time.time() < end:
    time.sleep(0.1)
need, why = agent_router.router_needs_idle_training()
check("examples left over from a failed run do not repeat it at once", not need and why == "cooldown"
      and agent_router.router_pending_count() >= 2, why)

# a long list of skills must not push the answer out of the samples (about 1 token per 4 letters)
orig_tok = lora_trainer.tokenize
lora_trainer.tokenize = lambda text, base_url=None, timeout=30: [text[i:i + 4] for i in range(0, len(text), 4)]
for i in range(25):
    weight_index.create_index("hobby%d" % i, description="questions about hobby number %d and everything around it" % i, auto_created=True)
lines = agent_router.catalog_lines()
many = [{"prompt": "tell me about %s" % iid, "reply": json.dumps({"index": iid, "use_vision": False}), "target_index": iid} for iid, _l in lines]
got = lora_trainer.build_samples("router", many, max_tokens=lora_trainer.train_max_tokens("router"))
texts = ["".join(sm["tokens"]) for sm in got]
check("every router sample fits", len(got) == len(many) > 25 and max(len(sm["tokens"]) for sm in got) <= 256, len(got))
check("each keeps its answer and lists the right skill", all(
    m["reply"] in "".join(sm["tokens"][sm["loss_from"] - 1:]) and dict(lines)[m["target_index"]][:20] in t for sm, t, m in zip(got, texts, many)))
check("other skills are listed too, not always the same", len(set(re.search("Skill indices:.*Reply with", t, re.S).group(0) for t in texts)) > 10
      and min(t.count("\n- ") for t in texts) >= 2)
check("a deleted index is not trained", lora_trainer.build_samples("router", [
    {"prompt": "x", "reply": '{"index": "gone"}', "target_index": "gone"}]) == [])
lora_trainer.tokenize = orig_tok
lora_trainer.run_training = orig_run

# idle loop order: router before idle camera
src = open(os.path.join(HERE, "agent_server.py")).read()
loop = src.split("def _idle_loop():", 1)[1].split("\ndef ", 1)[0]
check("idle loop checks router before idle_camera tick",
      "maybe_idle_router_training()" in loop and loop.index("maybe_idle_router_training()") < loop.index("idle_learn_tick()")
      and "if not router_started:" in loop)

# ---------------------------------------------------------- idle camera target
calls = []


def make_route(idx=None, fail=False):
    def r(text):
        calls.append(text)
        if fail:
            raise RuntimeError("llama busy")
        return {"index": idx, "use_vision": True, "method": "model"}
    return r


orig_route = agent_router.route
before_ids = set(e.get("id") for e in weight_index.list_indices())
agent_router.route = make_route("cnc_machining")
check("idle camera uses specialized index from route()",
      web_trainer.resolve_idle_camera_target_index("cnc mill") == "cnc_machining")
check("route asked with camera phrasing", calls and calls[-1] == "what do you know about cnc mill that the camera sees?", str(calls[-1:]))
logged = [r for r in weight_index.load_examples("router") if r.get("prompt") == "what do you know about cnc mill that the camera sees?"]
check("specialized idle route logged for router with use_vision", logged and logged[-1].get("target_index") == "cnc_machining"
      and logged[-1].get("use_vision") is True)
agent_router.route = make_route("robot_control")
check("robot_control counts as specialized", web_trainer.resolve_idle_camera_target_index("robot arm") == "robot_control")
for idx in ("general", "vision_scene", "vision_overlay", "router", "does_not_exist"):
    agent_router.route = make_route(idx)
    check("falls back to vision_scene when route picks %s" % idx,
          web_trainer.resolve_idle_camera_target_index("mug") == "vision_scene")
agent_router.route = make_route(fail=True)
check("falls back to vision_scene when route fails", web_trainer.resolve_idle_camera_target_index("mug") == "vision_scene")
agent_router.route = orig_route
after_ids = set(e.get("id") for e in weight_index.list_indices())
check("no single-object silo index created", after_ids == before_ids, str(after_ids - before_ids))

# start_web_learn_job wiring
submitted = []
orig_submit = lora_trainer.submit_job


def fake_submit(index_id, kind, runner, source=None):
    submitted.append((index_id, source))
    job = {"job_id": "fake%d" % len(submitted), "index": index_id}
    return job, False, 0


lora_trainer.submit_job = fake_submit
orig_save = lora_trainer.save_queue
lora_trainer.save_queue = lambda force=False: True
agent_router.route = make_route("electronics")
web_trainer.start_web_learn_job("circuit board", source="idle_camera")
check("start_web_learn_job idle_camera routes to specialized index", submitted[-1] == ("electronics", "idle_camera"), str(submitted[-1:]))
agent_router.route = make_route("general")
web_trainer.start_web_learn_job("mug", source="idle_camera")
check("start_web_learn_job idle_camera falls back to vision_scene", submitted[-1][0] == "vision_scene", str(submitted[-1:]))
agent_router.route = make_route("electronics")
web_trainer.start_web_learn_job("mug", source="idle_camera", target_index="vision_overlay")
check("explicit target_index override untouched", submitted[-1][0] == "vision_overlay", str(submitted[-1:]))
lora_trainer.submit_job = orig_submit
lora_trainer.save_queue = orig_save
agent_router.route = orig_route

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
