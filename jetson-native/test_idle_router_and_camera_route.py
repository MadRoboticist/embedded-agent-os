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
for i in ("cnc_machining", "electronics"):      # enough lessons to answer anything
    for q in ("first", "second"):
        weight_index.log_example(i, {"type": "good", "prompt": "%s thing about %s" % (q, i), "response": "..."})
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

weight_index.create_index("woodworking", auto_created=False)
need, why = agent_router.router_needs_idle_training()
check("(c) catalog changed -> due", need and why == "catalog_changed", why)

# idle start + no loop
ran = []
orig_run = lora_trainer.run_training


def fake_grade(index_id, pairs, adapter, job=None):
    return [1.0] * len(pairs), [int(adapter == "new")] * len(pairs)      # all wrong before, all right after


orig_grade, lora_trainer.measure_exact = lora_trainer.measure_exact, fake_grade


def fake_run(index_id, pairs=None, hparams=None, job=None, reason="", check=None):
    assert check("new") == ""
    ran.append((index_id, len(pairs or []), reason))
    return {"ok": True, "loss_start": 1.0, "loss_end": 0.4, "steps": 6}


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
weight_index.create_index("plumbing", auto_created=False)
need, why = agent_router.router_needs_idle_training()
check("new index makes router due again", need, why)


def fail_run(index_id, pairs=None, hparams=None, job=None, reason="", check=None):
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
    weight_index.create_index("hobby%d" % i, description="questions about hobby number %d and everything around it" % i, auto_created=False)
lines = agent_router.catalog_lines()
many = [{"prompt": "tell me about %s" % iid, "reply": json.dumps({"index": iid, "use_vision": False}), "target_index": iid} for iid, _l in lines]
got = lora_trainer.build_samples("router", many, max_tokens=lora_trainer.train_max_tokens("router"))
texts = ["".join(sm["tokens"]) for sm in got]
check("every router sample fits", len(got) == len(many) > 25 and max(len(sm["tokens"]) for sm in got) <= lora_trainer.train_max_tokens("router"), len(got))
check("each keeps its answer and lists the right skill", all(
    "".join(sm["tokens"]).endswith('{"index": "%s"' % m["target_index"]) and len("".join(sm["tokens"][sm["loss_from"]:])) < len(m["target_index"]) + 6 and dict(lines)[m["target_index"]][:20] in t for sm, t, m in zip(got, texts, many)))
lists = [re.search("Skill indices:.*Reply with", t, re.S).group(0) for t in texts]
check("other skills are listed too, and few lists do for all, so that the trainer works each out once", 2 <= len(set(lists)) < len(many) / 2 and min(t.count("\n- ") for t in texts) >= 3, (len(set(lists)), len(many)))
check("a deleted index is not trained", lora_trainer.build_samples("router", [
    {"prompt": "x", "reply": '{"index": "gone"}', "target_index": "gone"}]) == [])
lora_trainer.tokenize = orig_tok
lora_trainer.run_training = orig_run
lora_trainer.measure_exact = orig_grade

# they take turns, and whichever has nothing to do leaves its turn to the next
calls, does = [], dict.fromkeys(["lessons", "drives", "router", "web"], True)


def fake(kind, yes, no):
    def run(now=None):
        calls.append(kind)
        return yes if does[kind] else no
    return run


def turns(n, *idle):
    calls[:] = []
    does.update((k, k not in idle) for k in does)
    done = []
    for _ in range(n):
        agent_server.use_idle_time()
        done.append(calls[-1])
    return done


NAMES = ["maybe_practice", "maybe_more_of_drives", "maybe_idle_router_training", "idle_learn_tick"]
real_all = [getattr(agent_server, n) for n in NAMES]
for name, f in zip(NAMES, [fake("lessons", True, False), fake("drives", True, False), fake("router", True, False), fake("web", "started", "nothing_new")]):
    setattr(agent_server, name, f)
got = turns(6)
check("the router first and every other time, practice and web training take turns between", got == ["router", "lessons", "router", "web", "router", "drives"], got)
got = turns(4, "router")
check("the router has nothing to do: the others go on", sorted(got) == ["drives", "lessons", "web", "web"] and "web" in got[:2] and "web" in got[2:], got)
got = turns(4, "web", "drives")
check("so with web training, and practice without drives", got in (["lessons", "router"] * 2, ["router", "lessons"] * 2), got)
check("nothing to do at all", not agent_server.use_idle_time() if does.update(dict.fromkeys(does, False)) is None else False)
before = turns(2)
for k in ("turn", "practiced", "routed"):
    agent_server.IDLE_STATE.pop(k)                    # a restart
got = turns(2)
check("a restart goes on where he was", "router" in got and not set(got) & set(before) - {"router"}, (before, got))
for name, f in zip(NAMES, real_all):
    setattr(agent_server, name, f)


class Rec(object):
    drives = ["a drive"]

    def waits(self):
        return bool(self.queued())

    def start_contest(self):
        return None

    def queued(self):
        return self.drives

    def more(self):
        return True

    def any_picture(self):
        return None


# drives wait in the queue, even before they have a job
was_rec, agent_server.drive_recorder.RECORDER = agent_server.drive_recorder.RECORDER, Rec()
real_need, agent_router.router_needs_idle_training = agent_router.router_needs_idle_training, lambda **k: (True, "test")
agent_server.LAST_ACTIVITY_TS[0] = time.time() - 10000
agent_server.IDLE_STATE["last_look_ts"] = 0
end = time.time() + 5
while lora_trainer.training_busy() and time.time() < end:
    time.sleep(0.05)
check("nothing of his own while drives are queued", not agent_server.maybe_idle_router_training() and agent_server.idle_learn_tick() == "training")
check("nor more of older ones", not agent_server.maybe_more_of_drives())
health, agent_server.weight_index.llama_health = agent_server.weight_index.llama_health, lambda *a, **k: True
Rec.drives = []
active, agent_server.trt_detector.is_user_active = agent_server.trt_detector.is_user_active, lambda now=None: False
check("an empty queue: more of them", agent_server.maybe_more_of_drives())
agent_server.LAST_ACTIVITY_TS[0] = time.time()
check("but not while somebody uses him", not agent_server.maybe_more_of_drives())
agent_server.LAST_ACTIVITY_TS[0] = time.time() - 10000
agent_server.weight_index.llama_health, agent_server.trt_detector.is_user_active = health, active
agent_server.drive_recorder.RECORDER = was_rec
real_pref, agent_router.get_idle_auto_learn = agent_router.get_idle_auto_learn, lambda: False
check("Idle learning Off means the router and the drives too", not agent_server.maybe_idle_router_training() and not agent_server.maybe_more_of_drives())
agent_router.get_idle_auto_learn, agent_router.router_needs_idle_training = real_pref, real_need


print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
