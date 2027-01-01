#!/usr/bin/env python3
"""What he knows about himself, where questions go, and the training set from his own camera."""
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="training_sets_")
os.environ["LLAMA_CTX"] = "4096"

import agent_router
import camera_set
import local_agent
import lora_trainer
import robot_language
import training_sets as ts
import weight_index

RESULTS = [0, 0]


def check(name, ok, detail=""):
    RESULTS[0 if ok else 1] += 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


# ---- about himself
weight_index.ensure_index()
check("installed once", ts.install() and not ts.install())
with open(ts.ABOUT_FILE, encoding="utf-8") as f:
    rows = json.load(f)
wrong = [q for qs, a in rows for q in qs if ts.known_answer(q) != a or robot_language.parse(q)]
check("every question gets its own answer, and none is a command", not wrong, wrong)
others = ["what is the capital of France", "what do you see", "what is that", "can you see the helmet", "how many arms does the chair have", "who is that", "how are you",
          "can you see me", "what is the name of that tool", "how do I change a tire", "do you see my shoes", "tell me a joke", ""]
others += ["how fast can a car go", "is the computer on", "how many arms does an octopus have", "how do I turn off the light", "what do I call this", "can you hear the birds", "how do I stop the bleeding", "what does a robot do", "do you have a girlfriend"]
near = [(q, ts.known_answer(q), ts.known_answer(a)) for q, a in (("what should I call you", "What do I call you?"), ("how fast do you drive", "How fast can you go?"), ("which computer runs you", "What computer do you run on?"), ("What does the guide button do on you?", "What does the Guide button do?"))]
check("asked in other words", all(g and g == w for _, g, w in near), near)
check("other questions don't", not [q for q in others if ts.known_answer(q)], [q for q in others if ts.known_answer(q)])
for q, part in (("How many batteries are in you?", "two 12 volt"), ("Could your arms hold a cup?", "no hands"), ("Which computer is inside you?", "TX1"), ("How long does your battery last?", "can't measure"),
                ("Which button on the Xbox controller hands control to you?", "Share"), ("is this running on a Jetson TX1", "Yes. I think on"), ("what can its hands do?", "no hands"), ("what sensors does the robot have", "laser scanner")):
    check("the closest fact: " + q, part in (ts.known_answer(q) or ""), ts.known_answer(q))
for q in ("what do you think", "what do you call this", "can you see the laser", "what do you see", "is the battery on the table", "what is in your basket", "how does it work", "where is the computer", "who do you like", "do you want to play", "do your sisters have arms and cats"):
    check("not one of his facts: " + q, ts.known_answer(q) is None, ts.known_answer(q))
res = local_agent.handle_local_chat("How do I clear the e-stop?")
check("answered without the model", "all clear" in res["reply"] and res["index"] == ts.ABOUT, res)
q = "What is your name?"
weight_index.record_example(ts.ABOUT, {"type": "bad", "prompt": q, "response": ts.known_answer(q)})
check("a bad rating retires an answer", ts.known_answer(q) != rows[0][1], ts.known_answer(q))
weight_index.record_example(ts.ABOUT, {"type": "correction", "prompt": q, "correction": "Call me Twist."})
check("a correction replaces it", ts.known_answer(q) == "Call me Twist.")
shots = weight_index.few_shot_messages(ts.ABOUT, 3, "what is the xbox guide button")
check("close questions become the examples", "Guide" in shots[-1]["content"], shots)

# ---- an update with other facts
new = [[["Can you fly?"], "No, I have wheels."]] + rows[1:]
old_file, ts.ABOUT_FILE, had = ts.ABOUT_FILE, os.path.join(ROOT, "about.json"), ts.VERSION
with open(ts.ABOUT_FILE, "w", encoding="utf-8") as f:
    json.dump(new, f)
for a in (rows[0][1], rows[1][1], "I like the garage."):
    weight_index.record_example(ts.ABOUT, {"type": "good", "prompt": "Say something about you, number %d" % len(a), "response": a})
ts.VERSION = had + 1
check("it is installed", ts.install())
said = [p["reply"] for p in lora_trainer.training_pairs(ts.ABOUT, limit=10000)]
check("what isn't in the list any more is no lesson, also where it was rated Good", rows[0][1] not in said and "No, I have wheels." in said, [s for s in said if s == rows[0][1]])
check("everything else stays", "I like the garage." in said and "Call me Twist." in said and said.count(rows[1][1]) == len(rows[1][0]) + 1, said[-4:])
ts.ABOUT_FILE, ts.VERSION = old_file, had + 2
ts.install()

# ---- where questions go
def goes(text):
    d = agent_router.apply_auto_index(text, agent_router.keyword_route(text))
    return d["index"], d["use_vision"], d["auto_created_index"]


scene = ["describe the helmet", "how many boots are on the floor", "read the label on the box", "is anyone there", "what color is the helmet", "describe the room",
         "is the door open", "what do you notice", "do you see my shoes", "what is behind the table", "What do you see", "is there a person in the room"]
check("camera questions get the picture and no new topic", all(goes(t) == ("vision_scene", True, False) for t in scene), [(t, goes(t)) for t in scene if goes(t)[0] != "vision_scene"])
check("pointing out", goes("draw a box around the helmet")[0] == "vision_overlay" and goes("where are the boots")[0] == "vision_overlay")
check("about himself", goes("what computer are you running on") == (ts.ABOUT, False, False), goes("what computer are you running on"))
check("another topic goes to general talk, and no index is made of it", goes("what is a servo") == ("general", False, False) and weight_index.get_index("servo") is None, goes("what is a servo"))
weight_index.create_index("stepper_motor", auto_created=True, tools=["camera"], keywords=["stepper"])
check("an untrained camera topic is passed over", goes("do you see a stepper")[0] == "vision_scene", goes("do you see a stepper"))
lora = lora_trainer.lora_path_for("stepper_motor")
os.makedirs(os.path.dirname(lora), exist_ok=True)
open(lora, "w").close()
check("a trained one is used", goes("do you see a stepper")[:2] == ("stepper_motor", True), goes("do you see a stepper"))

# ---- lessons keep the question and the picture
def tok(text, base_url=None, timeout=30):
    return text.replace("\n", " \n ").split(" ")


lora_trainer.tokenize = tok
emb = os.path.join(ROOT, "x.emb.bin")
with open(emb, "wb") as f:
    f.write(b"\1" * (64 * 960 * 4))
lesson = {"prompt": "What do you see", "reply": " ".join("word%d" % i for i in range(40)), "image_emb": emb}
limit = lora_trainer.train_max_tokens("vision_scene")
s = lora_trainer.build_samples("vision_scene", [lesson], max_tokens=limit)[0]
check("a camera lesson fits whole", s["tokens"][-1].startswith("word39") and "What" in s["tokens"] and len(s["tokens"]) + 64 <= limit, s)
with weight_index._LOCK:
    data = weight_index._read()
    data["camera_lessons"] = 1
    for e in data["adapters"]:
        if e["id"] == "vision_scene":
            e["system_prompt"] = "You are the vision assistant of a Jetson TX1 robot looking at a live camera image. " + "draw " * 180
            e["path"] = lora_trainer.lora_path_for("vision_scene")
        if e["id"] == "stepper_motor":
            e["system_prompt"] = "Steppers.\n" + agent_router.OVERLAY_INSTRUCTIONS
    weight_index._write(data)
with open(lora_trainer.lora_path_for("vision_scene"), "w") as f:
    f.write("old")
check("one that can't fit is left out, not cut", lora_trainer.build_samples("vision_scene", [lesson], max_tokens=limit) == [])
kept = lora_trainer.set_aside_bad_lessons()
check("adapters from cut lessons are set aside, not deleted", len(kept) == 2 and all(os.path.isfile(k) for k in kept) and not lora_trainer.current_lora("vision_scene"), kept)
check("prompts are short again", len(weight_index.get_index("vision_scene")["system_prompt"]) < 200 and weight_index.get_index("stepper_motor")["system_prompt"] == "Steppers.")
check("only once", lora_trainer.set_aside_bad_lessons() == [])

# ---- never on his own guesses
def redo(version):
    with weight_index._LOCK:
        data = weight_index._read()
        data["camera_lessons"] = version
        weight_index._write(data)
    return lora_trainer.set_aside_bad_lessons()


routes = lambda: [p["prompt"] for p in agent_router.router_training_pairs(limit=500) + agent_router.build_router_training_pairs(max_pairs=500)]
truth = json.load(open(ts.ROUTER_FILE))
bad = [(q, i, agent_router.keyword_route(q)["index"]) for i, qs in truth.items() for q in qs if i.startswith("vision_") and agent_router.certain(q) and agent_router.keyword_route(q)["index"] != i]
check("the shipped routes agree with the rules where those are certain", not bad, bad)
unsure = [q for i, qs in truth.items() for q in qs if not agent_router.certain(q)]
check("and many are what the router is for: the rules are not certain", len(unsure) >= 50, len(unsure))
check("and are trained on", set(q for qs in truth.values() for q in qs) <= set(routes()))
agent_router.record_routing_example("where he sent it", "general", False, source="route:model")
agent_router.record_routing_example("where he sent the fixed one", "general", False, source="correction:fix_output")
agent_router.record_routing_example("whose answer was corrected", "general", False, source="correction:feedback")
weight_index.record_example("general", {"type": "correction", "prompt": "whose answer was put right", "response": "x", "correction": "y"})
agent_router.record_routing_example("an answer rated good", "general", False, source="feedback")
weight_index.record_example("general", {"type": "chat", "prompt": "just a chat message", "response": "x"})
got = routes()
check("his own choices are not", "an answer rated good" in got and not [q for q in got if "he sent" in q or "just a chat" in q or "whose answer" in q])
os.makedirs(os.path.dirname(emb), exist_ok=True)
for source in ("camera_crop", "camera_crop_neg", "web_image"):
    weight_index.record_example("stepper_motor", {"type": "web_learn_example", "source": source, "prompt": "What do you see in this image?", "ideal_reply": source, "image_emb": emb})
check("old guesses stay out of training", [p["reply"] for p in lora_trainer.training_pairs("stepper_motor")] == ["web_image"])
check("saved idle jobs are not restored", lora_trainer.rebuild_persisted_job({"kind": "web_learn", "topic": "mug", "source": "idle_camera"}) is None
      and lora_trainer.rebuild_persisted_job({"kind": "web_learn", "topic": "mug", "source": "directed"}) is not None)
for i in ("router", "stepper_motor", "vision_scene"):
    open(lora_trainer.lora_path_for(i), "w").close()
kept = redo(2)
check("adapters trained on guesses are set aside, others stay", len(kept) == 2 and lora_trainer.current_lora("vision_scene"), kept)
lora_trainer.set_aside_lora("vision_scene")

# ---- the camera set
now = [0]


def pictures(cs, n):
    os.makedirs(camera_set.DIR, exist_ok=True)
    for _ in range(n):
        now[0] += 1
        with open(os.path.join(camera_set.DIR, "%05d.jpg" % now[0]), "wb") as f:
            f.write(b"\xff\xd8\xff%05d" % now[0])


GOOD = {"plain": 3, "before": 5, "new": 8}
state = {"trained": [], "ask": 0, "blind": 0}


def big(provider, system, text, jpeg, max_tokens, model, json_mode=False):
    state["ask"] += 1
    if system == camera_set.LABEL_SYSTEM:
        if jpeg.endswith(b"4"):
            return '{"usable": false}'
        return json.dumps({"usable": True, "scene": "Scene %s." % jpeg[3:].decode(), "questions": [{"q": "What color is it?", "a": "Red."}, {"q": "Is there a dog?", "a": "No."}]})
    if system == camera_set.CHECK_SYSTEM:
        # the big model finds one scene wrong, and says there is no "Red." in any picture ending in 7
        return json.dumps({"pass": [not jpeg.endswith(b"3"), not jpeg.endswith(b"7"), True]})
    if any(n in text for n in GOOD):
        state["blind"] += 1
    marks = {"m1": "plain", "m2": "before", "m3": "new"}
    return json.dumps({"scores": [dict((line[0], GOOD[marks[line[3:]]]) for line in part.split("\n")[1:]) for part in text.split("\n\n")]})


def small(messages, lora=None, **kw):
    path = lora_trainer.current_lora("vision_scene")
    if not lora:
        return "m1"
    with open(path) as f:
        return "m3" if f.read() == "new" else "m2"


def train(index_id, pairs=None, job=None, reason="", hparams=None):
    state["trained"] = pairs
    tmp = os.path.join(ROOT, "new.gguf")
    with open(tmp, "w") as f:
        f.write("new")
    lora_trainer.install_lora(index_id, tmp)
    return {"ok": True}


agent_router._call_fix_provider = big
agent_router.llama_chat = small
agent_router.provider_ready = lambda p: True
weight_index.lora_request_for = lambda i, *a, **k: ([1] if i else [], bool(i))
lora_trainer.run_training = train
lora_trainer.ensure_lora_loaded = lambda *a, **k: {"ok": True}
lora_trainer.trainer_binary = lora_trainer.img_embed_binary = lora_trainer.mmproj_path = lambda: "x"
cs = camera_set.start(lambda: b"")


def round_(n=20):
    pictures(cs, n)
    res = cs.train()
    if not res["ok"]:
        return res
    return lora_trainer.wait_for_job(cs._job["job_id"], timeout=30)


check("too few pictures", not round_(3)["ok"])
adapter = lambda: (lambda p: open(p).read() if p else None)(lora_trainer.current_lora("vision_scene"))
res = round_()
st = cs.status()
check("first round", res["state"] == "done" and st["result"]["kept"] == "new" and adapter() == "new" and "before" not in st["result"]["scores"], (res, st))
tests = [i for i, l in cs.items() if l["test"]]
used = set(os.path.basename(p["image_path"])[:-4] for p in state["trained"])
check("test pictures are never trained on", len(tests) >= 3 and not used & set(tests) and used == set(i for i, l in cs.items() if not l["test"]), (tests, used))
check("unclear pictures are dropped", not [i for i, _ in cs.items() if i.endswith("4")])
check("so are labels that fail the second look", not [i for i, _ in cs.items() if i.endswith("3")]
      and all([q["a"] for q in l["questions"]] == (["No."] if i.endswith("7") else ["Red.", "No."]) for i, l in cs.items()))
check("the scorer isn't told which is which", state["blind"] == 0)
check("lessons are kept with their pictures", len(lora_trainer.training_pairs("vision_scene", limit=1000)) == len(state["trained"]))

with open(lora_trainer.lora_path_for("vision_scene"), "w") as f:
    f.write("old")
GOOD["new"] = 4
import experts
res = round_()
check("a worse one is kept while he still has hours to learn", cs.status()["result"]["kept"] == "new" and adapter() == "new" and "It is kept all the same" in cs.status()["result"]["text"], res.get("message"))
experts.HOURS = 0
with open(lora_trainer.lora_path_for("vision_scene"), "w") as f:
    f.write("old")
res = round_()
check("a worse training is undone", res["state"] == "done" and cs.status()["result"]["kept"] == "before" and adapter() == "old", (res.get("message"), adapter()))
GOOD.update(plain=6, before=5, new=6)
res = round_()
check("old training that made him worse is dropped, and a tie doesn't count", cs.status()["result"]["kept"] == "plain" and adapter() is None, (res.get("message"), adapter()))
check("each round trains on its new pictures", len(set(p["image_path"] for p in state["trained"])) < 20)


def broken(*a, **k):
    raise RuntimeError("HTTP 401")


agent_router._call_fix_provider = broken
res = round_()
check("a failed request is reported and keeps the pictures", res["state"] == "error" and "401" in res["message"] and cs.status()["new"] == 20 and not cs.busy(), res)
check("new pictures can be deleted, labelled ones stay", cs.discard()["ok"] and cs.status()["new"] == 0 and cs.status()["train"] > 20)

try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIP collecting (no OpenCV)")
else:
    import time
    camera_set.EVERY_S = camera_set.STEADY_S = 0.01
    jpg = lambda v: cv2.imencode(".jpg", np.full((90, 120, 3), v, np.uint8))[1].tobytes()
    feed = iter([v for v in (20, 40, 41, 90, 200) for _ in range(6)] * 40)
    cs.grab = lambda: jpg(next(feed))
    cs.collect(True)
    time.sleep(1.5)
    cs.collect(False)
    check("collecting keeps only pictures that differ", cs.status()["new"] == 3 and not cs.status()["collecting"], cs.status())
print("RESULT %d passed, %d failed" % tuple(RESULTS))
os._exit(1 if RESULTS[1] else 0)
