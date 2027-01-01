#!/usr/bin/env python3
"""Which index answers a message (agent_router.decide), and what becomes of topics that he once made himself."""
import json
import os
import shutil
import sys
import tempfile
import time

W = tempfile.mkdtemp(prefix="routing_")
os.environ["AGENT_WEIGHTS_ROOT"] = W
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import exam
import experts
import lora_trainer
import robot_language
import training_sets
import weight_index

good = bad = 0


def check(name, ok, got=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "   " + str(got)[:900]))


weight_index.get_lora_adapters = lambda *a, **k: []
training_sets.install()
asked, reply = [], [None]


def model(messages, **k):
    asked.append(messages[-1]["content"])
    return reply[0]


agent_router.llama_chat = model


def go(text, says=None):
    reply[0] = json.dumps({"index": says, "use_vision": False}) if says else None
    return agent_router.apply_auto_index(text, agent_router.route(text))


with open(exam.QUESTIONS, encoding="utf-8") as f:
    questions = json.load(f)["choosing"]
with open(os.path.join(os.path.dirname(exam.QUESTIONS), "routing_check.json"), encoding="utf-8") as f:
    varied = json.load(f)


def sent():
    """How many of the differently worded questions end up where they belong, and which don't."""
    rows = [(q, i) for i, qs in varied["questions"].items() for q in qs if weight_index.get_index(i)]
    lost = [(q, i, go(q)["index"]) for q, i in rows if go(q)["index"] not in [i] + varied["also_right"].get(q, [])]
    return len(rows), lost


n, lost = sent()
check("the word rules in everyday wordings: %d of %d" % (n - len(lost), n), len(lost) <= 0.05 * n, lost)
before = [e["id"] for e in weight_index.list_indices()]
rules = sum(go(q)["index"] == a for q, a in questions)
check("untrained: the word rules choose, and the model isn't asked", not asked and rules >= 36, (rules, len(asked)))
for q in ("tell me about welding torches", "what do cats like to eat", "bring me a drink", "do you like pizza"):
    go(q)
check("no message makes an index", [e["id"] for e in weight_index.list_indices()] == before)
for q, says in (("Whatever you do, do not run into that motorcycle", None), ("Ok Im outta here lol", "OK, see you later!"), ("hey", "Hello! Good to see you."), ("see you later", "Bye! See you soon."),
                ("thanks buddy", "You're welcome!"), ("we beat them again last night haha", None), ("my sister got a new job", None)):
    d = go(q)
    check("small talk: " + q, d["index"] == "small_talk" and not d["use_vision"] and training_sets.small_answer(q) == says, (d, training_sets.small_answer(q)))
    check("which never moves him", robot_language.parse(q) is None)
for q in ("Alright, I'm outta here", "alright im out of here", "Well, I gotta go", "ok I have to run", "I'm heading home now", "I'm gonna head out", "see ya", "See you Monday", "catch you later man", "Goodnight Twisty",
          "I should get going", "we're leaving", "Peace out", "I think I'll call it a night", "talk to you tomorrow", "I'm off", "Alright, thanks"):
    check("a goodbye in other words: " + q, go(q)["index"] == "small_talk" and training_sets.small_answer(q) and robot_language.parse(q) is None, (go(q), training_sets.small_answer(q)))
for q in ("I have to run a test", "go home", "let's go", "leave", "get out of here", "how do I get out of here", "I need to go to the store", "turn off", "are we leaving", "see the cup"):
    check("no goodbye: " + q, not training_sets.is_goodbye(q) and training_sets.small_answer(q) is None)
for q in ("my knee hurts when I walk", "I want to know the capital of Japan", "I need help with my math", "I am having chest pain", "capital of France", "weather tomorrow", "who are you", "what can you do",
          "you should turn left", "drive forward", "don't stop", "play some music", "that motorcycle, what color is it", "is there a motorcycle in front of you", "remember that my name is Dave", "this is a red cup"):
    check("not small talk: " + q, go(q)["index"] != "small_talk" and training_sets.small_answer(q) is None, go(q))
check("nor any question of the exam", not [q for q, a in questions if a != "small_talk" and go(q)["index"] == "small_talk"])
weight_index.record_example("small_talk", {"type": "correction", "prompt": "Ok Im outta here lol", "response": "OK, see you later!", "correction": "Drive safe!"})
for q in ("huh", "Huh?", "hmm", "Hmm...", "uh", "um, uh", "eh?"):
    check("only a filler: " + q, go(q)["index"] == "small_talk" and training_sets.small_answer(q) == training_sets.SAY_AGAIN, (go(q), training_sets.small_answer(q)))
for q in ("uh huh", "Uh-huh.", "yes", "um what is the capital of France", "what", "huh, where is the drill"):
    check("more than a filler: " + q, training_sets.small_answer(q) != training_sets.SAY_AGAIN, training_sets.small_answer(q))
check("a correction counts at once", training_sets.small_answer("ok im outta here lol") == "Drive safe!")
training_sets.install()
check("and stays", training_sets.small_answer("ok im outta here lol") == "Drive safe!" and weight_index.is_protected_index(weight_index.get_index("small_talk")))
check("a point is not always for drawing", go("what is the boiling point of water")["index"] == "general" and go("point at the cup")["index"] == "vision_overlay")

lora = lora_trainer.lora_path_for("router")
os.makedirs(os.path.dirname(lora), exist_ok=True)
with open(lora, "wb") as f:
    f.write(b"GGUF")
data = weight_index._read()
for e in data["adapters"]:
    if e["id"] == "router":
        e["path"] = lora
weight_index._write(data)
check("trained, but never tested: still the rules", not agent_router.router_proven())
experts._change("router", grade={"by": {"general": [9, 10]}, "tests": [1, 5], "left": 1})
check("bad at the test: still the rules", not agent_router.router_proven())
experts._change("router", grade={"by": {"general": [9, 10]}, "tests": [4, 5], "left": 1})
check("good at it: it chooses", agent_router.router_proven())
wrong = [(q, a, go(q, a)["index"]) for q, a in questions if go(q, a)["index"] != a]
print("     right with the rules %d, with a router that is always right %d, of %d" % (rules, len(questions) - len(wrong), len(questions)))
check("a right choice is hardly ever overruled", len(wrong) <= 3, wrong)
check("its choice decides", go("cats and dogs", "robot_control")["index"] == "robot_control" and go("cats and dogs", "general")["index"] == "general")
asked.clear()
check("where the rules are certain, it isn't asked", [go(q, "general")["index"] for q in ("how old are you", "who invented the wheel", "plan a route to the kitchen", "is my car outside", "box the dog", "how are you")]
      == ["about_twisty", "general", "robot_control", "vision_scene", "vision_overlay", "small_talk"] and not asked, asked)
check("but drawing and the camera are certain", go("draw a circle around the cup", "general")["index"] == "vision_overlay" and go("what do you see", "vision_scene")["use_vision"]
      and go("is there a person in the room", "general")["index"] == "vision_scene")
check("a reply that makes no sense: the rules", go("drive forward", "no_such_index")["index"] == "robot_control")
was = open(weight_index.INDEX_FILE).read()
agent_router.decide("how do airplanes fly", {"index": "general", "method": "model"})
check("deciding alone changes nothing", open(weight_index.INDEX_FILE).read() == was)

# ---- the exam: what answers in the end counts
item = {"q": "draw a circle around the cup", "a": "vision_overlay"}
reply[0] = '{"index": "general", "use_vision": false}'
check("graded: the index that answers", exam.answer("choosing", item, True)[1])
state = {"items": [{"id": "old", "q": "x", "a": "general"}], "version": 1, "plain": {"old": 1}, "runs": [{"version": 1}]}
items, _ = exam._questions("choosing", state)
check("results from before are not compared with these", state["version"] == 2 and not state["plain"] and len(items) > 50 and exam._questions("choosing", state)[0] == items and state["version"] == 2)

# ---- a kind of thing is not something in front of him: "What color is an apple" went to the camera, and he said "Apple."
kinds = ["What color is an apple", "what color is an apple?", "What colour are bananas?", "what color is grass", "what color is the sky", "what color is a giraffe tongue",
         "what color do you get when you mix blue and yellow", "what does a cat look like", "how far away is the moon"]
seen = ["what color is the apple", "what color is the door", "what color is this", "what color is it", "what color is my shirt", "what color are the walls", "what color is a box on the table",
        "what color is that car", "what color are you wearing", "what color do you see", "what does the room look like", "how far is the chair"]
went = {q: agent_router.decide(q, agent_router.keyword_route(q)) for q in kinds + seen}
check("a question about a kind of thing goes to general, without a picture", all(went[q]["index"] == "general" and not went[q]["use_vision"] for q in kinds), {q: went[q]["index"] for q in kinds})
check("one about a thing in front of him gets the picture", all(went[q]["index"] in ("vision_scene", "vision_overlay") and went[q]["use_vision"] for q in seen), {q: went[q]["index"] for q in seen})
went = [agent_router.decide(q, {"index": "vision_scene", "use_vision": True, "method": "model"}) for q in kinds]
check("also if the trained router picks the camera", all(d["index"] == "general" and not d["use_vision"] for d in went), went)

# ---- Wikipedia is not asked what he can see, what he shall draw, or what belongs to an index of yours
experts.add({"name": "Bee keeping", "about": "Bees", "sayings": ["when is honey harvested in autumn"]})
own = ["what is on the table", "what color is the door", "draw a box around the chair", "is the door open", "When is honey harvested in autumn?"]
world = ["who was Nikola Tesla", "what is the capital of France", "how many states are in Germany", "where is the Eiffel Tower", "how tall is Mount Everest"]
check("his own questions stay on the robot, facts are looked up", all(agent_router.no_fact(q) for q in own) and not any(agent_router.no_fact(q) for q in world),
      ([q for q in own if not agent_router.no_fact(q)], [q for q in world if agent_router.no_fact(q)]))
import lookups
went = []
lookups._pages = lambda words: went.append(words) or []
lookups._load()["web"] = True
for q in own + world:
    lookups.chat(q, facts=not agent_router.no_fact(q))
check("only the facts went out", len(went) == len(world), went)
experts.start_over("bee_keeping", True)

# ---- topics from before
for i in ("capital_japan", "welding"):
    weight_index.create_index(i, auto_created=True, keywords=[i.split("_")[-1]])
weight_index.record_example("capital_japan", {"type": "good", "prompt": "what is the capital of Japan", "response": "Tokyo."})
for q in ("rod", "gas", "mask"):
    weight_index.record_example("welding", {"type": "good", "prompt": "which %s for welding" % q, "response": q})
lines = [i for i, _ in agent_router.catalog_lines()]
check("one with a single lesson gets no messages and isn't in the router's list", "capital_japan" not in lines and go("what is the capital of Japan", "capital_japan")["index"] == "general")
check("nor is the router taught to send anything there", not [p for p in agent_router.build_router_training_pairs(500) if p["target_index"] == "capital_japan"])
check("one with three does", "welding" in lines and go("welding gloves", "general")["index"] == "welding", go("welding gloves", "general"))
check("the page lists the first", [e["id"] for e in weight_index.list_indices() if experts.unused(e)] == ["capital_japan"])
r = experts.tidy(["capital_japan", "welding", "general", "nope"])
check("only what is of no use is deleted, and its lessons stay on the disk", r["deleted"] == ["capital_japan"] and weight_index.get_index("welding") and weight_index.get_index("general")
      and any(f.startswith("capital_japan") and f.endswith(".off") for f in os.listdir(weight_index.DATASETS_DIR)), r)
check("nothing to delete: it says so", not experts.tidy(None)["ok"])

# ---- merging
weight_index.create_index("weldings", auto_created=True)
agent_router.record_routing_example("what rod for thin steel", "weldings", False, source="correction:person")
weight_index.merge_similar_indices()
got = [p for p in agent_router.router_training_pairs(500) if "thin steel" in p["prompt"]]
check("what the router learned about a merged index goes along", weight_index.get_index("weldings") is None and [(p["target_index"], json.loads(p["reply"])["index"]) for p in got] == [("welding", "welding")], got)
agent_router.record_routing_example("what rod for thin steel", "general", False, source="correction:feedback")
check("a corrected answer doesn't change a confirmed route", [p["target_index"] for p in agent_router.router_training_pairs(500) if "thin steel" in p["prompt"]] == ["welding"])
shutil.rmtree(W, ignore_errors=True)
# ---- similar indices that a person made, next to his own, and many of them
for name, (about, said) in varied["topics"].items():
    experts.add({"name": name, "about": about, "sayings": said})
agent_router.router_proven = lambda: False
n, lost = sent()
check("with similar indices of a person: %d of %d" % (n - len(lost), n), len(lost) <= 0.05 * n, lost)
reads = [0]
real_records, agent_router._router_records = agent_router._router_records, lambda: reads.__setitem__(0, reads[0] + 1) or real_records()
for q in ("when do I plant tomatoes", "why does my chain squeak", "what do you see"):
    agent_router.decide(q, agent_router.route(q))
check("what people said belongs where is read once, not for each message", reads[0] <= 1, reads)
agent_router.record_routing_example("do crows like shiny things", "garden", False, source="correction:person")
check("and again when somebody adds one", agent_router.decide("do crows like shiny things", agent_router.route("do crows like shiny things"))["index"] == "garden")
loaded = [{"id": k, "path": os.path.join(W, "%d.gguf" % k), "scale": 1.0} for k in range(3)]
open(loaded[1]["path"], "w").close()
weight_index.get_lora_adapters = lambda *a, **k: loaded
data = weight_index._read()
next(e for e in data["adapters"] if e["id"] == "garden")["path"] = loaded[1]["path"]
weight_index._write(data)
sent_with, posts = [], []
agent_router.llama_chat = lambda messages, lora=None, **k: sent_with.append([x["scale"] for x in lora]) or "ok"
weight_index._http_json = lambda method, *a, **k: posts.append(method)
swaps = [agent_router.execute("hello", i, False)[1] for i in ("garden", "general", "garden")]
check("each question carries its own weights, all others off, and nothing else is sent for a switch", sent_with == [[0.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 1.0, 0.0]] and not posts
      and [x["lora_applied"] for x in swaps] == [True, False, True], (sent_with, posts))

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
