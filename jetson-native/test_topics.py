#!/usr/bin/env python3
"""The topic that a right answer goes to, and deleting a topic he once made himself, from the chat."""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

TMP = tempfile.mkdtemp(prefix="topics_")
os.environ.update(HOME=TMP, AGENT_WEIGHTS_ROOT=os.path.join(TMP, "weights"), LLAMA_URL="http://127.0.0.1:9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import agent_server
import conversation_store
import experts
import practice
import training_sets
import lookups
import weight_index

FAILS = []


def check(name, cond, detail=""):
    print("ok   " if cond else "FAIL ", name, "" if cond else detail)
    if not cond:
        FAILS.append(name)


SAYS, READ = ["Apple."], []


def chat(messages, **how):
    READ[:] = messages
    if isinstance(SAYS[0], Exception):
        raise SAYS[0]
    return SAYS[0]


agent_router.llama_chat = chat
agent_router.llama_context_size = lambda: 4096
weight_index.apply_index_weights = lambda i: {}
weight_index.lora_request_for = lambda i: ([], "")
weight_index.llama_state = lambda *a: None
lookups._load()["web"] = False
agent_server.VISION = None
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()


def post(path, **body):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (server.server_address[1], path), json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))


def ask(q, says):
    SAYS[0] = says
    return post("/api/chat", message=q)


def get(path):
    return json.loads(urllib.request.urlopen("http://127.0.0.1:%d%s" % (server.server_address[1], path), timeout=20).read().decode("utf-8"))


right = lambda i: [(r["prompt"], r.get("correction")) for r in weight_index.load_examples(i) if r.get("type") == "correction"]
training_sets.install()
agent_router.route = lambda q: agent_router.keyword_route(q)
BIKE, BYE = "Whatever you do, do not run into that motorcycle", "Ok Im outta here lol"

# ---- what the older version left behind
weight_index.create_index("whatever_run_motorcycle", description="x", auto_created=True)
weight_index.create_index("outta", description="x", auto_created=True)
weight_index.record_example("whatever_run_motorcycle", {"type": "bad", "prompt": BIKE, "response": "Run.", "bad_reply": "Run."})
weight_index.record_example("whatever_run_motorcycle", {"type": "correction", "prompt": "What is the capital of Peru?", "response": "Run.", "correction": "Lima."})
weight_index.record_example("whatever_run_motorcycle", {"type": "correction", "prompt": "What do you see?", "response": "Run.", "correction": "A motorcycle.", "image_path": "/x/a.jpg"})
weight_index.record_example("whatever_run_motorcycle", {"type": "correction", "prompt": "What color is the chair?", "response": "Run.", "correction": "Red."})
weight_index.record_example("whatever_run_motorcycle", {"type": "web_learn_example", "prompt": "What is this?", "ideal_reply": "A page."})
weight_index.record_example("outta", {"type": "bad", "prompt": BYE, "response": "Yes.", "bad_reply": "Yes."})

t = get("/api/topics?index=outta&prompt=" + urllib.request.quote(BYE))
ids = [x["id"] for x in t["topics"]]
check("small talk is picked for small talk", t["picked"] == "small_talk", t["picked"])
check("no made-up one without lessons is offered, nor what can't be taught", not set(ids) & {"outta", "router", "driving", "vision_overlay"} and {"general", "small_talk", "vision_scene"} <= set(ids), ids)
check("he knows which he made", sorted(t["made"]) == ["outta", "whatever_run_motorcycle"], t["made"])
check("the capital goes to general", get("/api/topics?index=outta&prompt=What%20is%20the%20capital%20of%20Peru")["picked"] == "general")

# ---- a person chooses
r = post("/api/feedback", type="correction", prompt=BIKE, response="Run.", correction="OK, I will watch out.", index="whatever_run_motorcycle", topic="small_talk")
check("the right answer is where a person said", r["saved"] and r["index"] == "small_talk" and (BIKE, "OK, I will watch out.") in right("small_talk") and not (BIKE, "OK, I will watch out.") in right("whatever_run_motorcycle"), r)
check("and he says it at once", agent_router.decide(BIKE, agent_router.route(BIKE))["index"] == "small_talk" and training_sets.small_answer(BIKE) == "OK, I will watch out.")
q = "How long is the big hose?"
r = post("/api/feedback", type="correction", prompt=q, response="No.", correction="Ten meters.", index="general", topic="general")
r = post("/api/feedback", type="correction", prompt=q, response="No.", correction="Twelve meters.", index="general", topic="about_twisty")
check("another topic later: it moves", right("general") == [] and (q, "Twelve meters.") in right("about_twisty"), (right("general"), right("about_twisty")))
check("the question goes there now", agent_router.decide(q, agent_router.route(q))["index"] == "about_twisty")
check("a topic that is gone", not experts.topics()["topics"] == [] and "gone" in str(agent_server.experts.delete_topic("nope")["error"]))
r = post("/api/feedback", type="correction", prompt="What is the capital of Chile?", response="No.", correction="Santiago.", index="outta")
check("without a choice it goes where the question belongs", r["index"] == "general", r)

# ---- an API button: only when it is pressed, to the chosen topic, and with a picture only for what he sees
sent = []
agent_router._call_fix_provider = lambda provider, system, text, image, *a, **k: sent.append((text, image)) or json.dumps({"diagnosis": "x", "corrected_reply": "Bye!", "training_examples": [{"prompt": "Alright, I am off to Mars", "ideal_reply": "Bye!"}]})
agent_router.lora_trainer.trainer_binary = lambda: "/bin/true"
agent_router.train_fix = lambda *a, **k: {"ok": True}
agent_server.frame_of = lambda i: b"\xff\xd8picture"
MARS = "Alright, I am off to Mars"
r = post("/api/feedback", type="bad", prompt=MARS, response="Ready?", index="general")
r = post("/api/feedback", type="correction", prompt=MARS, response="Ready?", correction="Safe travels!", index="general", topic="small_talk")
check("rating and teaching ask no API", r["saved"] and not sent)
saved = [x for x in weight_index.load_examples("small_talk") if x.get("prompt") == MARS]
check("small talk is saved without a picture", saved and not any("image" in k for x in saved for k in x) and "picture" not in r["note"], (saved, r))
post("/api/fix", mode="model", provider="grok", prompt=MARS, response="Ready?", index="general", topic="small_talk")
for _ in range(100):
    if sent and any(x.get("type") == "fix_model_example" and x.get("failed_prompt") for x in weight_index.load_examples("small_talk")):
        break
    time.sleep(0.05)
got = [x for x in weight_index.load_examples("small_talk") if x.get("failed_prompt") == MARS]
check("the training set of the button, too: no picture is sent", len(sent) == 1 and sent[0][1] is None and got and not any(x.get("image_path") for x in got), (sent, got))
check("and none of it goes to the topic that got it wrong", not [x for x in weight_index.load_examples("general") if x.get("failed_prompt") == MARS])
agent_router.start_fix_model_job, start = lambda *a, **k: sent.append((a, k["image_jpeg"])) or {"ok": False, "error": "x"}, agent_router.start_fix_model_job
post("/api/fix", mode="model", provider="grok", prompt="What do you see?", response="A cat.", index="vision_scene", message_id="m", topic="vision_scene")
check("a question about what he sees keeps its picture", sent[-1][1] == b"\xff\xd8picture", sent[-1])
agent_router.start_fix_model_job = start

# ---- deleting
for i in ("general", "small_talk", "robot_control", "vision_scene", "driving", "router", "about_twisty"):
    check("not to be deleted here: " + i, not post("/api/topics/delete", id=i)["ok"])
check("nor to a topic that isn't there", not post("/api/topics/delete", id="outta", to="nope")["ok"] and weight_index.get_index("outta"))
r = post("/api/topics/delete", id="whatever_run_motorcycle")
check("deleted, with its lessons moved", r["ok"] and r["moved"] == 4 and weight_index.get_index("whatever_run_motorcycle") is None, r)
check("each to its topic", ("What is the capital of Peru?", "Lima.") in right("general") and ("What do you see?", "A motorcycle.") in right("vision_scene"), (right("general"), right("vision_scene")))
check("without its picture it can't be learned as one about the camera", ("What color is the chair?", "Red.") in right("general") and len(right("vision_scene")) == 1)
r = post("/api/topics/delete", id="outta")
check("a bad answer still waits for its right one", r["ok"] and [(b["index"], b["prompt"]) for b in practice.bad_answers()] == [("small_talk", BYE)], practice.bad_answers())
check("the one that was corrected doesn't", BIKE not in [b["prompt"] for b in practice.bad_answers()])
check("twice is no harm", post("/api/topics/delete", id="outta").get("gone"))
weight_index.create_index("cat", description="x", auto_created=True)
weight_index.record_example("cat", {"type": "correction", "prompt": "What is the capital of Cuba?", "response": "x", "correction": "Havana."})
check("deleting all unused ones keeps their lessons, too", experts.tidy(["cat"])["ok"] and ("What is the capital of Cuba?", "Havana.") in right("general"))

# ---- the list "Answers you rated Bad", with the three from topics he had made up
OLD = ["No. Do NOT run lol", "Ok Im outta here lol", "Whatever you do, do not run into that motorcycle"]
for q in OLD:
    weight_index.record_example("general", {"type": "bad", "rating": "bad", "prompt": q, "response": "Run.", "bad_reply": "Run."})
check("each has its best fit picked", [experts.topics(q, "run")["picked"] for q in OLD] == ["small_talk"] * 3, [experts.topics(q, "run")["picked"] for q in OLD])
r = post("/api/feedback", type="correction", correction="Okay, I stay here.", prompt=OLD[0], response="Run.", index="run", topic="small_talk")
check("taught from the list: it goes to that topic, and leaves the list", r["index"] == "small_talk" and OLD[0] not in [b["prompt"] for b in practice.bad_answers()]
      and OLD[1] in [b["prompt"] for b in practice.bad_answers()], r)

# ---- off the list, and back
OLD = ["Please do not touch the %s" % w for w in ("stove", "saw", "paint")]
for q in OLD:
    weight_index.record_example("general", {"type": "bad", "rating": "bad", "prompt": q, "response": "Run.", "bad_reply": "Run."})
post("/api/feedback", type="correction", correction="I won't.", prompt=OLD[0], response="Run.", topic="small_talk")
bad = lambda: sorted(b["prompt"] for b in practice.bad_answers() if b["prompt"] in OLD)
off = lambda: sorted(b["prompt"] for b in practice.status()["skipped"] if b["prompt"] in OLD)
check("what has its right answer can't be brought back", not off() and not post("/api/feedback", type="back", prompt=OLD[0], response="Run.")["saved"], off())
post("/api/feedback", type="forget", prompt=OLD[1], response="Run.")
check("skipped: off the list, but still there", bad() == [OLD[2]] and off() == [OLD[1]], (bad(), off()))
r = post("/api/feedback", type="back", prompt=OLD[1], response="Run.")
check("brought back", r["saved"] and bad() == sorted(OLD[1:]) and not off(), (bad(), off()))
check("once is enough", not post("/api/feedback", type="back", prompt=OLD[1], response="Run.")["saved"] and len(bad()) == 2)
post("/api/feedback", type="forget", prompt=OLD[1], response="Run.")
check("it can be skipped again", off() == [OLD[1]])
MADE = "Do not climb that ladder please"
for name in ("ladder", "climb"):
    weight_index.create_index(name, description="x", auto_created=True)
    weight_index.record_example(name, {"type": "bad", "rating": "bad", "prompt": MADE + " " + name, "response": "Climb.", "bad_reply": "Climb."})
on_list = lambda: [b["prompt"] for b in practice.bad_answers()]
r = post("/api/train/experts", do="delete", id="ladder")
check("Delete on the Training tab keeps the ratings of a topic he made", r["ok"] and weight_index.get_index("ladder") is None and MADE + " ladder" in on_list(), (r, on_list()))
experts.start_over("climb", True)               # what Delete did before
check("one that was lost that way is found", MADE + " climb" not in on_list() and [b["prompt"] for b in practice.skipped()].count(MADE + " climb") == 1, practice.skipped())
r = post("/api/feedback", type="back", prompt=MADE + " climb", response="Climb.")
check("and comes back", r["saved"] and MADE + " climb" in on_list(), on_list())
post("/api/feedback", type="correction", correction="I won't.", prompt=MADE + " climb", response="Climb.", topic="small_talk")
check("with its right answer it is done, though the old file still has it", MADE + " climb" not in on_list() + [b["prompt"] for b in practice.skipped()])

# ---- for good
import glob
files = lambda: "".join(open(f).read() for f in glob.glob(os.path.join(weight_index.DATASETS_DIR, "*.jsonl*")))
pics = [agent_router.save_snapshot("general", b"\xff\xd8x", tag="p%d" % n) for n in range(2)]
W = ["Leave the %s where it is" % w for w in ("bucket", "rope", "drill", "crate")]
weight_index.create_index("bucket", description="x", auto_created=True)
for i, q, pic in (("general", W[0], pics[0]), ("bucket", W[1], pics[1]), ("bucket", W[2], pics[1]), ("general", W[3], None)):
    weight_index.record_example(i, dict({"type": "bad", "rating": "bad", "prompt": q, "response": "Moved.", "bad_reply": "Moved."}, **({"image_path": pic} if pic else {})))
weight_index.record_example("bucket", {"type": "correction", "prompt": "Is it full?", "response": "No.", "correction": "Yes, to the brim."})
experts.start_over("bucket", True)
post("/api/feedback", type="forget", prompt=W[0], response="Moved.")
out = lambda: sorted(b["prompt"] for b in practice.status()["skipped"] if b["prompt"] in W)
check("three are off the list", out() == sorted(W[:3]), out())
check("not one that is on the list, nor nothing at all", not post("/api/feedback", type="wipe", prompt=W[3], response="Moved.")["saved"] and W[3] in on_list())
r = post("/api/feedback", type="wipe", prompt=W[0], response="Moved.")
check("one: gone from the SSD with its picture, the others stay", r["saved"] and out() == sorted(W[1:3]) and W[0] not in files() and not os.path.exists(pics[0]), (r, out()))
post("/api/feedback", type="wipe", prompt=W[1], response="Moved.")
check("one of a deleted topic, too; a picture that another one uses stays", W[1] not in files() and W[2] in files() and "to the brim" in files() and os.path.exists(pics[1]))
r = post("/api/feedback", type="wipe", all=True)
s = practice.status()
check("all of them", r["saved"] and not s["skipped"] and s["skipped_n"] == 0 and W[2] not in files() and not os.path.exists(pics[1]), (r, s["skipped"]))
check("but what is on the list, and the right answers, stay", W[3] in on_list() and "to the brim" in files() and "I won't." in files())
check("a second time there is nothing", not post("/api/feedback", type="wipe", all=True)["saved"])

shutil.rmtree(TMP, ignore_errors=True)
print("%d failed" % len(FAILS))
sys.stdout.flush()
os._exit(1 if FAILS else 0)
