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

shutil.rmtree(TMP, ignore_errors=True)
print("%d failed" % len(FAILS))
sys.stdout.flush()
os._exit(1 if FAILS else 0)
