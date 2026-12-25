#!/usr/bin/env python3
"""Fixing your own chat message afterwards, and keeping it out of the training data."""
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request

TMP = tempfile.mkdtemp(prefix="msgedit-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TEST_NO_EXIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import agent_server
import conversation_store
import lora_trainer
import speech
import weight_index

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


weight_index.ensure_index()
srv = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
speech.LISTENER = speech.Listener(lambda t, heard: None)


def post(path, **data):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (srv.server_port, path), data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        return json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
    except urllib.error.HTTPError as e:
        return json.loads(e.read().decode())


def turn(text, reply, heard=None):
    """What a chat turn leaves behind."""
    agent_router.record_routing_example(text, "general", False)
    weight_index.log_example("general", {"type": "interaction", "prompt": text, "response": reply})
    conv, u, b = conversation_store.append_turn(None, text, {"reply": reply, "index": "general"}, heard=heard)
    return dict(conversation_id=conv["id"], message_id=u["id"]), dict(
        conversation_id=conv["id"], message_id=b["id"], prompt=text, response=reply, index="general")


prompts = lambda: [p["prompt"] for p in lora_trainer.training_pairs("general")]
routes = lambda: [p["prompt"] for p in agent_router.router_training_pairs()]

mine, reply = turn("What is a robot?", "A machine.")
other, other_reply = turn("What is a cat?", "An animal.")
post("/api/feedback", type="good", **reply)
post("/api/feedback", type="good", **other_reply)
check("rated messages are training data", prompts() == ["What is a robot?", "What is a cat?"] and "What is a robot?" in routes())
r = post("/api/conversation/message", train=False, **mine)
check("excluded", r["ok"] and r["message"]["no_training"], r)
check("nothing of it is left to train on, the rest is", prompts() == ["What is a cat?"] and routes() == ["What is a cat?"], (prompts(), routes()))
check("the replies used as examples in prompts skip it too", all(
    x.get("prompt") != "What is a robot?" for x in weight_index.load_examples("general")))
post("/api/feedback", type="good", **reply)
post("/api/feedback", type="correction", correction="A machine with sensors.", **reply)
check("rating it later adds nothing", prompts() == ["What is a cat?"] and routes() == ["What is a cat?"], prompts())
r = post("/api/fix", mode="model", provider="grok", **reply)
check("Fix model refuses it", not r["ok"] and "excluded" in r["error"], r)
weight_index.record_example("general", {"type": "good", "prompt": "What is a robot?", "response": "Someone like me."})
check("the same question asked again is a separate matter", "What is a robot?" in prompts())
post("/api/conversation/message", train=True, **mine)
check("taking it back", prompts().count("What is a robot?") == 2 and "What is a robot?" in routes(), prompts())

weight_index.log_example("general", {"type": "web_learn_example", "topic": "cats", "prompt": "Tell me about cats", "ideal_reply": "Cats purr."})
m, _ = turn("learn about cats", "Learning.")
post("/api/conversation/message", train=False, **m)
check("what it made him read is excluded too", "Tell me about cats" not in prompts())

mine, reply = turn("turn lift", "What lift?", heard="turn lift")
post("/api/feedback", type="good", **reply)
r = post("/api/conversation/message", text=" turn  left ", remember=True, **mine)
check("fixed afterwards", r["ok"] and r["message"]["content"] == "turn left" and r["message"]["original"] == "turn lift", r)
check("the wrong words are not trained on", "turn lift" not in prompts() + routes())
check("the model's memory of the chat has the right words", [h["text"] for h in agent_server.HISTORY][-2] == "turn left")
check("its rating is open again", conversation_store.turn_of(None, reply["message_id"])[1].get("rating") is None)
check("he hears it right next time", speech.LISTENER.fixes == {"turn lift": "turn left"} and speech.LISTENER.final("twisty turn lift") == "turn left")
r = post("/api/conversation/message", text="turn right", **mine)
check("fixing twice keeps the first words", r["message"]["original"] == "turn lift")
check("a changed mind is not remembered", speech.LISTENER.fixes == {"turn lift": "turn left"})
mine, _ = turn("drive", "Where?", heard="drive")
check("heard right", post("/api/conversation/message", heard_right=True, **mine)["message"]["heard_right"])
check("typed messages can be fixed", post("/api/conversation/message", text="What is a dog?", **other)["message"]["content"] == "What is a dog?")
check("unknown message", not post("/api/conversation/message", message_id="nope", text="x")["ok"])
check("a reply is not yours to edit", not post("/api/conversation/message", message_id=reply["message_id"], text="x")["ok"])

srv.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
os._exit(1 if FAIL else 0)
