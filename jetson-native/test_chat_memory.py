#!/usr/bin/env python3
"""What the model gets to read of the chat: the last two exchanges, the right answers in place of the wrong ones, and no failed ones."""
import json
import os
import shutil
import sys
import tempfile
import threading
import urllib.request

TMP = tempfile.mkdtemp(prefix="chatmem_")
os.environ.update(HOME=TMP, AGENT_WEIGHTS_ROOT=os.path.join(TMP, "weights"), LLAMA_URL="http://127.0.0.1:9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import agent_server
import conversation_store
import lookups
import lora_trainer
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


def read():
    """What stood before the question, without the system prompt and the examples."""
    return [m["content"] for m in READ[1:-1]]


Q = "What color is an apple"
first = ask(Q, "Apple.")
ask(Q + "?", "Apple.")
ask("and a banana", "Yellow.")
check("he reads the exchanges before the question", read() == [Q, "Apple.", Q + "?", "Apple."], read())

r = post("/api/feedback", type="correction", correction="Red.", prompt=Q, response="Apple.", index="general", message_id=first["assistant_message_id"], conversation_id=first["conversation_id"])
check("a corrected answer is saved as a lesson", r["saved"] and [x["correction"] for x in weight_index.load_examples("general") if x["type"] == "correction"] == ["Red."], r)
seen = agent_server._history_snapshot()
check("and stands in the place of the wrong one, each time he said it", [h["text"] for h in seen] == [Q, "Red.", Q + "?", "Red.", "and a banana", "Yellow."], seen)
check("also after a restart", [h["text"] for h in conversation_store.history_for_model()][:4] == [Q, "Red.", Q + "?", "Red."])
shown = conversation_store.get()["messages"][1]
check("the chat still shows what he said, and the correction", shown["content"] == "Apple." and (shown["corrected"], shown["corrected_by"]) == ("Red.", "you"), shown)

import practice
post("/api/feedback", type="bad", prompt="what color is an orange", response="A picture.", index="vision_scene")
check("Bad: it waits for the right answer", [b["response"] for b in practice.bad_answers()] == ["A picture."])
r = post("/api/feedback", type="correction", correction="Orange.", prompt="what color is an orange", response="A picture.", index="vision_scene")
check("a lesson goes to the skill that answers this question now, not to the camera that wrongly did", r["index"] == "general" and "general" in r["note"], r)
check("and it leaves the list", practice.bad_answers() == [])
r = post("/api/feedback", type="correction", correction="It is brown.", prompt="what color is the door", response="Blue.", index="vision_scene")
check("one about the picture stays with the camera", r["index"] == "vision_scene", r)

last = ask("Tell me about grass", "It is blue.")
post("/api/feedback", type="bad", prompt="Tell me about grass", response="It is blue.", index="general", message_id=last["assistant_message_id"], conversation_id=last["conversation_id"])
texts = lambda: [h["text"] for h in agent_server._history_snapshot()]
check("an answer that was rated Bad isn't read any more, nor its question", "It is blue." not in texts() and "Tell me about grass" not in texts(), texts())
post("/api/feedback", type="good", prompt="Tell me about grass", response="It is blue.", index="general", message_id=last["assistant_message_id"], conversation_id=last["conversation_id"])
check("rated Good after all, it is", texts()[-2:] == ["Tell me about grass", "It is blue."], texts())

before, lessons = texts(), len(lora_trainer.training_pairs("general"))
r = ask("Tell me about cows", RuntimeError("HTTP 500"))
check("an error is shown", r["reply"].startswith("Local model error") and r["no_answer"], r)
check("but he doesn't read it, now or after a restart", texts() == before == [h["text"] for h in conversation_store.history_for_model()], texts())
check("and it is no lesson", len(lora_trainer.training_pairs("general")) == lessons)
conv = conversation_store.ensure_active()
conversation_store.append_turn(conv["id"], "an old one", {"reply": "Local model error: timed out", "index": "general"})
conversation_store.append_assistant(conv["id"], "Model weights updated.", {"kind": "fix", "fix_mode": "model"})
check("nor errors from before, nor news about his training", [h["text"] for h in conversation_store.history_for_model()] == before)

agent_router.call_provider = lambda *a, **k: "It is green."
r = post("/api/fix", mode="output", provider="grok", prompt="Tell me about grass", response="It is blue.", index="general", message_id=last["assistant_message_id"], conversation_id=last["conversation_id"])
check("the right answer of an API takes the place too, once", r.get("ok") and texts()[-2:] == ["Tell me about grass", "It is green."] and texts().count("It is green.") == 1, (r, texts()))
r = post("/api/feedback", type="correction", correction="Grass is a plant.", prompt="Tell me about grass", response="It is green.", index="general", message_id=r["assistant_message_id"], conversation_id=last["conversation_id"])
check("and can be corrected again", texts()[-1] == "Grass is a plant.", texts())

for n in range(30):
    ask("Tell me about number %d" % n, "It is %d." % n)
r = ask("and the next one", "31")
check("of a long chat he reads the last two exchanges", [t for t in read() if "number" in t] == ["Tell me about number 28", "Tell me about number 29"] and r["context_messages"] == 5, (r.get("context_messages"), read()))

server.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d failed" % len(FAILS))
os._exit(1 if FAILS else 0)
