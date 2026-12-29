#!/usr/bin/env python3
"""Nothing goes to an API unless a person asked. Run: python3 jetson-native/test_api_use.py"""
import glob
import json
import os
import re
import sys
import tempfile
import threading

TMP = tempfile.mkdtemp(prefix="api-use-")
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, XAI_API_KEY="k", ANTHROPIC_API_KEY="k", AGENT_SKIP_LLAMA_RESTART="1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent_router
import agent_server
import api_use
import lora_trainer
import weight_index

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


went = []


class Answer(object):
    def __init__(self, data):
        self.data = data

    def read(self):
        return json.dumps(self.data).encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def urlopen(req, timeout=None):
    url = req.full_url
    went.append((url, req.data))
    if "anthropic" in url:
        return Answer({"content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn"})
    return Answer({"choices": [{"message": {"content": '{"things": [], "walls": []}'}, "finish_reason": "stop"}]})


agent_router.urllib.request.urlopen = urlopen
agent_router.get_provider_key = lambda p: "k"
jpg = b"\xff\xd8jpeg"
out = lambda: [u for u, _ in went if "127.0.0.1" not in u and "localhost" not in u]


def refused(run):
    try:
        run()
    except RuntimeError as e:
        return "Nobody asked" in str(e)
    return False


for p in agent_router.PROVIDER_ORDER:
    if p != "base44":
        check("refused without a person: " + p, refused(lambda: agent_router.call_provider(p, "s", "t", image_jpeg=jpg)))
check("the older ways too", refused(lambda: agent_router.ask_grok("hi")) and refused(lambda: agent_router.ask_claude("hi")) and refused(lambda: agent_router._post_json_text("https://base44.app/x", {})))
check("and nothing went out", out() == [] and api_use.recent() == [], went)
agent_router.handle_chat("what do you see", image_jpeg=jpg, detections={"detections": []})
check("an ordinary message stays here", out() == [] and api_use.recent() == [], out())
r = agent_router.handle_chat("what do you see", image_jpeg=jpg, ask_api_flag=True, provider="claude")
check("Ask sends once and says what", len(out()) == 1 and r["sent"] == "Sent to Claude: text and a camera picture", (r.get("sent"), r.get("error"), out()))
row = api_use.recent()[0]
check("written down", row["api"] == "Claude" and row["what"] == "Your question in the chat" and row["pictures"] == 1 and row["ok"] is True and "k" not in (row["model"],), row)
r = agent_router.handle_chat("/grok hello there")
check("a typed command too, without a picture", len(out()) == 2 and r["sent"].endswith("text only"), r.get("sent"))
check("the permission ends with the answer", refused(lambda: agent_router.call_provider("grok", "s", "t")))
got = []
with api_use.asked("x"):
    t = threading.Thread(target=lambda: got.append(refused(lambda: agent_router.call_provider("grok", "s", "t"))))
    t.start()
    t.join()
check("and does not spread to other threads", got == [True])

# ---- what an API answers is a lesson
say = ["Paris is the capital of France."]


def answer(req, timeout=None):
    went.append((req.full_url, req.data))
    return Answer({"choices": [{"message": {"content": say[0]}, "finish_reason": "stop"}]})


agent_router.urllib.request.urlopen = answer
pairs = lambda i: [(p["prompt"], p["reply"], bool(p.get("image_path"))) for p in lora_trainer.training_pairs(i)]
q = "What is the capital city of France?"
r = agent_router.handle_chat("/grok " + q)
mine = (q, say[0], False)
check("an answer becomes a lesson", mine in pairs(r["index"]) and "Kept as a lesson" in r["lesson"], (r.get("lesson"), pairs(r["index"])))
shots = weight_index.few_shot_messages(r["index"], 3, "tell me the capital city of France")
check("and helps the local model at once", [m["content"] for m in shots] == [q, say[0]], shots)
i = r["index"]
weight_index.record_example(i, {"type": "bad", "prompt": q, "response": say[0], "bad_reply": say[0]})
check("not if it is rated bad", mine not in pairs(i))
weight_index.record_example(i, {"type": "good", "prompt": q, "response": say[0]})
check("once, if it is rated good", pairs(i).count(mine) == 1)
before = len(pairs(i))
r = agent_router.handle_chat("/grok and what about that one?")
check("a question that needs the talk before it is no lesson", "Not kept" in r["lesson"], r)
say[0] = "A red chair next to a door."
r = agent_router.handle_chat("what do you see", image_jpeg=jpg, ask_api_flag=True, provider="grok")
check("one about the camera is kept with its picture", ("what do you see", say[0], True) in pairs(r["index"]), (r.get("lesson"), r.get("index"), pairs(r["index"])))
r = agent_router.handle_chat("what do you see", ask_api_flag=True, provider="grok")
check("and without a picture not at all", "Not kept" in r["lesson"], r)
agent_server._map_lesson("grok", jpg, "I see a couch on the left.")
check("a look around teaches the camera index", ("What do you see?", "I see a couch on the left.", True) in pairs(agent_server._review_index()))
agent_router.urllib.request.urlopen = urlopen
n = len(out())
agent_server._map_picture("grok", "s", "t", [jpg, jpg])
check("Look around: both cameras in one request", len(out()) == n + 1 and api_use.recent()[0]["pictures"] == 2 and api_use.recent()[0]["what"].startswith("Look around"))
agent_server._map_picture("grok", "s", "t", [jpg, jpg], what="restitch")
check("Re-stitch: one request, under its own name", len(out()) == n + 2 and api_use.recent()[0]["pictures"] == 2 and api_use.recent()[0]["what"] == "Re-stitch his map")
n += 1
job = lora_trainer.new_job("general", "fix_model")
lora_trainer._rebuild_fix({"index": "general", "provider": "grok", "prompt": "p", "bad_reply": "b"})(job)
check("a fix cut off by a restart does not ask again by itself", len(out()) == n + 1 and job["state"] == "error" and "Press Fix model again" in job["message"], job)
agent_router.supervised_fix("output", "grok", "p", "b")
check("Fix output", len(out()) == n + 2 and api_use.recent()[0]["what"] == "Fix output")


def broken(req, timeout=None):
    raise OSError("no network")


agent_router.urllib.request.urlopen = broken
agent_router.handle_chat("/grok hello")
check("a request that failed is on the list as well", api_use.recent()[0]["ok"] is False)
api_use._ROWS[0] = None
check("the list survives a restart", len(api_use.recent()) == len(out()) + 1 and api_use.recent()[0]["ok"] is False, len(api_use.recent()))
check("no keys or texts in it", set(api_use.recent()[0]) == {"at", "api", "model", "what", "pictures", "kb", "ok"})

# every place that gives the permission is one that a person starts, and nothing goes around the door
found = sorted((os.path.basename(f), w) for f in glob.glob(os.path.join(HERE, "*.py")) if not os.path.basename(f).startswith("test_")
               for w in re.findall(r'api_use\.asked\("([^"]+)"\)', open(f, encoding="utf-8").read()))
check("who may ask", found == [("agent_router.py", "Fix model"), ("agent_router.py", "Fix model"), ("agent_router.py", "Fix output"), ("agent_router.py", "Your question in the chat"),
                               ("agent_server.py", "Describe a picture in the review list"), ("agent_server.py", "Look around, on his map"), ("agent_server.py", "Name everything on his map"), ("agent_server.py", "Re-stitch his map"), ("camera_set.py", "Camera training set: Label and train"),
                               ("map_share.py", "Where is he? One photo and the names on the maps in the app")], found)
used = [m for m in list(sys.modules.values()) if (getattr(m, "__file__", "") or "").startswith(HERE)]
hosts = "api.x.ai|api.anthropic|api.openai|generativelanguage|openrouter.ai|base44.app"
around = sorted(set(os.path.basename(m.__file__) for m in used if re.search(hosts, open(m.__file__, encoding="utf-8").read())) - {"agent_router.py", "test_api_use.py"})
check("no other part of him knows the address of an API", around == [], around)
print("RESULT %d passed, %d failed" % (sum(results), len(results) - sum(results)))
sys.stdout.flush()
os._exit(0 if all(results) else 1)
