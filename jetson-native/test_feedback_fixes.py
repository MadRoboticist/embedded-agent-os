#!/usr/bin/env python3
"""Tests for Good/Bad supervised feedback and explicit Grok/Claude fixes."""
import os
import sys
import ast
import json
import shutil
import tempfile
import threading
import urllib.request
import urllib.error

TMP = tempfile.mkdtemp(prefix="gb9_")
HOME = os.path.join(TMP, "home")
os.makedirs(os.path.join(HOME, ".config", "agent"))
os.environ["HOME"] = HOME
os.environ["AGENT_WEIGHTS_ROOT"] = os.path.join(TMP, "weights")
os.environ["LLAMA_URL"] = "http://127.0.0.1:9"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_index
import agent_router
import agent_server

PASS = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError("FAIL %s %s" % (name, detail))
    PASS.append(name)
    print("PASS", name)


CALLS = []
MOCK = {"reply": ""}


def fake_call(provider, system, user_text, image_jpeg=None, max_tokens=900, model=None):
    CALLS.append({"provider": provider, "system": system, "user": user_text, "image": image_jpeg,
                  "model": model})
    r = MOCK["reply"]
    if isinstance(r, Exception):
        raise r
    return r


agent_router.call_provider = fake_call


class FakeVision(object):
    def __init__(self):
        self.img = b"\xff\xd8\xff\xe0fakejpeg"

    def get_latest_detections(self):
        return {"detections": [{"label": "cup"}], "status": "ok"}

    def get_latest_raw_jpeg(self, max_width=512, quality=80):
        return self.img

    def get_latest_jpeg(self):
        return self.img


agent_server.VISION = FakeVision()
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
PORT = server.server_address[1]
threading.Thread(target=server.serve_forever, daemon=True).start()


def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path),
                                 data=json.dumps(body).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            return r.getcode(), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=20) as r:
        return r.read().decode("utf-8")


def ds(index_id):
    return weight_index.load_examples(index_id)


def count_in_index(index_id):
    return weight_index.get_index(index_id).get("example_count")


try:
    weight_index.ensure_index()

    # ---- Good
    before = len(ds("general"))
    code, res = post("/api/feedback", {"type": "good", "prompt": "hi", "response": "hello", "index": "general"})
    recs = ds("general")
    check("good saved", code == 200 and res.get("saved") and len(recs) == before + 1)
    check("good record", recs[-1]["type"] == "good" and recs[-1].get("rating") == "good" and recs[-1]["response"] == "hello")
    check("good example_count increment", count_in_index("general") == len(recs), str(count_in_index("general")))
    check("good no external call", len(CALLS) == 0)

    # ---- Bad
    before = len(ds("vision_scene"))
    code, res = post("/api/feedback", {"type": "bad", "prompt": "what do you see?", "response": "a dog", "index": "vision_scene"})
    recs = ds("vision_scene")
    check("bad saved", code == 200 and res.get("saved") and len(recs) == before + 1)
    check("bad record", recs[-1]["type"] == "bad" and recs[-1].get("bad_reply") == "a dog")
    check("bad triggers NO external API call", len(CALLS) == 0)
    code, res = post("/api/feedback", {"type": "bogus", "prompt": "x"})
    check("invalid feedback type rejected", code == 400)

    # ---- Fix output (Grok) with overlay
    MOCK["reply"] = 'A red cup is on the left.\nOVERLAY: [{"type":"box","x":100,"y":200,"w":150,"h":180,"label":"cup","color":"#38bdf8"}]'
    before = len(ds("vision_scene"))
    code, res = post("/api/fix", {"mode": "output", "provider": "grok", "prompt": "what do you see?",
                                  "response": "a dog", "index": "vision_scene"})
    check("fix output grok ok", code == 200 and res.get("ok"), json.dumps(res))
    check("fix output grok called once", len(CALLS) == 1 and CALLS[-1]["provider"] == "grok")
    check("fix output sends prompt/bad/index/image",
          "what do you see?" in CALLS[-1]["user"] and "a dog" in CALLS[-1]["user"]
          and "vision_scene" in CALLS[-1]["user"] and CALLS[-1]["image"] == FakeVision().img)
    check("fix output reply + overlay", res.get("reply") == "A red cup is on the left." and len(res.get("overlays") or []) == 1)
    check("fix output overlay applied to video", len(agent_server.get_overlays()) == 1)
    recs = ds("vision_scene")
    last = recs[-1]
    check("fix output logged", len(recs) == before + 1 and last.get("source") == "grok_fix_output"
          and last.get("bad_reply") == "a dog" and last.get("corrected_reply") == "A red cup is on the left."
          and len(last.get("overlays") or []) == 1, json.dumps(last))
    fs = weight_index.few_shot_messages("vision_scene", 3)
    check("teacher correction used as few-shot", any(m["content"] == "A red cup is on the left." for m in fs))

    # ---- Fix output (Claude)
    MOCK["reply"] = "The cup is red and on the left side of the table."
    code, res = post("/api/fix", {"mode": "output", "provider": "claude", "prompt": "what do you see?",
                                  "response": "a dog", "index": "vision_scene"})
    last = ds("vision_scene")[-1]
    check("fix output claude ok", res.get("ok") and res.get("reply") == MOCK["reply"] and CALLS[-1]["provider"] == "claude")
    check("fix output claude logged", last.get("source") == "claude_fix_output" and last.get("bad_reply") == "a dog"
          and last.get("corrected_reply") == MOCK["reply"])

    # ---- Fix model (Grok)
    orig = weight_index.get_index("robot_control")
    orig_prompt = orig.get("system_prompt")
    MOCK["reply"] = ('Here is the patch:\n```json\n' + json.dumps({
        "diagnosis": "The prompt does not ask for a step list. The reply was vague.",
        "system_prompt": "You are the robot control helper. Reply with a numbered list of short motion steps.",
        "keywords": ["drive", "Turn", "motors"],
        "overlay_hint": "",
        "retrain_recommended": True,
        "training_note": "Collect ~25 examples and train a LoRA.",
    }) + '\n```')
    before = len(ds("robot_control"))
    code, res = post("/api/fix", {"mode": "model", "provider": "grok", "prompt": "drive forward",
                                  "response": "ok", "index": "robot_control"})
    check("fix model grok ok", code == 200 and res.get("ok"), json.dumps(res))
    sent = CALLS[-1]["user"]
    check("fix model sends config", all(k in sent for k in ['"id"', '"description"', '"system_prompt"', '"keywords"',
                                                           '"overlay_hint"', '"example_count"', '"lora_path"']))
    with open(weight_index.INDEX_FILE) as f:
        disk = json.load(f)
    ent = [e for e in disk["adapters"] if e["id"] == "robot_control"][0]
    check("fix model prompt updated on disk", ent["system_prompt"].startswith("You are the robot control helper. Reply with a numbered"))
    check("fix model keywords updated", ent.get("keywords") == ["drive", "turn", "motors"], str(ent.get("keywords")))
    hist = ent.get("prompt_history") or []
    check("fix model prompt_history preserved", len(hist) == 1 and hist[0]["system_prompt"] == orig_prompt
          and ent.get("previous_system_prompt") == orig_prompt, json.dumps(hist))
    check("fix model no tmp left", not os.path.exists(weight_index.INDEX_FILE + ".tmp"))
    last = ds("robot_control")[-1]
    check("fix model logged", len(ds("robot_control")) == before + 1 and last["type"] == "model_fix"
          and last["source"] == "grok_fix_model" and last["bad_reply"] == "ok"
          and last["previous_system_prompt"] == orig_prompt, json.dumps(last))
    check("fix model summary", "Diagnosis:" in res.get("summary", "") and "prompt_history" in res.get("summary", "")
          and "retraining recommended" in res.get("summary", ""), res.get("summary"))

    # ---- Fix model (Claude), second change keeps both history entries
    prev2 = ent["system_prompt"]
    MOCK["reply"] = json.dumps({"diagnosis": "Needs safety note.",
                                "system_prompt": "You are the robot control helper. List steps and mention safety.",
                                "retrain_recommended": False})
    code, res = post("/api/fix", {"mode": "model", "provider": "claude", "prompt": "drive forward",
                                  "response": "ok", "index": "robot_control"})
    ent = weight_index.get_index("robot_control")
    hist = ent.get("prompt_history") or []
    check("fix model claude ok", res.get("ok") and CALLS[-1]["provider"] == "claude")
    check("fix model claude history grows", len(hist) == 2 and hist[1]["system_prompt"] == prev2
          and hist[0]["system_prompt"] == orig_prompt and hist[1]["provider"] == "claude")
    check("fix model claude keywords kept when omitted", ent.get("keywords") == ["drive", "turn", "motors"])
    check("fix model claude logged", ds("robot_control")[-1]["source"] == "claude_fix_model")

    # ---- Fix model non-JSON reply changes nothing
    MOCK["reply"] = "I cannot help with that."
    snap = json.dumps(weight_index.get_index("robot_control"), sort_keys=True)
    code, res = post("/api/fix", {"mode": "model", "provider": "grok", "prompt": "x", "response": "y", "index": "robot_control"})
    check("fix model non-json graceful", not res.get("ok") and "JSON" in res.get("error", ""))
    check("fix model non-json unchanged", json.dumps(weight_index.get_index("robot_control"), sort_keys=True) == snap)

    # ---- Missing keys (real call_provider path, no network because key check comes first)
    agent_router.call_provider = real_call = None
    import importlib
    importlib.reload(agent_router)
    os.environ.pop("ANTHROPIC_API_KEY", None)
    n_before = len(ds("general"))
    for prov in ("grok", "claude"):
        for mode in ("output", "model"):
            code, res = post("/api/fix", {"mode": mode, "provider": prov, "prompt": "hi", "response": "bad", "index": "general"})
            keyfile = "xai_key" if prov == "grok" else "anthropic_key"
            check("missing %s key %s" % (prov, mode), code == 200 and not res.get("ok")
                  and keyfile in res.get("error", ""), json.dumps(res))
    check("missing key logs nothing", len(ds("general")) == n_before)
    code, res = post("/api/fix", {"mode": "weird", "provider": "grok"})
    check("bad mode rejected", code == 400)
    code, res = post("/api/fix", {"mode": "output", "provider": "other"})
    check("bad provider rejected", code == 400)

    # provider network error graceful
    def boom(*a, **k):
        raise RuntimeError("HTTP 500 from api")
    agent_router.call_provider = boom
    code, res = post("/api/fix", {"mode": "output", "provider": "grok", "prompt": "hi", "response": "bad", "index": "general"})
    check("provider error graceful", code == 200 and not res.get("ok") and "HTTP 500" in res.get("error", ""))

    # ---- UI
    html = get("/")
    check("UI Correct removed", "Correct" not in html and "correction'" not in html and "What should it have said" not in html)
    check("UI Good/Bad present", "g.innerText = 'Good'" in html and "b.innerText = 'Bad'" in html)
    check("UI fix buttons present", all(x in html for x in ["Fix output (Grok)", "Fix output (Claude)",
                                                           "Fix model (Grok)", "Fix model (Claude)"]))
    check("UI Saved as good", "Saved as good" in html)
    check("UI Ask Grok/Claude kept", "Ask Grok" in html and "Ask Claude" in html)

    # ---- Python 3.6 AST
    for fn in ("agent_server.py", "agent_router.py", "weight_index.py"):
        src = open(os.path.join(HERE, fn)).read()
        ast.parse(src, feature_version=(3, 6))
        check("py36 ast " + fn, "from __future__ import annotations" not in src and ":=" not in src)
    print("\nALL %d CHECKS PASSED" % len(PASS))
finally:
    server.shutdown()
    shutil.rmtree(TMP, ignore_errors=True)
