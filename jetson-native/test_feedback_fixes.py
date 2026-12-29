#!/usr/bin/env python3
"""Tests for Good/Bad supervised feedback and explicit Grok/Claude fixes."""
import os
import time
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

    # ---- Fix model (Grok): now trains LoRA weights instead of patching the prompt
    import lora_trainer
    TRAINED = []

    def fake_train(index_id, pairs=None, hparams=None, job=None, reason=""):
        TRAINED.append({"index": index_id, "pairs": list(pairs or []), "hparams": hparams, "reason": reason})
        return {"ok": True, "index": index_id, "lora_path": "/tmp/fake.gguf", "backup": None,
                "started_from": "base model (fresh LoRA)", "steps": 12, "rank": 8, "alpha": 8,
                "lr": 0.0003, "samples": len(pairs or []), "loss_start": 2.0, "loss_end": 1.0}

    def fake_execute(text, index_id, use_vision, detections=None, history=None, image_jpeg=None, vlm_mode=None):
        return "trained reply for " + text, {"detail": "mock"}, []

    lora_trainer.run_training = fake_train
    lora_trainer.trainer_binary = lambda: "/bin/true"
    agent_router.execute = fake_execute

    def wait_job(res, timeout=20):
        if not res.get("async"):
            return res
        deadline = time.time() + timeout
        while time.time() < deadline:
            st = json.loads(get("/api/train/status?job=" + res["job_id"]))
            if st.get("state") in ("done", "error"):
                out = dict(st.get("result") or {})
                out.setdefault("ok", st.get("state") == "done")
                if st.get("state") == "error":
                    out["ok"] = False
                    out["error"] = st.get("error") or out.get("error")
                return out
            time.sleep(0.1)
        return {"ok": False, "error": "timeout"}

    orig = weight_index.get_index("robot_control")
    orig_prompt = orig.get("system_prompt")
    batch = [{"prompt": "drive forward", "ideal_reply": "I would drive forward."},
             {"prompt": "go ahead", "ideal_reply": "I would move ahead."}]
    MOCK["reply"] = json.dumps({"diagnosis": "The reply was vague.", "training_examples": batch,
                               "lora": {"rank": 8, "alpha": 8, "lr": 0.0003, "steps": 12}})
    before = len(ds("robot_control"))
    code, res = post("/api/fix", {"mode": "model", "provider": "grok", "prompt": "drive forward",
                                  "response": "ok", "index": "robot_control"})
    check("fix model grok returns async job", code == 200 and res.get("ok") and res.get("async") and res.get("job_id"), json.dumps(res))
    res = wait_job(res)
    check("fix model grok ok", res.get("ok") and res.get("weights_updated"), json.dumps(res))
    sent = CALLS[-1]["user"]
    check("fix model sends config", all(k in sent for k in ['"id"', '"description"', '"system_prompt"', '"keywords"',
                                                           '"overlay_hint"']))
    check("fix model trained weights", len(TRAINED) == 1 and TRAINED[0]["index"] == "robot_control"
          and any(p["prompt"] == "go ahead" for p in TRAINED[0]["pairs"]), json.dumps(TRAINED))
    ent = weight_index.get_index("robot_control")
    check("fix model leaves system prompt alone", ent.get("system_prompt") == orig_prompt)
    recs = ds("robot_control")
    batch_recs = [r for r in recs if r.get("source") == "grok_fix_model_batch"]
    check("fix model batch logged", len(batch_recs) == 2 and batch_recs[0]["ideal_reply"] == "I would drive forward.")
    check("fix model summary has loss and new reply", "Loss" in res.get("summary", "")
          and "trained reply for drive forward" in res.get("summary", ""), res.get("summary"))
    check("fix model returns new local reply", res.get("reply") == "trained reply for drive forward")

    # ---- Fix model (Claude)
    MOCK["reply"] = json.dumps({"diagnosis": "Needs safety note.",
                                "training_examples": [{"prompt": "drive forward", "ideal_reply": "I would drive forward slowly."}]})
    code, res = post("/api/fix", {"mode": "model", "provider": "claude", "prompt": "drive forward",
                                  "response": "ok", "index": "robot_control"})
    res = wait_job(res)
    check("fix model claude ok", res.get("ok") and res.get("provider") == "claude", json.dumps(res))
    check("fix model claude logged", any(r.get("source") == "claude_fix_model_batch" for r in ds("robot_control")))

    # ---- One right answer first, a training set after it
    ask = {"provider": "grok", "prompt": "how many wheels do you have", "response": "Four hundred.", "index": "robot_control"}
    MOCK["reply"] = "I have six wheels."
    code, res = post("/api/fix", dict(ask, mode="output"))
    check("one right answer", res.get("ok") and res.get("reply") == "I have six wheels." and not res.get("async"), json.dumps(res))
    MOCK["reply"] = json.dumps({"diagnosis": "", "training_examples": [{"prompt": "How many wheels do you have", "ideal_reply": "Five."}, {"prompt": "count your wheels", "ideal_reply": "Six."}]})
    n = len(CALLS)
    res = wait_job(post("/api/fix", dict(ask, mode="model"))[1])
    check("the training set is asked for with that answer", len(CALLS) == n + 1 and "Correct reply, already checked: I have six wheels." in CALLS[-1]["user"])
    pairs = TRAINED[-1]["pairs"]
    check("and he trains on it, whatever came back", set(p["reply"] for p in pairs if p["prompt"].lower() == ask["prompt"]) == set(["I have six wheels."]) and any(p["reply"] == "Six." for p in pairs), json.dumps(pairs))
    ask.update(prompt="what are you called", response="Bob")
    MOCK["reply"] = json.dumps({"diagnosis": "", "training_examples": [{"prompt": "what are you called", "ideal_reply": "Twisty."}, {"prompt": "your name?", "ideal_reply": "Twisty."}]})
    wait_job(post("/api/fix", dict(ask, mode="model"))[1])
    n = len(CALLS)
    code, res = post("/api/fix", dict(ask, mode="output"))
    check("a training set holds the right answer: nothing is sent for it", len(CALLS) == n and res.get("reply") == "Twisty." and res.get("reused"), json.dumps(res))
    post("/api/feedback", {"type": "correction", "correction": "Blue.", "prompt": "what color are you", "response": "Red", "index": "robot_control"})
    check("what a person typed counts first", agent_router.known_answer("what color are you", "Red", "robot_control") == "Blue." and agent_router.known_answer("what color are you", "Green", "robot_control") == "")

    # ---- Fix model non-JSON reply changes nothing
    MOCK["reply"] = "I cannot help with that."
    ntrain = len(TRAINED)
    code, res = post("/api/fix", {"mode": "model", "provider": "grok", "prompt": "x", "response": "y", "index": "robot_control"})
    res = wait_job(res)
    check("fix model non-json graceful", not res.get("ok") and "JSON" in res.get("error", ""), json.dumps(res))
    check("fix model non-json does not train", len(TRAINED) == ntrain)

    # ---- Missing keys (real call_provider path, no network because key check comes first)
    agent_router.call_provider = real_call = None
    import importlib
    importlib.reload(agent_router)
    os.environ.pop("ANTHROPIC_API_KEY", None)
    n_before = len(ds("general"))
    for prov in ("grok", "claude"):
        for mode in ("output", "model"):
            code, res = post("/api/fix", {"mode": mode, "provider": prov, "prompt": "hi", "response": "bad", "index": "general"})
            if mode == "model" and res.get("async"):
                res = wait_job(res)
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

    pairs = [{"prompt": "Other", "reply": "no"}, {"prompt": " What is this? ", "reply": "A cart."}]
    check("the right answer is found among the lessons", agent_router.right_answer({"pairs": pairs}, "what is this?") == "A cart." and agent_router.right_answer({}, "x") == "")

    # ---- UI
    html = get("/")
    check("UI Correct removed", "'Correct'" not in html and ">Correct<" not in html and "What should it have said" not in html)
    check("UI a bad answer can be put right by typing", "Teach him" in html and "type: 'correction'" in html)
    check("UI Good/Bad present", "g.innerText = 'Good'" in html and "b.innerText = 'Bad'" in html)
    check("UI one button for the right answer, one for a training set", "['output', 'Correct this answer']" in html and "['model', 'Make a training set']" in html and html.count("postJSON('/api/fix'") == 1)
    check("UI Saved as good", "Saved as good" in html)
    check("UI single Ask button kept", 'id="askApiBtn"' in html and "'Ask ' + api" in html
          and "Ask Claude" not in html)

    # ---- Python 3.6 AST
    for fn in ("agent_server.py", "agent_router.py", "weight_index.py", "lora_trainer.py"):
        src = open(os.path.join(HERE, fn)).read()
        ast.parse(src, feature_version=(3, 6))
        check("py36 ast " + fn, "from __future__ import annotations" not in src and ":=" not in src)
    print("\nALL %d CHECKS PASSED" % len(PASS))
finally:
    server.shutdown()
    shutil.rmtree(TMP, ignore_errors=True)
