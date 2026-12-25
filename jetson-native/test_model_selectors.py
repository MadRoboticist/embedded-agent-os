#!/usr/bin/env python3
"""Tests for the Grok / Claude model selectors (status, persistence, outbound payloads)."""
import os
import sys
import ast
import json
import shutil
import tempfile
import threading
import time
import urllib.request
import urllib.error

TMP = tempfile.mkdtemp(prefix="gb10_")
HOME = os.path.join(TMP, "home")
CFG = os.path.join(HOME, ".config", "agent")
os.makedirs(CFG)
os.environ["HOME"] = HOME
os.environ["AGENT_WEIGHTS_ROOT"] = os.path.join(TMP, "weights")
os.environ["LLAMA_URL"] = "http://127.0.0.1:9"
for k in ("XAI_MODEL", "XAI_VISION_MODEL", "ANTHROPIC_MODEL", "CLAUDE_MODEL", "ANTHROPIC_API_KEY"):
    os.environ.pop(k, None)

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


# Dummy keys so the real request builders run; the HTTP layer is mocked.
with open(os.path.join(CFG, "xai_key"), "w") as f:
    f.write("xai-test")
with open(os.path.join(CFG, "anthropic_key"), "w") as f:
    f.write("sk-ant-test")

OUT = []
REPLY = {"text": "Mock reply."}


def fake_post(url, payload, headers=None, timeout=120):
    OUT.append({"url": url, "payload": json.loads(json.dumps(payload))})
    if "anthropic" in url:
        return {"content": [{"type": "text", "text": REPLY["text"]}]}
    return {"choices": [{"message": {"content": REPLY["text"]}}]}


agent_router._post_json = fake_post


class FakeVision(object):
    img = b"\xff\xd8\xff\xe0fakejpeg"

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


def get_json(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=20) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=20) as r:
        return r.read().decode("utf-8")


def last_model():
    return OUT[-1]["payload"].get("model")


def has_image(call):
    for m in call["payload"].get("messages", []):
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if part.get("type") in ("image", "image_url"):
                    return True
    return False


PREFS = os.path.join(CFG, "model_prefs.json")
MODEL_PATCH = json.dumps({"diagnosis": "Too vague.", "training_examples": [{"prompt": "drive", "ideal_reply": "I would drive forward."}]})


import lora_trainer


def _fake_train(index_id, pairs=None, hparams=None, job=None, reason=""):
    return {"ok": True, "index": index_id, "lora_path": "/tmp/fake.gguf", "started_from": "base",
            "steps": 4, "rank": 8, "alpha": 8, "lr": 0.0003, "samples": len(pairs or []),
            "loss_start": 2.0, "loss_end": 1.0}


def _fake_execute(text, index_id, use_vision, detections=None, history=None, image_jpeg=None, vlm_mode=None):
    return "updated local reply", {"detail": "mock"}, []


def wait_job(res, timeout=20):
    if not res.get("async"):
        return res
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = get_json("/api/train/status?job=" + res["job_id"])
        if st.get("state") in ("done", "error"):
            out = dict(st.get("result") or {})
            if st.get("state") == "error":
                out["ok"] = False
                out["error"] = st.get("error") or out.get("error")
            return out
        time.sleep(0.1)
    return {"ok": False, "error": "timeout"}

try:
    weight_index.ensure_index()

    # ---- status lists
    st = get_json("/api/status")
    grok_ids = [m["id"] for m in st.get("grok_models") or []]
    claude_ids = [m["id"] for m in st.get("claude_models") or []]
    check("status lists grok models", len(grok_ids) >= 4 and "grok-4.7" in grok_ids and "grok-4.3" in grok_ids, str(grok_ids))
    check("status lists claude models", len(claude_ids) >= 4 and "claude-sonnet-5-6" in claude_ids
          and "claude-haiku-5-5" in claude_ids, str(claude_ids))
    check("status labels present", all(m.get("label") for m in st["grok_models"] + st["claude_models"]))
    check("status defaults current", st.get("grok_model") == "grok-4.7" and st.get("claude_model") == "claude-sonnet-5-6",
          json.dumps({k: st.get(k) for k in ("grok_model", "claude_model")}))
    retired = {"grok-3", "grok-2-vision-1212", "claude-sonnet-4-20250514", "claude-sonnet-4-5-20250929"}
    check("no retired ids offered", not (retired & set(grok_ids + claude_ids)))
    check("status listing makes no external call", len(OUT) == 0)

    # ---- save / reload
    code, res = post("/api/models", {"grok_model": "grok-4.3", "claude_model": "claude-haiku-5-5"})
    check("save models ok", code == 200 and res.get("ok") and res.get("grok_model") == "grok-4.3"
          and res.get("claude_model") == "claude-haiku-5-5", json.dumps(res))
    with open(PREFS) as f:
        disk = json.load(f)
    check("prefs persisted to ~/.config/agent/model_prefs.json",
          disk.get("grok_model") == "grok-4.3" and disk.get("claude_model") == "claude-haiku-5-5", json.dumps(disk))
    check("no temp files left", not [n for n in os.listdir(CFG) if n.endswith(".tmp")])
    check("saving models makes no external call", len(OUT) == 0)

    import importlib
    importlib.reload(agent_router)
    agent_router._post_json = fake_post
    check("selection survives reload", agent_router.get_selected_models() == ("grok-4.3", "claude-haiku-5-5"),
          str(agent_router.get_selected_models()))
    st = get_json("/api/status")
    check("status reflects saved selection", st.get("grok_model") == "grok-4.3" and st.get("claude_model") == "claude-haiku-5-5")

    code, res = post("/api/models", {"claude_model": "claude-opus-5-6"})
    with open(PREFS) as f:
        disk = json.load(f)
    check("partial save keeps other pick", code == 200 and disk.get("grok_model") == "grok-4.3"
          and disk.get("claude_model") == "claude-opus-5-6", json.dumps(disk))

    code, res = post("/api/models", {"grok_model": "my-custom-grok-9"})
    st = get_json("/api/status")
    check("custom model id saved", code == 200 and st.get("grok_model") == "my-custom-grok-9")
    check("custom model listed", "my-custom-grok-9" in [m["id"] for m in st["grok_models"]])

    code, res = post("/api/models", {"grok_model": "bad id; rm -rf"})
    check("invalid model id rejected", code == 400 and not res.get("ok"))
    code, res = post("/api/models", {})
    check("empty model save rejected", code == 400)
    with open(PREFS) as f:
        disk = json.load(f)
    check("rejected save leaves prefs unchanged", disk.get("grok_model") == "my-custom-grok-9")

    code, res = post("/api/models", {"grok_model": "grok-4.6", "claude_model": "claude-sonnet-5-6"})
    check("reset picks", code == 200 and res.get("grok_model") == "grok-4.6")

    # ---- /grok and Ask Grok use the selected Grok model (with camera image)
    n = len(OUT)
    code, res = post("/api/chat", {"message": "what do you see?", "ask_grok": True})
    check("ask grok one call", len(OUT) == n + 1 and "x.ai" in OUT[-1]["url"])
    check("ask grok sends selected model", last_model() == "grok-4.6", str(last_model()))
    check("ask grok sends camera image", has_image(OUT[-1]))
    check("ask grok reports model", res.get("source") == "grok" and res.get("model") == "grok-4.6", json.dumps(res))

    code, res = post("/api/chat", {"message": "/grok hello there"})
    check("/grok sends selected model", last_model() == "grok-4.6" and res.get("model") == "grok-4.6", str(last_model()))

    # ---- /claude and Ask Claude
    code, res = post("/api/chat", {"message": "what do you see?", "ask_claude": True})
    check("ask claude one call", "anthropic" in OUT[-1]["url"])
    check("ask claude sends selected model", last_model() == "claude-sonnet-5-6", str(last_model()))
    check("ask claude sends camera image", has_image(OUT[-1]))
    check("claude payload omits temperature", "temperature" not in OUT[-1]["payload"])
    check("ask claude reports model", res.get("source") == "claude" and res.get("model") == "claude-sonnet-5-6", json.dumps(res))

    code, res = post("/api/chat", {"message": "/claude hello"})
    check("/claude sends selected model", last_model() == "claude-sonnet-5-6" and res.get("model") == "claude-sonnet-5-6")

    # ---- per-request overrides
    code, res = post("/api/chat", {"message": "hi", "ask_grok": True, "grok_model": "grok-4.5",
                                   "claude_model": "claude-opus-5-6"})
    check("chat grok_model override", last_model() == "grok-4.5" and res.get("model") == "grok-4.5", str(last_model()))
    code, res = post("/api/chat", {"message": "hi", "ask_claude": True, "grok_model": "grok-4.5", "model": "claude-haiku-5-5"})
    check("chat claude model override", last_model() == "claude-haiku-5-5", str(last_model()))
    with open(PREFS) as f:
        disk = json.load(f)
    check("per-request override does not change saved picks", disk.get("grok_model") == "grok-4.6")
    n = len(OUT)
    code, res = post("/api/chat", {"message": "hi", "ask_grok": True, "grok_model": "bad id!"})
    check("invalid chat override rejected without call", len(OUT) == n and res.get("error"), json.dumps(res))

    # ---- Fix output
    REPLY["text"] = "A cup is on the table."
    code, res = post("/api/fix", {"mode": "output", "provider": "grok", "prompt": "what do you see?",
                                  "response": "a dog", "index": "general"})
    check("fix output grok ok", res.get("ok"), json.dumps(res))
    check("fix output grok sends selected model", last_model() == "grok-4.6", str(last_model()))
    check("fix output grok reports model", res.get("model") == "grok-4.6")
    code, res = post("/api/fix", {"mode": "output", "provider": "claude", "prompt": "what do you see?",
                                  "response": "a dog", "index": "general"})
    check("fix output claude sends selected model", res.get("ok") and last_model() == "claude-sonnet-5-6", str(last_model()))
    check("fix output claude omits temperature", "temperature" not in OUT[-1]["payload"])
    code, res = post("/api/fix", {"mode": "output", "provider": "claude", "prompt": "p", "response": "b",
                                  "index": "general", "claude_model": "claude-opus-5-6", "grok_model": "grok-4.7"})
    check("fix output claude override", last_model() == "claude-opus-5-6" and res.get("model") == "claude-opus-5-6",
          str(last_model()))

    # ---- Fix model
    lora_trainer.run_training = _fake_train
    lora_trainer.trainer_binary = lambda: "/bin/true"
    agent_router.execute = _fake_execute
    REPLY["text"] = MODEL_PATCH
    code, res = post("/api/fix", {"mode": "model", "provider": "grok", "prompt": "drive", "response": "ok",
                                  "index": "general"})
    res = wait_job(res)
    check("fix model grok ok", res.get("ok"), json.dumps(res))
    check("fix model grok sends selected model", last_model() == "grok-4.6", str(last_model()))
    check("fix model grok reports model", res.get("model") == "grok-4.6")
    code, res = post("/api/fix", {"mode": "model", "provider": "claude", "prompt": "drive", "response": "ok",
                                  "index": "general", "model": "claude-haiku-4-5-20251001"})
    res = wait_job(res)
    check("fix model claude ok", res.get("ok"), json.dumps(res))
    check("fix model claude model override", last_model() == "claude-haiku-4-5-20251001", str(last_model()))
    recs = weight_index.load_examples("general")
    fixes = [r for r in recs if r.get("type") == "model_fix"]
    check("fix model logs model id", fixes and fixes[-1].get("model") == "claude-haiku-4-5-20251001",
          json.dumps(fixes[-1] if fixes else {}))

    # ---- selection change takes effect on next call
    post("/api/models", {"grok_model": "grok-4.7", "claude_model": "claude-haiku-5-5"})
    REPLY["text"] = "Mock reply."
    post("/api/chat", {"message": "/grok hi"})
    check("new grok pick used", last_model() == "grok-4.7", str(last_model()))
    post("/api/chat", {"message": "/claude hi"})
    check("new claude pick used", last_model() == "claude-haiku-5-5", str(last_model()))

    # ---- explicit-only rule: local chat never calls Grok/Claude
    n = len(OUT)
    code, res = post("/api/chat", {"message": "hello", "grok_model": "grok-4.7", "claude_model": "claude-haiku-5-5"})
    cloud = [c for c in OUT[n:] if "x.ai" in c["url"] or "anthropic" in c["url"]]
    check("local chat makes no external call", not cloud and res.get("source") not in ("grok", "claude"),
          json.dumps(res)[:300])
    n = len(OUT)
    post("/api/feedback", {"type": "bad", "prompt": "hello", "response": "x", "index": "general"})
    cloud = [c for c in OUT[n:] if "x.ai" in c["url"] or "anthropic" in c["url"]]
    check("bad rating makes no external call", not cloud)

    # ---- env var defaults when nothing saved
    os.remove(PREFS)
    os.environ["XAI_MODEL"] = "grok-env-test"
    os.environ["ANTHROPIC_MODEL"] = "claude-env-test"
    importlib.reload(agent_router)
    agent_router._post_json = fake_post
    check("env defaults respected", agent_router.get_selected_models() == ("grok-env-test", "claude-env-test"),
          str(agent_router.get_selected_models()))
    os.environ.pop("XAI_MODEL")
    os.environ.pop("ANTHROPIC_MODEL")
    os.environ["CLAUDE_MODEL"] = "claude-legacy-env"
    importlib.reload(agent_router)
    agent_router._post_json = fake_post
    check("CLAUDE_MODEL env still respected", agent_router.get_selected_models()[1] == "claude-legacy-env")
    os.environ.pop("CLAUDE_MODEL")
    os.environ["XAI_VISION_MODEL"] = "grok-2-vision-1212"
    os.environ["XAI_MODEL"] = "grok-3"
    importlib.reload(agent_router)
    agent_router._post_json = fake_post
    check("retired grok env ids ignored", agent_router.get_selected_models()[0] == "grok-4.7"
          and agent_router.resolve_call_model("grok", with_image=True) == "grok-4.7",
          str(agent_router.get_selected_models()))
    os.environ.pop("XAI_VISION_MODEL")
    os.environ.pop("XAI_MODEL")
    importlib.reload(agent_router)
    agent_router._post_json = fake_post
    check("default grok is current vision model", agent_router.resolve_call_model("grok", with_image=True) == "grok-4.7")

    # ---- UI
    html = get("/")
    check("UI unified API model selector", 'id="apiModelSel"' in html and "API model" in html
          and 'id="grokModelSel"' not in html and 'id="claudeModelSel"' not in html)
    check("UI custom option", "'Custom ' + pr.label + ' model...'" in html)
    check("UI saves via /api/models", "'/api/models'" in html)
    check("UI sends selected provider with chat and fix", "provider: askApi ? apiSel.provider : null" in html
          and "provider: provider, prompt: item.prompt" in html)
    check("UI shows model badge", "function modelMeta" in html and html.count("modelMeta(res)") >= 3)
    check("UI keeps layout pieces", all(x in html for x in ['id="askApiBtn"', "'Fix output'", "'Fix model'",
                                                            'id="overlay"', "Good"]))

    # ---- Python 3.6 AST
    for fn in ("agent_server.py", "agent_router.py", "weight_index.py", "test_model_selectors.py",
               "test_feedback_fixes.py"):
        src = open(os.path.join(HERE, fn)).read()
        ast.parse(src, feature_version=(3, 6))
        walrus = ":" + "="
        future = "from __future__" + " import annotations"
        is_test = fn.startswith("test_")
        check("py36 ast " + fn, is_test or (future not in src and walrus not in src))
    print("\nALL %d CHECKS PASSED" % len(PASS))
finally:
    server.shutdown()
    shutil.rmtree(TMP, ignore_errors=True)
