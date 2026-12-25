#!/usr/bin/env python3
"""Tests for unified multi-provider API support, the API keys menu, and the condensed UI."""
import os
import sys
import ast
import json
import stat
import shutil
import tempfile
import threading
import urllib.request
import urllib.error

TMP = tempfile.mkdtemp(prefix="gb18_")
CFG = os.path.join(TMP, "cfg")
os.makedirs(CFG)
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["HOME"] = os.path.join(TMP, "home")
os.environ["AGENT_WEIGHTS_ROOT"] = os.path.join(TMP, "weights")
os.environ["LLAMA_URL"] = "http://127.0.0.1:9"
for k in ("XAI_MODEL", "XAI_VISION_MODEL", "ANTHROPIC_MODEL", "CLAUDE_MODEL", "XAI_API_KEY",
          "ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "GOOGLE_API_KEY",
          "OPENROUTER_API_KEY", "BASE44_API_KEY", "BASE44_APP_ID", "BASE44_API_URL"):
    os.environ.pop(k, None)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_index
import agent_router
import agent_server
import lora_trainer

PASS = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError("FAIL %s %s" % (name, detail))
    PASS.append(name)
    print("PASS", name)


RAW = {
    "grok": "xai-SECRETGROK-4a9b",
    "claude": "sk-ant-SECRETCLAUDE-77zz",
    "openai": "sk-proj-SECRETOPENAI-11aa",
    "gemini": "AIzaSECRETGEMINI-22bb",
    "openrouter": "sk-or-v1-SECRETOR-33cc",
    "base44": "b44-SECRETBASE44-44dd",
}
FILES = {"grok": "xai_key", "claude": "anthropic_key", "openai": "openai_key", "gemini": "gemini_key",
         "openrouter": "openrouter_key", "base44": "base44_key"}

OUT = []
REPLY = {"text": "Mock reply."}
BATCH = json.dumps({"diagnosis": "vague", "training_examples": [
    {"prompt": "drive", "ideal_reply": "I would drive forward."}]})


def _record(url, payload, headers):
    OUT.append({"url": url, "payload": json.loads(json.dumps(payload)), "headers": dict(headers or {})})


def fake_post(url, payload, headers=None, timeout=120):
    _record(url, payload, headers)
    if "anthropic" in url:
        return {"content": [{"type": "text", "text": REPLY["text"]}]}
    return {"choices": [{"message": {"content": REPLY["text"]}, "finish_reason": "stop"}]}


def fake_post_text(url, payload, headers=None, timeout=120):
    _record(url, payload, headers)
    if "response_json_schema" in payload:
        return {"response": json.loads(BATCH)}
    return {"response": REPLY["text"]}


agent_router._post_json = fake_post
agent_router._post_json_text = fake_post_text


def _fake_train(index_id, pairs=None, hparams=None, job=None, reason=""):
    return {"ok": True, "index": index_id, "lora_path": "/tmp/fake.gguf", "started_from": "base",
            "steps": 4, "rank": 8, "alpha": 8, "lr": 0.0003, "samples": len(pairs or []),
            "loss_start": 2.0, "loss_end": 1.0}


for name in ("train_index", "run_training", "train_lora"):
    if hasattr(lora_trainer, name):
        pass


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
        with urllib.request.urlopen(req, timeout=30) as r:
            return r.getcode(), json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def get_json(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=30) as r:
        return json.loads(r.read().decode("utf-8"))


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (PORT, path), timeout=30) as r:
        return r.read().decode("utf-8")


def wait_job(res, timeout=30):
    import time
    if not res.get("async"):
        return res
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = get_json("/api/train/status?job=" + res["job_id"])
        if st.get("state") in ("done", "error", "canceled"):
            out = dict(st.get("result") or {})
            if st.get("state") != "done":
                out["ok"] = False
                out["error"] = st.get("error") or out.get("error")
            return out
        time.sleep(0.1)
    return {"ok": False, "error": "timeout"}


def mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


def leaks(obj):
    blob = obj if isinstance(obj, str) else json.dumps(obj)
    return [p for p, k in RAW.items() if k in blob]


HOSTS = {"grok": "api.x.ai", "claude": "api.anthropic.com", "openai": "api.openai.com",
         "gemini": "generativelanguage.googleapis.com/v1beta/openai/chat/completions",
         "openrouter": "openrouter.ai/api/v1/chat/completions", "base44": "integration-endpoints/Core/InvokeLLM"}


def has_image(call, provider):
    if provider == "base44":
        urls = call["payload"].get("file_urls") or []
        return any(str(u).startswith("data:image/jpeg;base64,") for u in urls)
    for m in call["payload"].get("messages", []):
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                if part.get("type") in ("image", "image_url"):
                    return True
    return False


try:
    # ---- registry
    check("registry has six providers", list(agent_router.PROVIDER_ORDER) ==
          ["grok", "claude", "openai", "gemini", "openrouter", "base44"]
          and all(p in agent_router.PROVIDERS for p in agent_router.PROVIDER_ORDER))
    check("config dir honors AGENT_CONFIG_DIR", agent_router.config_dir() == CFG
          and agent_router.model_prefs_path() == os.path.join(CFG, "model_prefs.json"))

    # ---- keys: initially none
    st = get_json("/api/keys")
    check("GET /api/keys lists all providers unset", all(
        st["providers"][p]["configured"] is False and st["providers"][p]["source"] == "none"
        for p in RAW), json.dumps(st))

    # ---- save keys one by one
    for p in RAW:
        code, res = post("/api/keys", {"provider": p, "key": "  " + RAW[p] + "  "})
        check("POST /api/keys saves %s" % p, code == 200 and res.get("ok")
              and res["providers"][p]["configured"] and res["providers"][p]["source"] == "file", json.dumps(res))
        check("POST /api/keys %s response is masked" % p, not leaks(res)
              and res["providers"][p]["masked"].endswith(RAW[p][-4:]) and "..." in res["providers"][p]["masked"],
              json.dumps(res))
        kp = os.path.join(CFG, FILES[p])
        check("%s key file is 0600" % p, os.path.exists(kp) and mode(kp) == 0o600, oct(mode(kp)))
        with open(kp) as f:
            check("%s key trimmed on save" % p, f.read().strip() == RAW[p])
    check("config dir is 0700", mode(CFG) == 0o700, oct(mode(CFG)))

    # base44 extra config
    code, res = post("/api/keys", {"provider": "base44", "app_id": "app123abc", "endpoint_url": ""})
    extra = res["providers"]["base44"]["extra"]
    check("base44 app_id saved", code == 200 and extra.get("app_id") == "app123abc", json.dumps(res))
    check("base44 config file written", os.path.exists(os.path.join(CFG, "base44_config.json")))
    check("base44 ready with app id", res["providers"]["base44"]["ready"] is True)
    code, res = post("/api/keys", {"provider": "base44", "endpoint_url": "ftp://bad"})
    check("bad base44 endpoint rejected", code == 400 and not res.get("ok"))

    st = get_json("/api/keys")
    check("GET /api/keys never leaks raw keys", not leaks(st), json.dumps(st))
    status = get_json("/api/status")
    check("status never leaks raw keys", not leaks(status))
    check("status marks providers configured", all(pr["configured"] for pr in status.get("providers", []))
          and len(status.get("providers", [])) == 6, json.dumps(status.get("providers"))[:300])

    # batch save
    code, res = post("/api/keys", {"keys": {"openai": {"key": RAW["openai"]}, "gemini": RAW["gemini"]}})
    check("batch key save", code == 200 and res.get("ok") and not leaks(res))
    code, res = post("/api/keys", {"provider": "nope", "key": "x"})
    check("unknown provider key rejected", code == 400)

    # env fallback
    os.remove(os.path.join(CFG, "openai_key"))
    os.environ["OPENAI_API_KEY"] = "sk-env-openai-9999"
    st = get_json("/api/keys")
    check("env key reported as env source", st["providers"]["openai"]["source"] == "env"
          and st["providers"]["openai"]["masked"].endswith("9999") and "sk-env-openai-9999" not in json.dumps(st))
    post("/api/keys", {"provider": "openai", "key": RAW["openai"]})
    os.environ.pop("OPENAI_API_KEY")

    # ---- unified selection persistence
    st = get_json("/api/status")
    check("default active selection is grok", st.get("active_provider") == "grok"
          and st.get("active_model") == "grok-4.7", json.dumps({k: st.get(k) for k in ("active_provider", "active_model")}))
    code, res = post("/api/models", {"active_provider": "openai", "active_model": "gpt-5-mini"})
    check("save unified selection", code == 200 and res.get("active_provider") == "openai"
          and res.get("active_model") == "gpt-5-mini", json.dumps(res))
    with open(os.path.join(CFG, "model_prefs.json")) as f:
        disk = json.load(f)
    check("unified selection persisted", disk.get("active_provider") == "openai"
          and disk.get("active_model") == "gpt-5-mini" and disk.get("openai_model") == "gpt-5-mini", json.dumps(disk))
    code, res = post("/api/models", {"grok_model": "grok-4.5"})
    check("legacy grok save keeps active provider", res.get("ok") and res.get("grok_model") == "grok-4.5"
          and res.get("active_provider") == "openai" and res.get("active_model") == "gpt-5-mini", json.dumps(res))
    code, res = post("/api/models", {"active_provider": "bogus", "active_model": "x"})
    check("unknown active provider rejected", code == 400)
    code, res = post("/api/models", {"active_provider": "gemini", "active_model": "bad id!"})
    check("invalid active model rejected", code == 400)

    # ---- Ask button uses active provider
    n = len(OUT)
    code, res = post("/api/chat", {"message": "what do you see?", "ask_api": True})
    check("Ask button calls active provider once", len(OUT) == n + 1 and HOSTS["openai"] in OUT[-1]["url"],
          OUT[-1]["url"] if OUT else "none")
    check("Ask button uses active model", OUT[-1]["payload"].get("model") == "gpt-5-mini"
          and res.get("source") == "openai" and res.get("model") == "gpt-5-mini", json.dumps(res))
    check("Ask button sends camera image", has_image(OUT[-1], "openai"))
    check("openai auth header bearer", OUT[-1]["headers"].get("Authorization") == "Bearer " + RAW["openai"])

    # ---- local Send never calls external APIs
    n = len(OUT)
    code, res = post("/api/chat", {"message": "hello there"})
    ext = [c for c in OUT[n:] if any(h in c["url"] for h in HOSTS.values())]
    check("local send makes no external call", not ext and res.get("source") == "local", json.dumps(res)[:200])

    # ---- slash commands
    slash = [("/grok", "grok"), ("/claude", "claude"), ("/openai", "openai"), ("/gemini", "gemini"),
             ("/openrouter", "openrouter"), ("/base44", "base44"), ("/api", "openai")]
    for cmd, prov in slash:
        n = len(OUT)
        code, res = post("/api/chat", {"message": cmd + " what do you see?"})
        check("%s routes to %s" % (cmd, prov), len(OUT) == n + 1 and HOSTS[prov] in OUT[-1]["url"]
              and res.get("source") == prov, "%s %s" % (OUT[-1]["url"] if len(OUT) > n else "no call", json.dumps(res)[:200]))
        check("%s sends vision image" % cmd, has_image(OUT[-1], prov), json.dumps(OUT[-1]["payload"])[:300])
    n = len(OUT)
    post("/api/chat", {"message": "/grokking is fun"})
    check("slash prefix must be a whole command", not [c for c in OUT[n:] if any(h in c["url"] for h in HOSTS.values())])

    # per-provider payload checks
    post("/api/chat", {"message": "/claude hi"})
    check("claude uses x-api-key and no temperature", OUT[-1]["headers"].get("x-api-key") == RAW["claude"]
          and "temperature" not in OUT[-1]["payload"])
    post("/api/chat", {"message": "/gemini hi"})
    check("gemini bearer auth", OUT[-1]["headers"].get("Authorization") == "Bearer " + RAW["gemini"])
    post("/api/chat", {"message": "/openrouter hi"})
    check("openrouter bearer auth", OUT[-1]["headers"].get("Authorization") == "Bearer " + RAW["openrouter"])
    post("/api/chat", {"message": "/base44 hi"})
    bp = OUT[-1]["payload"]
    check("base44 InvokeLLM payload has prompt", isinstance(bp.get("prompt"), str) and "hi" in bp["prompt"]
          and OUT[-1]["url"] == "https://base44.app/api/apps/app123abc/integration-endpoints/Core/InvokeLLM",
          OUT[-1]["url"])
    check("base44 bearer auth", OUT[-1]["headers"].get("Authorization") == "Bearer " + RAW["base44"])

    # explicit provider field
    n = len(OUT)
    code, res = post("/api/chat", {"message": "hi", "ask_api": True, "provider": "gemini"})
    check("ask_api with provider override", len(OUT) == n + 1 and HOSTS["gemini"] in OUT[-1]["url"])

    # ---- Fix output / Fix model for every provider
    for prov in RAW:
        REPLY["text"] = "Corrected by %s." % prov
        n = len(OUT)
        code, res = post("/api/fix", {"mode": "output", "provider": prov, "prompt": "what do you see?",
                                      "response": "bad", "index": "general"})
        check("fix output %s ok" % prov, code == 200 and res.get("ok") and res.get("provider") == prov
              and len(OUT) == n + 1 and HOSTS[prov] in OUT[-1]["url"], json.dumps(res)[:300])
        check("fix output %s sends image" % prov, has_image(OUT[-1], prov))
    REPLY["text"] = "Mock reply."

    # fix without provider uses active selection
    n = len(OUT)
    code, res = post("/api/fix", {"mode": "output", "prompt": "p", "response": "bad", "index": "general"})
    check("fix without provider uses active selection", res.get("provider") == "openai"
          and HOSTS["openai"] in OUT[-1]["url"], json.dumps(res)[:200])

    lora_trainer.train_lora_for_fix = getattr(lora_trainer, "train_lora_for_fix", None)
    for prov in RAW:
        n = len(OUT)
        code, res = post("/api/fix", {"mode": "model", "provider": prov, "prompt": "drive", "response": "ok",
                                      "index": "general", "wait": True})
        res = wait_job(res)
        check("fix model %s calls provider" % prov, len(OUT) > n and HOSTS[prov] in OUT[n]["url"],
              json.dumps(res)[:300])
        pay = OUT[n]["payload"]
        if prov == "base44":
            check("fix model base44 requests JSON schema", "response_json_schema" in pay)
        elif prov == "claude":
            check("fix model claude payload", "messages" in pay)
        else:
            check("fix model %s json mode" % prov, pay.get("response_format") == {"type": "json_object"},
                  json.dumps(pay)[:200])

    # ---- base44 missing app id gives helpful error
    post("/api/keys", {"provider": "base44", "app_id": ""})
    code, res = post("/api/chat", {"message": "/base44 hi"})
    check("base44 without app id explains", "App ID" in (res.get("reply") or "") + (res.get("error") or ""),
          json.dumps(res)[:300])
    code, res = post("/api/keys", {"provider": "base44", "endpoint_url": "http://127.0.0.1:9/custom"})
    check("base44 custom endpoint saved", res["providers"]["base44"]["extra"].get("endpoint_url") == "http://127.0.0.1:9/custom")
    n = len(OUT)
    post("/api/chat", {"message": "/base44 hi"})
    check("base44 custom endpoint used", len(OUT) == n + 1 and OUT[-1]["url"] == "http://127.0.0.1:9/custom")

    # ---- clear
    for p in RAW:
        code, res = post("/api/keys", {"provider": p, "clear": True})
        check("clear %s key" % p, code == 200 and res["providers"][p]["configured"] is False
              and not os.path.exists(os.path.join(CFG, FILES[p])), json.dumps(res["providers"][p]))
    code, res = post("/api/fix", {"mode": "output", "provider": "gemini", "prompt": "p", "response": "b", "index": "general"})
    check("missing gemini key reported", not res.get("ok") and "gemini_key" in res.get("error", ""), json.dumps(res))

    # ---- UI
    html = get("/")
    check("UI single API model dropdown", html.count('id="apiModelSel"') == 1 and 'id="grokModelSel"' not in html
          and 'id="claudeModelSel"' not in html)
    check("UI optgroups per provider", "createElement('optgroup')" in html)
    check("UI single Ask button", html.count('id="askApiBtn"') == 1 and "Ask Claude" not in html)
    check("UI two fix buttons", "['output', 'Fix output'], ['model', 'Fix model']" in html
          and "Fix output (Grok)" not in html and "Fix model (Grok)" not in html)
    check("UI fix subtitle", "fixusing" in html and "'Using ' + providerLabel(apiSel.provider)" in html)
    check("UI API keys button and panel", 'id="apiKeysBtn"' in html and 'id="keysPanel"' in html
          and "type = 'password'" in html and "'/api/keys'" in html)
    check("UI keeps monitor, chats, exit", all(x in html for x in [
        'id="trainMonitor"', 'id="chatsBtn"', 'id="newChatBtn"', 'id="ctxPill"', 'id="clearCtxBtn"', 'id="exitBtn"']))
    check("HTML contains no raw keys", not leaks(html))

    # ---- Python 3.6
    for fn in ("agent_router.py", "agent_server.py", "test_api_providers.py"):
        src = open(os.path.join(HERE, fn)).read()
        ast.parse(src, feature_version=(3, 6))
        check("py36 ast " + fn, ("from __future__" + " import annotations") not in src and (":" + "=") not in src)
    print("\nALL %d CHECKS PASSED" % len(PASS))
finally:
    server.shutdown()
    shutil.rmtree(TMP, ignore_errors=True)
