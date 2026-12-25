#!/usr/bin/env python3
"""
Tests for multi-turn context packing, context counter API/UI, overflow retry,
and short follow-up routing that stays on the previous active index.

Python 3.6 compatible. Stdlib only.
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
import threading

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP_ROOT = tempfile.mkdtemp(prefix="tx1_context_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP_ROOT
os.environ["LLAMA_CTX"] = "4096"

import weight_index
import agent_router
import agent_server

PASSED = 0
FAILED = 0


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print("PASS %s" % name)
    else:
        FAILED += 1
        print("FAIL %s %s" % (name, detail))


def main():
    weight_index.ensure_index()

    # ---- packing fills recent messages and trims oldest
    history = []
    for i in range(40):
        role = "user" if i % 2 == 0 else "assistant"
        history.append({
            "role": role,
            "text": ("turn %02d " % i) + ("word " * 20),
            "index": "vision_overlay",
            "ts": float(i),
        })
    # small budget fits only a few
    packed = agent_router.pack_history(history, 180)
    check("packing returns some recent turns", 1 <= len(packed) < 40, len(packed))
    if packed:
        check("packing keeps the newest turn", "turn 39" in packed[-1]["content"], packed[-1])
        check("packing drops the oldest turn", all("turn 00" not in m["content"] for m in packed), packed[0])
    # chronological
    nums = []
    for m in packed:
        nums.append(int(m["content"].split()[1]))
    check("packed history stays chronological", nums == sorted(nums), nums)

    big = agent_router.pack_history(history, 100000)
    check("large budget keeps all stored turns", len(big) == 40, len(big))

    # old images excluded
    img_hist = [
        {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + ("A" * 5000)}},
            {"type": "text", "text": "look at the laptop"},
        ]},
        {"role": "assistant", "text": "I see a laptop."},
    ]
    packed_img = agent_router.pack_history(img_hist, 10000)
    blob = json.dumps(packed_img)
    check("old image base64 excluded from packed history", "base64" not in blob and "AAAA" not in blob, blob[:200])
    check("old turn text kept", any("look at the laptop" in m["content"] for m in packed_img), packed_img)

    # legacy content key still works
    legacy = [{"role": "user", "content": "hello there"}, {"role": "assistant", "content": "hi"}]
    check("legacy content history packs", len(agent_router.pack_history(legacy, 10000)) == 2)

    # estimate conservative
    check("token estimate positive", agent_router.estimate_tokens("") >= 1)
    check("token estimate grows with length", agent_router.estimate_tokens("x" * 300) > agent_router.estimate_tokens("x" * 30))

    # budget reserves image + completion
    b_no = agent_router.history_token_budget(4096, ["system", "user"], 220, False)
    b_img = agent_router.history_token_budget(4096, ["system", "user"], 220, True)
    check("image reservation reduces history budget", b_img < b_no, (b_no, b_img))
    check("budget leaves room under n_ctx", b_no < 4096, b_no)

    # ---- execute packs history and attaches image only on current turn
    captured = []

    def fake_llama(messages, lora=None, max_tokens=220, temperature=0.4, timeout=180, grammar=None):
        captured.append(messages)
        return "ok reply"

    orig = agent_router.llama_chat
    agent_router.llama_chat = fake_llama
    agent_router._CTX_CACHE["n_ctx"] = 2048
    agent_router._CTX_CACHE["ts"] = 10 ** 12
    try:
        long_hist = []
        for i in range(30):
            role = "user" if i % 2 == 0 else "assistant"
            long_hist.append({"role": role, "text": "message %02d " % i + ("abc " * 30)})
        # sneak an old image into history content
        long_hist[0] = {"role": "user", "content": [
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,OLDIMAGE"}},
            {"type": "text", "text": "first question"},
        ]}
        jpeg = b"\xff\xd8\xff" + b"LIVEFRAME"
        reply, swap, overlays = agent_router.execute(
            "what about now?", "general", True, detections=None,
            history=long_hist, image_jpeg=jpeg, vlm_mode=True,
        )
        msgs = captured[-1]
        blob = json.dumps(msgs)
        check("execute reply", reply == "ok reply", reply)
        check("execute reports context_messages", swap.get("context_messages", 0) >= 2, swap.get("context_messages"))
        check("execute trims oldest history for small ctx", swap.get("history_messages_used", 99) < 30, swap.get("history_messages_used"))
        check("old base64 not sent", "OLDIMAGE" not in blob, blob[:300])
        img_count = blob.count('"type": "image_url"')
        check("live image attached once on current turn", img_count == 1, img_count)
        last = msgs[-1]
        check("current user message is last", last.get("role") == "user", last.get("role"))
        check("context count equals history used plus current", swap.get("context_messages") == swap.get("history_messages_used") + 1, swap)
    finally:
        agent_router.llama_chat = orig

    # ---- overflow retry halves history
    calls = []

    def overflow_llama(messages, lora=None, max_tokens=220, temperature=0.4, timeout=180, grammar=None):
        calls.append(len(messages))
        # count non-system
        if len(calls) == 1:
            raise RuntimeError("HTTP 400 from llama-server the request exceeds the available context size")
        return "recovered"

    agent_router.llama_chat = overflow_llama
    agent_router._CTX_CACHE["n_ctx"] = 4096
    agent_router._CTX_CACHE["ts"] = 10 ** 12
    try:
        hist = []
        for i in range(12):
            hist.append({"role": "user" if i % 2 == 0 else "assistant", "text": "short %d" % i})
        reply, swap, overlays = agent_router.execute(
            "continue", "general", False, history=hist, image_jpeg=None, vlm_mode=False,
        )
        check("overflow retry recovers", reply == "recovered", reply)
        check("overflow retried", swap.get("context_overflow_retries", 0) >= 1, swap)
        check("overflow retry used fewer messages", len(calls) >= 2 and calls[1] < calls[0], calls)
    finally:
        agent_router.llama_chat = orig

    # ---- follow-up routing
    weight_index.set_active_quiet("vision_overlay")
    for phrase in (
        "that is close, but not quite on. try again",
        "do it",
        "try again",
        "closer",
        "move it left",
        "a bit higher",
        "yes",
        "no",
        "thanks",
    ):
        dec = agent_router.apply_auto_index(phrase, agent_router.keyword_route(phrase))
        check(
            "follow-up stays on vision_overlay: %s" % phrase,
            dec.get("index") == "vision_overlay" and not dec.get("auto_created_index"),
            dec,
        )
    check("bogus close_quite_try not created", weight_index.get_index("close_quite_try") is None)

    # a real new subject can still create or route elsewhere
    weight_index.set_active_quiet("vision_overlay")
    new_prompt = "explain how harmonic drive backlash works"
    dec = agent_router.apply_auto_index(new_prompt, agent_router.keyword_route(new_prompt))
    check("new subject is not forced onto previous follow-up index only", dec.get("index") != "vision_overlay" or dec.get("method") != "followup", dec)

    # ---- API: /api/chat context_messages and clear
    def fake_execute(text, index_id, use_vision, detections=None, history=None, image_jpeg=None, vlm_mode=None):
        packed = agent_router.pack_history(history, 100000)
        swap = {
            "detail": "test",
            "context_messages": len(packed) + 1,
            "history_messages_used": len(packed),
            "context_size": 4096,
        }
        return "local answer", swap, []

    agent_router.execute = fake_execute
    orig_route = agent_router.route
    agent_router.route = lambda text: {"index": "general", "use_vision": False, "method": "keywords"}

    from http.server import HTTPServer
    server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever)
    th.daemon = True
    th.start()

    import urllib.request

    def post(path, body):
        req = urllib.request.Request(
            "http://127.0.0.1:%d%s" % (port, path),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def get(path):
        with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        with agent_server.HISTORY_LOCK:
            del agent_server.HISTORY[:]
            agent_server.LAST_CONTEXT["context_messages"] = 0
        r1 = post("/api/chat", {"message": "hello robot"})
        check("first chat context_messages is 1", r1.get("context_messages") == 1, r1.get("context_messages"))
        r2 = post("/api/chat", {"message": "and again"})
        check("second chat includes prior turns", r2.get("context_messages", 0) >= 2, r2.get("context_messages"))
        check("chat returns history_total", r2.get("history_total", 0) >= 2, r2.get("history_total"))
        st = get("/api/status")
        check("status reports context_messages", st.get("context_messages") == r2.get("context_messages"), st.get("context_messages"))
        check("status reports history_total", st.get("history_total", 0) >= 2, st.get("history_total"))
        check("status reports context_size", int(st.get("context_size") or 0) > 0, st.get("context_size"))
        cleared = post("/api/context/clear", {})
        check("clear returns zero", cleared.get("ok") and cleared.get("context_messages") == 0, cleared)
        st2 = get("/api/status")
        check("status context reset", st2.get("context_messages") == 0 and st2.get("history_total") == 0, st2)
        with agent_server.HISTORY_LOCK:
            stored = list(agent_server.HISTORY)
        check("history list empty after clear", stored == [], stored)
    finally:
        server.shutdown()
        server.server_close()
        agent_router.route = orig_route

    # history cap and stored shape
    with agent_server.HISTORY_LOCK:
        del agent_server.HISTORY[:]
    for i in range(120):
        agent_server._remember_turn("u%d" % i, {"reply": "a%d" % i, "index": "general"})
    with agent_server.HISTORY_LOCK:
        n = len(agent_server.HISTORY)
        sample = agent_server.HISTORY[-1]
    check("history capped at 200", n == 200, n)
    check("history stores text/index/ts", "text" in sample and "index" in sample and "ts" in sample and "content" not in sample, sample)

    html = agent_server.HTML
    check("UI has context pill", 'id="ctxPill"' in html and "Context: 0 msgs" in html)
    check("UI has Clear button", 'id="clearCtxBtn"' in html and "clearContext" in html)
    check("UI shows ctx N msgs metadata", "ctx " in html and "context_messages" in html)
    check("UI posts context clear", "/api/context/clear" in html)

    start = open(os.path.join(HERE, "start_agent.sh")).read()
    check("start_agent default ctx 4096", 'LLAMA_CTX:-4096' in start, "missing default")
    check("start_agent exports LLAMA_CTX", "export LLAMA_CTX" in start)

    for fn in ("agent_server.py", "agent_router.py", "test_context_memory.py"):
        src = open(os.path.join(HERE, fn)).read()
        try:
            ast.parse(src, feature_version=(3, 6))
            check("py36 ast %s" % fn, True)
        except SyntaxError as e:
            check("py36 ast %s" % fn, False, str(e))
    bp = subprocess.Popen(["bash", "-n", os.path.join(HERE, "start_agent.sh")], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out, err = bp.communicate()
    check("bash -n start_agent.sh", bp.returncode == 0, err.decode("utf-8", "replace"))

    print("")
    if FAILED:
        print("%d CHECKS FAILED, %d passed" % (FAILED, PASSED))
        return 1
    print("ALL %d CHECKS PASSED" % PASSED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
