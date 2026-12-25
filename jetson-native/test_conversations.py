#!/usr/bin/env python3
"""
Tests for persistent, cross-device conversations in the TX1 agent.

Covers create / auto-title / list / switch / rename / delete, disk persistence of
messages, metadata, overlays and Good/Bad ratings, a full restart, cross-device
sync via versions, and the Chats / New chat UI.

Python 3.6 compatible. Stdlib only.
"""
import ast
import importlib
import json
import os
import sys
import tempfile
import threading
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP_ROOT = tempfile.mkdtemp(prefix="tx1_conversations_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP_ROOT
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["LLAMA_CTX"] = "4096"

import weight_index
import agent_router
import local_agent
import conversation_store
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


class Client(object):
    def __init__(self, port):
        self.port = port

    def post(self, path, body):
        req = urllib.request.Request(
            "http://127.0.0.1:%d%s" % (self.port, path),
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))

    def get(self, path):
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d%s" % (self.port, path), timeout=15) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read().decode("utf-8"))


REPLIES = {"n": 0}
SEEN_HISTORY = []
BOX = {"type": "box", "x": 100, "y": 120, "w": 300, "h": 250, "label": "box", "color": "#38bdf8"}


def fake_local(text, index_override=None, detections=None, history=None, image_jpeg=None):
    REPLIES["n"] += 1
    SEEN_HISTORY.append(list(history or []))
    out = {
        "reply": "reply %d to %s" % (REPLIES["n"], text),
        "overlays": [],
        "source": "local",
        "index": "general",
        "route_method": "keywords",
        "weights": "no LoRA adapters loaded; base weights",
        "context_messages": 1 + len(history or []),
        "error": None,
    }
    if "box" in text:
        out["overlays"] = [dict(BOX)]
        out["index"] = "vision_overlay"
    return out


def fake_fix(mode, provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None):
    return {"ok": True, "mode": "output", "provider": provider, "index": index_id or "general",
            "reply": "fixed by %s: %s" % (provider, prompt), "source": "%s_fix_output" % provider,
            "model": "test-model", "overlays": []}


def start_server():
    server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
    th = threading.Thread(target=server.serve_forever)
    th.daemon = True
    th.start()
    return server, Client(server.server_address[1])


def main():
    weight_index.ensure_index()
    local_agent.handle_local_chat = fake_local
    agent_router.supervised_fix = fake_fix

    conv_dir = os.path.join(TMP_ROOT, "conversations")
    check("store respects AGENT_WEIGHTS_ROOT", conversation_store.conversations_dir() == conv_dir,
          conversation_store.conversations_dir())

    # ---- store-level basics
    a = conversation_store.ensure_active()
    check("ensure_active creates initial conversation", a and a["title"] == "New chat" and a["messages"] == [], a)
    check("initial file on disk", os.path.isfile(os.path.join(conv_dir, a["id"] + ".json")))
    check("active pointer on disk", os.path.isfile(os.path.join(conv_dir, "active.json")))
    check("id is sortable timestamp form", len(a["id"].split("-")) == 3 and len(a["id"].split("-")[0]) == 8, a["id"])
    b = conversation_store.create()
    check("create makes and activates new chat", b["id"] != a["id"] and conversation_store.active_id() == b["id"])
    lst = conversation_store.list_conversations()
    check("list has both", len(lst) == 2, lst)
    conversation_store.select(a["id"])
    check("select switches active", conversation_store.active_id() == a["id"])
    r = conversation_store.rename(b["id"], "Renamed chat")
    check("rename updates title", r["title"] == "Renamed chat", r)
    check("rename bumps version", r["version"] == b["version"] + 1, (r["version"], b["version"]))
    long_title = conversation_store.clean_title("please draw a box around the red cup on the left side of the table")
    check("auto title trimmed to about 48 chars", len(long_title) <= 49 and long_title.endswith("\u2026"), long_title)
    ok, act = conversation_store.delete(b["id"])
    check("delete removes file", ok and not os.path.exists(os.path.join(conv_dir, b["id"] + ".json")))
    check("delete of non-active keeps active", act["id"] == a["id"])
    leftovers = [n for n in os.listdir(conv_dir) if n.endswith(".tmp")]
    check("no tmp files left after atomic writes", leftovers == [], leftovers)

    # ---- HTTP
    server, c1 = start_server()
    c2 = Client(server.server_address[1])  # second "device"
    try:
        code, res = c1.get("/api/conversations")
        check("GET /api/conversations ok", code == 200 and res.get("ok") and res.get("active_id") == a["id"], res)
        first_id = res["active_id"]

        code, r1 = c1.post("/api/chat", {"message": "hello robot"})
        check("chat returns conversation_id", r1.get("conversation_id") == first_id, r1)
        check("chat returns conversation_version", isinstance(r1.get("conversation_version"), int), r1)
        check("chat returns message ids", r1.get("user_message_id") and r1.get("assistant_message_id"), r1)
        v1 = r1.get("conversation_version")

        code, conv = c2.get("/api/conversation")
        msgs = conv["conversation"]["messages"]
        check("second device sees saved turn", len(msgs) == 2 and msgs[0]["role"] == "user"
              and msgs[0]["content"] == "hello robot" and msgs[1]["role"] == "assistant", msgs)
        check("assistant metadata saved", msgs[1].get("source") == "local" and msgs[1].get("index") == "general"
              and msgs[1].get("route_method") == "keywords" and msgs[1].get("provider") == "local"
              and msgs[1].get("lora_status"), msgs[1])
        check("auto title from first user message", conv["conversation"]["title"] == "hello robot", conv["conversation"]["title"])

        code, r2 = c1.post("/api/chat", {"message": "draw a box around the cup"})
        check("version increments on chat", r2.get("conversation_version") > v1, (v1, r2.get("conversation_version")))
        code, conv = c2.get("/api/conversations/" + first_id)
        msgs = conv["conversation"]["messages"]
        check("overlays saved on assistant message", len(msgs) == 4 and msgs[3].get("overlays")
              and msgs[3]["overlays"][0]["type"] == "box", msgs[-1])
        check("title unchanged after later messages", conv["conversation"]["title"] == "hello robot")

        # rating persists
        v_before = conv["conversation"]["version"]
        code, fb = c1.post("/api/feedback", {"type": "bad", "prompt": "draw a box around the cup",
                                             "response": r2.get("reply"), "index": "vision_overlay",
                                             "message_id": r2.get("assistant_message_id"),
                                             "conversation_id": first_id})
        check("feedback saved", fb.get("saved") is True, fb)
        check("feedback reports conversation version", fb.get("conversation_version", 0) > v_before, fb)
        code, st2 = c2.get("/api/status")
        check("status has active_conversation_id", st2.get("active_conversation_id") == first_id, st2.get("active_conversation_id"))
        check("status version matches feedback", st2.get("conversation_version") == fb.get("conversation_version"),
              (st2.get("conversation_version"), fb.get("conversation_version")))
        check("status has conversation_count", st2.get("conversation_count") == 1, st2.get("conversation_count"))
        check("status has context_messages", "context_messages" in st2)
        code, conv = c2.get("/api/conversation?id=" + first_id)
        rated = [m for m in conv["conversation"]["messages"] if m.get("id") == r2.get("assistant_message_id")]
        check("bad rating persisted on message", rated and rated[0].get("rating") == "bad", rated)

        # rating without message id (match by reply text)
        code, fb2 = c2.post("/api/feedback", {"type": "good", "prompt": "hello robot", "response": r1.get("reply")})
        code, conv = c1.get("/api/conversation")
        rated = [m for m in conv["conversation"]["messages"] if m.get("id") == r1.get("assistant_message_id")]
        check("good rating matched by reply text", rated and rated[0].get("rating") == "good", rated)

        # fix output persists note + fixed reply
        code, fx = c1.post("/api/fix", {"mode": "output", "provider": "grok", "prompt": "draw a box around the cup",
                                        "response": r2.get("reply"), "index": "vision_overlay",
                                        "message_id": r2.get("assistant_message_id"), "conversation_id": first_id})
        check("fix output ok", fx.get("ok") is True, fx)
        code, conv = c2.get("/api/conversation")
        msgs = conv["conversation"]["messages"]
        tgt = [m for m in msgs if m.get("id") == r2.get("assistant_message_id")][0]
        check("fix note persisted on rated message", "Grok" in (tgt.get("fix_note") or ""), tgt)
        check("fixed output appended as saved message", msgs[-1].get("kind") == "fix"
              and msgs[-1]["content"].startswith("fixed by grok"), msgs[-1])
        check("fix reports version", fx.get("conversation_version") == conv["conversation"]["version"], fx)

        # new chat
        code, nw = c1.post("/api/conversations/new", {})
        second_id = nw["conversation"]["id"]
        check("new conversation created empty and active", nw.get("ok") and second_id != first_id
              and nw["conversation"]["messages"] == [] and nw.get("active_id") == second_id, nw)
        check("new conversation clears overlays", nw.get("overlays") == [], nw.get("overlays"))
        with agent_server.HISTORY_LOCK:
            check("new conversation clears model history", agent_server.HISTORY == [])
        code, lst = c2.get("/api/conversations")
        check("list newest first", [x["id"] for x in lst["conversations"]][0] == second_id, lst)
        check("list entries have summary fields", all(
            all(k in x for k in ("id", "title", "created_ts", "updated_ts", "message_count", "preview", "version"))
            for x in lst["conversations"]), lst)
        code, rr = c2.post("/api/chat", {"message": "what is on the table right now please tell me everything"})
        check("chat goes to new active conversation", rr.get("conversation_id") == second_id, rr)
        check("new chat model history starts empty", SEEN_HISTORY[-1] == [], SEEN_HISTORY[-1])
        code, conv = c1.get("/api/conversation")
        t = conv["conversation"]["title"]
        check("long first message auto-titled short", t != "New chat" and len(t) <= 49 and t.startswith("what is on"), t)

        # switch back restores context
        code, sel = c2.post("/api/conversations/select", {"id": first_id})
        check("select ok", sel.get("ok") and sel["conversation"]["id"] == first_id, sel)
        check("select restores overlays of that chat", sel.get("overlays") and sel["overlays"][0]["type"] == "box", sel.get("overlays"))
        hm = conversation_store.history_for_model(first_id)
        check("history_for_model returns role/content", hm and all("role" in m and "content" in m for m in hm), hm[:1])
        code, r3 = c1.post("/api/chat", {"message": "and now?"})
        seen = SEEN_HISTORY[-1]
        check("switching restores that conversation into model context",
              any((h.get("text") or h.get("content")) == "hello robot" for h in seen), seen)
        check("chat after switch saved to selected conversation", r3.get("conversation_id") == first_id, r3)

        # explicit conversation_id targets that conversation without switching active
        code, r4 = c1.post("/api/chat", {"message": "note for second", "conversation_id": second_id})
        check("chat with conversation_id saves there", r4.get("conversation_id") == second_id, r4)
        check("explicit conversation_id uses its own history",
              any((h.get("text") or h.get("content") or "").startswith("what is on") for h in SEEN_HISTORY[-1]), SEEN_HISTORY[-1])
        check("explicit conversation_id does not change active", conversation_store.active_id() == first_id)
        code, miss = c1.post("/api/chat", {"message": "x", "conversation_id": "nope-0000"})
        check("unknown conversation_id -> 404", code == 404, (code, miss))

        # rename via API bumps version; other device sees it
        code, before = c2.get("/api/conversation?id=" + second_id)
        code, rn = c1.post("/api/conversations/rename", {"id": second_id, "title": "Table notes"})
        check("rename ok", rn.get("ok") and rn["conversation"]["title"] == "Table notes", rn)
        check("rename bumps version", rn["conversation"]["version"] == before["conversation"]["version"] + 1, rn)
        code, lst = c2.get("/api/conversations")
        names = dict((x["id"], x["title"]) for x in lst["conversations"])
        check("second device sees renamed title", names.get(second_id) == "Table notes", names)
        code, bad = c1.post("/api/conversations/rename", {"id": second_id, "title": "  "})
        check("empty rename rejected", code == 400, (code, bad))

        # history clear persists
        code, cl = c1.post("/api/history/clear", {})
        check("history clear ok", cl.get("ok") and cl.get("conversation_id") == first_id, cl)
        code, conv = c2.get("/api/conversation?id=" + first_id)
        check("history clear empties saved messages", conv["conversation"]["messages"] == [], conv["conversation"]["messages"])
        # put content back for restart check
        c1.post("/api/chat", {"message": "hello robot"})
        c1.post("/api/chat", {"message": "draw a box around the cup"})
        code, conv = c1.get("/api/conversation?id=" + first_id)
        last_assist = [m for m in conv["conversation"]["messages"] if m["role"] == "assistant"][-1]
        c1.post("/api/feedback", {"type": "good", "prompt": "draw a box around the cup", "response": last_assist["content"],
                                  "message_id": last_assist["id"], "conversation_id": first_id})

        code, snap1 = c1.get("/api/conversations")
        code, full1 = c1.get("/api/conversation?id=" + first_id)
        code, full2 = c1.get("/api/conversation?id=" + second_id)
    finally:
        server.shutdown()
        server.server_close()

    # ---- full restart: new store + server objects on the same directory
    importlib.reload(conversation_store)
    importlib.reload(agent_server)
    local_agent.handle_local_chat = fake_local
    agent_server._load_history_from_store()
    server, c3 = start_server()
    try:
        code, lst = c3.get("/api/conversations")
        check("restart keeps all conversations", sorted(x["id"] for x in lst["conversations"])
              == sorted(x["id"] for x in snap1["conversations"]), lst)
        check("restart keeps active conversation", lst.get("active_id") == first_id, lst.get("active_id"))
        code, conv = c3.get("/api/conversation")
        check("restart restores active transcript", conv["conversation"]["messages"] == full1["conversation"]["messages"],
              conv["conversation"]["messages"])
        code, conv2 = c3.get("/api/conversation?id=" + second_id)
        check("restart restores other transcript", conv2["conversation"]["messages"] == full2["conversation"]["messages"])
        ratings = [m.get("rating") for m in conv["conversation"]["messages"] if m["role"] == "assistant"]
        check("restart keeps ratings", "good" in ratings, ratings)
        with agent_server.HISTORY_LOCK:
            hist = list(agent_server.HISTORY)
        check("restart restores model context history", len(hist) == len(full1["conversation"]["messages"])
              and hist[0]["text"] == "hello robot", hist)
        code, r5 = c3.post("/api/chat", {"message": "after restart"})
        check("model sees restored history after restart",
              any((h.get("text") or "") == "hello robot" for h in SEEN_HISTORY[-1]), SEEN_HISTORY[-1])

        # delete active -> falls back to most recent remaining
        code, dl = c3.post("/api/conversations/delete", {"id": first_id})
        check("delete active ok", dl.get("ok") and dl.get("active_id") == second_id, dl)
        check("deleted file removed", not os.path.exists(os.path.join(conv_dir, first_id + ".json")))
        code, dl2 = c3.post("/api/conversations/delete", {"id": second_id})
        check("delete last conversation creates fresh one", dl2.get("ok") and dl2["conversation"]["messages"] == []
              and dl2["active_id"] != second_id, dl2)
        code, dl3 = c3.post("/api/conversations/delete", {"id": second_id})
        check("delete missing -> 404", code == 404, (code, dl3))
        code, nf = c3.get("/api/conversation?id=missing-id")
        check("get missing -> 404", code == 404, (code, nf))
    finally:
        server.shutdown()
        server.server_close()

    # corrupt active pointer falls back to most recent
    with open(os.path.join(conv_dir, "active.json"), "w") as f:
        f.write("{bad json")
    act = conversation_store.ensure_active()
    check("corrupt active pointer recovers", act is not None and os.path.isfile(os.path.join(conv_dir, act["id"] + ".json")), act)

    html = agent_server.HTML
    check("UI has Chats button", 'id="chatsBtn"' in html and ">Chats<" in html and "toggleChats()" in html)
    check("UI has New chat button", 'id="newChatBtn"' in html and ">New chat<" in html and "newChat()" in html)
    check("UI has conversation drawer", 'id="chatDrawer"' in html and 'id="chatList"' in html)
    check("UI drawer has rename/delete", "renameChat(" in html and "deleteChat(" in html)
    check("UI keeps Exit and Training Monitor", 'id="exitBtn"' in html and 'id="trainMonitor"' in html)
    check("UI loads saved conversation on page load", "loadConversation(null);" in html and "/api/conversation" in html)
    check("UI syncs from status poll", "syncConversation(s)" in html and "active_conversation_id" in html
          and "conversation_version" in html)
    check("UI sync does not touch input", "getElementById('msg').value =" not in html.split("function renderConversation")[1].split("function toggleChats")[0])
    check("UI renders saved ratings", "applyRating(" in html)
    check("UI sends conversation_id", "conversation_id: sendConv" in html)

    for fn in ("conversation_store.py", "agent_server.py", "test_conversations.py"):
        src = open(os.path.join(HERE, fn)).read()
        check("no walrus in %s" % fn, (":" + "=") not in src)
        check("no future annotations in %s" % fn, ("from __future__" + " import annotations") not in src)
        try:
            ast.parse(src, feature_version=(3, 6))
            check("py36 ast %s" % fn, True)
        except SyntaxError as e:
            check("py36 ast %s" % fn, False, str(e))

    print("")
    if FAILED:
        print("%d CHECKS FAILED, %d passed" % (FAILED, PASSED))
        return 1
    print("ALL %d CHECKS PASSED" % PASSED)
    return 0


if __name__ == "__main__":
    sys.exit(main())
