#!/usr/bin/env python3
"""
Lightweight local agent tool-calling loop for the Jetson TX1.

Keeps all chat 100% local by default (Grok/Claude remain explicit-only via
/grok, /claude, or UI buttons). Supports:
  1. Direct user commands / natural-language triggers:
       /learn <topic> [--no-images]
       "learn about <topic> from the web"
       "train a new index for <topic>"
       /search <query>
       /images <query>
       /clear  |  "clear overlay"
  2. Bounded 2-step local VLM tool loop:
       - Drawing calls: draw_box, draw_circle, draw_line, draw_arrow, draw_label, clear_overlay
       - web_search(query)
       - fetch_images(query, count=6)
       - learn_index(topic, query, include_images=True)

Python 3.6 compatible. Stdlib only.
"""
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import weight_index
import web_trainer

_TOOL_CALL_RE = re.compile(
    r"\b(web_search|fetch_images|learn_index)\s*\(([^\)\n]*)\)",
    re.I,
)

_NL_LEARN_PATTERNS = [
    re.compile(r"^/learn\s+(.+)$", re.I),
    re.compile(r"(?:^|\b)learn\s+(?:about\s+)?(.+?)\s+from\s+the\s+(?:web|internet)\b", re.I),
    re.compile(r"(?:^|\b)train\s+(?:a\s+)?(?:new\s+)?(?:index|lora|model)\s+(?:for|on|about)\s+(.+?)(?:\s+from\s+the\s+(?:web|internet))?$", re.I),
    re.compile(r"(?:^|\b)create\s+(?:a\s+)?(?:new\s+)?index\s+(?:for|on|about)\s+(.+?)\s+from\s+the\s+(?:web|internet)\b", re.I),
]

# Imperative directed-learning requests. Anchored at the start (after an optional
# "please" / "can you" / "go") so questions like "what did you learn?" or
# "how do I learn python?" are never treated as learning commands.
_LEAD = r"^(?:(?:please|hey|ok|okay)[,!]?\s+)*(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
_TAIL = r"(?:\s+(?:from|on|using)\s+the\s+(?:web|internet))?(?:\s+please)?[.!?]*$"
_NL_LEARN_IMPERATIVE = [
    re.compile(_LEAD + r"(?:go\s+(?:and\s+)?)?(?:learn|study|research|read\s+up)\s+about\s+(.+?)" + _TAIL, re.I),
    re.compile(_LEAD + r"(?:go\s+(?:and\s+)?)?study\s+(.+?)\s+(?:from|on)\s+the\s+(?:web|internet)(?:\s+please)?[.!?]*$", re.I),
    re.compile(_LEAD + r"web[\s-]*train(?:ing)?\s+(?:on|about)\s+(.+?)" + _TAIL, re.I),
    re.compile(_LEAD + r"(?:go\s+(?:and\s+)?)?(?:learn|study)\s+(.+?)\s+(?:from|on)\s+the\s+(?:web|internet)(?:\s+please)?[.!?]*$", re.I),
]

_NL_SEARCH_RE = re.compile(r"^/search\s+(.+)$", re.I)
_NL_IMAGES_RE = re.compile(r"^/images\s+(.+)$", re.I)
_NL_CLEAR_RE = re.compile(r"^(?:/clear|clear\s+(?:the\s+)?overlays?|erase\s+(?:the\s+)?overlays?|remove\s+(?:the\s+)?overlays?)[.!?]*$", re.I)


def _clean_topic(raw):
    t = (raw or "").strip().strip('.?!"\' ')
    no_img = False
    if re.search(r"(--no-images|\btext\s+only\b|\bwithout\s+images\b)", t, re.I):
        no_img = True
        t = re.sub(r"(--no-images|\btext\s+only\b|\bwithout\s+images\b)", "", t, flags=re.I).strip()
    t = re.sub(r"\s+", " ", t).strip(" .,?!")
    return t, (not no_img)


def detect_direct_command(text):
    """Detect direct slash or natural-language local tool triggers.

    Returns None or {"tool": ..., "args": {...}}.
    """
    s = (text or "").strip()
    if not s:
        return None
    if _NL_CLEAR_RE.match(s):
        return {"tool": "clear_overlay", "args": {}}
    m = _NL_SEARCH_RE.match(s)
    if m:
        return {"tool": "web_search", "args": {"query": m.group(1).strip()}}
    m = _NL_IMAGES_RE.match(s)
    if m:
        return {"tool": "fetch_images", "args": {"query": m.group(1).strip(), "count": 6}}
    for pat in _NL_LEARN_IMPERATIVE:
        m = pat.match(s)
        if m:
            topic, inc_img = _clean_topic(m.group(1))
            if topic and not topic.endswith("?"):
                return {"tool": "learn_index", "args": {"topic": topic, "query": topic,
                                                        "include_images": inc_img, "directed": True}}
    for pat in _NL_LEARN_PATTERNS:
        m = pat.search(s)
        if m:
            topic, inc_img = _clean_topic(m.group(1))
            if topic:
                return {"tool": "learn_index", "args": {"topic": topic, "query": topic, "include_images": inc_img}}
    return None


def parse_tool_calls(text):
    """Parse non-drawing local tool calls emitted by the VLM."""
    if not text:
        return []
    calls = []
    for m in _TOOL_CALL_RE.finditer(text):
        fn = m.group(1).lower()
        pos, kw = agent_router._parse_call_args(m.group(2))
        if fn == "web_search":
            q = kw.get("query") or (pos[0] if pos else "")
            if q:
                calls.append({"tool": "web_search", "args": {"query": q}})
        elif fn == "fetch_images":
            q = kw.get("query") or (pos[0] if pos else "")
            cnt_raw = kw.get("count") or (pos[1] if len(pos) > 1 else "6")
            try:
                cnt = int(cnt_raw)
            except (TypeError, ValueError):
                cnt = 6
            if q:
                calls.append({"tool": "fetch_images", "args": {"query": q, "count": cnt}})
        elif fn == "learn_index":
            topic = kw.get("topic") or (pos[0] if pos else "")
            q = kw.get("query") or (pos[1] if len(pos) > 1 else topic)
            inc_raw = kw.get("include_images")
            if inc_raw is None and len(pos) > 2:
                inc_raw = pos[2]
            inc = True if inc_raw is None else (str(inc_raw).strip().lower() not in ("false", "0", "no"))
            if topic:
                calls.append({"tool": "learn_index", "args": {"topic": topic, "query": q or topic, "include_images": inc}})
    return calls


def _format_search_summary(query, hits):
    if not hits:
        return "No web results found for '%s'." % query
    lines = ["Web results for '%s':" % query]
    for h in hits[:3]:
        lines.append("- %s: %s" % (h.get("title") or "Result", (h.get("snippet") or "")[:200]))
    return "\n".join(lines)


def execute_tool(call):
    """Execute one local Python tool safely and return a result dict."""
    name = (call or {}).get("tool")
    args = (call or {}).get("args") or {}

    if name == "clear_overlay":
        return {
            "ok": True,
            "tool": "clear_overlay",
            "clear_overlay": True,
            "reply": "Cleared the video overlay.",
        }

    if name == "web_search":
        q = (args.get("query") or "").strip()
        hits = web_trainer.web_search(q, max_results=4)
        return {
            "ok": bool(hits),
            "tool": "web_search",
            "query": q,
            "results": hits,
            "summary": _format_search_summary(q, hits),
        }

    if name == "fetch_images":
        q = (args.get("query") or "").strip()
        cnt = args.get("count", 6)
        res = web_trainer.fetch_images(q, count=cnt)
        imgs = res.get("images") or []
        summary = (
            "Downloaded %d labeled images for '%s' into %s." % (len(imgs), q, res.get("dir"))
            if imgs else ("Image search for '%s' failed: %s" % (q, res.get("error") or "no images"))
        )
        return {
            "ok": bool(imgs),
            "tool": "fetch_images",
            "query": q,
            "dir": res.get("dir"),
            "count": len(imgs),
            "images": imgs,
            "summary": summary,
        }

    if name == "learn_index":
        topic = (args.get("topic") or "").strip()
        q = (args.get("query") or topic).strip()
        inc = bool(args.get("include_images", True))
        job_res = web_trainer.start_web_learn_job(topic, query=q, include_images=inc)
        if job_res.get("ok"):
            mode = "web text + Wikimedia images" if inc else "web text only"
            if job_res.get("queued"):
                reply = (
                    "Queued web learning for '%s' (index '%s', %s) at position #%s. "
                    "It runs after the current training finishes; watch live progress below."
                ) % (topic, job_res["index"], mode, max(1, int(job_res.get("queue_position") or 1)))
            else:
                reply = (
                    "Started web learning for '%s' into index '%s' (%s). "
                    "Watch live progress below; llama-server will reload automatically when done."
                ) % (topic, job_res["index"], mode)
            return {
                "ok": True,
                "tool": "learn_index",
                "index": job_res["index"],
                "created_index": job_res.get("created_index", False),
                "train_job_id": job_res["job_id"],
                "reply": reply,
            }
        return {
            "ok": False,
            "tool": "learn_index",
            "error": job_res.get("error") or "could not start web learning",
            "reply": "Could not start web learning for '%s': %s" % (topic, job_res.get("error") or "unknown error"),
        }

    return {"ok": False, "tool": name, "error": "unknown tool"}


def handle_local_chat(text, index_override=None, detections=None, history=None,
                      image_jpeg=None, vlm_mode=None):
    """Run local-only chat with direct triggers and a bounded 2-step VLM tool loop."""
    clean = (text or "").strip()
    if not clean:
        return {"reply": "", "overlays": [], "error": "empty message"}

    weight_index.ensure_index()

    # 1. Direct local user triggers (slash commands or clear NL requests)
    direct = detect_direct_command(clean)
    if direct is not None:
        tres = execute_tool(direct)
        if direct["tool"] == "clear_overlay":
            return {
                "reply": tres["reply"],
                "overlays": [],
                "clear_overlay": True,
                "source": "local",
                "index": "vision_overlay",
                "route_method": "local_tool",
                "tool_used": "clear_overlay",
                "error": None,
            }
        if direct["tool"] == "learn_index":
            return {
                "reply": tres["reply"],
                "overlays": [],
                "source": "local",
                "index": tres.get("index") or "general",
                "route_method": "local_tool",
                "tool_used": "learn_index",
                "train_job_id": tres.get("train_job_id"),
                "auto_created_index": bool(tres.get("created_index")),
                "auto_created_id": tres.get("index") if tres.get("created_index") else None,
                "error": tres.get("error"),
            }
        if direct["tool"] in ("web_search", "fetch_images"):
            return {
                "reply": tres.get("summary") or "Done.",
                "overlays": [],
                "source": "local",
                "index": (weight_index.get_active() or {}).get("id") or "general",
                "route_method": "local_tool",
                "tool_used": direct["tool"],
                "tool_result": tres,
                "error": None if tres.get("ok") else tres.get("error"),
            }

    # 2. Step 1: Normal local VLM call via agent_router.handle_chat
    res = agent_router.handle_chat(
        clean,
        ask_grok_flag=False,
        ask_claude_flag=False,
        index_override=index_override,
        detections=detections,
        history=history,
        image_jpeg=image_jpeg,
        vlm_mode=vlm_mode,
    )

    # 3. Step 2 (bounded to 1 tool round-trip): check if VLM emitted a non-drawing tool call
    raw_reply = res.get("raw_reply") or res.get("reply") or ""
    tool_calls = parse_tool_calls(raw_reply)
    if not tool_calls:
        return res

    call = tool_calls[0]
    tres = execute_tool(call)
    res["tool_used"] = call["tool"]

    if call["tool"] == "learn_index":
        res["reply"] = tres["reply"]
        res["train_job_id"] = tres.get("train_job_id")
        if tres.get("index"):
            res["index"] = tres["index"]
        return res

    # Feed tool result back to local VLM for one concise final answer (step 2 of 2)
    tool_summary = tres.get("summary") or ""
    if tool_summary:
        try:
            with agent_router.LLM_LOCK:
                followup_prompt = (
                    "User asked: %s\nTool %s returned:\n%s\n"
                    "Answer the user briefly in 1-3 sentences using these facts."
                ) % (clean, call["tool"], tool_summary[:800])
                reply2, _, overlays2 = agent_router.execute(
                    followup_prompt,
                    res.get("index") or "general",
                    False,
                    detections=None,
                    history=None,
                    image_jpeg=None,
                    vlm_mode=False,
                )
                if reply2:
                    res["reply"] = reply2
                if overlays2:
                    res["overlays"] = overlays2
        except Exception:
            res["reply"] = tool_summary
    return res
