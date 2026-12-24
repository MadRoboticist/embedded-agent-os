#!/usr/bin/env python3
"""
Two-pass indexed-weights agent for the Jetson TX1.

  Route  -> master pass on base weights picks an index id (+ use_vision)
  Swap   -> llama-server switches to that index's LoRA (or base weights)
  Execute-> answer with the index system prompt, recent corrections, and
            live camera detections when relevant.

Grok (xAI) is called ONLY when the user explicitly asks: message starts with
"/grok" or the caller passes ask_grok=True (the "Ask Grok" button).

Python 3.6 compatible. Stdlib only.
"""
import os
import re
import sys
import json
import threading
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_index

LLAMA_URL = weight_index.LLAMA_URL
XAI_KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")
XAI_URL = "https://api.x.ai/v1/chat/completions"
XAI_MODEL = os.environ.get("XAI_MODEL", "grok-3")

# llama-server handles one slot on the TX1; serialize route/swap/execute.
LLM_LOCK = threading.RLock()

VISION_WORDS = [
    "see", "seeing", "look", "looking", "camera", "video", "frame", "view",
    "detect", "detected", "object", "objects", "visible", "scene", "watch",
    "in front", "around you", "what is there", "what's there", "who is",
    "picture", "image", "show me",
]
ROBOT_WORDS = [
    "drive", "move", "turn", "stop", "forward", "backward", "reverse",
    "motor", "motors", "wheel", "wheels", "rotate", "navigate", "go to",
    "arm", "grip", "gripper", "steer", "speed up", "slow down",
]


def _post_json(url, payload, headers=None, timeout=120):
    hdrs = {"Content-Type": "application/json"}
    if headers:
        hdrs.update(headers)
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8", "replace"))
    except urllib.error.HTTPError as e:
        detail = ""
        try:
            detail = e.read().decode("utf-8", "replace")[:300]
        except Exception:
            pass
        raise RuntimeError("HTTP %s from %s %s" % (e.code, url, detail))


def llama_chat(messages, lora=None, max_tokens=160, temperature=0.4, timeout=180):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "cache_prompt": True,
    }
    if lora is not None:
        payload["lora"] = lora
    result = _post_json(LLAMA_URL + "/v1/chat/completions", payload, timeout=timeout)
    try:
        return (result["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("unexpected llama-server reply: %s" % str(result)[:200])


def wants_grok(text, ask_grok=False):
    if ask_grok:
        return True
    return (text or "").strip().lower().startswith("/grok")


def strip_grok_prefix(text):
    t = (text or "").strip()
    if t.lower().startswith("/grok"):
        t = t[5:].lstrip(" :,-")
    return t


def _has_word(text, words):
    low = " " + (text or "").lower() + " "
    for w in words:
        if " " in w:
            if w in low:
                return True
        elif re.search(r"\b" + re.escape(w) + r"\b", low):
            return True
    return False


def keyword_route(text):
    ids = [e.get("id") for e in weight_index.list_indices()]
    if _has_word(text, VISION_WORDS) and "vision_scene" in ids:
        return {"index": "vision_scene", "use_vision": True, "method": "keywords"}
    if _has_word(text, ROBOT_WORDS) and "robot_control" in ids:
        return {"index": "robot_control", "use_vision": _has_word(text, VISION_WORDS), "method": "keywords"}
    fallback = "general" if "general" in ids else (ids[0] if ids else "general")
    return {"index": fallback, "use_vision": False, "method": "keywords"}


def _catalog_text():
    lines = []
    for e in weight_index.list_indices():
        if e.get("id") == "router":
            continue
        lines.append("- %s: %s" % (e.get("id"), e.get("description") or e.get("name")))
    return "\n".join(lines)


def _parse_route_json(reply):
    if not reply:
        return None
    m = re.search(r"\{.*?\}", reply, re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    idx = obj.get("index") or obj.get("index_id") or obj.get("id")
    if not isinstance(idx, str):
        return None
    entry = weight_index.get_index(idx.strip())
    if entry is None:
        return None
    uv = obj.get("use_vision", False)
    if isinstance(uv, str):
        uv = uv.strip().lower() in ("true", "yes", "1")
    return {"index": entry["id"], "use_vision": bool(uv)}


def route(text):
    """Pass 1: master router on base weights (or a registered 'router' LoRA)."""
    router_entry = weight_index.get_index("router")
    if router_entry and router_entry.get("path"):
        request, _ = weight_index.lora_request_for("router")
    else:
        request, _ = weight_index.lora_request_for(None)
    system = (
        "You are a router. Choose which skill index should answer the user.\n"
        "Skill indices:\n" + _catalog_text() + "\n"
        "Reply with only JSON: {\"index\": \"<id>\", \"use_vision\": true or false}. "
        "Set use_vision true only if the user asks about what the camera sees."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "what do you see right now?"},
        {"role": "assistant", "content": "{\"index\": \"vision_scene\", \"use_vision\": true}"},
        {"role": "user", "content": text},
    ]
    reply = None
    try:
        reply = llama_chat(messages, lora=request, max_tokens=40, temperature=0.0, timeout=120)
    except Exception:
        reply = None
    parsed = _parse_route_json(reply)
    kw = keyword_route(text)
    if parsed is None:
        kw["router_reply"] = reply
        return kw
    parsed["method"] = "model"
    parsed["router_reply"] = reply
    # The tiny model can miss obvious camera questions; trust clear keywords.
    if kw["use_vision"] and not parsed["use_vision"]:
        parsed["use_vision"] = True
        if parsed["index"] == "general" and kw["index"] == "vision_scene":
            parsed["index"] = "vision_scene"
            parsed["method"] = "model+keywords"
    return parsed


def _detections_text(detections):
    if detections is None:
        return "Camera detections are unavailable."
    if isinstance(detections, dict):
        status = detections.get("status") or ""
        dets = detections.get("detections") or []
    else:
        status = ""
        dets = detections
    if not dets:
        if status and status != "ok":
            return "Camera detector status: %s. No object list available." % status
        return "The camera detector currently sees no recognized objects."
    counts = {}
    order = []
    for d in dets:
        label = d.get("label", "object") if isinstance(d, dict) else str(d)
        if label not in counts:
            order.append(label)
        counts[label] = counts.get(label, 0) + 1
    parts = []
    for label in order:
        n = counts[label]
        parts.append("%d %s" % (n, label) if n > 1 else label)
    return "Objects detected by the camera right now: " + ", ".join(parts) + "."


def execute(text, index_id, use_vision, detections=None, history=None):
    """Pass 2: switch to the index weights and answer."""
    entry = weight_index.get_index(index_id) or weight_index.get_active() or {}
    index_id = entry.get("id", index_id)
    swap = weight_index.apply_index_weights(index_id)
    request, _ = weight_index.lora_request_for(index_id)

    system = entry.get("system_prompt") or "You are a helpful local assistant. Answer briefly."
    messages = [{"role": "system", "content": system}]
    messages.extend(weight_index.few_shot_messages(index_id, 3))
    if history:
        for h in history[-4:]:
            if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": str(h["content"])[:500]})
    user = text
    if use_vision:
        user = text + "\n[" + _detections_text(detections) + "]"
    messages.append({"role": "user", "content": user})
    reply = llama_chat(messages, lora=request, max_tokens=160, temperature=0.4)
    return reply, swap


def ask_grok(text, detections=None, use_vision=False, history=None):
    """Explicit-only cloud call. Caller must have checked wants_grok()."""
    if not os.path.exists(XAI_KEY_PATH):
        raise RuntimeError("No xAI key at %s" % XAI_KEY_PATH)
    with open(XAI_KEY_PATH) as f:
        key = f.read().strip()
    system = (
        "You are helping a small robot running on a Jetson TX1. "
        "Answer briefly and practically."
    )
    messages = [{"role": "system", "content": system}]
    if history:
        for h in history[-6:]:
            if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": str(h["content"])[:800]})
    content = text
    if use_vision:
        content += "\n[" + _detections_text(detections) + "]"
    messages.append({"role": "user", "content": content})
    data = {"model": XAI_MODEL, "messages": messages, "temperature": 0.3}
    result = _post_json(XAI_URL, data, headers={"Authorization": "Bearer " + key}, timeout=60)
    return result["choices"][0]["message"]["content"]


def handle_chat(text, ask_grok_flag=False, index_override=None, detections=None, history=None):
    """Full loop. Returns a dict suitable for JSON."""
    text = (text or "").strip()
    explicit_grok = wants_grok(text, ask_grok_flag)
    clean = strip_grok_prefix(text) if explicit_grok else text
    if not clean:
        clean = "What do you see?" if explicit_grok else ""
    if not clean:
        return {"reply": "", "error": "empty message"}

    with LLM_LOCK:
        if index_override and weight_index.get_index(index_override):
            entry = weight_index.get_index(index_override)
            decision = {
                "index": entry["id"],
                "use_vision": ("camera" in (entry.get("tools") or []) and _has_word(clean, VISION_WORDS))
                or entry["id"] == "vision_scene",
                "method": "manual",
            }
        elif explicit_grok:
            decision = keyword_route(clean)
            decision["method"] = "keywords"
        else:
            decision = route(clean)

        index_id = decision["index"]
        use_vision = bool(decision.get("use_vision"))
        weight_index.set_active_quiet(index_id)

        if explicit_grok:
            try:
                reply = ask_grok(clean, detections, use_vision or _has_word(clean, VISION_WORDS), history)
                source = "grok"
                error = None
            except Exception as e:
                reply = "Grok request failed: %s" % e
                source = "grok"
                error = str(e)
            weight_index.log_example(index_id, {
                "type": "grok",
                "prompt": clean,
                "response": reply,
                "detections": _detections_text(detections) if use_vision else "",
            })
            return {
                "reply": reply,
                "source": source,
                "index": index_id,
                "use_vision": use_vision,
                "route_method": decision.get("method"),
                "error": error,
            }

        try:
            reply, swap = execute(clean, index_id, use_vision, detections, history)
            error = None
        except Exception as e:
            reply = "Local model error: %s" % e
            swap = {"detail": "not run"}
            error = str(e)
        weight_index.log_example(index_id, {
            "type": "interaction",
            "prompt": clean,
            "response": reply,
            "use_vision": use_vision,
            "detections": _detections_text(detections) if use_vision else "",
        })
        return {
            "reply": reply,
            "source": "local",
            "index": index_id,
            "use_vision": use_vision,
            "route_method": decision.get("method"),
            "weights": swap.get("detail"),
            "lora_applied": swap.get("lora_applied", False),
            "error": error,
        }


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) or "Hello"
    print(json.dumps(handle_chat(msg), indent=2))
