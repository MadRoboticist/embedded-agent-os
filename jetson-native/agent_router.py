#!/usr/bin/env python3
"""
Two-pass indexed-weights agent for the Jetson TX1 (VLM + overlay capable).

  Route  -> master pass on base weights picks an index id (+ use_vision)
  Swap   -> llama-server switches to that index's LoRA (or base weights)
  Execute-> answer with the index system prompt, recent corrections, and
            live camera JPEG (when VLM mode is active) or detector summary.
            Extracts any OVERLAY: [...] JSON block for live video drawing.

Grok (xAI) and Claude (Anthropic) are called ONLY when the user explicitly asks:
message starts with "/grok" or "/claude", or the caller passes ask_grok=True
or ask_claude=True (the "Ask Grok" / "Ask Claude" buttons).

Python 3.6 compatible. Stdlib only.
"""
import os
import re
import sys
import json
import base64
import threading
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_index

LLAMA_URL = weight_index.LLAMA_URL
VLM_MODE = os.environ.get("AGENT_VLM_MODE", "0") == "1"
XAI_KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")
XAI_URL = "https://api.x.ai/v1/chat/completions"
XAI_MODEL = os.environ.get("XAI_MODEL", "grok-3")
XAI_VISION_MODEL = os.environ.get("XAI_VISION_MODEL", "grok-2-vision-1212")
ANTHROPIC_KEY_PATH = os.path.expanduser("~/.config/agent/anthropic_key")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = os.environ.get("CLAUDE_MODEL", "claude-sonnet-4-20250514")

# llama-server handles one slot on the TX1; serialize route/swap/execute.
LLM_LOCK = threading.RLock()

VISION_WORDS = [
    "see", "seeing", "look", "looking", "camera", "video", "frame", "view",
    "detect", "detected", "object", "objects", "visible", "scene", "watch",
    "in front", "around you", "what is there", "what's there", "who is",
    "picture", "image", "show me", "holding", "desk", "table", "room",
    "read", "text", "sign", "color", "wearing",
]
OVERLAY_WORDS = [
    "highlight", "point", "point out", "point to", "circle", "arrow",
    "draw", "overlay", "mark", "label", "where is", "where's", "locate",
    "find the", "show where", "box around", "put a box",
]
ROBOT_WORDS = [
    "drive", "move", "turn", "stop", "forward", "backward", "reverse",
    "motor", "motors", "wheel", "wheels", "rotate", "navigate", "go to",
    "arm", "grip", "gripper", "steer", "speed up", "slow down",
]

OVERLAY_INSTRUCTIONS = (
    "Whenever pointing something out on the video helps answer the user, append a single line at the very end:\n"
    'OVERLAY: [{"type":"box","x":250,"y":300,"w":200,"h":150,"label":"item","color":"#38bdf8"}]\n'
    "Supported shapes in normalized 0..1000 image coordinates (0,0 top-left; 1000,1000 bottom-right): "
    "box (x,y,w,h), circle (x,y,r), arrow (x1,y1,x2,y2), label (x,y,label)."
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3,8}$")


def _clamp(val, lo=0.0, hi=1000.0):
    try:
        v = float(val)
    except (TypeError, ValueError):
        return None
    if v < lo:
        v = lo
    if v > hi:
        v = hi
    return round(v, 1)


def _clean_color(val, default="#38bdf8"):
    if isinstance(val, str) and _HEX_COLOR_RE.match(val.strip()):
        return val.strip()
    return default


def _clean_label(val):
    if val is None:
        return ""
    return str(val).strip()[:48]


def _normalize_overlay_item(item):
    if not isinstance(item, dict):
        return None
    kind = str(item.get("type") or item.get("shape") or "").strip().lower()
    if kind in ("rect", "rectangle", "bbox"):
        kind = "box"
    elif kind in ("text", "tag"):
        kind = "label"
    if kind not in ("box", "circle", "arrow", "label"):
        return None

    color = _clean_color(item.get("color"))
    label = _clean_label(item.get("label") or item.get("text"))

    if kind == "box":
        x = _clamp(item.get("x"))
        y = _clamp(item.get("y"))
        w = _clamp(item.get("w"), 1.0, 1000.0)
        h = _clamp(item.get("h"), 1.0, 1000.0)
        if None in (x, y, w, h):
            return None
        return {"type": "box", "x": x, "y": y, "w": w, "h": h, "label": label, "color": color}

    if kind == "circle":
        x = _clamp(item.get("x") if item.get("x") is not None else item.get("cx"))
        y = _clamp(item.get("y") if item.get("y") is not None else item.get("cy"))
        r = _clamp(item.get("r") if item.get("r") is not None else item.get("radius"), 2.0, 500.0)
        if None in (x, y, r):
            return None
        return {"type": "circle", "x": x, "y": y, "r": r, "label": label, "color": color}

    if kind == "arrow":
        x1 = _clamp(item.get("x1"))
        y1 = _clamp(item.get("y1"))
        x2 = _clamp(item.get("x2"))
        y2 = _clamp(item.get("y2"))
        if None in (x1, y1, x2, y2):
            return None
        return {"type": "arrow", "x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": label, "color": color}

    if kind == "label":
        x = _clamp(item.get("x"))
        y = _clamp(item.get("y"))
        if None in (x, y) or not label:
            return None
        return {"type": "label", "x": x, "y": y, "label": label, "color": color}

    return None


def _try_decode_json(snippet):
    cleaned = re.sub(r",\s*([}\]])", r"\1", snippet)
    decoder = json.JSONDecoder()
    for ch in ("[", "{"):
        pos = cleaned.find(ch)
        if pos >= 0:
            try:
                obj, end = decoder.raw_decode(cleaned, pos)
                return obj, cleaned[end:]
            except ValueError:
                pass
    return None, ""


def parse_overlays(text):
    """Extract OVERLAY: [...] JSON block from a model reply and strip it from display text.

    Tolerant of markdown code fences, single-object responses, and minor trailing commas.
    Returns (clean_text, normalized_overlays).
    """
    if not text:
        return "", []

    m = re.search(r"(?:```[a-zA-Z]*\s*)?OVERLAY\s*:\s*", text, re.I)
    if not m:
        return text.strip(), []

    start_idx = m.start()
    tail = text[m.end():]
    fence_m = re.match(r"```[a-zA-Z]*\s*", tail)
    tail_offset = fence_m.end() if fence_m else 0
    sub = tail[tail_offset:]

    obj, after_json = _try_decode_json(sub)
    if obj is None:
        return text.strip(), []

    raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
    overlays = []
    for it in raw_items:
        norm = _normalize_overlay_item(it)
        if norm is not None:
            overlays.append(norm)

    close_m = re.match(r"\s*```", after_json)
    consumed_after = close_m.end() if close_m else 0

    before = text[:start_idx].rstrip()
    after = after_json[consumed_after:].lstrip()
    if before and after:
        clean = before + "\n" + after
    else:
        clean = before or after
    clean = clean.strip()
    if not clean and overlays:
        clean = "Highlighted on the video."
    return clean, overlays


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


def llama_chat(messages, lora=None, max_tokens=220, temperature=0.4, timeout=180):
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


def wants_claude(text, ask_claude=False):
    if ask_claude:
        return True
    return (text or "").strip().lower().startswith("/claude")


def strip_claude_prefix(text):
    t = (text or "").strip()
    if t.lower().startswith("/claude"):
        t = t[7:].lstrip(" :,-")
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
    if _has_word(text, OVERLAY_WORDS) and "vision_overlay" in ids:
        return {"index": "vision_overlay", "use_vision": True, "method": "keywords"}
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
        'Reply with only JSON: {"index": "<id>", "use_vision": true or false}. '
        "Set use_vision true if the user asks about what the camera sees or asks to highlight/point out something."
    )
    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": "what do you see right now?"},
        {"role": "assistant", "content": '{"index": "vision_scene", "use_vision": true}'},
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
    # The tiny model can miss obvious camera/overlay questions; trust clear keywords.
    if kw["use_vision"] and not parsed["use_vision"]:
        parsed["use_vision"] = True
        if parsed["index"] == "general" and kw["index"] in ("vision_scene", "vision_overlay"):
            parsed["index"] = kw["index"]
            parsed["method"] = "model+keywords"
    if kw["index"] == "vision_overlay" and parsed["index"] in ("general", "vision_scene"):
        parsed["index"] = "vision_overlay"
        parsed["use_vision"] = True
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


def _image_data_uri(image_jpeg):
    if not image_jpeg:
        return None
    b64 = base64.b64encode(image_jpeg).decode("ascii")
    return "data:image/jpeg;base64," + b64


def execute(text, index_id, use_vision, detections=None, history=None, image_jpeg=None, vlm_mode=None):
    """Pass 2: switch to the index weights and answer."""
    is_vlm = VLM_MODE if vlm_mode is None else bool(vlm_mode)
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

    data_uri = _image_data_uri(image_jpeg) if (is_vlm and use_vision) else None
    if data_uri:
        user_text = text
        det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
        if det_list:
            user_text = text + "\n[" + _detections_text(detections) + "]"
        user_content = [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = text
        if use_vision:
            user_content = text + "\n[" + _detections_text(detections) + "]"

    messages.append({"role": "user", "content": user_content})
    raw_reply = llama_chat(messages, lora=request, max_tokens=220, temperature=0.4)
    reply, overlays = parse_overlays(raw_reply)
    return reply, swap, overlays


def ask_grok(text, detections=None, use_vision=False, history=None, image_jpeg=None):
    """Explicit-only cloud call. Caller must have checked wants_grok()."""
    if not os.path.exists(XAI_KEY_PATH):
        raise RuntimeError("No xAI key at %s" % XAI_KEY_PATH)
    with open(XAI_KEY_PATH) as f:
        key = f.read().strip()
    system = (
        "You are helping a small robot running on a Jetson TX1. "
        "Answer briefly and practically."
    )
    if use_vision:
        system = system + "\n" + OVERLAY_INSTRUCTIONS
    messages = [{"role": "system", "content": system}]
    if history:
        for h in history[-6:]:
            if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
                messages.append({"role": h["role"], "content": str(h["content"])[:800]})

    data_uri = _image_data_uri(image_jpeg) if use_vision else None
    if data_uri:
        user_text = text
        det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
        if det_list:
            user_text += "\n[" + _detections_text(detections) + "]"
        content = [
            {"type": "image_url", "image_url": {"url": data_uri}},
            {"type": "text", "text": user_text},
        ]
        model = XAI_VISION_MODEL
    else:
        content = text
        if use_vision:
            content += "\n[" + _detections_text(detections) + "]"
        model = XAI_MODEL

    messages.append({"role": "user", "content": content})
    data = {"model": model, "messages": messages, "temperature": 0.3}
    result = _post_json(XAI_URL, data, headers={"Authorization": "Bearer " + key}, timeout=60)
    raw_reply = result["choices"][0]["message"]["content"]
    return parse_overlays(raw_reply)


def _get_anthropic_key():
    env_key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    if env_key:
        return env_key
    if os.path.exists(ANTHROPIC_KEY_PATH):
        with open(ANTHROPIC_KEY_PATH) as f:
            key = f.read().strip()
        if key:
            return key
    raise RuntimeError(
        "No Anthropic API key found. Set ANTHROPIC_API_KEY or save it with: "
        "mkdir -p ~/.config/agent && echo 'sk-ant-...' > ~/.config/agent/anthropic_key && chmod 600 ~/.config/agent/anthropic_key"
    )


def ask_claude(text, detections=None, use_vision=False, history=None, image_jpeg=None):
    """Explicit-only Anthropic Messages API call. Caller must have checked wants_claude()."""
    key = _get_anthropic_key()
    attach_img = bool(image_jpeg)
    system = (
        "You are helping a small robot running on a Jetson TX1. "
        "Answer briefly and practically."
    )
    if use_vision or attach_img:
        system = system + "\n" + OVERLAY_INSTRUCTIONS

    messages = []
    if history:
        for h in history[-6:]:
            if isinstance(h, dict) and h.get("role") in ("user", "assistant") and h.get("content"):
                role = h["role"]
                content_str = str(h["content"])[:800]
                if messages and messages[-1]["role"] == role:
                    messages[-1]["content"] = messages[-1]["content"] + "\n" + content_str
                else:
                    messages.append({"role": role, "content": content_str})
        if messages and messages[0]["role"] != "user":
            messages = messages[1:]

    user_text = text
    det_list = (detections or {}).get("detections") if isinstance(detections, dict) else detections
    if det_list:
        user_text += "\n[" + _detections_text(detections) + "]"
    elif use_vision and not attach_img:
        user_text += "\n[" + _detections_text(detections) + "]"

    if attach_img:
        b64 = base64.b64encode(image_jpeg).decode("ascii")
        user_content = [
            {
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/jpeg",
                    "data": b64,
                },
            },
            {"type": "text", "text": user_text},
        ]
    else:
        user_content = user_text

    if messages and messages[-1]["role"] == "user":
        messages.append({"role": "assistant", "content": "Understood."})
    messages.append({"role": "user", "content": user_content})

    data = {
        "model": CLAUDE_MODEL,
        "max_tokens": 512,
        "system": system,
        "messages": messages,
        "temperature": 0.3,
    }
    headers = {
        "x-api-key": key,
        "anthropic-version": "2023-06-01",
        "content-type": "application/json",
    }
    result = _post_json(ANTHROPIC_URL, data, headers=headers, timeout=60)
    blocks = result.get("content") or []
    parts = []
    for b in blocks:
        if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
            parts.append(b["text"])
    raw_reply = "\n".join(parts).strip()
    if not raw_reply:
        raise RuntimeError("unexpected Anthropic reply: %s" % str(result)[:200])
    return parse_overlays(raw_reply)


def handle_chat(text, ask_grok_flag=False, index_override=None, detections=None,
                history=None, image_jpeg=None, vlm_mode=None, ask_claude_flag=False):
    """Full loop. Returns a dict suitable for JSON."""
    is_vlm = VLM_MODE if vlm_mode is None else bool(vlm_mode)
    text = (text or "").strip()
    explicit_claude = wants_claude(text, ask_claude_flag)
    explicit_grok = (not explicit_claude) and wants_grok(text, ask_grok_flag)
    explicit_cloud = explicit_claude or explicit_grok
    if explicit_claude:
        clean = strip_claude_prefix(text)
    elif explicit_grok:
        clean = strip_grok_prefix(text)
    else:
        clean = text
    if not clean:
        clean = "What do you see?" if explicit_cloud else ""
    if not clean:
        return {"reply": "", "overlays": [], "error": "empty message"}

    weight_index.ensure_index()
    with LLM_LOCK:
        if index_override:
            entry = weight_index.get_index(index_override)
            if entry is not None:
                uv = ("camera" in (entry.get("tools") or [])) or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
                decision = {"index": entry["id"], "use_vision": uv, "method": "manual"}
            else:
                decision = keyword_route(clean) if explicit_cloud else route(clean)
        else:
            decision = keyword_route(clean) if explicit_cloud else route(clean)

        index_id = decision["index"]
        use_vision = bool(decision.get("use_vision"))
        weight_index.set_active_quiet(index_id)

        if explicit_claude:
            claude_vision = use_vision or bool(image_jpeg) or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            try:
                reply, overlays = ask_claude(clean, detections, claude_vision, history, image_jpeg=image_jpeg)
                source = "claude"
                error = None
            except Exception as e:
                reply = "Claude request failed: %s" % e
                overlays = []
                source = "claude"
                error = str(e)
            weight_index.log_example(index_id, {
                "type": "claude",
                "prompt": clean,
                "response": reply,
                "overlays": overlays,
                "use_vision": claude_vision,
                "detections": _detections_text(detections) if claude_vision else "",
            })
            return {
                "reply": reply,
                "overlays": overlays,
                "source": source,
                "index": index_id,
                "use_vision": claude_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "error": error,
            }

        if explicit_grok:
            grok_vision = use_vision or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            try:
                reply, overlays = ask_grok(clean, detections, grok_vision, history, image_jpeg=image_jpeg)
                source = "grok"
                error = None
            except Exception as e:
                reply = "Grok request failed: %s" % e
                overlays = []
                source = "grok"
                error = str(e)
            weight_index.log_example(index_id, {
                "type": "grok",
                "prompt": clean,
                "response": reply,
                "overlays": overlays,
                "use_vision": grok_vision,
                "detections": _detections_text(detections) if grok_vision else "",
            })
            return {
                "reply": reply,
                "overlays": overlays,
                "source": source,
                "index": index_id,
                "use_vision": grok_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "error": error,
            }

        try:
            reply, swap, overlays = execute(
                clean, index_id, use_vision, detections, history,
                image_jpeg=image_jpeg, vlm_mode=is_vlm,
            )
            error = None
        except Exception as e:
            reply = "Local model error: %s" % e
            swap = {"detail": "not run"}
            overlays = []
            error = str(e)
        weight_index.log_example(index_id, {
            "type": "interaction",
            "prompt": clean,
            "response": reply,
            "overlays": overlays,
            "use_vision": use_vision,
            "detections": _detections_text(detections) if use_vision else "",
        })
        return {
            "reply": reply,
            "overlays": overlays,
            "source": "local",
            "index": index_id,
            "use_vision": use_vision,
            "vlm_mode": is_vlm,
            "route_method": decision.get("method"),
            "weights": swap.get("detail"),
            "lora_applied": swap.get("lora_applied", False),
            "error": error,
        }


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) or "Hello"
    print(json.dumps(handle_chat(msg), indent=2))
