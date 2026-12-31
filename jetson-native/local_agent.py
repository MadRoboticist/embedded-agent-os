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
import training_sets
import web_trainer
import zoom_crop
import review_queue
import trt_detector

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


# ------------------------------------------------------------------ zoom-in inspection (local only)

_ZOOM_REQUEST_RE = re.compile(
    r"\b(?:zoom\s*(?:in|into|closer)|look\s+closer|look\s+closely|closer\s+look|"
    r"inspect\s+closely|take\s+a\s+closer\s+look|what(?:'s|\s+is)\s+that|whats\s+that)\b",
    re.I,
)
_ZOOM_CALL_RE = re.compile(r"\bzoom_inspect\s*\(([^)\n]*)\)", re.I)
_UNCERTAIN_RE = re.compile(
    r"(?:hard\s+to\s+(?:tell|see|make\s+out)|too\s+small|can(?:'|no)?t\s+(?:quite\s+)?(?:make\s+out|tell|see)|"
    r"cannot\s+(?:make\s+out|tell|see)|unclear|not\s+sure\s+(?:what|if)|unable\s+to\s+(?:tell|identify|see)|"
    r"difficult\s+to\s+(?:see|tell|identify)|blurry|not\s+clear)",
    re.I,
)


# "who is that", "can you see me", "what am I holding", "I'm Dave": about somebody in the picture
_ABOUT_SOMEBODY_RE = re.compile(
    r"\b(?:who|who's|whos|am\s+i|i\s+am|i'm|myself|(?:see|at|on|around|know|recogni[sz]e|remember|find)\s+me)\b", re.I)


def wants_zoom_inspect(text):
    """True when the user explicitly asks to zoom / look closer / asks 'what is that?'."""
    s = (text or "").strip()
    if not s:
        return False
    if s.lower().startswith("/zoom"):
        return True
    return bool(_ZOOM_REQUEST_RE.search(s))


def reply_signals_uncertainty(reply):
    return bool(_UNCERTAIN_RE.search(reply or ""))


def _box_from_overlays(overlays):
    for it in overlays or []:
        if isinstance(it, dict) and it.get("type") == "box":
            try:
                # Overlay boxes use the 0..1000 draw_box convention.
                vals = [float(it["x"]) / 10.0, float(it["y"]) / 10.0,
                        float(it["w"]) / 10.0, float(it["h"]) / 10.0]
            except (KeyError, TypeError, ValueError):
                continue
            b = zoom_crop.parse_box_coords("draw_box(%s, %s, %s, %s)" % tuple(vals), fallback=False)
            if b:
                return b
    return None


def _choose_zoom_box(user_text, res, image_jpeg, locate=None):
    raw = (res or {}).get("raw_reply") or (res or {}).get("reply") or ""
    m = _ZOOM_CALL_RE.search(raw)
    if m and re.search(r"\d", m.group(1)):
        b = zoom_crop.parse_box_coords("zoom_inspect(%s)" % m.group(1), fallback=False)
        if b:
            return b
    # User may have typed coordinates, e.g. "zoom in on 10, 20, 30, 40".
    if re.search(r"\d", user_text or ""):
        b = zoom_crop.parse_box_coords(user_text, fallback=False)
        if b:
            return b
    # On-demand TensorRT: a tight detector box beats a rough VLM guess or overlay.
    tb = trt_zoom_box(user_text, image_jpeg)
    if tb:
        return tb
    b = zoom_crop.parse_box_coords(raw, fallback=False) if "draw_box" in raw.lower() else None
    if b:
        return b
    b = _box_from_overlays((res or {}).get("overlays"))
    if b:
        return b
    locate_fn = locate or web_trainer.locate_camera_object
    try:
        with agent_router.LLM_LOCK:
            located = locate_fn(image_jpeg) or ""
    except Exception:
        located = ""
    return zoom_crop.parse_box_coords(located)


def trt_zoom_box(user_text, image_jpeg):
    """Tight TensorRT box for a chat zoom-in, or None to fall back to SmolVLM locate.

    Uses the detection matching the user's words; for "what is that?" / "zoom in"
    with no named object, uses the most confident / central detection.
    """
    if not image_jpeg:
        return None
    try:
        if not trt_detector.available():
            return None
        res = trt_detector.detect_jpeg(image_jpeg)
    except Exception:
        return None
    if not res.get("ok"):
        return None
    dets = res.get("detections") or []
    if not dets:
        return None
    matched = trt_detector.match_detections(dets, user_text)
    if not matched and _ABOUT_SOMEBODY_RE.search((user_text or "").replace(u"\u2019", "'")):
        matched = trt_detector.match_detections(dets, "person")
        if not matched:                 # rather let SmolVLM look than take a chair for somebody
            return None
    if matched:
        pick = trt_detector.pick_central_detection(matched)
    elif _names_unknown_target(user_text):
        # Named something the detector does not know (custom part): let SmolVLM locate it.
        return None
    else:
        pick = trt_detector.pick_central_detection(dets)
    return trt_detector.detection_box_pct(pick) if pick else None


# What people hold up to have it read. Whoever holds it often has the phone in the other hand, so that comes last
_PRINTED_THINGS = ("bottle", "book", "cup", "vase", "bowl", "wine glass", "stop sign", "suitcase", "handbag", "tv", "laptop", "clock")
_LAST_THINGS = ("cell phone", "remote")
CLOSE_PCT = 70.0            # a thing this wide or high in the picture gains nothing from a closer look
HOLD_CLOSER = "I can't read it from here. Hold it closer to my camera, please."


def reading_box(user_text, image_jpeg):
    """Where the thing is that he shall read: what the words name, else what somebody holds, else that person. Or None."""
    try:
        res = trt_detector.detect_jpeg(image_jpeg) if image_jpeg and trt_detector.available() else {}
    except Exception:
        return None
    dets = (res.get("detections") or []) if res.get("ok") else []
    people = [b for b in (trt_detector.detection_box_pct(d) for d in dets if d.get("label") == "person") if b]

    def held(d):
        b = trt_detector.detection_box_pct(d)
        return bool(b) and any(p["x"] < b["x"] + b["w"] / 2 < p["x"] + p["w"] and p["y"] < b["y"] + b["h"] / 2 < p["y"] + p["h"] for p in people)

    named = trt_detector.match_detections(dets, user_text)
    for some in (named, [d for d in dets if d.get("label") in _PRINTED_THINGS or d.get("custom_class")], [d for d in dets if d.get("label") in _LAST_THINGS]):
        pick = trt_detector.pick_central_detection([d for d in some if held(d)] or some)
        if pick:
            return trt_detector.detection_box_pct(pick)
    return max(people, key=lambda b: b["w"] * b["h"]) if people else None


def _names_unknown_target(user_text):
    """True when the user names a target ("zoom in on the bracket") that is not a COCO label."""
    if trt_detector.query_labels(user_text):
        return False
    try:
        if trt_detector.query_custom_labels(user_text):
            return False
    except Exception:
        pass
    m = re.search(r"\b(?:on|at|into|around)\s+(?:the|my|a|an|that|this)?\s*([a-z][a-z\-]*)", user_text or "", re.I)
    if not m:
        return False
    word = m.group(1).lower()
    return word not in ("it", "that", "this", "there", "here", "something", "object", "thing", "center", "middle")


def zoom_inspect(image_jpeg, box, question=None, describe_zoom=None):
    """Crop box (percentages) from the live frame and ask ONLY the local SmolVLM."""
    crop, used = zoom_crop.crop_jpeg_region(image_jpeg, box["x"], box["y"], box["w"], box["h"])
    if not crop:
        return None, None
    try:
        with agent_router.LLM_LOCK:
            if describe_zoom is not None:
                answer = describe_zoom(crop)
            else:
                answer = web_trainer.describe_zoomed_crop(crop, question=question)
    except Exception:
        answer = None
    return (answer or "").strip() or None, used


def maybe_zoom_inspect(text, res, image_jpeg, locate=None, describe_zoom=None, sharp_jpeg=None):
    """Add a zoom-in local retry when asked or when the local answer is uncertain.

    Returns res unchanged (no extra model call) for confident normal answers.
    """
    if not isinstance(res, dict):
        return res
    raw = res.get("raw_reply") or res.get("reply") or ""
    explicit = wants_zoom_inspect(text)
    model_asked = bool(_ZOOM_CALL_RE.search(raw))
    # Unsure without having been shown the picture: it was not about what he sees, so a closer look can't help.
    uncertain = res.get("use_vision") is not False and reply_signals_uncertainty(res.get("reply") or raw)
    reading = image_jpeg and agent_router.is_reading_question(text)
    if not (explicit or model_asked or uncertain or reading):
        return res
    if res.get("tool_used") or res.get("train_job_id"):
        return res
    if not image_jpeg:
        if explicit:
            res["zoom_retry"] = False
            res["zoom_note"] = "No camera frame to zoom into."
        return res
    if reading:
        image_jpeg = sharp_jpeg or image_jpeg
        box = reading_box(text, image_jpeg)
        if not box or max(box["w"], box["h"]) >= CLOSE_PCT and box.get("label") != "person":        # the whole picture shows it as well as a part of it
            if uncertain:
                res["reply"] = HOLD_CLOSER
            return res
    else:
        box = _choose_zoom_box(text, res, image_jpeg, locate=locate)
    answer, used = zoom_inspect(image_jpeg, box, question=text, describe_zoom=describe_zoom)
    if not used:
        res["zoom_note"] = "Could not crop the camera frame."
        return res
    label = "zoom"
    overlay = zoom_crop.box_pct_to_overlay(used, label=label)
    overlays = [o for o in (res.get("overlays") or []) if not (isinstance(o, dict) and o.get("dashed"))]
    overlays.append(overlay)
    res["overlays"] = overlays
    res["zoom_retry"] = True
    res["zoom_box"] = [used["x"], used["y"], used["w"], used["h"]]
    res["zoom_reason"] = "requested" if explicit else ("model" if model_asked else "uncertain")
    res["tool_used"] = res.get("tool_used") or "zoom_inspect"
    if answer:
        cleaned = _ZOOM_CALL_RE.sub("", answer).strip()
        if cleaned:
            res["zoom_reply"] = cleaned
            res["reply"] = HOLD_CLOSER if reading and reply_signals_uncertainty(cleaned) else cleaned
    # Still unsure after zooming in: save the crop for David to label (local only).
    zoom_reply = res.get("zoom_reply") or ""
    if (not zoom_reply) or reply_signals_uncertainty(zoom_reply):
        try:
            crop, _b = zoom_crop.crop_jpeg_region(image_jpeg, used["x"], used["y"], used["w"], used["h"],
                                                  pad_pct=0.0)
            if crop:
                q = review_queue.enqueue(crop, local_guess=zoom_reply or (res.get("reply") or ""),
                                         crop_box=used, source="chat", reason="uncertain_after_zoom",
                                         wide_guess=(raw if isinstance(raw, str) else ""))
                res["review_queued"] = bool(q.get("queued"))
                if q.get("queued"):
                    res["review_queue_id"] = q.get("id")
                elif q.get("reason"):
                    res["review_queue_note"] = q.get("reason")
        except Exception as e:
            res["review_queued"] = False
            res["review_queue_note"] = str(e)[:120]
    return res


def handle_local_chat(text, index_override=None, detections=None, history=None,
                      image_jpeg=None, vlm_mode=None, zoom_locate=None, zoom_describe=None, sharp_jpeg=None):
    """sharp_jpeg: the same picture as the camera gave it, to read small print."""
    res = _handle_local_chat_core(text, index_override=index_override, detections=detections,
                                  history=history, image_jpeg=image_jpeg, vlm_mode=vlm_mode)
    if isinstance(res, dict) and res.get("route_method") != "local_tool":
        try:
            res = maybe_zoom_inspect(text, res, image_jpeg, locate=zoom_locate, describe_zoom=zoom_describe, sharp_jpeg=sharp_jpeg)
        except Exception as e:
            res["zoom_note"] = "Zoom inspection failed: %s" % str(e)[:120]
    return res


def _handle_local_chat_core(text, index_override=None, detections=None, history=None,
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

    known_in, known = training_sets.known_index(clean) if index_override in (None, "", training_sets.ABOUT, training_sets.SMALL) else (None, None)
    if known and index_override in (None, "", known_in):
        return {"reply": known, "raw_reply": known, "overlays": [], "source": "local", "index": known_in, "route_method": "known_answer", "error": None}

    # 1b. On-demand TensorRT for overlay / locate / count questions only.
    trt_info = None
    if image_jpeg and trt_detector.wants_detector(clean):
        try:
            if trt_detector.available():
                trt_info = trt_detector.detect_jpeg(image_jpeg)
        except Exception as e:
            trt_info = {"ok": False, "error": str(e)[:120], "detections": []}
    trt_overlays = None
    model_detections = detections
    if trt_info is not None and trt_info.get("ok"):
        dets = trt_info.get("detections") or []
        model_detections = {"detections": dets, "status": "ok",
                            "trt_context": trt_detector.format_detections_context(dets)}
        if trt_detector.wants_overlay(clean):
            if trt_detector.wants_all_objects(clean) or trt_detector.is_generic_overlay(clean):
                chosen = dets
            else:
                chosen = trt_detector.match_detections(dets, clean)
            if chosen:
                trt_overlays = trt_detector.detections_to_overlays(chosen)

    # 2. Step 1: Normal local VLM call via agent_router.handle_chat
    chat_text = clean
    if isinstance(model_detections, dict) and model_detections.get("trt_context"):
        chat_text = clean  # context is passed through detections (see agent_router)
    res = agent_router.handle_chat(
        chat_text,
        ask_grok_flag=False,
        ask_claude_flag=False,
        index_override=index_override,
        detections=model_detections,
        history=history,
        image_jpeg=image_jpeg,
        vlm_mode=vlm_mode,
    )
    if trt_info is not None:
        res["trt_detector"] = {
            "ok": bool(trt_info.get("ok")),
            "elapsed_ms": trt_info.get("elapsed_ms"),
            "count": len(trt_info.get("detections") or []),
        }
        if not trt_info.get("ok"):
            res["trt_detector"]["error"] = trt_info.get("error")
    if trt_overlays:
        res["overlays"] = trt_overlays
        res["trt_overlay"] = True
        res["clear_overlay"] = False
        if not (res.get("reply") or "").strip():
            names = ", ".join(sorted(set(o.get("label", "") for o in trt_overlays)))
            res["reply"] = "Drew %d box%s from the on-demand detector: %s." % (
                len(trt_overlays), "" if len(trt_overlays) == 1 else "es", names)
        if trt_detector.wants_overlay(clean) and res.get("index") != "vision_overlay":
            res["index"] = "vision_overlay"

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
