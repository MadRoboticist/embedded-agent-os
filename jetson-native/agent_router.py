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
import tempfile
import base64
import time
import threading
import urllib.request
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import weight_index
import lora_trainer

LLAMA_URL = weight_index.LLAMA_URL
VLM_MODE = os.environ.get("AGENT_VLM_MODE", "0") == "1"
XAI_KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")
XAI_URL = "https://api.x.ai/v1/chat/completions"
# Defaults verified against docs.x.ai and platform.claude.com on Dec 24, 2026.
# The previous defaults (grok-3, grok-2-vision-1212, claude-sonnet-4-20250514) are retired.
XAI_MODEL = os.environ.get("XAI_MODEL", "grok-4.7")
XAI_VISION_MODEL = os.environ.get("XAI_VISION_MODEL", "")  # optional legacy override for image calls
# Retired xAI slugs: grok-2-vision-1212 now returns HTTP 404. Ignore them if still set in the environment.
RETIRED_GROK_MODELS = ("grok-2-vision-1212", "grok-2-1212", "grok-vision-beta", "grok-beta", "grok-3")
if XAI_MODEL in RETIRED_GROK_MODELS:
    XAI_MODEL = "grok-4.7"
if XAI_VISION_MODEL in RETIRED_GROK_MODELS:
    XAI_VISION_MODEL = ""
ANTHROPIC_KEY_PATH = os.path.expanduser("~/.config/agent/anthropic_key")
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
CLAUDE_MODEL = os.environ.get("ANTHROPIC_MODEL") or os.environ.get("CLAUDE_MODEL") or "claude-sonnet-5-6"

# Curated choices for the UI model selectors. Every listed model accepts image input,
# so the same choice is used for text-only and camera-JPEG requests.
GROK_MODELS = [
    {"id": "grok-4.7", "label": "Grok 4.7 (flagship)"},
    {"id": "grok-4.6", "label": "Grok 4.6"},
    {"id": "grok-4.5", "label": "Grok 4.5"},
    {"id": "grok-4.3", "label": "Grok 4.3 (lower cost)"},
    {"id": "grok-4.20-0309-reasoning", "label": "Grok 4.20 reasoning"},
    {"id": "grok-4.20-0309-non-reasoning", "label": "Grok 4.20 non-reasoning"},
]
CLAUDE_MODELS = [
    {"id": "claude-sonnet-5-6", "label": "Claude Sonnet 5.6 (balanced)"},
    {"id": "claude-opus-5-6", "label": "Claude Opus 5.6"},
    {"id": "claude-haiku-5-5", "label": "Claude Haiku 5.5 (fastest)"},
    {"id": "claude-fable-5-2", "label": "Claude Fable 5.2"},
    {"id": "claude-sonnet-5-5", "label": "Claude Sonnet 5.5"},
    {"id": "claude-sonnet-5", "label": "Claude Sonnet 5"},
    {"id": "claude-opus-5-5", "label": "Claude Opus 5.5"},
    {"id": "claude-opus-5", "label": "Claude Opus 5"},
    {"id": "claude-sonnet-4-6", "label": "Claude Sonnet 4.6"},
    {"id": "claude-haiku-4-5-20251001", "label": "Claude Haiku 4.5"},
]
MODEL_PREFS_LOCK = threading.RLock()
_MODEL_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/@+-]{0,127}$")

# ---------------------------------------------------------------- model selection
# David's Grok / Claude picks are saved to ~/.config/agent/model_prefs.json.
# Selecting a model never calls Grok or Claude; it only changes which model an
# explicit /grok, /claude, Ask button, or fix button uses.

def model_prefs_path():
    return os.path.expanduser("~/.config/agent/model_prefs.json")


def valid_model_id(value):
    if not isinstance(value, str):
        return False
    return bool(_MODEL_ID_RE.match(value.strip()))


def _load_model_prefs():
    path = model_prefs_path()
    try:
        with open(path) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    out = {}
    for key in ("grok_model", "claude_model"):
        val = data.get(key)
        if isinstance(val, str) and valid_model_id(val):
            out[key] = val.strip()
    return out


def _default_grok_model(with_image=False):
    if with_image and XAI_VISION_MODEL and not os.environ.get("XAI_MODEL"):
        return XAI_VISION_MODEL
    return XAI_MODEL


def get_selected_models():
    """Return (grok_model, claude_model): saved pick, else env var, else default."""
    with MODEL_PREFS_LOCK:
        prefs = _load_model_prefs()
    grok = prefs.get("grok_model") or _default_grok_model(False)
    claude = prefs.get("claude_model") or CLAUDE_MODEL
    return grok, claude


def _model_choices(curated, current):
    out = [dict(m) for m in curated]
    ids = [m["id"] for m in out]
    if current and current not in ids:
        out.append({"id": current, "label": current + " (custom)"})
    return out


def model_selection_status():
    grok, claude = get_selected_models()
    return {
        "grok_model": grok,
        "claude_model": claude,
        "grok_models": _model_choices(GROK_MODELS, grok),
        "claude_models": _model_choices(CLAUDE_MODELS, claude),
        "model_prefs_path": model_prefs_path(),
    }


def _atomic_write_json(path, obj):
    directory = os.path.dirname(path) or "."
    if not os.path.isdir(directory):
        os.makedirs(directory)
    fd, tmp = tempfile.mkstemp(prefix=".model_prefs.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def save_model_selection(grok_model=None, claude_model=None):
    """Persist picks. Returns the updated model_selection_status() with ok=True,
    or {"ok": False, "error": ...} for invalid input."""
    updates = {}
    if grok_model is not None:
        if not valid_model_id(grok_model):
            return {"ok": False, "error": "invalid grok_model"}
        updates["grok_model"] = grok_model.strip()
    if claude_model is not None:
        if not valid_model_id(claude_model):
            return {"ok": False, "error": "invalid claude_model"}
        updates["claude_model"] = claude_model.strip()
    if not updates:
        return {"ok": False, "error": "grok_model or claude_model required"}
    with MODEL_PREFS_LOCK:
        prefs = _load_model_prefs()
        prefs.update(updates)
        try:
            _atomic_write_json(model_prefs_path(), prefs)
        except (IOError, OSError) as e:
            return {"ok": False, "error": "could not save model selection: %s" % e}
    out = model_selection_status()
    out["ok"] = True
    out["saved"] = True
    return out


def resolve_call_model(provider, grok_model=None, claude_model=None, model=None, with_image=False):
    """Model for one explicit call: per-request override, else saved pick, else env/default.

    Raises ValueError for an invalid override id.
    """
    provider = (provider or "").strip().lower()
    specific = grok_model if provider == "grok" else claude_model
    override = specific if specific not in (None, "") else model
    if override not in (None, ""):
        if not valid_model_id(override):
            raise ValueError("invalid %s model id: %s" % (provider, str(override)[:80]))
        return override.strip()
    with MODEL_PREFS_LOCK:
        prefs = _load_model_prefs()
    if provider == "grok":
        if prefs.get("grok_model"):
            return prefs["grok_model"]
        if with_image and XAI_VISION_MODEL:
            return XAI_VISION_MODEL
        return XAI_MODEL
    return prefs.get("claude_model") or CLAUDE_MODEL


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
    "find the", "show where", "box around", "put a box", "outline",
    "clear overlay", "clear the overlay", "erase overlay", "remove overlay",
]
ROBOT_WORDS = [
    "drive", "move", "turn", "stop", "forward", "backward", "reverse",
    "motor", "motors", "wheel", "wheels", "rotate", "navigate", "go to",
    "arm", "grip", "gripper", "steer", "speed up", "slow down",
]

OVERLAY_INSTRUCTIONS = (
    "To draw on the live video, call simple drawing functions at the end of your reply in 0..1000 coordinates "
    "(0,0 top-left; 1000,1000 bottom-right):\n"
    'draw_circle(x, y, r, "label", "color")\n'
    'draw_box(x, y, w, h, "label", "color")\n'
    'draw_line(x1, y1, x2, y2, "label", "color")\n'
    'draw_label(x, y, "text", "color")\n'
    "clear_overlay()"
)

# Strict GBNF grammar for llama-server /v1/chat/completions when drawing is requested.
# The reply MUST begin directly with a drawing call (no prose prefix: an optional
# free-text sentence let SmolVLM-500M ramble until max_tokens without ever drawing),
# coordinates are limited to 0..1000, labels/colors are short quoted strings, and a
# reply holds 1 to 4 calls.
_GBNF_DEF = "::" + "="
DRAWING_GBNF = (
    'root' + _GBNF_DEF +" " + 'ws? calls ws?\n'
    'calls' + _GBNF_DEF + ' call (sep call){0,3}\n'
    'sep' + _GBNF_DEF +" " + '[ \\t\\n;]+\n'
    'call' + _GBNF_DEF +" " + 'draw-box | draw-circle | draw-line | draw-arrow | draw-label | clear-overlay\n'
    'draw-box' + _GBNF_DEF +" " + '"draw_box(" args4 opt-label ")"\n'
    'draw-circle' + _GBNF_DEF +" " + '"draw_circle(" num ws "," ws num ws "," ws num opt-label ")"\n'
    'draw-line' + _GBNF_DEF +" " + '"draw_line(" args4 opt-label ")"\n'
    'draw-arrow' + _GBNF_DEF +" " + '"draw_arrow(" args4 opt-label ")"\n'
    'draw-label' + _GBNF_DEF +" " + '"draw_label(" num ws "," ws num ws "," ws str (ws "," ws str)? ws? ")"\n'
    'clear-overlay' + _GBNF_DEF +" " + '"clear_overlay(" ws? ")"\n'
    'args4' + _GBNF_DEF +" " + 'num ws "," ws num ws "," ws num ws "," ws num\n'
    'opt-label' + _GBNF_DEF +" " + '(ws "," ws str (ws "," ws str)?)? ws?\n'
    'num' + _GBNF_DEF +" " + '"1000" | [1-9] [0-9] [0-9] | [1-9] [0-9] | [0-9]\n'
    'str' + _GBNF_DEF + ' "\\"" [^"\\\\\\n]{1,16} "\\""\n'
    'ws' + _GBNF_DEF +" " + '" "?\n'
)

_HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{3,8}$")
_NAMED_COLORS = {
    "red": "#ef4444",
    "green": "#22c55e",
    "lime": "#84cc16",
    "blue": "#38bdf8",
    "cyan": "#22d3ee",
    "yellow": "#facc15",
    "orange": "#f97316",
    "purple": "#a855f7",
    "pink": "#ec4899",
    "magenta": "#e879f9",
    "white": "#f8fafc",
    "black": "#0f172a",
}
_DRAW_CALL_RE = re.compile(
    r"\b(draw_box|draw_circle|draw_line|draw_arrow|draw_label|clear_overlay)\s*\(([^\)\n]*)\)",
    re.I,
)
_XML_OVERLAY_RE = re.compile(r"<overlay>(.*?)</overlay>", re.I | re.S)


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
    if isinstance(val, str):
        s = val.strip()
        if _HEX_COLOR_RE.match(s):
            return s
        named = _NAMED_COLORS.get(s.lower())
        if named:
            return named
    return default


def _clean_label(val):
    if val is None:
        return ""
    return str(val).strip()[:48]


def _maybe_scale_unit(vals):
    """If all numeric coordinates are in 0..1 (fractional), scale to 0..1000."""
    nums = []
    for v in vals:
        try:
            nums.append(float(v))
        except (TypeError, ValueError):
            return vals
    if nums and all(0.0 <= n <= 1.0 for n in nums) and any(0.0 < n < 1.0 for n in nums):
        return [n * 1000.0 for n in nums]
    return vals


def _normalize_overlay_item(item):
    if not isinstance(item, dict):
        return None
    kind = str(item.get("type") or item.get("shape") or "").strip().lower()
    if kind in ("rect", "rectangle", "bbox"):
        kind = "box"
    elif kind in ("text", "tag"):
        kind = "label"
    if kind not in ("box", "circle", "arrow", "line", "label"):
        return None

    color = _clean_color(item.get("color"))
    label = _clean_label(item.get("label") or item.get("text"))

    if kind == "box":
        raw = _maybe_scale_unit([item.get("x"), item.get("y"), item.get("w"), item.get("h")])
        x = _clamp(raw[0])
        y = _clamp(raw[1])
        w = _clamp(raw[2], 1.0, 1000.0)
        h = _clamp(raw[3], 1.0, 1000.0)
        if None in (x, y, w, h):
            return None
        return {"type": "box", "x": x, "y": y, "w": w, "h": h, "label": label, "color": color}

    if kind == "circle":
        rx = item.get("x") if item.get("x") is not None else item.get("cx")
        ry = item.get("y") if item.get("y") is not None else item.get("cy")
        rr = item.get("r") if item.get("r") is not None else item.get("radius")
        raw = _maybe_scale_unit([rx, ry, rr])
        x = _clamp(raw[0])
        y = _clamp(raw[1])
        r = _clamp(raw[2], 2.0, 500.0)
        if None in (x, y, r):
            return None
        return {"type": "circle", "x": x, "y": y, "r": r, "label": label, "color": color}

    if kind in ("arrow", "line"):
        raw = _maybe_scale_unit([item.get("x1"), item.get("y1"), item.get("x2"), item.get("y2")])
        x1 = _clamp(raw[0])
        y1 = _clamp(raw[1])
        x2 = _clamp(raw[2])
        y2 = _clamp(raw[3])
        if None in (x1, y1, x2, y2):
            return None
        return {"type": kind, "x1": x1, "y1": y1, "x2": x2, "y2": y2, "label": label, "color": color}

    if kind == "label":
        raw = _maybe_scale_unit([item.get("x"), item.get("y")])
        x = _clamp(raw[0])
        y = _clamp(raw[1])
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
                continue
    return None, snippet


def _split_call_args(arg_str):
    """Split a function call argument list respecting single/double quotes."""
    args = []
    cur = []
    quote = None
    esc = False
    for ch in arg_str:
        if esc:
            cur.append(ch)
            esc = False
            continue
        if ch == "\\" and quote:
            esc = True
            continue
        if quote:
            if ch == quote:
                quote = None
            else:
                cur.append(ch)
            continue
        if ch in ('"', "'"):
            quote = ch
            continue
        if ch == ",":
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail or args:
        args.append(tail)
    return [a for a in args if a != ""]


def _parse_call_args(arg_str):
    pos = []
    kw = {}
    for tok in _split_call_args(arg_str):
        m = re.match(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(.*)$", tok)
        if m:
            val = m.group(2).strip().strip('"').strip("'")
            kw[m.group(1).lower()] = val
        else:
            pos.append(tok.strip().strip('"').strip("'"))
    return pos, kw


def _draw_call_to_overlay(fn, arg_str):
    fn = fn.lower()
    if fn == "clear_overlay":
        return {"_clear": True}
    pos, kw = _parse_call_args(arg_str)

    def get_arg(idx, *names):
        for n in names:
            if n in kw:
                return kw[n]
        if idx < len(pos):
            return pos[idx]
        return None

    if fn == "draw_box":
        item = {
            "type": "box",
            "x": get_arg(0, "x"),
            "y": get_arg(1, "y"),
            "w": get_arg(2, "w", "width"),
            "h": get_arg(3, "h", "height"),
            "label": get_arg(4, "label", "text") or "",
            "color": get_arg(5, "color") or "",
        }
        return _normalize_overlay_item(item)

    if fn == "draw_circle":
        item = {
            "type": "circle",
            "x": get_arg(0, "x", "cx"),
            "y": get_arg(1, "y", "cy"),
            "r": get_arg(2, "r", "radius"),
            "label": get_arg(3, "label", "text") or "",
            "color": get_arg(4, "color") or "",
        }
        return _normalize_overlay_item(item)

    if fn in ("draw_line", "draw_arrow"):
        item = {
            "type": "line" if fn == "draw_line" else "arrow",
            "x1": get_arg(0, "x1"),
            "y1": get_arg(1, "y1"),
            "x2": get_arg(2, "x2"),
            "y2": get_arg(3, "y2"),
            "label": get_arg(4, "label", "text") or "",
            "color": get_arg(5, "color") or "",
        }
        return _normalize_overlay_item(item)

    if fn == "draw_label":
        item = {
            "type": "label",
            "x": get_arg(0, "x"),
            "y": get_arg(1, "y"),
            "label": get_arg(2, "text", "label") or "",
            "color": get_arg(3, "color") or "",
        }
        return _normalize_overlay_item(item)

    return None


def _extract_raw_json_overlays(text):
    """Extract raw JSON object/array blocks that represent valid overlay items."""
    overlays = []
    decoder = json.JSONDecoder()
    # First check fenced json blocks, then raw top-level objects/arrays.
    out_parts = []
    idx = 0
    n = len(text)
    while idx < n:
        ch = text[idx]
        if ch in ("{", "["):
            # Try decoding from idx
            snippet = re.sub(r",\s*([}\]])", r"\1", text[idx:])
            try:
                obj, rel_end = decoder.raw_decode(snippet, 0)
            except ValueError:
                out_parts.append(ch)
                idx += 1
                continue
            raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            found = []
            for it in raw_items:
                norm = _normalize_overlay_item(it)
                if norm is not None:
                    found.append(norm)
            if found:
                overlays.extend(found)
                # Advance past the decoded JSON in original text
                try:
                    _, orig_end = decoder.raw_decode(text, idx)
                except ValueError:
                    orig_end = idx + rel_end
                idx = orig_end
                continue
        out_parts.append(ch)
        idx += 1
    cleaned = "".join(out_parts)
    # Clean up empty markdown code fences left behind after stripping JSON
    cleaned = re.sub(r"```[a-zA-Z]*\s*```", "", cleaned)
    return cleaned, overlays


def parse_overlays_ex(text):
    """Extract overlays from draw_*() calls, <overlay> tags, OVERLAY: JSON, or raw JSON.

    Returns (clean_text, overlays, cleared).
    """
    if not text:
        return "", [], False

    work = text
    overlays = []
    cleared = False

    # 1. <overlay>...</overlay> XML blocks (can contain JSON or draw_* calls)
    def _sub_xml(m):
        inner = m.group(1) or ""
        found_any = False
        obj, _ = _try_decode_json(inner)
        if obj is not None:
            raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            for it in raw_items:
                norm = _normalize_overlay_item(it)
                if norm is not None:
                    overlays.append(norm)
                    found_any = True
        for cm in _DRAW_CALL_RE.finditer(inner):
            res = _draw_call_to_overlay(cm.group(1), cm.group(2))
            if res is not None:
                if res.get("_clear"):
                    cleared_holder[0] = True
                else:
                    overlays.append(res)
                found_any = True
        return "" if found_any else m.group(0)

    cleared_holder = [False]
    work = _XML_OVERLAY_RE.sub(_sub_xml, work)
    if cleared_holder[0]:
        cleared = True

    # 2. OVERLAY: [...] / OVERLAY: {...}
    m = re.search(r"(?:```[a-zA-Z]*\s*)?OVERLAY\s*:\s*", work, re.I)
    if m:
        start_idx = m.start()
        tail = work[m.end():]
        fence_m = re.match(r"```[a-zA-Z]*\s*", tail)
        tail_offset = fence_m.end() if fence_m else 0
        sub = tail[tail_offset:]
        obj, after_json = _try_decode_json(sub)
        if obj is not None:
            raw_items = obj if isinstance(obj, list) else ([obj] if isinstance(obj, dict) else [])
            for it in raw_items:
                norm = _normalize_overlay_item(it)
                if norm is not None:
                    overlays.append(norm)
            close_m = re.match(r"\s*```", after_json)
            consumed_after = close_m.end() if close_m else 0
            before = work[:start_idx].rstrip()
            after = after_json[consumed_after:].lstrip()
            work = (before + "\n" + after) if (before and after) else (before or after)

    # 3. Function-call drawing syntax: draw_box(...), draw_circle(...), draw_line(...), draw_arrow(...), draw_label(...), clear_overlay()
    def _sub_call(cm):
        res = _draw_call_to_overlay(cm.group(1), cm.group(2))
        if res is None:
            return cm.group(0)
        if res.get("_clear"):
            cleared_holder[0] = True
        else:
            overlays.append(res)
        return ""

    work = _DRAW_CALL_RE.sub(_sub_call, work)
    if cleared_holder[0]:
        cleared = True

    # 4. Raw JSON object or array fallback (when model forgets OVERLAY: prefix)
    work, raw_ov = _extract_raw_json_overlays(work)
    if raw_ov:
        overlays.extend(raw_ov)

    # Tidy leftover punctuation/fences/blank lines
    work = re.sub(r"```[a-zA-Z]*\s*```", "", work)
    lines = [ln.rstrip() for ln in work.splitlines()]
    lines = [ln for ln in lines if ln.strip() not in ("", ";")]
    clean = "\n".join(lines).strip()
    if not clean:
        if overlays:
            clean = "Highlighted on the video."
        elif cleared:
            clean = "Cleared the video overlay."
    return clean, overlays, cleared


def parse_overlays(text):
    """Backwards-compatible wrapper returning (clean_text, overlays)."""
    clean, overlays, _ = parse_overlays_ex(text)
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


def repeat_penalty():
    """Repetition penalty for local replies (stops 'there is no X. there is no Y.' loops)."""
    try:
        val = float(os.environ.get("AGENT_REPEAT_PENALTY", "1.15"))
    except (TypeError, ValueError):
        val = 1.15
    return val if val > 0 else 1.15


def llama_chat(messages, lora=None, max_tokens=220, temperature=0.4, timeout=180, grammar=None):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "cache_prompt": True,
        "repeat_penalty": repeat_penalty(),
    }
    if lora is not None:
        payload["lora"] = lora
    if grammar:
        payload["grammar"] = grammar
    try:
        result = _post_json(LLAMA_URL + "/v1/chat/completions", payload, timeout=timeout)
    except RuntimeError:
        if not grammar:
            raise
        # Graceful fallback if llama-server rejects grammar on multimodal requests.
        payload.pop("grammar", None)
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




# ---------------------------------------------------------------- auto index creation
# Deterministic, zero-latency classification so routing stays snappy on the TX1.
# Optional: set AGENT_AUTO_INDEX_LLM=1 to let the local router suggest an id,
# with this deterministic path as the fallback.

STOPWORDS = set([
    "a", "an", "the", "and", "or", "but", "if", "then", "so", "to", "of", "in",
    "on", "at", "for", "from", "by", "with", "about", "into", "over", "after",
    "before", "is", "are", "was", "were", "be", "been", "being", "am", "do",
    "does", "did", "doing", "can", "could", "would", "should", "will", "shall",
    "may", "might", "must", "i", "me", "my", "we", "our", "you", "your", "it",
    "its", "this", "that", "these", "those", "there", "here", "what", "which",
    "who", "whom", "whose", "why", "how", "when", "where", "please", "just",
    "very", "really", "also", "too", "any", "some", "all", "not", "no", "yes",
    "ok", "okay", "hi", "hey", "hello", "thanks", "thank", "tell", "say",
    "said", "know", "think", "want", "need", "like", "get", "got", "make",
    "let", "lets", "us", "me", "now", "right", "currently", "still", "again",
    "up", "down", "out", "off", "than", "as", "have", "has", "had", "having",
])

CHITCHAT_PHRASES = set([
    "hi", "hello", "hey", "thanks", "thank you", "thank you so much", "ok",
    "okay", "yes", "no", "bye", "goodbye", "good morning", "good night",
    "good evening", "good afternoon", "how are you", "how are you doing",
    "how's it going", "hows it going", "what's up", "whats up", "sup", "yo",
    "who are you", "what is your name", "what's your name", "whats your name",
    "tell me a joke", "cool", "nice", "great", "sure", "fine", "alright",
    "good", "lol", "haha", "what can you do", "help", "never mind",
    "nevermind", "sounds good", "got it", "see you", "later",
])

CHITCHAT_WORDS = set([
    "hi", "hello", "hey", "thanks", "thank", "ok", "okay", "yes", "no", "bye",
    "goodbye", "morning", "night", "evening", "afternoon", "cool", "nice",
    "great", "sure", "fine", "alright", "lol", "haha", "sup", "yo", "please",
    "good", "well", "doing", "going",
])

GENERIC_TOPIC_WORDS = set([
    "joke", "jokes", "weather", "time", "date", "day", "today", "name",
    "story", "help", "question", "questions", "thing", "things", "stuff",
    "something", "anything", "everything", "one", "way", "bit", "lot",
])

WEAK_NOUNS = set([
    "machine", "machines", "device", "part", "parts", "item", "items",
    "object", "objects", "area", "side", "top", "bottom", "left",
])

# Everyday objects a camera question may name. These are not a new task domain
# by themselves when the request already matches vision/overlay/robot.
GENERIC_SCENE_OBJECTS = set([
    "cup", "cups", "bottle", "bottles", "chair", "chairs", "person",
    "people", "laptop", "phone", "book", "books", "keyboard", "mouse",
    "dog", "cat", "car", "box", "boxes", "bag", "door", "window",
    "screen", "monitor", "mug", "pen", "pencil", "hand", "hands",
])

TASK_LABELS = {
    "inspect": "inspection",
    "inspecting": "inspection",
    "inspection": "inspection",
    "calibrate": "calibration",
    "calibrating": "calibration",
    "calibration": "calibration",
    "check": "check",
    "checking": "check",
    "diagnose": "diagnosis",
    "diagnosing": "diagnosis",
    "diagnosis": "diagnosis",
    "measure": "measurement",
    "measuring": "measurement",
    "measurement": "measurement",
    "align": "alignment",
    "alignment": "alignment",
    "tune": "tuning",
    "tuning": "tuning",
    "setup": "setup",
    "configure": "setup",
    "configuration": "setup",
    "program": "programming",
    "programming": "programming",
    "solder": "soldering",
    "soldering": "soldering",
    "soldered": "soldering",
}

STARTER_KEYWORDS = {
    "general": [
        "hello", "thanks", "joke", "weather", "conversation", "chat",
    ],
    "vision_scene": [
        "see", "seeing", "look", "looking", "camera", "video", "frame", "view",
        "detect", "detected", "object", "objects", "visible", "scene", "watch",
        "picture", "image", "desk", "table", "room", "text", "sign", "color",
        "wearing", "holding", "front",
    ],
    "vision_overlay": [
        "highlight", "point", "circle", "arrow", "draw", "overlay", "mark",
        "label", "locate", "where",
    ],
    "robot_control": [
        "drive", "move", "turn", "stop", "forward", "backward", "reverse",
        "motor", "motors", "wheel", "wheels", "rotate", "navigate", "steer",
        "gripper", "grip", "arm", "speed",
    ],
}

_TOKEN_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9]*")


def _normalize_utterance(text):
    t = (text or "").strip().lower()
    t = re.sub(r"[^a-z0-9'\s]+", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t


def _stem(word):
    w = (word or "").lower()
    for suf in ("ing", "ed", "es"):
        if len(w) > len(suf) + 3 and w.endswith(suf):
            return w[:-len(suf)]
    if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _tokens(text):
    return [m.group(0).lower() for m in _TOKEN_RE.finditer(text or "")]


def is_chitchat(text):
    norm = _normalize_utterance(text)
    if not norm:
        return True
    if norm in CHITCHAT_PHRASES:
        return True
    toks = _tokens(norm)
    if not toks:
        return True
    content = []
    for t in toks:
        if t in STOPWORDS or t in CHITCHAT_WORDS:
            continue
        content.append(t)
    if not content:
        return True
    if all(t in GENERIC_TOPIC_WORDS or t in CHITCHAT_WORDS for t in content):
        return True
    # Very short generic questions with no domain noun.
    if len(toks) <= 2 and all(
        t in STOPWORDS or t in CHITCHAT_WORDS or t in GENERIC_TOPIC_WORDS or t in ("what", "why", "how", "huh")
        for t in toks
    ):
        return True
    return False


def _starter_vocab():
    vocab = set()
    for words in STARTER_KEYWORDS.values():
        for w in words:
            vocab.add(w)
            vocab.add(_stem(w))
    for w in VISION_WORDS + OVERLAY_WORDS + ROBOT_WORDS:
        for part in w.split():
            vocab.add(part)
            vocab.add(_stem(part))
    return vocab


def content_tokens(text):
    out = []
    for t in _tokens(text):
        if t in STOPWORDS or t in CHITCHAT_WORDS or len(t) < 3:
            continue
        if t in GENERIC_TOPIC_WORDS:
            continue
        out.append(t)
    return out


def distinctive_tokens(text):
    vocab = _starter_vocab()
    out = []
    seen = set()
    for t in content_tokens(text):
        st = _stem(t)
        if t in vocab or st in vocab:
            continue
        if t in WEAK_NOUNS or st in WEAK_NOUNS:
            continue
        if t in seen or st in seen:
            continue
        seen.add(t)
        seen.add(st)
        out.append(t)
    return out


def _index_keyword_set(entry):
    words = set()
    index_id = str(entry.get("id") or "")
    for part in re.split(r"[_\-\s]+", index_id.lower()):
        if part:
            words.add(part)
            words.add(_stem(part))
    for kw in entry.get("keywords") or []:
        for part in str(kw).lower().split():
            words.add(part)
            words.add(_stem(part))
    for part in _tokens(entry.get("description") or ""):
        if part not in STOPWORDS and len(part) >= 3:
            words.add(part)
            words.add(_stem(part))
    starter = STARTER_KEYWORDS.get(entry.get("id"))
    if starter:
        for w in starter:
            words.add(w)
            words.add(_stem(w))
    return words


def _similarity(tokens, entry):
    if not tokens:
        return 0.0
    keys = _index_keyword_set(entry)
    if not keys:
        return 0.0
    hits = 0
    for t in tokens:
        st = _stem(t)
        if t in keys or st in keys:
            hits += 1
            continue
        for k in keys:
            if len(st) >= 4 and len(k) >= 4 and (st in k or k in st):
                hits += 1
                break
    return float(hits) / float(len(tokens))


def _best_existing(tokens, entries, auto_only=False):
    best = None
    best_score = 0.0
    for entry in entries:
        if entry.get("id") == "router":
            continue
        if auto_only and not entry.get("auto_created"):
            continue
        score = _similarity(tokens, entry)
        if score > best_score:
            best_score = score
            best = entry
    return best, best_score


def _task_label(text):
    for t in _tokens(text):
        if t in TASK_LABELS:
            return TASK_LABELS[t]
    return ""


def propose_index_id(text, tokens=None):
    if tokens is None:
        tokens = distinctive_tokens(text)
    nouns = []
    for t in tokens:
        if t in TASK_LABELS and TASK_LABELS[t] == t:
            # keep domain-like task words such as soldering as nouns too
            nouns.append(t)
        elif t not in TASK_LABELS:
            nouns.append(_stem(t) if len(_stem(t)) >= 3 else t)
    # Prefer original distinctive order, deduped.
    clean_nouns = []
    for n in nouns:
        n = re.sub(r"[^a-z0-9]+", "", n.lower())
        if n and n not in clean_nouns:
            clean_nouns.append(n)
    task = _task_label(text)
    parts = []
    if clean_nouns and task and task not in clean_nouns:
        parts = clean_nouns[:2] + [task]
    elif clean_nouns:
        parts = clean_nouns[:3]
    elif task:
        parts = [task]
    else:
        parts = ["task"]
    index_id = "_".join(parts)
    index_id = weight_index.re_sub_underscores(index_id)
    if len(index_id) > 32:
        index_id = index_id[:32].rstrip("_")
    return index_id or "task"


def _visual_request(text):
    return (
        _has_word(text, VISION_WORDS)
        or _has_word(text, OVERLAY_WORDS)
        or _has_word(text, ["inspect", "inspection", "pcb", "board", "solder", "soldering", "camera"])
    )


def _system_prompt_for(index_id, visual):
    topic = index_id.replace("_", " ")
    prompt = (
        "You are the %s specialist of a Jetson TX1 robot. "
        "Answer briefly and practically about %s, in one to three sentences."
        % (topic, topic)
    )
    if visual:
        prompt = prompt + "\n" + OVERLAY_INSTRUCTIONS
    return prompt


def _maybe_llm_proposal(text):
    """Optional local-LLM suggestion. Disabled unless AGENT_AUTO_INDEX_LLM=1."""
    if os.environ.get("AGENT_AUTO_INDEX_LLM", "0") != "1":
        return None
    system = (
        "Propose a new skill index for this user request. "
        'Reply with only JSON: {"id": "snake_case", "description": "...", "keywords": ["..."]}'
    )
    try:
        reply = llama_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": text}],
            max_tokens=80,
            temperature=0.0,
            timeout=20,
        )
    except Exception:
        return None
    m = re.search(r"\{.*?\}", reply or "", re.S)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    idx = obj.get("id")
    if not isinstance(idx, str) or not idx.strip():
        return None
    kws = obj.get("keywords") if isinstance(obj.get("keywords"), list) else []
    desc = obj.get("description") if isinstance(obj.get("description"), str) else ""
    return {"id": idx.strip(), "description": desc.strip(), "keywords": kws}



FOLLOWUP_PHRASES = set([
    "try again", "again", "do it", "do that", "do it again", "redo", "retry",
    "closer", "close", "yes", "no", "thanks", "thank you", "ok", "okay",
    "move it left", "move it right", "a bit higher", "a bit lower", "a bit left",
    "a bit right", "higher", "lower", "more", "less", "almost", "not quite",
    "that is close", "thats close", "go on", "continue", "keep going", "once more",
    "one more time", "same again", "fix it", "adjust it", "nope", "yep", "yeah",
])

FOLLOWUP_WORDS = set([
    "close", "closer", "closest", "quite", "try", "retry", "redo", "again",
    "almost", "bit", "slightly", "little", "more", "less", "left", "right",
    "higher", "lower", "bigger", "smaller", "larger", "move", "shift",
    "nudge", "adjust", "off", "wrong", "perfect", "better", "worse", "once",
    "time", "same", "still", "exactly", "spot", "there", "here", "it",
    "that", "this", "one", "fix", "correct", "correction", "refine", "tweak",
    "up", "down", "little", "much", "too", "far", "near", "onto", "on",
    "not", "but", "please", "yes", "no", "thanks", "thank", "ok", "okay",
    "yep", "nope", "yeah", "continue", "keep", "going", "go", "do", "done",
])


def is_followup(text):
    """Short conversational refinement that refers to the previous turn."""
    raw = (text or "").strip()
    if not raw or raw.startswith("/"):
        return False
    norm = _normalize_utterance(raw)
    if not norm:
        return False
    if norm in FOLLOWUP_PHRASES or norm in CHITCHAT_PHRASES:
        return True
    toks = _tokens(norm)
    if not toks or len(toks) > 16:
        return False
    cue = False
    joined = " " + norm + " "
    for phrase in ("try again", "not quite", "close but", "a bit", "once more", "do it", "do that"):
        if (" " + phrase + " ") in joined:
            cue = True
            break
    leftover = []
    for t in toks:
        st = _stem(t)
        if t in FOLLOWUP_WORDS or st in FOLLOWUP_WORDS or t in STOPWORDS or t in CHITCHAT_WORDS:
            if t in ("try", "again", "closer", "close", "quite", "adjust", "nudge", "retry", "redo"):
                cue = True
            continue
        leftover.append(t)
    if leftover:
        return False
    # All words are refinement / conversational. Treat as follow-up when short.
    return True


def previous_conversation_index():
    active = weight_index.get_active() or {}
    idx = active.get("id")
    if not idx or idx in ("general", "router"):
        return None
    if weight_index.get_index(idx) is None:
        return None
    return idx


def apply_auto_index(text, decision):
    """Decide existing match vs chitchat vs new auto index.

    Mutates/returns a decision dict and adds:
      auto_created_index, auto_created_id, auto_created_description
    """
    decision = dict(decision or {})
    decision["auto_created_index"] = False
    decision["auto_created_id"] = None
    decision["auto_created_description"] = None

    entries = weight_index.list_indices()
    ids = [e.get("id") for e in entries]
    distinctive = distinctive_tokens(text)
    # Short follow-ups / refinements stay on the previous non-general index
    # instead of minting something like "close_quite_try".
    prev = previous_conversation_index()
    if prev and is_followup(text):
        decision["index"] = prev
        prev_entry = weight_index.get_index(prev) or {}
        if prev == "vision_overlay" or prev == "vision_scene" or "camera" in (prev_entry.get("tools") or []):
            decision["use_vision"] = True
        decision["method"] = "followup"
        weight_index.note_usage(prev)
        return decision

    kw_early = keyword_route(text)
    # Explicit drawing / overlay requests always stay on vision_overlay instead of
    # spawning bogus auto-indices like "produce_json_small".
    if kw_early.get("index") == "vision_overlay":
        decision["index"] = "vision_overlay"
        decision["use_vision"] = True
        if decision.get("method") not in ("model", "model+keywords", "manual"):
            decision["method"] = "keywords"
        weight_index.note_usage("vision_overlay")
        return decision

    starter_early = kw_early.get("index") in ("vision_scene", "vision_overlay", "robot_control")
    if starter_early and distinctive and all(
        t in GENERIC_SCENE_OBJECTS or _stem(t) in GENERIC_SCENE_OBJECTS for t in distinctive
    ):
        distinctive = []

    # (b) chitchat / generic small talk stays in general, unless it clearly
    # matched a non-general index already via keywords.
    if is_chitchat(text) and not distinctive:
        if decision.get("index") not in ("vision_scene", "vision_overlay", "robot_control"):
            fallback = "general" if "general" in ids else (ids[0] if ids else "general")
            decision["index"] = fallback
            decision["use_vision"] = False
            decision["method"] = decision.get("method") or "chitchat"
        return decision

    # Match against auto-created / custom indices first so later related
    # requests reuse the minted index instead of creating duplicates.
    best_auto, auto_score = _best_existing(distinctive or content_tokens(text), entries, auto_only=True)
    if best_auto is not None and auto_score >= 0.34:
        decision["index"] = best_auto["id"]
        decision["method"] = "auto_index_reuse"
        if "camera" in (best_auto.get("tools") or []) or _visual_request(text):
            decision["use_vision"] = True
        weight_index.note_usage(best_auto["id"], distinctive)
        return decision

    # Also reuse a custom (non-starter, non-auto) index on keyword overlap.
    custom = []
    starters = set(["general", "vision_scene", "vision_overlay", "robot_control", "router"])
    for e in entries:
        if e.get("id") not in starters and not e.get("auto_created"):
            custom.append(e)
    best_custom, custom_score = _best_existing(distinctive or content_tokens(text), custom, auto_only=False)
    if best_custom is not None and custom_score >= 0.5:
        decision["index"] = best_custom["id"]
        decision["method"] = "keywords"
        weight_index.note_usage(best_custom["id"], distinctive)
        return decision

    kw = keyword_route(text)
    starter_hit = kw.get("index") in ("vision_scene", "vision_overlay", "robot_control")

    # A camera/robot request that only names an everyday object stays on that
    # starter index instead of minting something like "cup".
    if starter_hit and distinctive and all(
        t in GENERIC_SCENE_OBJECTS or _stem(t) in GENERIC_SCENE_OBJECTS for t in distinctive
    ):
        distinctive = []

    # (a) strong starter match and no uncovered domain tokens.
    if starter_hit and not distinctive:
        decision["index"] = kw["index"]
        decision["use_vision"] = bool(kw.get("use_vision")) or bool(decision.get("use_vision"))
        if decision.get("method") not in ("model", "model+keywords", "manual"):
            decision["method"] = "keywords"
        weight_index.note_usage(decision["index"])
        return decision

    # If the model/keywords already picked a non-general index and there is
    # no distinctive uncovered topic, keep that choice.
    if not distinctive:
        if decision.get("index") and decision.get("index") != "general":
            weight_index.note_usage(decision.get("index"))
            return decision
        fallback = "general" if "general" in ids else (ids[0] if ids else "general")
        decision["index"] = fallback
        decision["method"] = decision.get("method") or "keywords"
        return decision

    # (c) real domain request not covered by existing indices.
    # Guard: merge into a similar auto index even at a slightly lower score
    # when any distinctive token overlaps.
    if best_auto is not None and auto_score > 0.0:
        decision["index"] = best_auto["id"]
        decision["method"] = "auto_index_reuse"
        if "camera" in (best_auto.get("tools") or []) or _visual_request(text):
            decision["use_vision"] = True
        weight_index.note_usage(best_auto["id"], distinctive)
        return decision

    if weight_index.count_auto_indices() >= weight_index.MAX_AUTO_INDICES:
        # Cap reached: do not mint more. Prefer closest auto index, else general.
        if best_auto is not None and auto_score > 0.0:
            decision["index"] = best_auto["id"]
            decision["method"] = "auto_index_cap"
            return decision
        fallback = "general" if "general" in ids else (ids[0] if ids else "general")
        decision["index"] = fallback
        decision["method"] = "auto_index_cap"
        decision["auto_index_capped"] = True
        return decision

    proposed = propose_index_id(text, distinctive)
    suggestion = _maybe_llm_proposal(text)
    description = "Task requests about %s." % proposed.replace("_", " ")
    keywords = list(distinctive)
    task = _task_label(text)
    if task and task not in keywords:
        keywords.append(task)
    if suggestion:
        proposed = suggestion.get("id") or proposed
        if suggestion.get("description"):
            description = suggestion["description"]
        for kwrd in suggestion.get("keywords") or []:
            if isinstance(kwrd, str) and kwrd.strip():
                keywords.append(kwrd.strip().lower())

    # If proposed id already exists, reuse it.
    existing = weight_index.get_index(weight_index._slug(proposed).replace("-", "_"))
    if existing is not None:
        decision["index"] = existing["id"]
        decision["method"] = "auto_index_reuse"
        weight_index.note_usage(existing["id"], keywords)
        return decision

    visual = _visual_request(text)
    overlay_hint = ""
    if visual:
        overlay_hint = "Draw boxes, circles, arrows, or labels on the live video when pointing helps."
    entry = weight_index.create_index(
        proposed,
        description=description,
        keywords=keywords,
        system_prompt=_system_prompt_for(proposed, visual),
        overlay_hint=overlay_hint,
        tools=["camera"] if visual else [],
        auto_created=True,
        source_prompt=text,
    )
    decision["index"] = entry["id"]
    decision["use_vision"] = bool(visual) or bool(decision.get("use_vision"))
    decision["method"] = "auto_index"
    decision["auto_created_index"] = True
    decision["auto_created_id"] = entry["id"]
    decision["auto_created_description"] = entry.get("description") or description
    weight_index.note_usage(entry["id"])
    return decision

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



# ---------------------------------------------------------------- conversation context
# Pack as many recent plain-text history turns as fit in llama-server's n_ctx.
# Old turns never carry images; only the current user message gets the live frame.

IMAGE_TOKEN_RESERVE = int(os.environ.get("AGENT_IMAGE_TOKENS", "640"))
CONTEXT_SAFETY_TOKENS = 96
CLOUD_HISTORY_TOKEN_BUDGET = 24000
_CTX_CACHE = {"n_ctx": None, "ts": 0.0, "source": ""}


def estimate_tokens(text):
    """Conservative, zero-latency token estimate (overestimates typical text)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)
    return max(1, len(text) // 3) + 6


def _env_ctx():
    raw = (os.environ.get("LLAMA_CTX") or "").strip()
    try:
        n = int(raw)
        if n > 0:
            return n
    except ValueError:
        pass
    return 4096


def llama_context_size(force=False):
    """Active n_ctx: llama-server /props when reachable, else LLAMA_CTX, else 4096."""
    now = time.time()
    if not force and _CTX_CACHE["n_ctx"] and now - _CTX_CACHE["ts"] < 30:
        return _CTX_CACHE["n_ctx"]
    n_ctx = None
    source = ""
    try:
        req = urllib.request.Request(LLAMA_URL + "/props")
        with urllib.request.urlopen(req, timeout=2) as resp:
            props = json.loads(resp.read().decode("utf-8", "replace"))
        cand = None
        if isinstance(props, dict):
            dgs = props.get("default_generation_settings")
            if isinstance(dgs, dict):
                cand = dgs.get("n_ctx")
            if cand is None:
                cand = props.get("n_ctx")
        if cand is not None and int(cand) > 0:
            n_ctx = int(cand)
            source = "props"
    except Exception:
        n_ctx = None
    if n_ctx is None:
        n_ctx = _env_ctx()
        source = "LLAMA_CTX" if (os.environ.get("LLAMA_CTX") or "").strip() else "default"
    _CTX_CACHE["n_ctx"] = n_ctx
    _CTX_CACHE["ts"] = now
    _CTX_CACHE["source"] = source
    return n_ctx


def context_size_source():
    llama_context_size()
    return _CTX_CACHE.get("source") or ""


def history_text(h):
    """Plain text of a history entry. Drops any image parts from old turns."""
    if not isinstance(h, dict):
        return ""
    val = h.get("text")
    if val is None:
        val = h.get("content")
    if isinstance(val, str):
        return val
    if isinstance(val, list):
        parts = []
        for p in val:
            if isinstance(p, dict) and p.get("type") == "text" and p.get("text"):
                parts.append(str(p.get("text")))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return ""


def history_messages(history):
    out = []
    for h in history or []:
        if not isinstance(h, dict) or h.get("role") not in ("user", "assistant"):
            continue
        txt = history_text(h).strip()
        if not txt:
            continue
        out.append({"role": h["role"], "content": txt})
    return out


def pack_history(history, budget_tokens):
    """Most recent history turns that fit in budget_tokens, chronological order."""
    items = history_messages(history)
    chosen = []
    used = 0
    for msg in reversed(items):
        cost = estimate_tokens(msg["content"])
        if used + cost > budget_tokens:
            if not chosen and budget_tokens > 24:
                keep = (budget_tokens - 6) * 3
                if keep > 0:
                    chosen.append({"role": msg["role"], "content": msg["content"][-keep:]})
            break
        chosen.append(msg)
        used += cost
    chosen.reverse()
    # Start on a user turn when possible so roles alternate naturally.
    if len(chosen) > 1 and chosen[0]["role"] == "assistant":
        chosen = chosen[1:]
    return chosen


def history_token_budget(n_ctx, fixed_texts, max_tokens, has_image):
    reserved = 0
    for t in fixed_texts:
        reserved += estimate_tokens(t)
    reserved += int(max_tokens or 0)
    reserved += CONTEXT_SAFETY_TOKENS
    if has_image:
        reserved += IMAGE_TOKEN_RESERVE
    return max(0, int(n_ctx) - reserved)


def is_context_overflow(err):
    low = str(err or "").lower()
    if "context" in low and ("exceed" in low or "too long" in low or "larger" in low or "size" in low):
        return True
    return "exceed_context" in low or "n_ctx" in low


def _drop_oldest_half(msgs):
    if not msgs:
        return []
    keep = len(msgs) // 2
    out = msgs[len(msgs) - keep:] if keep else []
    if len(out) > 1 and out[0]["role"] == "assistant":
        out = out[1:]
    return out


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

    user_msg = {"role": "user", "content": user_content}
    use_grammar = None
    if index_id == "vision_overlay" and os.environ.get("AGENT_DRAW_GRAMMAR", "1") != "0":
        use_grammar = DRAWING_GBNF

    max_tokens = 220
    fixed = [system]
    for m in messages[1:]:
        fixed.append(m.get("content") if isinstance(m.get("content"), str) else "")
    fixed.append(user_text_for_budget(user_content, text))
    n_ctx = llama_context_size()
    budget = history_token_budget(n_ctx, fixed, max_tokens, bool(data_uri))
    hist_msgs = pack_history(history, budget)

    raw_reply = None
    overflow_retries = 0
    while True:
        attempt = [messages[0]] + messages[1:] + hist_msgs + [user_msg]
        try:
            raw_reply = llama_chat(attempt, lora=request, max_tokens=max_tokens, temperature=0.4, grammar=use_grammar)
            break
        except RuntimeError as e:
            if hist_msgs and overflow_retries < 4 and is_context_overflow(e):
                hist_msgs = _drop_oldest_half(hist_msgs)
                overflow_retries += 1
                continue
            raise
    reply, overlays, cleared = parse_overlays_ex(raw_reply)
    swap = dict(swap or {})
    swap["raw_reply"] = raw_reply
    swap["clear_overlay"] = cleared
    swap["context_messages"] = len(hist_msgs) + 1
    swap["history_messages_used"] = len(hist_msgs)
    swap["context_size"] = n_ctx
    swap["context_overflow_retries"] = overflow_retries
    return reply, swap, overlays


def user_text_for_budget(user_content, text):
    if isinstance(user_content, list):
        parts = []
        for p in user_content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
        return "\n".join(parts)
    if isinstance(user_content, str):
        return user_content
    return text or ""


def ask_grok(text, detections=None, use_vision=False, history=None, image_jpeg=None, model=None):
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
    grok_hist = pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)
    messages.extend(grok_hist)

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
        if not model:
            model = resolve_call_model("grok", with_image=True)
    else:
        content = text
        if use_vision:
            content += "\n[" + _detections_text(detections) + "]"
        if not model:
            model = resolve_call_model("grok", with_image=False)

    messages.append({"role": "user", "content": content})
    data = {"model": model, "messages": messages, "temperature": 0.3}
    result = _post_json(XAI_URL, data, headers={"Authorization": "Bearer " + key}, timeout=240)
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


def ask_claude(text, detections=None, use_vision=False, history=None, image_jpeg=None, model=None):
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
    claude_hist = pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)
    for h in claude_hist:
        role = h["role"]
        content_str = h["content"]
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

    # No "temperature": Claude 4.7 and later return 400 for a non-default value.
    data = {
        "model": model or resolve_call_model("claude"),
        "max_tokens": 512,
        "system": system,
        "messages": messages,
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
                history=None, image_jpeg=None, vlm_mode=None, ask_claude_flag=False,
                grok_model=None, claude_model=None, model=None):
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

        manual = bool(index_override) and decision.get("method") == "manual"
        if not manual:
            decision = apply_auto_index(clean, decision)
        else:
            decision = dict(decision)
            decision["auto_created_index"] = False
            decision["auto_created_id"] = None
            decision["auto_created_description"] = None

        index_id = decision["index"]
        use_vision = bool(decision.get("use_vision"))
        weight_index.set_active_quiet(index_id)

        if explicit_claude:
            claude_vision = use_vision or bool(image_jpeg) or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            claude_used = None
            try:
                claude_used = resolve_call_model("claude", grok_model=grok_model, claude_model=claude_model, model=model)
                reply, overlays = ask_claude(clean, detections, claude_vision, history, image_jpeg=image_jpeg,
                                             model=claude_used)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
                source = "claude"
                error = None
            except Exception as e:
                reply = "Claude request failed: %s" % e
                overlays = []
                source = "claude"
                error = str(e)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
            if claude_used:
                weight_index.log_example(index_id, {
                    "type": "claude",
                    "model": claude_used,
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
                "model": claude_used,
                "index": index_id,
                "use_vision": claude_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "context_messages": cloud_ctx,
                "history_messages_used": max(0, cloud_ctx - 1),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
                "error": error,
            }

        if explicit_grok:
            grok_vision = use_vision or _has_word(clean, VISION_WORDS) or _has_word(clean, OVERLAY_WORDS)
            grok_used = None
            try:
                grok_img = bool(grok_vision and image_jpeg)
                grok_used = resolve_call_model("grok", grok_model=grok_model, claude_model=claude_model, model=model,
                                               with_image=grok_img)
                reply, overlays = ask_grok(clean, detections, grok_vision, history, image_jpeg=image_jpeg,
                                           model=grok_used)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
                source = "grok"
                error = None
            except Exception as e:
                reply = "Grok request failed: %s" % e
                overlays = []
                source = "grok"
                error = str(e)
                cloud_ctx = len(pack_history(history, CLOUD_HISTORY_TOKEN_BUDGET)) + 1
            if grok_used:
                weight_index.log_example(index_id, {
                    "type": "grok",
                    "model": grok_used,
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
                "model": grok_used,
                "index": index_id,
                "use_vision": grok_vision,
                "vlm_mode": is_vlm,
                "route_method": decision.get("method"),
                "context_messages": cloud_ctx,
                "history_messages_used": max(0, cloud_ctx - 1),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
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
            "context_messages": swap.get("context_messages", 1),
            "history_messages_used": swap.get("history_messages_used", 0),
            "context_size": swap.get("context_size"),
            "context_overflow_retries": swap.get("context_overflow_retries", 0),
                "auto_created_index": bool(decision.get("auto_created_index")),
                "auto_created_id": decision.get("auto_created_id"),
                "auto_created_description": decision.get("auto_created_description"),
            "weights": swap.get("detail"),
            "lora_applied": swap.get("lora_applied", False),
            "clear_overlay": bool(swap.get("clear_overlay", False)),
            "raw_reply": swap.get("raw_reply", ""),
            "error": error,
        }


# ---------------------------------------------------------------- supervised fixes
# Grok / Claude are called here ONLY from an explicit fix button click
# (POST /api/fix). Rating a reply "Bad" never calls them.


def _get_xai_key():
    if os.path.exists(XAI_KEY_PATH):
        with open(XAI_KEY_PATH) as f:
            key = f.read().strip()
        if key:
            return key
    raise RuntimeError(
        "No Grok (xAI) API key found. Save it on the Jetson with: "
        "mkdir -p ~/.config/agent && echo 'xai-...' > ~/.config/agent/xai_key && chmod 600 ~/.config/agent/xai_key"
    )


def provider_key_available(provider):
    try:
        if provider == "grok":
            _get_xai_key()
        elif provider == "claude":
            _get_anthropic_key()
        else:
            return False
        return True
    except Exception:
        return False


LAST_FINISH = threading.local()


def call_provider(provider, system, user_text, image_jpeg=None, max_tokens=900, model=None, json_mode=False):
    """Single explicit call to Grok or Claude. Returns the raw text reply.

    Grok reasoning models spend part of their budget thinking, so Grok is not
    capped with max_tokens (same as ask_grok). json_mode asks Grok for a JSON object.
    """
    LAST_FINISH.reason = None
    provider = (provider or "").strip().lower()
    if provider == "grok":
        key = _get_xai_key()
        if image_jpeg:
            content = [
                {"type": "image_url", "image_url": {"url": _image_data_uri(image_jpeg)}},
                {"type": "text", "text": user_text},
            ]
            if not model:
                model = resolve_call_model("grok", with_image=True)
        else:
            content = user_text
            if not model:
                model = resolve_call_model("grok", with_image=False)
        data = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": content},
            ],
            "temperature": 0.2,
        }
        if json_mode:
            data["response_format"] = {"type": "json_object"}
        result = _post_json(XAI_URL, data, headers={"Authorization": "Bearer " + key}, timeout=120)
        try:
            choice = result["choices"][0]
            LAST_FINISH.reason = choice.get("finish_reason")
            content = (choice["message"].get("content") or "").strip()
        except (KeyError, IndexError, TypeError, AttributeError):
            raise RuntimeError("unexpected Grok reply: %s" % str(result)[:200])
        if not content:
            raise RuntimeError("Grok returned empty content (finish_reason=%s)" % LAST_FINISH.reason)
        return content

    if provider == "claude":
        key = _get_anthropic_key()
        if image_jpeg:
            content = [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": base64.b64encode(image_jpeg).decode("ascii"),
                    },
                },
                {"type": "text", "text": user_text},
            ]
        else:
            content = user_text
        # No "temperature": Claude 4.7 and later return 400 for a non-default value.
        data = {
            "model": model or resolve_call_model("claude"),
            "max_tokens": max_tokens,
            "system": system,
            "messages": [{"role": "user", "content": content}],
        }
        headers = {
            "x-api-key": key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        result = _post_json(ANTHROPIC_URL, data, headers=headers, timeout=240)
        parts = []
        for b in result.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text"):
                parts.append(b["text"])
        raw = "\n".join(parts).strip()
        if not raw:
            raise RuntimeError("unexpected Claude reply: %s" % str(result)[:200])
        return raw

    raise RuntimeError("provider must be grok or claude")


def _extract_json_object(text):
    """Find the first JSON object in a model reply (tolerates code fences / prose)."""
    if not text:
        return None
    decoder = json.JSONDecoder()
    cleaned = re.sub(r",\s*([}\]])", r"\1", text)
    pos = cleaned.find("{")
    while pos >= 0:
        try:
            obj, _end = decoder.raw_decode(cleaned, pos)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
        pos = cleaned.find("{", pos + 1)
    return None


def _index_is_visual(entry, prompt):
    tools = entry.get("tools") or []
    iid = entry.get("id") or ""
    return ("camera" in tools) or iid.startswith("vision") or bool(entry.get("overlay_hint")) \
        or _has_word(prompt, VISION_WORDS) or _has_word(prompt, OVERLAY_WORDS)


def _provider_label(provider):
    return "Grok" if provider == "grok" else "Claude"


def _resolve_index(index_id):
    entry = weight_index.get_index(index_id) if index_id else None
    if entry is None:
        entry = weight_index.get_active() or {}
    return entry, (entry.get("id") or "general")


def _call_fix_provider(provider, system, user_text, image_jpeg, max_tokens, model, json_mode=False):
    try:
        return call_provider(provider, system, user_text, image_jpeg=image_jpeg, max_tokens=max_tokens,
                             model=model, json_mode=json_mode)
    except TypeError:
        # Test doubles may not accept json_mode.
        return call_provider(provider, system, user_text, image_jpeg=image_jpeg, max_tokens=max_tokens,
                             model=model)


def fix_output(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None):
    """Ask Grok/Claude for the corrected answer to a reply rated Bad.

    Logs a teacher correction with bad_reply + corrected_reply, then starts a
    background incremental LoRA training job when enough new examples have
    accumulated since the index's last LoRA train.
    """
    provider = (provider or "").strip().lower()
    entry, index_id = _resolve_index(index_id)
    visual = _index_is_visual(entry, prompt)
    system = (
        "You are a teacher correcting a small local model running on a Jetson TX1 robot. "
        "The local model's answer was rated bad by the user. Write the corrected answer "
        "the local model should have given: accurate, brief (one to three sentences), and "
        "directly answering the user. Reply with only the corrected answer."
    )
    if visual and image_jpeg:
        system = system + "\n" + OVERLAY_INSTRUCTIONS
    lines = [
        "Task index: %s" % index_id,
        "Index description: %s" % (entry.get("description") or ""),
        "Index system prompt: %s" % (entry.get("system_prompt") or ""),
    ]
    if entry.get("overlay_hint"):
        lines.append("Overlay hint: %s" % entry.get("overlay_hint"))
    lines.append("")
    lines.append("User prompt: %s" % prompt)
    if detections is not None and visual:
        lines.append(_detections_text(detections))
    lines.append("")
    lines.append("Bad local reply: %s" % (bad_reply or "(empty)"))
    if image_jpeg:
        lines.append("")
        lines.append("The attached image is the live camera snapshot at the time of the request.")
    try:
        used_model = model or resolve_call_model(provider, with_image=bool(image_jpeg))
        raw = _call_fix_provider(provider, system, "\n".join(lines), image_jpeg, 700, used_model)
    except Exception as e:
        return {"ok": False, "mode": "output", "provider": provider, "index": index_id,
                "error": "%s fix failed: %s" % (_provider_label(provider), e)}
    corrected, overlays = parse_overlays(raw)
    if not corrected:
        return {"ok": False, "mode": "output", "provider": provider, "index": index_id,
                "error": "%s returned an empty correction." % _provider_label(provider)}
    source = "%s_fix_output" % provider
    path = weight_index.record_example(index_id, {
        "type": "teacher_correction",
        "source": source,
        "provider": provider,
        "model": used_model,
        "prompt": prompt,
        "response": bad_reply,
        "bad_reply": bad_reply,
        "corrected_reply": corrected,
        "correction": corrected,
        "overlays": overlays,
        "had_image": bool(image_jpeg),
    })
    job = None
    auto_err = None
    try:
        job = lora_trainer.maybe_auto_train(index_id)
    except Exception as e:
        auto_err = str(e)
    out = {
        "ok": True,
        "mode": "output",
        "provider": provider,
        "source": source,
        "model": used_model,
        "index": index_id,
        "reply": corrected,
        "overlays": overlays,
        "saved": True,
        "path": path,
        "usable_examples": lora_trainer.usable_example_count(index_id),
        "auto_train_every": lora_trainer.auto_train_every(),
    }
    if job:
        out["train_job"] = job["job_id"]
        out["training"] = "Background LoRA training started on the TX1 for index %s." % index_id
    elif auto_err:
        out["training"] = "Could not start background training: %s" % auto_err
    return out


def _parse_training_batch(patch):
    raw = patch.get("training_examples") or patch.get("examples") or []
    if isinstance(raw, dict):
        raw = [raw]
    pairs = []
    if not isinstance(raw, list):
        return pairs
    for item in raw:
        if not isinstance(item, dict):
            continue
        p = item.get("prompt") or item.get("input") or item.get("user")
        a = item.get("ideal_reply") or item.get("reply") or item.get("output") or item.get("assistant")
        if isinstance(p, str) and isinstance(a, str) and p.strip() and a.strip():
            pairs.append({"prompt": p.strip()[:1000], "reply": a.strip()[:1500]})
    return pairs


def fix_model(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None,
             job=None, rerun=True):
    """Ask Grok/Claude for a corrective training batch, then really train the index LoRA.

    The trainer starts from the index's current LoRA weights when they exist.
    After training, the new adapter is loaded and the failed prompt is re-run
    on the updated local weights.
    """
    provider = (provider or "").strip().lower()
    entry, index_id = _resolve_index(index_id)
    label = _provider_label(provider)
    if job:
        lora_trainer.update_job(job, state="running", message="Generating training batch with %s..." % label)
    if not lora_trainer.trainer_binary():
        err = ("LoRA trainer is not installed, so weights cannot be updated. "
               "Run: bash jetson-native/setup_lora_trainer.sh")
        if job:
            lora_trainer.update_job(job, state="error", error=err, message=err)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id, "error": err}
    config = {
        "id": index_id,
        "description": entry.get("description") or "",
        "system_prompt": entry.get("system_prompt") or "",
        "keywords": list(entry.get("keywords") or []),
        "overlay_hint": entry.get("overlay_hint") or "",
        "has_lora": bool(lora_trainer.current_lora(index_id)),
    }
    system = (
        "You are training a small local vision-language model (SmolVLM-500M) that runs on a Jetson TX1 robot. "
        "The user rated its answer bad. Your job is to produce training data that will be used to update this "
        "task index's LoRA weights on the device. Reply with ONLY a JSON object:\n"
        '{"diagnosis": "1-2 sentences on why the small model failed", '
        '"training_examples": [{"prompt": "user request", "ideal_reply": "the answer the local model should give"}], '
        '"lora": {"rank": 8, "alpha": 8, "lr": 0.0003, "steps": 12}}\n'
        "Give 6 to 10 diverse training examples anchored on the failed prompt: include the failed prompt itself "
        "with the ideal reply, close paraphrases, and nearby requests of the same kind. Keep ideal replies short, "
        "in the style the index system prompt asks for. If the index uses OVERLAY lines, keep that format in the "
        "ideal replies. Do not change the system prompt; the weights are what get updated."
    )
    lines = [
        "Current index config:",
        json.dumps(config, indent=2),
        "",
        "User prompt: %s" % prompt,
    ]
    if detections is not None and _index_is_visual(entry, prompt):
        lines.append(_detections_text(detections))
    lines.append("Bad local reply: %s" % (bad_reply or "(empty)"))
    if image_jpeg:
        lines.append("The attached image is the live camera snapshot at the time of the request.")
        lines.append("The trainer learns from text, so describe the relevant visible scene inside the example prompts when it matters.")
    try:
        used_model = model or resolve_call_model(provider, with_image=bool(image_jpeg))
        raw = _call_fix_provider(provider, system, "\n".join(lines), image_jpeg, 4096, used_model, json_mode=True)
    except Exception as e:
        err = "%s fix failed: %s" % (label, e)
        if job:
            lora_trainer.update_job(job, state="error", error=err, message=err)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id, "error": err}
    patch = _extract_json_object(raw)
    if patch is None:
        finish_reason = getattr(LAST_FINISH, "reason", None)
        err = "%s did not return a JSON training batch. Nothing was changed." % label
        if finish_reason:
            err += " finish_reason=%s." % finish_reason
        if job:
            lora_trainer.update_job(job, state="error", error=err, message=err)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": err, "raw": (raw or "")[:300]}
    pairs = _parse_training_batch(patch)
    diagnosis = str(patch.get("diagnosis") or "").strip()
    if not pairs:
        err = "%s returned no usable training examples. Weights were not changed." % label
        if job:
            lora_trainer.update_job(job, state="error", error=err, message=err)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": err, "raw": (raw or "")[:300]}

    source = "%s_fix_model_batch" % provider
    for p in pairs:
        weight_index.record_example(index_id, {
            "type": "fix_model_example",
            "source": source,
            "provider": provider,
            "model": used_model,
            "prompt": p["prompt"],
            "ideal_reply": p["reply"],
            "failed_prompt": prompt,
            "bad_reply": bad_reply,
        })
    weight_index.record_example(index_id, {
        "type": "model_fix",
        "source": "%s_fix_model" % provider,
        "provider": provider,
        "model": used_model,
        "prompt": prompt,
        "bad_reply": bad_reply,
        "diagnosis": diagnosis,
        "batch_size": len(pairs),
        "had_image": bool(image_jpeg),
    })

    train_pairs = lora_trainer.training_pairs(index_id)
    have = set((p["prompt"], p["reply"]) for p in train_pairs)
    for p in pairs:
        if (p["prompt"], p["reply"]) not in have:
            train_pairs.append(p)
    hp = patch.get("lora") if isinstance(patch.get("lora"), dict) else patch.get("hyperparameters")
    train = lora_trainer.run_training(index_id, pairs=train_pairs, hparams=hp, job=job,
                                      reason="%s fix model" % label)
    if not train.get("ok"):
        err = train.get("error") or "training failed"
        if job:
            lora_trainer.update_job(job, state="error", error=err, message="Training failed: %s" % err)
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": err, "diagnosis": diagnosis, "batch_size": len(pairs)}

    new_reply = None
    new_overlays = []
    rerun_error = None
    if rerun:
        if job:
            lora_trainer.update_job(job, message="Re-running the original prompt on the updated local weights...")
        try:
            weight_index.apply_index_weights(index_id)
            new_reply, _swap, new_overlays = execute(
                prompt, index_id, bool(image_jpeg) or _index_is_visual(entry, prompt),
                detections=detections, image_jpeg=image_jpeg)
        except Exception as e:
            rerun_error = str(e)

    summary = ["Model fix by %s for index '%s': LoRA weights trained on the TX1." % (label, index_id)]
    if diagnosis:
        summary.append("Diagnosis: " + diagnosis)
    summary.append("Training batch: %d examples from %s, %s samples trained." % (
        len(pairs), label, train.get("samples")))
    summary.append("Started from: %s" % train.get("started_from"))
    summary.append("LoRA: rank %s, alpha %s, lr %s, %s steps. Loss %s -> %s." % (
        train.get("rank"), train.get("alpha"), train.get("lr"), train.get("steps"),
        lora_trainer._fmt(train.get("loss_start")), lora_trainer._fmt(train.get("loss_end"))))
    summary.append("Adapter: %s" % train.get("lora_path"))
    if train.get("backup"):
        summary.append("Previous adapter backed up to %s" % train.get("backup"))
    if train.get("warning"):
        summary.append("Note: %s" % train.get("warning"))
    if new_reply is not None:
        summary.append("New reply from the updated local weights: " + new_reply)
    elif rerun_error:
        summary.append("Could not re-run the prompt: " + rerun_error)
    result = {
        "ok": True,
        "mode": "model",
        "provider": provider,
        "source": source,
        "model": used_model,
        "index": index_id,
        "diagnosis": diagnosis,
        "batch_size": len(pairs),
        "training": train,
        "reply": new_reply,
        "overlays": new_overlays,
        "summary": "\n".join(summary),
        "weights_updated": True,
        "saved": True,
    }
    if job:
        lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), result=result,
                               message="Done. New reply from the updated weights is ready.")
    return result


def start_fix_model_job(provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None, model=None):
    """Queue a manual Fix model job on the high-priority queue. Never rejects it.

    If a background web_learn job is running it is paused (and resumed later);
    a running auto_incremental job is canceled. If another fix_model is running,
    this one waits its turn in FIFO order.
    """
    entry, index_id = _resolve_index(index_id)
    if lora_trainer.shutdown_requested():
        return {"ok": False, "mode": "model", "provider": provider, "index": index_id,
                "error": "agent is shutting down"}

    def worker(job):
        try:
            res = fix_model(provider, prompt, bad_reply, index_id, image_jpeg, detections, model=model, job=job)
            if not res.get("ok"):
                lora_trainer.update_job(job, state="error", error=res.get("error"),
                                       message=res.get("error") or "Fix model failed", result=res,
                                       finished=lora_trainer._now())
        except Exception as e:
            lora_trainer.update_job(job, state="error", error=str(e), message="Fix model failed: %s" % e,
                                   finished=lora_trainer._now())

    before, _ = lora_trainer.scheduler_snapshot()
    job, queued, pos = lora_trainer.submit_job(index_id, "fix_model", worker)
    job["provider"] = provider
    out = {"ok": True, "async": True, "job_id": job["job_id"], "job": job["job_id"],
           "mode": "model", "provider": provider, "index": index_id,
           "queued": bool(queued), "queue_position": pos,
           "message": "Generating training batch with %s..." % _provider_label(provider)}
    if queued:
        out["message"] = "Queued (#%d) — will run after current training finishes" % max(1, pos)
    if before and before.get("kind") == "web_learn":
        out["paused_jobs"] = [{"job_id": before.get("job_id"), "kind": "web_learn", "index": before.get("index")}]
    return out


def supervised_fix(mode, provider, prompt, bad_reply, index_id=None, image_jpeg=None, detections=None,
                  model=None):
    mode = (mode or "").strip().lower()
    provider = (provider or "").strip().lower()
    if provider not in ("grok", "claude"):
        return {"ok": False, "error": "provider must be grok or claude"}
    if model not in (None, ""):
        if not valid_model_id(model):
            return {"ok": False, "mode": mode, "provider": provider,
                    "error": "invalid %s model id" % provider}
        model = model.strip()
    else:
        model = None
    if mode == "output":
        return fix_output(provider, prompt, bad_reply, index_id, image_jpeg, detections, model=model)
    if mode == "model":
        return fix_model(provider, prompt, bad_reply, index_id, image_jpeg, detections, model=model)
    return {"ok": False, "error": "mode must be output or model"}


if __name__ == "__main__":
    msg = " ".join(sys.argv[1:]) or "Hello"
    print(json.dumps(handle_chat(msg), indent=2))
