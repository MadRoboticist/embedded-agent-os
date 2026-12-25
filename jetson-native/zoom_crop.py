#!/usr/bin/env python3
"""Zoom-in crop helpers for local SmolVLM retries (TX1).

100% local: crops a region out of a camera JPEG so the local llama-server
(SmolVLM-500M) can look at it again up close. No network calls at all.

Coordinate conventions:
  - crop_jpeg_region() takes percentages 0..100 (x, y = top-left), like the task spec.
  - The live overlay / draw_box() convention in agent_router is 0..1000
    (0,0 top-left; 1000,1000 bottom-right). parse_box_coords() accepts either and
    always returns percentages 0..100.

Uses OpenCV + numpy when available (the TX1), otherwise Pillow. Python 3.6 compatible.
"""
import io
import json
import re

try:
    import cv2
    import numpy as np
except Exception:  # pragma: no cover - depends on host
    cv2 = None
    np = None

try:
    from PIL import Image
except Exception:  # pragma: no cover
    Image = None

CENTER_BOX = {"x": 25.0, "y": 25.0, "w": 50.0, "h": 50.0}


def backend():
    if cv2 is not None and np is not None:
        return "cv2"
    if Image is not None:
        return "pil"
    return None


def _to_float(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def _clamp(v, lo, hi):
    if v < lo:
        return lo
    if v > hi:
        return hi
    return v


def _decode(jpeg_bytes):
    """Return (backend, image) or (None, None)."""
    if not jpeg_bytes or not isinstance(jpeg_bytes, (bytes, bytearray)):
        return None, None
    data = bytes(jpeg_bytes)
    if cv2 is not None and np is not None:
        try:
            arr = np.frombuffer(data, dtype=np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is not None and getattr(img, "size", 0) > 0:
            return "cv2", img
    if Image is not None:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            return "pil", im.convert("RGB")
        except Exception:
            return None, None
    return None, None


def _encode_cv2(img, quality):
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    return buf.tobytes() if ok else None


def _encode_pil(img, quality):
    out = io.BytesIO()
    img.save(out, format="JPEG", quality=int(quality))
    return out.getvalue()


def crop_jpeg_region(jpeg_bytes, x_pct, y_pct, w_pct, h_pct, pad_pct=8.0, min_px=96,
                     upscale_min=320, quality=88):
    """Crop a percentage region (0..100, x/y top-left) out of a JPEG.

    Clamps to the frame, adds pad_pct percent of context on every side, grows tiny
    boxes to at least min_px pixels, and upscales small crops so the shorter side is
    at least upscale_min pixels. Returns (cropped_jpeg_bytes, box) where box is the
    region actually cropped, in percentages: {"x", "y", "w", "h"}.
    Returns (None, None) if the image cannot be decoded or coordinates are invalid.
    """
    x = _to_float(x_pct)
    y = _to_float(y_pct)
    w = _to_float(w_pct)
    h = _to_float(h_pct)
    if None in (x, y, w, h):
        return None, None
    kind, img = _decode(jpeg_bytes)
    if img is None:
        return None, None
    if kind == "cv2":
        ih, iw = img.shape[:2]
    else:
        iw, ih = img.size
    if iw < 1 or ih < 1:
        return None, None

    # Normalize the requested box: clamp origin, fix negative sizes, clip to frame.
    if w < 0:
        x, w = x + w, -w
    if h < 0:
        y, h = y + h, -h
    x0 = _clamp(x, 0.0, 100.0)
    y0 = _clamp(y, 0.0, 100.0)
    x1 = _clamp(x + w, 0.0, 100.0)
    y1 = _clamp(y + h, 0.0, 100.0)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0

    pad = _to_float(pad_pct) or 0.0
    pad = max(0.0, pad)
    px0 = (x0 / 100.0) * iw
    py0 = (y0 / 100.0) * ih
    px1 = (x1 / 100.0) * iw
    py1 = (y1 / 100.0) * ih
    # Padding: pad_pct percent of the box size on each side, at least pad_pct/2
    # percent of the frame so very thin boxes still get some context.
    padx = max((px1 - px0) * pad / 100.0, iw * pad / 200.0)
    pady = max((py1 - py0) * pad / 100.0, ih * pad / 200.0)
    px0 -= padx
    px1 += padx
    py0 -= pady
    py1 += pady

    def grow(a0, a1, need, limit):
        need = min(float(need), float(limit))
        size = a1 - a0
        if size < need:
            extra = need - size
            a0 -= extra / 2.0
            a1 += extra / 2.0
        if a0 < 0:
            a1 -= a0
            a0 = 0.0
        if a1 > limit:
            a0 -= (a1 - limit)
            a1 = float(limit)
        a0 = max(0.0, a0)
        return a0, a1

    try:
        min_px = int(min_px)
    except (TypeError, ValueError):
        min_px = 96
    px0, px1 = grow(px0, px1, max(1, min_px), iw)
    py0, py1 = grow(py0, py1, max(1, min_px), ih)

    ix0 = int(max(0, min(iw - 1, round(px0))))
    iy0 = int(max(0, min(ih - 1, round(py0))))
    ix1 = int(max(ix0 + 1, min(iw, round(px1))))
    iy1 = int(max(iy0 + 1, min(ih, round(py1))))

    box = {
        "x": round(ix0 * 100.0 / iw, 1),
        "y": round(iy0 * 100.0 / ih, 1),
        "w": round((ix1 - ix0) * 100.0 / iw, 1),
        "h": round((iy1 - iy0) * 100.0 / ih, 1),
    }

    cw = ix1 - ix0
    ch = iy1 - iy0
    try:
        upscale_min = int(upscale_min)
    except (TypeError, ValueError):
        upscale_min = 320
    scale = 1.0
    short = min(cw, ch)
    if upscale_min > 0 and short < upscale_min:
        scale = float(upscale_min) / float(short)
    # Keep upscaled crops reasonable for the VLM.
    if max(cw, ch) * scale > 1024:
        scale = 1024.0 / float(max(cw, ch))
    nw = max(1, int(round(cw * scale)))
    nh = max(1, int(round(ch * scale)))

    try:
        if kind == "cv2":
            crop = img[iy0:iy1, ix0:ix1]
            if scale > 1.0:
                crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_CUBIC)
            elif scale < 1.0:
                crop = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)
            out = _encode_cv2(crop, quality)
        else:
            crop = img.crop((ix0, iy0, ix1, iy1))
            if (nw, nh) != (cw, ch):
                resample = getattr(Image, "BICUBIC", 3)
                if hasattr(Image, "Resampling"):
                    resample = Image.Resampling.BICUBIC
                crop = crop.resize((nw, nh), resample)
            out = _encode_pil(crop, quality)
    except Exception:
        return None, None
    if not out:
        return None, None
    return out, box


def image_size(jpeg_bytes):
    kind, img = _decode(jpeg_bytes)
    if img is None:
        return None
    if kind == "cv2":
        ih, iw = img.shape[:2]
    else:
        iw, ih = img.size
    return iw, ih


_NUM = r"[-+]?(?:\d+\.\d*|\.\d+|\d+)"
_CALL_RE = re.compile(r"\b(zoom_inspect|draw_box|zoom_box|box)\s*\(([^)\n]*)\)", re.I)
_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
_FOUR_RE = re.compile(
    r"(?:x\s*[:=]\s*)?(" + _NUM + r")\s*[,;\s]\s*(?:y\s*[:=]\s*)?(" + _NUM +
    r")\s*[,;\s]\s*(?:w(?:idth)?\s*[:=]\s*)?(" + _NUM + r")\s*[,;\s]\s*(?:h(?:eight)?\s*[:=]\s*)?(" + _NUM + r")",
    re.I,
)


def _scale_to_pct(vals):
    """Map raw model numbers to percentages 0..100.

    - all values within 0..1 with a fraction -> fractions, *100
    - any value > 100 -> the draw_box 0..1000 overlay scale, /10
    - otherwise already percentages 0..100
    """
    nums = [float(v) for v in vals]
    if all(0.0 <= n <= 1.0 for n in nums) and any(0.0 < n < 1.0 for n in nums):
        return [n * 100.0 for n in nums], "fraction"
    if any(n > 100.0 for n in nums):
        return [n / 10.0 for n in nums], "0-1000"
    return nums, "percent"


def _box_from_vals(vals, source):
    pct, scale = _scale_to_pct(vals)
    x, y, w, h = pct
    if w < 0:
        x, w = x + w, -w
    if h < 0:
        y, h = y + h, -h
    x0 = _clamp(x, 0.0, 100.0)
    y0 = _clamp(y, 0.0, 100.0)
    x1 = _clamp(x + w, 0.0, 100.0)
    y1 = _clamp(y + h, 0.0, 100.0)
    w2 = x1 - x0
    h2 = y1 - y0
    if w2 < 1.0 or h2 < 1.0:
        return None
    return {"x": round(x0, 1), "y": round(y0, 1), "w": round(w2, 1), "h": round(h2, 1),
            "scale": scale, "source": source, "fallback": False}


def _fallback():
    b = dict(CENTER_BOX)
    b.update({"scale": "fallback", "source": "center", "fallback": True})
    return b


def parse_box_coords(text, fallback=True):
    """Parse a bounding box from model text.

    Accepts draw_box(x, y, w, h[, label]), zoom_inspect(...), JSON objects or
    arrays, and plain "x, y, w, h". Returns a dict with percentage x, y, w, h
    (clamped to the frame). If nothing usable is found, returns the center crop
    (25, 25, 50, 50) with fallback=True, or None when fallback=False.
    """
    s = text if isinstance(text, str) else ""
    if s.strip():
        for m in _CALL_RE.finditer(s):
            args = [a for a in re.split(r"[,\s]+", m.group(2).strip()) if a]
            nums = []
            for a in args:
                if "=" in a:
                    a = a.split("=", 1)[1]
                f = _to_float(a.strip().strip("\"'"))
                if f is None:
                    break
                nums.append(f)
                if len(nums) == 4:
                    break
            if len(nums) == 4:
                b = _box_from_vals(nums, m.group(1).lower())
                if b:
                    return b
        for m in _JSON_RE.finditer(s):
            try:
                obj = json.loads(m.group(0))
            except ValueError:
                continue
            if isinstance(obj, dict):
                keys = {str(k).lower(): v for k, v in obj.items()}
                xv = keys.get("x", keys.get("left", keys.get("x1")))
                yv = keys.get("y", keys.get("top", keys.get("y1")))
                wv = keys.get("w", keys.get("width"))
                hv = keys.get("h", keys.get("height"))
                if wv is None and keys.get("x2") is not None and xv is not None:
                    fx2, fx = _to_float(keys.get("x2")), _to_float(xv)
                    wv = fx2 - fx if None not in (fx2, fx) else None
                if hv is None and keys.get("y2") is not None and yv is not None:
                    fy2, fy = _to_float(keys.get("y2")), _to_float(yv)
                    hv = fy2 - fy if None not in (fy2, fy) else None
                vals = [_to_float(v) for v in (xv, yv, wv, hv)]
                if None not in vals:
                    b = _box_from_vals(vals, "json")
                    if b:
                        return b
        m = re.search(r"\[\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*,\s*(" + _NUM + r")\s*\]", s)
        if m:
            b = _box_from_vals([float(m.group(i)) for i in (1, 2, 3, 4)], "json")
            if b:
                return b
        m = _FOUR_RE.search(s)
        if m:
            b = _box_from_vals([float(m.group(i)) for i in (1, 2, 3, 4)], "plain")
            if b:
                return b
    return _fallback() if fallback else None


def box_pct_to_overlay(box, label="zoom", color="#facc15"):
    """Percentage box -> dashed overlay item in the 0..1000 draw_box convention."""
    return {
        "type": "box",
        "x": round(float(box["x"]) * 10.0, 1),
        "y": round(float(box["y"]) * 10.0, 1),
        "w": round(float(box["w"]) * 10.0, 1),
        "h": round(float(box["h"]) * 10.0, 1),
        "label": label,
        "color": color,
        "dashed": True,
    }
