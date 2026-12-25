#!/usr/bin/env python3
"""Bounded, SSD-backed active-learning review queue for uncertain camera crops (TX1).

When the local SmolVLM is still unsure about an object after zooming in, the
zoomed crop is saved here so David can describe it later. Everything in this
module is 100% local: no network and no cloud API calls.

Storage (default ~/ssd-weights/review_queue/, override with AGENT_REVIEW_QUEUE_DIR):
  queue.json   lightweight metadata + compact fingerprints (atomic writes)
  <id>.jpg     one compressed JPEG per queued item (never kept in RAM)

Caps (memory- and storage-aware):
  AGENT_REVIEW_QUEUE_MAX           max items (default 20)
  AGENT_REVIEW_QUEUE_MAX_MB        max total JPEG bytes (default 10 MB)
  AGENT_REVIEW_QUEUE_MIN_FREE_MB   refuse new items below this free space (default 100 MB)

When full, the least-unique item (smallest nearest-neighbor distance) is evicted,
older item first on ties, so the queue stays diverse.

Python 3.6 compatible. Uses OpenCV + numpy when available, otherwise Pillow.
"""
import io
import json
import os
import re
import threading
import time
import uuid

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

DUP_THRESHOLD = 0.10
DHASH_WEIGHT = 0.6
HIST_WEIGHT = 0.4
HIST_BINS = 4  # per channel -> 4x4x4 = 64 bins
ILLEGIBLE_MAX = 50
ILLEGIBLE_WINDOW_S = 24 * 3600
SAVE_MAX_SIDE = 512
SAVE_QUALITY = 82
_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")

LOCK = threading.RLock()


def _env_num(name, default, cast=float):
    try:
        return cast(os.environ.get(name, default))
    except (TypeError, ValueError):
        return cast(default)


def queue_dir():
    env = os.environ.get("AGENT_REVIEW_QUEUE_DIR")
    if env:
        return os.path.expanduser(env)
    root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", "~/ssd-weights"))
    return os.path.join(root, "review_queue")


def max_items():
    return max(1, _env_num("AGENT_REVIEW_QUEUE_MAX", 20, int))


def max_bytes():
    return int(max(0.01, _env_num("AGENT_REVIEW_QUEUE_MAX_MB", 10.0)) * 1024 * 1024)


def min_free_bytes():
    return int(max(0.0, _env_num("AGENT_REVIEW_QUEUE_MIN_FREE_MB", 100.0)) * 1024 * 1024)


def _meta_path():
    return os.path.join(queue_dir(), "queue.json")


def image_path(item_id):
    if not isinstance(item_id, str) or not _ID_RE.match(item_id):
        return None
    return os.path.join(queue_dir(), item_id + ".jpg")


def _ensure_dir():
    d = queue_dir()
    if not os.path.isdir(d):
        os.makedirs(d)
    return d


def free_bytes(path=None):
    """Free bytes on the filesystem holding the queue dir (None if unknown)."""
    p = path or queue_dir()
    while p and not os.path.exists(p):
        parent = os.path.dirname(p)
        if parent == p:
            break
        p = parent
    try:
        st = os.statvfs(p)
        return int(st.f_bavail) * int(st.f_frsize)
    except (OSError, AttributeError):
        return None


# ------------------------------------------------------------------ image decode / compress

def backend():
    if cv2 is not None and np is not None:
        return "cv2"
    if Image is not None:
        return "pil"
    return None


def _decode_rgb(data, force_pil=False):
    """Return (kind, image) with image as BGR ndarray (cv2) or RGB PIL image."""
    if not data or not isinstance(data, (bytes, bytearray)):
        return None, None
    data = bytes(data)
    if not force_pil and cv2 is not None and np is not None:
        try:
            img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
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


def compress_crop(jpeg_bytes, max_side=SAVE_MAX_SIDE, quality=SAVE_QUALITY):
    """Re-encode a crop as a small JPEG (long side <= max_side, quality ~82)."""
    kind, img = _decode_rgb(jpeg_bytes)
    if img is None:
        return None
    try:
        if kind == "cv2":
            h, w = img.shape[:2]
            long_side = max(w, h)
            if long_side > max_side:
                s = float(max_side) / float(long_side)
                img = cv2.resize(img, (max(1, int(round(w * s))), max(1, int(round(h * s)))),
                                 interpolation=cv2.INTER_AREA)
            ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
            return buf.tobytes() if ok else None
        w, h = img.size
        long_side = max(w, h)
        if long_side > max_side:
            s = float(max_side) / float(long_side)
            resample = Image.LANCZOS if hasattr(Image, "LANCZOS") else Image.BICUBIC
            img = img.resize((max(1, int(round(w * s))), max(1, int(round(h * s)))), resample)
        out = io.BytesIO()
        img.save(out, format="JPEG", quality=int(quality))
        return out.getvalue()
    except Exception:
        return None


# ------------------------------------------------------------------ fingerprints

def _fingerprint_from(kind, img):
    if kind == "cv2":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (9, 8), interpolation=cv2.INTER_AREA)
        bits = 0
        for y in range(8):
            for x in range(8):
                bits = (bits << 1) | (1 if int(small[y, x]) > int(small[y, x + 1]) else 0)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        if max(w, h) > 128:
            s = 128.0 / float(max(w, h))
            rgb = cv2.resize(rgb, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        px = rgb.reshape(-1, 3).astype("int32")
        q = px // (256 // HIST_BINS)
        idx = (q[:, 0] * HIST_BINS + q[:, 1]) * HIST_BINS + q[:, 2]
        counts = np.bincount(idx, minlength=HIST_BINS ** 3).astype("float64")
        total = float(counts.sum()) or 1.0
        hist = [round(float(c) / total, 5) for c in counts]
    else:
        g = img.convert("L").resize((9, 8), Image.BILINEAR)
        gp = list(g.getdata())
        bits = 0
        for y in range(8):
            for x in range(8):
                bits = (bits << 1) | (1 if gp[y * 9 + x] > gp[y * 9 + x + 1] else 0)
        im = img
        w, h = im.size
        if max(w, h) > 128:
            s = 128.0 / float(max(w, h))
            im = im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BILINEAR)
        counts = [0] * (HIST_BINS ** 3)
        step = 256 // HIST_BINS
        n = 0
        for (r, gg, b) in im.getdata():
            i = ((min(r // step, HIST_BINS - 1) * HIST_BINS + min(gg // step, HIST_BINS - 1)) * HIST_BINS
                 + min(b // step, HIST_BINS - 1))
            counts[i] += 1
            n += 1
        total = float(n) or 1.0
        hist = [round(c / total, 5) for c in counts]
    return {"dhash": "%016x" % bits, "hist": hist}


def compute_fingerprint(jpeg_bytes, force_pil=False):
    """64-bit dHash (hex) + normalized 4x4x4 RGB histogram. None if undecodable."""
    kind, img = _decode_rgb(jpeg_bytes, force_pil=force_pil)
    if img is None:
        return None
    try:
        return _fingerprint_from(kind, img)
    except Exception:
        return None


def _hamming(a, b):
    try:
        x = int(a, 16) ^ int(b, 16)
    except (TypeError, ValueError):
        return 64
    try:
        return bin(x).count("1")
    except Exception:  # pragma: no cover
        return 64


def fingerprint_distance(fp_a, fp_b):
    """Normalized distance in [0, 1]: 0.6 * dHash Hamming + 0.4 * histogram L1/2."""
    if not isinstance(fp_a, dict) or not isinstance(fp_b, dict):
        return 1.0
    ham = _hamming(fp_a.get("dhash"), fp_b.get("dhash")) / 64.0
    ha = fp_a.get("hist") or []
    hb = fp_b.get("hist") or []
    if ha and hb and len(ha) == len(hb):
        l1 = 0.0
        for x, y in zip(ha, hb):
            l1 += abs(float(x) - float(y))
        hd = min(1.0, l1 / 2.0)
    else:
        hd = 1.0
    d = DHASH_WEIGHT * ham + HIST_WEIGHT * hd
    return max(0.0, min(1.0, d))


# ------------------------------------------------------------------ persistence

def _empty():
    return {"version": 1, "items": [], "illegible": []}


def _load():
    try:
        with open(_meta_path()) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError):
        return _empty()
    if not isinstance(data, dict):
        return _empty()
    items = data.get("items") if isinstance(data.get("items"), list) else []
    ill = data.get("illegible") if isinstance(data.get("illegible"), list) else []
    clean = []
    for it in items:
        if isinstance(it, dict) and isinstance(it.get("id"), str) and _ID_RE.match(it["id"]):
            p = image_path(it["id"])
            if p and os.path.isfile(p):
                try:
                    it["bytes"] = os.path.getsize(p)
                except OSError:
                    pass
                clean.append(it)
    return {"version": 1, "items": clean, "illegible": [x for x in ill if isinstance(x, dict)]}


def _save(data):
    _ensure_dir()
    path = _meta_path()
    tmp = path + ".tmp.%d" % threading.current_thread().ident
    with open(tmp, "w") as f:
        json.dump(data, f, indent=1, sort_keys=True)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def _unlink(item_id):
    p = image_path(item_id)
    if p:
        try:
            os.unlink(p)
        except OSError:
            pass


def _write_jpeg(item_id, data):
    _ensure_dir()
    p = image_path(item_id)
    tmp = p + ".tmp"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, p)


def _public(it):
    out = dict(it)
    out.pop("fingerprint", None)
    out["image_url"] = "/api/review-queue/%s/image" % it["id"]
    return out


def _total_bytes(items):
    return sum(int(it.get("bytes") or 0) for it in items)


def _stats(items):
    return {
        "count": len(items),
        "max_items": max_items(),
        "total_bytes": _total_bytes(items),
        "max_bytes": max_bytes(),
    }


def _prune_illegible(ill, now):
    keep = []
    for x in ill or []:
        try:
            ts = float(x.get("ts") or 0)
        except (TypeError, ValueError):
            continue
        if now - ts <= ILLEGIBLE_WINDOW_S and isinstance(x.get("fingerprint"), dict):
            keep.append(x)
    keep.sort(key=lambda x: float(x.get("ts") or 0))
    return keep[-ILLEGIBLE_MAX:]


def uniqueness_scores(fps):
    """Nearest-neighbor distance for each fingerprint (smaller = less unique)."""
    n = len(fps)
    scores = []
    for i in range(n):
        if n <= 1:
            scores.append(1.0)
            continue
        best = None
        for j in range(n):
            if i == j:
                continue
            d = fingerprint_distance(fps[i], fps[j])
            if best is None or d < best:
                best = d
        scores.append(best if best is not None else 1.0)
    return scores


# ------------------------------------------------------------------ public API

def enqueue(jpeg_bytes, local_guess="", crop_box=None, source="idle_camera", reason="uncertain",
            wide_guess="", now=None):
    """Compress, fingerprint and queue a crop. Returns {"queued": bool, ...}."""
    now = time.time() if now is None else now
    small = compress_crop(jpeg_bytes)
    if not small:
        return {"queued": False, "reason": "invalid_image"}
    fp = compute_fingerprint(small)
    if fp is None:
        return {"queued": False, "reason": "invalid_image"}
    new_len = len(small)
    with LOCK:
        data = _load()
        items = data["items"]
        ill = _prune_illegible(data["illegible"], now)
        data["illegible"] = ill
        for it in items:
            if fingerprint_distance(fp, it.get("fingerprint")) < DUP_THRESHOLD:
                return {"queued": False, "reason": "duplicate", "duplicate_of": it["id"]}
        for x in ill:
            if fingerprint_distance(fp, x.get("fingerprint")) < DUP_THRESHOLD:
                return {"queued": False, "reason": "recently_illegible"}
        if new_len > max_bytes():
            return {"queued": False, "reason": "too_large"}
        free = free_bytes()
        if free is not None and free < min_free_bytes():
            return {"queued": False, "reason": "low_disk", "free_bytes": free}

        cap_n = max_items()
        cap_b = max_bytes()
        evicted = []
        while items and (len(items) >= cap_n or _total_bytes(items) + new_len > cap_b):
            fps = [it.get("fingerprint") for it in items] + [fp]
            scores = uniqueness_scores(fps)
            # Least unique existing item; ties -> older (smaller ts, then earlier).
            victim = None
            for i, it in enumerate(items):
                key = (scores[i], float(it.get("ts") or 0), i)
                if victim is None or key < victim[0]:
                    victim = (key, i)
            idx = victim[1]
            gone = items.pop(idx)
            _unlink(gone["id"])
            evicted.append(gone["id"])

        item_id = uuid.uuid4().hex[:16]
        try:
            _write_jpeg(item_id, small)
        except (IOError, OSError) as e:
            _save(data)
            return {"queued": False, "reason": "write_failed", "error": str(e)}
        box = None
        if isinstance(crop_box, dict):
            box = dict((k, crop_box.get(k)) for k in ("x", "y", "w", "h"))
        elif isinstance(crop_box, (list, tuple)) and len(crop_box) == 4:
            box = dict(zip(("x", "y", "w", "h"), list(crop_box)))
        item = {
            "id": item_id,
            "ts": float(now),
            "time": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(now)),
            "source": str(source or "idle_camera"),
            "reason": str(reason or "uncertain"),
            "local_guess": str(local_guess or "")[:300],
            "wide_guess": str(wide_guess or "")[:300],
            "crop_box": box,
            "bytes": new_len,
            "fingerprint": fp,
        }
        items.append(item)
        try:
            _save(data)
        except (IOError, OSError) as e:
            _unlink(item_id)
            return {"queued": False, "reason": "write_failed", "error": str(e)}
        out = {"queued": True, "id": item_id, "item": _public(item), "evicted": evicted}
        out.update(_stats(items))
        return out


def list_items():
    with LOCK:
        data = _load()
        items = sorted(data["items"], key=lambda it: float(it.get("ts") or 0), reverse=True)
        out = {"ok": True, "items": [_public(it) for it in items]}
        out.update(_stats(data["items"]))
        out["illegible_suppressed"] = len(_prune_illegible(data["illegible"], time.time()))
        return out


def count():
    with LOCK:
        return len(_load()["items"])


def status_fields():
    try:
        with LOCK:
            n = len(_load()["items"])
        return {"review_queue_count": n, "review_queue_max": max_items()}
    except Exception:
        return {"review_queue_count": 0, "review_queue_max": max_items()}


def get_item(item_id, include_fingerprint=False):
    with LOCK:
        for it in _load()["items"]:
            if it["id"] == item_id:
                return dict(it) if include_fingerprint else _public(it)
    return None


def get_image_bytes(item_id):
    p = image_path(item_id)
    if not p or get_item(item_id) is None:
        return None
    try:
        with open(p, "rb") as f:
            return f.read()
    except (IOError, OSError):
        return None


def delete_item(item_id):
    with LOCK:
        data = _load()
        before = len(data["items"])
        data["items"] = [it for it in data["items"] if it["id"] != item_id]
        if len(data["items"]) == before:
            return False
        _unlink(item_id)
        _save(data)
        return True


def clear_all():
    with LOCK:
        data = _load()
        n = len(data["items"])
        for it in data["items"]:
            _unlink(it["id"])
        data["items"] = []
        # Also remove stray JPEGs not referenced by metadata.
        try:
            for name in os.listdir(queue_dir()):
                if name.endswith(".jpg"):
                    try:
                        os.unlink(os.path.join(queue_dir(), name))
                    except OSError:
                        pass
        except OSError:
            pass
        _save(data)
        return n


def record_illegible_fingerprint(fp, now=None):
    if not isinstance(fp, dict):
        return False
    now = time.time() if now is None else now
    with LOCK:
        data = _load()
        ill = _prune_illegible(data["illegible"], now)
        ill.append({"ts": float(now), "fingerprint": fp})
        data["illegible"] = ill[-ILLEGIBLE_MAX:]
        _save(data)
        return True
