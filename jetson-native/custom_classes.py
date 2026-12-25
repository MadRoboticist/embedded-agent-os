#!/usr/bin/env python3
"""Custom visual class prototypes for the on-demand TensorRT detector (TX1).

Standard YOLOv5n only knows the 80 COCO classes. This module lets David teach
the detector new classes (shop parts such as "stepper motor") from Review Queue
crops, optionally enriched with free Wikimedia Commons photos. Each prototype is
a compact visual descriptor; YOLO boxes are cropped and matched against the
prototypes by cosine similarity, so a new class works the moment it is saved.
No .engine rebuild, no GPU use, no cloud API calls, no network unless web-photo
enrichment is explicitly requested.

Storage: ~/ssd-weights/custom_classes.json (override with AGENT_CUSTOM_CLASSES_PATH),
written atomically (temp file + os.replace) under a lock.

Descriptor "vis_v1" (~128 floats, L2-normalized):
  - 2x2 spatial grid of per-channel RGB histograms, 4 bins each (48 values)
  - 8x8 grayscale patch, mean-removed and contrast-normalized (64 values)
  - 16 gradient-orientation bins, magnitude weighted (16 values)
Embeddings are only ever compared with embeddings of the same "kind".

Python 3.6 compatible. Uses OpenCV + numpy when available, otherwise Pillow.
"""
import io
import json
import math
import os
import re
import threading
import time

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

try:
    import zoom_crop
except Exception:  # pragma: no cover
    zoom_crop = None

KIND = "vis_v1"
WORK_SIDE = 32
GRID_BINS = 4
PATCH_SIDE = 8
ORIENT_BINS = 16
CAMERA_WEIGHT = 1.0
WEB_WEIGHT = 0.88
MAX_LABEL_CHARS = 40
MAX_LABEL_WORDS = 4
PROTO_SIM_WEIGHT = 0.6
CENTROID_SIM_WEIGHT = 0.4

LOCK = threading.RLock()

_FILLER_RE = re.compile(
    r"^(?:(?:this|that|it|these|those|here|there)\s+(?:is|are|looks\s+like|appears\s+to\s+be|seems\s+to\s+be)"
    r"|(?:i\s+(?:see|think\s+it\s+is|think\s+it's))|looks\s+like|appears\s+to\s+be"
    r"|(?:an?\s+)?(?:image|photo|picture|close-up|closeup|crop|view)\s+of"
    r"|a|an|the|some|my|your|one)\b[\s:,]*",
    re.I,
)
_GENERIC_LABELS = set([
    "object", "objects", "thing", "things", "something", "unknown", "unclear", "illegible",
    "blurry", "blur", "nothing", "none", "unreadable", "image", "photo", "picture", "crop",
    "item", "stuff", "background",
])


def _env_num(name, default, cast=float):
    try:
        return cast(os.environ.get(name, default))
    except (TypeError, ValueError):
        return cast(default)


def store_path():
    env = os.environ.get("AGENT_CUSTOM_CLASSES_PATH")
    if env:
        return os.path.expanduser(env)
    root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", "~/ssd-weights"))
    return os.path.join(root, "custom_classes.json")


def max_classes():
    return max(1, _env_num("AGENT_CUSTOM_CLASSES_MAX", 100, int))


def max_protos_per_class():
    return max(1, _env_num("AGENT_CUSTOM_PROTOS_PER_CLASS", 12, int))


def max_camera_protos():
    return max(1, min(max_protos_per_class(), 8))


def max_web_protos():
    return max(0, min(4, max_protos_per_class() - 1))


def default_threshold():
    return _env_num("AGENT_CUSTOM_CLASS_THRESHOLD", 0.78)


# ------------------------------------------------------------------ image decode

def backend():
    if cv2 is not None and np is not None:
        return "cv2"
    if Image is not None:
        return "pil"
    return None


def _decode_rgb(data):
    """Decode and letterbox-pad to WORK_SIDE x WORK_SIDE (preserving aspect ratio).

    Returns (rows, (WORK_SIDE, WORK_SIDE)) or (None, None).
    """
    if not data or not isinstance(data, (bytes, bytearray)):
        return None, None
    data = bytes(data)
    if cv2 is not None and np is not None:
        try:
            img = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
        except Exception:
            img = None
        if img is not None and getattr(img, "size", 0) > 0:
            try:
                h, w = img.shape[:2]
                scale = float(WORK_SIDE) / float(max(1, h, w))
                nw = max(1, min(WORK_SIDE, int(round(w * scale))))
                nh = max(1, min(WORK_SIDE, int(round(h * scale))))
                resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
                canvas = np.full((WORK_SIDE, WORK_SIDE, 3), 128, dtype=np.uint8)
                x0 = (WORK_SIDE - nw) // 2
                y0 = (WORK_SIDE - nh) // 2
                canvas[y0:y0 + nh, x0:x0 + nw] = resized
                rgb = cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)
                rows = [[(int(p[0]), int(p[1]), int(p[2])) for p in row] for row in rgb.tolist()]
                return rows, (WORK_SIDE, WORK_SIDE)
            except Exception:
                pass
    if Image is not None:
        try:
            im = Image.open(io.BytesIO(data))
            im.load()
            im = im.convert("RGB")
            w, h = im.size
            scale = float(WORK_SIDE) / float(max(1, h, w))
            nw = max(1, min(WORK_SIDE, int(round(w * scale))))
            nh = max(1, min(WORK_SIDE, int(round(h * scale))))
            resample = getattr(Image, "BOX", 4)
            resized = im.resize((nw, nh), resample)
            canvas = Image.new("RGB", (WORK_SIDE, WORK_SIDE), (128, 128, 128))
            canvas.paste(resized, ((WORK_SIDE - nw) // 2, (WORK_SIDE - nh) // 2))
            px = list(canvas.getdata())
            rows = []
            for y in range(WORK_SIDE):
                rows.append([tuple(int(c) for c in px[y * WORK_SIDE + x][:3]) for x in range(WORK_SIDE)])
            return rows, (WORK_SIDE, WORK_SIDE)
        except Exception:
            return None, None
    return None, None


def _l2(vec):
    n = math.sqrt(sum(v * v for v in vec))
    if n <= 1e-12:
        return [0.0 for _ in vec]
    return [v / n for v in vec]


def compute_embedding(jpeg_bytes):
    """Compact L2-normalized visual descriptor. Returns {"kind", "vec"} or None."""
    rows, size = _decode_rgb(jpeg_bytes)
    if not rows:
        return None
    side = WORK_SIDE
    half = side // 2
    feats = []

    # 1) 2x2 spatial grid of per-channel histograms (normalized per cell).
    for gy in range(2):
        for gx in range(2):
            hists = [[0.0] * GRID_BINS for _ in range(3)]
            count = 0
            for y in range(gy * half, (gy + 1) * half):
                for x in range(gx * half, (gx + 1) * half):
                    p = rows[y][x]
                    for c in range(3):
                        b = min(GRID_BINS - 1, int(p[c]) * GRID_BINS // 256)
                        hists[c][b] += 1.0
                    count += 1
            for c in range(3):
                for b in range(GRID_BINS):
                    feats.append(hists[c][b] / float(max(1, count)))

    gray = [[0.299 * p[0] + 0.587 * p[1] + 0.114 * p[2] for p in row] for row in rows]

    # 2) 8x8 grayscale patch (average pooled), mean removed, contrast normalized.
    cell = side // PATCH_SIDE
    patch = []
    for py in range(PATCH_SIDE):
        for px in range(PATCH_SIDE):
            s = 0.0
            for y in range(py * cell, (py + 1) * cell):
                for x in range(px * cell, (px + 1) * cell):
                    s += gray[y][x]
            patch.append(s / float(cell * cell))
    mean = sum(patch) / float(len(patch))
    patch = [v - mean for v in patch]
    std = math.sqrt(sum(v * v for v in patch) / float(len(patch)))
    if std > 1e-6:
        patch = [v / std for v in patch]
    # Scale so the patch block carries weight comparable to the other blocks.
    patch = _l2(patch)
    feats.extend(patch)

    # 3) Gradient orientation histogram (16 bins), magnitude weighted.
    orient = [0.0] * ORIENT_BINS
    for y in range(1, side - 1):
        for x in range(1, side - 1):
            gx = gray[y][x + 1] - gray[y][x - 1]
            gyv = gray[y + 1][x] - gray[y - 1][x]
            mag = math.sqrt(gx * gx + gyv * gyv)
            if mag < 1e-6:
                continue
            ang = math.atan2(gyv, gx)  # -pi..pi
            b = int(((ang + math.pi) / (2.0 * math.pi)) * ORIENT_BINS) % ORIENT_BINS
            orient[b] += mag
    tot = sum(orient)
    if tot > 1e-9:
        orient = [v / tot for v in orient]
    orient = _l2(orient)

    # Balance blocks: color block and patch block are each L2 ~1 already-ish.
    color_block = _l2(feats[:48])
    vec = color_block + feats[48:] + orient
    vec = _l2(vec)
    return {"kind": KIND, "vec": [round(v, 6) for v in vec]}


def cosine(a, b):
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / math.sqrt(na * nb)


def embedding_similarity(ea, eb):
    if not isinstance(ea, dict) or not isinstance(eb, dict):
        return 0.0
    if ea.get("kind") != eb.get("kind"):
        return 0.0
    return cosine(ea.get("vec") or [], eb.get("vec") or [])


# ------------------------------------------------------------------ labels

def normalize_class_label(text, max_words=MAX_LABEL_WORDS):
    """Clean a short lowercase detector label (1-4 words, <= 40 chars) or ""."""
    if not isinstance(text, str):
        return ""
    s = text.strip().lower().replace("\u2019", "'")
    if not s:
        return ""
    # First clause only.
    s = re.split(r"[.,;:!\n\r]|\s-\s|\s\u2014\s|\(|\)", s, 1)[0]
    s = re.sub(r"[^a-z0-9'\- ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -'")
    prev = None
    while s and s != prev:
        prev = s
        s = _FILLER_RE.sub("", s).strip(" -'")
    words = [w.strip("-'") for w in s.split() if w.strip("-'")]
    if not words:
        return ""
    words = words[:max(1, int(max_words))]
    label = " ".join(words)[:MAX_LABEL_CHARS].strip()
    if label in _GENERIC_LABELS:
        return ""
    return label


# ------------------------------------------------------------------ persistence

def _empty():
    return {"version": 1, "classes": {}}


def _load():
    try:
        with open(store_path()) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError):
        return _empty()
    if not isinstance(data, dict) or not isinstance(data.get("classes"), dict):
        return _empty()
    clean = {}
    for label, entry in data["classes"].items():
        if not isinstance(label, str) or not isinstance(entry, dict):
            continue
        protos = []
        for p in entry.get("prototypes") or []:
            if isinstance(p, dict) and isinstance(p.get("vec"), list) and p.get("vec"):
                try:
                    p["vec"] = [float(v) for v in p["vec"]]
                    p["weight"] = float(p.get("weight", CAMERA_WEIGHT))
                except (TypeError, ValueError):
                    continue
                p.setdefault("kind", KIND)
                p.setdefault("source", "manual")
                protos.append(p)
        if protos:
            clean[label] = {"prototypes": protos,
                            "created_at": entry.get("created_at"),
                            "updated_at": entry.get("updated_at")}
    return {"version": 1, "classes": clean}


def _save(data):
    path = store_path()
    d = os.path.dirname(path)
    if d and not os.path.isdir(d):
        os.makedirs(d)
    tmp = path + ".tmp.%d.%d" % (os.getpid(), threading.current_thread().ident or 0)
    with open(tmp, "w") as f:
        json.dump(data, f, separators=(",", ":"), sort_keys=True)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def _is_web(p):
    return p.get("source") == "web"


def _counts(entry):
    protos = entry.get("prototypes") or []
    web = len([p for p in protos if _is_web(p)])
    return len(protos), len(protos) - web, web


# ------------------------------------------------------------------ CRUD

def add_prototype(label, jpeg_bytes, source="review_queue", weight=None, now=None):
    """Add one prototype image for a class. Returns a result dict."""
    clean = normalize_class_label(label)
    if not clean:
        return {"ok": False, "error": "could not derive a short class name", "label": ""}
    emb = compute_embedding(jpeg_bytes)
    if emb is None:
        return {"ok": False, "error": "could not decode image", "label": clean}
    source = source if source in ("review_queue", "web", "manual") else "manual"
    if weight is None:
        weight = WEB_WEIGHT if source == "web" else CAMERA_WEIGHT
    now = time.time() if now is None else float(now)
    proto = {"vec": emb["vec"], "kind": emb["kind"], "source": source,
             "weight": float(weight), "ts": round(now, 3)}
    with LOCK:
        data = _load()
        classes = data["classes"]
        created = clean not in classes
        if created and len(classes) >= max_classes():
            return {"ok": False, "error": "custom class limit reached (%d)" % max_classes(),
                    "label": clean}
        entry = classes.get(clean) or {"prototypes": [], "created_at": round(now, 3)}
        protos = entry["prototypes"]
        # Skip near-duplicates of an existing prototype of the same kind.
        for p in protos:
            if p.get("kind") == proto["kind"] and cosine(p["vec"], proto["vec"]) >= 0.995:
                total, cam, web = _counts(entry)
                return {"ok": True, "label": clean, "added": False, "duplicate": True,
                        "created": False, "total_prototypes": total}
        same = [p for p in protos if _is_web(p) == (source == "web")]
        cap = max_web_protos() if source == "web" else max_camera_protos()
        replaced = False
        if len(same) >= cap or len(protos) >= max_protos_per_class():
            pool = same if same else protos
            oldest = min(pool, key=lambda p: float(p.get("ts") or 0.0))
            protos.remove(oldest)
            replaced = True
        protos.append(proto)
        entry["updated_at"] = round(now, 3)
        classes[clean] = entry
        _save(data)
        total, cam, web = _counts(entry)
    return {"ok": True, "label": clean, "added": True, "duplicate": False, "created": created,
            "replaced_oldest": replaced, "total_prototypes": total,
            "camera_count": cam, "web_count": web}


def has_classes():
    with LOCK:
        return bool(_load()["classes"])


def class_labels():
    with LOCK:
        return sorted(_load()["classes"].keys())


def list_classes():
    with LOCK:
        data = _load()
    out = []
    for label in sorted(data["classes"].keys()):
        entry = data["classes"][label]
        total, cam, web = _counts(entry)
        out.append({"label": label, "count": total, "camera_count": cam, "web_count": web,
                    "updated_at": entry.get("updated_at")})
    return out


def delete_class(label):
    clean = normalize_class_label(label) or (label or "").strip().lower()
    with LOCK:
        data = _load()
        if clean not in data["classes"]:
            raw = (label or "").strip().lower()
            if raw in data["classes"]:
                clean = raw
            else:
                return False
        del data["classes"][clean]
        _save(data)
        return True


def clear_all():
    with LOCK:
        data = _load()
        n = len(data["classes"])
        _save(_empty())
        return n


def status_fields():
    try:
        with LOCK:
            n = len(_load()["classes"])
    except Exception:
        n = 0
    return {"custom_classes_count": n, "custom_classes_max": max_classes()}


# ------------------------------------------------------------------ matching

def _class_score(qvec, qkind, protos):
    sims = []
    wsum = 0.0
    centroid = None
    for p in protos:
        if p.get("kind", KIND) != qkind:
            continue
        w = float(p.get("weight", CAMERA_WEIGHT))
        sims.append(cosine(qvec, p["vec"]) * w)
        if centroid is None:
            centroid = [0.0] * len(p["vec"])
        if len(centroid) == len(p["vec"]):
            for i, v in enumerate(p["vec"]):
                centroid[i] += w * v
            wsum += w
    if not sims:
        return None, 0
    best = max(sims)
    if len(sims) == 1 or centroid is None or wsum <= 0:
        return best, len(sims)
    csim = cosine(qvec, centroid) * (wsum / float(len(sims)))
    return PROTO_SIM_WEIGHT * best + CENTROID_SIM_WEIGHT * csim, len(sims)


def match_embedding(emb, min_score=None, classes=None):
    if not isinstance(emb, dict) or not emb.get("vec"):
        return None
    if min_score is None:
        min_score = default_threshold()
    if classes is None:
        with LOCK:
            classes = _load()["classes"]
    best_label = None
    best_score = None
    best_n = 0
    for label in sorted(classes.keys()):
        score, n = _class_score(emb["vec"], emb.get("kind", KIND), classes[label]["prototypes"])
        if score is None:
            continue
        if best_score is None or score > best_score:
            best_label, best_score, best_n = label, score, n
    if best_label is None or best_score < float(min_score):
        return None
    return {"label": best_label, "score": round(best_score, 4), "proto_count": best_n}


def match_crop(jpeg_bytes, min_score=None):
    """Best custom class for a crop, or None if below threshold / no classes."""
    with LOCK:
        classes = _load()["classes"]
    if not classes:
        return None
    emb = compute_embedding(jpeg_bytes)
    if emb is None:
        return None
    return match_embedding(emb, min_score=min_score, classes=classes)


def relabel_detections(full_frame_jpeg, detections, min_score=None):
    """Upgrade YOLO detections that match a custom class. Returns new dicts."""
    dets = list(detections or [])
    if not dets or not full_frame_jpeg or zoom_crop is None:
        return dets
    with LOCK:
        classes = _load()["classes"]
    if not classes:
        return dets
    out = []
    for d in dets:
        if not isinstance(d, dict):
            out.append(d)
            continue
        nd = dict(d)
        box = d.get("box")
        if not isinstance(box, (list, tuple)) or len(box) != 4:
            out.append(nd)
            continue
        try:
            crop, _ = zoom_crop.crop_jpeg_region(full_frame_jpeg, box[0], box[1], box[2], box[3],
                                                 pad_pct=2.0, min_px=32, upscale_min=64)
        except Exception:
            crop = None
        m = None
        if crop:
            emb = compute_embedding(crop)
            if emb is not None:
                m = match_embedding(emb, min_score=min_score, classes=classes)
        if m:
            try:
                orig_conf = float(d.get("conf", 0.0))
            except (TypeError, ValueError):
                orig_conf = 0.0
            # Guard high-confidence COCO detections against low-margin custom matches.
            thr = default_threshold() if min_score is None else float(min_score)
            required = thr
            if orig_conf >= 0.70:
                required = min(0.96, max(thr + 0.08, orig_conf + 0.05))
            if float(m["score"]) >= required:
                nd["coco_label"] = d.get("coco_label") or d.get("label")
                nd["label"] = m["label"]
                nd["custom_class"] = True
                nd["custom_score"] = m["score"]
                nd["det_conf"] = round(orig_conf, 3)
                nd["conf"] = round(max(orig_conf, float(m["score"])), 3)
        out.append(nd)
    return out


# ------------------------------------------------------------------ web enrichment

def _default_fetch(label, max_images):
    import web_trainer
    res = web_trainer.fetch_images(label, count=max_images, slug="custom_" + label)
    out = []
    for im in (res or {}).get("images") or []:
        p = im.get("path") if isinstance(im, dict) else im
        if p and os.path.isfile(p):
            try:
                with open(p, "rb") as f:
                    out.append(f.read())
            except (IOError, OSError):
                pass
    return out


def _as_bytes(item):
    if isinstance(item, (bytes, bytearray)):
        return bytes(item)
    if isinstance(item, str) and os.path.isfile(item):
        try:
            with open(item, "rb") as f:
                return f.read()
        except (IOError, OSError):
            return None
    if isinstance(item, dict):
        if isinstance(item.get("bytes"), (bytes, bytearray)):
            return bytes(item["bytes"])
        return _as_bytes(item.get("path"))
    return None


def enrich_from_web(label, max_images=4, fetcher=None):
    """Add up to max_images free Wikimedia Commons photos as web prototypes."""
    clean = normalize_class_label(label) or (label or "").strip().lower()
    if not clean:
        return {"ok": False, "error": "empty label", "label": "", "added": 0}
    try:
        max_images = max(1, min(int(max_images), max(1, max_web_protos())))
    except (TypeError, ValueError):
        max_images = 4
    fetch = fetcher or _default_fetch
    try:
        items = fetch(clean, max_images) or []
    except Exception as e:
        return {"ok": False, "error": "web photo fetch failed: %s" % str(e)[:160],
                "label": clean, "added": 0}
    if isinstance(items, dict):
        items = items.get("images") or []
    added = 0
    for it in list(items)[:max_images]:
        data = _as_bytes(it)
        if not data:
            continue
        r = add_prototype(clean, data, source="web", weight=WEB_WEIGHT)
        if r.get("ok") and r.get("added"):
            added += 1
    total = 0
    for c in list_classes():
        if c["label"] == clean:
            total = c["count"]
    return {"ok": True, "label": clean, "added": added, "total_prototypes": total}


def enrich_in_background(label, max_images=4, fetcher=None):
    """Run enrich_from_web in a daemon thread so Save & Train never waits on the web."""
    t = threading.Thread(target=enrich_from_web, args=(label, max_images, fetcher))
    t.daemon = True
    t.start()
    return t
