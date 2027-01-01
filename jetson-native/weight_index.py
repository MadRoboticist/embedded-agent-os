#!/usr/bin/env python3
"""
Weight index for a tiny local model on Jetson TX1.

Idea: keep a small base model resident in llama-server, store many small
LoRA adapters (task weight sets) on the SSD, and switch between them by index.

index.json layout (backwards compatible with the original
{"adapters": [...], "active": ...}):

{
  "version": 2,
  "active": "general",
  "adapters": [
    {
      "id": "vision_scene",
      "name": "vision_scene",
      "description": "...",
      "path": "",                       # optional LoRA .gguf
      "system_prompt": "...",
      "tools": ["camera"],
      "examples_file": ".../datasets/vision_scene.jsonl",
      "scale": 1.0
    }
  ]
}

Python 3.6 compatible. Stdlib only.
"""
import os
import json
import time
import threading
import urllib.request
import urllib.error

INDEX_ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", "~/ssd-weights"))
INDEX_FILE = os.path.join(INDEX_ROOT, "index.json")
DATASETS_DIR = os.path.join(INDEX_ROOT, "datasets")
ADAPTERS_DIR = os.path.join(INDEX_ROOT, "adapters")

LLAMA_URL = os.environ.get("LLAMA_URL", "http://127.0.0.1:8080").rstrip("/")

_LOCK = threading.RLock()

STARTER_INDICES = [
    {
        "id": "general",
        "name": "general",
        "description": "Everyday conversation and general questions.",
        "path": "",
        "system_prompt": (
            "You are a small local assistant running on a Jetson TX1 robot. "
            "Answer briefly and clearly, in one to three sentences."
        ),
        "tools": [],
        "scale": 1.0,
    },
    {
        "id": "small_talk",
        "name": "small_talk",
        "description": "Small talk: greetings, goodbyes, thanks, jokes, praise and passing remarks.",
        "path": "",
        "system_prompt": (
            "You are Twisty, a friendly robot. Somebody says something in passing. "
            "Reply in one short, friendly sentence."
        ),
        "tools": [],
        "scale": 1.0,
    },
    {
        "id": "vision_scene",
        "name": "vision_scene",
        "description": "Questions about what the camera sees: objects, people, tools, parts, text, or the scene.",
        "path": "",
        "system_prompt": (
            # Short on purpose: prompt, picture, question and answer share one small training sample.
            "You are a robot looking at this live camera picture. "
            "Answer in one to three sentences, only about what you can see in it."
        ),
        "tools": ["camera"],
        "scale": 1.0,
    },
    {
        "id": "vision_overlay",
        "name": "vision_overlay",
        "description": "Pointing out, highlighting, circling, locating, or labeling things directly on the live camera video.",
        "path": "",
        "system_prompt": (
            "You are a robot looking at this live camera picture. Answer in one short sentence, then draw. "
            "Coordinates are 0..1000 from the top left:\n"
            "draw_box(x, y, w, h, \"label\", \"color\") draw_circle(x, y, r, \"label\", \"color\") "
            "draw_line(x1, y1, x2, y2, \"label\", \"color\") draw_label(x, y, \"text\", \"color\") clear_overlay()"
        ),
        "tools": ["camera"],
        "scale": 1.0,
    },
    {
        "id": "robot_control",
        "name": "robot_control",
        "description": "Robot movement and control requests: drive, turn, stop, motors, arms.",
        "path": "",
        "system_prompt": (
            "You are the control helper of a Jetson TX1 robot. Restate the requested "
            "action as a short, clear command plan. Your reply does not move the robot, so say "
            "what you would do. Keep it to one to three sentences."
        ),
        "tools": ["camera"],
        "scale": 1.0,
    },
]

def _examples_path(index_id):
    return os.path.join(DATASETS_DIR, index_id + ".jsonl")


def _slug(name):
    out = []
    for ch in str(name).strip().lower():
        if ch.isalnum() or ch in ("_", "-"):
            out.append(ch)
        elif ch.isspace():
            out.append("_")
    return "".join(out) or "index"


def _normalize_entry(entry):
    """Fill in fields that older index entries may not have."""
    name = entry.get("name") or entry.get("id") or "unnamed"
    entry.setdefault("name", name)
    entry.setdefault("id", _slug(name))
    entry.setdefault("description", "")
    entry.setdefault("path", "")
    entry.setdefault("system_prompt", "")
    entry.setdefault("tools", [])
    entry.setdefault("scale", 1.0)
    if not entry.get("examples_file"):
        entry["examples_file"] = _examples_path(entry["id"])
    return entry


def _starter(spec):
    entry = dict(spec)
    entry["tools"] = list(spec.get("tools", []))
    entry["examples_file"] = _examples_path(entry["id"])
    entry["added"] = time.time()
    return entry


def _write(data):
    """Atomically replace index.json (temp file + fsync + os.replace)."""
    os.makedirs(INDEX_ROOT, exist_ok=True)
    tmp = INDEX_FILE + ".tmp"
    with open(tmp, "w") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, INDEX_FILE)


def _read():
    with open(INDEX_FILE) as f:
        data = json.load(f)
    if not isinstance(data, dict):
        data = {"adapters": [], "active": None}
    if not isinstance(data.get("adapters"), list):
        data["adapters"] = []
    return data


def ensure_index():
    """Create index.json with starter indices if missing, and upgrade old entries."""
    with _LOCK:
        os.makedirs(INDEX_ROOT, exist_ok=True)
        os.makedirs(DATASETS_DIR, exist_ok=True)
        os.makedirs(ADAPTERS_DIR, exist_ok=True)
        if not os.path.exists(INDEX_FILE):
            data = {
                "version": 2,
                "active": "general",
                "adapters": [_starter(s) for s in STARTER_INDICES],
            }
            _write(data)
            return
        data = _read()
        changed = False
        for entry in data["adapters"]:
            before = json.dumps(entry, sort_keys=True)
            _normalize_entry(entry)
            if json.dumps(entry, sort_keys=True) != before:
                changed = True
        ids = set(e.get("id") for e in data["adapters"])
        names = set(e.get("name") for e in data["adapters"])
        for spec in STARTER_INDICES:
            if spec["id"] not in ids and spec["name"] not in names:
                data["adapters"].append(_starter(spec))
                changed = True
        if not data.get("active"):
            data["active"] = data["adapters"][0]["id"] if data["adapters"] else None
            changed = True
        if data.get("version") != 2:
            data["version"] = 2
            changed = True
        if changed:
            _write(data)


def list_adapters():
    ensure_index()
    with _LOCK:
        return _read()


def list_indices():
    return list_adapters().get("adapters", [])


def get_index(index_id):
    if not index_id:
        return None
    for entry in list_indices():
        if entry.get("id") == index_id or entry.get("name") == index_id:
            return entry
    return None


def get_active():
    data = list_adapters()
    entry = get_index(data.get("active"))
    if entry is None:
        entries = data.get("adapters", [])
        entry = entries[0] if entries else None
    return entry


def add_adapter(name, path, description="", system_prompt="", tools=None):
    ensure_index()
    with _LOCK:
        data = _read()
        index_id = _slug(name)
        for entry in data["adapters"]:
            if entry.get("id") == index_id:
                entry["path"] = path or entry.get("path", "")
                if description:
                    entry["description"] = description
                if system_prompt:
                    entry["system_prompt"] = system_prompt
                if tools is not None:
                    entry["tools"] = list(tools)
                _write(data)
                print("Updated adapter:", name)
                return entry
        entry = _normalize_entry({
            "id": index_id,
            "name": name,
            "path": path or "",
            "description": description,
            "system_prompt": system_prompt,
            "tools": list(tools or []),
            "added": time.time(),
        })
        data["adapters"].append(entry)
        _write(data)
        print("Added adapter:", name)
        return entry


def set_active(name):
    entry = set_active_quiet(name)
    data = _read()
    print("Active adapter:", data["active"])
    return entry


def set_active_quiet(name):
    list_adapters()
    entry = get_index(name)
    with _LOCK:
        data = _read()
        data["active"] = entry["id"] if entry else name
        _write(data)
    return entry


# ---------------------------------------------------------------- llama-server

def _http_json(method, url, payload=None, timeout=10):
    body = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        body = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=body, headers=headers)
    req.get_method = lambda: method
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read().decode("utf-8", "replace")
    if not raw.strip():
        return None
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def llama_health(base_url=None, timeout=3):
    base = (base_url or LLAMA_URL).rstrip("/")
    try:
        req = urllib.request.Request(base + "/health")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.getcode() == 200
    except Exception:
        return False


def llama_state(base_url=None, timeout=3):
    """"" if llama-server is there, "loading" while it loads the model, "off" if nothing answers at its address.
    One that is too busy to tell counts as there."""
    try:
        urllib.request.urlopen((base_url or LLAMA_URL).rstrip("/") + "/health", timeout=timeout).close()
    except urllib.error.HTTPError as e:
        return "loading" if e.code == 503 else ""
    except urllib.error.URLError as e:
        return "off" if isinstance(e.reason, ConnectionRefusedError) else ""
    except Exception:
        pass
    return ""


def get_lora_adapters(base_url=None, timeout=5):
    """GET /lora-adapters -> [{"id": 0, "path": "...", "scale": 0.0}, ...]. [] on failure."""
    base = (base_url or LLAMA_URL).rstrip("/")
    try:
        result = _http_json("GET", base + "/lora-adapters", timeout=timeout)
    except Exception:
        return []
    if isinstance(result, list):
        return result
    return []


def _same_path(a, b):
    if not a or not b:
        return False
    a = os.path.realpath(os.path.expanduser(a))
    b = os.path.realpath(os.path.expanduser(b))
    return a == b or os.path.basename(a) == os.path.basename(b)


def lora_request_for(index_id, base_url=None, loaded=None):
    """Build the [{"id", "scale"}] list that activates index_id's LoRA and disables others.

    If the index has no LoRA file loaded, every loaded adapter gets scale 0.0
    so the base weights run.
    """
    if loaded is None:
        loaded = get_lora_adapters(base_url)
    entry = get_index(index_id) if index_id else None
    want_path = ""
    scale = 1.0
    if entry:
        want_path = os.path.expanduser(entry.get("path") or "")
        try:
            scale = float(entry.get("scale", 1.0))
        except (TypeError, ValueError):
            scale = 1.0
    if want_path and os.path.isfile(want_path):
        import lora_cache
        if not any(_same_path(item.get("path", ""), want_path) for item in loaded):
            loaded = lora_cache.bring(want_path, base_url, loaded=loaded) or loaded
        lora_cache.used(want_path)
    else:
        want_path = ""
    return _only(want_path, scale, loaded)


def _only(want_path, scale, loaded):
    request, matched = [], False
    for item in loaded:
        if want_path and not matched and _same_path(item.get("path", ""), want_path):
            matched = True                      # the path too: should another set have taken this number, llama-server says so
            request.append({"id": item.get("id"), "scale": scale, "path": item.get("path")})
        else:
            request.append({"id": item.get("id"), "scale": 0.0})
    return request, matched


def lora_request_again(request):
    """The same weights once more, after llama-server said that they made room for others. None if that wasn't about weights."""
    mine = next((r for r in request or [] if r.get("path") and r.get("scale")), None)
    if mine is None:
        return None
    import lora_cache
    return _only(mine["path"], mine["scale"], lora_cache.bring(mine["path"]) or get_lora_adapters())[0]


def swap_result(index_id, request, matched):
    """What a switch came to, for the chat's answer."""
    detail = "LoRA for %s active" % index_id if matched else "no LoRA file for %s; base weights" % index_id if request else "no LoRA adapters loaded; base weights"
    return {"ok": True, "lora_applied": bool(matched), "detail": detail, "request": request}


def apply_index_weights(index_id, base_url=None, timeout=10):
    """POST /lora-adapters so llama-server runs index_id's weights.

    Returns a dict: {"ok": bool, "lora_applied": bool, "detail": str, "request": [...]}
    Never raises; if llama-server is down it reports ok=False.
    """
    base = (base_url or LLAMA_URL).rstrip("/")
    loaded = get_lora_adapters(base)
    request, matched = lora_request_for(index_id, base, loaded)
    if not loaded:
        return {"ok": True, "lora_applied": False, "detail": "no LoRA adapters loaded; base weights", "request": []}
    try:
        _http_json("POST", base + "/lora-adapters", request, timeout=timeout)
    except Exception as e:
        return {"ok": False, "lora_applied": False, "detail": "lora switch failed: %s" % e, "request": request}
    return swap_result(index_id, request, matched)


def apply_base_weights(base_url=None):
    """Set every loaded LoRA to scale 0.0 (master/base weights)."""
    return apply_index_weights(None, base_url)


# ---------------------------------------------------------------- datasets

def log_example(index_id, record):
    """Append one JSON record to datasets/<index_id>.jsonl and refresh example_count."""
    index_id = _slug(index_id or "general")
    os.makedirs(DATASETS_DIR, exist_ok=True)
    rec = dict(record)
    rec.setdefault("time", time.strftime("%Y-%m-%dT%H:%M:%S"))
    rec.setdefault("index", index_id)
    path = _examples_path(index_id)
    with _LOCK:
        with open(path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        _sync_example_count(index_id)
    return path


def load_examples(index_id, excluded=False):
    """Records of an index. Those a person excluded from training are left out unless asked for."""
    path = _examples_path(_slug(index_id or "general"))
    out = []
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if excluded or not (isinstance(rec, dict) and rec.get("excluded")):
                out.append(rec)
    return out


def rewrite_examples(index_id, records):
    path = _examples_path(_slug(index_id))
    with _LOCK:
        with open(path + ".tmp", "w") as f:
            for r in records:
                f.write(json.dumps(r) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".tmp", path)


def recent_corrections(index_id, limit=3):
    """Last few high-signal records: user corrections first, then 'good' confirmations."""
    records = load_examples(index_id)
    corrections = [r for r in records if r.get("type") in ("correction", "teacher_correction")
                   and (r.get("correction") or r.get("corrected_reply"))]
    goods = [r for r in records if r.get("type") == "good" and r.get("response")]
    picked = corrections[-limit:]
    if len(picked) < limit:
        picked = goods[-(limit - len(picked)):] + picked
    return picked


def few_shot_messages(index_id, limit=3, text=""):
    """Examples to answer like: those most like the question, or else the latest corrections."""
    import training_sets
    msgs = []
    for q, a, _ in training_sets.similar(index_id, text, limit):
        msgs += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if msgs:
        return msgs
    for r in recent_corrections(index_id, limit):
        prompt = (r.get("prompt") or "").strip()
        if not prompt:
            continue
        if r.get("type") in ("correction", "teacher_correction"):
            answer = (r.get("correction") or r.get("corrected_reply") or "").strip()
        else:
            answer = (r.get("response") or "").strip()
        if not answer:
            continue
        msgs.append({"role": "user", "content": prompt})
        msgs.append({"role": "assistant", "content": answer})
    return msgs



# ---------------------------------------------------------------- auto indices

DEFAULT_MIN_EXAMPLES_FOR_LORA = 25
MAX_INDEX_ID_LEN = 32


def _iso_now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def _count_examples_unlocked(index_id):
    path = _examples_path(_slug(index_id or "general"))
    if not os.path.exists(path):
        return 0
    n = 0
    with open(path) as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def _sync_example_count(index_id):
    """Update stored example_count for index_id from its dataset file. Caller holds _LOCK."""
    if not os.path.exists(INDEX_FILE):
        return 0
    try:
        data = _read()
    except Exception:
        return 0
    count = _count_examples_unlocked(index_id)
    changed = False
    for entry in data.get("adapters", []):
        if entry.get("id") == index_id or entry.get("name") == index_id:
            if entry.get("example_count") != count:
                entry["example_count"] = count
                changed = True
            break
    if changed:
        _write(data)
    return count


def _clean_keywords(keywords):
    out = []
    seen = set()
    if isinstance(keywords, str):
        keywords = [keywords]
    for kw in keywords or []:
        k = str(kw).strip().lower()
        if not k or k in seen:
            continue
        seen.add(k)
        out.append(k)
    return out


def _unique_id(base, existing_ids):
    base = _slug(base).replace("-", "_")
    base = re_sub_underscores(base)
    if not base:
        base = "task"
    if len(base) > MAX_INDEX_ID_LEN:
        base = base[:MAX_INDEX_ID_LEN].rstrip("_")
    if base not in existing_ids:
        return base
    n = 2
    while True:
        suffix = "_%d" % n
        trimmed = base[:MAX_INDEX_ID_LEN - len(suffix)].rstrip("_")
        candidate = trimmed + suffix
        if candidate not in existing_ids:
            return candidate
        n += 1


def re_sub_underscores(text):
    out = []
    prev_us = False
    for ch in text:
        if ch == "_":
            if prev_us:
                continue
            prev_us = True
            out.append(ch)
        else:
            prev_us = False
            out.append(ch)
    return "".join(out).strip("_")


def _touch_dataset(index_id):
    os.makedirs(DATASETS_DIR, exist_ok=True)
    path = _examples_path(index_id)
    if not os.path.exists(path):
        with open(path, "a"):
            pass
    return path


def create_index(index_id, description="", keywords=None, system_prompt="",
                 overlay_hint="", tools=None, auto_created=True,
                 min_examples_for_lora=None, source_prompt=""):
    """Create a task index and save index.json atomically.

    Returns the entry dict. If the id already exists, returns the existing entry
    (keywords are merged) and does not duplicate it.
    New auto indices start with no LoRA (path "", lora_path None) so they use
    the base model until enough examples accumulate.
    """
    ensure_index()
    if min_examples_for_lora is None:
        min_examples_for_lora = DEFAULT_MIN_EXAMPLES_FOR_LORA
    try:
        min_examples_for_lora = int(min_examples_for_lora)
    except (TypeError, ValueError):
        min_examples_for_lora = DEFAULT_MIN_EXAMPLES_FOR_LORA
    with _LOCK:
        data = _read()
        existing_ids = set()
        for entry in data["adapters"]:
            existing_ids.add(entry.get("id"))
            existing_ids.add(entry.get("name"))
        wanted = _slug(index_id).replace("-", "_")
        wanted = re_sub_underscores(wanted)[:MAX_INDEX_ID_LEN].rstrip("_") or "task"
        for entry in data["adapters"]:
            if entry.get("id") == wanted or entry.get("name") == wanted:
                merged = _clean_keywords(list(entry.get("keywords") or []) + list(keywords or []))
                if merged != list(entry.get("keywords") or []):
                    entry["keywords"] = merged
                    _write(data)
                return entry
        index_id = _unique_id(wanted, existing_ids)
        path = _touch_dataset(index_id)
        entry = {
            "id": index_id,
            "name": index_id,
            "description": description or ("Task requests about %s." % index_id.replace("_", " ")),
            "path": "",
            "lora_path": None,
            "system_prompt": system_prompt or (
                "You are the %s specialist of a Jetson TX1 robot. "
                "Answer briefly and practically, in one to three sentences."
                % index_id.replace("_", " ")
            ),
            "overlay_hint": overlay_hint or "",
            "tools": list(tools or []),
            "keywords": _clean_keywords(keywords),
            "examples_file": path,
            "scale": 1.0,
            "auto_created": bool(auto_created),
            "created_at": _iso_now(),
            "added": time.time(),
            "example_count": _count_examples_unlocked(index_id),
            "min_examples_for_lora": min_examples_for_lora,
            "usage_count": 0,
        }
        if source_prompt:
            entry["created_from"] = str(source_prompt)[:240]
        data["adapters"].append(entry)
        _write(data)
        return entry


def record_example(index_id, record):
    """Log one interaction/correction/teacher example and update example_count."""
    return log_example(index_id, record)


def note_usage(index_id):
    """Increment usage_count on an existing index."""
    if not index_id:
        return None
    ensure_index()
    with _LOCK:
        data = _read()
        found = None
        for entry in data["adapters"]:
            if entry.get("id") == index_id or entry.get("name") == index_id:
                found = entry
                break
        if found is None:
            return None
        try:
            found["usage_count"] = int(found.get("usage_count") or 0) + 1
        except (TypeError, ValueError):
            found["usage_count"] = 1
        _write(data)
        return found


def index_progress(entry):
    """Public progress fields for one index."""
    index_id = entry.get("id") or entry.get("name") or "general"
    count = _count_examples_unlocked(index_id)
    try:
        minimum = int(entry.get("min_examples_for_lora") or DEFAULT_MIN_EXAMPLES_FOR_LORA)
    except (TypeError, ValueError):
        minimum = DEFAULT_MIN_EXAMPLES_FOR_LORA
    lora = entry.get("path") or entry.get("lora_path") or ""
    has_lora = bool(lora) and os.path.isfile(os.path.expanduser(str(lora)))
    return {
        "example_count": count,
        "min_examples_for_lora": minimum,
        "ready_for_lora": (count >= minimum) and (not has_lora),
        "auto_created": bool(entry.get("auto_created")),
        "usage_count": int(entry.get("usage_count") or 0) if str(entry.get("usage_count") or "0").isdigit() else 0,
        "keywords": list(entry.get("keywords") or []),
        "lora_path": entry.get("lora_path", None) if entry.get("lora_path", None) else (entry.get("path") or None),
    }


def list_ready_for_training():
    """Indices whose logged examples have reached min_examples_for_lora and have no LoRA yet."""
    ready = []
    for entry in list_indices():
        prog = index_progress(entry)
        if prog["ready_for_lora"]:
            item = dict(entry)
            item.update(prog)
            ready.append(item)
    return ready


MAX_PROMPT_HISTORY = 20


def update_index_config(index_id, system_prompt=None, keywords=None, overlay_hint=None,
                        source="", diagnosis="", provider=""):
    """Atomically update one index's system_prompt / keywords / overlay_hint.

    Before changing anything, the previous system_prompt (plus keywords and
    overlay_hint) is appended to the entry's "prompt_history" list, and the
    previous system_prompt is also kept in "previous_system_prompt", so nothing
    is lost. Fields passed as None are left unchanged.

    Returns {"ok": bool, "entry": dict or None, "changed": [field names],
             "previous_system_prompt": str, "error": str or None}.
    """
    ensure_index()
    with _LOCK:
        data = _read()
        found = None
        for entry in data["adapters"]:
            if entry.get("id") == index_id or entry.get("name") == index_id:
                found = entry
                break
        if found is None:
            return {"ok": False, "entry": None, "changed": [],
                    "previous_system_prompt": "", "error": "unknown index: %s" % index_id}

        old_prompt = found.get("system_prompt") or ""
        old_keywords = list(found.get("keywords") or [])
        old_hint = found.get("overlay_hint") or ""
        changed = []

        new_prompt = None
        if system_prompt is not None:
            new_prompt = str(system_prompt).strip()
            if new_prompt and new_prompt != old_prompt:
                changed.append("system_prompt")
            else:
                new_prompt = None

        new_keywords = None
        if keywords is not None:
            cleaned = _clean_keywords(keywords)[:24]
            if cleaned and cleaned != old_keywords:
                new_keywords = cleaned
                changed.append("keywords")

        new_hint = None
        if overlay_hint is not None:
            h = str(overlay_hint).strip()
            if h and h != old_hint:
                new_hint = h
                changed.append("overlay_hint")

        if not changed:
            return {"ok": True, "entry": found, "changed": [],
                    "previous_system_prompt": old_prompt, "error": None}

        history = found.get("prompt_history")
        if not isinstance(history, list):
            history = []
        history.append({
            "time": _iso_now(),
            "system_prompt": old_prompt,
            "keywords": old_keywords,
            "overlay_hint": old_hint,
            "source": source or "",
            "provider": provider or "",
            "diagnosis": diagnosis or "",
            "changed": list(changed),
        })
        found["prompt_history"] = history[-MAX_PROMPT_HISTORY:]
        if "system_prompt" in changed:
            found["previous_system_prompt"] = old_prompt
            found["system_prompt"] = new_prompt
        if "keywords" in changed:
            found["keywords"] = new_keywords
        if "overlay_hint" in changed:
            found["overlay_hint"] = new_hint
        found["updated_at"] = _iso_now()
        _write(data)
        return {"ok": True, "entry": found, "changed": changed,
                "previous_system_prompt": old_prompt, "error": None}


if __name__ == "__main__":
    ensure_index()
    print("Weight index root:", INDEX_ROOT)
    print(json.dumps(list_adapters(), indent=2))
    print("Loaded LoRA adapters on llama-server:", json.dumps(get_lora_adapters()))


# ------------------------------------------------------------------ router index + index hygiene

PROTECTED_INDICES = set(["general", "small_talk", "vision_scene", "vision_overlay", "robot_control", "router", "driving"])
UNROUTED = ("router", "driving")     # never picked to answer a chat message

ROUTER_INDEX_SPEC = {
    "id": "router",
    "name": "router",
    "description": "System index: routes user messages to skill indices. Never a chat target.",
    "path": "",
    "system_prompt": "",
    "tools": [],
    "scale": 1.0,
}


def ensure_router_index():
    """Make sure the protected system 'router' index exists in index.json."""
    ensure_index()
    with _LOCK:
        data = _read()
        for entry in data["adapters"]:
            if entry.get("id") == "router" or entry.get("name") == "router":
                changed = False
                if not entry.get("system_index"):
                    entry["system_index"] = True
                    changed = True
                if changed:
                    _write(data)
                return entry
        entry = _starter(ROUTER_INDEX_SPEC)
        entry["system_index"] = True
        entry["protected"] = True
        data["adapters"].append(entry)
        _write(data)
        return entry


def is_protected_index(entry_or_id):
    if isinstance(entry_or_id, dict):
        iid = entry_or_id.get("id") or entry_or_id.get("name")
        if entry_or_id.get("protected") or entry_or_id.get("system_index"):
            return True
    else:
        iid = entry_or_id
    return iid in PROTECTED_INDICES


def record_index_use(index_id):
    """Count a routed turn for index_id: hit_count += 1, last_used = now."""
    if not index_id or index_id == "router":
        return None
    ensure_index()
    with _LOCK:
        data = _read()
        for entry in data["adapters"]:
            if entry.get("id") == index_id or entry.get("name") == index_id:
                try:
                    entry["hit_count"] = int(entry.get("hit_count") or 0) + 1
                except (TypeError, ValueError):
                    entry["hit_count"] = 1
                entry["last_used"] = time.time()
                _write(data)
                return entry
    return None


def _stem_token(tok):
    tok = tok.lower()
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("es") and tok[-3] in "sxzho":
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _stem_tokens(index_id):
    parts = [p for p in re_split_tokens(index_id) if p]
    return set(_stem_token(p) for p in parts)


def re_split_tokens(text):
    out = []
    cur = ""
    for ch in str(text or "").lower():
        if ch.isalnum():
            cur += ch
        else:
            if cur:
                out.append(cur)
            cur = ""
    if cur:
        out.append(cur)
    return out


def _jaccard(a, b):
    if not a or not b:
        return 0.0
    return float(len(a & b)) / float(len(a | b))


def _entry_time(entry, key):
    v = entry.get(key)
    try:
        if v is not None:
            return float(v)
    except (TypeError, ValueError):
        pass
    return None


def _has_lora_file(entry):
    for key in ("path", "lora_path"):
        p = entry.get(key) or ""
        if p and os.path.isfile(os.path.expanduser(str(p))):
            return True
    p = os.path.join(INDEX_ROOT, "loras", (entry.get("id") or "") + ".gguf")
    return os.path.isfile(p)


def _example_lines(index_id):
    path = _examples_path(index_id)
    out = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                if line.strip():
                    out.append(line.rstrip("\n"))
    return out


def _mergeable(entry):
    return bool(entry.get("auto_created")) and not is_protected_index(entry)


def _move_routes(old, new):
    """What the router learned about an index that was merged now belongs to the one it went into. Caller holds _LOCK."""
    records, n = load_examples("router", excluded=True), 0
    for r in records:
        if isinstance(r, dict) and r.get("target_index") == old:
            r.update(target_index=new, ideal_reply=json.dumps({"index": new, "use_vision": bool(r.get("use_vision"))}), trained=False)
            n += 1
    if n:
        rewrite_examples("router", records)


def merge_similar_indices():
    """Merge near-duplicate auto-created indices into the larger/older survivor.

    Never touches protected indices or non-auto indices. Returns list of
    {"merged": loser, "into": survivor}.
    """
    ensure_index()
    merged = []
    with _LOCK:
        changed = True
        while changed:
            changed = False
            data = _read()
            autos = [e for e in data["adapters"] if _mergeable(e)]
            for i in range(len(autos)):
                for j in range(i + 1, len(autos)):
                    a, b = autos[i], autos[j]
                    ta, tb = _stem_tokens(a.get("id")), _stem_tokens(b.get("id"))
                    if not (ta == tb or _jaccard(ta, tb) >= 0.75):
                        continue
                    ca = _count_examples_unlocked(a.get("id"))
                    cb = _count_examples_unlocked(b.get("id"))
                    if ca != cb:
                        survivor, loser = (a, b) if ca > cb else (b, a)
                    else:
                        aa = _entry_time(a, "added") or 0.0
                        ab = _entry_time(b, "added") or 0.0
                        survivor, loser = (a, b) if aa <= ab else (b, a)
                    # Do not throw away a trained adapter on the loser.
                    if _has_lora_file(loser) and not _has_lora_file(survivor):
                        survivor, loser = loser, survivor
                    if _has_lora_file(loser):
                        continue
                    sid, lid = survivor.get("id"), loser.get("id")
                    dst = _examples_path(sid)
                    seen = set(_example_lines(sid))
                    os.makedirs(DATASETS_DIR, exist_ok=True)
                    with open(dst, "a") as f:
                        for line in _example_lines(lid):
                            if line not in seen:
                                f.write(line + "\n")
                                seen.add(line)
                    kws = _clean_keywords(list(survivor.get("keywords") or []) + list(loser.get("keywords") or [])
                                          + [lid])
                    survivor["keywords"] = kws[:24]
                    try:
                        survivor["hit_count"] = int(survivor.get("hit_count") or 0) + int(loser.get("hit_count") or 0)
                    except (TypeError, ValueError):
                        pass
                    try:
                        survivor["usage_count"] = int(survivor.get("usage_count") or 0) + int(loser.get("usage_count") or 0)
                    except (TypeError, ValueError):
                        pass
                    lu = max(_entry_time(survivor, "last_used") or 0.0, _entry_time(loser, "last_used") or 0.0)
                    if lu:
                        survivor["last_used"] = lu
                    data["adapters"] = [e for e in data["adapters"] if e is not loser]
                    if data.get("active") == lid:
                        data["active"] = sid
                    survivor["example_count"] = _count_examples_unlocked(sid)
                    _write(data)
                    _move_routes(lid, sid)
                    src = _examples_path(lid)
                    if os.path.exists(src):
                        arch = os.path.join(DATASETS_DIR, "archive")
                        os.makedirs(arch, exist_ok=True)
                        try:
                            os.replace(src, os.path.join(arch, lid + ".merged.jsonl"))
                        except OSError:
                            pass
                    merged.append({"merged": lid, "into": sid})
                    changed = True
                    break
                if changed:
                    break
    return merged


def _prune_age_days():
    try:
        return float(os.environ.get("AGENT_INDEX_PRUNE_DAYS", 14))
    except (TypeError, ValueError):
        return 14.0


def prune_stale_indices(max_age_days=None, min_examples=2, now=None):
    """Archive unused auto-created indices. Protected indices are never pruned."""
    if max_age_days is None:
        max_age_days = _prune_age_days()
    ensure_index()
    now = time.time() if now is None else float(now)
    pruned = []
    with _LOCK:
        data = _read()
        keep = []
        for entry in data["adapters"]:
            iid = entry.get("id")
            if not _mergeable(entry):
                keep.append(entry)
                continue
            try:
                hits = int(entry.get("hit_count") or 0)
            except (TypeError, ValueError):
                hits = 0
            try:
                hits += int(entry.get("usage_count") or 0)
            except (TypeError, ValueError):
                pass
            if hits > 0 or _has_lora_file(entry):
                keep.append(entry)
                continue
            if _count_examples_unlocked(iid) >= int(min_examples):
                keep.append(entry)
                continue
            stamps = [t for t in (_entry_time(entry, "last_used"), _entry_time(entry, "added")) if t]
            ref = max(stamps) if stamps else None
            if ref is None or (now - ref) < float(max_age_days) * 86400.0:
                keep.append(entry)
                continue
            if data.get("active") == iid:
                keep.append(entry)
                continue
            pruned.append(iid)
        if pruned:
            data["adapters"] = keep
            _write(data)
            arch = os.path.join(DATASETS_DIR, "archive")
            os.makedirs(arch, exist_ok=True)
            for iid in pruned:
                src = _examples_path(iid)
                if os.path.exists(src):
                    try:
                        os.replace(src, os.path.join(arch, iid + ".pruned.jsonl"))
                    except OSError:
                        pass
    return pruned


_LAST_MAINTENANCE = [0.0]


def idle_maintenance(now=None, interval_s=3600.0, force=False):
    """Throttled merge + prune pass (at most once per hour)."""
    now = time.time() if now is None else float(now)
    if not force and _LAST_MAINTENANCE[0] and now - _LAST_MAINTENANCE[0] < float(interval_s):
        return None
    _LAST_MAINTENANCE[0] = now
    out = {"merged": [], "pruned": []}
    try:
        ensure_router_index()
        out["merged"] = merge_similar_indices()
        out["pruned"] = prune_stale_indices(now=now)
    except Exception as e:
        out["error"] = str(e)
    return out
