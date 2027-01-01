#!/usr/bin/env python3
"""
Persistent conversation store for the TX1 local agent.

Conversations live on disk under <AGENT_WEIGHTS_ROOT>/conversations/
(on the TX1 that is ~/ssd-weights/conversations/). One JSON file per
conversation (<conv_id>.json), written atomically (.tmp + os.replace),
plus active.json holding the active conversation id.

Python 3.6 compatible. Stdlib only.
"""
import copy
import json
import os
import re
import threading
import time
import uuid

import weight_index

DEFAULT_TITLE = "New chat"
TITLE_MAX = 48
_ID_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")

# Assistant metadata copied onto saved assistant messages when present.
ASSISTANT_META_KEYS = ("seconds", 
    "source", "provider", "model", "index", "route_method", "weights", "lora_status",
    "context_messages", "overlays", "clear_overlay", "tool_used", "train_job_id",
    "auto_created_index", "auto_created_id", "auto_created_description", "error",
    "kind", "fix_mode", "fix_provider", "fix_note", "no_answer",
)

MODEL_ERROR = "Local model error: "

LOCK = threading.RLock()


def conversations_dir():
    root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or weight_index.INDEX_ROOT)
    return os.path.join(root, "conversations")


def _active_path():
    return os.path.join(conversations_dir(), "active.json")


def _conv_path(conv_id):
    return os.path.join(conversations_dir(), conv_id + ".json")


def valid_id(conv_id):
    return isinstance(conv_id, str) and bool(_ID_RE.match(conv_id)) and conv_id != "active"


def _ensure_dir():
    d = conversations_dir()
    if not os.path.isdir(d):
        os.makedirs(d)
    return d


def _atomic_write(path, obj):
    _ensure_dir()
    tmp = "%s.%s.tmp" % (path, uuid.uuid4().hex[:8])
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1, sort_keys=True)
        f.flush()
        try:
            os.fsync(f.fileno())
        except Exception:
            pass
    os.replace(tmp, path)


def _read_json(path):
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def _new_id():
    base = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    for _ in range(50):
        cid = "%s-%s" % (base, uuid.uuid4().hex[:4])
        if not os.path.exists(_conv_path(cid)):
            return cid
    return "%s-%s" % (base, uuid.uuid4().hex[:8])


def _new_msg_id():
    return "m-" + uuid.uuid4().hex[:10]


def clean_title(text, limit=TITLE_MAX):
    t = " ".join(str(text or "").split())
    if len(t) <= limit:
        return t
    cut = t[:limit]
    if " " in cut[limit // 2:]:
        cut = cut[:cut.rfind(" ")]
    return cut.rstrip(" ,.;:-") + "\u2026"


def _list_ids():
    d = conversations_dir()
    if not os.path.isdir(d):
        return []
    out = []
    for name in os.listdir(d):
        if name.endswith(".json") and name != "active.json":
            cid = name[:-5]
            if valid_id(cid):
                out.append(cid)
    return out


def _load(conv_id):
    if not valid_id(conv_id):
        return None
    data = _read_json(_conv_path(conv_id))
    if not isinstance(data, dict):
        return None
    data["id"] = conv_id
    if not isinstance(data.get("messages"), list):
        data["messages"] = []
    data.setdefault("title", DEFAULT_TITLE)
    data.setdefault("created_ts", 0.0)
    data.setdefault("updated_ts", data.get("created_ts", 0.0))
    data.setdefault("version", 1)
    return data


def _save(conv):
    conv["version"] = int(conv.get("version") or 0) + 1
    conv["updated_ts"] = time.time()
    _atomic_write(_conv_path(conv["id"]), conv)


def _read_active_id():
    data = _read_json(_active_path())
    if isinstance(data, dict):
        cid = data.get("active_id") or data.get("id")
        if valid_id(cid) and os.path.isfile(_conv_path(cid)):
            return cid
    return None


def _write_active_id(conv_id):
    _atomic_write(_active_path(), {"active_id": conv_id, "ts": time.time()})


def _all_sorted():
    convs = []
    for cid in _list_ids():
        c = _load(cid)
        if c is not None:
            convs.append(c)
    convs.sort(key=lambda c: (float(c.get("updated_ts") or 0), c["id"]), reverse=True)
    return convs


def _create(title=None, activate=True):
    now = time.time()
    cid = _new_id()
    t = clean_title(title, 80) if title and str(title).strip() else DEFAULT_TITLE
    conv = {
        "id": cid,
        "title": t or DEFAULT_TITLE,
        "created_ts": now,
        "updated_ts": now,
        "version": 1,
        "messages": [],
    }
    _atomic_write(_conv_path(cid), conv)
    if activate:
        _write_active_id(cid)
    return conv


def ensure_active():
    """Return the active conversation, creating or recovering one if needed."""
    with LOCK:
        cid = _read_active_id()
        if cid:
            conv = _load(cid)
            if conv is not None:
                return conv
        convs = _all_sorted()
        if convs:
            _write_active_id(convs[0]["id"])
            return convs[0]
        return _create()


def active_id():
    return ensure_active()["id"]


def get(conv_id=None):
    with LOCK:
        if not conv_id:
            return ensure_active()
        return _load(conv_id)


def resolve(conv_id=None):
    """Conversation for conv_id, or the active one when conv_id is empty.

    Returns None if conv_id is given but unknown.
    """
    with LOCK:
        if conv_id:
            return _load(str(conv_id))
        return ensure_active()


def _summary(c, active):
    msgs = c.get("messages") or []
    preview = ""
    for m in reversed(msgs):
        if isinstance(m, dict) and m.get("content"):
            preview = " ".join(str(m.get("content")).split())[:80]
            break
    return {
        "id": c["id"],
        "title": c.get("title") or DEFAULT_TITLE,
        "created_ts": c.get("created_ts"),
        "updated_ts": c.get("updated_ts"),
        "message_count": len(msgs),
        "preview": preview,
        "version": int(c.get("version") or 0),
        "active": c["id"] == active,
    }


def list_conversations():
    with LOCK:
        active = ensure_active()["id"]
        return [_summary(c, active) for c in _all_sorted()]


def create(title=None):
    with LOCK:
        ensure_active()
        return _create(title=title, activate=True)


def select(conv_id):
    with LOCK:
        conv = _load(str(conv_id or ""))
        if conv is None:
            return None
        if _read_active_id() != conv["id"]:
            _write_active_id(conv["id"])
        return conv


def rename(conv_id, title):
    with LOCK:
        conv = _load(str(conv_id or "")) if conv_id else ensure_active()
        if conv is None:
            return None
        t = clean_title(title, 80)
        conv["title"] = t or DEFAULT_TITLE
        _save(conv)
        return conv


def delete(conv_id):
    """Delete a conversation. Returns (deleted, active_conversation)."""
    with LOCK:
        cid = str(conv_id or "")
        if not valid_id(cid) or not os.path.isfile(_conv_path(cid)):
            return False, ensure_active()
        was_active = _read_active_id() == cid
        try:
            os.remove(_conv_path(cid))
        except OSError:
            return False, ensure_active()
        if was_active:
            convs = _all_sorted()
            if convs:
                _write_active_id(convs[0]["id"])
                return True, convs[0]
            return True, _create()
        return True, ensure_active()


def clear_messages(conv_id=None):
    with LOCK:
        conv = _load(str(conv_id)) if conv_id else ensure_active()
        if conv is None:
            return None
        conv["messages"] = []
        _save(conv)
        return conv


def _provider_from_source(source):
    s = str(source or "")
    if s.startswith("grok"):
        return "grok"
    if s.startswith("claude"):
        return "claude"
    if s.startswith("local"):
        return "local"
    return s or None


def assistant_meta(result):
    meta = {}
    if not isinstance(result, dict):
        return meta
    for k in ASSISTANT_META_KEYS:
        if k in result and result.get(k) is not None:
            meta[k] = copy.deepcopy(result.get(k))
    if "provider" not in meta and result.get("source"):
        meta["provider"] = _provider_from_source(result.get("source"))
    if "lora_status" not in meta and result.get("weights"):
        meta["lora_status"] = result.get("weights")
    return meta


GUESS = " (That is my guess from the picture, and I am often wrong about pictures.)"
UNCHECKED = " (I found nothing to check that with, and I often get facts wrong.)"
UNSEEN = " (I had no picture for that, so I didn't see it.)"


def plain(text):
    """An answer without the remark that it is a guess, for the model and its training."""
    t = str(text or "")
    for end in (GUESS, UNCHECKED, UNSEEN):
        if t.endswith(end):
            t = t[:-len(end)]
    return t


def _strip_prefix(text):
    t = str(text or "").strip()
    low = t.lower()
    for p in ("/grok", "/claude"):
        if low.startswith(p):
            return t[len(p):].strip()
    return t


def append_turn(conv_id, user_text, result, user_index=None, heard=None, no_training=False):
    """Append a user message and the assistant reply. Returns (conv, user_msg, bot_msg)."""
    with LOCK:
        conv = _load(conv_id) if conv_id else ensure_active()
        if conv is None:
            return None, None, None
        now = time.time()
        idx = result.get("index") if isinstance(result, dict) else None
        umsg = {
            "id": _new_msg_id(),
            "role": "user",
            "content": str(user_text or ""),
            "ts": now,
            "index": idx if idx is not None else user_index,
        }
        if heard:
            umsg["heard"] = str(heard)[:500]      # spoken; what the microphone picked up
        if no_training:
            umsg["no_training"] = True
        if isinstance(result, dict) and result.get("no_answer"):
            umsg["no_answer"] = True              # see not_yet.py
        bmsg = {
            "id": _new_msg_id(),
            "role": "assistant",
            "content": str((result or {}).get("reply") or ""),
            "ts": time.time(),
            "index": idx,
            "rating": None,
        }
        bmsg.update(assistant_meta(result))
        conv["messages"].append(umsg)
        conv["messages"].append(bmsg)
        if (conv.get("title") or DEFAULT_TITLE) == DEFAULT_TITLE:
            t = clean_title(_strip_prefix(user_text))
            if t:
                conv["title"] = t
        _save(conv)
        return conv, umsg, bmsg


def append_assistant(conv_id, content, meta=None):
    with LOCK:
        conv = _load(conv_id) if conv_id else ensure_active()
        if conv is None:
            return None, None
        msg = {
            "id": _new_msg_id(),
            "role": "assistant",
            "content": str(content or ""),
            "ts": time.time(),
            "rating": None,
        }
        if isinstance(meta, dict):
            for k, v in meta.items():
                if k not in ("id", "role", "content", "ts") and v is not None:
                    msg[k] = copy.deepcopy(v)
        conv["messages"].append(msg)
        _save(conv)
        return conv, msg


def update_message(conv_id, message_id, fields):
    with LOCK:
        conv = _load(conv_id) if conv_id else ensure_active()
        if conv is None:
            return None, None
        for m in conv["messages"]:
            if isinstance(m, dict) and m.get("id") == message_id:
                for k, v in fields.items():
                    m[k] = v
                _save(conv)
                return conv, m
        return conv, None


def turn_of(conv_id, message_id):
    """(user message, reply or None) for the id of either one."""
    with LOCK:
        conv = _load(conv_id) if conv_id else ensure_active()
        user = None
        msgs = (conv or {}).get("messages") or []
        for i, m in enumerate(msgs):
            if m.get("role") == "user":
                user = m
            if m.get("id") == message_id and user is not None:
                if m is user:
                    nxt = msgs[i + 1] if i + 1 < len(msgs) else {}
                    return user, nxt if nxt.get("role") == "assistant" else None
                return user, m
    return None, None


def find_assistant_message(conv_id=None, message_id=None, response=None, prompt=None):
    """Locate an assistant message by id, else by matching reply (and prompt) text.

    Returns (conv, message) or (conv, None).
    """
    with LOCK:
        if conv_id:
            candidates = [_load(str(conv_id))]
        else:
            act = ensure_active()
            candidates = [act] + [c for c in _all_sorted() if c["id"] != act["id"]]
        candidates = [c for c in candidates if c is not None]
        if message_id:
            for c in candidates:
                for m in c["messages"]:
                    if isinstance(m, dict) and m.get("id") == message_id:
                        return c, m
            return (candidates[0] if candidates else None), None
        resp = plain(response).strip()
        if not resp:
            return (candidates[0] if candidates else None), None
        prm = _strip_prefix(prompt) if prompt else ""
        for c in candidates:
            msgs = c["messages"]
            for i in range(len(msgs) - 1, -1, -1):
                m = msgs[i]
                if not isinstance(m, dict) or m.get("role") != "assistant":
                    continue
                if plain(m.get("content")).strip() != resp:
                    continue
                if prm:
                    prev_user = ""
                    for j in range(i - 1, -1, -1):
                        if isinstance(msgs[j], dict) and msgs[j].get("role") == "user":
                            prev_user = _strip_prefix(msgs[j].get("content"))
                            break
                    if prev_user and prev_user != prm:
                        continue
                return c, m
        return (candidates[0] if candidates else None), None


def rate_message(conv_id, message_id, rating, feedback_id=None):
    fields = {"rating": rating}
    if feedback_id:
        fields["feedback_id"] = feedback_id
    return update_message(conv_id, message_id, fields)


def correct_message(conv_id, message_id, text, by):
    """The right answer to a reply. The model reads it in place of the wrong one from now on, also where he said the same
    to the same question before. by: "you", or the name of the API. Returns (conv, message)."""
    with LOCK:
        conv = _load(conv_id) if conv_id else ensure_active()
        asked, turns, target = "", [], None
        for m in (conv or {}).get("messages") or []:
            if m.get("role") == "user":
                asked = " ".join(str(m.get("content") or "").lower().split()).rstrip("?.! ")
            elif m.get("role") == "assistant":
                turns.append((asked, str(m.get("content") or "").strip(), m))
                target = turns[-1] if m.get("id") == message_id else target
        if target is None:
            return conv, None
        for t in turns:
            if t[:2] == target[:2] or target[2].get("in_place") and t[2].get("corrected") == target[1]:      # or it was put right by an API, wrongly
                t[2].update(corrected=str(text).strip(), corrected_by=by, trained=None)
        _save(conv)
        return conv, target[2]


def _useless(m):
    """A reply that the model shall not read: none at all, an error, or one that was rated Bad and has no right answer yet."""
    return bool(m.get("no_answer") or str(m.get("content") or "").startswith(MODEL_ERROR) or m.get("rating") == "bad" and not m.get("corrected"))


def history_for_model(conv_id=None, max_turns=200):
    """[{"role", "content", "text", "index", "ts"}] for agent_router / pack_history(). Without questions that got no useful
    answer, and with what a person or an API put right in place of what he said."""
    with LOCK:
        conv = _load(str(conv_id)) if conv_id else ensure_active()
        if conv is None:
            return []
        out = []
        for m in conv.get("messages") or []:
            if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
                continue
            txt = str(m.get("content") or "")
            if m["role"] == "assistant":
                if _useless(m):
                    if out and out[-1]["role"] == "user" and not m.get("no_answer"):
                        out.pop()                   # its question
                    continue
                if m.get("kind") == "fix" and (m.get("fix_mode") != "output" or m.get("in_place")):
                    continue                        # news about his training, or the right answer that stands in the place of the wrong one
                txt = str(m.get("corrected") or txt)
            if not txt.strip() or m.get("no_answer"):
                continue
            out.append({"role": m["role"], "content": txt, "text": txt,
                        "index": m.get("index"), "ts": m.get("ts")})
        if max_turns and len(out) > int(max_turns):
            out = out[-int(max_turns):]
        return out


def status_fields():
    with LOCK:
        conv = ensure_active()
        return {
            "active_conversation_id": conv["id"],
            "active_conversation_title": conv.get("title") or DEFAULT_TITLE,
            "conversation_version": int(conv.get("version") or 0),
            "conversation_count": len(_list_ids()),
        }
