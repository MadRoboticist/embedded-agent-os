#!/usr/bin/env python3
"""
On-device LoRA weight training for the TX1 agent.

Real training: jetson-native/lora/tx1_lora_train.cpp (installed as
/usr/local/bin/tx1-lora-train by setup_lora_trainer.sh) reads the base GGUF,
starts from the index's current LoRA if one exists, runs AdamW on the LoRA
A/B matrices with cross-entropy on the assistant tokens, and writes a
b5488-compatible LoRA GGUF.

llama-server b5488 loads LoRA files only at startup (POST /lora-adapters can
only change the scale of adapters that were loaded with --lora), so after a
new adapter is written llama-server loads it while it runs (lora_cache.py), or
this module restarts llama-server using the launch
script that start_agent.sh records in <weights>/llama_launch.sh.

Python 3.6 compatible. Stdlib only.
"""
import os
import random
import re
import math
import sys
import hashlib
import json
import time
import shutil
import signal
import threading
import subprocess
import uuid
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import motion_priority
import lora_cache
import weight_index

INDEX_ROOT = weight_index.INDEX_ROOT
LORAS_DIR = os.path.join(INDEX_ROOT, "loras")
TRAIN_DIR = os.path.join(INDEX_ROOT, "training")
LAUNCH_SCRIPT = os.path.join(INDEX_ROOT, "llama_launch.sh")
SERVER_PID_FILE = os.path.join(INDEX_ROOT, "llama_server.pid")

TRAIN_LOCK = threading.RLock()
_JOBS = {}
KEEP_JOBS = 40
_JOB_SEQ = [0]
_ACTIVE_JOB = [None]

# Set by cancel_all_processes() when the agent is shutting down (Exit button,
# SIGINT/SIGTERM). Training checks it so it never installs partial weights or
# restarts llama-server after a shutdown was requested.
_SHUTDOWN_EVENT = threading.Event()
_PROC_LOCK = threading.Lock()
_TRAINER_PROCS = []   # live tx1-lora-train Popen objects started by this process
_EMBED_PROCS = []     # live tx1-img-embed Popen objects started by this process

DEFAULTS = {
    "rank": 8,
    "alpha": 8.0,
    "lr": 3e-4,
    "steps": 24,
}


def _env_int(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _num(x):
    try:
        if x is None:
            return None
        v = float(x)
        if v < 0 and v == -1.0:
            return None
        return v
    except (TypeError, ValueError):
        return None


def training_data_info(samples):
    """Classify a built sample batch as text-only, images-only, or mixed."""
    samples = list(samples or [])
    total = len(samples)
    visual = sum(1 for sm in samples if isinstance(sm, dict) and sm.get("image_emb"))
    if total > 0 and visual == total:
        mode = "images"
    elif visual == 0:
        mode = "text"
    else:
        mode = "mixed"
    return {"visual_samples": visual, "total_samples": total, "data_mode": mode}


def average_step_seconds(elapsed, step):
    """Average seconds per completed optimizer step, or None before step 1."""
    try:
        step = int(step or 0)
    except (TypeError, ValueError):
        step = 0
    if step <= 0 or elapsed is None:
        return None
    try:
        elapsed = max(0.0, float(elapsed))
    except (TypeError, ValueError):
        return None
    return round(elapsed / float(step), 1)


def record_progress(job, pr, hp=None, num_samples=None, elapsed=None):
    """Copy trainer progress into the job, with a Python fallback for older binaries.

    New tx1-lora-train writes sample_idx/num_samples/pass/pass_avg/pass1_avg/
    grad_norm/lr/rank/alpha/elapsed_s. Old binaries only write step/steps/loss/
    loss_start; then pass number, pass average and history are computed here.
    """
    if not job or not isinstance(pr, dict):
        return
    hp = hp or {}
    try:
        step = int(pr.get("step") or 0)
    except (TypeError, ValueError):
        step = 0
    loss = _num(pr.get("loss"))
    n = pr.get("num_samples") or num_samples or job.get("num_samples")
    try:
        n = int(n) if n else None
    except (TypeError, ValueError):
        n = None
    with TRAIN_LOCK:
        hist = list(job.get("loss_history") or [])
        if step and (not hist or hist[-1].get("step") != step) and loss is not None:
            if pr.get("sample_idx") is not None:
                sample_idx = int(pr.get("sample_idx"))
                pass_num = int(pr.get("pass") or 1)
            elif n:
                sample_idx = ((step - 1) % n) + 1
                pass_num = ((step - 1) // n) + 1
            else:
                sample_idx = step
                pass_num = 1
            if pr.get("pass_avg") is not None:
                pass_avg = _num(pr.get("pass_avg"))
            else:
                same = [h["loss"] for h in hist if h.get("pass") == pass_num] + [loss]
                pass_avg = sum(same) / float(len(same))
            entry = {"step": step, "loss": loss, "sample_idx": sample_idx, "pass": pass_num,
                     "pass_avg": round(pass_avg, 5) if pass_avg is not None else None,
                     "grad_norm": _num(pr.get("grad_norm"))}
            hist.append(entry)
            if len(hist) > 400:
                hist = hist[-400:]
            job["loss_history"] = hist
            job["sample_idx"] = sample_idx
            job["pass_num"] = pass_num
            job["pass_avg"] = entry["pass_avg"]
        if n:
            job["num_samples"] = n
        p1 = _num(pr.get("pass1_avg"))
        if p1 is None:
            first = [h["loss"] for h in hist if h.get("pass") == 1]
            if first and n and len(first) >= n:
                p1 = sum(first) / float(len(first))
            elif first and job.get("pass_num") == 1:
                p1 = sum(first) / float(len(first))
        if p1 is not None:
            job["pass1_avg"] = round(p1, 5)
        pp = _num(pr.get("prev_pass_avg"))
        if pp is not None:
            job["prev_pass_avg"] = round(pp, 5)
        if pr.get("grad_norm") is not None:
            job["grad_norm"] = _num(pr.get("grad_norm"))
        job["lr"] = _num(pr.get("lr")) if pr.get("lr") is not None else hp.get("lr", job.get("lr"))
        job["rank"] = pr.get("rank", hp.get("rank", job.get("rank")))
        job["alpha"] = pr.get("alpha", hp.get("alpha", job.get("alpha")))
        job["step"] = step or job.get("step", 0)
        job["steps"] = pr.get("steps", job.get("steps", 0))
        if pr.get("accum") is not None:
            job["accum"] = pr.get("accum")
        if loss is not None:
            job["loss"] = loss
        if pr.get("loss_start") is not None:
            job["loss_start"] = pr.get("loss_start")
        if elapsed is not None:
            job["elapsed_s"] = elapsed


def last_done_job():
    """Summary of the most recently finished/failed/canceled job, or None."""
    with TRAIN_LOCK:
        best = None
        for j in _JOBS.values():
            if j.get("state") in ("done", "error", "failed", "canceled"):
                if best is None or (j.get("finished_ts") or 0) >= (best.get("finished_ts") or 0):
                    best = j
        if best is None:
            return None
        keys = ("job_id", "kind", "provider", "index", "state", "message", "step", "steps", "loss",
                "loss_start", "loss_history", "sample_idx", "num_samples", "pass_num", "pass_avg",
                "pass1_avg", "prev_pass_avg", "grad_norm", "lr", "rank", "alpha", "started", "finished",
                "error", "resumes", "source", "zoom_retry", "crop_box", "accum", "passes",
                "visual_samples", "total_samples", "data_mode", "avg_step_s", "exam")
        out = dict((k, best.get(k)) for k in keys)
        try:
            end = best.get("finished_ts") or time.time()
            out["elapsed_s"] = int(max(0, end - float(best.get("started_ts") or end)))
        except (TypeError, ValueError):
            out["elapsed_s"] = 0
        res = best.get("result")
        if isinstance(res, dict):
            tr = res.get("training") if isinstance(res.get("training"), dict) else res
            out["loss_end"] = tr.get("loss_end")
            out["samples"] = tr.get("samples")
        return out


def auto_train_every():
    # Off by default: rating Good/Bad must never silently hog the TX1 CPU.
    # Opt in with AGENT_AUTO_TRAIN_EVERY=5 (or any positive count).
    return _env_int("AGENT_AUTO_TRAIN_EVERY", 0)


_REBUILT = [False]


def rebuild_if_changed(job=None):
    """Build the trainer and the picture encoder again when an update changed them. Once per start, whether it works or not, and only in a job: it takes minutes."""
    here, binary = os.path.join(HERE, "lora"), img_embed_binary()
    if not job or _REBUILT[0] or binary not in (os.path.join(here, "tx1-img-embed"), "/usr/local/bin/tx1-img-embed"):
        return
    _REBUILT[0] = True
    try:
        have = hashlib.sha256()
        for name in ("tx1_lora_train.cpp", "tx1_img_embed.cpp"):
            with open(os.path.join(here, name), "rb") as f:
                have.update(f.read())
        try:
            with open(os.path.join(here, ".built")) as f:
                if f.read().strip() == have.hexdigest():
                    return
        except (OSError, IOError):
            pass
        if job:
            update_job(job, message="Getting ready, no training yet: building the new trainer, a few minutes...")
        print("[train] the trainer has changed, building it")
        log = os.path.join(TRAIN_DIR, "build.log")
        os.makedirs(TRAIN_DIR, exist_ok=True)
        with open(log, "wb") as f:
            code = subprocess.call(["nice", "-n", "19", "bash", os.path.join(HERE, "setup_lora_trainer.sh")], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, timeout=1800)
        _TRAINER_FLAG_CACHE.clear()
        print("[train] building ended with %s, see %s" % (code, log))
    except (OSError, IOError, subprocess.SubprocessError) as e:
        print("[train] the trainer could not be built: %s" % e)


def trainer_binary():
    cand = os.environ.get("TX1_LORA_TRAIN")
    if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
        return cand
    found = None
    for p in os.environ.get("PATH", "").split(os.pathsep):
        f = os.path.join(p, "tx1-lora-train")
        if os.path.isfile(f) and os.access(f, os.X_OK):
            found = f
            break
    local = os.path.join(HERE, "lora", "tx1-lora-train")
    if found and not (os.path.isfile(local) and os.access(local, os.X_OK) and os.path.getmtime(local) > os.path.getmtime(found) + 60):
        return found
    if os.path.isfile(local) and os.access(local, os.X_OK):
        return local
    return None


def img_embed_binary():
    env = os.environ.get("AGENT_IMG_EMBED_BIN")
    cands = [env] if env else []
    cands += [
        os.path.join(HERE, "lora", "tx1-img-embed"),
        "/usr/local/bin/tx1-img-embed",
    ]
    for p in cands:
        if p and os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def mmproj_path():
    env = os.environ.get("AGENT_MMPROJ_MODEL")
    if env and os.path.isfile(env):
        return env
    models_dir = os.path.join(INDEX_ROOT, "models")
    if os.path.isdir(models_dir):
        files = sorted(f for f in os.listdir(models_dir) if f.endswith(".gguf") and "mmproj" in f.lower())
        if files:
            return os.path.join(models_dir, files[0])
    return None


def base_model_path():
    env = os.environ.get("AGENT_BASE_MODEL")
    if env and os.path.isfile(os.path.expanduser(env)):
        return os.path.expanduser(env)
    models = os.path.join(INDEX_ROOT, "models")
    try:
        names = sorted(os.listdir(models))
    except OSError:
        names = []
    for n in names:
        if n.startswith("SmolVLM-500M-Instruct") and n.endswith(".gguf") and not n.startswith("mmproj"):
            return os.path.join(models, n)
    for n in names:
        if n.endswith(".gguf") and not n.startswith("mmproj"):
            return os.path.join(models, n)
    return None


def lora_path_for(index_id):
    return os.path.join(LORAS_DIR, weight_index._slug(index_id or "general") + ".gguf")


def current_lora(index_id):
    """The index's current LoRA file, if it exists."""
    entry = weight_index.get_index(index_id) or {}
    for key in ("path", "lora_path"):
        p = entry.get(key) or ""
        if p:
            p = os.path.expanduser(p)
            if os.path.isfile(p):
                return p
    p = lora_path_for(index_id)
    if os.path.isfile(p):
        return p
    return None


# ------------------------------------------------------------------ dataset -> pairs

def own_guess(rec):
    """Whether he labelled this example himself, as idle learning did with his own camera pictures."""
    return str(rec.get("source") or "").startswith("camera_crop")


def _loose_web_label(rec):
    """Whether this is from when every picture a search found was labelled as the topic, and files were reused."""
    return str(rec.get("source") or "").startswith("web_image") and bool(
        re.match(r"img_\d+\.", os.path.basename(rec.get("image_emb") or rec.get("image_path") or "")))


def training_pairs(index_id, limit=64):
    """Turn logged records into (prompt, ideal_reply) training pairs.

    good            -> the reply that was rated good
    correction      -> the user's correction
    teacher_correction (Fix output) -> corrected_reply
    fix_model batch -> ideal_reply
    api_answer      -> what an API answered when it was asked, unless that was rated or corrected
    Plain chat logs and 'bad' ratings are not targets.
    """
    if index_id == "router":
        try:
            import agent_router
            return agent_router.router_training_pairs(limit=limit)
        except Exception:
            pass
    pairs = []
    seen = set()
    camera = index_id != "vision_overlay" and "camera" in ((weight_index.get_index(index_id) or {}).get("tools") or [])
    records = weight_index.load_examples(index_id)
    judged = set(((r.get("prompt") or "").strip(), (r.get("response") or r.get("bad_reply") or "").strip()) for r in records
                 if r.get("type") in ("good", "bad", "correction", "teacher_correction"))
    # The last word on an answer counts: rated Good by mistake and then Bad is Bad. Two answers with the same words
    # about different pictures are told apart by their message.
    words = lambda r, k: ((r.get("prompt") or "").strip(), (r.get(k) or "").strip())
    last = {}
    for n, r in enumerate(records):
        if r.get("type") in ("good", "bad"):
            last[r.get("message_id") or words(r, "response")] = (n, r["type"])
            if r["type"] == "bad":
                last["bad", words(r, "response")] = (n, "bad")
    for n, r in enumerate(records):
        prompt = (r.get("prompt") or "").strip()
        if not prompt:
            continue
        kind = r.get("type")
        if kind == "api_answer" and (prompt, (r.get("response") or "").strip()) in judged:
            continue      # what the operator said about it counts instead
        if kind == "good" and last.get(r.get("message_id") or words(r, "response"), (n,))[0] != n:
            continue
        if kind in ("correction", "teacher_correction") and last.get(("bad", words(r, "correction" if r.get("correction") else "corrected_reply")), (-1,))[0] > n:
            continue      # the correction was rated Bad as well
        if own_guess(r) or _loose_web_label(r):
            continue
        target = ""
        if kind == "good":
            target = r.get("response") or ""
        elif kind in ("correction", "teacher_correction"):
            target = r.get("correction") or r.get("corrected_reply") or ""
        elif kind in ("fix_model_example", "web_learn_example", "router_example", "drive_example", "api_answer"):
            target = r.get("ideal_reply") or r.get("response") or ""
        target = (target or "").strip()
        if not target:
            continue
        img_emb = (r.get("image_emb") or "").strip()
        if kind == "drive_example":
            embs = r.get("image_embs") or []      # means nothing without its camera views
            if embs and all(os.path.isfile(f) for f in embs):
                pairs.append({"prompt": prompt, "reply": target, "source": "driving", "image_embs": embs})
            continue
        img = (r.get("image_path") or "").strip()
        img = img if os.path.isfile(img) else ""
        if not os.path.isfile(img_emb):
            img_emb = _emb_path(img) if img and os.path.isfile(_emb_path(img)) else ""
        if camera and not img and not img_emb and kind in ("good", "correction", "teacher_correction", "fix_model_example", "api_answer"):
            continue      # a description without its picture teaches him to say it whatever he sees
        key = (prompt, target, img_emb or img)
        if key in seen:
            continue
        seen.add(key)
        item = {"prompt": prompt, "reply": target, "source": r.get("source") or kind, "kind": kind}
        if r.get("topic"):
            item["topic"] = r["topic"]
        if img_emb and os.path.isfile(img_emb):
            item["image_emb"] = img_emb
        elif img and camera:
            item["image_path"] = img
        pairs.append(item)
    return pairs[-limit:]


def _emb_path(image_path):
    return os.path.splitext(image_path)[0] + ".emb.bin"


def whole_picture(emb):
    """Whether this file holds an encoded picture, and not what was left of one when the power went."""
    row = 4 * EMB_WIDTH
    try:
        size = os.path.getsize(emb)
        if not size or size % row:
            return False
        with open(emb, "rb") as f:
            f.seek(size - row)
            return any(bytearray(f.read(row)))
    except (OSError, IOError):
        return False


def mend_pictures(pairs, job=None):
    """One damaged file would end the whole training. It is made anew from its photo, and if that can't be, only its lessons are left out."""
    import web_trainer
    state, out = {}, []
    for p in pairs:
        for emb in _picture_files(p):
            if emb in state or stop_requested(job):
                continue
            state[emb] = whole_picture(emb)
            photo = next((f for f in (emb[:-len(".emb.bin")] + e for e in (".jpg", ".jpeg", ".png", ".webp")) if os.path.isfile(f)), None)
            if not state[emb] and photo:
                print("[train] %s is damaged, made anew" % emb)
                state[emb] = bool(web_trainer.encode_image_embedding(photo, out_path=emb, job=job).get("ok")) and whole_picture(emb)
            if not state[emb]:
                print("[train] %s is damaged and can't be made anew, its lessons are left out" % emb)
        if all(state.get(e) for e in _picture_files(p)):
            out.append(p)
    return out


def embed_pictures(pairs, job=None):
    """Encode the pictures that have not been yet. A pair whose picture can't be encoded is left out."""
    if not (img_embed_binary() and mmproj_path()):
        return pairs
    import web_trainer
    out, failed = [], set()
    for p in pairs:
        img = p.get("image_path")
        if not img or p.get("image_emb"):
            out.append(p)
            continue
        emb = _emb_path(img)
        if not whole_picture(emb) and img not in failed:
            if job:
                update_job(job, message="Encoding the pictures...")
            res = web_trainer.encode_image_embedding(img, out_path=emb + ".tmp", job=job)
            if stop_requested(job):
                break
            if res.get("ok"):
                os.replace(emb + ".tmp", emb)
            else:
                failed.add(img)
                print("[train] can't encode %s: %s" % (img, res.get("error")))
        if whole_picture(emb):
            out.append(dict(p, image_emb=emb))
    return out


def usable_example_count(index_id):
    return len(training_pairs(index_id, limit=100000))


# ------------------------------------------------------------------ chat formatting

def _role(role):
    role = role or "user"
    return role[:1].upper() + role[1:].lower()


def format_chat(system, prompt, reply=None):
    """The text llama-server builds from a chat (llama-chat.cpp, SMOLVLM). Lessons must look the same,
    or he learns to answer in a setting he is never asked in."""
    text = "<|im_start|>" + (system + "\n\n" if system else "") + "User: " + prompt.strip() + "<end_of_utterance>\nAssistant:"
    return text if reply is None else text + " " + reply.strip() + "<end_of_utterance>"


# What llama-server (mtmd.cpp, IDEFICS3) puts around each picture. A line break follows each one.
PICTURE = ("<fake_token_around_image><global-img>", "<fake_token_around_image>\n")
PICTURE_TOKEN = -1      # in a sample with several pictures, one for each row of their embeddings


def tokenize(text, base_url=None, timeout=30):
    base = (base_url or weight_index.LLAMA_URL).rstrip("/")
    body = json.dumps({"content": text, "add_special": False}).encode("utf-8")
    req = urllib.request.Request(base + "/tokenize", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8", "replace"))
    toks = data.get("tokens") if isinstance(data, dict) else None
    if not isinstance(toks, list):
        raise RuntimeError("llama-server /tokenize returned no tokens")
    return [int(t) for t in toks]


def train_max_tokens(index_id):
    """Longest training sample, picture included. The router needs more for its list of skills, the camera for the picture."""
    n = _env_int("AGENT_TRAIN_MAX_TOKENS", 192)
    if index_id == "driving":
        n = max(n, 384)             # several pictures, and what the other sensors say
    if index_id == "router":
        return max(n, _env_int("AGENT_ROUTER_TRAIN_MAX_TOKENS", 384))      # most of it is the list, which the trainer works out once
    return max(n, 256) if "camera" in ((weight_index.get_index(index_id) or {}).get("tools") or []) else n


ROUTER_ROOM = 90        # tokens for the question and its answer, after the list of skills


def _skill_lists(size, max_tokens):
    """The lists of skills that the lessons of the router begin with, each as [index ids]. Normally there is one, the same as
    in the chat, so the trainer works it out once for many lessons. The list grows with every new index. When it doesn't fit any
    more, there are several that overlap, and every skill is in at least one."""
    import agent_router
    catalog = agent_router.catalog_lines()
    room = max_tokens - ROUTER_ROOM - size(agent_router.router_training_prefix("", ""))
    if size("\n".join(line for _i, line in catalog)) <= room:
        return [[i for i, _l in catalog]], dict(catalog)
    lines = dict((i, line[:160]) for i, line in catalog)
    ids, costs = [i for i, _l in catalog], dict((i, size(line + "\n")) for i, line in lines.items())
    random.Random(1).shuffle(ids)
    lists, at = [], 0
    while at < len(ids):
        chosen, left, k = [], room, 0
        while k < len(ids) and (not chosen or costs[ids[(at + k) % len(ids)]] <= left):
            chosen.append(ids[(at + k) % len(ids)])
            left -= costs[chosen[-1]]
            k += 1
        lists.append([i for i, _l in catalog if i in chosen])
        at += max(1, k // 2)            # half of them are in the next list too, among others
    return lists, lines


def build_router_samples(pairs, base_url=None, max_tokens=256):
    """Samples that end in the name of the right skill. The rest of the answer is the same for every skill or follows from it:
    with it in the lesson, nearly all of the loss would be about what he knows anyway."""
    import agent_router
    sizes = {}

    def size(text):
        if text not in sizes:
            sizes[text] = len(tokenize(text, base_url))
        return sizes[text]
    lists, lines = _skill_lists(size, max_tokens)
    samples = []
    for p in pairs:
        target = p.get("target_index")
        if not target:
            try:
                target = json.loads(p["reply"]).get("index")
            except (ValueError, AttributeError):
                target = None
        if target not in lines:
            continue                    # that index is gone
        prompt = " ".join(p["prompt"].split())[:240]
        before, name = ' {"index": "', target + '"'
        listed = "\n".join(lines[i] for i in random.Random(prompt).choice([x for x in lists if target in x]))
        pre = agent_router.router_training_prefix(prompt, listed)
        pt, ft = tokenize(pre + before, base_url), tokenize(pre + before + name, base_url)
        if len(ft) > max_tokens:
            continue
        loss_from = 0
        while loss_from < min(len(pt), len(ft)) and pt[loss_from] == ft[loss_from]:
            loss_from += 1
        loss_from = max(1, loss_from)
        head = "<|im_start|>" + agent_router.router_system_prompt(listed)
        samples.append({"tokens": ft, "loss_from": loss_from, "sys_len": min(size(head), max(1, loss_from - 1))})
    return samples


EMB_WIDTH = 960       # numbers per picture token in SmolVLM-500M


def _picture_files(p):
    return p.get("image_embs") or ([p["image_emb"]] if os.path.isfile(p.get("image_emb") or "") else [])


def build_samples(index_id, pairs, base_url=None, max_tokens=256):
    if index_id == "router":
        return build_router_samples(pairs, base_url, max_tokens)
    entry = weight_index.get_index(index_id) or {}
    system = entry.get("system_prompt") or ""
    pre = format_chat(system, "")
    intro = pre[:pre.rindex("User: ") + len("User: ")]
    try:
        sys_len = len(tokenize(intro, base_url))
    except Exception:
        sys_len = 1
    samples = []
    for p in pairs:
        embs = _picture_files(p)
        head, picture_rows, pre, full = [], 0, format_chat(system, p["prompt"]), format_chat(system, p["prompt"], p["reply"])
        if embs:
            # The server turns the text between two pictures into tokens on its own, so do the same.
            text = intro
            for emb in embs:
                rows = os.path.getsize(emb) // (4 * EMB_WIDTH)
                head += tokenize(text + PICTURE[0], base_url) + ([PICTURE_TOKEN] * rows if len(embs) > 1 else [])
                text, picture_rows = PICTURE[1], picture_rows + rows
            pre, full = text + pre[len(intro):], text + full[len(intro):]
        pt = tokenize(pre, base_url)
        ft = tokenize(full, base_url)
        if ft[:len(pt)] == pt:
            loss_from = len(pt)
        else:
            # Token boundary merged across the split: train on the common prefix length.
            n = 0
            while n < len(pt) and n < len(ft) and pt[n] == ft[n]:
                n += 1
            loss_from = max(1, n)
        ft, loss_from = head + ft, len(head) + loss_from

        if embs:
            # The trainer counts the picture too and would cut it, or the question, to fit. A lesson
            # without either teaches him to answer blind, so shorten the answer or leave the lesson out.
            room = max_tokens - (picture_rows if len(embs) == 1 else 0)
            if len(ft) > room and room - loss_from < min(12, len(ft) - loss_from):
                print("[train] left out a camera lesson that does not fit: %s" % p["prompt"][:60])
                continue
            ft = ft[:room]
        protect_end = min(max(1, sys_len), max(1, loss_from - 1))
        # Safe truncation: NEVER drop the system prompt from the front. Trim the
        # middle of the user prompt first (keeping the Assistant: boundary), then
        # the reply tail (keeping at least 4 target tokens).
        if len(ft) > max_tokens:
            excess = len(ft) - max_tokens
            trim_end = loss_from - 4
            if trim_end > protect_end:
                avail = trim_end - protect_end
                drop_u = min(excess, avail)
                if drop_u > 0:
                    ft = ft[:protect_end] + ft[protect_end + drop_u:]
                    loss_from -= drop_u
                    excess -= drop_u
            if excess > 0 and len(ft) > loss_from + 4:
                avail_r = len(ft) - (loss_from + 4)
                drop_r = min(excess, avail_r)
                if drop_r > 0:
                    ft = ft[:-drop_r]
                    excess -= drop_r
            if excess > 0 and len(ft) > max_tokens:
                ft = ft[:max_tokens]
        if len(ft) <= loss_from:
            continue
        sm = {"tokens": ft, "loss_from": loss_from, "sys_len": protect_end}
        if embs:
            sm["image_emb"] = "\n".join(embs)
            if len(embs) == 1:
                sm["image_pos"] = len(head)
        samples.append(sm)
    return samples


REPLAY_SHARE = 0.5              # earlier lessons added to a round of new ones: at least this share of the batch, spread over all of them


def _spread_pairs(pool, n):
    """n of the pool, taking turns between their sources and topics, evenly spaced inside each."""
    if n <= 0 or not pool:
        return []
    if len(pool) <= n:
        return list(pool)
    groups = {}
    for p in pool:
        groups.setdefault((p.get("source") or p.get("kind") or "", p.get("topic") or ""), []).append(p)
    order = sorted(groups.values(), key=len)
    out = []
    for i, items in enumerate(order):
        take = min(len(items), max(1, (n - len(out)) // (len(order) - i)))
        out += [items[j * len(items) // take] for j in range(take)]
    return out[:n]


def with_earlier(index_id, pairs):
    """New lessons plus earlier ones of the same skill that are not among them, spread over all earlier lessons."""
    new_list = list(pairs or [])
    try:
        archive = training_pairs(index_id, limit=100000)
    except Exception:
        return new_list
    seen = set(_pair_key(p) + (p.get("image_emb") or p.get("image_path") or "",) for p in new_list)
    older = [p for p in archive if _pair_key(p) + (p.get("image_emb") or p.get("image_path") or "",) not in seen]
    want = max(_env_int("AGENT_TRAIN_REPLAY_MAX", 4), int(len(new_list) * REPLAY_SHARE / (1 - REPLAY_SHARE)))
    return new_list + _spread_pairs(older, want)


def mix_replay_pairs(index_id, new_pairs, replay_max=None):
    """Mix a small diverse sample of older saved examples into a training batch
    so incremental/web training does not catastrophically forget prior knowledge.
    """
    new_list = list(new_pairs or [])
    if replay_max is None:
        replay_max = max(0, _env_int("AGENT_TRAIN_REPLAY_MAX", 4))
    if replay_max <= 0 or not new_list:
        return new_list
    try:
        archive = training_pairs(index_id, limit=64)
    except Exception:
        return new_list
    seen = set(_pair_key(p) for p in new_list)
    older = [p for p in archive if _pair_key(p) not in seen]
    if not older:
        return new_list
    # Prefer visual older examples first, then spread across archive
    older_vis = [p for p in older if p.get("image_emb") and os.path.isfile(p.get("image_emb"))]
    older_txt = [p for p in older if p not in older_vis]
    pool = older_vis + older_txt
    if len(pool) <= replay_max:
        picked = pool
    else:
        step = float(len(pool)) / float(replay_max)
        picked = [pool[int(i * step)] for i in range(replay_max)]
    return new_list + picked


# ------------------------------------------------------------------ fix_model batch selection

# Set by agent_router.fix_model right before run_training so the new fix examples
# are identified exactly. Kept out of the run_training signature for compatibility.
_FIX_BATCH_HINT = [None]


def set_fix_batch_hint(focus_pairs=None, new_count=None):
    hint = {"focus_pairs": list(focus_pairs or []), "new_count": new_count}
    _FIX_BATCH_HINT[0] = hint
    # Remember the hint on the running fix job so a shutdown can persist it.
    with TRAIN_LOCK:
        running = _RUNNING_JOB[0]
        if running is not None and running.get("kind") == "fix_model":
            running["fix_batch_hint"] = _json_safe(hint)


def _pair_key(p):
    return ((p.get("prompt") or "").strip(), (p.get("reply") or "").strip())


def select_fix_model_batch(pairs, new_count=None, focus_pairs=None, max_batch=None):
    """Pick the training batch for a Fix model run.

    The newest examples (the ones the fix just appended, or the newest 8) come
    FIRST so pass 1 trains on the exact fix, followed by up to 4 evenly spaced
    older examples for replay. Total is capped at AGENT_TRAIN_MAX_BATCH (12).
    focus_pairs, when given, identifies the new examples explicitly (so a fix
    example that duplicates an older one still counts as new).
    """
    pairs = list(pairs or [])
    if max_batch is None:
        max_batch = _env_int("AGENT_TRAIN_MAX_BATCH", 12)
    max_batch = max(1, max_batch)
    if not pairs and not focus_pairs:
        return []
    newest = []
    if focus_pairs:
        seen = set()
        for f in focus_pairs:
            k = _pair_key(f)
            if k in seen or not k[0] or not k[1]:
                continue
            seen.add(k)
            newest.append(f)
    if not newest:
        if new_count is None:
            new_count = _env_int("AGENT_TRAIN_NEW_COUNT", 8)
        try:
            new_count = int(new_count)
        except (TypeError, ValueError):
            new_count = 8
        new_count = max(1, min(new_count, len(pairs)))
        newest = pairs[-new_count:]
    if len(newest) > max_batch:
        newest = newest[-max_batch:]
    new_keys = set(_pair_key(p) for p in newest)
    older = [p for p in pairs if _pair_key(p) not in new_keys]
    batch = list(newest)
    room = max_batch - len(batch)
    replay_n = min(max(_env_int("AGENT_TRAIN_REPLAY", 4), len(newest)), max_batch + len(newest), len(older))
    if replay_n > room:
        max_batch = len(batch) + replay_n
    if replay_n > 0:
        if len(older) <= replay_n:
            replay = list(older)
        else:
            idxs = []
            for i in range(replay_n):
                if replay_n == 1:
                    idx = len(older) - 1
                else:
                    idx = int(round(i * (len(older) - 1) / float(replay_n - 1)))
                if idx not in idxs:
                    idxs.append(idx)
            replay = [older[i] for i in idxs]
        batch.extend(replay)
    return batch


def fix_model_steps(batch_len, requested_steps):
    """Sample-evaluation budget for a Fix model run: at least 2 full passes.

    This is the historical accum=1 step count (one sample per step).
    run_training converts it to optimizer steps with scale_optimizer_steps()
    once --accum is known.
    """
    max_steps = max(2, _env_int("AGENT_TRAIN_MAX_STEPS", 40))
    try:
        req = int(requested_steps or 0)
    except (TypeError, ValueError):
        req = 0
    want = max(2 * int(batch_len or 0), req)
    return max(2, min(max_steps, want))


# Minimum optimizer steps when gradient accumulation is on and the batch has
# at least 3 samples (see scale_optimizer_steps).
MIN_ACCUM_OPT_STEPS = 6
# Cap for the accumulation-scaled learning rate (AGENT_TRAIN_MAX_LR overrides).
DEFAULT_MAX_TRAIN_LR = 0.0012


def scale_optimizer_steps(raw_steps, n_samples, eff_accum, min_passes=2.0, max_passes=5.0):
    """Convert a sample-evaluation budget into optimizer steps for --accum.

    raw_steps is the old accum=1 count (one sample per optimizer step).
    With gradient accumulation each optimizer step evaluates eff_accum
    samples, so the optimizer step count is scaled down. The result is then
    clamped so training covers about min_passes..max_passes full passes over
    the batch: enough to learn a correction (up to 4 passes on small fix
    batches, matching the old sample budget), but never the 6+ epochs that
    --accum 4 caused when the old step count was left unchanged.

    When eff_accum >= 2 and the batch has at least 3 samples, the result is
    floored at 6 optimizer steps. Live SmolVLM-500M checks showed that fewer
    averaged updates under-train small batches (3-8 samples), while 6 steps
    for 3-8 samples and 8 steps for 16 samples learned fully.
    """
    n = max(1, int(n_samples or 1))
    a = max(1, int(eff_accum or 1))
    try:
        raw = int(raw_steps or 0)
    except (TypeError, ValueError):
        raw = 0
    if raw < 1:
        raw = 1
    lo_evals = float(min_passes) * n
    hi_evals = float(max_passes) * n
    target = float(raw)
    if target < lo_evals:
        target = lo_evals
    if target > hi_evals:
        target = hi_evals
    opt = int(math.ceil(target / float(a) - 1e-9))
    opt_min = max(1, int(math.ceil(lo_evals / float(a) - 1e-9)))
    opt_max = max(1, int(math.floor(hi_evals / float(a) + 1e-9)))
    if opt_max < opt_min:
        opt_max = opt_min
    opt = max(opt_min, min(opt_max, max(1, opt)))
    if a >= 2 and n >= 3 and opt < MIN_ACCUM_OPT_STEPS:
        opt = MIN_ACCUM_OPT_STEPS
    max_steps = max(1, _env_int("AGENT_TRAIN_MAX_STEPS", 40))
    if opt > max_steps:
        opt = max_steps
    return max(1, opt)


def scale_lr_for_accum(base_lr, eff_accum):
    """Scale the learning rate with gradient accumulation.

    Each optimizer step averages eff_accum samples, and the optimizer step
    count is scaled down to keep ~2-4 passes, so the per-step update has to
    be larger or the adapter under-trains (live SmolVLM-500M check: 8 steps
    x accum 4 at lr 0.0003 ended at loss 1.48 and failed recall). The LR is
    multiplied by eff_accum and capped at AGENT_TRAIN_MAX_LR (default
    0.0012), which learned fully and kept general knowledge. accum=1 is
    returned unchanged.
    """
    try:
        lr = float(base_lr)
    except (TypeError, ValueError):
        lr = float(DEFAULTS["lr"])
    try:
        a = int(eff_accum or 1)
    except (TypeError, ValueError):
        a = 1
    if a <= 1:
        return lr
    try:
        cap = float(os.environ.get("AGENT_TRAIN_MAX_LR", "") or DEFAULT_MAX_TRAIN_LR)
    except (TypeError, ValueError):
        cap = DEFAULT_MAX_TRAIN_LR
    if cap <= 0:
        cap = DEFAULT_MAX_TRAIN_LR
    return min(lr * a, cap)


def training_passes(opt_steps, eff_accum, n_samples):
    """Full passes over the batch: (optimizer steps * accum) / samples."""
    n = max(1, int(n_samples or 1))
    a = max(1, int(eff_accum or 1))
    try:
        steps = int(opt_steps or 0)
    except (TypeError, ValueError):
        steps = 0
    return round((steps * a) / float(n), 2)


# ------------------------------------------------------------------ hyperparameters

def clamp_hparams(h, resumed_rank=None):
    h = h if isinstance(h, dict) else {}
    out = dict(DEFAULTS)
    try:
        rank = int(h.get("rank", out["rank"]))
    except (TypeError, ValueError):
        rank = out["rank"]
    out["rank"] = max(2, min(32, rank))
    try:
        alpha = float(h.get("alpha", out["rank"] * 1.0))
    except (TypeError, ValueError):
        alpha = float(out["rank"])
    out["alpha"] = max(1.0, min(128.0, alpha))
    try:
        lr = float(h.get("lr", h.get("learning_rate", out["lr"])))
    except (TypeError, ValueError):
        lr = out["lr"]
    out["lr"] = max(1e-5, min(2e-3, lr))
    try:
        steps = int(h.get("steps", out["steps"]))
    except (TypeError, ValueError):
        steps = out["steps"]
    out["steps"] = max(2, min(_env_int("AGENT_TRAIN_MAX_STEPS", 40), steps))
    return out


# ------------------------------------------------------------------ jobs

def _now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def priority_level_for(kind, source=None):
    """0 = manual Fix model, 1 = user-directed web_learn, 2 = idle camera / auto."""
    if kind == "fix_model":
        return 0
    if kind == "web_learn" and source != "idle_camera" or kind == "lesson":
        return 1
    return 2


def new_job(index_id, kind, source=None):
    with TRAIN_LOCK:
        _JOB_SEQ[0] += 1
        jid = "job%d_%d" % (int(time.time()), _JOB_SEQ[0])
        job = {
            "job_id": jid,
            "index": index_id,
            "kind": kind,
            "state": "queued",
            "message": "Queued",
            "step": 0,
            "steps": 0,
            "loss": None,
            "loss_start": None,
            "started": _now(),
            "started_ts": None,         # when work on it began, not when it was queued
            "cancel_requested": False,
            "pause_requested": False,
            "priority": "high" if kind == "fix_model" else ("low" if kind != "web_learn" else "medium"),
            "priority_level": priority_level_for(kind),
            "source": None,
            "resumes": 0,
            "seed": random.getrandbits(32),     # see dice()
            "provider": None,
            "loss_history": [],
            "sample_idx": None,
            "num_samples": None,
            "pass_num": None,
            "pass_avg": None,
            "pass1_avg": None,
            "prev_pass_avg": None,
            "grad_norm": None,
            "lr": None,
            "rank": None,
            "alpha": None,
            "finished": None,
            "result": None,
            "error": None,
        }
        # Finished ones are only asked for by the page that started them. He runs for months, so the oldest go. What came of them is in history()
        over = sorted((j.get("finished_ts") or 0, i) for i, j in _JOBS.items() if j.get("state") not in ("queued", "running"))
        for when, i in over[:-KEEP_JOBS]:
            if time.time() - when > 3600 and i != _ACTIVE_JOB[0]:
                del _JOBS[i]
        _JOBS[jid] = job
        _ACTIVE_JOB[0] = jid
        return job


def update_job(job, **kw):
    with TRAIN_LOCK:
        # A canceled job stays canceled: worker threads that finish later must
        # not flip it back to running/done/error.
        if job.get("state") == "canceled" and kw.get("state") != "canceled":
            kw = dict(kw)
            for key in ("state", "message", "error", "result"):
                kw.pop(key, None)
        job.update(kw)
        if kw.get("finished") and not job.get("finished_ts"):
            job["finished_ts"] = time.time()


def job_status(job_id=None):
    job_id_requested = bool(job_id)
    with TRAIN_LOCK:
        if not job_id:
            job_id = _ACTIVE_JOB[0]
        job = _JOBS.get(job_id) if job_id else None
        if job is None:
            a0, q0 = scheduler_snapshot()
            idle = {"ok": True, "state": "idle", "message": "No training job",
                    "active": a0, "queued": q0, "queue_len": len(q0), "last_done": last_done_job()}
            if q0:
                idle.update(q0[0])
                idle.update({"active": a0, "queued": q0, "queue_len": len(q0)})
            return idle
        out = dict(job)
        out["ok"] = True
        try:
            end = out.get("finished_ts") or out.get("waiting_since") or time.time()
            out["elapsed_s"] = int(max(0, end - float(out.get("started_ts") or end)))
        except (TypeError, ValueError):
            out["elapsed_s"] = 0
        out["is_active"] = out.get("state") in ("queued", "running")
    active, queued = scheduler_snapshot()
    out["last_done"] = last_done_job()
    out["active"] = active
    out["queued"] = queued
    out["queue_len"] = len(queued)
    if not job_id_requested and active is None and queued:
        out.update(queued[0])
        out["active"] = active
        out["queued"] = queued
        out["queue_len"] = len(queued)
    elif not job_id_requested and active is not None:
        base = dict(active)
        base.update({"ok": True, "active": active, "queued": queued, "queue_len": len(queued), "last_done": out.get("last_done")})
        return base
    return out


def active_jobs():
    """Copies of every queued/running training job."""
    with TRAIN_LOCK:
        return [dict(j) for j in _JOBS.values() if j.get("state") in ("queued", "running")]


def busy_job_description():
    parts = []
    for j in active_jobs():
        parts.append("%s on index %s" % (j.get("kind") or "training", j.get("index") or "?"))
    return ", ".join(parts)


def job_canceled(job):
    """Per-job cancel flag (set by cancel_active_training / Cancel training)."""
    if not isinstance(job, dict):
        return False
    return bool(job.get("cancel_requested")) or job.get("state") == "canceled"


def stop_requested(job=None):
    """True when the agent is shutting down OR this job was canceled."""
    if _SHUTDOWN_EVENT.is_set() or job_canceled(job):
        return True
    return isinstance(job, dict) and bool(job.get("pause_requested"))


def training_busy():
    with TRAIN_LOCK:
        for job in _JOBS.values():
            if job.get("state") in ("queued", "running"):
                return True
    return False


# ------------------------------------------------------------------ shutdown / process tracking

def shutdown_requested():
    return _SHUTDOWN_EVENT.is_set()


def track_process(proc, kind="trainer"):
    """Remember a child process so cancel_all_processes() can stop it."""
    with _PROC_LOCK:
        (_EMBED_PROCS if kind == "embed" else _TRAINER_PROCS).append(proc)
    return proc


def untrack_process(proc, kind="trainer"):
    with _PROC_LOCK:
        lst = _EMBED_PROCS if kind == "embed" else _TRAINER_PROCS
        if proc in lst:
            lst.remove(proc)


def _canceled_result(index_id=None):
    return {"ok": False, "canceled": True, "index": index_id,
            "error": "training canceled: agent shutting down"}


def _proc_state_dead(pid):
    try:
        with open("/proc/%d/stat" % pid) as f:
            stat = f.read()
        state = stat[stat.rfind(")") + 2]
        return state in ("Z", "X")
    except Exception:
        return False


def _pids_by_binary(binary_name):
    """Find processes whose argv contains an executable named binary_name (Linux /proc)."""
    pids = []
    me = os.getpid()
    try:
        names = os.listdir("/proc")
    except OSError:
        return pids
    for name in names:
        if not name.isdigit():
            continue
        pid = int(name)
        if pid == me:
            continue
        try:
            with open("/proc/%s/cmdline" % name, "rb") as f:
                cmd = f.read()
        except Exception:
            continue
        for part in cmd.split(b"\0"):
            if not part:
                continue
            if os.path.basename(part.decode("utf-8", "replace")) == binary_name:
                if not _proc_state_dead(pid):
                    pids.append(pid)
                break
    return pids


def _alive(pid):
    return _pid_alive(pid) and not _proc_state_dead(pid)


# ---- a person pauses training, and lets it go on later
# The process ends, so its memory and the processor are free, and with --state it goes on after its last finished step. The file keeps
# him paused over a restart or an update.
PAUSE_FILE = os.path.join(weight_index.INDEX_ROOT, "training_paused.json")
_PAUSED = [None]                # when it began


def _read_pause():
    try:
        with open(PAUSE_FILE) as f:
            _PAUSED[0] = float(json.load(f)["at"])
    except (OSError, IOError, ValueError, KeyError, TypeError):
        _PAUSED[0] = None


_read_pause()


def paused():
    return _PAUSED[0] is not None


def waits():
    """Whether training stands still: paused by a person, or because one uses him."""
    return paused() or motion_priority.in_use()


def working():
    """Whether training needs the TX1 now or soon."""
    return training_busy() and not waits()


def _pause_words(job):
    step, steps = (job or {}).get("step"), (job or {}).get("steps")
    return "Paused. Tap Resume training and he goes on" + (" after step %s of %s." % (step, steps) if step and steps else ".")


def pause_training():
    """Nothing trains until resume_training(): not what runs, not what waits, and he learns nothing on his own either. The Idle learning
    switch stays as it is."""
    with TRAIN_LOCK:
        if not paused():
            _PAUSED[0] = time.time()
        job = _RUNNING_JOB[0]
        if job is not None:
            job["message"] = _pause_words(job)
    try:
        with open(PAUSE_FILE + ".tmp", "w") as f:
            json.dump({"at": _PAUSED[0]}, f)
        os.replace(PAUSE_FILE + ".tmp", PAUSE_FILE)
    except (OSError, IOError) as e:
        print("[train] the pause will not survive a restart: %s" % e)
    stop_for_motion()
    save_queue()
    try:
        import trt_detector
        trt_detector.apply_trt_policy(False, start=True)
    except Exception:
        pass
    return {"ok": True, "paused": True}


def resume_training():
    """Also ends the wait after he was used."""
    motion_priority.use_over()
    try:
        import trt_detector
        trt_detector.reset_user_activity()      # else his own training would wait some minutes more
    except Exception:
        pass
    with _SCHED_CV:
        _PAUSED[0] = None
        _SCHED_CV.notify_all()
    _remove_file(PAUSE_FILE)
    if queue_held():
        resume_pending_queue()
    return {"ok": True, "paused": False}


def dice(job):
    """Random numbers that are the same when this job starts again after a restart. Only with the same lessons the trainer goes on where it was."""
    return random.Random((job or {}).get("seed"))


def trains_now():
    with _PROC_LOCK:
        return any(p.poll() is None for p in _TRAINER_PROCS + _EMBED_PROCS)


def stop_for_motion():
    """End running trainer processes so motion gets their CPU, GPU and RAM.

    The training thread sees motion_stopped, waits for the robot to finish, and starts the
    process again. With --state the trainer continues after its last finished step.
    """
    with _PROC_LOCK:
        procs = [p for p in _TRAINER_PROCS + _EMBED_PROCS if p.poll() is None]
    for p in procs:
        p.motion_stopped = True
    if procs:
        _terminate_pids([p.pid for p in procs], 3.0, procs)
    return len(procs)


def stopped_for_motion(proc):
    return bool(getattr(proc, "motion_stopped", False)) and proc.returncode != 0


def _terminate_pids(pids, wait_s, procs=()):
    """SIGTERM each pid, wait up to wait_s, then SIGKILL survivors. Returns pids signaled."""
    signaled = []
    for pid in pids:
        if pid == os.getpid():
            continue
        try:
            os.kill(pid, signal.SIGTERM)
            signaled.append(pid)
        except OSError:
            pass
    deadline = time.time() + wait_s
    while time.time() < deadline:
        for proc in procs:
            try:
                proc.poll()  # reap our own children so they do not linger as zombies
            except Exception:
                pass
        if not any(_alive(pid) for pid in signaled):
            break
        time.sleep(0.05)
    for pid in signaled:
        if _alive(pid):
            try:
                os.kill(pid, signal.SIGKILL)
            except OSError:
                pass
    for proc in procs:
        try:
            proc.poll()
        except Exception:
            pass
    return signaled


def _collect(tracked, binary_name):
    pids = []
    live_procs = []
    with _PROC_LOCK:
        procs = list(tracked)
    for proc in procs:
        try:
            if proc.poll() is None:
                live_procs.append(proc)
                if proc.pid not in pids:
                    pids.append(proc.pid)
        except Exception:
            pass
    for pid in _pids_by_binary(binary_name):
        if pid not in pids:
            pids.append(pid)
    return pids, live_procs


def cancel_all_processes(stop_llama=True):
    """Stop training and (optionally) llama-server for a clean agent exit.

    - Sets the shutdown flag and marks queued/running jobs "canceled".
    - SIGTERM, wait ~1.5 s, SIGKILL any tx1-lora-train / tx1-img-embed.
    - If stop_llama: SIGTERM, wait ~3 s, SIGKILL llama-server and remove the pid file.
    """
    # Persist the running/paused/queued jobs first so the next start can resume
    # them when idle. The in-memory jobs are still marked canceled below.
    try:
        prepare_shutdown_persist()
    except Exception:
        pass
    _SHUTDOWN_EVENT.set()
    canceled_jobs = []
    with TRAIN_LOCK:
        for job in _JOBS.values():
            if job.get("state") in ("queued", "running"):
                job["state"] = "canceled"
                job["cancel_requested"] = True
                job["pause_requested"] = False
                job["message"] = "Training canceled: agent shutting down"
                job["error"] = "canceled"
                job["finished"] = _now()
                canceled_jobs.append(job.get("job_id"))
        del _HIGH_Q[:]
        del _MED_Q[:]
        del _LOW_Q[:]
        _QUEUE_HOLD[0] = False

    trainer_pids, trainer_procs = _collect(_TRAINER_PROCS, "tx1-lora-train")
    embed_pids, embed_procs = _collect(_EMBED_PROCS, "tx1-img-embed")
    stopped_trainers = _terminate_pids(trainer_pids, 1.5, trainer_procs)
    stopped_embeds = _terminate_pids(embed_pids, 1.5, embed_procs)

    llama_pids = []
    if stop_llama:
        llama_pids = [pid for pid in _server_pids() if _alive(pid)]
        llama_pids = _terminate_pids(llama_pids, 3.0)
        try:
            if os.path.exists(SERVER_PID_FILE):
                os.remove(SERVER_PID_FILE)
        except OSError:
            pass
    return {
        "trainer_pids": stopped_trainers,
        "embed_pids": stopped_embeds,
        "llama_pids": llama_pids,
        "canceled_jobs": canceled_jobs,
    }


def cancel_active_training(reason="Training canceled", cancel_queued=False, wait_s=2.0):
    """Cancel the running training job (and optionally every queued job).

    Does NOT stop llama-server or the agent and never sets the shutdown event.
    A canceled job is never auto-resumed. Queued jobs keep their place unless
    cancel_queued is true.
    """
    canceled = []
    kill = False
    with TRAIN_LOCK:
        running = _RUNNING_JOB[0]
        targets = []
        if running is not None and running.get("state") in ("queued", "running"):
            targets.append(running)
            kill = True
        elif paused() and any(j.get("was_running") for j in _order_locked()):
            first = next(j for j in _order_locked() if j.get("was_running"))       # paused, and he was restarted since
            targets.append(first)
            for q in (_HIGH_Q, _MED_Q, _LOW_Q):
                if first in q:
                    q.remove(first)
        elif _QUEUE_HOLD[0]:
            # Nothing running because restored jobs are waiting for idle resume:
            # Cancel clears those waiting jobs.
            cancel_queued = True
        if cancel_queued:
            for j in list(_HIGH_Q) + list(_MED_Q) + list(_LOW_Q):
                if j.get("state") == "queued":
                    targets.append(j)
            del _HIGH_Q[:]
            del _MED_Q[:]
            del _LOW_Q[:]
        for j in targets:
            j["cancel_requested"] = True
            j["pause_requested"] = False
            j["state"] = "canceled"
            j["message"] = reason
            j["error"] = "canceled"
            j["finished"] = _now()
            j["finished_ts"] = time.time()
            canceled.append({"job_id": j.get("job_id"), "kind": j.get("kind"), "index": j.get("index")})
        if cancel_queued:
            _QUEUE_HOLD[0] = False
    if kill:
        _kill_training_procs()
    save_queue()
    deadline = time.time() + max(0.0, float(wait_s))
    while time.time() < deadline:
        with TRAIN_LOCK:
            still = _RUNNING_JOB[0] is not None and _RUNNING_JOB[0] in targets
        if not still:
            break
        time.sleep(0.05)
    active, queued = scheduler_snapshot()
    return {"ok": True, "canceled": canceled, "active": active, "queued": queued,
            "queue_len": len(queued), "shutdown_requested": _SHUTDOWN_EVENT.is_set()}


# ------------------------------------------------------------------ llama-server restart

def _pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _server_pids():
    pids = []
    try:
        with open(SERVER_PID_FILE) as f:
            pid = int(f.read().strip())
        if _pid_alive(pid):
            pids.append(pid)
    except Exception:
        pass
    if pids:
        return pids
    # Fall back to scanning /proc for llama-server (Linux / TX1).
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/cmdline" % name, "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
            except Exception:
                continue
            if "llama-server" in cmd and "--port 8080" in cmd or ("llama-server" in cmd and "8080" in cmd):
                pids.append(int(name))
    except OSError:
        pass
    return pids


RELOADING = [False]       # llama-server is being restarted, so he can't answer for a minute


def restart_llama_server(timeout=240):
    """See _restart_llama_server()."""
    RELOADING[0] = True
    try:
        return _restart_llama_server(timeout)
    finally:
        RELOADING[0] = False


def _restart_llama_server(timeout):
    """Restart llama-server so it loads newly written LoRA files.

    Returns dict {"ok", "detail", "restarted"}.
    """
    if _SHUTDOWN_EVENT.is_set():
        return {"ok": False, "restarted": False, "detail": "restart skipped: agent shutting down"}
    if os.environ.get("AGENT_SKIP_LLAMA_RESTART") == "1":
        return {"ok": True, "restarted": False, "detail": "restart skipped (AGENT_SKIP_LLAMA_RESTART=1)"}
    if not os.path.isfile(LAUNCH_SCRIPT):
        return {"ok": False, "restarted": False,
                "detail": "no %s; restart the agent (bash jetson-native/run.sh) to load the new LoRA" % LAUNCH_SCRIPT}
    for pid in _server_pids():
        try:
            os.kill(pid, 15)
        except OSError:
            pass
    deadline = time.time() + 30
    while time.time() < deadline and weight_index.llama_health(timeout=1):
        time.sleep(0.5)
    for pid in _server_pids():
        try:
            os.kill(pid, 9)
        except OSError:
            pass
    log = open(os.environ.get("LLAMA_LOG", "/tmp/llama-server-agent.log"), "ab")
    try:
        proc = subprocess.Popen(["bash", LAUNCH_SCRIPT], stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL)
    finally:
        log.close()
    try:
        with open(SERVER_PID_FILE, "w") as f:
            f.write(str(proc.pid))
    except OSError:
        pass
    deadline = time.time() + timeout
    while time.time() < deadline:
        if weight_index.llama_health(timeout=2):
            return {"ok": True, "restarted": True, "detail": "llama-server restarted with updated LoRA files"}
        if proc.poll() is not None:
            return {"ok": False, "restarted": False, "detail": "llama-server exited during restart; see /tmp/llama-server-agent.log"}
        time.sleep(1)
    return {"ok": False, "restarted": False, "detail": "llama-server did not become healthy after restart"}


_LOADED_LORA_MTIME = {}
_TRAINER_FLAG_CACHE = {}


def _trainer_supports_flag(binary, flag):
    """Check whether the compiled tx1-lora-train binary supports a CLI flag."""
    key = (binary, flag)
    if key in _TRAINER_FLAG_CACHE:
        return _TRAINER_FLAG_CACHE[key]
    ok = False
    try:
        proc = subprocess.Popen([binary, "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = proc.communicate(timeout=5)
        text = ((out or b"") + b"\n" + (err or b"")).decode("utf-8", "replace")
        ok = flag in text
    except Exception:
        ok = False
    _TRAINER_FLAG_CACHE[key] = ok
    return ok


def several_endings():
    """Whether the trainer can look at a prompt once and weigh all the answers to it."""
    binary = trainer_binary()
    return bool(binary) and _trainer_supports_flag(binary, "several-endings")


def _loaded_paths():
    return [a.get("path", "") for a in weight_index.get_lora_adapters()]


def ensure_lora_loaded(path, weights_changed=None):
    """Make sure llama-server has this LoRA file loaded.

    Skips restarting llama-server when the adapter is already loaded AND its
    weights on disk have not changed. When a new adapter is created or its
    weights on disk were updated, llama-server loads the file while it runs
    (setup_fast_weights.sh). One without that command is restarted.
    """
    real = os.path.realpath(path) if path else ""
    try:
        mtime = os.path.getmtime(real) if real and os.path.isfile(real) else None
    except OSError:
        mtime = None
    already_loaded = any(weight_index._same_path(p, path) for p in _loaded_paths())
    if already_loaded:
        if weights_changed is False:
            return {"ok": True, "restarted": False, "detail": "adapter already loaded; weights unchanged"}
        if weights_changed is None and mtime is not None and _LOADED_LORA_MTIME.get(real) == mtime:
            return {"ok": True, "restarted": False, "detail": "adapter already loaded with current mtime"}
    if real and lora_cache.bring(path, fresh=True):
        res = {"ok": True, "restarted": False, "detail": "new weights loaded while he went on"}
    elif real and lora_cache.refused(path):      # a restart would only leave him without a model
        return {"ok": False, "restarted": False, "detail": "llama-server could not load the new weights; he goes on with the ones he had"}
    else:
        res = restart_llama_server()
    if res.get("ok") and real and mtime is not None:
        _LOADED_LORA_MTIME[real] = mtime
    return res


# ------------------------------------------------------------------ index bookkeeping

def _copy_fsync(src, dst):
    with open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
        fo.flush()
        os.fsync(fo.fileno())


def install_lora(index_id, trained_tmp):
    """Back up the current adapter to .bak and atomically move the new one into place."""
    os.makedirs(LORAS_DIR, exist_ok=True)
    dest = lora_path_for(index_id)
    backup = None
    current = current_lora(index_id)
    if current and os.path.isfile(current):
        backup = dest + ".bak"
        _copy_fsync(current, backup + ".tmp")
        os.replace(backup + ".tmp", backup)
    os.replace(trained_tmp, dest)
    with weight_index._LOCK:
        data = weight_index._read()
        for entry in data.get("adapters", []):
            if entry.get("id") == index_id or entry.get("name") == index_id:
                entry["path"] = dest
                entry["lora_path"] = dest
                entry["lora_updated_at"] = _now()
                entry["lora_trained_examples"] = usable_example_count(index_id)
                try:
                    entry["lora_train_runs"] = int(entry.get("lora_train_runs") or 0) + 1
                except (TypeError, ValueError):
                    entry["lora_train_runs"] = 1
                break
        weight_index._write(data)
    return dest, backup


# ------------------------------------------------------------------ training

def _train_elapsed_for_avg(pr, train_started_ts):
    """Prefer tx1-lora-train's own elapsed_s from progress.json, else our clock."""
    if isinstance(pr, dict) and pr.get("elapsed_s") is not None:
        try:
            return max(0.0, float(pr.get("elapsed_s")))
        except (TypeError, ValueError):
            pass
    return max(0.0, time.time() - train_started_ts)


def _remove_file(path):
    try:
        os.remove(path)
    except OSError:
        pass


def _goes_on_later(job):
    """Stopped, but not for good: he restarts, or something else goes first."""
    return _SHUTDOWN_EVENT.is_set() or bool(job and job.get("pause_requested") and not job.get("cancel_requested"))


def _old_runs():
    """Forget how far runs were that nobody waits for any more."""
    with TRAIN_LOCK:
        mine = set("%x" % (j.get("seed") or 0) for j in _JOBS.values() if j.get("state") in ("queued", "running"))
    for n in os.listdir(TRAIN_DIR):
        m = re.match(r".+_([0-9a-f]+)_(?:state\.bin|new\.gguf)(?:\.tmp)?$", n)
        if m and m.group(1) not in mine:
            _remove_file(os.path.join(TRAIN_DIR, n))


def wait_for_motion(job):
    """Wait here while the robot is moving, a person uses him, or one paused training."""
    since = time.time()
    if not (motion_priority.held() or waits()) or stop_requested(job):
        return
    while (motion_priority.held() or waits()) and not stop_requested(job):
        if job:
            update_job(job, waiting_since=since, message=_pause_words(job) if paused() else motion_priority.MESSAGE if motion_priority.held() else motion_priority.USE_MESSAGE)
        time.sleep(0.1)
    if job:
        update_job(job, waiting_since=None, started_ts=float(job.get("started_ts") or since) + time.time() - since, message="Going on...")      # waiting is no work


def frozen_flags(binary):
    """Where the trainer remembers what the layers without an adapter make of a lesson: it never changes, and is three quarters of the work."""
    if not _trainer_supports_flag(binary, "--cache"):
        return []
    path = os.path.join(TRAIN_DIR, "frozen")
    try:
        os.makedirs(path, exist_ok=True)
        if shutil.disk_usage(path).free < 4 * 1073741824:
            path = ""                   # only in RAM
    except (OSError, IOError):
        path = ""
    return ["--cache", path, "--cache-mb", str(_env_int("AGENT_TRAIN_CACHE_MB", 128))]


def frozen_tidy(most_mb=None):
    """Forget what was not used for the longest time."""
    most = (most_mb if most_mb is not None else _env_int("AGENT_TRAIN_CACHE_DISK_MB", 3000)) * 1048576
    path, files = os.path.join(TRAIN_DIR, "frozen"), []
    try:
        for n in os.listdir(path):
            if n.endswith((".act", ".act.tmp")):
                st = os.stat(os.path.join(path, n))
                files.append((st.st_mtime, st.st_size, os.path.join(path, n)))
    except (OSError, IOError):
        return
    total = sum(f[1] for f in files)
    for _, size, f in sorted(files):
        if total <= most:
            break
        _remove_file(f)
        total -= size


def measure(index_id, pairs, adapter, job=None):
    """The losses of measure_exact()."""
    got = measure_exact(index_id, pairs, adapter, job)
    return None if got is None else got[0]


def measure_exact(index_id, pairs, adapter, job=None):
    """How well he knows lessons: the loss of each with this adapter (None: the plain model). A lesson that does not
    fit gets None. Returns (losses, whether he would
    answer exactly so: 1 or 0, or None if the trainer is too old to tell), or None if the job was stopped. The pictures
    must have been encoded."""
    samples, at = [], []
    for p in pairs:
        got = build_samples(index_id, [p], max_tokens=train_max_tokens(index_id))
        if stop_requested(job):
            return None
        at.append(len(samples) if got else None)
        samples += got
    if not samples:
        return [None] * len(pairs), None
    said = evaluate(index_id, samples, adapter, job)
    if said is None:
        return None
    losses, exact = said["losses"], said.get("exact")
    return [None if i is None else _finite(losses[i]) for i in at], [None if i is None else exact[i] for i in at] if exact and len(exact) == len(losses) else None


def evaluate(index_id, samples, adapter, job=None):
    """What the trainer says about samples without training on them, or None if the job was stopped."""
    os.makedirs(TRAIN_DIR, exist_ok=True)
    doing, began, new = str((job or {}).get("message") or "Testing...").rstrip("."), time.time(), 0
    keys, known = _measure_keys(samples, adapter), _measured()
    for i in range(0, len(samples), MEASURE_AT_ONCE):
        todo = [k for k in range(i, min(len(samples), i + MEASURE_AT_ONCE)) if keys[k] not in known]
        if not todo:
            continue
        if job:
            left = sum(1 for k in keys[i:] if k not in known)
            update_job(job, message="%s: %d of %d%s" % (doing, len(samples) - left, len(samples), ", about %d min left" % math.ceil((time.time() - began) / new * left / 60.0) if new else ""),
                       tested=len(samples) - left, to_test=len(samples))
        said = _evaluate(index_id, [samples[k] for k in todo], adapter, job)
        if said is None:
            return None
        for n, k in enumerate(todo):
            known[keys[k]] = [said.get(x)[n] if said.get(x) and len(said[x]) == len(todo) else None for x in ("losses", "exact", "asked")]
        new += len(todo)
        _save_measured(known, keys)
    if job:
        update_job(job, message=doing + "...", tested=None, to_test=None)
    got = [known[k] for k in keys]
    out = {"losses": [g[0] for g in got]}
    for n, name in ((1, "exact"), (2, "asked")):
        if all(g[n] is not None for g in got):
            out[name] = [g[n] for g in got]
    return out


MEASURE_AT_ONCE = 8             # after so many he says how far he is, and a movement of his costs no more than these
_MEASURE_LOCK = threading.Lock()


def _file_print(path):
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def _measure_keys(samples, adapter):
    """The same lesson with the same weights gives the same answer: it is worked out once."""
    model, prints = base_model_path(), {}
    try:
        st = os.stat(model)
        base = [_file_print(adapter) if adapter else "", st.st_size, int(st.st_mtime)]
    except (OSError, IOError, TypeError):
        base = [uuid.uuid4().hex]           # nothing to recognize the weights by: worked out anew, and the trainer says what is wrong
    keys = []
    for s in samples:
        for p in str(s.get("image_emb") or "").split("\n"):
            if p and p not in prints:
                prints[p] = _file_print(p) if os.path.isfile(p) else uuid.uuid4().hex
        what = [base, sorted((k, v) for k, v in s.items() if k != "image_emb"), [prints[p] for p in str(s.get("image_emb") or "").split("\n") if p]]
        keys.append(hashlib.sha1(json.dumps(what, sort_keys=True).encode("utf-8")).hexdigest())
    return keys


def _measured():
    try:
        with open(os.path.join(TRAIN_DIR, "measured.json")) as f:
            got = json.load(f)
        return dict((k, v) for k, v in got if isinstance(v, list) and len(v) == 3)
    except (OSError, IOError, ValueError, TypeError):
        return {}


def _save_measured(known, now):
    """The last ones stay, those of this test first of all."""
    with _MEASURE_LOCK:
        now = set(now)
        rows = [[k, v] for k, v in known.items() if k not in now][-3000:] + [[k, v] for k, v in known.items() if k in now]
        path = os.path.join(TRAIN_DIR, "measured.json")
        try:
            with open(path + ".tmp", "w") as f:
                json.dump(rows, f)
            os.replace(path + ".tmp", path)
        except (OSError, IOError) as e:
            print("[train] what was measured could not be saved: %s" % e)


def _evaluate(index_id, samples, adapter, job=None):
    path = os.path.join(TRAIN_DIR, "%s_measure.json" % index_id)
    with open(path, "w") as f:
        json.dump({"samples": samples}, f)
    threads, nice_level, _mode = train_resource_settings()
    cmd = ["nice", "-n", str(nice_level or 5), trainer_binary(), "--model", base_model_path(), "--samples", path, "--eval-only",
           "--threads", str(threads), "--max-tokens", str(train_max_tokens(index_id) + max(len(s.get("after") or ()) for s in samples))] + (["--init", adapter] if adapter else ["--lora-layers", str(max(0, _env_int("AGENT_LORA_LAYERS", 8)))] if _trainer_supports_flag(trainer_binary(), "--lora-layers") else []) + frozen_flags(trainer_binary())
    while True:
        wait_for_motion(job)
        if stop_requested(job):
            return None
        with open(os.path.join(TRAIN_DIR, "%s_measure.log" % index_id), "w+") as err:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
            track_process(proc, "trainer")
            while proc.poll() is None:
                if stop_requested(job):
                    _terminate_pids([proc.pid], 1.5, [proc])
                    break
                if waits():                 # it was starting when that began
                    stop_for_motion()
                time.sleep(0.2)
            out = proc.stdout.read().decode("utf-8", "replace")
            untrack_process(proc, "trainer")
            if stop_requested(job):
                return None
            if stopped_for_motion(proc):
                continue
            err.seek(0)
            said = err.read()[-200:].strip()
        try:
            said_all = json.loads(out.strip().splitlines()[-1])
            losses = said_all["losses"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise RuntimeError("the trainer could not measure (exit %s): %s" % (proc.returncode, said))
        if len(losses) != len(samples):
            raise RuntimeError("the trainer measured %d of %d lessons" % (len(losses), len(samples)))
        return said_all


def run_training(index_id, pairs=None, hparams=None, job=None, reason="", check=None, trial=None, fresh=False):
    """Run the real trainer for one index, install the adapter, reload llama-server.
    check(adapter) may say why the new weights must not be used, or "".
    If it says so with judge.Undecided, that does not count as harm.
    fresh: start from nothing, not from what he has now.
    trial: a method of methods.py to train a new adapter with. check() must refuse it, it is only for measuring.

    Returns a result dict. Never reports success unless the trainer wrote a file.
    """
    index_id = (weight_index.get_index(index_id) or {}).get("id") or index_id or "general"
    wait_for_motion(job)
    if stop_requested(job):
        return _canceled_result(index_id)
    rebuild_if_changed(job)
    binary = trainer_binary()
    if not binary:
        return {"ok": False, "error": "LoRA trainer not installed. Run: bash jetson-native/setup_lora_trainer.sh"}
    model = base_model_path()
    if not model:
        return {"ok": False, "error": "base model GGUF not found under %s/models" % INDEX_ROOT}
    if pairs is None:
        pairs = training_pairs(index_id, limit=100000)      # all of them, not only the newest 64
    if not pairs:
        return {"ok": False, "error": "no training pairs for index %s" % index_id}
    hp = clamp_hparams(hparams)
    batch_info = None
    hint = _FIX_BATCH_HINT[0]
    _FIX_BATCH_HINT[0] = None
    newest_batch = "fix model" in (reason or "").lower()
    new_count = None
    focus_pairs = None
    if newest_batch and isinstance(hint, dict):
        new_count = hint.get("new_count")
        focus_pairs = hint.get("focus_pairs")
    if newest_batch:
        archive_len = len(pairs)
        pairs = select_fix_model_batch(pairs, new_count=new_count, focus_pairs=focus_pairs)
        if not pairs:
            return {"ok": False, "error": "no training pairs for index %s" % index_id}
        hp["steps"] = fix_model_steps(len(pairs), hp.get("steps"))
        batch_info = {"archive_pairs": archive_len, "batch_pairs": len(pairs),
                      "newest_first": True, "passes": None}
    elif "web_learn" in (reason or "").lower():
        pairs = mix_replay_pairs(index_id, pairs)
    if not trial and not newest_batch and index_id not in ("router", "driving"):
        pairs = with_earlier(index_id, pairs)       # new lessons plus a balanced share of all earlier ones, so nothing is forgotten
    import experts
    learning = not trial and experts.still_learning(index_id) and index_id != "router"       # a router that chooses worse is never kept
    aside = []
    if not trial:
        pairs = experts.without_aside(index_id, pairs)
        if _trainer_supports_flag(binary, "--aside") and not learning and index_id != "router":     # with these it may refuse to give any weights. The router is tested after it, choice by choice
            aside = embed_pictures(experts.aside(index_id), job)
    pairs = mend_pictures(embed_pictures(pairs, job), job)
    aside = mend_pictures(aside, job)
    if stop_requested(job):
        return _canceled_result(index_id)
    if not pairs:
        return {"ok": False, "error": "none of the pictures for index %s could be encoded" % index_id}
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(LORAS_DIR, exist_ok=True)

    if job:
        update_job(job, state="running", message="Tokenizing %d training pairs..." % len(pairs))
    try:
        samples = build_samples(index_id, pairs, max_tokens=train_max_tokens(index_id))
    except Exception as e:
        if stop_requested(job):
            return _canceled_result(index_id)
        return {"ok": False, "error": "could not tokenize training pairs with llama-server: %s" % e}
    if stop_requested(job):
        return _canceled_result(index_id)
    if not samples:
        return {"ok": False, "error": "none of the %d training pairs fits in %d tokens" % (
            len(pairs), train_max_tokens(index_id))}
    data_info = training_data_info(samples)
    if job:
        # Show what kind of data this job trains on right away (from step 0).
        update_job(job, avg_step_s=None, **data_info)
    samples_path = os.path.join(TRAIN_DIR, "%s_samples.json" % index_id)
    with open(samples_path, "w") as f:
        json.dump({"samples": samples}, f)
    aside_path = os.path.join(TRAIN_DIR, "%s_aside.json" % index_id)
    if aside:
        try:
            aside = build_samples(index_id, aside, max_tokens=train_max_tokens(index_id))
        except Exception as e:
            print("[train] training without lessons set aside: %s" % e)
            aside = []
        with open(aside_path, "w") as f:
            json.dump({"samples": aside}, f)

    init = None if trial or fresh else current_lora(index_id)
    run_name = os.path.join(TRAIN_DIR, "%s_%x" % (index_id, (job or {}).get("seed") or 0))
    out_tmp, state = run_name + "_new.gguf", run_name + "_state.bin"
    _old_runs()
    if not os.path.exists(state):
        _remove_file(out_tmp)       # else this is its last good one, see --aside
    progress = os.path.join(TRAIN_DIR, "%s_progress.json" % index_id)
    if os.path.exists(progress):
        os.remove(progress)
    threads, nice_level, train_mode = train_resource_settings()
    req_accum = max(1, _env_int("AGENT_TRAIN_ACCUM", 4))
    eff_accum = min(req_accum, max(1, len(samples)))
    raw_steps = hp["steps"]
    hp["steps"] = scale_optimizer_steps(raw_steps, len(samples), eff_accum)
    base_lr = hp["lr"]
    hp["lr"] = scale_lr_for_accum(base_lr, eff_accum)
    import methods
    method = trial or (None if newest_batch or hparams else methods.adopted(index_id))
    if method:                  # what trials have shown to work better than the numbers above
        usual, eff_accum = eff_accum, min(method["accum"], max(1, len(samples)))
        hp["steps"] = trial["steps"] if trial else methods.steps_for(dict(method, accum=eff_accum), hp["steps"], usual, len(samples))
        hp["lr"] = method["lr"]
    if index_id == "router" and not (trial or hparams):
        hp["steps"] = int(math.ceil(experts.ROUTER_PASSES * len(samples) / float(eff_accum)))
        hp["lr"] = experts.ROUTER_LR
    if not trial:
        hp["lr"] *= experts.pace(index_id)
        if not init:
            hp["rank"] = max(hp["rank"], experts.room(index_id))
            hp["alpha"] = max(hp["alpha"], float(hp["rank"]))
    passes = training_passes(hp["steps"], eff_accum, len(samples))
    if batch_info is not None:
        batch_info["passes"] = passes
        batch_info["accum"] = eff_accum
        batch_info["optimizer_steps"] = hp["steps"]
        batch_info["sample_step_budget"] = raw_steps
    accum_note = "\u00d7%d samples/step" % eff_accum
    cmd = [binary, "--model", model, "--samples", samples_path, "--out", out_tmp,
           "--rank", str(hp["rank"]), "--alpha", str(hp["alpha"]), "--lr", repr(hp["lr"]),
           "--steps", str(hp["steps"]), "--threads", str(threads), "--progress", progress,
           "--max-tokens", str(train_max_tokens(index_id)),
           "--accum", str(eff_accum),
           "--targets", os.environ.get("AGENT_LORA_TARGETS", "q,k,v,o")]
    if _trainer_supports_flag(binary, "--lora-layers"):
        cmd += ["--lora-layers", str(max(0, _env_int("AGENT_LORA_LAYERS", 8)))]
    if _trainer_supports_flag(binary, "--shuffle"):
        cmd += ["--shuffle"]
    if init:
        cmd += ["--init", init]
        if not trial and _trainer_supports_flag(binary, "--grow"):
            cmd += ["--grow", str(experts.room(index_id))]
    cmd += frozen_flags(binary)
    if aside:
        cmd += ["--aside", aside_path, "--watch", str(max(1, int(math.ceil(len(samples) / float(eff_accum)))))]
    if not trial and _trainer_supports_flag(binary, "--enough"):
        cmd += ["--enough", str(experts.ENOUGH)]
    if _trainer_supports_flag(binary, "--state"):
        cmd += ["--state", state]
    else:
        print("tx1-lora-train is an older build: training interrupted by motion starts over. "
              "Run: bash jetson-native/setup_lora_trainer.sh")
    # TRT policy: idle -> pause TRT so training gets the RAM; user active -> keep TRT
    # awake unless free RAM is under AGENT_TRT_MIN_FREE_MB.
    try:
        import trt_detector
        trt_detector.apply_trt_policy(True)
    except Exception:
        pass
    if nice_level > 0:
        cmd = ["nice", "-n", str(nice_level)] + cmd
    if job:
        update_job(job, steps=hp["steps"], accum=eff_accum, passes=passes, lr=hp["lr"],
                   message="Training LoRA weights on TX1 (step 0/%d, %s)%s..." % (
                       hp["steps"], accum_note,
                       ", continuing from current adapter" if init else ", fresh adapter on base weights"))
    wait_for_motion(job)
    log_path = os.path.join(TRAIN_DIR, "%s_train.log" % index_id)
    with open(log_path, "w") as log:
        t_start = time.time()
        train_started_ts = t_start  # training-step clock (excludes tokenizing / web lookup)
        while True:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
            track_process(proc, "trainer")
            _TRAIN_PROC_MODE[0] = train_mode
            if stop_requested(job):
                _terminate_pids([proc.pid], 1.5, [proc])
            while proc.poll() is None:
                if stop_requested(job):
                    _terminate_pids([proc.pid], 1.5, [proc])
                    break
                if waits():                 # it was starting when that began
                    stop_for_motion()
                    continue
                time.sleep(1.0)
                try:
                    import trt_detector
                    # User arrived mid-run: yield CPU (nice) and let TRT wake if RAM allows.
                    if trt_detector.is_user_active() and _TRAIN_PROC_MODE[0] != "active":
                        _renice_trainer(proc, active_train_nice())
                        _TRAIN_PROC_MODE[0] = "active"
                    trt_detector.apply_trt_policy(True)
                except Exception:
                    pass
                elapsed = int(time.time() - t_start)
                if job:
                    try:
                        with open(progress) as f:
                            pr = json.load(f)
                        record_progress(job, pr, hp, len(samples), elapsed)
                        update_job(job, avg_step_s=average_step_seconds(
                            _train_elapsed_for_avg(pr, train_started_ts), pr.get("step")))
                        update_job(job, accum=eff_accum,
                                   message="Training LoRA weights on TX1 (step %s/%s \u00b7 %s, loss %s -> %s, %ds)..." % (
                                       pr.get("step", 0), pr.get("steps", hp["steps"]), accum_note,
                                       _fmt(pr.get("loss_start")), _fmt(pr.get("loss")), elapsed))
                    except Exception:
                        update_job(job, steps=hp["steps"], accum=eff_accum,
                                   message="Training LoRA weights on TX1 (step 0/%d, %s, %ds)%s..." % (
                                       hp["steps"], accum_note, elapsed,
                                       ", continuing from current adapter" if init else ", fresh adapter on base weights"))
            stdout = proc.stdout.read().decode("utf-8", "replace")
            untrack_process(proc, "trainer")
            if not stopped_for_motion(proc) or stop_requested(job):
                break
            stopped_at = time.time()
            if job:
                try:                        # it is looked at once a second: the last step may be missing
                    with open(progress) as f:
                        record_progress(job, json.load(f), hp, len(samples), int(stopped_at - t_start))
                except (OSError, IOError, ValueError):
                    pass
            wait_for_motion(job)
            waited = time.time() - stopped_at
            t_start += waited          # keep the wait out of the step times
            train_started_ts += waited
            if stop_requested(job):
                break
            print("[motion] training starts again")
    if _goes_on_later(job):
        return _canceled_result(index_id)       # with its state
    _remove_file(state)
    import study_log
    studied = study_log.ran(index_id, pairs, time.time() - t_start, trial=bool(trial), method={"lr": hp["lr"], "accum": eff_accum, "steps": hp["steps"], "lessons": len(samples), "why": reason})
    try:
        import trt_detector
        # Training finished: TRT resumes automatically.
        trt_detector.apply_trt_policy(False, start=trt_detector.is_user_active())
    except Exception:
        pass
    if job:
        try:
            with open(progress) as f:
                pr_final = json.load(f)
            record_progress(job, pr_final, hp, len(samples), int(time.time() - t_start))
            update_job(job, avg_step_s=average_step_seconds(
                _train_elapsed_for_avg(pr_final, train_started_ts), pr_final.get("step") or job.get("step")))
        except Exception:
            pass
    if stop_requested(job):
        try:
            if os.path.isfile(out_tmp):
                os.remove(out_tmp)
        except OSError:
            pass
        if job:
            update_job(job, state="canceled", finished=_now(),
                       message="Training canceled: agent shutting down")
        return _canceled_result(index_id)
    frozen_tidy()
    summary = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                summary = json.loads(line)
            except ValueError:
                pass
    harm = proc.returncode == 0 and bool(summary.get("aside")) and summary.get("good_step") == 0
    if proc.returncode != 0 or not (harm or os.path.isfile(out_tmp)):
        tail = ""
        try:
            with open(log_path) as f:
                tail = f.read()[-600:]
        except OSError:
            pass
        return {"ok": False, "error": "LoRA trainer failed (exit %s): %s" % (proc.returncode, tail.strip())}
    magic = b""
    if not harm:
        with open(out_tmp, "rb") as f:
            magic = f.read(4)
    if not harm and magic != b"GGUF":
        return {"ok": False, "error": "trainer output is not a GGUF file"}

    if stop_requested(job):
        return _canceled_result(index_id)
    bad = "he got worse at lessons of this skill that he does not train on" if harm else \
        divergence_reason(summary.get("loss_start"), summary.get("loss_end"))
    import judge
    against = ""
    if not bad and check:
        bad = check(out_tmp)
        if bad and learning and bad != "stopped" and not isinstance(bad, judge.Broken) and "too narrow" not in str(bad):       # too early to throw anything out: he builds on it
            against, bad = str(bad), ""
    if stop_requested(job):
        return _canceled_result(index_id)
    if not trial and not (fresh and bad):       # a fresh start that lost says nothing about the weights he has
        experts.learned(index_id, summary, bad, reason, harm=not isinstance(bad, judge.Undecided))
    if bad:
        try:
            if os.path.isfile(out_tmp):
                os.remove(out_tmp)
        except OSError:
            pass
        if job and not trial:
            update_job(job, rejected_reason=bad)
        return {"ok": False, "rejected": True, "index": index_id, "error": "new LoRA rejected: %s" % bad, "undecided": isinstance(bad, judge.Undecided),
                "loss_start": summary.get("loss_start"), "loss_end": summary.get("loss_end"),
                "kept_existing": current_lora(index_id)}
    wait_for_motion(job)      # reloading llama-server would take the motion planner away
    if stop_requested(job):
        return _canceled_result(index_id)
    if job:
        update_job(job, message="Saving new LoRA weights (previous adapter backed up to .bak)...")
    dest, backup = install_lora(index_id, out_tmp)
    record_training_result(index_id, summary.get("loss_end"))
    study_log.kept(studied)
    if reason != "practice":            # that counts its own, without the old lessons it mixes in
        import practice
        practice.trained(index_id, pairs)
    if stop_requested(job):
        return _canceled_result(index_id)
    if job:
        update_job(job, message="Loading the new weights...")
    reload_info = ensure_lora_loaded(dest)
    loaded = any(weight_index._same_path(p, dest) for p in _loaded_paths())
    result = {
        "ok": True,
        "index": index_id,
        "lora_path": dest,
        "backup": backup,
        "started_from": init or "base model (fresh LoRA)",
        "resumed": bool(summary.get("resumed")),
        "steps": summary.get("steps", hp["steps"]),
        "rank": summary.get("rank", hp["rank"]),
        "alpha": summary.get("alpha", hp["alpha"]),
        "lr": summary.get("lr", hp["lr"]),
        "samples": summary.get("samples", len(samples)),
        "accum": eff_accum,
        "passes": passes,
        "sample_step_budget": raw_steps,
        "base_lr": base_lr,
        "loss_start": summary.get("loss_start"),
        "loss_end": summary.get("loss_end"),
        "seconds": summary.get("seconds"),
        "lora_tensors": summary.get("lora_tensors"),
        "reload": reload_info,
        "loaded_by_server": loaded,
        "reason": reason,
    }
    if against:
        done, want = experts.hours(index_id)
        result["learning"] = {"why": against, "hours": done, "of": want}
    result.update(data_info)
    final_step = (job.get("step") if job else None) or summary.get("steps") or hp["steps"]
    # Use the trainer's own step clock only (not saving / reloading time).
    final_elapsed = summary.get("seconds")
    if final_elapsed is None:
        try:
            with open(progress) as f:
                final_elapsed = json.load(f).get("elapsed_s")
        except Exception:
            final_elapsed = None
    if final_elapsed is None and job and job.get("avg_step_s") is not None:
        result["avg_step_s"] = job.get("avg_step_s")
    else:
        if final_elapsed is None:
            try:
                final_elapsed = max(0.0, time.time() - train_started_ts)
            except NameError:
                final_elapsed = None
        result["avg_step_s"] = average_step_seconds(final_elapsed, final_step)
    if job:
        update_job(job, avg_step_s=result["avg_step_s"], **data_info)
    if batch_info is not None:
        result["batch"] = batch_info
        result["num_samples"] = len(samples)
    if not reload_info.get("ok"):
        result["warning"] = reload_info.get("detail")
    elif reload_info.get("restarted") and not loaded:
        result["warning"] = "llama-server restarted but did not list %s" % dest
    return result


def _fmt(x):
    try:
        return "%.2f" % float(x)
    except (TypeError, ValueError):
        return "?"


def maybe_auto_train(index_id):
    """Start a background incremental training job if enough new examples accumulated."""
    every = auto_train_every()
    if every <= 0:
        return None
    entry = weight_index.get_index(index_id)
    if entry is None:
        return None
    index_id = entry.get("id")
    usable = usable_example_count(index_id)
    try:
        done = int(entry.get("lora_trained_examples") or 0)
    except (TypeError, ValueError):
        done = 0
    if usable - done < every:
        return None
    if not trainer_binary():
        return None
    if _SHUTDOWN_EVENT.is_set():
        return None

    def worker(job):
        try:
            res = run_training(index_id, job=job, reason="auto incremental after Fix output / good ratings")
            if res.get("ok"):
                update_job(job, state="done", finished=_now(), result=res,
                           message="Incremental LoRA training done: loss %s -> %s" % (
                               _fmt(res.get("loss_start")), _fmt(res.get("loss_end"))))
            elif job_canceled(job) or _SHUTDOWN_EVENT.is_set():
                update_job(job, state="canceled", finished=_now(), message="Incremental training canceled")
            else:
                update_job(job, state="error", finished=_now(), error=res.get("error"),
                           message="Incremental LoRA training failed: %s" % res.get("error"))
        except Exception as e:
            update_job(job, state="error", finished=_now(), error=str(e), message="Training failed: %s" % e)

    job, _queued, _pos = submit_job(index_id, "auto_incremental", worker)
    return job


# ------------------------------------------------------------------ priority scheduler
# Single worker thread. High-priority FIFO queue: manual fix_model jobs.
# Low-priority FIFO queue: background web_learn / auto_incremental jobs.
# A high-priority job preempts a running low-priority job: web_learn is paused and
# re-queued at the front of the low queue (resumed once the high queue is empty);
# auto_incremental is simply canceled.

_HIGH_Q = []
_MED_Q = []   # user-directed web_learn (priority 1)
_LOW_Q = []   # idle-camera web_learn and auto_incremental (priority 2)
_RUNNERS = {}
_RUNNING_JOB = [None]
_SCHED_WORKER = [None]
_SCHED_CV = threading.Condition(TRAIN_LOCK)


def self_started(j):
    """Whether he began this training himself, to use idle time. Everything the operator queued comes first."""
    return isinstance(j, dict) and (j.get("kind") in ("router_train", "auto_incremental", "pc_test") or j.get("kind") in ("exam", "method_trial", "drive_contest") and j.get("source") == "idle" or _is_idle_job(j))


RESERVED = [lambda: ""]         # pc_train.py: why he leaves training to the PCs of his owner now, or ""
DRIVES = [lambda: ""]           # the same for the drives that a person queued: a PC takes them, or he does


def left_to_pcs(j):
    """Why this job waits although nothing else does, or "". What a person asked for never does, nor the test of what a PC trained."""
    if j.get("kind") == "drive_learn":
        return DRIVES[0]()
    return RESERVED[0]() if self_started(j) and j.get("kind") not in ("pc_test", "exam") else ""


def yield_to_pcs(drives=False):
    """A PC came on: what he trains by himself stops here, and waits. drives: a PC gets the queued drives, so his own training on them does, too."""
    with _SCHED_CV:
        job = _RUNNING_JOB[0]
        if job and job.get("state") == "running" and not job.get("pause_requested") and (drives if job.get("kind") == "drive_learn" else self_started(job)) and left_to_pcs(job):
            job.update(pause_requested=True, pause_reason="pc", message="Pausing, because a PC can train for him...")
            _kill_training_procs()


def _rank(j):
    return (self_started(j), _job_level(j))


def _order_locked():
    """All waiting jobs in the order they run: the operator's by priority, then his own, except where the operator moved them ("place")."""
    waiting = [j for j in list(_HIGH_Q) + list(_MED_Q) + list(_LOW_Q)
               if j.get("state") == "queued" and not j.get("cancel_requested")]
    waiting.sort(key=lambda j: (self_started(j), j.get("kind") != "router_train"))         # of his own the router first: every question depends on it
    order = sorted([j for j in waiting if j.get("place") is not None], key=lambda j: j["place"])
    if not order:
        return waiting
    for j in waiting:
        if j.get("place") is None:          # came later: behind the last one that is as important
            at = max([i + 1 for i, o in enumerate(order) if _rank(o) <= _rank(j)] or [0])
            order.insert(at, j)
    return order


def move_job(job_id, before=None):
    """The operator puts a waiting job in front of another one, or last without "before"."""
    with _SCHED_CV:
        order = _order_locked()
        job = next((j for j in order if j.get("job_id") == job_id), None)
        if job is None:
            return {"ok": False, "error": "That training has started or is gone."}
        order.remove(job)
        at = next((i for i, j in enumerate(order) if j.get("job_id") == before), None)
        if before is not None and at is None:
            return {"ok": False, "error": "The queue has changed. Try again."}
        order.insert(len(order) if at is None else at, job)
        for i, j in enumerate(order):
            j["place"] = i
        if _RUNNING_JOB[0] is not None and (not self_started(_RUNNING_JOB[0]) or _RUNNING_JOB[0].get("place") is not None):
            _RUNNING_JOB[0]["place"] = -1       # in case it is paused and goes on later
        _SCHED_CV.notify_all()
    save_queue()
    return {"ok": True}


def remove_job(job_id, reason="Removed from the queue"):
    """Take a waiting job out of the queue. The running one is not touched."""
    with _SCHED_CV:
        job = next((j for j in _order_locked() if j.get("job_id") == job_id), None)
        if job is None:
            return {"ok": False, "error": "That training has started or is gone."}
        job.update(state="canceled", cancel_requested=True, message=reason, error="canceled", finished=_now(), finished_ts=time.time())
        for q in (_HIGH_Q, _MED_Q, _LOW_Q):
            if job in q:
                q.remove(job)
        _RUNNERS.pop(job_id, None)
        if not _order_locked():
            _QUEUE_HOLD[0] = False
    save_queue()
    return {"ok": True}


def _queue_position_locked(job):
    order = _order_locked()
    for i, j in enumerate(order):
        if j is job:
            return i + 1
    return 0


def _queue_for_level(level):
    if level <= 0:
        return _HIGH_Q
    if level == 1:
        return _MED_Q
    return _LOW_Q


def _is_idle_job(j):
    return j is not None and j.get("kind") == "web_learn" and j.get("source") == "idle_camera"


def submit_job(index_id, kind, runner, source=None, fields=None):
    """Create a job and put it on the priority queue. Returns (job, queued, position)."""
    job = new_job(index_id, kind, source)
    level = priority_level_for(kind, source)
    job["priority_level"] = level
    job["source"] = source
    job["priority"] = {0: "high", 1: "medium", 2: "low"}[level]
    job["queued_at"] = _now()
    job.update(fields or {})
    with _SCHED_CV:
        _FIFO_SEQ[0] += 1
        job["fifo_seq"] = _FIFO_SEQ[0]
        job["state"] = "queued"
        # A new job releases restored jobs that were waiting for idle resume.
        _QUEUE_HOLD[0] = False
        if not _SHUTDOWN_EVENT.is_set():
            _PERSIST_FROZEN[0] = False
        _RUNNERS[job["job_id"]] = runner
        running = _RUNNING_JOB[0]
        if self_started(running) and not self_started(job) and running.get("place") is None \
                and not (level == 0 and running.get("kind") == "auto_incremental"):     # a fix makes that one needless
            # He uses idle time only: what the operator queues does not wait for it. It goes on afterwards.
            _queue_for_level(level).append(job)
            job["message"] = "Queued"
            if running.get("state") == "running" and not running.get("pause_requested"):
                running["pause_requested"] = True
                running["pause_reason"] = "directed"
                running["message"] = "Pausing for what you queued..."
                _kill_training_procs()
        elif level == 0:
            _HIGH_Q.append(job)
            if running is not None and running.get("priority_level", 2) != 0                     and running.get("state") == "running" and not paused():       # else it waits for its turn
                if running.get("kind") in ("web_learn", "lesson"):
                    running["pause_requested"] = True
                    running["message"] = "Pausing for Fix model..."
                else:
                    running["cancel_requested"] = True
                    running["state"] = "canceled"
                    running["message"] = "Interrupted by Fix model"
                    running["error"] = "canceled"
                    running["finished"] = _now()
                    running["finished_ts"] = time.time()
                _kill_training_procs()
        elif level == 1:
            _MED_Q.append(job)
            job["message"] = "Queued"
        else:
            _LOW_Q.append(job)
            job["message"] = "Queued"
        _ACTIVE_JOB[0] = (_RUNNING_JOB[0] or job)["job_id"]
        _ensure_worker_locked()
        _SCHED_CV.notify_all()
        running = _RUNNING_JOB[0]
        queued = not (running is job) and (running is not None or _queue_position_locked(job) > 1
                                           or job.get("state") != "running")
        # queued means it is not the job that will run immediately: something else is
        # running, or it sits behind another waiting job.
        pos = _queue_position_locked(job)
        if running is None and pos == 1:
            queued = False
            pos = 0
        elif running is not None:
            queued = True
    save_queue()
    return job, queued, pos


def _kill_training_procs():
    trainer_pids, trainer_procs = _collect(_TRAINER_PROCS, "tx1-lora-train")
    embed_pids, embed_procs = _collect(_EMBED_PROCS, "tx1-img-embed")
    _terminate_pids(trainer_pids, 1.5, trainer_procs)
    _terminate_pids(embed_pids, 1.5, embed_procs)


def _ensure_worker_locked():
    w = _SCHED_WORKER[0]
    if w is None or not w.is_alive():
        w = threading.Thread(target=_scheduler_loop)
        w.daemon = True
        _SCHED_WORKER[0] = w
        w.start()


def background_jobs_deferred(now=None):
    """True while the user is active: low-priority self-improvement jobs wait."""
    try:
        import trt_detector
        return trt_detector.is_user_active(now)
    except Exception:
        return False


def _next_job_locked():
    for q in (_HIGH_Q, _MED_Q, _LOW_Q):
        q[:] = [j for j in q if j.get("state") == "queued" and not j.get("cancel_requested")]
    order, defer = _order_locked(), background_jobs_deferred()
    for i, j in enumerate(order):
        # Hold idle / background jobs until the active cooldown expires, unless the operator put one before a job that doesn't wait.
        if defer and _job_level(j) >= 2 and not any(_job_level(k) < 2 for k in order[i + 1:]):
            j["message"] = "Waiting until you are idle (responsiveness first)"
            continue
        why = left_to_pcs(j)
        if why:
            j["message"] = why
            continue
        for q in (_HIGH_Q, _MED_Q, _LOW_Q):
            if j in q:
                q.remove(j)
        return j
    return None


def _history_path():
    return os.path.join(TRAIN_DIR, "history.json")


def history():
    """What came of the last jobs, newest first."""
    try:
        with open(_history_path(), encoding="utf-8") as f:
            return [h for h in json.load(f) if isinstance(h, dict)]
    except (OSError, IOError, ValueError):
        return []


_RESULT_SKILLS = {"driving": "Your driving", "router": "Choosing the right skill", "general": "General talk", "small_talk": "Small talk",
                  "vision_scene": "What he sees", "vision_overlay": "Pointing things out", "robot_control": "Driving plans",
                  "about_twisty": "Questions about himself"}
_EXTERNAL_RESULTS = {"pc_test": "Weights from your PC: ", "cloud_test": "Weights from Kaggle: "}
_RESULT_ALIASES = {"cancelled": "canceled", "canceled": "canceled", "error": "failed", "failed": "failed",
                   "refused": "rejected", "rejected": "rejected", "trained": "trained", "unclear": "unclear",
                   "later": "later", "test": "test", "tested": "tested", "prepared": "prepared", "no_change": "no_change"}


def _result_outcome(h):
    """What came of a job, in the words of the Results list. Old saved results are read from what they say."""
    kind, text = h.get("kind"), str(h.get("text") or "")
    if not kind and text.startswith(_EXTERNAL_RESULTS["pc_test"]):
        kind = "pc_test"
    outcome = _RESULT_ALIASES.get(h.get("outcome")) if isinstance(h.get("outcome"), str) else None
    if outcome in ("canceled", "failed"):
        return outcome
    result = h.get("result") if isinstance(h.get("result"), dict) else {}
    if kind in _EXTERNAL_RESULTS:
        prefix = _EXTERNAL_RESULTS[kind]
        said = text[len(prefix):] if text.startswith(prefix) else text
        low = said.strip().lower()
        if low.startswith("not used"):
            return "rejected"
        if low.startswith("in use") or low.startswith("kept, but"):
            return "trained"
        for kept in (h.get("kept"), result.get("kept")):
            if isinstance(kept, bool):
                return "trained" if kept else "rejected"
        if text == "His lessons are ready for your PC.":
            return "prepared"
        if text.startswith(("Test of the weights from your PC:", "Test of the weights from Kaggle:", "Lessons for your PC:", "Training failed:")):
            return "failed"
        if outcome:
            return outcome
        if text.startswith(("Packing lessons for your PC", "Testing the weights from")):
            return "later"
        return "no_change" if not h.get("steps") else "trained"

    if outcome and outcome != "trained":
        return outcome
    kept = h.get("kept", result.get("kept"))
    if kind == "camera_set":
        if kept == "new" or "The new training is in use." in text or "It is kept all the same" in text:
            return "trained"
        if kept in ("before", "plain") or "so the new training was not kept." in text:
            return "rejected"
    if kept is False or result.get("rejected") is True:
        return "rejected"
    if outcome == "trained":
        return outcome
    if kind in ("exam", "method_trial", "drive_contest") and h.get("outcome") in (None, "", "nothing", "done"):
        if text:
            return "tested"
    if kind in ("router_train", "auto_incremental") and ": not kept, because " in text:
        return "rejected"
    if kind == "lesson":
        if text.startswith("Trained, but the new weights were not kept"):
            return "rejected"
        if text.startswith("Trained. The new weights were kept"):
            return "trained"
    if kind == "fix_model" and (text.startswith("Done. New reply from the updated weights is ready.")
                               or text.startswith("Restored Fix model training done") or text.startswith("Learned your review")):
        return "trained"
    if kind == "web_learn" and text.startswith("Learned '") and text.endswith("LoRA active."):
        return "trained"
    if kept is True or h.get("steps"):
        return "trained"
    return "no_change"


def _friendly_pc(name):
    name = " ".join(str(name or "").split())
    if not name or name.upper() == "PC":
        return ""
    if name.upper() == "LAPTOP-E332EKGJ":
        return "Razer"
    return name


def history_for_page():
    """The results as the page shows them, including results saved before they had these labels. What is saved stays as it is."""
    jobs = history()
    out, past, adapters = [], None, None
    for h in jobs:
        d = dict(h)
        d["outcome"] = _result_outcome(h)
        kind = h.get("kind")
        text = str(h.get("text") or "")
        if not kind and text.startswith(_EXTERNAL_RESULTS["pc_test"]):
            kind = "pc_test"
        if kind in _EXTERNAL_RESULTS:
            index = h.get("index") or h.get("skill") or ""
            skill = h.get("skill_name") if isinstance(h.get("skill_name"), str) else ""
            if not skill and isinstance(index, str) and index:
                skill = _RESULT_SKILLS.get(index) or ""
                if not skill:
                    if adapters is None:
                        try:
                            with open(weight_index.INDEX_FILE, encoding="utf-8") as f:
                                data = json.load(f)
                            adapters = [a for a in data.get("adapters", []) if isinstance(a, dict)]
                        except (OSError, IOError, ValueError, AttributeError, TypeError):
                            adapters = []
                    name = next((a.get("name") for a in adapters if a.get("id") == index and a.get("name")), None)
                    skill = " ".join(str(name or index).replace("_", " ").split())
                    skill = skill[:1].upper() + skill[1:]
            if kind == "cloud_test":
                where = "on Kaggle"
            else:
                pc = _friendly_pc(h.get("pc_name"))
                prefix = _EXTERNAL_RESULTS["pc_test"]
                if not pc and text.startswith(prefix):
                    # Earlier versions did not save the PC with the result; the last few runs are still known.
                    if past is None:
                        try:
                            with open(os.path.join(TRAIN_DIR, "pc.json"), encoding="utf-8") as f:
                                data = json.load(f)
                            past = [r for r in (data.get("past") or []) if isinstance(r, dict)]
                        except (OSError, IOError, ValueError, AttributeError, TypeError):
                            past = []
                    found = set()
                    for r in past:
                        try:
                            close = abs(float(h.get("at")) - float(r.get("ended"))) <= 10.0
                        except (TypeError, ValueError):
                            close = False
                        if close and r.get("index") == h.get("index") and text == (prefix + str(r.get("said") or ""))[:3000]:
                            found.add(_friendly_pc(r.get("pc_name")))
                    if len(found) == 1:
                        pc = found.pop()
                where = "on your " + (pc or "PC")
            if skill:
                d["result_title"] = skill + " " + where
            else:
                d["result_title"] = "Training " + where
        elif not kind:
            d["result_title"] = "Training"
        out.append(d)
    return out


def clear_history():
    """A person clears the list of results. Weights, lessons and the time he spent are not touched."""
    try:
        os.remove(_history_path())
    except OSError:
        pass
    return {"ok": True}


def _remember_job(job):
    """Every job that leaves the queue leaves a line behind that says whether anything was trained."""
    if _SHUTDOWN_EVENT.is_set():
        return                      # it goes on after the restart
    res = job.get("result") if isinstance(job.get("result"), dict) else {}
    state, trained = job.get("state"), job.get("outcome")
    if not trained:
        trained = "trained" if state == "done" and res.get("steps") else {"done": "nothing", "canceled": "canceled"}.get(state, "failed")
    if job.get("kind") in _EXTERNAL_RESULTS:
        if state in ("canceled", "cancelled"):
            trained = "canceled"
        elif state != "done":
            trained = "failed"
        else:
            trained = _result_outcome({"kind": job.get("kind"), "outcome": job.get("outcome"), "kept": res.get("kept"),
                                       "text": str(job.get("message") or job.get("error") or ""), "steps": res.get("steps")})
    elif state == "done" and not job.get("outcome"):
        normalized = _result_outcome({"kind": job.get("kind"), "outcome": trained, "kept": res.get("kept"),
                                      "text": str(job.get("message") or job.get("error") or ""), "steps": res.get("steps")})
        if normalized != "no_change" or job.get("kind") == "camera_set":
            trained = normalized
    entry = {"kind": job.get("kind"), "index": job.get("index"), "topic": job.get("topic") or job.get("query"), "prompt": str(job.get("prompt") or "")[:90],
             "package": job.get("package"), "outcome": trained, "text": str(job.get("message") or job.get("error") or "")[:3000], "at": time.time(),
             "seconds": int(max(0, time.time() - float(job.get("started_ts") or time.time()))), "steps": res.get("steps"),
             "loss_start": res.get("loss_start"), "loss_end": res.get("loss_end")}
    if job.get("kind") == "pc_test" and job.get("pc_name"):
        entry["pc_name"] = str(job["pc_name"])
    try:
        os.makedirs(TRAIN_DIR, exist_ok=True)
        with open(_history_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(([entry] + history())[:60], f)
        os.replace(_history_path() + ".tmp", _history_path())
    except (OSError, IOError, TypeError, ValueError) as e:
        print("[train] the result could not be saved: %s" % e)


def _scheduler_loop():
    while True:
        with _SCHED_CV:
            while True:
                if _SHUTDOWN_EVENT.is_set():
                    return
                job = None if _QUEUE_HOLD[0] or motion_priority.held() or waits() else _next_job_locked()
                if job is not None:
                    break
                _SCHED_CV.wait(1.0)
            job["state"] = "running"
            job["started"], job["started_ts"] = _now(), time.time() - float(job.get("worked_s") or 0)
            job["pause_requested"] = job["was_running"] = False
            if job.get("resumes"):
                job["message"] = "Resuming..."
            _RUNNING_JOB[0] = job
            _ACTIVE_JOB[0] = job["job_id"]
            runner = _RUNNERS.get(job["job_id"])
        save_queue()
        try:
            if runner is not None:
                runner(job)
        except Exception as e:
            update_job(job, state="error", error=str(e), message="Training failed: %s" % e,
                       finished=_now())
        with _SCHED_CV:
            requeue = (job.get("pause_requested") and not job.get("cancel_requested")
                      and (job.get("kind") in ("web_learn", "lesson") or job.get("ram_preempt") or job.get("pause_reason") == "pc" or self_started(job))
                      and not _SHUTDOWN_EVENT.is_set())
            if requeue and (job.get("ram_preempt") or job.get("pause_reason") == "pc" or self_started(job)) and job.get("state") == "done" \
                    and isinstance(job.get("result"), dict) and job["result"].get("ok"):
                requeue = False  # finished successfully just before the pause: nothing to resume
            if requeue:
                job["pause_requested"] = False
                job["state"] = "queued"
                job["resumes"] = int(job.get("resumes") or 0) + 1
                if job.get("ram_preempt"):
                    job["ram_preempt"] = False
                    job["message"] = "Paused to free RAM for the camera detector - resumes when idle"
                elif job.get("pause_reason") == "directed":
                    job["message"] = "Paused for what you queued. It goes on when that is done"
                elif job.get("pause_reason") == "pc":
                    job["message"] = "Paused, because a PC can train for him"
                else:
                    job["message"] = "Paused for Fix model — will resume when queue is empty"
                job["pause_reason"] = None
                job["finished"] = job["error"] = None
                job.pop("finished_ts", None)
                job["worked_s"], job["started_ts"] = time.time() - float(job.get("started_ts") or time.time()), None
                places = [j["place"] for j in _order_locked() if j.get("place") is not None]
                if places and job.get("place") is None and not self_started(job):
                    job["place"] = min(places) - 1
                _queue_for_level(int(job.get("priority_level", 2) or 0)).insert(0, job)
            elif job.get("state") in ("queued", "running"):
                # Runner returned without a terminal state.
                job["state"] = "canceled" if job.get("cancel_requested") else "done"
                job["finished"] = _now()
                job["finished_ts"] = time.time()
            if not requeue:
                _RUNNERS.pop(job["job_id"], None)
                _remember_job(job)
            _RUNNING_JOB[0] = None
            _SCHED_CV.notify_all()
        save_queue()


def scheduler_snapshot():
    with TRAIN_LOCK:
        running = _RUNNING_JOB[0]
        queued = _order_locked()
        def pub(j):
            d = dict(j)
            d.pop("_runner", None)
            try:
                end = d.get("finished_ts") or d.get("waiting_since") or time.time()
                d["elapsed_s"] = int(max(0, end - float(d.get("started_ts") or end)))
            except (TypeError, ValueError):
                d["elapsed_s"] = 0
            return d
        return (pub(running) if running is not None else None), [pub(j) for j in queued]


def wait_for_job(job_id, timeout=60):
    deadline = time.time() + timeout
    while time.time() < deadline:
        st = job_status(job_id)
        if st.get("state") not in ("queued", "running"):
            return st
        time.sleep(0.05)
    return job_status(job_id)


# ------------------------------------------------------------------ persistent training queue

PERSIST_VERSION = 1
_PERSIST_LOCK = threading.RLock()
_PERSIST_FROZEN = [False]     # set once a clean shutdown snapshot is written
_PERSIST_ENABLED = [True]
_QUEUE_HOLD = [False]         # restored jobs wait until resume_pending_queue()
_FIFO_SEQ = [0]
_JOB_REBUILDERS = {}

_SPEC_KEYS = ("kind", "priority_level", "index", "provider", "source", "topic", "query",
              "include_images", "image_count", "steps", "lr", "rank", "alpha",
              "zoom_retry", "crop_box", "fix_batch_hint", "prompt", "bad_reply", "reply", "conversation_id", "message_id",
              "model", "hparams", "target_index", "camera_image_path",
              "resumes", "queued_at", "fifo_seq", "job_id",
              "was_running", "step", "place", "package", "seed")


def _weights_root():
    base = getattr(weight_index, "BASE_DIR", None)
    return base or weight_index.INDEX_ROOT


def queue_path():
    override = os.environ.get("AGENT_TRAINING_QUEUE_PATH")
    if override:
        return os.path.expanduser(override)
    return os.path.join(_weights_root(), "training_queue.json")


def queue_max():
    return max(1, _env_int("AGENT_TRAINING_QUEUE_MAX", 50))


def _json_safe(v, depth=0):
    if depth > 6:
        return None
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, dict):
        out = {}
        for k, x in v.items():
            try:
                out[str(k)] = _json_safe(x, depth + 1)
            except Exception:
                pass
        return out
    if isinstance(v, (list, tuple)):
        return [_json_safe(x, depth + 1) for x in v]
    try:
        return str(v)
    except Exception:
        return None


def job_to_spec(job, was_running=False):
    spec = {}
    for k in _SPEC_KEYS:
        if k in job and job.get(k) is not None:
            spec[k] = _json_safe(job.get(k))
    spec["kind"] = job.get("kind") or "auto_incremental"
    try:
        spec["priority_level"] = int(job.get("priority_level", priority_level_for(job.get("kind"), job.get("source"))))
    except (TypeError, ValueError):
        spec["priority_level"] = priority_level_for(job.get("kind"), job.get("source"))
    spec["priority"] = spec["priority_level"]
    if not spec.get("queued_at"):
        spec["queued_at"] = job.get("started") or _now()
    spec["resumes"] = int(job.get("resumes") or 0)
    if was_running or job.get("was_running"):
        spec["was_running"] = True
    else:
        spec.pop("was_running", None)
    return spec


def _pending_specs_locked():
    """Specs for the running job + every queued/paused job, in priority/FIFO order."""
    running = _RUNNING_JOB[0]
    levels = {0: [], 1: [], 2: []}
    if running is not None and running.get("state") in ("queued", "running") \
            and not running.get("cancel_requested"):
        lvl = int(running.get("priority_level", 2) or 0)
        levels[max(0, min(2, lvl))].append(job_to_spec(running, was_running=True))
    for lvl, q in ((0, _HIGH_Q), (1, _MED_Q), (2, _LOW_Q)):
        for j in q:
            if j.get("state") == "queued" and not j.get("cancel_requested"):
                levels[lvl].append(job_to_spec(j))
    specs = levels[0] + levels[1] + levels[2]
    kept, _removed = cleanup_queue_items(specs)
    return kept


def _write_specs(specs, path=None):
    path = path or queue_path()
    d = os.path.dirname(os.path.abspath(path))
    try:
        os.makedirs(d, exist_ok=True)
    except OSError:
        pass
    tmp = "%s.tmp.%d" % (path, os.getpid())
    payload = {"version": PERSIST_VERSION, "saved_at": _now(), "jobs": specs}
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=1, sort_keys=True)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError:
            pass
    os.replace(tmp, path)


def save_queue(force=False):
    """Atomically persist the pending training queue. Never raises."""
    if not _PERSIST_ENABLED[0]:
        return False
    with _PERSIST_LOCK:
        if _PERSIST_FROZEN[0] and not force:
            return False
        try:
            with _SCHED_CV:
                cleanup_pending_queues_locked()
                specs = _pending_specs_locked()
            _write_specs(specs)
            return True
        except Exception as e:
            try:
                sys.stderr.write("training queue save failed: %s\n" % e)
            except Exception:
                pass
            return False


def load_persisted_specs(path=None):
    """Read saved job specs. Missing file -> []. Corrupt file -> [] with a warning."""
    path = path or queue_path()
    if not os.path.isfile(path):
        return []
    try:
        with open(path) as f:
            data = json.load(f)
    except (IOError, OSError, ValueError) as e:
        sys.stderr.write("WARNING: ignoring unreadable training queue %s: %s\n" % (path, e))
        return []
    if isinstance(data, dict):
        jobs = data.get("jobs")
    else:
        jobs = data
    if not isinstance(jobs, list):
        sys.stderr.write("WARNING: ignoring malformed training queue %s\n" % path)
        return []
    out = []
    for s in jobs:
        if isinstance(s, dict) and s.get("kind"):
            out.append(s)
    return out


def register_job_rebuilder(kind, fn):
    """Register a factory spec -> runner(job) used to rebuild restored jobs."""
    _JOB_REBUILDERS[kind] = fn


def _rebuild_web(spec):
    if spec.get("source") == "idle_camera":
        return None        # he looks again after a restart
    topic = (spec.get("topic") or spec.get("query") or "").strip()
    if not topic:
        return None
    query = spec.get("query") or topic
    include_images = spec.get("include_images", True)
    try:
        image_count = int(spec.get("image_count") or 6)
    except (TypeError, ValueError):
        image_count = 6
    hparams = spec.get("hparams") if isinstance(spec.get("hparams"), dict) else None
    target_index = spec.get("target_index") or spec.get("index") or None

    def worker(job):
        import web_trainer
        try:
            web_trainer.run_web_learn(
                topic, query=query, include_images=bool(include_images),
                image_count=image_count, job=job, hparams=hparams,
                target_index=target_index,
            )
        except Exception as e:
            update_job(job, state="failed", error=str(e), message="Web learning crashed: %s" % e)
    return worker


def _finish_train_result(job, res, ok_msg, fail_msg):
    if res.get("ok"):
        update_job(job, state="done", finished=_now(), result=res, message=ok_msg)
    elif job_canceled(job) or _SHUTDOWN_EVENT.is_set():
        update_job(job, state="canceled", finished=_now(), message="Training canceled")
    elif res.get("paused"):
        pass
    else:
        update_job(job, state="error", finished=_now(), error=res.get("error"),
                   message="%s: %s" % (fail_msg, res.get("error")))


def _rebuild_auto(spec):
    index_id = spec.get("index") or "general"
    if spec.get("source") == "practice":
        import practice
        return practice.worker(index_id)

    def worker(job):
        try:
            res = run_training(index_id, job=job, reason="auto incremental (restored)")
            _finish_train_result(job, res, "Incremental LoRA training done: loss %s -> %s" % (
                _fmt(res.get("loss_start")), _fmt(res.get("loss_end"))), "Incremental LoRA training failed")
        except Exception as e:
            update_job(job, state="error", finished=_now(), error=str(e), message="Training failed: %s" % e)
    return worker


def _rebuild_fix(spec):
    index_id = spec.get("index") or "general"
    hint = spec.get("fix_batch_hint") if isinstance(spec.get("fix_batch_hint"), dict) else None
    prompt = spec.get("prompt")
    bad_reply = spec.get("bad_reply")
    provider = spec.get("provider")
    # Interrupted mid-training, or examples already logged: retrain locally (no API cost).
    try:
        step = int(spec.get("step") or 0)
    except (TypeError, ValueError):
        step = 0
    local_only = bool(hint) or step > 0 or not (prompt and provider) \
        or spec.get("source") == "review_queue"

    def worker(job):
        try:
            if not local_only:
                import agent_router
                saved = agent_router.saved_fix(prompt, bad_reply, index_id)
                if saved is None:       # an API is only asked when somebody presses the button
                    why = "He was restarted before %s had answered, so there was nothing to save. Press Fix model again if you still want it." % agent_router._provider_label(provider)
                    update_job(job, state="error", error=why, message=why, finished=_now())
                    return
                agent_router.train_fix(saved, prompt, bad_reply, job=job)
                return
            if hint:
                set_fix_batch_hint(focus_pairs=hint.get("focus_pairs"), new_count=hint.get("new_count"))
            res = run_training(index_id, job=job, reason="fix model (restored)")
            _finish_train_result(job, res, "Restored Fix model training done for index '%s'." % index_id,
                                 "Restored Fix model training failed")
        except Exception as e:
            update_job(job, state="error", finished=_now(), error=str(e),
                       message="Fix model failed: %s" % e)
    return worker


def _rebuild_lesson(spec):
    import practice
    return practice.lesson_worker(spec.get("index") or "general")


_DEFAULT_REBUILDERS = {
    "lesson": _rebuild_lesson,
    "web_learn": _rebuild_web,
    "auto_incremental": _rebuild_auto,
    "fix_model": _rebuild_fix,
}


def rebuild_persisted_job(spec):
    kind = spec.get("kind")
    fn = _JOB_REBUILDERS.get(kind) or _DEFAULT_REBUILDERS.get(kind)
    if fn is None:
        return None
    try:
        return fn(spec)
    except Exception as e:
        sys.stderr.write("WARNING: could not rebuild restored %s job: %s\n" % (kind, e))
        return None


def _spec_sort_key(item):
    i, s = item
    try:
        lvl = int(s.get("priority_level", s.get("priority", 2)))
    except (TypeError, ValueError):
        lvl = 2
    try:
        seq = int(s.get("fifo_seq"))
    except (TypeError, ValueError):
        seq = i
    return (self_started(s), max(0, min(2, lvl)), 0 if s.get("was_running") else 1, seq, i)


def _dedupe_key(s):
    kind = s.get("kind")
    if kind == "web_learn":
        return (kind, s.get("index"), (s.get("topic") or s.get("query") or "").strip().lower(), s.get("source"))
    if kind == "lesson":
        return (kind, s.get("message_id"))
    if kind == "auto_incremental":
        return (kind, s.get("index"))
    return None


def queue_held():
    return bool(_QUEUE_HOLD[0])


def restored_pending_count():
    with TRAIN_LOCK:
        n = 0
        for j in list(_HIGH_Q) + list(_MED_Q) + list(_LOW_Q):
            if j.get("state") == "queued" and j.get("restored"):
                n += 1
        return n


def restore_persisted_queue(path=None, hold=True):
    """Load saved jobs into the pending queues as restored jobs.

    With hold=True (default) the scheduler does not start them until
    resume_pending_queue() is called (idle auto-resume) or a new job is submitted.
    """
    specs = load_persisted_specs(path)
    specs, _cleaned = cleanup_queue_items(specs)
    ordered = [s for _, s in sorted(enumerate(specs), key=_spec_sort_key)]
    restored = []
    skipped = []
    seen = set()
    limit = queue_max()
    with _SCHED_CV:
        for s in ordered:
            if len(restored) >= limit:
                skipped.append(s)
                continue
            dk = _dedupe_key(s)
            if dk is not None:
                if dk in seen:
                    skipped.append(s)
                    continue
                seen.add(dk)
            runner = rebuild_persisted_job(s)
            if runner is None:
                skipped.append(s)
                continue
            kind = s.get("kind")
            index_id = s.get("index") or "general"
            job = new_job(index_id, kind, s.get("source"))
            try:
                lvl = int(s.get("priority_level", s.get("priority")))
            except (TypeError, ValueError):
                lvl = priority_level_for(kind, s.get("source"))
            lvl = max(0, min(2, lvl))
            job["priority_level"] = lvl
            job["priority"] = {0: "high", 1: "medium", 2: "low"}[lvl]
            job["source"] = s.get("source")
            for k in ("provider", "topic", "query", "include_images", "image_count", "zoom_retry",
                      "crop_box", "fix_batch_hint", "prompt", "bad_reply", "reply", "conversation_id", "message_id", "model", "hparams",
                      "queued_at", "place", "package", "seed"):
                if s.get(k) is not None:
                    job[k] = s.get(k)
            if s.get("was_running") and s.get("step"):
                job["step"], job["steps"] = s.get("step"), s.get("steps") or 0
                job["was_running"] = True
            try:
                job["resumes"] = int(s.get("resumes") or 0)
            except (TypeError, ValueError):
                job["resumes"] = 0
            _FIFO_SEQ[0] += 1
            job["fifo_seq"] = _FIFO_SEQ[0]
            job["restored"] = True
            job["restored_from"] = s.get("job_id")
            job["state"] = "queued"
            job["message"] = "Restored from last session - resumes when idle"
            _RUNNERS[job["job_id"]] = runner
            _queue_for_level(lvl).append(job)
            restored.append(job["job_id"])
        if restored and hold:
            _QUEUE_HOLD[0] = True
        if restored:
            _ACTIVE_JOB[0] = (_RUNNING_JOB[0] or {}).get("job_id") if _RUNNING_JOB[0] else None
    if skipped:
        sys.stderr.write("training queue restore: skipped %d saved job(s)\n" % len(skipped))
    if restored:
        save_queue()
    return {"ok": True, "restored": restored, "count": len(restored), "skipped": len(skipped),
            "held": bool(_QUEUE_HOLD[0])}


def resume_pending_queue():
    """Release restored jobs so the scheduler drains them in priority order."""
    with _SCHED_CV:
        was_held = _QUEUE_HOLD[0]
        _QUEUE_HOLD[0] = False
        pending = len([j for j in list(_HIGH_Q) + list(_MED_Q) + list(_LOW_Q) if j.get("state") == "queued"])
        if pending and not _SHUTDOWN_EVENT.is_set():
            _ensure_worker_locked()
        _SCHED_CV.notify_all()
    return {"ok": True, "released": bool(was_held), "pending": pending}


def prepare_shutdown_persist():
    """Snapshot running + paused + queued jobs before a clean shutdown stops them."""
    with _PERSIST_LOCK:
        if _PERSIST_FROZEN[0]:
            return False
        ok = False
        try:
            with TRAIN_LOCK:
                specs = _pending_specs_locked()
            if _PERSIST_ENABLED[0]:
                _write_specs(specs)
                ok = True
        except Exception as e:
            sys.stderr.write("training queue shutdown save failed: %s\n" % e)
        _PERSIST_FROZEN[0] = True
        return ok


# ------------------------------------------------------------------ responsiveness: threads / nice

_TRAIN_PROC_MODE = [None]


def _env_present(name):
    return name in os.environ and str(os.environ.get(name)).strip() != ""


def active_train_nice():
    return max(0, min(19, _env_int("AGENT_ACTIVE_TRAIN_NICE", 15)))


def train_resource_settings(now=None):
    """(threads, nice, mode) for a tx1-lora-train launch.

    active: AGENT_ACTIVE_TRAIN_THREADS (default 2), nice 15.
    idle:   AGENT_IDLE_TRAIN_THREADS (default AGENT_TRAIN_THREADS or 4), nice AGENT_IDLE_TRAIN_NICE (default 19): it gets all that is
            left over, but the wheels, the cameras and the page don't wait for it.
    """
    try:
        import trt_detector
        active = trt_detector.is_user_active(now)
    except Exception:
        active = False
    if active:
        threads = _env_int("AGENT_ACTIVE_TRAIN_THREADS", 2) if _env_present("AGENT_ACTIVE_TRAIN_THREADS")             else min(2, _env_int("AGENT_TRAIN_THREADS", 4))
        return max(1, threads), active_train_nice(), "active"
    threads = _env_int("AGENT_IDLE_TRAIN_THREADS", _env_int("AGENT_TRAIN_THREADS", 4))
    return max(1, threads), max(0, min(19, _env_int("AGENT_IDLE_TRAIN_NICE", 19))), "idle"


def _renice_trainer(proc, level):
    """Lower priority of a running trainer (and its children, e.g. under the nice wrapper)."""
    try:
        pid = proc.pid
    except Exception:
        return False
    ok = False
    pids = [pid]
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                with open("/proc/%s/stat" % name) as f:
                    st = f.read()
                ppid = int(st.rsplit(")", 1)[1].split()[1])
                if ppid == pid:
                    pids.append(int(name))
            except Exception:
                continue
    except Exception:
        pass
    for p in pids:
        try:
            cur = os.getpriority(os.PRIO_PROCESS, p)
            if cur < level:
                os.setpriority(os.PRIO_PROCESS, p, level)
            ok = True
        except Exception:
            pass
    return ok


# ------------------------------------------------------------------ divergence guard / rollback

def _finite(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if math.isnan(v) or math.isinf(v):
        return None
    return v


def divergence_reason(loss_start, loss_end):
    """Why a newly trained LoRA must not be installed, or "" if it is fine."""
    if loss_end is None:
        return ""
    end = _finite(loss_end)
    if end is None:
        return "final loss is not finite (%s)" % (loss_end,)
    start = _finite(loss_start)
    if loss_start is not None and start is None:
        return ""
    if start is not None and end > start * 1.5 + 0.5:
        return "final loss %.4f diverged from start loss %.4f" % (end, start)
    return ""


def record_training_result(index_id, loss_end):
    with weight_index._LOCK:
        data = weight_index._read()
        for entry in data.get("adapters", []):
            if entry.get("id") == index_id or entry.get("name") == index_id:
                v = _finite(loss_end)
                if v is not None:
                    entry["last_loss"] = v
                entry["last_trained_at"] = time.time()
                break
        weight_index._write(data)


def set_aside_lora(index_id):
    """Go back to the model's own weights for this index. The adapter file stays, renamed. Returns its new name."""
    cur = current_lora(index_id)
    if not cur:
        return None
    kept = "%s.%s.off" % (cur, time.strftime("%Y%m%d-%H%M%S"))
    os.replace(cur, kept)
    with weight_index._LOCK:
        data = weight_index._read()
        for e in data.get("adapters", []):
            if e.get("id") == index_id:
                e["path"], e["lora_path"], e["lora_trained_examples"] = "", None, 0
        weight_index._write(data)
    import study_log
    study_log.taken_back(index_id)
    return kept


def set_aside_bad_lessons():
    """Once for each fault: set aside the adapters it spoiled. Their good examples stay for later training.

    2: camera lessons were cut to the length of their long system prompt, which removed the question and
       most of the picture. The prompts are shortened too.
    3: idle learning trained on his own guesses of what he saw, and the router on its own past choices.
    4: web pictures were labelled with the topic even if their caption did not name it.
    """
    import agent_router
    with weight_index._LOCK:
        data = weight_index._read()
        had = int(data.get("camera_lessons") or 1)
        if had >= 4:
            return []
        new = dict((s["id"], s["system_prompt"]) for s in weight_index.STARTER_INDICES)
        ids = ["router"] if had < 3 else []
        for e in data.get("adapters", []):
            if had < 2 and "camera" in (e.get("tools") or []) and e.get("id") != "robot_control":
                prompt = e.get("system_prompt") or ""
                if e["id"] in new and prompt.startswith("You are the vision assistant of a Jetson TX1 robot"):
                    prompt = new[e["id"]]
                e["system_prompt"] = prompt.replace("\n" + agent_router.OVERLAY_INSTRUCTIONS, "")
                ids.append(e["id"])
            elif any((had < 3 and own_guess(r)) or _loose_web_label(r) for r in weight_index.load_examples(e.get("id"))):
                ids.append(e["id"])
        data["camera_lessons"] = 4
        weight_index._write(data)
    kept = [k for k in (set_aside_lora(i) for i in ids if not _passed_test(i)) if k]
    for k in kept:
        print("[train] set aside %s: it was trained on faulty examples" % k)
    return kept


def _passed_test(index_id):
    """Whether the adapter in use is the one a camera training set tested last."""
    import camera_set
    try:
        with open(os.path.join(camera_set.DIR, "result"), encoding="utf-8") as f:
            when = json.load(f)["when"]
        return index_id == camera_set.INDEX and os.path.getmtime(current_lora(index_id)) <= when
    except (OSError, ValueError, KeyError, TypeError):
        return False


def rollback_lora(index_id):
    """Restore <lora>.bak over the current LoRA for index_id."""
    entry = weight_index.get_index(index_id)
    if entry is None:
        return {"ok": False, "error": "unknown index %s" % index_id}
    index_id = entry.get("id")
    dest = lora_path_for(index_id)
    cur = current_lora(index_id)
    if cur:
        dest = cur
    backup = dest + ".bak"
    if not os.path.isfile(backup):
        return {"ok": False, "error": "no backup at %s" % backup}
    tmp = dest + ".rollback.tmp"
    _copy_fsync(backup, tmp)
    # Keep the replaced adapter as .bak so rollback can be undone.
    if os.path.isfile(dest):
        swap = dest + ".rollback.bak"
        _copy_fsync(dest, swap)
    os.replace(tmp, dest)
    swap = dest + ".rollback.bak"
    if os.path.isfile(swap):
        os.replace(swap, backup)
    with weight_index._LOCK:
        data = weight_index._read()
        for e in data.get("adapters", []):
            if e.get("id") == index_id:
                e["path"] = dest
                e["lora_path"] = dest
                e["lora_updated_at"] = _now()
                break
        weight_index._write(data)
    import study_log
    study_log.taken_back(index_id)
    info = ensure_lora_loaded(dest)
    return {"ok": True, "index": index_id, "lora_path": dest, "restored_from": backup, "reload": info}


def yield_running_trainer_to_user():
    """User input arrived: renice any running tx1-lora-train so the UI stays responsive."""
    level = active_train_nice()
    n = 0
    with _PROC_LOCK:
        procs = list(_TRAINER_PROCS)
    for proc in procs:
        try:
            if proc.poll() is None and _renice_trainer(proc, level):
                n += 1
        except Exception:
            pass
    if n:
        _TRAIN_PROC_MODE[0] = "active"
    return n

# ------------------------------------------------------------------ queue cleanup (dedupe newest, cap oldest lowest priority)

def _job_level(j):
    try:
        return max(0, min(2, int(j.get("priority_level", priority_level_for(j.get("kind"), j.get("source"))))))
    except (TypeError, ValueError):
        return 2


# Queued by the operator, so never dropped for another job on the same index
OPERATOR_KINDS = ("drive_learn", "camera_set")


def _is_background_spec(j):
    kind = j.get("kind")
    if kind in OPERATOR_KINDS:
        return False
    if kind in ("auto_incremental", "router_train"):
        return True
    if kind == "web_learn" and j.get("source") == "idle_camera":
        return True
    return _job_level(j) >= 2 and kind != "fix_model"


def queue_dedupe_key(j):
    """Duplicate identity: background jobs collapse per index; others per (kind, index[, topic])."""
    index_id = j.get("index") or "general"
    if _is_background_spec(j):
        return ("background", index_id)
    if j.get("kind") == "web_learn":
        topic = (j.get("topic") or j.get("query") or "").strip().lower()
        return ("web_learn", index_id, topic)
    # User fix jobs: only the same request (same prompt) is a duplicate; separate
    # Fix model requests on one index are distinct work and are all kept.
    prompt = (j.get("prompt") or "").strip().lower()
    if not prompt:
        return (j.get("kind"), index_id, "job", j.get("job_id") or id(j))
    return (j.get("kind"), index_id, prompt)


def _recency(j, pos):
    try:
        seq = int(j.get("fifo_seq"))
    except (TypeError, ValueError):
        seq = pos
    return (seq, pos)


def cleanup_queue_items(items, limit=None):
    """Common-sense cleanup of queued jobs/specs (in queue order).

    1. Remove duplicates first, keeping the NEWEST entry of each duplicate group
       (it inherits the best/highest priority any duplicate had, and missing
       params are filled from the older duplicates).
    2. If still over the cap, drop the oldest lowest-priority entries first, so
       newest and user-requested jobs are kept.
    Returns (kept_in_original_order, removed).
    """
    if limit is None:
        limit = queue_max()
    items = list(items)
    groups = {}
    for pos, j in enumerate(items):
        groups.setdefault(queue_dedupe_key(j), []).append((pos, j))
    keep_pos = set()
    removed = []
    for key, members in groups.items():
        newest_pos, newest = max(members, key=lambda pj: _recency(pj[1], pj[0]))
        best_lvl = min(_job_level(j) for _, j in members)
        if _job_level(newest) != best_lvl:
            newest["priority_level"] = best_lvl
            newest["priority"] = {0: "high", 1: "medium", 2: "low"}[best_lvl]
        for pos, j in members:
            if pos == newest_pos:
                continue
            for k, v in j.items():
                if newest.get(k) is None and v is not None:
                    newest[k] = v
            removed.append(j)
        keep_pos.add(newest_pos)
    kept = [(pos, j) for pos, j in enumerate(items) if pos in keep_pos]
    if len(kept) > limit:
        # Evict lowest priority (largest level) first, then oldest.
        victims = sorted(kept, key=lambda pj: (-_job_level(pj[1]), _recency(pj[1], pj[0])))
        drop = set()
        for pos, j in victims:
            if len(kept) - len(drop) <= limit:
                break
            drop.add(pos)
            removed.append(j)
        kept = [(pos, j) for pos, j in kept if pos not in drop]
    return [j for _, j in kept], removed


def cleanup_pending_queues_locked():
    """Apply cleanup to the in-memory pending queues. Caller holds the scheduler lock."""
    entries = []
    running = _RUNNING_JOB[0]
    for q in (_HIGH_Q, _MED_Q, _LOW_Q):
        for j in q:
            if j.get("state") == "queued" and not j.get("cancel_requested"):
                entries.append(j)
    # A queued background job for the index that is training right now is redundant.
    if running is not None and running.get("state") == "running" and _is_background_spec(running):
        rkey = queue_dedupe_key(running)
        for j in list(entries):
            if _is_background_spec(j) and queue_dedupe_key(j) == rkey:
                for q in (_HIGH_Q, _MED_Q, _LOW_Q):
                    if j in q:
                        q.remove(j)
                j["state"] = "canceled"
                j["cancel_requested"] = True
                j["message"] = "Removed by queue cleanup (already training this index)"
                j["finished"] = _now()
                _RUNNERS.pop(j.get("job_id"), None)
                entries.remove(j)
    if len(entries) <= 1:
        return []
    kept, removed = cleanup_queue_items(entries)
    if not removed:
        return []
    kept_ids = set(id(j) for j in kept)
    for q in (_HIGH_Q, _MED_Q, _LOW_Q):
        q[:] = [j for j in q if id(j) in kept_ids or j.get("state") != "queued"]
    # A kept job whose priority was raised by a duplicate moves to that queue.
    for j in kept:
        lvl = _job_level(j)
        target = _queue_for_level(lvl)
        for q in (_HIGH_Q, _MED_Q, _LOW_Q):
            if q is not target and j in q:
                q.remove(j)
                target.append(j)
    for j in removed:
        j["state"] = "canceled"
        j["cancel_requested"] = True
        j["message"] = "Removed by queue cleanup (duplicate or over the %d-job limit)" % queue_max()
        j["finished"] = _now()
        _RUNNERS.pop(j.get("job_id"), None)
    return removed

# ------------------------------------------------------------------ free RAM for TRT by preempting idle training

_PREEMPT_LOCK = threading.Lock()
_PREEMPT_ACTIVE = [False]


def is_background_training_job(job):
    """Low-priority self-improvement job (idle camera, auto incremental, router)."""
    if not isinstance(job, dict):
        return False
    if job.get("kind") == "fix_model":
        return False
    if job.get("kind") == "web_learn" and job.get("source") != "idle_camera":
        return False
    return _job_level(job) >= 2


def running_job():
    with TRAIN_LOCK:
        return _RUNNING_JOB[0]


def preempt_idle_training_for_ram(wait_s=2.5):
    """Pause the running LOW-priority background training job and re-queue it.

    The job goes back to the front of the low-priority queue and runs again when
    the TX1 is idle (its dataset is already on the SSD). User-requested Fix model /
    Learn jobs are never touched. Waits at most wait_s for the trainer to exit.
    Returns a dict describing what happened.
    """
    if not _PREEMPT_LOCK.acquire(False):
        return {"preempted": False, "reason": "preemption already in progress"}
    try:
        with _SCHED_CV:
            job = _RUNNING_JOB[0]
            if job is None or job.get("state") != "running":
                return {"preempted": False, "reason": "no running job"}
            if not is_background_training_job(job):
                return {"preempted": False, "reason": "running job is user-requested",
                        "job_id": job.get("job_id")}
            if job.get("cancel_requested"):
                return {"preempted": False, "reason": "job already canceling"}
            if job.get("ram_preempt"):
                return {"preempted": False, "reason": "already preempted", "job_id": job.get("job_id")}
            job["ram_preempt"] = True
            job["pause_requested"] = True
            job["pause_reason"] = "ram"
            job["message"] = "Paused to free RAM for the camera detector - will resume when idle"
            _PREEMPT_ACTIVE[0] = True
        _kill_training_procs()
        deadline = time.time() + max(0.0, float(wait_s))
        while time.time() < deadline:
            with TRAIN_LOCK:
                still = _RUNNING_JOB[0] is job
            with _PROC_LOCK:
                alive = [p for p in list(_TRAINER_PROCS) + list(_EMBED_PROCS) if p.poll() is None]
            if not still and not alive:
                break
            time.sleep(0.05)
        save_queue()
        return {"preempted": True, "job_id": job.get("job_id"), "index": job.get("index"),
                "kind": job.get("kind"), "requeued": job.get("state") == "queued"}
    finally:
        _PREEMPT_ACTIVE[0] = False
        _PREEMPT_LOCK.release()


def _rebuild_router(spec):
    def worker(job):
        try:
            import agent_router
            agent_router.router_job(job, "router auto training (restored)")
        except Exception as e:
            update_job(job, state="error", finished=_now(), error=str(e),
                       message="Router training failed: %s" % e)
    return worker

_DEFAULT_REBUILDERS["router_train"] = _rebuild_router
