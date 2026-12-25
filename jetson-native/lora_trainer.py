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
new adapter is written this module restarts llama-server using the launch
script that start_agent.sh records in <weights>/llama_launch.sh.

Python 3.6 compatible. Stdlib only.
"""
import os
import re
import sys
import json
import time
import shutil
import signal
import threading
import subprocess
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_index

INDEX_ROOT = weight_index.INDEX_ROOT
LORAS_DIR = os.path.join(INDEX_ROOT, "loras")
TRAIN_DIR = os.path.join(INDEX_ROOT, "training")
LAUNCH_SCRIPT = os.path.join(INDEX_ROOT, "llama_launch.sh")
SERVER_PID_FILE = os.path.join(INDEX_ROOT, "llama_server.pid")

TRAIN_LOCK = threading.RLock()
_JOBS = {}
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


def auto_train_every():
    return _env_int("AGENT_AUTO_TRAIN_EVERY", 5)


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
    if found:
        return found
    local = os.path.join(HERE, "lora", "tx1-lora-train")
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

def training_pairs(index_id, limit=64):
    """Turn logged records into (prompt, ideal_reply) training pairs.

    good            -> the reply that was rated good
    correction      -> the user's correction
    teacher_correction (Fix output) -> corrected_reply
    fix_model batch -> ideal_reply
    Plain chat logs and 'bad' ratings are not targets.
    """
    pairs = []
    seen = set()
    for r in weight_index.load_examples(index_id):
        prompt = (r.get("prompt") or "").strip()
        if not prompt:
            continue
        kind = r.get("type")
        target = ""
        if kind == "good":
            target = r.get("response") or ""
        elif kind in ("correction", "teacher_correction"):
            target = r.get("correction") or r.get("corrected_reply") or ""
        elif kind in ("fix_model_example", "web_learn_example"):
            target = r.get("ideal_reply") or r.get("response") or ""
        target = (target or "").strip()
        if not target:
            continue
        img_emb = (r.get("image_emb") or "").strip()
        key = (prompt, target, img_emb)
        if key in seen:
            continue
        seen.add(key)
        item = {"prompt": prompt, "reply": target, "source": r.get("source") or kind}
        if img_emb and os.path.isfile(img_emb):
            item["image_emb"] = img_emb
            if r.get("image_pos") is not None:
                item["image_pos"] = int(r.get("image_pos"))
        pairs.append(item)
    return pairs[-limit:]


def usable_example_count(index_id):
    return len(training_pairs(index_id, limit=100000))


# ------------------------------------------------------------------ chat formatting

def _role(role):
    role = role or "user"
    return role[:1].upper() + role[1:].lower()


def format_chat(system, prompt, reply=None):
    """SmolVLM / SmolLM2 chat format used by llama-server for this model."""
    text = "<|im_start|>"
    if system:
        text += "System: " + system.strip() + "<end_of_utterance>\n"
    text += "User: " + prompt.strip() + "<end_of_utterance>\n"
    text += "Assistant:"
    if reply is not None:
        text += " " + reply.strip() + "<end_of_utterance>"
    return text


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


def build_samples(index_id, pairs, base_url=None, max_tokens=256):
    entry = weight_index.get_index(index_id) or {}
    system = entry.get("system_prompt") or ""
    samples = []
    for p in pairs:
        pre = format_chat(system, p["prompt"])
        full = format_chat(system, p["prompt"], p["reply"])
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
        if len(ft) > max_tokens:
            drop = len(ft) - max_tokens
            ft = ft[drop:]
            loss_from = max(1, loss_from - drop)
        if len(ft) <= loss_from:
            continue
        sm = {"tokens": ft, "loss_from": loss_from}
        img_emb = (p.get("image_emb") or "").strip()
        if img_emb and os.path.isfile(img_emb):
            sm["image_emb"] = img_emb
            if p.get("image_pos") is not None:
                ipos = int(p.get("image_pos"))
            else:
                # Place visual prefix embeddings right after the system/user header.
                hdr = "<|im_start|>" + (("System: " + system.strip() + "<end_of_utterance>\n") if system else "") + "User:"
                try:
                    ipos = len(tokenize(hdr, base_url))
                except Exception:
                    ipos = 1
            if ipos < 0:
                ipos = 0
            if ipos > loss_from:
                ipos = loss_from
            sm["image_pos"] = ipos
        samples.append(sm)
    return samples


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


def new_job(index_id, kind):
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
            "finished": None,
            "result": None,
            "error": None,
        }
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


def job_status(job_id=None):
    with TRAIN_LOCK:
        if not job_id:
            job_id = _ACTIVE_JOB[0]
        job = _JOBS.get(job_id) if job_id else None
        if job is None:
            return {"ok": True, "state": "idle", "message": "No training job"}
        out = dict(job)
        out["ok"] = True
        return out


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
    _SHUTDOWN_EVENT.set()
    canceled_jobs = []
    with TRAIN_LOCK:
        for job in _JOBS.values():
            if job.get("state") in ("queued", "running"):
                job["state"] = "canceled"
                job["message"] = "Training canceled: agent shutting down"
                job["error"] = "canceled"
                job["finished"] = _now()
                canceled_jobs.append(job.get("job_id"))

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


def restart_llama_server(timeout=240):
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


def _loaded_paths():
    return [a.get("path", "") for a in weight_index.get_lora_adapters()]


def ensure_lora_loaded(path):
    """Make sure llama-server has this LoRA file loaded (restart if it is new or rewritten)."""
    for p in _loaded_paths():
        if weight_index._same_path(p, path):
            return restart_llama_server()
    return restart_llama_server()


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

def run_training(index_id, pairs=None, hparams=None, job=None, reason=""):
    """Run the real trainer for one index, install the adapter, reload llama-server.

    Returns a result dict. Never reports success unless the trainer wrote a file.
    """
    index_id = (weight_index.get_index(index_id) or {}).get("id") or index_id or "general"
    if _SHUTDOWN_EVENT.is_set():
        return _canceled_result(index_id)
    binary = trainer_binary()
    if not binary:
        return {"ok": False, "error": "LoRA trainer not installed. Run: bash jetson-native/setup_lora_trainer.sh"}
    model = base_model_path()
    if not model:
        return {"ok": False, "error": "base model GGUF not found under %s/models" % INDEX_ROOT}
    if pairs is None:
        pairs = training_pairs(index_id)
    if not pairs:
        return {"ok": False, "error": "no training pairs for index %s" % index_id}
    hp = clamp_hparams(hparams)
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(LORAS_DIR, exist_ok=True)

    if job:
        update_job(job, state="running", message="Tokenizing %d training pairs..." % len(pairs))
    try:
        samples = build_samples(index_id, pairs)
    except Exception as e:
        if _SHUTDOWN_EVENT.is_set():
            return _canceled_result(index_id)
        return {"ok": False, "error": "could not tokenize training pairs with llama-server: %s" % e}
    if _SHUTDOWN_EVENT.is_set():
        return _canceled_result(index_id)
    if not samples:
        return {"ok": False, "error": "no usable tokenized samples"}
    samples_path = os.path.join(TRAIN_DIR, "%s_samples.json" % index_id)
    with open(samples_path, "w") as f:
        json.dump({"samples": samples}, f)

    init = current_lora(index_id)
    out_tmp = os.path.join(TRAIN_DIR, "%s_new.gguf" % index_id)
    if os.path.exists(out_tmp):
        os.remove(out_tmp)
    progress = os.path.join(TRAIN_DIR, "%s_progress.json" % index_id)
    if os.path.exists(progress):
        os.remove(progress)
    threads = _env_int("AGENT_TRAIN_THREADS", 4)
    cmd = [binary, "--model", model, "--samples", samples_path, "--out", out_tmp,
           "--rank", str(hp["rank"]), "--alpha", str(hp["alpha"]), "--lr", repr(hp["lr"]),
           "--steps", str(hp["steps"]), "--threads", str(threads), "--progress", progress,
           "--max-tokens", str(_env_int("AGENT_TRAIN_MAX_TOKENS", 192)),
           "--accum", "1",
           # Top-N layer LoRA: only the last N layers get adapters (0 = all layers).
           # When resuming, the trainer keeps whatever layers the existing adapter has.
           "--lora-layers", str(max(0, _env_int("AGENT_LORA_LAYERS", 8))),
           "--targets", os.environ.get("AGENT_LORA_TARGETS", "q,k,v,o")]
    if init:
        cmd += ["--init", init]
    if job:
        update_job(job, steps=hp["steps"],
                   message="Training LoRA weights on TX1 (step 0/%d)%s..." % (
                       hp["steps"], ", continuing from current adapter" if init else ", fresh adapter on base weights"))
    log_path = os.path.join(TRAIN_DIR, "%s_train.log" % index_id)
    with open(log_path, "w") as log:
        t_start = time.time()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)
        track_process(proc, "trainer")
        if _SHUTDOWN_EVENT.is_set():
            _terminate_pids([proc.pid], 1.5, [proc])
        while proc.poll() is None:
            if _SHUTDOWN_EVENT.is_set():
                _terminate_pids([proc.pid], 1.5, [proc])
                break
            time.sleep(1.0)
            elapsed = int(time.time() - t_start)
            if job:
                try:
                    with open(progress) as f:
                        pr = json.load(f)
                    update_job(job, step=pr.get("step", 0), steps=pr.get("steps", hp["steps"]),
                               loss=pr.get("loss"), loss_start=pr.get("loss_start"),
                               message="Training LoRA weights on TX1 (step %s/%s, loss %s -> %s, %ds)..." % (
                                   pr.get("step", 0), pr.get("steps", hp["steps"]),
                                   _fmt(pr.get("loss_start")), _fmt(pr.get("loss")), elapsed))
                except Exception:
                    update_job(job, steps=hp["steps"],
                               message="Training LoRA weights on TX1 (step 0/%d, %ds)%s..." % (
                                   hp["steps"], elapsed,
                                   ", continuing from current adapter" if init else ", fresh adapter on base weights"))
        stdout = proc.stdout.read().decode("utf-8", "replace")
        untrack_process(proc, "trainer")
    if _SHUTDOWN_EVENT.is_set():
        try:
            if os.path.isfile(out_tmp):
                os.remove(out_tmp)
        except OSError:
            pass
        if job:
            update_job(job, state="canceled", finished=_now(),
                       message="Training canceled: agent shutting down")
        return _canceled_result(index_id)
    if proc.returncode != 0 or not os.path.isfile(out_tmp):
        tail = ""
        try:
            with open(log_path) as f:
                tail = f.read()[-600:]
        except OSError:
            pass
        return {"ok": False, "error": "LoRA trainer failed (exit %s): %s" % (proc.returncode, tail.strip())}
    summary = {}
    for line in stdout.splitlines():
        line = line.strip()
        if line.startswith("{"):
            try:
                summary = json.loads(line)
            except ValueError:
                pass
    with open(out_tmp, "rb") as f:
        magic = f.read(4)
    if magic != b"GGUF":
        return {"ok": False, "error": "trainer output is not a GGUF file"}

    if _SHUTDOWN_EVENT.is_set():
        return _canceled_result(index_id)
    if job:
        update_job(job, message="Saving new LoRA weights (previous adapter backed up to .bak)...")
    dest, backup = install_lora(index_id, out_tmp)
    if _SHUTDOWN_EVENT.is_set():
        return _canceled_result(index_id)
    if job:
        update_job(job, message="Hot-swapping weights: reloading llama-server with the new LoRA...")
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
        "loss_start": summary.get("loss_start"),
        "loss_end": summary.get("loss_end"),
        "seconds": summary.get("seconds"),
        "lora_tensors": summary.get("lora_tensors"),
        "reload": reload_info,
        "loaded_by_server": loaded,
        "reason": reason,
    }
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
    if training_busy() or _SHUTDOWN_EVENT.is_set():
        return None
    job = new_job(index_id, "auto_incremental")

    def worker():
        try:
            res = run_training(index_id, job=job, reason="auto incremental after Fix output / good ratings")
            if res.get("ok"):
                update_job(job, state="done", finished=_now(), result=res,
                           message="Incremental LoRA training done: loss %s -> %s" % (
                               _fmt(res.get("loss_start")), _fmt(res.get("loss_end"))))
            else:
                update_job(job, state="error", finished=_now(), error=res.get("error"),
                           message="Incremental LoRA training failed: %s" % res.get("error"))
        except Exception as e:
            update_job(job, state="error", finished=_now(), error=str(e), message="Training failed: %s" % e)

    t = threading.Thread(target=worker)
    t.daemon = True
    t.start()
    return job
