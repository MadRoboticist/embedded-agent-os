#!/usr/bin/env python3
"""Trains one of his skills on a free GPU at Kaggle, in the account of his owner, and brings the weights home.

  1. The lessons of the skill that a person picked are turned into tokens here and put into the trainer, lora/gpu_lora_train.py.
     That goes to Kaggle as one private script. Nothing leaves the house before somebody presses the button.
  2. He asks every POLL_S how far it is. He may be off in between.
  3. He fetches the weights and deletes the script at Kaggle, with the lessons in it.
  4. He tests them here on lessons that were never sent, against the weights he has. Only if they are better they are used.

What stays at home: every lesson with a picture, and the lessons for the test. The key is kept like the other API keys, and no
answer of this program shows it. cloud.json says how far he is. Python 3.6, standard library only. Test: test_cloud_train.py"""
import base64
import gzip
import hashlib
import json
import math
import os
import threading
import time
import urllib.error
import urllib.request
import uuid

import agent_router
import exam
import experts
import lora_trainer
import study_log
import weight_index

API = os.environ.get("KAGGLE_API", "https://api.kaggle.com/v1/")
SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "lora", "gpu_lora_train.py")
# The model that setup_vlm.sh installs. Weights only fit the model that they were trained with
BASE = {"url": "https://huggingface.co/ggml-org/SmolVLM-500M-Instruct-GGUF/resolve/main/SmolVLM-500M-Instruct-Q8_0.gguf",
        "sha256": "9d4612de6a42214499e301494a3ecc2be0abdd9de44e663bda63f1152fad1bf4"}
GPU = "NvidiaTeslaT4"
LEAST = 24                      # lessons without pictures. With fewer there are too few left to test with
TESTS, MOST = 16, 3000          # at most so many lessons are kept for the test, and so many are sent
MOST_SCRIPT = 700000            # bytes. Newer lessons go first
MOST_FILE = 64 << 20
POLL_S, LONGEST_S, NEW_S = 60.0, 13 * 3600.0, 600.0
BETTER = 0.98                   # his mean loss on the test lessons has to fall at least to this part of what it was
NEVER = ("driving",)            # it learns from pictures only
KIND = "cloud_test"
AWAY = ("packing", "queued", "running", "fetching", "testing")
READY = False                   # Kaggle allows no commercial use, and another service isn't connected yet. Until then nothing can be sent
_LOCK, _WAKE, _THREAD, _SKILLS = threading.RLock(), threading.Event(), [None], {"mark": None, "rows": None, "busy": False}


class Problem(Exception):
    """In words for a person."""


class Refused(Problem):
    """Kaggle doesn't take the key."""


def _path(name="cloud.json"):
    return os.path.join(lora_trainer.TRAIN_DIR, name)


def _read(name="cloud.json"):
    with _LOCK:
        try:
            with open(_path(name), encoding="utf-8") as f:
                got = json.load(f)
            return got if isinstance(got, dict) else {}
        except (OSError, IOError, ValueError):
            return {}


def _write(data, name="cloud.json"):
    with _LOCK:
        os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)
        with open(_path(name) + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(_path(name) + ".tmp", _path(name))


def _run():
    return _read().get("run") or {}


def _set(run_id, **what):
    """Changes the run, unless it was stopped or another one began. Returns whether it did."""
    with _LOCK:
        data = _read()
        run = data.get("run") or {}
        if run.get("id") != run_id or run.get("state") not in AWAY:
            return False
        run.update(what)
        if run["state"] not in AWAY:
            run["ended"] = time.time()
            data["past"] = ([dict((k, run.get(k)) for k in ("id", "index", "name", "state", "said", "ended"))] + (data.get("past") or []))[:12]
        data["run"] = run
        _write(data)
        return True


# ---------------------------------------------------------------- the key

def _key_path():
    return os.path.join(agent_router.config_dir(), "kaggle_key")


def _key():
    """{"user", "key", "old"}: old is a key of the kind that came as kaggle.json."""
    try:
        with open(_key_path(), encoding="utf-8") as f:
            got = json.load(f)
        return got if got.get("user") and got.get("key") else {}
    except (OSError, IOError, ValueError, AttributeError):
        return {}


def save_key(text):
    """Keeps a key that Kaggle accepts: a token, or what is in a kaggle.json."""
    text = (text or "").strip()
    try:
        old = json.loads(text)
        who = {"user": str(old["username"]).strip(), "key": str(old["key"]).strip(), "old": True}
    except (ValueError, KeyError, TypeError):
        who = {"user": "", "key": text, "old": False}
    if not 16 <= len(who["key"]) <= 4000 or any(c.isspace() for c in who["key"]):
        raise Problem("That doesn't look like a Kaggle key. Copy the whole token.")
    if not who["old"]:
        got = _call("security.OAuthService", "IntrospectToken", {"token": who["key"]}, who)
        who["user"] = str(got.get("username") or "")
        if not got.get("active") or not who["user"]:
            raise Refused("Kaggle doesn't know this key. Make a new one and copy all of it.")
    hours = _quota(who)             # also shows whether an old key is good
    agent_router._atomic_write_secret(_key_path(), json.dumps(who))
    with _LOCK:
        data = _read()
        data["hours"] = hours
        _write(data)


def forget_key():
    if _run().get("state") in AWAY[:4]:
        raise Problem("A training is under way at Kaggle. Stop it first.")
    try:
        os.remove(_key_path())
    except OSError:
        pass


# ---------------------------------------------------------------- Kaggle

class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None                 # the key goes to Kaggle's API and nowhere else


def _call(service, name, data, who=None, timeout=60):
    who = who or _key()
    if not who:
        raise Refused("There is no Kaggle key yet.")
    auth = "Basic " + base64.b64encode(("%s:%s" % (who["user"], who["key"])).encode("utf-8")).decode("ascii") if who.get("old") else "Bearer " + who["key"]
    req = urllib.request.Request(API + service + "/" + name, data=json.dumps(data).encode("utf-8"),
                                 headers={"Content-Type": "application/json", "Authorization": auth, "User-Agent": "robot-trainer"})
    try:
        with urllib.request.build_opener(_Stay).open(req, timeout=timeout) as res:
            got = json.loads(res.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as e:
        try:
            said = str(json.loads(e.read().decode("utf-8", "replace")).get("message") or "")
        except (ValueError, AttributeError, OSError):
            said = ""
        if e.code == 401:
            raise Refused("Kaggle doesn't accept the key. Make a new one and enter it on his Training tab.")
        text = "Kaggle answered with error %d%s" % (e.code, ": " + said[:200] if said else "")
        if e.code == 429 or e.code >= 500:          # that passes
            raise IOError(text)
        raise Problem(text)
    except (OSError, ValueError) as e:
        raise IOError("Kaggle can't be reached: %s" % str(getattr(e, "reason", e))[:120])
    if isinstance(got, dict) and isinstance(got.get("code"), int) and got["code"] >= 400:
        raise Problem("Kaggle said: %s" % str(got.get("message"))[:200])
    return got if isinstance(got, dict) else {}


def _seconds(text):
    try:
        return float(str(text or "0").rstrip("s"))
    except ValueError:
        return 0.0


def _quota(who=None):
    """{"left", "of"} in GPU hours, and when it begins again."""
    got = _call("kernels.KernelsApiService", "GetAcceleratorQuotaStatistics", {}, who)
    gpu = got.get("gpuQuota") or {}
    of = _seconds(gpu.get("totalTimeAllowed")) / 3600.0
    return {"left": round(max(0.0, of - _seconds(gpu.get("timeUsed")) / 3600.0), 1), "of": round(of, 1), "again": got.get("quotaRefreshTime")} if of else None


def _delete(slug):
    who = _key()
    try:
        _call("kernels.KernelsApiService", "DeleteKernel", {"userName": who["user"], "kernelSlug": slug}, who)
        return True
    except (Problem, IOError, KeyError) as e:
        print("[cloud] %s could not be deleted at Kaggle: %s" % (slug, e))
        return False


def _tidy():
    """What could not be deleted there before."""
    left = [s for s in _read().get("left") or [] if not _delete(s)]
    with _LOCK:
        data = _read()
        data["left"] = left
        _write(data)


def _done_with(slug):
    with _LOCK:
        data = _read()
        data["left"] = [s for s in data.get("left") or [] if s != slug] + [slug]
        _write(data)
    _tidy()


# ---------------------------------------------------------------- his lessons

def _pictures(p):
    return bool(p.get("image_embs") or p.get("image_emb") or p.get("image_path"))


def _order(p):
    return hashlib.md5(json.dumps([p.get("prompt"), p.get("reply")]).encode("utf-8")).hexdigest()


def _plain(text):
    return " ".join("".join(c if c.isalnum() else " " for c in str(text).lower().replace("'", "")).split())


def fixed():
    """The questions that come with him to test which skill he picks, for the skills he has. He is never trained on them."""
    with open(exam.QUESTIONS, encoding="utf-8") as f:
        rows = [(q, i, []) for q, i in json.load(f)["choosing"]]
    with open(os.path.join(os.path.dirname(exam.QUESTIONS), "routing_check.json"), encoding="utf-8") as f:
        got = json.load(f)
    rows += [(q, i, got["also_right"].get(q, [])) for i, qs in got["questions"].items() for q in qs]
    there, seen, out = dict((e["id"], e) for e in weight_index.list_indices() if agent_router.can_answer(e)), set(), []
    for q, i, also in rows:
        if i in there and _plain(q) not in seen:
            seen.add(_plain(q))
            sees = i == "vision_overlay" or "camera" in (there[i].get("tools") or []) and i != "robot_control"
            out.append({"prompt": q, "reply": json.dumps({"index": i, "use_vision": sees}), "target_index": i, "also": also})
    return out


def _split_router():
    """Lessons of every skill for the test, and none to send that is one of the fixed questions."""
    asked, groups = set(_plain(p["prompt"]) for p in fixed()), {}
    got = [p for p in experts._lessons("router") if _plain(p["prompt"]) not in asked]
    for p in sorted(got, key=lambda p: (not experts.is_aside(p), _order(p))):
        groups.setdefault(p["target_index"], []).append(p)
    tests, turn = [], 0
    while len(tests) < min(2 * TESTS, len(got) // 8) and turn < len(got):
        tests += [g[turn] for g in groups.values() if turn < len(g) // 4]       # most of each skill is left to learn from
        turn += 1
    tests = tests[:2 * TESTS]
    out = set(_plain(p["prompt"]) for p in tests)
    return [p for p in got if _plain(p["prompt"]) not in out], tests, 0


def split(index_id):
    """(lessons to send, lessons for the test at home, how many stay home because of their picture)"""
    if index_id == "router":
        return _split_router()
    got = experts._lessons(index_id)
    text = [p for p in got if not _pictures(p)]
    aside = sorted((p for p in text if experts.is_aside(p)), key=_order)        # he never trains on these
    want = min(TESTS, max(4, len(text) // 8))
    tests = aside[:want]
    if len(tests) < want:           # he may have learned these, which speaks for the weights he has
        tests += sorted((p for p in text if not experts.is_aside(p)), key=_order)[:want - len(tests)]
    asked = set(" ".join(p["prompt"].lower().split()) for p in tests)
    return [p for p in text if " ".join(p["prompt"].lower().split()) not in asked], tests, len(got) - len(text)


def _skill(e):
    i = e.get("id")
    learn, tests, pictures = split(i)
    n = len(learn) + len(tests)
    return {"id": i, "name": "Choosing the right skill" if i == "router" else study_log._name(i)[:1].upper() + study_log._name(i)[1:], "lessons": n, "sends": len(learn), "pictures": pictures,
            "ready": n >= LEAST, "why": "" if n >= LEAST else "It has %d lessons without pictures, and needs %d." % (n, LEAST)}


def skills():
    """Every skill with lessons, or None while he is counting. That takes seconds on the TX1."""
    mark = experts._mark()
    with _LOCK:
        begin = not _SKILLS["busy"] and mark != _SKILLS["mark"]
        if begin:
            _SKILLS["busy"] = True

    def work():
        rows = []
        try:
            for e in [{"id": "router"}] + [e for e in weight_index.list_indices() if e.get("id") not in ("router", None) + NEVER]:
                try:
                    rows.append(_skill(e))
                except Exception as x:
                    print("[cloud] %s: %r" % (e.get("id"), x))
            rows = sorted((r for r in rows if r["lessons"] or r["pictures"]), key=lambda r: (not r["ready"], r["id"] != "router", -r["lessons"]))      # every chat depends on the router
        finally:
            _SKILLS.update(rows=rows, mark=mark, busy=False)
    if begin:
        threading.Thread(target=work, name="cloud-skills", daemon=True).start()
    return _SKILLS["rows"]


def _same_base():
    """Whether he runs the model that is trained with at Kaggle. Reading it takes a while, so that is remembered."""
    path = lora_trainer.base_model_path()
    if not path:
        raise Problem("His base model is missing.")
    st = os.stat(path)
    mark = [path, st.st_size, int(st.st_mtime)]
    data = _read()
    if data.get("base") != mark:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                h.update(part)
        if h.hexdigest() != BASE["sha256"]:
            raise Problem("He runs another base model than the one that can be trained at Kaggle.")
        with _LOCK:
            data = _read()
            data["base"] = mark
            _write(data)


def pack(index_id, run_id, learn):
    """The script for Kaggle with the lessons in it, and how many there are."""
    most = lora_trainer.train_max_tokens(index_id)
    samples = []
    for p in learn[:MOST] if index_id == "router" else reversed(learn[-MOST:]):         # the newest first
        if _run().get("id") != run_id:
            raise Problem("stopped")
        samples += [{"tokens": s["tokens"], "loss_from": s["loss_from"]} for s in lora_trainer.build_samples(index_id, [p], max_tokens=most)]
    with open(SCRIPT, encoding="utf-8") as f:
        script = f.read()
    while len(samples) >= 8:
        by = sorted(samples, key=lambda s: hashlib.md5(json.dumps(s["tokens"]).encode("ascii")).hexdigest())
        n = min(32, len(by) // 8)
        rank = max(lora_trainer.DEFAULTS["rank"], experts.room(index_id))
        what = {"id": run_id, "base": BASE, "samples": by[n:], "watch": by[:n], "rank": rank, "alpha": float(rank), "layers": max(0, lora_trainer._env_int("AGENT_LORA_LAYERS", 8)),
                "targets": ["q", "k", "v", "o"], "lr": 5e-4, "batch": 8, "passes": 60, "patience": 4, "enough": experts.ENOUGH, "seconds": 2400, "seed": int(run_id[:8], 16)}
        text = base64.b64encode(gzip.compress(json.dumps(what, separators=(",", ":")).encode("utf-8"))).decode("ascii")
        full = script.replace('PACK = ""', 'PACK = "%s"' % text, 1)
        if len(full) <= MOST_SCRIPT:
            return full, len(samples)
        samples = samples[:int(len(samples) * 0.85)]
    raise Problem("Too few of its lessons fit into his memory.")


def send(index_id):
    """Somebody pressed the button for this skill."""
    if not READY:
        raise Problem("Training in the cloud isn't connected to a service yet.")
    if not _key():
        raise Problem("Enter your Kaggle key first.")
    if not lora_trainer.trainer_binary():
        raise Problem("His own trainer is missing, and he needs it for the test. Run: bash jetson-native/setup_lora_trainer.sh")
    e = {"id": "router"} if index_id == "router" else weight_index.get_index(index_id)
    if not e or e.get("id") in NEVER:
        raise Problem("This skill can't be trained at Kaggle.")
    with _LOCK:
        data = _read()
        if (data.get("run") or {}).get("state") in AWAY:
            raise Problem("He is still busy with the last one.")
        run_id = uuid.uuid4().hex[:12]
        name = "Choosing the right skill" if e["id"] == "router" else study_log._name(e["id"])
        data["run"] = {"id": run_id, "index": e["id"], "name": name[:1].upper() + name[1:], "state": "packing", "began": time.time(), "said": "He is packing its lessons."}
        _write(data)
    _begin()


def stop():
    """Ends it, wherever it is. His weights stay as they are."""
    run = _run()
    if _set(run.get("id"), state="stopped", said="Stopped. His old weights stay.") and run.get("slug"):
        threading.Thread(target=_done_with, args=(run["slug"],), name="cloud-tidy", daemon=True).start()
    for j in _jobs():
        lora_trainer.remove_job(j["job_id"])


# ---------------------------------------------------------------- how far it is

def _ship(run):
    learn, tests, _n = split(run["index"])
    if len(learn) + len(tests) < LEAST:
        raise Problem("It has too few lessons without pictures.")
    _same_base()
    script, n = pack(run["index"], run["id"], learn)
    _write({"id": run["id"], "tests": tests, "learned": learn[:4 * TESTS] if run["index"] == "router" else learn[-TESTS:]}, "cloud_tests.json")
    title = "Twisty training " + run["id"]
    slug = title.lower().replace(" ", "-")
    who = _key()
    if not _set(run["id"], slug=slug, lessons=n, tests=len(tests), said="He is sending %d lessons." % n):
        return
    got = _call("kernels.KernelsApiService", "SaveKernel", {
        "slug": "%s/%s" % (who.get("user"), slug), "newTitle": title, "text": script, "language": "python", "kernelType": "script", "isPrivate": True,
        "enableGpu": True, "machineShape": GPU, "enableInternet": True, "sessionTimeoutSeconds": 3600}, who, timeout=300)
    if got.get("error"):
        raise Problem("Kaggle said: %s" % str(got["error"])[:200])
    if not _set(run["id"], state="queued", sent=time.time(), said="Kaggle has the %d lessons, and the training is waiting for a GPU." % n):
        _done_with(slug)            # stopped meanwhile


def _look(run):
    who = _key()
    try:
        got = _call("kernels.KernelsApiService", "GetKernelSessionStatus", {"userName": who.get("user"), "kernelSlug": run["slug"]}, who)
    except Problem as e:
        if not isinstance(e, Refused) and time.time() - run.get("sent", 0) < NEW_S:
            raise IOError(str(e))           # it may take Kaggle a moment to know it
        raise
    state = str(got.get("status") or "QUEUED").upper()          # what is the first of its kind is left out
    if state.endswith("COMPLETE"):
        _set(run["id"], state="fetching", said="It is trained. He is fetching the weights.")
    elif state.endswith("ERROR") or "CANCEL" in state:
        said = str(got.get("failureMessage") or "").strip()
        raise Problem("The training ended early at Kaggle%s" % (": " + said[:200] if said else "."))
    elif state.endswith("RUNNING"):
        _set(run["id"], state="running", said="Kaggle is training it on %d lessons." % run.get("lessons", 0))
    if time.time() - run.get("sent", run["began"]) > LONGEST_S:
        raise Problem("Kaggle didn't finish it in %d hours." % (LONGEST_S / 3600))


def _get(url, most):
    if not url.startswith("https://") and not API.startswith("http://127.0.0.1:"):
        raise Problem("Kaggle gave an address that he doesn't trust.")
    try:
        with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "robot-trainer"}), timeout=120) as res:
            got = res.read(most + 1)
            size = res.headers.get("Content-Length")
    except (OSError, ValueError) as e:
        raise IOError("The weights can't be fetched: %s" % str(getattr(e, "reason", e))[:120])
    if len(got) > most:
        raise Problem("What Kaggle gave back is too big.")
    if size and size.isdigit() and int(size) != len(got):
        raise IOError("The weights did not arrive whole.")
    return got


def weights_file():
    return _path("cloud_new.gguf")


def _fetch(run):
    who = _key()
    got = _call("kernels.KernelsApiService", "ListKernelSessionOutput", {"userName": who.get("user"), "kernelSlug": run["slug"], "pageSize": 50}, who)
    files = dict((f.get("fileName"), f.get("url")) for f in got.get("files") or [])
    if not files.get("result.json"):
        raise Problem("Kaggle gave no result back.")
    try:
        res = json.loads(_get(files["result.json"], 1 << 20).decode("utf-8"))
    except ValueError:
        res = None
    if not isinstance(res, dict) or res.get("id") != run["id"]:
        raise Problem("Kaggle gave the result of something else back.")
    if not res.get("ok"):
        raise Problem("The training at Kaggle did not work: %s" % str(res.get("error"))[:300])
    if not files.get("weights.gguf"):
        raise Problem("Kaggle gave no weights back.")
    data = _get(files["weights.gguf"], MOST_FILE)
    if data[:4] != b"GGUF":
        raise Problem("What Kaggle gave back are no weights.")
    with open(weights_file() + ".tmp", "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(weights_file() + ".tmp", weights_file())
    keep = dict((k, res.get(k)) for k in ("loss_start", "loss_end", "watch_start", "watch_end", "passes", "kept_pass", "seconds", "device", "lessons"))
    if _set(run["id"], state="testing", trained=keep, said="He has the weights and tests them when he isn't busy."):
        _done_with(run["slug"])


# ---------------------------------------------------------------- the test at home

def _mean(v):
    return sum(v) / len(v)


def judge(tests, learned, old, new):
    """("" or why the new weights are not used, both mean losses on the lessons that were never sent). old, new: (losses, exact) of measure_exact()"""
    n = len(tests)
    both = [i for i, v in enumerate(old[0]) if v is not None]           # one that is too long for him says nothing
    if any(new[0][i] is None for i in both):
        return "they give no usable answers", None
    at, rest = [i for i in both if i < n], [i for i in both if i >= n]
    if len(at) < 3:
        return "too few of the test lessons fit into his memory", None
    a, b = _mean([old[0][i] for i in at]), _mean([new[0][i] for i in at])
    if not math.isfinite(b):
        return "they give no usable answers", None
    if b > BETTER * a or 2 * sum(new[0][i] < old[0][i] for i in at) <= len(at):
        return "he was not better at the %d lessons that were not sent (error %.2f, %.2f before)" % (len(at), b, a), (a, b)
    if old[1] and new[1] and sum(new[1][i] or 0 for i in at) < sum(old[1][i] or 0 for i in at):
        return "he got fewer of the %d lessons that were not sent word for word" % len(at), (a, b)
    if rest and _mean([new[0][i] for i in rest]) > 1.1 * _mean([old[0][i] for i in rest]) + 0.05:
        return "he got worse at lessons that he knew", (a, b)
    return "", (a, b)


def _ends(p, right):
    """Whether this question ends up at its skill. right: whether the router's own choice is right, or None if the word rules choose."""
    text = p["prompt"]
    if right is None or agent_router.certain(text):
        got = agent_router.keyword_route(text)
    elif right:
        got = agent_router.routed(text, p["reply"])
    else:
        return False
    return agent_router.decide(text, got)["index"] in [p["target_index"]] + (p.get("also") or [])


def judge_router(tests, asked, learned, old, new, proven):
    """("" or why the new router is not used, its grade, what to say). tests: lessons that were never sent, asked: the fixed questions,
    old, new: of measure_exact() for tests, those of asked that the rules are not certain of, and learned. proven: whether the old router chooses now.
    It counts where a question ends up, in the chat as it is now and as it would be."""
    unsure = [p for p in asked if not agent_router.certain(p["prompt"])]
    rows = tests + unsure + learned
    was, now = ([int(x or 0) for x in experts._right(*v)] for v in (old, new))
    grade = {"at": time.time(), "by": experts._by_target(rows, now), "tests": [sum(now[:len(tests)]), len(tests)], "left": sum(not x for x in now[len(tests) + len(unsure):])}
    if not all(v is None or math.isfinite(v) for v in new[0]) or not any(v is not None for v in new[0]):
        return "it gives no usable answers", grade, ""
    n, skills = len(tests) + len(unsure), {}
    for p, a, b in zip(rows[:n], was, now):
        row = skills.setdefault(p["target_index"], [0, 0])
        row[0] += _ends(p, a if proven else None)
        row[1] += _ends(p, b)
    a, b = sum(r[0] for r in skills.values()), sum(r[1] for r in skills.values())
    said = "Of %d test questions %d go to the right skill, %d before." % (n, b, a)
    worse = [i for i, r in sorted(skills.items()) if r[1] < r[0] - 1]
    if b < a or worse:
        return "he would pick the right skill less often (%d of %d test questions, %d now%s)" % (b, n, a, "; worse for " + ", ".join(study_log._name(i) for i in worse) if worse else ""), grade, said
    if b < a + 2:                   # one more can be chance. Only questions that the rules are not certain of can change
        return "he would not clearly pick the right skill more often (%d of %d test questions, %d now)" % (b, n, a), grade, said
    return "", grade, said


def _jobs():
    active, queue = lora_trainer.scheduler_snapshot()
    return [j for j in [active] + list(queue) if j and j.get("kind") == KIND]


def test(job):
    """In the line of his trainings, so never beside one, and not while he drives."""
    run = _run()
    if run.get("state") != "testing":
        return
    index_id, saved = run["index"], _read("cloud_tests.json")
    if saved.get("id") != run["id"] or not os.path.isfile(weights_file()):
        _set(run["id"], state="failed", said="The weights or the test lessons are gone. His old weights stay.")
        return
    tests, asked = saved["tests"], fixed() if index_id == "router" else []
    pairs = tests + [p for p in asked if not agent_router.certain(p["prompt"])] + saved["learned"]
    lora_trainer.wait_for_motion(job)
    lora_trainer.rebuild_if_changed(job)
    try:
        lora_trainer.update_job(job, message="Testing the weights from Kaggle: how good he is without them...")
        old = lora_trainer.measure_exact(index_id, pairs, lora_trainer.current_lora(index_id), job)
        lora_trainer.update_job(job, message="Testing the weights from Kaggle: how good he is with them...")
        new = old and lora_trainer.measure_exact(index_id, pairs, weights_file(), job)
    except RuntimeError as e:
        said = "The test failed: %s. His old weights stay." % str(e)[:200]
        lora_trainer._finish_train_result(job, {"ok": False, "error": said}, "", "Test of the weights from Kaggle")
        _set(run["id"], state="failed", said=said)
        return
    if not old or not new or lora_trainer.stop_requested(job):
        return                                              # the loop below asks again
    got = run.get("trained") or {}
    if index_id == "router":
        why, grade, better = judge_router(tests, asked, saved["learned"], old, new, agent_router.router_proven())
    else:
        why, err = judge(tests, saved["learned"], old, new)
        better = "" if why else "On %d lessons that were not sent his error fell from %.2f to %.2f." % (len(tests), err[0], err[1])
    why = why or lora_trainer.divergence_reason(got.get("loss_start"), got.get("loss_end")) or ""
    lora_trainer.wait_for_motion(job)
    if lora_trainer.stop_requested(job) or _run().get("id") != run["id"] or _run().get("state") != "testing":
        return
    summary = {"loss_start": got.get("loss_start"), "loss_end": got.get("loss_end"), "steps": got.get("passes")}
    if not why:
        dest, backup = lora_trainer.install_lora(index_id, weights_file())
        loaded = lora_trainer.ensure_lora_loaded(dest)
        if not loaded.get("ok"):
            why = "his model did not take them (%s)" % str(loaded.get("detail"))[:160]
            if backup:
                lora_trainer.rollback_lora(index_id)
            else:
                lora_trainer.set_aside_lora(index_id)
                lora_trainer.restart_llama_server()
    experts.learned(index_id, summary, why, "cloud", harm=False)        # it says nothing about his own training
    if why:
        said, state = "Not used, because %s. His old weights stay." % why, "refused"
        try:
            os.remove(weights_file())
        except OSError:
            pass
    else:
        lora_trainer.record_training_result(index_id, got.get("loss_end"))
        if experts._of(index_id).get("hours") is None:      # else his own training would be kept on top of these whatever the test says
            experts._change(index_id, hours=0.0)
        state, said = "kept", "In use. " + better
        if index_id == "router":        # it has to speak for these weights, because router_proven() goes by it
            experts._change("router", grade=grade)
            agent_router.mark_router_examples_trained()
            agent_router.record_router_catalog_sig()
            if not agent_router.router_proven():
                said = "Kept, but the word rules go on choosing until he is surer. " + better
    lora_trainer._finish_train_result(job, {"ok": True, "index": index_id, "kept": not why, "text": said}, "Weights from Kaggle: " + said, "")
    _set(run["id"], state=state, said=said)


lora_trainer.register_job_rebuilder(KIND, lambda spec: test)


# ---------------------------------------------------------------- the loop

def step():
    """One look. Returns how long to wait, or None if there is nothing to do."""
    run = _run()
    state = run.get("state")
    if state not in AWAY:
        if _read().get("left") and _key():
            _tidy()
        return None
    try:
        if state == "packing":
            if run.get("slug"):     # he was switched off while he sent it: nobody knows whether it arrived
                _done_with(run["slug"])
            _ship(run)
        elif state in ("queued", "running"):
            _look(run)
        elif state == "fetching":
            _fetch(run)
        elif not _jobs() and not lora_trainer.stop_requested():
            lora_trainer.submit_job(run["index"], KIND, test, source="cloud")
        _set(run["id"], trouble=None)
    except Refused as e:            # with a new key it goes on
        if state == "packing":
            _set(run["id"], state="failed", said=str(e))
        else:
            _set(run["id"], trouble=str(e))
    except Problem as e:
        _set(run["id"], state="failed", said=str(e) + (" " if str(e).endswith(".") else ". ") + "His old weights stay.")
        if run.get("slug") or _run().get("slug"):
            _done_with(_run().get("slug") or run["slug"])
    except (IOError, OSError) as e:
        if state == "packing" or time.time() - run["began"] > 7 * 86400:
            _set(run["id"], state="failed", said=str(e) + ". Try it again later. His old weights stay.")
            if _run().get("slug"):
                _done_with(_run()["slug"])
        else:
            _set(run["id"], trouble=str(e))
    except Exception as e:
        print("[cloud] %r" % e)
        _set(run["id"], state="failed", said="It failed: %s: %s. His old weights stay." % (type(e).__name__, str(e)[:200]))
        if _run().get("slug"):
            _done_with(_run()["slug"])
    now = _run().get("state")
    return None if now not in AWAY else 1.0 if now != state else POLL_S


def _loop():
    while True:
        _WAKE.clear()
        try:
            wait = step()
        except Exception as e:      # the disk is full, for example
            print("[cloud] %r" % e)
            wait = POLL_S
        with _LOCK:
            if wait is None and not _WAKE.is_set():
                _THREAD[0] = None
                return
        _WAKE.wait(wait or 0.1)


def _begin():
    with _LOCK:
        _WAKE.set()
        if _THREAD[0] is None:
            _THREAD[0] = threading.Thread(target=_loop, name="cloud-train", daemon=True)
            _THREAD[0].start()


def start():
    """When he starts: goes on with what was under way."""
    data = _read()
    if (data.get("run") or {}).get("state") in AWAY or data.get("left"):
        _begin()


# ---------------------------------------------------------------- for his page and for Robolink

def state():
    data, who = _read(), _key()
    run = dict(data.get("run") or {})
    for k in ("slug",):
        run.pop(k, None)
    rows = skills() if READY else []
    return {"ok": True, "ready": READY, "account": who.get("user") or None, "hours": data.get("hours") if who else None, "run": run or None, "busy": run.get("state") in AWAY,
            "past": (data.get("past") or [])[:5], "skills": rows or [], "counting": rows is None, "least": LEAST}


def act(data):
    """{"do": "state", "key", "forget_key", "train" or "stop"}"""
    do = data.get("do")
    try:
        if do == "key" and not READY:
            raise Problem("Training in the cloud isn't connected to a service yet.")
        if do == "key":
            save_key(data.get("key"))
            if _run().get("state") in AWAY:
                _begin()
        elif do == "forget_key":
            forget_key()
        elif do == "train":
            send(str(data.get("id") or ""))
        elif do == "stop":
            stop()
        elif do != "state":
            return {"ok": False, "error": "He doesn't know what to do."}
    except (Problem, IOError) as e:
        return dict(state(), ok=False, error=str(e))
    return state()
