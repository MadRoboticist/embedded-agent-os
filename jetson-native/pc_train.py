#!/usr/bin/env python3
"""Trains his skills on the PCs of his owner, when they are on. It needs no account, and nothing leaves the house.

  1. His page gives out one file for Windows for each PC (program()). It has a key in it, made for that download.
  2. A PC asks him every few seconds for something to do (talk()). He never connects to a PC.
  3. A person picks a skill, or he does when a PC is on and there are enough new lessons, the router first. He turns the lessons
     into tokens, and the PC trains on them and says how far it is. Several PCs train at once, each another skill, and the one with
     a graphics card gets the first in the line. If a PC goes away for long, its skill goes back into the line.
  4. He tests the weights on lessons that were never sent, against the weights he has. Only if they are better they are used.

Every question and answer is signed with the key, which is never sent again, so nobody else at home can fetch lessons or hand him
weights. It is not encrypted, as his page isn't, and it doesn't work through Robolink. Robolink can only look, start, stop, and
turn a PC off for this. What is never sent: the lessons for the test. Of their pictures up to three are, without the lessons.
Pictures go as photos, if he hasn't turned them into rows for the model yet: the PC does that, too, and sends them back, so that he
never has to. To be sure that it sees as he does, it compares a few that he has made himself.
His driving is trained in the same way. What is sent and the test come from drive_recorder.py.
While a PC is there, and a day after, he trains nothing by himself (leaves_it()), so that he is free for driving, his map and talking.
pc.json says how far he is. Python 3.6, standard library only. Test: test_pc_train.py"""
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import shutil
import socket
import threading
import time
import uuid

import agent_router
import drive_recorder
import exam
import experts
import lora_trainer
import motion_priority
import study_log
import weight_index

HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "pc")
LEAST = 24                      # lessons. With fewer there are too few left to test with
TESTS, MOST = 16, 3000          # at most so many lessons are kept for the test, and so many are sent
MOST_FILE, PIECE = 64 << 20, 4 << 20
SECONDS = 3600                  # of training, at most
AWAY_S, BACK_S = 45.0, 300.0    # since a PC was last heard of: then it is off, and then its skill goes back into the line
MOST_PCS = 6
REST_H, MOST_REST_H = 24.0, 720.0           # so long after a PC was last there he begins to train by himself again. 0: he always does, too
POLL_S = 15.0
NEW_LESSONS, AGAIN_S = 8, 12 * 3600.0       # by himself he sends a skill again after so many new lessons, and not sooner
BETTER = 0.98                   # his mean loss on the test lessons has to fall at least to this part of what it was
DRIVING = drive_recorder.INDEX
ROWS, MOST_PHOTO = 64, 8 << 20          # of a picture in the model, and bytes
KIND = "pc_test"
AWAY = ("packing", "waiting", "training", "paused", "testing")
_LOCK, _WAKE, _THREAD, _SKILLS = threading.RLock(), threading.Event(), [None], {"mark": None, "rows": None, "busy": False}
_BIG = threading.Lock()
_LAST, _SEEN, _NOW = {}, {}, {}         # {pc: its last number}, {pc: when it was last heard of}, {run: how far it is}
_BORN = time.monotonic()


class Problem(Exception):
    """In words for a person."""


class Denied(Exception):
    """It doesn't have the key."""


class Paused(Exception):
    """Something more important came. It is done again later."""


def _path(name="pc.json"):
    return os.path.join(lora_trainer.TRAIN_DIR, name)


def _read(name="pc.json"):
    with _LOCK:
        try:
            with open(_path(name), encoding="utf-8") as f:
                got = json.load(f)
            return got if isinstance(got, dict) else {}
        except (OSError, IOError, ValueError):
            return {}


def _write(data, name="pc.json"):
    with _LOCK:
        os.makedirs(lora_trainer.TRAIN_DIR, exist_ok=True)
        with open(_path(name) + ".tmp", "w", encoding="utf-8") as f:
            json.dump(data, f)
        os.replace(_path(name) + ".tmp", _path(name))


def _keep(**what):
    with _LOCK:
        _write(dict(_read(), **what))


def _runs():
    """What is under way, the first in the line first: the router, then what has the most lessons, as it takes longest."""
    return sorted((r for r in _read().get("runs") or []), key=lambda r: (not r.get("first"), r["index"] != "router", -(r.get("lessons") or 0), r["began"]))


def _run(run_id):
    return next((r for r in _read().get("runs") or [] if r["id"] == run_id), {})


def _set(run_id, **what):
    """Changes a run, unless it ended already. Returns whether it did."""
    with _LOCK:
        data = _read()
        run = next((r for r in data.get("runs") or [] if r["id"] == run_id), None)
        if run is None:
            return False
        run.update(what)
        if run["state"] not in AWAY:
            run["ended"] = time.time()
            data["runs"] = [r for r in data["runs"] if r is not run]
            data["past"] = ([dict((k, run.get(k)) for k in ("id", "index", "name", "state", "said", "ended", "pc_name"))] + (data.get("past") or []))[:12]
            _NOW.pop(run_id, None)
            for name in ("pc_job_%s.json", "pc_tests_%s.json", "pc_new_%s.gguf", "pc_head_%s.npz", "pc_pictures_%s.json", "pc_saved_%s.npz"):
                try:
                    os.remove(_path(name % run_id))
                except OSError:
                    pass
        _write(data)
        return True


# ---------------------------------------------------------------- the PC, its key and its program

def _keys_path():
    return os.path.join(agent_router.config_dir(), "pc_keys")


def _keys():
    """{pc: its key}"""
    try:
        with open(_keys_path(), encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, IOError, ValueError):
        return {}


def _pcs():
    """Those that his owner set up, the best first."""
    pcs, keys = _read().get("pcs") or {}, _keys()
    return sorted((dict(p, id=i) for i, p in pcs.items() if i in keys), key=lambda p: (not p.get("gpu"), -(p.get("cores") or 0), p.get("made") or 0))


def _change_pc(pc, **what):
    with _LOCK:
        data = _read()
        pcs = data.get("pcs") or {}
        pcs[pc] = dict(pcs.get(pc) or {}, **what)
        data["pcs"] = pcs
        _write(data)


def _files():
    out = {}
    for name in ("install.cmd", "trainer.py", "lora_train.py"):
        with open(os.path.join(HERE, name), encoding="utf-8") as f:
            out[name] = f.read().replace("\r\n", "\n")
    return out


def version():
    return hashlib.sha256(json.dumps(_files(), sort_keys=True).encode("utf-8")).hexdigest()[:12]


def program(host):
    """The file for the PC. host: where the browser found his page, like 192.168.1.20:8888. Makes a new key for it."""
    host = str(host or "")
    if not re.match(r"[A-Za-z0-9.-]{1,100}(:[0-9]{1,5})?$", host):
        raise Problem("Open his page with his address at home, and try again.")
    port = int(host.partition(":")[2] or 80)
    with _LOCK:
        keys, pcs = _keys(), _read().get("pcs") or {}
        keys = dict((i, k) for i, k in keys.items() if (pcs.get(i) or {}).get("name") or time.time() - (pcs.get(i) or {}).get("made", 0) < 86400)        # not those that never came
        if len(keys) >= MOST_PCS:
            raise Problem("He has %d PCs already. Remove one first." % MOST_PCS)
        pc, key = uuid.uuid4().hex[:12], secrets.token_hex(32)
        keys[pc] = key
        agent_router._atomic_write_secret(_keys_path(), json.dumps(keys))
        _keep(pcs=dict((i, p) for i, p in pcs.items() if i in keys))
        _change_pc(pc, name=None, allowed=True, made=time.time(), version=version())
    at = ["http://" + host] + ["http://%s.local:%d" % (socket.gethostname(), port)]
    files = _files()
    text = files["install.cmd"]
    for name, body in (("settings.json", json.dumps({"pc": pc, "key": key, "at": at, "port": port, "version": version()}, indent=1)), ("trainer.py", files["trainer.py"]), ("lora_train.py", files["lora_train.py"])):
        if any(l.startswith("'@") for l in body.split("\n")):
            raise Problem("%s can't be packed." % name)
        text = text.replace("{{%s}}" % name, body.rstrip("\n"))
    return text.replace("\n", "\r\n").encode("utf-8")


def _forget(pc):
    with _LOCK:
        keys = _keys()
        keys.pop(pc, None)
        agent_router._atomic_write_secret(_keys_path(), json.dumps(keys))
        data = _read()
        data["pcs"] = dict((i, p) for i, p in (data.get("pcs") or {}).items() if i != pc)
        _write(data)
        _SEEN.pop(pc, None)
        _free(pc)


def _allow(pc, on):
    if pc not in (_read().get("pcs") or {}):
        raise Problem("He doesn't know this PC.")
    _change_pc(pc, allowed=on)
    if not on:
        _free(pc)


def _free(pc):
    """It trains no more: what it had goes back into the line."""
    for run in _runs():
        if run.get("state") == "training" and run.get("pc") == pc:
            _set(run["id"], state="waiting", pc=None, pc_name=None, said="%s stopped with it.%s" % (run.get("pc_name") or "The PC", _goes_on(run)))


def _quiet(pc):
    """Seconds since it was heard of."""
    return time.monotonic() - _SEEN.get(pc, _BORN)


def _on(pc):
    return pc in _SEEN and _quiet(pc) < AWAY_S


def _rest():
    got = lora_trainer._finite(_read().get("rest_h"))
    return REST_H if got is None else got


def leaves_it():
    """Why he doesn't train by himself now, so that he is free for driving, his map and talking, or ""."""
    data = _read()
    hours, last = _rest(), data.get("there") or 0
    if not hours or time.time() - last > hours * 3600 or not any(p.get("allowed") for p in _pcs()):
        return ""
    return "Left to your PCs. He trains it himself when none was on for %g hours" % hours


def _there():
    """A PC could train now."""
    if abs(time.time() - (_read().get("there") or 0)) > 300:
        _keep(there=time.time())
        if _rest():
            lora_trainer.yield_to_pcs()


def _in_the_way(run=None):
    """Whether packing would take something from him now: he drives, is spoken to, or is in use."""
    return motion_priority.held() or lora_trainer.waits() or bool(run and not run.get("first") and lora_trainer.background_jobs_deferred())


def _look_after():
    for run in _runs():
        if run.get("state") == "training" and _quiet(run.get("pc")) > BACK_S:
            # If it was only away, it may go on with it, unless another one took it. So its name stays
            _set(run["id"], state="waiting", said="%s went away in the middle of it.%s" % (run.get("pc_name") or "The PC", _goes_on(run)))


def sign(key, way, n, body):
    """way: "ask" or "answer", so that one is never taken for the other."""
    return hmac.new(key.encode("ascii"), ("%s\n%s\n" % (way, n)).encode("ascii") + body, hashlib.sha256).hexdigest()


def talk(pc, n, signed, size, read):
    """One question of a PC: a line of JSON, and after it a file, if there is one. n: its number, which only ever grows, so that nobody
    can send the same again. Returns (the answer, its signature)."""
    pc, n, signed = str(pc or ""), str(n or ""), str(signed or "")
    key = _keys().get(pc)
    if not key or not re.match(r"[0-9]{1,18}$", n) or not re.match(r"[0-9a-f]{64}$", signed) or not 0 < size <= MOST_FILE + 100000:
        raise Denied()
    big = size > 100000
    if big and (not any(pc in (r.get("pc"), r.get("had")) for r in _runs()) or not _BIG.acquire(True, 60)):
        raise Denied()
    try:
        body = read(size)
        if len(body) != size or not hmac.compare_digest(signed, sign(key, "ask", n, body)):
            raise Denied()
        with _LOCK:
            if int(n) <= _LAST.get(pc, 0):
                raise Denied()
            _LAST[pc] = int(n)
        line, _, more = body.partition(b"\n")
        ask = json.loads(line.decode("utf-8"))
        del body
        _SEEN[pc] = time.monotonic()
        got, blob = _answer(pc, ask, more)
    finally:
        if big:
            _BIG.release()
    out = json.dumps(got).encode("utf-8") + b"\n" + blob
    return out, sign(key, "answer", n, out)


def _offer(pc):
    """The id of what this PC is to do. Of the PCs that have nothing to do, the best one gets the first in the line."""
    at_work = set(r.get("pc") for r in _runs() if r.get("state") == "training")
    idle = [p for p in _pcs() if p.get("allowed") and not p.get("note") and _on(p["id"]) and p["id"] not in at_work]
    if pc not in [p["id"] for p in idle]:
        return None
    line = [r for r in _runs() if r.get("state") == "waiting"]
    if len(idle) > len(line) + sum(r.get("state") == "packing" for r in _runs()):
        _by_himself()
    able = lambda p, r: not r.get("pictures") or p.get("version") == version()          # an older program can't do pictures
    for p in list(idle):            # what a PC had begun it goes on with, though another one could, too
        run = next((r for r in line if r.get("had") == p["id"] and able(p, r)), None)
        if run:
            if p["id"] == pc:
                return run["id"]
            line, idle = [r for r in line if r is not run], [q for q in idle if q is not p]
    for p in idle:
        run = next((r for r in line if able(p, r)), None)
        if p["id"] == pc:
            return run and run["id"]
        line = [r for r in line if r is not run]


def _answer(pc, ask, more):
    do, run = ask.get("do"), _run(str(ask.get("id")))
    _look_after()
    run = _run(run.get("id"))
    if run.get("state") == "waiting" and do in ("progress", "result") and run.get("pc") == pc:       # it was only away, and nobody took over
        _set(run["id"], state="training", said=_says(run, run.get("pc_name")))
        run = _run(run["id"])
    mine = run.get("pc") == pc and run.get("state") == "training"
    if do == "here":                # it looks for him
        return {"ok": True}, b""
    if do == "hello":               # it has nothing to do
        now = dict(name=str(ask.get("name") or "PC")[:60], note=str(ask.get("note") or "")[:200], version=str(ask.get("version"))[:20], gpu=str(ask.get("gpu") or "")[:60], no_gpu=str(ask.get("no_gpu") or "")[:300].rstrip("."), cores=int(ask.get("cores") or 0))
        had = (_read().get("pcs") or {}).get(pc) or {}
        if time.time() - (had.get("made") or 0) < 3600:       # the setup file was opened again on a PC that he knows: it has a new key, and the old one goes
            for p in _pcs():
                if p["id"] != pc and p.get("name") == now["name"] and not _on(p["id"]):
                    _change_pc(pc, allowed=bool(p.get("allowed")))
                    _forget(p["id"])
        if any(had.get(k) != v for k, v in now.items()):
            _change_pc(pc, **now)
        if had.get("allowed") and not now["note"]:
            _there()
        for r in _runs():
            if r.get("state") == "training" and r.get("pc") == pc:
                _set(r["id"], state="waiting", pc=None, pc_name=None, said="%s was restarted.%s" % (now["name"], _goes_on(r)))
        has, left = [str(i) for i in ask.get("has") or []][:50], dict((r["id"], r) for r in _runs() if r.get("state") in ("waiting", "training", "paused"))
        drop = [i for i in has if i not in left or left[i]["state"] == "training" and left[i].get("pc") != pc]
        return {"ok": True, "job": _offer(pc), "drop": drop}, b""
    if do == "job":
        with _LOCK:
            if run.get("id") != _offer(pc) or not run:
                return {"ok": False}, b""
            job, name = _read("pc_job_%s.json" % run["id"]), ((_read().get("pcs") or {}).get(pc) or {}).get("name")
            if job.get("id") != run["id"]:
                _set(run["id"], state="failed", said="What was packed for it is gone. Start it again.")
                return {"ok": False}, b""
            _NOW.pop(run["id"], None)
            _set(run["id"], state="training", pc=pc, had=pc, pc_name=name, said=_says(run, name))
        return {"ok": True, "job": job}, b""
    if do == "base":                # his base model, in pieces. It is public, but not everybody at home should keep him busy with it
        with open(lora_trainer.base_model_path(), "rb") as f:
            f.seek(max(0, int(ask.get("from") or 0)))
            return {"ok": True}, f.read(PIECE)
    if do == "eyes":                # and what he looks at pictures with
        with open(lora_trainer.mmproj_path(), "rb") as f:
            f.seek(max(0, int(ask.get("from") or 0)))
            return {"ok": True}, f.read(PIECE)
    if do in ("picture", "rows") and mine:
        files, k = _read("pc_pictures_%s.json" % run["id"]).get("files") or [], int(ask.get("n"))
        if not 0 <= k < len(files):
            return {"ok": False}, b""
        emb, photo = files[k]
        if do == "rows":            # what the PC made of a photo. He only takes it where he has none, and of the right size
            return {"ok": _take_rows(emb, photo, more)}, b""
        try:
            with open(photo if ask.get("kind") == "photo" else emb, "rb") as f:
                return {"ok": True}, f.read(MOST_PHOTO)
        except (OSError, IOError):  # the drive was deleted meanwhile
            return {"ok": False}, b""
    if do == "progress":
        if mine:
            _there()
        if mine:
            _NOW[run["id"]] = dict(((k, lora_trainer._finite(ask.get(k))) for k in ("done", "left", "n", "watched", "warm")), phase=str(ask.get("phase"))[:20])
        # keep: it is not over, so it goes on later with what is saved
        return {"ok": True, "go": mine, "keep": run.get("state") in ("waiting", "paused")}, b""
    if do == "saved":               # how far it is, for when this PC goes away or another one takes over
        spent, far = lora_trainer._finite(ask.get("spent")), lora_trainer._finite(ask.get("at"))
        if not (mine or run.get("had") == pc and run.get("state") in ("waiting", "paused")) or spent is None or far is None or more[:2] != b"PK":
            return {"ok": False}, b""
        with open(_path("pc_saved_%s.npz" % run["id"]) + ".tmp", "wb") as f:
            f.write(more)
            f.flush()
            os.fsync(f.fileno())
        os.replace(_path("pc_saved_%s.npz" % run["id"]) + ".tmp", _path("pc_saved_%s.npz" % run["id"]))
        _set(run["id"], spent=spent, far=min(1.0, max(0.0, far)))
        return {"ok": True}, b""
    if do == "resume" and mine and run.get("spent") is not None:
        try:
            with open(_path("pc_saved_%s.npz" % run["id"]), "rb") as f:
                return {"ok": True, "spent": run["spent"], "at": run["far"]}, f.read()
        except (OSError, IOError):
            return {"ok": False}, b""
    if do == "drive_head" and mine:
        if len(more) < 64 or more[:2] != b"PK":
            return {"ok": False}, b""
        hp = drive_head_file(run["id"])
        with open(hp + ".tmp", "wb") as f:
            f.write(more)
            f.flush()
            os.fsync(f.fileno())
        os.replace(hp + ".tmp", hp)
        return {"ok": True}, b""
    if do == "result" and mine:
        res, name = ask.get("result") if isinstance(ask.get("result"), dict) else {}, run.get("pc_name")
        if res.get("strange") and not _read().get("own_eyes"):
            _keep(own_eyes=True)
            _set(run["id"], state="packing", pc=None, pc_name=None, said="%s sees pictures differently (%s), so he prepares them himself now, which takes longer." % (name, str(res.get("error"))[:200].rstrip(".")))
            _begin()
        elif not res.get("ok"):
            _set(run["id"], state="failed", said="The training on %s did not work: %s. His old weights stay." % (name, str(res.get("error"))[:300].rstrip(".")))
        elif more[:4] != b"GGUF":
            _set(run["id"], state="failed", said="%s sent no weights. His old weights stay." % name)
        else:
            with open(weights_file(run["id"]) + ".tmp", "wb") as f:
                f.write(more)
                f.flush()
                os.fsync(f.fileno())
            os.replace(weights_file(run["id"]) + ".tmp", weights_file(run["id"]))
            keep = dict((k, res.get(k)) for k in ("loss_start", "loss_end", "watch_start", "watch_end", "passes", "kept_pass", "seconds", "device", "lessons"))
            _set(run["id"], state="testing", trained=keep, said="%s is done. He tests the weights when he isn't busy." % name)
            _begin()
        return {"ok": True}, b""
    return {"ok": False}, b""


def _goes_on(run):
    """What becomes of its progress."""
    far = max([x for x in (run.get("far"), (_NOW.get(run["id"]) or {}).get("done") if (_NOW.get(run["id"]) or {}).get("n") else None) if x is not None] or [0])
    return " It goes on at about %d%%." % round(100 * far) if far >= 0.01 else " It begins again soon."


def _says(run, name):
    return "%s is training it on %d lessons." % (name or "A PC", run.get("lessons", 0))


# ---------------------------------------------------------------- his lessons

def _pictures(p):
    return bool(p.get("image_embs") or p.get("image_emb") or p.get("image_path"))


def _pc_sees():
    """Whether a PC that turns photos into rows may train for him, and none was found to see pictures differently. Then he sends
    photos and makes no rows himself while packing: the PC does, and sends them back. Else he makes them himself, as before."""
    return not _read().get("own_eyes") and any(p.get("allowed") and p.get("version") == version() for p in _pcs())


def _photo_there(photo):
    return bool(photo) and os.path.isfile(photo) and os.path.getsize(photo) <= MOST_PHOTO


def fill_pictures(pairs, job=None):
    """Makes the rows of pictures that are still missing, for his test at home. What a PC sent back is already there."""
    import web_trainer
    if not (lora_trainer.img_embed_binary() and lora_trainer.mmproj_path()):
        return pairs
    out = []
    for p in pairs:
        views = _views(p)
        if p.get("image_path") and not p.get("image_emb") and not p.get("image_embs"):
            got = lora_trainer.embed_pictures([p], job)
            if lora_trainer.stop_requested(job):
                break
            if got:
                out.append(got[0])
            continue
        ok = True
        for emb, photo in views:
            if lora_trainer.whole_picture(emb):
                continue
            if lora_trainer.stop_requested(job):
                ok = False
                break
            if not _photo_there(photo) or not web_trainer.encode_image_embedding(photo, out_path=emb, job=job).get("ok") or not lora_trainer.whole_picture(emb):
                ok = False
        if ok or lora_trainer.stop_requested(job):
            out.append(p)
    return out


def _order(p):
    return hashlib.md5(json.dumps([p.get("prompt"), p.get("reply")]).encode("utf-8")).hexdigest()


def _plain(text):
    return " ".join("".join(c if c.isalnum() else " " for c in str(text).lower().replace("'", "")).split())


def fixed():
    """The questions of his exam about which skill he picks, for the skills he has. He is never trained on them."""
    with open(exam.QUESTIONS, encoding="utf-8") as f:
        rows = json.load(f)["choosing"]
    there, seen, out = dict((e["id"], e) for e in weight_index.list_indices() if agent_router.can_answer(e)), set(), []
    for q, i in rows:
        if i in there and _plain(q) not in seen:
            seen.add(_plain(q))
            sees = i == "vision_overlay" or "camera" in (there[i].get("tools") or []) and i != "robot_control"
            out.append({"prompt": q, "reply": json.dumps({"index": i, "use_vision": sees}), "target_index": i})
    return out


def _split_router():
    """What he keeps aside for his own tests is never sent. The new router is tested on that, first on what is really put to it."""
    asked = set(_plain(p["prompt"]) for p in fixed())
    got = [p for p in experts._lessons("router") if _plain(p["prompt"]) not in asked]
    tests = experts.router_tests(got, 2 * experts.TESTS)
    out = set(_plain(p["prompt"]) for p in got if experts.is_aside(p)) if tests else ()
    return [p for p in got if _plain(p["prompt"]) not in out], tests, 0


def _beside(emb):
    """The photo that this was made from, or ""."""
    return next((f for f in (emb[:-len(".emb.bin")] + e for e in (".jpg", ".jpeg", ".png", ".webp")) if os.path.isfile(f)), "")


def _views(p):
    """[(where the rows of a picture of this lesson are or belong, its photo or "")]"""
    if p.get("image_embs"):
        return list(zip(p["image_embs"], p.get("photos") or [_beside(e) for e in p["image_embs"]]))
    if p.get("image_emb"):
        return [(p["image_emb"], p.get("image_path") or _beside(p["image_emb"]))]
    return [(lora_trainer._emb_path(p["image_path"]), p["image_path"])] if p.get("image_path") else []


def _about(p):
    """Lessons with the same are about the same thing: one of them in the test and the other sent would tell him the answer."""
    return "|".join(sorted(e for e, _ in _views(p))) or " ".join(p["prompt"].lower().split())


def split(index_id):
    """(lessons to send, lessons for the test at home, how many of them have a picture that only he could do)"""
    if index_id == "router":
        return _split_router()
    got = experts._lessons(index_id)
    if not (lora_trainer.img_embed_binary() and lora_trainer.mmproj_path()):         # then he can't look at the test pictures
        got = [p for p in got if all(lora_trainer.whole_picture(e) for e, _ in _views(p))]
    aside = sorted((p for p in got if experts.is_aside(p)), key=_order)         # he never trains on these
    want = min(TESTS, max(4, len(got) // 8))
    tests = aside[:want]
    if len(tests) < want:           # he may have learned these, which speaks for the weights he has
        tests += sorted((p for p in got if not experts.is_aside(p)), key=_order)[:want - len(tests)]
    asked = set(_about(p) for p in tests)
    return [p for p in got if _about(p) not in asked], tests, 0


def _queued():
    """The drives that a person queued for training."""
    rec = drive_recorder.RECORDER
    return sorted(os.path.basename(p) for p in rec.queued()) if rec else []


def _takes_drives():
    """Why queued drives wait, or "": a PC that can do pictures takes them soon or has them. If that didn't work, he trains on them himself."""
    data = _read()
    if any(r["index"] == DRIVING for r in data.get("runs") or []):
        return "They are with your PCs"
    if data.get("by_himself") is False or not any(p.get("allowed") and p.get("version") == version() for p in _pcs()):
        return ""
    ready = any(r["id"] == DRIVING and r["ready"] for r in _SKILLS["rows"] or [])
    return leaves_it() if ready and ((data.get("tried") or {}).get(DRIVING) or {}).get("drives") != _queued() else ""


def _skill(e):
    i = e.get("id")
    if i == DRIVING:
        learn, tests, pictures = [None] * (drive_recorder.RECORDER.pc_count() if drive_recorder.RECORDER else 0), [], 0
    else:
        learn, tests, pictures = split(i)
    n = len(learn) + len(tests)
    return {"id": i, "name": "Choosing the right skill" if i == "router" else study_log._name(i)[:1].upper() + study_log._name(i)[1:], "lessons": n, "sends": len(learn), "pictures": pictures,
            "ready": n >= LEAST, "why": "" if n >= LEAST else "It has %d lessons, and needs %d." % (n, LEAST)}


def skills():
    """Every skill with lessons, or None while he is counting. That takes seconds on the TX1."""
    mark = [experts._mark(), _queued()]
    with _LOCK:
        begin = not _SKILLS["busy"] and mark != _SKILLS["mark"]
        if begin:
            _SKILLS["busy"] = True

    def work():
        rows = []
        try:
            for e in [{"id": "router"}] + ([{"id": DRIVING}] if drive_recorder.RECORDER else []) + [e for e in weight_index.list_indices() if e.get("id") not in ("router", DRIVING, None)]:
                try:
                    rows.append(_skill(e))
                except Exception as x:
                    print("[pc] %s: %r" % (e.get("id"), x))
            rows = sorted((r for r in rows if r["lessons"] or r["pictures"]), key=lambda r: (not r["ready"], r["id"] != "router", -r["lessons"]))      # every chat depends on the router
        finally:
            _SKILLS.update(rows=rows, mark=mark, busy=False)
    if begin:
        threading.Thread(target=work, name="pc-skills", daemon=True).start()
    return _SKILLS["rows"]


def _base(name="base", path=None):
    """What the PC needs to know of the model that he runs. Reading it takes a while, so that is remembered."""
    path = path or lora_trainer.base_model_path()
    if not path:
        raise Problem("His base model is missing.")
    st = os.stat(path)
    mark = [path, st.st_size, int(st.st_mtime)]
    got = _read().get(name) or {}
    if got.get("mark") != mark:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for part in iter(lambda: f.read(1 << 20), b""):
                h.update(part)
        got = {"mark": mark, "sha256": h.hexdigest()}
        _keep(**{name: got})
    return {"sha256": got["sha256"], "size": st.st_size}


def _take_rows(emb, photo, rows):
    """Keeps what a PC made of a photo."""
    if lora_trainer.whole_picture(emb) or not photo or len(rows) != 4 * ROWS * lora_trainer.EMB_WIDTH:
        return lora_trainer.whole_picture(emb)
    jpg = emb[:-len(".emb.bin")] + ".jpg"
    try:
        if not _beside(emb):        # he could make it anew, and old ones are deleted by the name of the photo
            shutil.copyfile(photo, jpg)
        with open(emb + ".pc", "wb") as f:
            f.write(rows)
        os.replace(emb + ".pc", emb)
    except (OSError, IOError) as e:
        print("[pc] %s" % e)
    return lora_trainer.whole_picture(emb)


def _sample(index_id, p, most, files, job):
    """This lesson in tokens, or []. Its pictures get a number in files, {rows: (number, photo)}."""
    views, stand_in = _views(p), _path("pc_stand_in.emb.bin")
    for emb, photo in views:
        if lora_trainer.whole_picture(emb):
            continue
        if not photo or not os.path.isfile(photo) or os.path.getsize(photo) > MOST_PHOTO:
            return []
        if _read().get("own_eyes"):
            import web_trainer
            if _beside(emb) != photo and not _beside(emb):
                shutil.copyfile(photo, emb[:-len(".emb.bin")] + ".jpg")
            if not web_trainer.encode_image_embedding(photo, out_path=emb, job=job).get("ok"):
                return []
    if views:                       # only the number of rows counts for the tokens
        size = 4 * ROWS * lora_trainer.EMB_WIDTH
        if not os.path.isfile(stand_in) or os.path.getsize(stand_in) != size:
            with open(stand_in, "wb") as f:
                f.write(b"\0" * size)
        now = [e if lora_trainer.whole_picture(e) else stand_in for e, _ in views]
        p = dict((k, v) for k, v in p.items() if not k.startswith("image_"))
        p.update({"image_embs": now} if len(now) > 1 else {"image_emb": now[0]})
    out = []
    for s in lora_trainer.build_samples(index_id, [p], max_tokens=most):
        row = {"tokens": list(s["tokens"]), "loss_from": s["loss_from"]}
        if views:
            if len(views) == 1:
                rows, at = os.path.getsize(now[0]) // (4 * lora_trainer.EMB_WIDTH), s["image_pos"]
                row["tokens"][at:at] = [lora_trainer.PICTURE_TOKEN] * rows
                row["loss_from"] += rows
            row["pictures"] = [files.setdefault(e, (len(files), photo))[0] for e, photo in views]
        out.append(row)
    return out


def pack(index_id, run_id, learn, job=None, tests=(), head_learn=None):
    """What the PC gets to train on."""
    most, samples, files = lora_trainer.train_max_tokens(index_id), [], {}
    if len(learn) > MOST:           # too many to send: a balanced share of all of them, not only the newest
        learn = drive_recorder.spread_lessons(learn, MOST) if index_id == DRIVING else lora_trainer._spread_pairs(learn, MOST)
    for n, p in enumerate(learn):
        if _run(run_id).get("state") != "packing":
            raise Problem("Stopped")
        while _in_the_way() and _run(run_id) and not (job and lora_trainer.stop_requested(job)):
            time.sleep(0.5)
        if job and lora_trainer.stop_requested(job):
            raise Paused()
        if job and n % 20 == 0:
            lora_trainer.update_job(job, message="Packing lessons for your PC: %d of %d..." % (n, len(learn)))
        # group: each gets the same share, so that he doesn't only learn the most common one. about: what belongs together
        more = {"group": p["target_index"]} if index_id == "router" else {"group": drive_recorder.kind(p["reply"]) or "what", "about": drive_recorder.DriveRecorder._which(p["image_embs"])[0]} if index_id == DRIVING else \
            {"about": _about(p)} if _views(p) else {}
        samples += [dict(s, **more) for s in _sample(index_id, p, most, files, job)]
    if len(samples) < 8:
        raise Problem("Too few of its lessons fit into his memory.")
    head_pack = None
    if index_id == DRIVING and head_learn:
        head_rows = []
        for h in head_learn[-MOST:]:
            views = [(e, f) for e, f in zip(h.get("image_embs") or (), h.get("photos") or ()) if f and os.path.isfile(f) or lora_trainer.whole_picture(e)]
            if not views:
                continue
            pics = [files.setdefault(e, (len(files), photo))[0] for e, photo in views]
            head_rows.append({"pictures": pics, "ctx": h["ctx"], "target": h["target"], "kind": h["kind"], "drive": h.get("drive") or ""})
        if len(head_rows) >= 8:
            by_drive = {}
            for r in head_rows:
                by_drive.setdefault(r["drive"], []).append(r)
            hn = min(32, max(2, len(head_rows) // 8))
            hwatch = []
            if len(by_drive) > 1:
                for k in sorted(by_drive, key=lambda k: hashlib.md5(k.encode("utf-8")).hexdigest()):
                    if len(hwatch) < hn and len(by_drive[k]) <= len(head_rows) // 2:
                        hwatch += by_drive[k]
            if not hwatch:
                hwatch = head_rows[:hn]
            hwatch_ids = set(id(r) for r in hwatch)
            htrain = [dict((k, v) for k, v in r.items() if k != "drive") for r in head_rows if id(r) not in hwatch_ids]
            hwatch_clean = [dict((k, v) for k, v in r.items() if k != "drive") for r in hwatch]
            if len(htrain) >= 4:
                head_pack = {"emb_dim": lora_trainer.EMB_WIDTH, "samples": htrain, "watch": hwatch_clean}
    sees = _pc_sees()
    pictures = [{"photo": (sees and _photo_there(f)) or not lora_trainer.whole_picture(e), "both": False} for e, (_n, f) in files.items()]
    if any(p["photo"] for p in pictures):
        # Up to three pictures of the test, both as photos and as his own rows, so that the PC can show that it sees as he does.
        # If he has none of their rows yet, he makes those few himself.
        cand = [(e, f) for p in tests for e, f in _views(p) if _photo_there(f) and e not in files]
        have = [x for x in cand if lora_trainer.whole_picture(x[0])]
        if len(have) < 3 and sees:
            import web_trainer
            for e, f in cand:
                if len(have) >= 3 or (e, f) in have:
                    continue
                if web_trainer.encode_image_embedding(f, out_path=e, job=job).get("ok") and lora_trainer.whole_picture(e):
                    have.append((e, f))
                if lora_trainer.stop_requested(job):
                    break
        for e, f in have[:3]:
            files.setdefault(e, (len(files), f))
        pictures += [{"photo": True, "both": True}] * (len(files) - len(pictures))
        if sees:                    # the other pictures of the test: the PC makes their rows and sends them back for his test
            for e, f in cand:
                if e not in files:
                    files[e] = (len(files), f)
                    pictures.append({"photo": True, "both": False})
    _write({"files": [[e, f] for e, (_n, f) in files.items()]}, "pc_pictures_%s.json" % run_id)
    by = sorted(samples, key=lambda s: hashlib.md5(json.dumps(s["tokens"]).encode("ascii")).hexdigest())
    n = min(32, len(by) // 8)
    abouts = {}
    for s in by:
        abouts.setdefault(s.get("about"), []).append(s)
    if len(abouts) > 1:             # whole drives, or all about a picture: else what he is watched with is almost what he learns
        watch = []
        for k in sorted((k for k in abouts if k), key=lambda k: hashlib.md5(k.encode("utf-8")).hexdigest()):
            if len(watch) < n and len(abouts[k]) <= len(by) // 4:
                watch += abouts[k]
        if watch:
            by, n = watch[:48] + [s for s in by if not any(s is w for w in watch)], min(48, len(watch))
    if index_id == "router":        # some of every skill to watch, or it ends when he only knows the one with the most lessons
        groups = {}
        for s in by:
            groups.setdefault(s["group"], []).append(s)
        watch = [s for g in groups.values() for s in g[:min(8, len(g) // 4)]]
        by, n = watch + [s for s in by if not any(s is w for w in watch)], len(watch)
    rank = max(lora_trainer.DEFAULTS["rank"], experts.room(index_id))
    for s in by:
        s.pop("about", None)
    # The router learns only a name, and was best after three quick passes. The best pass counts, so more of them do no harm
    how = {"lr": experts.ROUTER_LR, "batch": 4, "passes": 10, "patience": 3} if index_id == "router" else {"lr": 5e-4, "batch": 8, "passes": 60, "patience": 4}
    return dict(how, **{"id": run_id, "base": _base(), "eyes": _base("eyes", lora_trainer.mmproj_path()) if any(p["photo"] for p in pictures) else None, "pictures": pictures, "samples": by[n:], "watch": by[:n], "rank": rank, "alpha": float(rank), "layers": max(0, lora_trainer._env_int("AGENT_LORA_LAYERS", 8)),
            "targets": ["q", "k", "v", "o"], "enough": experts.ENOUGH, "drive_head": head_pack,
             "seconds": SECONDS, "seed": int(run_id[:8], 16)})


def send(index_id, himself=False):
    """Somebody pressed the button for this skill, or he picked it himself."""
    if not _keys():
        raise Problem("Set up a PC first, on his own page.")
    if not lora_trainer.trainer_binary():
        raise Problem("His own trainer is missing, and he needs it for the test. Run: bash jetson-native/setup_lora_trainer.sh")
    e = {"id": index_id} if index_id == "router" or index_id == DRIVING and drive_recorder.RECORDER else weight_index.get_index(index_id)
    if not e:
        raise Problem("This skill can't be trained on a PC.")
    with _LOCK:
        data = _read()
        runs = data.get("runs") or []
        if any(r["index"] == e["id"] for r in runs):
            raise Problem("That skill is under way already.")
        name = "Choosing the right skill" if e["id"] == "router" else study_log._name(e["id"])
        runs.append({"id": uuid.uuid4().hex[:12], "index": e["id"], "name": name[:1].upper() + name[1:], "state": "packing", "began": time.time(), "first": not himself, "said": "He is packing its lessons."})
        data["runs"] = runs
        _write(data)
    if e["id"] == DRIVING:
        lora_trainer.yield_to_pcs(drives=True)          # or its lessons are only packed when his own training on the same drives is over
    _begin()


def _by_himself():
    """A PC is on and has nothing to do. The router comes first, then the skill with the most new lessons."""
    data = _read()
    if data.get("by_himself") is False or not lora_trainer.trainer_binary():
        return
    tried, due, busy = data.get("tried") or {}, [], set(r["index"] for r in data.get("runs") or [])
    for r in skills() or []:
        t = tried.get(r["id"]) or {}
        new = r["lessons"] - (t.get("lessons") or 0)
        drives = _queued() if r["id"] == DRIVING else []
        if r["ready"] and r["id"] not in busy and (not t or drives and drives != t.get("drives") or new >= NEW_LESSONS and time.time() - t["at"] > AGAIN_S):
            due.append((r["id"] != "router", -new, r["id"]))
    if due:
        try:
            send(min(due)[2], himself=True)
        except Problem as e:
            print("[pc] %s" % e)


def stop(run_id):
    """Ends it, wherever it is. His weights stay as they are."""
    index_id = _run(run_id).get("index")
    if index_id == DRIVING and drive_recorder.RECORDER:         # as with a training of his own: canceled, they are back under New drives
        drive_recorder.RECORDER._unqueue(drive_recorder.RECORDER.queued())
    if _set(run_id, state="stopped", said="Stopped. His old weights stay."):
        for j in _jobs():
            if j.get("index") == index_id:
                lora_trainer.remove_job(j["job_id"])


def pause(run_id, on):
    """It stops where it is, and the PC can do another skill meanwhile. It goes on there later, on any PC."""
    with _LOCK:
        run = _run(run_id)
        if on and run.get("state") in ("waiting", "training"):
            _set(run_id, state="paused", pc=None, pc_name=None, far=max(run.get("far") or 0, (_NOW.get(run_id) or {}).get("done") or 0 if (_NOW.get(run_id) or {}).get("n") else 0), said="Paused.")
        elif not on and run.get("state") == "paused":
            _set(run_id, state="waiting", said="In the line." + _goes_on(run))
        else:
            raise Problem("That isn't possible now.")


def weights_file(run_id):
    return _path("pc_new_%s.gguf" % run_id)


def drive_head_file(run_id):
    return _path("pc_head_%s.npz" % run_id)


def _tried(index_id, lessons):
    with _LOCK:
        data = _read()
        data["tried"] = dict(data.get("tried") or {}, **{index_id: dict({"at": time.time(), "lessons": lessons}, **({"drives": _queued()} if index_id == DRIVING else {}))})
        _write(data)


def _ship(run, job=None):
    """job: of his line of trainings. With pictures it is needed, because he may have to look at some for the test."""
    more = {}
    if run["index"] == DRIVING:
        if job is None:
            return _ask_for_job(run)
        rec = drive_recorder.RECORDER
        if rec is None:
            raise Problem("His recorder of drives is not running.")
        _tried(DRIVING, rec.pc_count())
        got = rec.pc_lessons(job, embed=not _pc_sees())
        if lora_trainer.stop_requested(job):
            raise Paused()
        if not got.get("ok"):
            raise Problem("Not sent, because %s." % got.get("error"))
        learn, tests, more = got["learn"], got["tests"], {"new": got["new"], "drives": got["drives"], "test_drives": got.get("test_drives") or []}
        seen = [{"image_embs": [rec._emb(f) for f in t[0]], "photos": list(t[0])} for t in tests]
    else:
        learn, tests, _n = split(run["index"])
        if job is None and any(_pictures(p) for p in learn + tests):
            return _ask_for_job(run)
        if job is not None and not _pc_sees():
            tests = lora_trainer.embed_pictures(tests, job)
            if lora_trainer.stop_requested(job):
                raise Paused()
            tests = [p for p in tests if all(lora_trainer.whole_picture(e) for e, _ in _views(p))]
        elif job is not None:       # the PC makes their rows. One without a photo and without rows can't be tested
            tests = [p for p in tests if all(lora_trainer.whole_picture(e) or _photo_there(f) for e, f in _views(p))]
        seen = tests
    if len(learn) + len(tests) < LEAST:
        raise Problem("It has too few lessons.")
    packed = pack(run["index"], run["id"], learn, job, seen, head_learn=got.get("head_learn") if run["index"] == DRIVING else None)
    _write(packed, "pc_job_%s.json" % run["id"])
    ready = [p for p in learn if all(lora_trainer.whole_picture(e) or (_pc_sees() and _photo_there(f)) for e, f in _views(p))]
    _write(dict({"id": run["id"], "tests": tests, "learned": ready[:24] if run["index"] == "router" else ready[-TESTS:]}, **more), "pc_tests_%s.json" % run["id"])
    _tried(run["index"], len(learn) + (0 if run["index"] == DRIVING else len(tests)))
    n = len(packed["samples"]) + len(packed["watch"])
    _set(run["id"], state="waiting", lessons=n, tests=len(tests), pictures=len(packed["pictures"]), said="In the line, with %d lessons%s." % (n, " and %d pictures" % len(packed["pictures"]) if packed["pictures"] else ""))


def _ask_for_job(run):
    if not any(j.get("index") == run["index"] for j in _jobs()) and not lora_trainer.stop_requested():
        lora_trainer.submit_job(run["index"], KIND, test, source="pc")


def _pack(run, job):
    """Packing, in the line of his trainings."""
    lora_trainer.wait_for_motion(job)
    lora_trainer.update_job(job, message="Packing lessons for your PC...")
    try:
        _ship(run, job)
    except (Paused, drive_recorder.Stopped):
        return                              # step() asks again
    except Exception as e:
        said = str(e).rstrip(".") + ". His old weights stay."
        _set(run["id"], state="failed", said=said)
        lora_trainer._finish_train_result(job, {"ok": False, "error": said}, "", "Lessons for your PC")
        return
    lora_trainer._finish_train_result(job, {"ok": True, "index": run["index"]}, "His lessons are ready for your PC.", "")


REFUSED_KEPT = 3                # refused weights of each skill that are kept, so that they can be put in use later


def refused_dir(index_id):
    return _path(os.path.join("pc_refused", re.sub(r"[^A-Za-z0-9_.-]", "_", str(index_id))))


def _keep_refused(index_id, run_id, path):
    """Keeps a copy of weights from a PC that were not used, the last REFUSED_KEPT of each skill."""
    try:
        if not os.path.isfile(path):
            return
        folder = refused_dir(index_id)
        os.makedirs(folder, exist_ok=True)
        dest = os.path.join(folder, "%d_%s.gguf" % (int(time.time()), run_id))
        shutil.copyfile(path, dest)
        old = sorted(f for f in os.listdir(folder) if f.endswith(".gguf"))
        for f in old[:-REFUSED_KEPT]:
            os.remove(os.path.join(folder, f))
    except (OSError, IOError) as e:
        print("[pc] refused weights not kept: %s" % e)


def refused_weights(index_id):
    """The kept refused weights of a skill, oldest first."""
    folder = refused_dir(index_id)
    try:
        return [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.endswith(".gguf")]
    except OSError:
        return []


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
    return agent_router.decide(text, got)["index"] == p["target_index"]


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
    put = [(p, x) for p, x in zip(rows[:n], now) if not agent_router.certain(p["prompt"])]           # router_proven() wants him to be no worse there than the word rules
    grade["rules"] = [sum(x for _, x in put), sum(experts._rules_right([p for p, _ in put])), len(put)]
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
    run = next((r for r in _runs() if r["index"] == job.get("index") and r.get("state") in ("packing", "testing")), None)
    if run is None:
        return
    if run.get("pc_name"):
        lora_trainer.update_job(job, pc_name=str(run["pc_name"]))
    if run["state"] == "packing":
        return _pack(run, job)
    index_id, saved, new_file = run["index"], _read("pc_tests_%s.json" % run["id"]), weights_file(run["id"])
    if saved.get("id") != run["id"] or not os.path.isfile(new_file):
        said = "The weights or the test lessons are gone. His old weights stay."
        lora_trainer.update_job(job, outcome="failed", message="Test of the weights from your PC: " + said)
        _set(run["id"], state="failed", said=said)
        return
    drives = index_id == DRIVING and drive_recorder.RECORDER
    tests, asked = saved["tests"], fixed() if index_id == "router" else []
    if not drives:                  # rows of the test that the PC did not send back, he makes now
        tests = fill_pictures(tests, job)
        saved = dict(saved, learned=fill_pictures(saved["learned"], job))
        if lora_trainer.stop_requested(job):
            return
    pairs = tests + [p for p in asked if not agent_router.certain(p["prompt"])] + saved["learned"]
    lora_trainer.wait_for_motion(job)
    lora_trainer.rebuild_if_changed(job)
    try:
        if drives:
            driven = drives.pc_test(job, saved, new_file)
            if driven is None:
                return
        else:
            lora_trainer.update_job(job, message="Testing the weights from your PC: how good he is without them...")
            old = lora_trainer.measure_exact(index_id, pairs, lora_trainer.current_lora(index_id), job)
            lora_trainer.update_job(job, message="Testing the weights from your PC: how good he is with them...")
            new = old and lora_trainer.measure_exact(index_id, pairs, new_file, job)
    except RuntimeError as e:
        said = "The test failed: %s. His old weights stay." % str(e)[:200]
        lora_trainer._finish_train_result(job, {"ok": False, "error": said}, "", "Test of the weights from your PC")
        _set(run["id"], state="failed", said=said)
        return
    if not drives and (not old or not new) or lora_trainer.stop_requested(job):
        return                                              # the loop below asks again
    got = run.get("trained") or {}
    if drives:
        why, better = driven[0], ""
    elif index_id == "router":
        why, grade, better = judge_router(tests, asked, saved["learned"], old, new, agent_router.router_proven())
    else:
        why, err = judge(tests, saved["learned"], old, new)
        better = "" if why else "On %d lessons that were not sent his error fell from %.2f to %.2f." % (len(tests), err[0], err[1])
    diverged = lora_trainer.divergence_reason(got.get("loss_start"), got.get("loss_end")) or ""
    # While a skill is still learning (in its hours, or never better than guessing) its test does not throw weights out, as in his own training.
    # Not when the numbers diverged, and not the router.
    against = "" if diverged else experts.against_test(index_id, why)
    why = "" if against else why or diverged
    lora_trainer.wait_for_motion(job)
    if lora_trainer.stop_requested(job) or _run(run["id"]).get("state") != "testing":
        return
    summary = {"loss_start": got.get("loss_start"), "loss_end": got.get("loss_end"), "steps": got.get("passes")}
    learning = None
    saved["learning"] = against          # pc_done() says it when the test spoke against weights that are kept anyway
    if not why:
        dest, backup = lora_trainer.install_lora(index_id, new_file)
        loaded = lora_trainer.ensure_lora_loaded(dest)
        if not loaded.get("ok"):
            why = "his model did not take them (%s)" % str(loaded.get("detail"))[:160]
            if backup:
                lora_trainer.rollback_lora(index_id)
            else:
                lora_trainer.set_aside_lora(index_id)
                lora_trainer.restart_llama_server()
    experts.learned(index_id, summary, why, "pc", harm=False)        # it says nothing about his own training
    head_note = ""
    if drives:
        better = drives.pc_done(saved, why, driven[1], driven[2])
        hp = drive_head_file(run["id"])
        if os.path.isfile(hp):
            h_why, _h_metrics, h_sum = drives.pc_test_head(job, saved, hp)
            if h_sum:
                head_note = " Driving head: %s (%s)." % (h_sum, "in use" if not h_why else "not used: %s" % h_why)
    if why:
        _keep_refused(index_id, run["id"], new_file)
        said, state = ("Not used, because %s. His old weights stay. %s" % (why, better if drives else "")).strip(), "refused"
    else:
        lora_trainer.record_training_result(index_id, got.get("loss_end"))
        if not against and experts._of(index_id).get("hours") is None:      # else his own training would be kept on top of these whatever the test says
            experts._change(index_id, hours=0.0)
        state, said = "kept", "In use. " + better
        if against:
            learning = experts.kept_learning(index_id, against)
            said = said.rstrip() + experts.said_learning({"learning": learning})
        if index_id == "router":        # it has to speak for these weights, because router_proven() goes by it
            experts._change("router", grade=grade)
            agent_router.mark_router_examples_trained()
            agent_router.record_router_catalog_sig()
            if not agent_router.router_proven():
                said = "Kept, but the word rules go on choosing until he is surer. " + better
    if head_note:
        said = (said + head_note).strip()
    if "because" in str(got.get("device")):         # a game needed the card, for example
        said += " It was trained on the processor%s." % str(got["device"])[len("cpu"):].rstrip(".")
    # The time the PC trained counts toward the skill's hours, as the time his own trainer computed does. Only what is in use counts.
    seconds = lora_trainer._finite(got.get("seconds"))
    if seconds is not None and seconds > 0:
        studied = study_log.ran(index_id, [p for p in (saved.get("learned") or []) if isinstance(p, dict)] or [{"prompt": "pc"}], seconds, method={"why": "pc", "pc": run.get("pc_name") or ""})
        if not why:
            study_log.kept(studied)
    result = {"ok": True, "index": index_id, "kept": not why, "text": said}
    if learning:
        result["learning"] = learning
    lora_trainer._finish_train_result(job, result, "Weights from your PC: " + said, "")
    _set(run["id"], state=state, said=said)


lora_trainer.register_job_rebuilder(KIND, lambda spec: test)
lora_trainer.RESERVED[0] = leaves_it
lora_trainer.DRIVES[0] = _takes_drives


# ---------------------------------------------------------------- packing and testing. For the rest the PC asks

def step():
    """Returns how long to wait, or None if there is nothing to do here."""
    for run in _runs():
        try:
            if run.get("state") == "packing":
                if not _in_the_way(run):
                    _ship(run)
            elif run.get("state") == "testing" and not any(j.get("index") == run["index"] for j in _jobs()) and not lora_trainer.stop_requested():
                lora_trainer.submit_job(run["index"], KIND, test, source="pc", fields={"pc_name": run["pc_name"]} if run.get("pc_name") else None)
        except Problem as e:
            _set(run["id"], state="failed", said=str(e).rstrip(".") + ". His old weights stay.")
        except Exception as e:
            print("[pc] %r" % e)
            _set(run["id"], state="failed", said="It failed: %s: %s. His old weights stay." % (type(e).__name__, str(e)[:200]))
    return POLL_S if any(r.get("state") in ("packing", "testing") for r in _runs()) else None


def _loop():
    while True:
        _WAKE.clear()
        try:
            wait = step()
        except Exception as e:      # the disk is full, for example
            print("[pc] %r" % e)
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
            _THREAD[0] = threading.Thread(target=_loop, name="pc-train", daemon=True)
            _THREAD[0].start()


def start():
    """When he starts: goes on with what was under way."""
    if any(r.get("state") in ("packing", "testing") for r in _runs()):
        _begin()


# ---------------------------------------------------------------- for his page and for Robolink

def state():
    _look_after()
    data, pcs, runs = _read(), [], []
    for p in _pcs():
        if p.get("name"):
            pcs.append({"id": p["id"], "name": p["name"], "gpu": p.get("gpu") or ("Processor only, because its graphics card can't be used. %s" % p["no_gpu"] if p.get("no_gpu") else ""), "on": _on(p["id"]), "allowed": bool(p.get("allowed")), "note": p.get("note") or "", "old": p.get("version") != version()})
    able = [p for p in pcs if p["on"] and p["allowed"]]
    for r in _runs():
        row = dict(((k, r.get(k)) for k in ("id", "index", "name", "state", "said", "pc_name")), trouble="")
        if r["state"] == "training":
            now = _NOW.get(r["id"]) or {}
            row.update(progress=now.get("done"), left=now.get("left"), phase=now.get("phase"), warm=now.get("warm"))
            if now.get("phase") == "held":
                row.update(left=None, phase="training", said="%s runs on battery. It goes on when it is plugged in." % (r.get("pc_name") or "The PC"))
            elif now.get("phase") == "cooling":       # in said, because Robolink shows that as it is
                row.update(left=None, phase="training", said="%s is too warm%s. It takes a break and goes on by itself." % (r.get("pc_name") or "The PC", "" if row["warm"] is None else " (%d °C)" % row["warm"]))
            elif row["warm"] is not None:
                row["said"] = "%s Its graphics card is at %d °C." % (row["said"], row["warm"])
            if not _on(r.get("pc")):
                row["trouble"] = "%s doesn't answer. If it stays away, the skill goes back into the line." % (r.get("pc_name") or "The PC")
        elif r["state"] == "paused":
            row.update(progress=r.get("far") or 0)
        elif r["state"] == "waiting":
            row["trouble"] = "No PC is on." if not able else "The program on your PC is older and can't do pictures. Add the PC again on his own page." if r.get("pictures") and not any(p["old"] is False for p in able) else next((p["note"] for p in able if p["note"]), "") if all(p["note"] for p in able) else ""
        runs.append(row)
    rows = skills() if pcs else []
    busy = set(r["index"] for r in runs)
    return {"ok": True, "pcs": pcs, "runs": runs, "by_himself": data.get("by_himself") is not False, "can_pause": True, "rest_h": _rest(), "past": (data.get("past") or [])[:5],
            "skills": [dict(r, busy=r["id"] in busy) for r in rows or []], "counting": rows is None, "least": LEAST}


def act(data):
    """{"do": "state", "train", "stop", "pause" or "resume" with an id, "by_himself" with on, "rest" with hours, "allow" with a pc and on, or "forget_pc" with a pc}"""
    do = data.get("do")
    try:
        if do == "train":
            send(str(data.get("id") or ""))
        elif do == "stop":
            stop(str(data.get("id") or ""))
        elif do in ("pause", "resume"):
            pause(str(data.get("id") or ""), do == "pause")
        elif do == "by_himself":
            _keep(by_himself=data.get("on") is True)
        elif do == "rest":
            hours = lora_trainer._finite(data.get("hours"))
            if hours is None or not 0 <= hours <= MOST_REST_H:
                raise Problem("Enter hours from 0 to %d." % MOST_REST_H)
            _keep(rest_h=hours)
        elif do == "allow":
            _allow(str(data.get("pc") or ""), data.get("on") is True)
        elif do == "forget_pc":
            _forget(str(data.get("pc") or ""))
        elif do != "state":
            return {"ok": False, "error": "He doesn't know what to do."}
    except (Problem, IOError) as e:
        return dict(state(), ok=False, error=str(e))
    return state()
