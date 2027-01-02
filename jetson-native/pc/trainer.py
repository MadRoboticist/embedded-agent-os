#!/usr/bin/env python3
"""Runs in the background on the PC of Twisty's owner and asks him every few seconds whether there is something to train.

It only ever calls Twisty, at the address in settings.json, and every question and answer is signed with the key in there. Nothing
can connect to this PC, and it takes nothing from him that is run: only lessons and his base model. Lessons are deleted when a
training is over. How far it is stays on the disk and goes to him every two minutes, so that it goes on where it was after a restart,
on another PC too. The training itself is lora_train.py, a program of its own with a lower priority and half of the processor.
On battery nothing is begun, and what is under way waits. trainer.log says what happened. Python standard library only."""
import ctypes
import hashlib
import hmac
import http.client
import json
import os
import platform
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse

HERE = os.path.dirname(os.path.abspath(__file__))
WORK, BASE, EYES = os.path.join(HERE, "work"), os.path.join(HERE, "base.gguf"), os.path.join(HERE, "eyes.gguf")
WINDOWS = os.name == "nt"
ASK_S, TELL_S, FIND_S, SEND_S = 10.0, 5.0, 60.0, 120.0
PYTHON = os.path.join(os.path.dirname(sys.executable), "python.exe") if WINDOWS else sys.executable
QUIET = {"creationflags": 0x08000000 | 0x00004000} if WINDOWS else {}         # no window, and below normal priority
GPU, LOOK_S = ["", "", 0.0], 600.0           # its name, or why it can't be used, and when that was looked up
ALONE = 47811                   # a port of this PC, held so that the program runs only once
LOCK = threading.Lock()


class Away(Exception):
    """He doesn't answer."""


class Denied(Exception):
    """The key doesn't count any more, or it isn't him."""


def log(text):
    path = os.path.join(HERE, "trainer.log")
    try:
        if os.path.getsize(path) > 500000:
            os.replace(path, path + ".old")
    except OSError:
        pass
    with open(path, "a", encoding="utf-8") as f:
        f.write(time.strftime("%Y-%m-%d %H:%M:%S ") + text + "\n")


with open(os.path.join(HERE, "settings.json"), encoding="utf-8-sig") as f:
    S = json.load(f)
AT, NUMBER, FOUND = [S["at"][0]], [0], [0.0]


def sign(way, n, body):
    return hmac.new(S["key"].encode("ascii"), ("%s\n%s\n" % (way, n)).encode("ascii") + body, hashlib.sha256).hexdigest()


def call(at, ask, blob=b"", timeout=60):
    """(his answer, the file that came with it)"""
    with LOCK:                  # one at a time: the numbers have to arrive in order
        NUMBER[0] = max(NUMBER[0] + 1, int(time.time() * 1000))
        n, body = str(NUMBER[0]), json.dumps(ask).encode("utf-8") + b"\n" + blob
        u = urllib.parse.urlsplit(at)
        con = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        try:
            con.request("POST", "/api/pc/talk", body, {"Content-Type": "application/octet-stream", "X-Pc": S["pc"], "X-Number": n, "X-Sign": sign("ask", n, body)})
            res = con.getresponse()
            got, signed = res.read(), res.getheader("X-Sign") or ""
        except (OSError, http.client.HTTPException) as e:
            raise Away(str(e))
        finally:
            con.close()
    if res.status != 200 or not hmac.compare_digest(signed, sign("answer", n, got)):
        raise Denied("He answered with %d" % res.status)
    line, _, more = got.partition(b"\n")
    return json.loads(line.decode("utf-8")), more


def say(do, blob=b"", timeout=60, **what):
    return call(AT[0], dict(what, do=do), blob, timeout)


def find():
    """He may have another address now: first his name, then everything close to the address of this PC."""
    if time.monotonic() - FOUND[0] < FIND_S and FOUND[0]:
        return
    FOUND[0] = time.monotonic()
    near = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect((urllib.parse.urlsplit(AT[0]).hostname, 9))      # sends nothing, and tells which address is used for that
        me = s.getsockname()[0]
        s.close()
        near = ["%s.%d" % (me.rpartition(".")[0], i) for i in range(1, 255) if not me.endswith(".%d" % i)]
    except OSError:
        pass
    open_, todo = [], queue.Queue()
    for ip in near:
        todo.put(ip)

    def look():
        while True:
            try:
                ip = todo.get_nowait()
            except queue.Empty:
                return
            try:
                socket.create_connection((ip, S["port"]), timeout=1).close()
                open_.append("http://%s:%d" % (ip, S["port"]))
            except OSError:
                pass
    crew = [threading.Thread(target=look, daemon=True) for _ in range(32)]
    for t in crew:
        t.start()
    for t in crew:
        t.join(20)
    for at in S["at"] + open_:
        try:
            call(at, {"do": "here"}, timeout=8)
        except (Away, Denied, ValueError):
            continue
        if at != AT[0]:
            log("He is at %s now." % at)
        AT[0] = at
        return


class Power(ctypes.Structure):
    _fields_ = [("ac", ctypes.c_byte), ("battery", ctypes.c_byte), ("percent", ctypes.c_byte), ("saver", ctypes.c_byte), ("left", ctypes.c_ulong), ("full", ctypes.c_ulong)]


def on_battery():
    if not WINDOWS:
        return False
    p = Power()
    return bool(ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(p))) and p.ac == 0


def awake(on):
    """The PC doesn't go to sleep by itself during a training. Its screen does."""
    if WINDOWS:
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001 if on else 0x80000000)


def card():
    """Finds out which graphics card the training can use, or why it can't use the one in this PC."""
    try:
        with open(os.path.join(HERE, "card.txt"), encoding="utf-8") as f:
            there = f.read().strip()
    except OSError:
        there = ""
    name, why = look()
    GPU[:] = name, "" if name or not there else "%s: %s" % (there, why), time.monotonic()
    log("It trains on %s." % (name or "the processor" + (", because its card can't be used. " + GPU[1] if GPU[1] else "")))


def look():
    try:
        said = subprocess.run([PYTHON, os.path.join(HERE, "lora_train.py"), "--check"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL, timeout=300, **QUIET).stdout
        got = json.loads(said.decode("utf-8").splitlines()[-1])
        return got.get("gpu") or "", str(got.get("why") or "")
    except (OSError, ValueError, IndexError, subprocess.SubprocessError) as e:
        return "", "the test of it failed (%s)" % type(e).__name__


def hello():
    return {"do": "hello", "name": platform.node(), "gpu": GPU[0], "no_gpu": GPU[1], "cores": os.cpu_count(), "has": has(), "version": S["version"], "note": "Your PC runs on battery. It begins when it is plugged in." if on_battery() else ""}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 22), b""):
            h.update(part)
    return h.hexdigest()


def fetch_base(base, job, path=BASE, do="base"):
    """His base model, or with do="eyes" what he looks at pictures with, once. Half of it is kept if he goes away."""
    if os.path.isfile(path) and os.path.getsize(path) == base["size"] and digest(path) == base["sha256"]:
        return True
    part = path + ".part"
    while True:
        have = os.path.getsize(part) if os.path.isfile(part) else 0
        if have >= base["size"]:
            break
        if not say("progress", id=job, phase="fetching", done=round(have / base["size"], 3))[0].get("go"):
            return False
        for _ in range(8):
            _a, more = say(do, **{"from": have})
            if not more:
                break
            with open(part, "ab") as f:
                f.write(more)
            have += len(more)
        if not more and have < base["size"]:
            raise ValueError("his base model did not arrive whole")
    if digest(part) != base["sha256"]:
        os.remove(part)
        raise ValueError("his base model did not arrive whole")
    os.replace(part, path)
    return True


def fetch_pictures(job, at):
    """The pictures of the lessons, as photos or as what he made of them. One that he has no more is left out, with its lessons."""
    folder, told = os.path.join(at, "pictures"), 0.0
    os.makedirs(folder, exist_ok=True)
    for n, p in enumerate(job["pictures"]):
        for kind, want in (("photo", p["photo"]), ("rows", not p["photo"] or p["both"])):
            path = os.path.join(folder, "%d.%s" % (n, "jpg" if kind == "photo" else "emb"))
            if not want or os.path.isfile(path):
                continue
            if time.monotonic() - told > TELL_S:
                told = time.monotonic()
                if not say("progress", id=job["id"], phase="fetching", done=round(n / len(job["pictures"]), 3))[0].get("go"):
                    return False
            got, more = say("picture", id=job["id"], n=n, kind=kind)
            if got.get("ok"):
                with open(path + ".part", "wb") as f:
                    f.write(more)
                os.replace(path + ".part", path)
    return True


def bring_rows(job, at):
    """What this PC made of the photos goes back to him, so that he never has to do it himself."""
    for n, p in enumerate(job.get("pictures") or []):
        path = os.path.join(at, "pictures", "%d.emb" % n)
        if p["photo"] and not p["both"] and os.path.isfile(path):
            with open(path, "rb") as f:
                rows = f.read()
            patient(lambda: say("rows", rows, 60, id=job["id"], n=n))


def patient(what):
    """Goes on asking while he is away, for example because he restarts."""
    began = time.monotonic()
    while True:
        try:
            return what()
        except Away:
            if time.monotonic() - began > 3600:
                raise
            find()
            time.sleep(ASK_S)


def has():
    """The trainings that are begun here."""
    try:
        return sorted(n for n in os.listdir(WORK) if os.path.isdir(os.path.join(WORK, n)))
    except OSError:
        return []


def spent(at):
    """Seconds of training in what is saved here, or -1."""
    try:
        with open(os.path.join(at, "saved.npz.json"), encoding="utf-8") as f:
            return json.load(f)["spent"] if os.path.isfile(os.path.join(at, "saved.npz")) else -1
    except (OSError, ValueError, KeyError):
        return -1


def bring_saved(at, job_id):
    """How far it is goes to him, too: if this PC is gone for long, another one goes on from there."""
    if spent(at) < 0:
        return
    with open(os.path.join(at, "saved.npz.json"), encoding="utf-8") as f:
        far = json.load(f)
    with open(os.path.join(at, "saved.npz"), "rb") as f:
        say("saved", f.read(), 60, id=job_id, spent=far["spent"], at=far["done"])


def flag(at, name, on):
    """A file that lora_train.py looks for."""
    path = os.path.join(at, name)
    if on:
        open(path, "w").close()
    elif os.path.exists(path):
        os.remove(path)


def run(job, at, now):
    """Trains until it is done, and returns the result. None if he wants it to stop or pause. It goes on where it was."""
    job_id, falls, sent, charged = job["id"], 0, [time.monotonic(), spent(at)], [True]
    while True:
        for name in ("pause", "hold"):
            flag(at, name, False)
        errors = open(os.path.join(at, "errors.txt"), "w+", encoding="utf-8", errors="replace")
        child = subprocess.Popen([PYTHON, os.path.join(HERE, "lora_train.py"), os.path.join(at, "job.json"), BASE, at], stdout=subprocess.PIPE, stderr=errors, stdin=subprocess.DEVNULL, cwd=at, **QUIET)
        try:
            def listen(out=child.stdout):
                for line in out:
                    try:
                        new = json.loads(line.decode("utf-8"))
                        now.clear()
                        now.update(new)
                    except ValueError:
                        pass
            threading.Thread(target=listen, daemon=True).start()
            while child.poll() is None:
                if on_battery() == charged[0]:
                    charged[0] = not charged[0]
                    flag(at, "hold", not charged[0])
                    log("It goes on." if charged[0] else "It waits until this PC is plugged in again.")
                try:
                    got = say("progress", timeout=20, id=job_id, **dict(now))[0]
                    if not got.get("go"):
                        if got.get("keep"):
                            flag(at, "pause", True)
                            try:
                                child.wait(40)
                            except subprocess.TimeoutExpired:
                                pass
                            bring_saved(at, job_id)
                        log("Paused." if got.get("keep") else "Stopped.")
                        return None
                    if time.monotonic() - sent[0] > SEND_S and spent(at) > sent[1]:
                        sent[:] = time.monotonic(), spent(at)
                        bring_saved(at, job_id)
                except Away:
                    find()      # he trains on meanwhile, and the result is brought when he is back
                try:
                    child.wait(TELL_S)
                except subprocess.TimeoutExpired:
                    pass
            try:
                with open(os.path.join(at, "result.json"), encoding="utf-8") as f:
                    return json.load(f)
            except (OSError, ValueError):
                errors.seek(0)
                why = "it ended early (%s). %s" % (child.returncode, errors.read()[-300:].strip().replace("\n", " "))
            falls += 1
            if falls > 2:
                return {"ok": False, "error": why}
            log("It goes on after an error: %s" % why)
        finally:
            if child.poll() is None:
                child.kill()
                child.wait()
            errors.close()


def work(job_id):
    at = os.path.join(WORK, job_id)
    os.makedirs(at, exist_ok=True)
    got = say("job", id=job_id)[0]
    if not got.get("ok"):
        return
    job, over = got["job"], False
    awake(True)
    try:
        try:
            try:                # it was done already, but he was away
                with open(os.path.join(at, "result.json"), encoding="utf-8") as f:
                    res = json.load(f)
            except (OSError, ValueError):
                res = None
            if res is None:
                if not patient(lambda: fetch_base(job["base"], job_id)):
                    return
                if job.get("eyes") and not patient(lambda: fetch_base(job["eyes"], job_id, EYES, "eyes")):
                    return
                if job.get("pictures") and not patient(lambda: fetch_pictures(job, at)):
                    return
                with open(os.path.join(at, "job.json"), "w", encoding="utf-8") as f:
                    json.dump(job, f)
                his, more = patient(lambda: say("resume", id=job_id))
                if his.get("ok") and his["spent"] > spent(at):
                    with open(os.path.join(at, "saved.npz"), "wb") as f:
                        f.write(more)
                    with open(os.path.join(at, "saved.npz.json"), "w", encoding="utf-8") as f:
                        json.dump({"spent": his["spent"], "done": his["at"]}, f)
                log("Training %s with %d lessons%s." % (job_id, len(job["samples"]), ", from where it was" if spent(at) >= 0 else ""))
                res = run(job, at, {"phase": "preparing", "done": 0.0})
                if res is None:
                    return
            if not res.get("strange"):
                bring_rows(job, at)
        except (OSError, ValueError, KeyError) as e:
            res = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:200])}
        blob = b""
        if res.get("ok"):
            head_path = os.path.join(at, "drive_head.npz")
            if os.path.isfile(head_path):
                with open(head_path, "rb") as f:
                    head_blob = f.read()
                patient(lambda: say("drive_head", head_blob, 60, id=job_id))
            with open(os.path.join(at, "weights.gguf"), "rb") as f:
                blob = f.read()
        patient(lambda: say("result", blob, 180, id=job_id, result=res))
        over = True
        log("Done in %s s." % res.get("seconds") if res.get("ok") else "It failed: %s" % res.get("error"))
    finally:
        awake(False)
        if over:                # else it stays until he says that he doesn't need it any more
            shutil.rmtree(at, ignore_errors=True)


def main():
    alone = socket.socket()
    try:
        alone.bind(("127.0.0.1", ALONE))
    except OSError:
        return                  # it runs already
    log("Started.")
    card()
    lost = denied = 0
    while True:
        wait = ASK_S
        try:
            got = call(AT[0], hello(), timeout=20)[0]
            job = got.get("job")
            for old in got.get("drop") or ():           # over, stopped, or another PC did it
                if old in has():
                    shutil.rmtree(os.path.join(WORK, old), ignore_errors=True)
            if lost or denied:
                log("He answers again.")
            lost = denied = 0
            if job:
                work(job)
                wait = 1.0
            elif GPU[1] and time.monotonic() - GPU[2] > LOOK_S:      # a new driver, or it was not ready yet after the start
                card()
        except Away:
            lost += 1
            if lost == 3:
                log("He doesn't answer.")
            if lost >= 3:
                find()
        except Denied as e:
            denied += 1
            if denied == 3:
                log("%s. If this PC was removed on his page, remove this program, too." % e)
            if denied >= 3:
                find()
                wait = FIND_S
        except Exception as e:
            log("%s: %s" % (type(e).__name__, e))
            wait = FIND_S
        time.sleep(wait)


if __name__ == "__main__":
    main()
