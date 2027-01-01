#!/usr/bin/env python3
"""The program for his owner's PC on a real Windows, as .github/workflows/pc-trainer.yml runs it: the downloaded file installs it, it
trains on a tiny model, brings the weights, and removes itself. A small server here plays Twisty with the real signing. With
TWISTY_CARD set it installs the library for NVIDIA cards, and has to fall back to the processor where there is none."""
import hashlib
import hmac
import http.server
import json
import os
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(os.environ["LOCALAPPDATA"], "TwistyTrainer")
KEY, PC = "ab" * 32, "0" * 12
STATE = {"rows": [], "saved": None, "paused": False, "job": None, "result": None, "blob": b"", "hello": None, "progress": [], "bad": 0}
bad = []


def check(name, ok, detail=""):
    print("PASS" if ok else "FAIL", name, "" if ok else detail, flush=True)
    if not ok:
        bad.append(name)


def sign(way, n, body):
    return hmac.new(KEY.encode(), ("%s\n%s\n" % (way, n)).encode() + body, hashlib.sha256).hexdigest()


class Twisty(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_POST(self):
        body, n = self.rfile.read(int(self.headers["Content-Length"])), self.headers["X-Number"]
        if self.headers["X-Pc"] != PC or self.headers["X-Sign"] != sign("ask", n, body):
            STATE["bad"] += 1
            self.send_error(403)
            return
        line, _, blob = body.partition(b"\n")
        ask, got, more = json.loads(line.decode()), {"ok": True}, b""
        if ask["do"] == "hello":
            STATE["hello"] = ask
            got["job"] = JOB["id"] if STATE["job"] and not STATE["result"] else None
        elif ask["do"] == "job":
            got["job"] = JOB
        elif ask["do"] == "base":
            more = MODEL[ask["from"]:ask["from"] + (1 << 20)]
        elif ask["do"] == "eyes":
            more = EYES[ask["from"]:ask["from"] + (1 << 20)]
        elif ask["do"] == "picture":
            more = PHOTO
        elif ask["do"] == "rows":
            STATE["rows"].append(len(blob))
        elif ask["do"] == "saved":
            STATE["saved"] = (ask, blob)
        elif ask["do"] == "resume":
            got["ok"] = False
        elif ask["do"] == "progress":
            STATE["progress"].append(ask)
            got["go"] = bool(STATE["paused"]) or not ask.get("n")         # once in the middle of it somebody presses Pause
            if not got["go"]:
                got["keep"] = STATE["paused"] = True
        elif ask["do"] == "result":
            STATE.update(result=ask["result"], blob=blob)
        out = json.dumps(got).encode() + b"\n" + more
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.send_header("X-Sign", sign("answer", n, out))
        self.end_headers()
        self.wfile.write(out)


def until(f, s):
    end = time.time() + s
    while time.time() < end:
        if f():
            return True
        time.sleep(0.5)
    return False


# the same tiny model as in the other tests
src = open(os.path.join(HERE, "test_pause_training.py"), encoding="utf-8").read()
import random
import struct
exec(src[src.index("def write_model"):src.index("# Not named tx1-lora-train")])
TMP = tempfile.mkdtemp()
write_model(os.path.join(TMP, "m.gguf"))
MODEL = open(os.path.join(TMP, "m.gguf"), "rb").read()
src = open(os.path.join(HERE, "test_pc_train.py"), encoding="utf-8").read()
exec(src[src.index("def write_eyes"):src.index('T = "general"')])
write_eyes(os.path.join(TMP, "e.gguf"))
EYES = open(os.path.join(TMP, "e.gguf"), "rb").read()
from PIL import Image
Image.new("RGB", (64, 48), (200, 30, 30)).save(os.path.join(TMP, "p.jpg"))
PHOTO = open(os.path.join(TMP, "p.jpg"), "rb").read()
rnd = random.Random(1)
lessons = [{"tokens": [5 + k, 9, 7] + [40 + k] * 6, "loss_from": 3} for k in range(40)]
lessons[5:8] = [{"tokens": [5, -1, -1, -1, -1, 7] + [40 + k] * 6, "loss_from": 6, "pictures": [0]} for k in range(3)]
JOB = {"id": "1" * 12, "eyes": {"sha256": hashlib.sha256(EYES).hexdigest(), "size": len(EYES)}, "pictures": [{"photo": True, "both": False}], "base": {"sha256": hashlib.sha256(MODEL).hexdigest(), "size": len(MODEL)}, "samples": lessons[4:], "watch": lessons[:4], "rank": 8, "alpha": 8.0, "layers": 2,
       "targets": ["q", "k", "v", "o"], "lr": 5e-3, "batch": 8, "passes": 4000, "patience": 4000, "enough": 0.0, "seconds": 25, "seed": 1}
server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Twisty)
threading.Thread(target=server.serve_forever, daemon=True).start()
PORT = server.server_address[1]

# the file, as program() in pc_train.py makes it
text = open(os.path.join(HERE, "pc", "install.cmd"), encoding="utf-8").read()
settings = {"pc": PC, "key": KEY, "at": ["http://127.0.0.1:%d" % PORT], "port": PORT, "version": "test"}
for name, body in (("settings.json", json.dumps(settings)), ("trainer.py", None), ("lora_train.py", None)):
    text = text.replace("{{%s}}" % name, (body or open(os.path.join(HERE, "pc", name), encoding="utf-8").read()).rstrip("\n"))
FILE = os.path.join(TMP, "Dave's Twisty trainer (1).cmd")          # a name that is hard to quote
with open(FILE, "wb") as f:
    f.write(text.replace("\n", "\r\n").encode("utf-8"))

began = time.time()
OUT = os.path.join(TMP, "out.txt")           # a file, because what it starts in the background would keep a pipe open
with open(OUT, "wb") as f:
    child = subprocess.Popen(["cmd", "/c", FILE], env=dict(os.environ, TWISTY_QUIET="1"), stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
over = until(lambda: child.poll() is not None, 900)
said = open(OUT, "rb").read()
print(said.decode("utf-8", "replace"), "%d s" % (time.time() - began), flush=True)
if not over:
    print(subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Process | Where-Object { $_.Name -match 'uv|python|powershell|cmd' } | Format-List Name, CommandLine"], stdout=subprocess.PIPE).stdout.decode("utf-8", "replace")[:6000], flush=True)
check("it installs", over and b"Done. It runs" in said)
if bad:
    os._exit(1)
check("its program says hello", until(lambda: STATE["hello"], 120) and STATE["hello"]["version"] == "test" and not STATE["bad"], STATE["hello"])
check("it says why it doesn't use the card", ("driver is missing" in STATE["hello"]["no_gpu"]) if os.environ.get("TWISTY_CARD") else STATE["hello"]["no_gpu"] == "", STATE["hello"])
STATE["job"] = True
check("it trains and brings the weights", until(lambda: STATE["result"], 300) and STATE["result"]["ok"] and STATE["blob"][:4] == b"GGUF", STATE["result"])
print(STATE["result"], STATE["progress"][-1:])
check("paused in the middle, it saved how far it was and went on from there", STATE["paused"] and STATE["saved"] and STATE["saved"][1][:2] == b"PK" and "from where it was" in open(os.path.join(DIR, "trainer.log"), encoding="utf-8").read(), STATE["saved"] and STATE["saved"][0])
check("it made the rows of a photo", STATE["rows"] == [4 * 4 * 128], STATE["rows"])
check("it got better", STATE["result"] and STATE["result"].get("watch_end", 9) < STATE["result"].get("watch_start", 0), STATE["result"])
check("nothing of the lessons is left", until(lambda: not os.listdir(os.path.join(DIR, "work")), 20))
startup = os.path.join(os.environ["APPDATA"], r"Microsoft\Windows\Start Menu\Programs")
check("it starts with Windows, and can be removed", os.path.isfile(os.path.join(startup, "Startup", "Twisty trainer.lnk")) and os.path.isfile(os.path.join(startup, "Remove Twisty trainer.lnk")), os.listdir(startup))
print(open(os.path.join(DIR, "trainer.log"), encoding="utf-8").read())

# again, as with a newer version: it is fast, and only one runs
began = time.time()
subprocess.run(["cmd", "/c", FILE], env=dict(os.environ, TWISTY_QUIET="1"), timeout=900)
check("a second time takes little", time.time() - began < 240, time.time() - began)
size = sum(os.path.getsize(os.path.join(d, f)) for d, _s, fs in os.walk(DIR) for f in fs)
print("It takes %.1f GB" % (size / 1e9))
subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(DIR, "remove.ps1")], env=dict((k, v) for k, v in os.environ.items() if k.upper() != "PSMODULEPATH"), timeout=300)
check("it is gone afterwards", not os.path.exists(DIR) and not os.path.exists(os.path.join(startup, "Startup", "Twisty trainer.lnk")), os.path.exists(DIR) and os.listdir(DIR))
print("%d failed" % len(bad))
os._exit(1 if bad else 0)
