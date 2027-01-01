#!/usr/bin/env python3
"""Weight sets that come and go while llama-server runs (lora_cache.py), against a stand-in for llama-server. Python 3.6 compatible."""
import json
import os
import subprocess
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

W = tempfile.mkdtemp(prefix="lora_cache_")
os.environ["AGENT_WEIGHTS_ROOT"] = W
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import agent_router
import lora_cache
import lora_trainer
import weight_index

good = bad = 0


def check(name, ok, got=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("%s  %s%s" % ("ok  " if ok else "FAIL", name, "" if ok else "   " + str(got)[:900]))


class Server(BaseHTTPRequestHandler):
    """places: the file at each id, or None. can: has the command of setup_fast_weights.sh."""
    places, can, swaps, asked, steal = [], True, [], [], None

    def log_message(self, *a):
        pass

    def out(self, code, body):
        raw = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def rows(self):
        return [{"id": i, "path": p, "scale": 0.0} for i, p in enumerate(Server.places) if p]

    def do_GET(self):
        self.out(200, self.rows())

    def do_POST(self):
        b = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode() or "{}")
        if self.path == "/lora-adapters/swap":
            if not Server.can:
                return self.out(404, {"error": {"message": "File Not Found"}})
            Server.swaps.append(b)
            Server.places = [None if p in b["drop"] else p for p in Server.places]
            if "broken" in open(b["load"]).read():
                return self.out(500, {"error": {"message": "failed to load lora adapter"}})
            if b["load"] not in Server.places:
                if None in Server.places:
                    Server.places[Server.places.index(None)] = b["load"]
                else:
                    Server.places.append(b["load"])
            return self.out(200, self.rows())
        if Server.steal:                        # another question had this set dropped after the client looked
            Server.places = [None if p == Server.steal else p for p in Server.places]
            Server.steal = None
        on = [r for r in b["lora"] if r["scale"]]
        Server.asked.append(on)
        if any(r["id"] >= len(Server.places) or Server.places[r["id"]] != r.get("path") for r in on):
            return self.out(400, {"error": {"message": "lora adapter not loaded"}})
        self.out(200, {"choices": [{"message": {"content": os.path.basename(on[0]["path"]) if on else "plain"}}]})


httpd = HTTPServer(("127.0.0.1", 0), Server)
threading.Thread(target=httpd.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d" % httpd.server_port
agent_router.LLAMA_URL = weight_index.LLAMA_URL = URL
lora_cache._free_mb = lambda: 2000
restarts = []
lora_trainer.restart_llama_server = lambda timeout=240: restarts.append(1) or {"ok": True, "restarted": True}

weight_index.ensure_index()
weight_index.ensure_router_index()
os.makedirs(os.path.join(W, "loras"), exist_ok=True)
names = ["router", "general", "about"] + ["t%d" % i for i in range(6)]
for n in names[2:]:
    weight_index.create_index(n, "about " + n)
file = lambda n: os.path.join(W, "loras", n + ".gguf")
data = weight_index._read()
for i, n in enumerate(names):
    with open(file(n), "w") as f:
        f.write("GGUF")
    for e in data["adapters"]:
        if e["id"] == n:
            e.update(path=file(n), last_used=1000 + i, hit_count={"general": 50, "about": 40}.get(n, 1))
weight_index._write(data)
os.environ["AGENT_LORA_SETS"] = "5"
say = lambda n: agent_router.llama_chat([{"role": "user", "content": "hi"}], lora=weight_index.lora_request_for(n)[0])
there = lambda: [os.path.basename(p)[:-5] for p in Server.places if p]

Server.places = [file(n) for n in names[:3]]
check("a set that is there is used as it is", say("general") == "general.gguf" and not Server.swaps)
check("one that isn't is loaded when it is needed", say("t0") == "t0.gguf" and say("t1") == "t1.gguf" and len(Server.swaps) == 2 and len(there()) == 5, Server.places)
say("t0")
check("the one unused for longest makes room", say("t2") == "t2.gguf" and there() == ["router", "general", "about", "t0", "t2"], there())
for n in names[3:]:
    say(n)
check("the router and the two he uses most stay", there()[:3] == ["router", "general", "about"] and len(there()) == 5, there())
check("without weights of its own: everything off", say("vision_scene") == "plain")
lora_cache._free_mb = lambda: 100
before = len(there())
say("t0")
check("little memory left: one more makes room", len(there()) == before - 1, there())
lora_cache._free_mb = lambda: 2000
Server.steal = file("t0")
check("dropped between looking and asking: loaded again, and the right weights answer", say("t0") == "t0.gguf" and Server.steal is None, Server.asked[-2:])
Server.steal = file("t0")
say("t0")
check("weights that made room never leave the question to others", all(r.get("path") for on in Server.asked for r in on))

r = lora_trainer.ensure_lora_loaded(file("t0"), weights_changed=True)
check("new weights are loaded without a restart", r["ok"] and not r["restarted"] and not restarts and Server.swaps[-1]["load"] == file("t0"), r)
with open(file("t5"), "w") as f:
    f.write("GGUF broken")
r = lora_trainer.ensure_lora_loaded(file("t5"), weights_changed=True)
check("a file that llama-server refuses causes no restart and says so", not r["ok"] and not restarts and "goes on" in r["detail"], r)
n = len(Server.swaps)
check("and he answers with the plain model, without trying each time", say("t5") == say("t5") == "plain" and len(Server.swaps) == n, Server.swaps[n:])

Server.can, Server.places = False, [file(n) for n in names[:3]]
check("without the command he goes on as before", say("general") == "general.gguf" and say("t1") == "plain")
r = lora_trainer.ensure_lora_loaded(file("t1"), weights_changed=True)
check("and new weights need the restart", r["restarted"] and len(restarts) == 1, r)
httpd.shutdown()
httpd.server_close()
lora_cache._NOT.clear()
check("no llama-server at all: no error", lora_cache.bring(file("t1")) is None and weight_index.lora_request_for("t1") == ([], False))

# what the launch script starts with
with open(os.path.join(HERE, "start_agent.sh"), encoding="utf-8") as f:
    sh = f.read()
sh = sh[sh.index("write_launch_script() {"):sh.index("STARTED_LLAMA=0")]


def starts_with(server):
    binary = os.path.join(W, "server")
    with open(binary, "w") as f:
        f.write('#!/bin/bash\n# %s\n[ "$1" = --help ] && exit 0\nprintf "%%s\\n" "$@"\n' % server)
    os.chmod(binary, 0o755)
    subprocess.check_call(["bash", "-c", "set -euo pipefail\nWEIGHTS_ROOT=%s INDEX=%s LLAMA_BIN=%s MODEL=none CTX_SIZE=4096 USE_VLM=0 LAUNCH_SCRIPT=%s/l.sh\n%s\nwrite_launch_script" % (W, weight_index.INDEX_FILE, binary, W, sh)])
    out = subprocess.run(["bash", W + "/l.sh"], stdout=subprocess.PIPE, check=True).stdout.decode().split("\n")
    return [os.path.basename(out[i + 1])[:-5] for i, a in enumerate(out) if a == "--lora"]


got = starts_with("dropping lora adapter")
check("with the command he starts with the router and the sets used last", got == ["router", "t5", "t4", "t3", "t2"], got)
got = starts_with("plain")
check("without it with all of them", sorted(got) == sorted(names), got)

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
