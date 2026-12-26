#!/usr/bin/env python3
"""Taking back a chat message while it is being answered. A stand-in for llama-server that is slow."""
import json
import os
import select
import shutil
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

TMP = tempfile.mkdtemp()
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_TEST_NO_EXIT="1", AGENT_SPEECH="0")
os.environ.pop("ROBOT_PORT", None)
PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


asked, cut, delay = [], [], [3.0]


class Llama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(404)
        self.end_headers()

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        asked.append(body)
        end = time.time() + delay[0]
        while time.time() < end:
            if select.select([self.connection], [], [], 0.02)[0] and not self.connection.recv(1, socket.MSG_PEEK):
                cut.append(1)
                return
        out = json.dumps({"choices": [{"message": {"content": "A chair."}}]}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)


llama = Server(("127.0.0.1", 0), Llama)
threading.Thread(target=llama.serve_forever, daemon=True).start()
import agent_router
agent_router.LLAMA_URL = "http://127.0.0.1:%d" % llama.server_port
import agent_server
import chat_turns
import conversation_store
import speech
web = Server(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=web.serve_forever, daemon=True).start()


def post(path, **data):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (web.server_port, path), data=json.dumps(data).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read().decode())


def wait(cond, secs=3):
    end = time.time() + secs
    while time.time() < end and not cond():
        time.sleep(0.01)
    return bool(cond())


def ask(text, **kw):
    out = {}
    n = len(asked)
    t = threading.Thread(target=lambda: out.update(post("/api/chat", message=text, **kw)))
    t.start()
    wait(lambda: len(asked) > n)
    return t, out


saved = lambda: [m["content"] for m in conversation_store.get()["messages"]]

for t, want in (("cancel", ""), ("Never mind.", ""), ("Twisty, forget it", ""), ("No, I meant turn left", "turn left"),
                ("i said raise your right arm", "raise your right arm"), ("actually, what time is it", "what time is it"),
                ("cancel that, I meant go back", "go back"), ("turn left", None), ("what do you see", None),
                ("no", None), ("cancel the training", None), ("stop", None)):
    check("take back: %r" % t, chat_turns.correction(t) == want, chat_turns.correction(t))

t, out = ask("tell me about yourself", turn="abc")
w = chat_turns.waiting()
check("it is listed while he thinks", [x["id"] for x in w] == ["abc"] and not w[0]["spoken"], w)
t0 = time.time()
check("cancel works", post("/api/chat/cancel", id="abc")["ok"])
t.join(5)
check("the answer ends at once", time.time() - t0 < 1 and out.get("canceled") and not out.get("reply"), out)
check("the model is cut off", wait(lambda: len(cut) == 1))
check("nothing is saved or waiting", saved() == [] and chat_turns.waiting() == [], saved())
n = len(asked)
time.sleep(0.4)
check("it is not asked again", len(asked) == n)
check("too late is said", not post("/api/chat/cancel", id="abc")["ok"])

t, out = ask("tell me about yourself")
delay[0] = 0.1
res = post("/api/chat", message="no, I meant tell me about chairs")
t.join(5)
check("a correction replaces it", out.get("canceled") and res.get("reply") and saved()[0] == "tell me about chairs" and len(saved()) == 2, (out, res, saved()))
check("a normal answer has its time", "seconds" in res, res)

delay[0] = 3.0
t, out = ask("tell me about yourself")
res = post("/api/chat", message="cancel")
t.join(5)
check("typing cancel cancels", res.get("canceled") and out.get("canceled") and len(saved()) == 2)

# ---- a drive request that the model is still working out must leave no plan behind
import robot_service


class Svc(object):
    planning = False
    paused = lambda self: False
    why_blocked = lambda self: None


old, robot_service.SERVICE = robot_service.SERVICE, Svc()
t, out = ask("scoot ahead a touch")
check("planning counts as thinking", len(chat_turns.waiting()) == 1, chat_turns.waiting())
chat_turns.cancel()
t.join(5)
check("a canceled drive request leaves no plan", out.get("canceled") and agent_server.ROBOT_PENDING[0] is None
      and not robot_service.SERVICE.planning, (out, agent_server.ROBOT_PENDING))
robot_service.SERVICE = old

# ---- by voice
sent = []
lis = speech.Listener(lambda text, heard: sent.append(text))
lis.auto = True
t, out = ask("tell me about yourself", heard="tell me about yourself")
check("spoken ones are marked", chat_turns.waiting()[0]["spoken"])
lis.final("nice weather never mind")
check("only with the wake word", len(chat_turns.waiting()) == 1)
lis.final("twisty never mind")
t.join(5)
check("Twisty, never mind", out.get("canceled") and lis.status()["result"] == "canceled" and lis._out.empty() and lis._now.empty(), lis.status())
t, out = ask("turn on the light", heard="x")
lis.final("twisty no i meant turn left")
t.join(5)
check("Twisty, no, I meant ...", out.get("canceled") and lis._now.get_nowait()[0] == "turn left")
lis.final("twisty what do you see")
lis.final("twisty cancel that")
check("also when it was not sent yet", lis._out.empty())
lis.final("twisty never mind")
check("with nothing to cancel it is a normal sentence", lis._out.get_nowait()[0] == "never mind")
check("a sentence taken back can teach a fix", lis.review({"what": "fix", "heard": "turn lift", "text": "turn left"})["ok"] and lis.fixes == {"turn lift": "turn left"})

print("RESULT %d passed, %d failed" % (PASS, FAIL))
shutil.rmtree(TMP, ignore_errors=True)
sys.stdout.flush()
os._exit(1 if FAIL else 0)
