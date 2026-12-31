#!/usr/bin/env python3
"""Questions that come before he can answer them: not_yet.py, and what speech.py, voice.py and agent_server.py do with it. No robot, no sound needed."""
import io
import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp()
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_TEST_NO_EXIT="1", AGENT_SPEECH="1")
for k in ("ROBOT_PORT", "AGENT_MIC", "AGENT_SPEAKER", "AGENT_EARLY_PID"):
    os.environ.pop(k, None)
sys.path.insert(0, HERE)
import numpy as np

PASS = FAIL = 0


def check(name, ok, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def wait(cond, secs=5):
    end = time.time() + secs
    while time.time() < end and not cond():
        time.sleep(0.01)
    return bool(cond())


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


health, content, asked, broken = [200], ["A chair."], [], [False]


class Llama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _out(self, code, body):
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._out(health[0], b"{}")

    def do_POST(self):
        asked.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode()))
        if health[0] != 200:
            self._out(health[0], b"Loading model")
        else:
            self._out(200, json.dumps({"choices": [{"message": {"content": content[0]}}]}).encode())


llama = Server(("127.0.0.1", 0), Llama)
threading.Thread(target=llama.serve_forever, daemon=True).start()
LLAMA = os.environ["LLAMA_URL"] = "http://127.0.0.1:%d" % llama.server_port
import agent_router
agent_router.LLAMA_URL = LLAMA
import agent_server
import conversation_store
import lora_trainer
import not_yet
import speech
import voice
import weight_index
not_yet.FILE = os.path.join(TMP, "early.json")
web = Server(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=web.serve_forever, daemon=True).start()


def post(path, port=None, **data):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port or web.server_port, path), data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read().decode())


messages = lambda: conversation_store.get()["messages"]
saved = lambda: [m["content"] for m in messages()]
said = []
real_say, voice.say = voice.say, lambda text, **how: said.append((text, how)) or True

# ---- the sentences
wake = "twisty"
check("twelve sentences, none of which works as a stop, or is cut", len(set(not_yet.lines())) == 12 and all(" ".join(voice.spoken(s, wake)) == s and "stop" not in s for s in not_yet.lines()))
got = [not_yet.answer("model") for _ in range(30)]
check("another one each time", all(a != b for a, b in zip(got, got[1:])) and set(got) == set(not_yet.lines()[:3]))
check("only one there is a recording of", not_yet.answer("hearing", lambda s: "Not yet" in s).startswith("Not yet") and not_yet.answer("hearing", lambda s: False) is None)

# ---- the model loads again while he runs
check("llama-server is there", weight_index.llama_state(LLAMA) == "")
s = socket.socket()
s.bind(("127.0.0.1", 0))
free = s.getsockname()[1]
s.close()
check("or off", weight_index.llama_state("http://127.0.0.1:%d" % free) == "off")
health[0] = 503
check("or loading", weight_index.llama_state(LLAMA) == "loading")
res = post("/api/chat", message="please describe a banana", heard="twisty please describe a banana")
check("he says what is loading, at once", res["reply"] in not_yet.lines()[:3] and not asked, res)
check("the question and that are in the chat", saved() == ["please describe a banana", res["reply"]] and messages()[0]["heard"] and messages()[1]["no_answer"] is True, messages())
check("he says it aloud", said and said[-1][0] == res["reply"] and not said[-1][1]["typed"], said)
check("not for training, and the model never sees it", messages()[0]["no_training"] and conversation_store.history_for_model() == [] and not agent_server.HISTORY)
check("what needs no model works", "overlay" in post("/api/chat", message="/clear")["reply"].lower())
health[0], lora_trainer.RELOADING[0] = 200, True
check("also just before it stops, to load what he learned", post("/api/chat", message="please describe a pear")["reply"] in not_yet.lines()[:3])
lora_trainer.RELOADING[0] = False
n = len(saved())
check("then he answers again", post("/api/chat", message="please describe a banana")["reply"] == "A chair." and len(saved()) == n + 2)

# ---- no answer
content[0] = ""
n = len(saved())
res = post("/api/chat", message="please describe an apple")
check("an empty answer doesn't lose the question", res["reply"] == not_yet.NOTHING and saved()[n:] == ["please describe an apple", not_yet.NOTHING] and said[-1][0] == not_yet.NOTHING, res)
content[0] = "A chair."
real = agent_server.local_agent.handle_local_chat


def fails(*a, **k):
    raise ValueError("broken")


agent_server.local_agent.handle_local_chat = fails
res = post("/api/chat", message="please describe a cherry")
check("nor does a mistake in the program", res["reply"] == not_yet.FAILED and saved()[-2:] == ["please describe a cherry", not_yet.FAILED], res)
agent_server.local_agent.handle_local_chat = real
agent_router.LLAMA_URL = "http://127.0.0.1:%d" % free
res = post("/api/chat", message="please describe a grape")
check("a model that doesn't run is not called loading", res["reply"] == not_yet.NOT_RUNNING and saved()[-2] == "please describe a grape", res)
agent_router.LLAMA_URL = LLAMA

# ---- what didn't reach him
n, m, k = len(saved()), len(asked), len(said)
check("a message that got lost is put into the chat later", post("/api/chat", message="drive forward", missed=True, ago=60)["ok"] and saved()[n:] == ["drive forward", not_yet.AWAY])
check("and nothing is done about it", len(asked) == m and len(said) == k)
post("/api/chat", message="drive forward", missed=True, ago=60)
check("not twice", len(saved()) == n + 2)
turn = agent_server.chat_turns.begin("slow one", tid="t1")
post("/api/chat", message="slow one", missed=True, turn="t1", ago=5)
agent_server.chat_turns.end(turn)
check("not while he is at it", len(saved()) == n + 2)

# ---- ears without words
rng = np.random.RandomState(1)
quiet = lambda s: (rng.randn(int(16000 * s)) * 30).astype("<i2").tobytes()
loud = lambda s: (rng.randn(int(16000 * s)) * 2500).astype("<i2").tobytes()


class Mic(object):
    def __init__(self, sound):
        self.stdout, self.stderr = io.BytesIO(sound), io.BytesIO(b"")

    def terminate(self):
        pass

    kill = terminate

    def wait(self, timeout=None):
        pass


def ears(sound, told=lambda: "Not yet.", speaking=lambda: False):
    speech.open_mic = lambda device: Mic(sound)
    e = not_yet.Ears("x", told, speaking)
    e._thread.join(10)
    return e.stop()


real_mic = speech.open_mic
got = ears(quiet(2) + loud(1.5) + quiet(2))
check("somebody talks: he says it is too early, and keeps the sound", len(got) == 1 and got[0][1] == "Not yet." and 1.5 < len(got[0][0]) / 32000.0 < 3.5, [(len(g[0]), g[1]) for g in got])
check("not at a short bang, and not in a quiet room", ears(quiet(2) + loud(0.2) + quiet(2)) == [] and ears(quiet(6)) == [])
got = ears(quiet(2) + (loud(1.5) + quiet(2)) * 5)
check("seldom, when it goes on", [g[1] for g in got] == [None] * not_yet.MOST, [g[1] for g in got])
check("never at himself", ears(quiet(2) + loud(1.5) + quiet(2), speaking=lambda: True) == [])
speech.open_mic = real_mic
two = [(b"\1\2", "Not yet.", 5.0), (b"\3\4", None, 6.0)]
not_yet.leave(two)
check("the agent gets it from the program before it, once, and nobody else can read it", os.stat(not_yet.FILE).st_mode & 0o777 == 0o600 and not_yet.fetch() == two and not_yet.fetch() == [])

# ---- his hearing loads
go, sounds = threading.Event(), []


class Slow(object):
    def __init__(self, wake, extra=()):
        go.wait(10)

    def write_down(self, sound):
        return sound.decode()

    def reset(self):
        pass


class Early(object):
    def stop(self):
        return [(b"twisty drive forward", not_yet.lines()[4], 1002.0), (b"pass me the salt", None, 1003.0), (b"the", None, 1004.0)]


speech.mics, speech.SCAN_S = lambda root="": [("plughw:3,0", "Speakerphone")], 0.05
speech.MODEL, speech.Recognizer = TMP, Slow
not_yet.leave([(b"twisty who are you", not_yet.lines()[0], 1001.0)])
speech.Listener._listen = lambda self, device, r: (setattr(self, "state", "listening"), self._quit.wait(0.05))
missed, sent = [], []
lis = speech.Listener(lambda *a, **k: sent.append(a))
lis.early, lis.missed = lambda device: Early(), lambda *a: missed.append(a)
lis._missed_sound = not_yet.fetch
check("before he has looked for a microphone he is not ready", lis.loading())
lis.start()
check("nor while his hearing loads", wait(lambda: lis.state == "loading") and lis.loading())


class Greeter(object):
    set, _quit, asked = {"on": True}, threading.Event(), []
    _wake = lambda self: "twisty"


voice.VOICE, voice.say = Greeter(), lambda text, **how: Greeter.asked.append(text) or True
voice.greet(5.0, lis.loading)
time.sleep(1.0)
check("so he doesn't say \"at your service\" yet", Greeter.asked == [])
go.set()
check("but as soon as he hears", wait(lambda: len(Greeter.asked) == 1) and not lis.loading())
voice.VOICE, voice.say = None, lambda text, **how: said.append((text, how)) or True
check("what was said to him meanwhile goes into the chat, the rest doesn't", wait(lambda: len(missed) == 2) and not time.sleep(0.2) and
      missed == [("who are you", "twisty who are you", not_yet.lines()[0]), ("drive forward", "twisty drive forward", not_yet.lines()[4])], missed)
check("and is not carried out", sent == [])
rows = [(r["time"], r["result"], r["heard"], r.get("said"), r.get("reply")) for r in reversed(lis.record.rows())]
check("the voice log has all of it, with when it was said, what he said to it and that he did not act", rows == [
    (1001.0, "early", "twisty who are you", "who are you", not_yet.lines()[0]), (1002.0, "early", "twisty drive forward", "drive forward", not_yet.lines()[4]),
    (1003.0, "ignored", "pass me the salt", None, None)] and "before he was ready" in lis.record.text(), rows)
lis.stop()
n = len(saved())
speech.post_chat(web.server_port, *missed[1][:2], missed=missed[1][2])
check("with what he said to it", saved()[n:] == ["drive forward", not_yet.lines()[4]] and messages()[-2]["heard"] == "twisty drive forward")


# ---- the recordings
class Maker(object):
    made, said = 0, []

    def __init__(self, which, pace):
        self.which = which, pace
        Maker.made += 1

    def begin(self, s):
        Maker.said.append(s)
        return s

    def wait(self, path):
        return 1000, b"\x00\x40" * 100

    alive = lambda self: True
    close = lambda self: None


class Player(object):
    all = []

    def __init__(self, device, rate, channels=1):
        self.returncode, self.rate = None, rate

    def communicate(self, data, timeout):
        Player.all.append(data)
        self.returncode = 0
        return None, b""

    kill = wait = lambda self: None


voice.open_up, voice.QUIET_S = lambda device: None, 0.2
new = lambda: voice.Voice(lambda: "twisty", Maker, Player, lambda: ("plughw:3,0", "Speakerphone"), lambda which: True, all_=lambda: [])
v = new()
v.keep = not_yet.lines()
v.start()
wait(lambda: v.speaker)
time.sleep(1.2)
check("he doesn't load his voice to record", Maker.made == 0)
v.say("Good day.")
check("he records them once it is loaded and he has nothing to say", wait(lambda: all(v.kept(s) for s in v.keep), 20) and len(Player.all) == 1, (Maker.said, len(Player.all)))
v.stop()
v, Maker.made = new(), 0
v.start()
wait(lambda: v.speaker)
n = len(Player.all)
check("the next time he says them without loading his voice", v.say(not_yet.lines()[1]) and wait(lambda: len(Player.all) == n + 1) and not time.sleep(0.2) and Maker.made == 0 and v.note == "")
check("\"Something went wrong\" comes in one piece, without a pause to make the rest", v.say(not_yet.FAILED) and wait(lambda: len(Player.all) == n + 2) and not time.sleep(0.2) and
      len(Player.all) == n + 2 and Maker.made == 0 and v.words == not_yet.FAILED.lower(), (len(Player.all) - n, Maker.made, v.words))
v.say(not_yet.lines()[1])
wait(lambda: len(Player.all) == n + 3)
check("with his words known, so that he doesn't listen to himself", "still loading" in v.words)
v.keep = not_yet.lines()
v.configure({"manner": "calm"})
check("another manner needs new ones", not v.kept(not_yet.lines()[1]))
v.say("Good day.")
check("and the old ones go", wait(lambda: all(v.kept(s) for s in v.keep), 20) and wait(lambda: len(os.listdir(os.path.join(voice.DIR, "recorded"))) == len(v.keep)), os.listdir(os.path.join(voice.DIR, "recorded")))
v.stop()

# ---- the program before the agent
health[0] = 503
early = subprocess.Popen([sys.executable, os.path.join(HERE, "not_yet.py")], env=dict(os.environ, AGENT_PORT=str(free), LLAMA_URL=LLAMA))
base = "http://127.0.0.1:%d" % free


def get(path):
    try:
        with urllib.request.urlopen(base + path, timeout=5) as r:
            return r.getcode(), r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()
    except (OSError, IOError):
        return 0, b""


check("it answers on his port", wait(lambda: get("/")[0] == 200, 20) and b"starting" in get("/")[1])
check("run.sh, update.py and an open page don't take it for the agent", get("/api/update")[0] == 503 and not get("/api/status")[1].startswith(b"{"))
n = len(saved())
res = post("/api/chat", free, message="who are you")
check("a question in the chat gets an answer and stays", res["reply"] in not_yet.lines()[:3] and saved()[n:] == ["who are you", res["reply"]] and res["conversation_version"] == conversation_store.get()["version"], res)
health[0] = 200
check("then his software is what loads", post("/api/chat", free, message="who are you")["reply"] in not_yet.lines()[6:])
os.environ["AGENT_EARLY_PID"] = str(early.pid)
t = time.time()
not_yet.hand_over()
s = socket.socket()
s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
try:
    s.bind(("127.0.0.1", free))
    s.listen(1)
    ok = True
except OSError:
    ok = False
check("it makes room for the agent", ok and time.time() - t < 5 and wait(lambda: early.poll() is not None), time.time() - t)
other = subprocess.Popen(["sleep", "30"])
os.environ["AGENT_EARLY_PID"] = str(other.pid)
not_yet.hand_over()
check("and no other program is touched", other.poll() is None)
other.kill()

# ---- start_agent.sh
with open(os.path.join(HERE, "start_agent.sh")) as f:
    start = f.read()
check("it starts before the language model does", 0 < start.index('not_yet.py" &') < start.index("Starting llama-server...") < start.index('agent_server.py" &'))
print("%d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
