#!/usr/bin/env python3
"""robolink_door.py as it really runs, beside an agent that restarts, crashes, is updated and is stopped: who is connected stays connected,
and Cloudflare is not asked for another address. The app, the tunnel and the agent's page are made up here."""
import hashlib
import hmac
import http.client
import http.server
import json
import os
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
T = tempfile.mkdtemp(prefix="door-")
CODE, DATA = T + "/code", T + "/data"
os.makedirs(DATA + "/update"), os.makedirs(T + "/.config/agent")
shutil.copytree(HERE, CODE, ignore=shutil.ignore_patterns("__pycache__", "*.html"))
good = bad = 0

AGENT = '''import http.server, os, signal, socketserver, sys, threading
sys.path.insert(0, %r)
import robolink
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def _send(self, code, body, kind):
        self.send_response(code); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
    def _json(self, o, code=200): self._send(code, robolink.json.dumps(o).encode(), "application/json")
    def do_GET(self):
        if self.path.startswith("/_robolink/"): robolink.answer(self)
        else: self._json({"ok": True, "state": "idle", "page": sys.argv[1]})
    def do_POST(self): self.do_GET()
class S(socketserver.ThreadingMixIn, http.server.HTTPServer): daemon_threads = allow_reuse_address = True
def end(*a):
    robolink.stop(); os._exit(0)
signal.signal(signal.SIGTERM, lambda *a: threading.Thread(target=end).start())
port = int(os.environ["AGENT_PORT"])
s = S(("127.0.0.1", port), H)
robolink.start(port, lambda cam, width: b"jpeg" if cam == "front" else None)
s.serve_forever()
''' % CODE


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail if not ok else "")


def wait(test, s=15):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.05)
    return False


class App(http.server.BaseHTTPRequestHandler):
    calls = []

    def log_message(self, *a):
        pass

    def do_POST(self):
        App.calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode()))
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps({"claimed": True, "now": time.time() * 1000, "door": bool(App.calls[-1].get("door"))}).encode())


class Threads(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


app = Threads(("127.0.0.1", 0), App)
threading.Thread(target=app.serve_forever, daemon=True).start()
free = Threads(("127.0.0.1", 0), App)
PORT = free.server_address[1]
free.server_close()
with open(T + "/tunnel.py", "w") as f:
    f.write("#!%s\nimport sys, time, os\nopen(%r, 'a').write(str(os.getpid()) + '\\n')\nprint('INF |  ' + sys.argv[-1] + '  |', flush=True)\ntime.sleep(600)\n" % (sys.executable, T + "/pids"))
os.chmod(T + "/tunnel.py", 0o755)
with open(T + "/agent.py", "w") as f:
    f.write(AGENT)
with open(T + "/.config/agent/map_share.json", "w") as f:
    json.dump({"app": "http://127.0.0.1:%d" % app.server_address[1], "robot_id": "twisty", "password": "correct horse"}, f)
ENV = dict(os.environ, HOME=T, AGENT_WEIGHTS_ROOT=DATA, AGENT_PORT=str(PORT), ROBOLINK_TUNNEL=T + "/tunnel.py", AGENT_UNIT=T + "/none/twisty-agent.service", PYTHONUNBUFFERED="1",
           PYTHONPATH=os.path.join(os.path.dirname(HERE), "external", "overlay", "opt", "agent", "hardware"))
ENV.pop("AGENT_CONFIG_DIR", None)
pids = lambda: open(T + "/pids").read().split()
door_pid = lambda: int(subprocess.run(["pgrep", "-f", CODE + "/robolink_door.py"], stdout=subprocess.PIPE).stdout.split()[0])
REQUEST = DATA + "/update/request.json"


def runs(pid):
    try:
        with open("/proc/%s/stat" % pid) as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def agent(name):
    return subprocess.Popen([sys.executable, T + "/agent.py", name], env=ENV, stdout=open(T + "/out", "a"), stderr=subprocess.STDOUT)


def ask(method="GET", path="/", body=None, **head):
    con = http.client.HTTPConnection(url.split("//")[1], timeout=10)
    try:
        con.request(method, path, body, dict((k.replace("_", "-"), v) for k, v in head.items()))
        r = con.getresponse()
        data = r.read()
    except (OSError, http.client.HTTPException) as e:
        return 0, str(e), None
    finally:
        con.close()
    try:
        data = json.loads(data.decode())
    except ValueError:
        pass
    return r.status, data, r


def shown():
    got = ask(Cookie=visit)[1]
    return got.get("page") if isinstance(got, dict) else got


STOP = json.dumps({"commands": [{"command_type": "emergency_stop", "payload": {}}]}).encode()
a = None
try:
    a = agent("one")
    check("the agent starts his door, and the app hears of it", wait(lambda: a.poll() is not None or any(c.get("door") for c in App.calls), 30) and a.poll() is None, open(T + "/out").read()[-800:])
    door = [c["door"] for c in App.calls if c.get("door")][-1]
    url, until = door["url"], str(int((time.time() + 600) * 1000))
    key = until + "." + hmac.new(door["secret"].encode(), ("pass|" + until).encode(), hashlib.sha256).hexdigest()
    visit = ask(path=ask("POST", "/_robolink/ticket", b"{}", X_Robolink=key)[1]["path"])[2].getheader("Set-Cookie").split(";")[0]
    check("somebody is on his page", shown() == "one" and ask(path="/_robolink/live", X_Robolink=key)[1].get("robot_id") == "twisty")
    check("the secret is for his own user only", os.stat(DATA + "/tools/door.json").st_mode & 0o77 == 0)
    first, had = door_pid(), pids()
    with open("/proc/%d/status" % first) as f:
        print("     it takes %s MB" % (int([l for l in f if l.startswith("VmRSS")][0].split()[1]) // 1024))

    # ---- an update
    n = len(App.calls)
    open(REQUEST, "w").close()
    a.terminate()
    a.wait(20)
    check("the agent stops for an update: the door stays, and the app keeps the address", door_pid() == first and runs(had[-1]) and not any(c.get("action") == "offline" for c in App.calls[n:]), App.calls[n:])
    code, page, _ = ask(Cookie=visit)
    check("reloading the page: still signed in, and it says that nothing here stops him", code == 200 and b"not running" in page and b"stop him now" in page, (code, page))
    code, said, _ = ask(path="/api/update", Cookie=visit)
    check("an open page goes on waiting", code == 503 and said["state"] == "updating" and "comes back" in said["step"], said)
    code, said, _ = ask("POST", "/api/robot/estop", b"{}", Cookie=visit, Origin=url)
    check("an E-stop on his page gets no answer that could be taken for one", code == 503 and isinstance(said, bytes), (code, said))
    code, said, _ = ask("POST", "/_robolink/do", STOP, X_Robolink=key)
    check("nor in the app: it is told so", code == 503 and said["error"].startswith("E-STOP NOT CONFIRMED") and not said.get("ok"), said)
    check("still nobody else gets in", ask()[0] == 401 and ask(path="/_robolink/live", X_Robolink="1.x")[0] == 401)
    up = subprocess.Popen([sys.executable, "-c", "import sys, time; sys.path.insert(0, %r); import update; p = update.Progress(); p.serve(%d); p.say('Getting it'); time.sleep(60)" % (CODE, PORT)], env=ENV, stdout=subprocess.DEVNULL)
    check("the progress of the update is seen", wait(lambda: ask(path="/api/update", Cookie=visit)[1].get("step") == "Getting it"))
    check("he still counts as away", isinstance(ask(path="/api/robot/status", Cookie=visit)[1], bytes) and ask(path="/_robolink/live", X_Robolink=key)[1].get("down"))
    up.kill()
    up.wait()
    up = subprocess.Popen([sys.executable, CODE + "/not_yet.py"], env=dict(ENV, AGENT_SPEECH="0"), stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    say = lambda: ask("POST", "/api/chat", b'{"message": "who are you"}', Cookie=visit, Origin=url)
    check("while he starts, a question in the chat is answered through the door too", wait(lambda: say()[0] == 200, 20) and say()[1]["no_answer"] is True, say())
    code, page, _ = ask(Cookie=visit)
    check("but nothing else is taken for the agent", code == 200 and b"stop him now" in page and ask(path="/api/update", Cookie=visit)[1].get("state") == "updating" and
          isinstance(ask("POST", "/api/robot/estop", b"{}", Cookie=visit, Origin=url)[1], bytes) and ask(path="/_robolink/live", X_Robolink=key)[1].get("down"), (code, page))
    up.terminate()
    up.wait()
    os.remove(REQUEST)
    n = len(App.calls)
    a = agent("two")
    check("the new version is there, without signing in again", wait(lambda: shown() == "two", 30), shown())
    check("the same address, pass and tunnel", wait(lambda: any(c.get("door") == door for c in App.calls[n:])) and pids() == had and ask(path="/_robolink/live", X_Robolink=key)[0] == 200, App.calls[n:])
    check("one door only", len(subprocess.run(["pgrep", "-f", CODE + "/robolink_door.py"], stdout=subprocess.PIPE).stdout.split()) == 1)

    # ---- an update that changes the door itself, after a crash
    a.kill()
    a.wait()
    check("a crash: the door stays", wait(lambda: b"not running" in shown(), 5) and pids() == had)
    with open(CODE + "/robolink_door.py", "a") as f:
        f.write("\n# newer\n")
    a, n = agent("three"), len(App.calls)
    check("a new version of the door is taken into use", wait(lambda: "new version" in open(DATA + "/tools/door.log").read(), 30))
    check("and who was there is still there", wait(lambda: shown() == "three") and ask(path="/_robolink/live", X_Robolink=key)[0] == 200 and pids() == had and door_pid() == first, (shown(), pids()))
    time.sleep(3)
    check("the app didn't lose the address meanwhile", not any("door" in c and c["door"] != door for c in App.calls[n:]), App.calls[n:])

    # ---- the door breaks off
    os.kill(first, signal.SIGKILL)
    check("the door breaks off: the agent starts it again, with the same tunnel and visitors", wait(lambda: shown() == "three", 30) and door_pid() != first and pids() == had, pids())

    # ---- a version without it
    os.rename(CODE + "/robolink_door.py", T + "/away.py")
    a.kill()
    a.wait()
    check("he is taken to a version without a door: it goes, and leaves the tunnel to that one", wait(lambda: ask()[0] == 0) and runs(had[-1]) and json.load(open(DATA + "/tools/tunnel.json"))["url"] == url)
    os.rename(T + "/away.py", CODE + "/robolink_door.py")

    # ---- Exit
    a = agent("four")
    check("and back: the tunnel of that version is taken over", wait(lambda: any(c.get("door") and c["door"]["url"] == url and c["door"]["secret"] != door["secret"] for c in App.calls), 30) and pids() == had, pids())
    check("whoever was signed in before is not any more", ask(Cookie=visit)[0] == 401)
    a.terminate()
    a.wait(20)
    check("Exit closes the way in, and the app hears it", wait(lambda: not runs(had[-1]) and ask()[0] == 0 and not os.path.exists(DATA + "/tools/door.json")) and App.calls[-1].get("action") == "offline", App.calls[-1])
finally:
    if a is not None and a.poll() is None:
        a.kill()
    subprocess.call(["pkill", "-f", T + "/"])
    print(open(T + "/out").read()[-1500:] if bad else "", end="")
    shutil.rmtree(T, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
