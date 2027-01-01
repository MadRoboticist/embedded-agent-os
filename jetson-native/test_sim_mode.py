#!/usr/bin/env python3
"""The simulator (sim_mode.py, virtual.py): his own software on a made-up robot, beside the real one. Takes about a minute."""
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

ROOT = tempfile.mkdtemp()
os.environ.update(AGENT_WEIGHTS_ROOT=ROOT, AGENT_CONFIG_DIR=os.path.join(ROOT, "config"), HOME=ROOT)
for name, what in (("lidar.json", {"on": True}), ("simulator.json", {})):
    with open(os.path.join(ROOT, name), "w") as f:
        json.dump(what, f)
import agent_server
import cv2
import numpy as np
import sim_mode
import weight_index

ok = bad = 0


def check(what, good, more=""):
    global ok, bad
    ok, bad = ok + bool(good), bad + (not good)
    print("%s  %s %s" % ("ok  " if good else "FAIL", what, more if not good else ""))


weight_index.ensure_index()
SERVER = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
PORT = SERVER.server_address[1]
threading.Thread(target=SERVER.serve_forever, daemon=True).start()


def ask(path, body=None, raw=False):
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=30) as f:
            got, code = f.read(), f.status
    except urllib.error.HTTPError as e:
        got, code = e.read(), e.code
    return got if raw else dict(json.loads(got.decode()), _code=code)


def until(true, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if true():
            return True
        time.sleep(0.2)
    return False


# the real robot, as far as it matters here: it notes what reaches it
REAL = []


class Real(object):
    def __getattr__(self, name):
        REAL.append(name)
        return lambda *a, **k: {"ok": True}


agent_server.robot_service.SERVICE = Real()
check("before he is up, nothing goes anywhere", ask("/sim/api/robot/arm", {})["_code"] == 503 and not REAL)
sim = sim_mode.start(PORT, lambda: [{"id": "map-one-1", "name": "Garage"}],
                     lambda i: ([{"id": 1, "name": "couch", "x": 2.0, "y": 3.0, "z": 0.0, "w": 1.8, "l": 0.8, "h": 0.8, "turn": 0.0, "color": [0.4, 0.4, 0.6]}], (0.0, 0.0, 0.0)))
page = ask("/sim/", raw=True).decode()
check("while it starts the page says so", "Starting the simulator" in page)
r = ask("/sim/api/robot/arm", {})
check("and a command is refused, not given to the real one", r["_code"] == 503 and not REAL, r)
check("it starts", until(sim.ready, 40), sim.error)
page = ask("/sim/", raw=True).decode()
check("it is his page", 'data-sim="1"' in page and "topBar" in page)
check("with every address in it below /sim", "'/api/" not in page and '"/api/' not in page and '"/video_feed' not in page)
check("the real page is as it was", b"data-sim=\"1\"" not in ask("/", raw=True))


def laser():
    return ask("/sim/api/awareness").get("laser") or {}


check("the laser scanner works", until(lambda: laser().get("follows"), 15), laser())
check("the motion sensor works", until(lambda: ask("/sim/api/awareness")["gyro"]["live"], 15), ask("/sim/api/awareness")["gyro"])
pics = [cv2.imdecode(np.frombuffer(ask("/sim/api/sensors/picture?id=" + i, raw=True), np.uint8), 1) for i in ("front", "back")]
check("the cameras show different things", np.abs(pics[0].astype(int) - pics[1]).mean() > 15, np.abs(pics[0].astype(int) - pics[1]).mean())
check("he can take control", ask("/sim/api/robot/arm", {})["ok"])
ask("/sim/api/robot/dial", {"dial": 4})
r = ask("/sim/api/chat", {"message": "turn right for 10 seconds at 60%, then turn right for 5 seconds at 60%"})
check("he does what the chat says", "Turn right" in r.get("reply", ""), r)
check("he turns", until(lambda: ask("/sim/api/robot/status").get("moving"), 5))
until(lambda: not ask("/sim/api/robot/status").get("moving"), 25)
time.sleep(1)
until(lambda: not ask("/sim/api/robot/status").get("moving"), 20)
time.sleep(2)
g, t = ask("/sim/api/awareness"), ask("/sim/api/world")["truth"]
check("he knows where he is", t["off"] < 0.1 and t["turned_off"] < 4, t)
check("the motion sensor is compared with the laser scanner and its error of 1.2 % found", g["gyro"]["lessons"] and abs(g["gyro"]["scale"] - 1 / 1.012) < 0.006, g["gyro"])

# two people, one with each robot
ask("/sim/api/chat", {"message": "turn left for 10 seconds at 30%"})
until(lambda: ask("/sim/api/robot/status").get("moving"), 5)
REAL[:] = []
ask("/api/robot/estop", {})
check("the real E-stop goes to the real robot", REAL, REAL)
check("and leaves the simulated one alone", ask("/sim/api/robot/status").get("moving"))
REAL[:] = []
ask("/sim/api/robot/estop", {})
s = ask("/sim/api/robot/status")
check("the simulator's E-stop stops the simulated one", until(lambda: not ask("/sim/api/robot/status").get("moving"), 3), s)
check("and none of it reaches the real one", not REAL, REAL)
for path in ("feedback", "fix", "learn", "robot/controller", "robot/record"):
    check("refused: " + path, ask("/sim/api/" + path, {})["ok"] is False and not REAL)
check("nothing is written to his real maps", not os.path.exists(os.path.join(ROOT, "awareness.json")), os.listdir(ROOT))
check("training is the TX1's: same on both", ask("/sim/api/status").get("sim") and "conversation_version" in ask("/sim/api/status"))

r = urllib.request.Request("http://127.0.0.1:%d/sim/api/map/raw?name=x.zip" % PORT, b"no map" * 200000, {"Content-Type": "application/octet-stream", "X-Map": "1"})
with urllib.request.urlopen(r, timeout=30) as f:
    r = json.loads(f.read().decode())
check("a map from a file goes to the simulator", r.get("ok"), r)
check("and he says what is wrong with it", until(lambda: ((ask("/sim/api/awareness").get("stitch") or {}).get("coming") or {}).get("error"), 15), ask("/sim/api/awareness").get("stitch"))
pid = sim._proc.pid
check("another world", ask("/sim/api/world", {"to": "map-one-1"})["ok"] and until(sim.ready, 40), sim.error)
check("is one of his maps", ask("/sim/api/world")["room"] is None and ask("/sim/api/world")["world"] == "map-one-1")
check("the one before has ended", not os.path.exists("/proc/%d" % pid))
check("an unknown world is refused", ask("/sim/api/world", {"to": "../../etc"})["ok"] is False)
sim._proc.kill()
sim._proc.wait()
r = ask("/sim/api/robot/arm", {})
check("when it dies a command fails and doesn't reach the real one", r["_code"] == 503 and not REAL, r)
check("and it says why", until(lambda: "stopped" in sim.error, 5), sim.error)

# its starter dies: so does it
ask("/sim/", raw=True)
until(sim.ready, 40)
pid = sim._proc.pid
sim_mode.IDLE_S = 0.5
check("unused, it ends", until(lambda: not os.path.exists("/proc/%d" % pid), 10))
code = "import os, subprocess, sys; p = subprocess.Popen([sys.executable, 'virtual.py'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL); print(p.pid, flush=True); __import__('time').sleep(6)"
folder = tempfile.mkdtemp()
p = subprocess.run([sys.executable, "-c", code], env=dict(os.environ, AGENT_WEIGHTS_ROOT=folder, AGENT_PORT="18977", AGENT_SIM_FROM=str(PORT)), stdout=subprocess.PIPE)
child = int(p.stdout.split()[0])


def gone():
    try:
        with open("/proc/%d/stat" % child) as f:
            return f.read().rsplit(")", 1)[1].split()[0] == "Z"
    except (OSError, IOError):
        return True


check("without its starter it ends", until(gone, 8))
sim_mode.stop()
print("%d ok, %d failed" % (ok, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
