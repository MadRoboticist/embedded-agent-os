#!/usr/bin/env python3
"""robot_service.py against a fake Mega, plus chat command parsing and the HTTP API. No hardware."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="robot-test-")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ.pop("ROBOT_MAX_SPEED", None)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import robot_service

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


class FakeMega(object):
    """Stands in for RobotBase and follows the Mega's grant and E-stop rules."""

    def __init__(self, port="fake"):
        self.ser = object()
        self.status_time = 0.0
        self.st = {"fw": 4, "connected": 1, "xbox": 0, "autonomy": 0, "estop": 0, "estop_by": "", "source": "idle"}
        self.sent = []
        self.arms = (128, 128)
        self.enable = self.clear = False
        self.silent = False
        self.in_use = False

    def open(self):
        return True

    def close(self):
        self.ser = None

    def poll_status(self):
        if not self.silent:
            self.status_time = time.monotonic()
        return dict(self.st)

    def send_drive(self, x, y, dial=0, l_arm=128, r_arm=128, estop=False, enable=False, clear=False,
                   release=False):
        self.sent.append((x, y))
        self.arms = (l_arm, r_arm)
        if estop:
            self.st.update(estop=1, estop_by="usb", autonomy=0)
        elif clear and not self.clear and self.st["estop_by"] == "usb":
            self.st.update(estop=0, estop_by="")
        elif release:
            self.st["autonomy"] = 0
        elif enable and not self.enable and not self.st["estop"] and not self.in_use:
            self.st["autonomy"] = 1
        elif self.enable and not enable:
            self.st["autonomy"] = 0
        self.enable, self.clear = enable, clear
        return True


def wait(test, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


mega = FakeMega()
svc = robot_service.RobotService(base_factory=lambda port: mega, find_port=lambda: "fake").start()
check("connects", wait(lambda: svc.status()["fresh"]))
n = len(mega.sent)
time.sleep(0.4)
check("streams heartbeats well inside the 400 ms watchdog", len(mega.sent) - n >= 5, len(mega.sent) - n)
check("move refused until armed", not svc.move(1, 0, 1)["ok"])

armed = svc.arm()
check("arm", armed["ok"] and svc.status()["armed"], armed)
check("a second page cannot take the arm", not svc.arm()["ok"])
check("move accepted", svc.move(1, -0.5, 0.3)["ok"])
check("full speed is 100", wait(lambda: (100, -50) in mega.sent), mega.sent[-3:])
check("motion ends by itself", wait(lambda: mega.sent[-1] == (0, 0), 1.0) and not svc.status()["moving"])
check("long moves are capped", svc.move(1, 0, 99)["seconds"] == robot_service.MAX_MOVE_S)
check("halt stops now", svc.halt()["ok"] and wait(lambda: mega.sent[-1] == (0, 0), 0.3))
for bad in ((2, 0, 1), (float("nan"), 0, 1), (1, 0, 0), ("x", 0, 1), (None, 0, 1), (1, 0, float("nan"))):
    check("move rejects %r" % (bad,), not svc.move(*bad)["ok"])
check("arm motors follow the stick directions", svc.arms(1, 1, 0.3)["ok"] and wait(lambda: mega.arms == (255, 1), 0.2), mega.arms)
check("arm motors stop by themselves", wait(lambda: mega.arms == (128, 128), 1.0))
svc.arms(left=-1, seconds=2)
svc.arms(right=-0.5, seconds=2)
svc.move(1, 0, 2)
check("both arms and the wheels move together", wait(lambda: mega.arms == (1, 192) and mega.sent[-1] == (100, 0)), mega.arms)
svc.arms(left=0, seconds=0.5)
check("one arm stops alone", wait(lambda: mega.arms == (128, 192) and mega.sent[-1] == (100, 0)), mega.arms)
svc.halt()
check("halt stops the arms too", wait(lambda: mega.arms == (128, 128) and mega.sent[-1] == (0, 0), 0.3))
for bad in ((None, None, 1), (2, 0, 1), ("x", 0, 1), (float("nan"), 0, 1), (1, 0, 0)):
    check("arms rejects %r" % (bad,), not svc.arms(*bad)["ok"])
mega.st["connected"] = 0
time.sleep(0.15)
check("arms work without the wheelbase, driving does not", svc.arms(left=1, seconds=0.2)["ok"] and not svc.move(1, 0, 1)["ok"])
mega.st["connected"] = 1
time.sleep(0.15)
check("wrong heartbeat token rejected", not svc.heartbeat("nope")["ok"] and not svc.heartbeat(None)["ok"])
check("right heartbeat token accepted", svc.heartbeat(armed["token"])["ok"])

svc.move(1, 0, 3)
svc.arms(1, 1, 3)
check("E-stop is confirmed", svc.estop()["ok"] and mega.arms == (128, 128) and mega.st["estop"] == 1 and mega.sent[-1] == (0, 0))
check("E-stop disarms", not svc.status()["armed"] and not svc.arm()["ok"] and not svc.move(1, 0, 1)["ok"])
check("clear works for our own E-stop", svc.clear_estop()["ok"] and mega.st["estop"] == 0)
check("clear does not re-arm", not svc.status()["armed"])
mega.st.update(estop=1, estop_by="xbox")
time.sleep(0.15)
check("Guide E-stop cannot be cleared here", not svc.clear_estop()["ok"] and mega.st["estop"] == 1)
mega.st.update(estop=0, estop_by="")
time.sleep(0.15)

svc.arm()
svc.move(1, 0, 3)
time.sleep(0.15)
mega.st["autonomy"] = 0
check("Mega taking control back ends motion and arm",
      wait(lambda: not svc.status()["armed"] and mega.sent[-1] == (0, 0)))
old, robot_service.OPERATOR_TIMEOUT_S = robot_service.OPERATOR_TIMEOUT_S, 0.4
svc.arm()
svc.move(1, 0, 3)
check("no page heartbeat ends motion and arm",
      wait(lambda: not svc.status()["armed"] and mega.sent[-1] == (0, 0)))
robot_service.OPERATOR_TIMEOUT_S = old

mega.st["xbox"] = 1
time.sleep(0.15)
mega.in_use = True
res = svc.arm()
check("arm fails while the Xbox is in use", not res["ok"] and "using the Xbox" in res["error"], res)
mega.in_use = False
time.sleep(0.2)
check("a failed arm is not retried", not svc.status()["armed"] and not mega.st["autonomy"])
check("arm works with an Xbox connected", svc.arm()["ok"])
mega.st["xbox"] = 0
time.sleep(0.15)
check("losing the Xbox keeps the arm", svc.status()["armed"] and svc.move(1, 0, 0.1)["ok"])
svc.disarm()
check("release", wait(lambda: not mega.st["autonomy"]))
time.sleep(0.4)
mega.st["xbox"] = 1
time.sleep(0.15)
mega.st["autonomy"] = 1
time.sleep(0.15)
check("Share grant allows motion without arming", svc.move(1, 0, 0.2)["ok"])
check("Share grant is shown", "Share" in svc.status()["note"], svc.status()["note"])
check("arm refused while the agent has control", not svc.arm()["ok"])
mega.st["xbox"] = 0
time.sleep(0.15)
check("Share grant outlives the Xbox", svc.move(1, 0, 0.2)["ok"])
svc.disarm()
check("release ends a Share grant", wait(lambda: not mega.st["autonomy"]))
time.sleep(0.4)
check("dial is set and limited", svc.set_dial(99)["dial"] == 14 and svc.set_dial(3)["dial"] == 3
      and not svc.set_dial(None)["ok"])
mega.st.update(xbox=0, autonomy=0, fw=3)
time.sleep(0.15)
check("old firmware refused", "firmware" in svc.arm()["error"])
mega.st["fw"] = 4
mega.silent = True
check("silent Mega is reported", wait(lambda: not svc.status()["fresh"]))
check("E-stop is not claimed without confirmation", "NOT CONFIRMED" in svc.estop().get("error", ""))
mega.silent = False
check("pending E-stop lands when the Mega returns", wait(lambda: not svc.status()["estop_pending"]))
svc.clear_estop()

# ---- chat phrases
P = robot_service.parse_command
for t in ("stop", "Stop!", "please stop", "stop moving", "robot, stop now", "halt", "whoa"):
    check("halt: %s" % t, (P(t) or {}).get("cmd") == "halt", P(t))
for t in ("e-stop", "estop", "Emergency stop!"):
    check("estop: %s" % t, (P(t) or {}).get("cmd") == "estop", P(t))
for t, f, r, s in (("drive forward", 1, 0, 1), ("move forward for 2 seconds", 1, 0, 2), ("back up", -1, 0, 1),
                   ("go back", -1, 0, 1), ("reverse for 1.5s", -1, 0, 1.5), ("turn left", 0, -1, 1),
                   ("Please turn right for a second.", 0, 1, 1)):
    c = P(t) or {}
    check("move: %s" % t, (c.get("forward"), c.get("turn"), c.get("seconds")) == (f, r, s), c)
for t in ("drive forward if the path is clear", "don't stop", "stop training", "how do I drive forward",
          "what is an e-stop?", "turn left and then stop", "go to the kitchen", "", None):
    check("not a command: %s" % t, P(t) is None, P(t))

# ---- HTTP
import agent_server

server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d" % server.server_address[1]


def post(path, body, ctype="application/json"):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


check("API reports disabled without a service", post("/api/robot/arm", {})[0] == 503)
robot_service.SERVICE = svc
code, res = post("/api/robot/arm", {})
check("HTTP arm", code == 200 and res["ok"], res)
check("HTTP dial", post("/api/robot/dial", {"dial": 5})[1].get("dial") == 5)
check("HTTP heartbeat", post("/api/robot/heartbeat", {"token": res.get("token")})[1]["ok"])
check("cross-site style request refused", post("/api/robot/move", {"forward": 1}, "text/plain")[0] == 415)
check("HTTP arms", post("/api/robot/arms", {"left": 0.5, "seconds": 0.1})[1]["ok"])
check("HTTP move", post("/api/robot/move", {"forward": 1, "seconds": 0.2})[1]["ok"])
t0 = time.time()
code, res = post("/api/chat", {"message": "stop"})
check("chat stop bypasses the model", res.get("route_method") == "direct command" and res["reply"] == "Stopped."
      and time.time() - t0 < 1.0, res)
check("chat drive", post("/api/chat", {"message": "drive forward"})[1]["reply"] == "Driving forward for 1 s.")
check("chat E-stop", post("/api/chat", {"message": "e-stop"})[1]["reply"] == "E-stop is active.")
check("E-stop accepts any content type", post("/api/robot/estop", {}, "text/plain")[1]["ok"])
check("unknown action", post("/api/robot/nope", {})[0] == 404)
server.shutdown()

svc.stop()
check("shutdown sends stop and closes the port", mega.sent[-1] == (0, 0) and mega.ser is None)
print("RESULT {0} passed, {1} failed".format(PASS, FAIL))
sys.exit(1 if FAIL else 0)
