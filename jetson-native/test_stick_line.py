#!/usr/bin/env python3
"""The direct line from the stick on his page to his wheels, with a real server and made-up wheels."""
import base64
import json
import os
import socket
import struct
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = os.environ["AGENT_CONFIG_DIR"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_server
import robot_service

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


class Wheels(object):
    """Notes what reaches it."""
    def __init__(self):
        self.got, self.why = [], None

    def move(self, forward, turn, seconds, by=""):
        self.got.append(("move", forward, turn, by))
        return {"ok": False, "error": self.why} if self.why else {"ok": True}

    def arms(self, left, right, seconds):
        self.got.append(("arms", left, right))
        return {"ok": True}

    def halt(self, by_controls=False):
        self.got.append(("halt", by_controls))
        return {"ok": True}

    def note(self, text):
        self.got.append(("note", text))

    def stop_all(self, by_controls=False):
        self.got.append(("stop_all", by_controls))
        return {"ok": True}

    def estop(self):
        self.got.append(("estop",))
        return {"ok": True}


wheels = robot_service.SERVICE = Wheels()
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
PORT = server.server_address[1]


def line(origin="http://robot:8888", host="robot:8888", upgrade="websocket", path="/api/robot/stick"):
    s = socket.create_connection(("127.0.0.1", PORT), timeout=5)
    key = base64.b64encode(b"0123456789abcdef").decode()
    s.sendall(("GET %s HTTP/1.1\r\nHost: %s\r\n%sConnection: Upgrade\r\nUpgrade: %s\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: %s\r\n\r\n" % (
        path, host, "Origin: %s\r\n" % origin if origin else "", upgrade, key)).encode())
    head = b""
    while b"\r\n\r\n" not in head:
        head += s.recv(1)
    return s, head.decode()


def send(s, what, kind=1, masked=True):
    data = what if isinstance(what, bytes) else json.dumps(what).encode()
    mask = b"\x01\x02\x03\x04"
    size = bytes(bytearray([len(data) | 128 * masked])) if len(data) < 126 else bytes(bytearray([126 | 128 * masked])) + struct.pack(">H", len(data))
    s.sendall(bytes(bytearray([128 | kind])) + size + (mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)) if masked else data))


def answer(s):
    head = s.recv(2)
    return (head[0] & 15, s.recv(head[1] & 127)) if len(head) == 2 else None


def until(test, seconds=3.0):
    end = time.time() + seconds
    while time.time() < end and not test():
        time.sleep(0.01)
    return test()


s, head = line()
check("the line opens, with the key a browser expects", " 101 " in head and "Sec-WebSocket-Accept: BACScCJPNqyz+UBoqMH89VmURoA=" in head, head)
send(s, {"do": "move", "forward": 0.5, "turn": -0.2, "seconds": 0.5})
check("a push reaches the wheels", json.loads(answer(s)[1].decode())["ok"] and wheels.got[-1][:3] == ("move", 0.5, -0.2), wheels.got)
check("and the log will say how it came", wheels.got[-1][3] == "the page's direct line")
t = time.time()
for i in range(100):
    send(s, {"do": "move", "forward": 0.5, "turn": i / 100.0})
    answer(s)
check("a hundred of them take little time, in order", time.time() - t < 1.0 and [g[2] for g in wheels.got[-100:]] == [i / 100.0 for i in range(100)], time.time() - t)
send(s, {})
check("a sign of life moves nothing", json.loads(answer(s)[1].decode())["ok"] and len(wheels.got) == 101)
send(s, b"hello", 9)
check("a ping is answered", answer(s) == (10, b"hello"))
wheels.why = "E-stop is active."
send(s, {"do": "move", "forward": 1, "turn": 0})
check("the page hears why he can't", json.loads(answer(s)[1].decode()) == {"ok": False, "error": "E-stop is active."})
wheels.why = None
for odd in (b"nonsense", b"[1]", b"\xff\xfe", {"do": "disarm"}, {"do": "arm"}):
    n = len(wheels.got)
    send(s, odd)
    check("refused: %r" % (odd,), not json.loads(answer(s)[1].decode())["ok"] and len(wheels.got) == n)
s.close()
check("the line breaks while the stick is pushed: he stops", until(lambda: wheels.got[-1] == ("halt", True)), wheels.got[-1])

s, _ = line()
send(s, {"do": "arms", "left": "up"})
answer(s)
send(s, {"do": "halt"})
answer(s)
n = len(wheels.got)
s.close()
time.sleep(0.3)
check("nothing was held any more: a line that ends stops nothing", len(wheels.got) == n and wheels.got[-1] == ("halt", True), wheels.got[-2:])
s, _ = line()
send(s, {"do": "halt", "why": "swipe"})
answer(s)
check("the phone took the touch away: he stops, and the log says why", wheels.got[-2][0] == "note" and wheels.got[-1] == ("halt", True), wheels.got[-2:])
send(s, {"do": "halt", "all": True})
answer(s)
send(s, {"do": "estop"})
answer(s)
check("Stop and E-stop go over it", wheels.got[-2:] == [("stop_all", True), ("estop",)], wheels.got[-2:])
send(s, {"do": "move", "forward": 1}, masked=False)
check("what no browser sends ends the line", s.recv(10) == b"")

for name, how in (("another web page", {"origin": "http://evil.example"}), ("one that doesn't say who it is", {"origin": None})):
    s, head = line(**how)
    check("%s gets no line" % name, " 403 " in head, head)
s, head = line(upgrade="h2c")
check("a usual request gets an answer", " 400 " in head, head)


class Sim(object):
    """sim_mode.Sim, as far as the line needs it."""
    asked = []

    def ensure(self):
        return True

    def _ask(self, how, path, body=None, timeout=20):
        self.asked.append((how, path, json.loads(body)))
        return {"ok": True}


import sim_mode
sim_mode.SIM, n = Sim(), len(wheels.got)
s, head = line(path="/sim/api/robot/stick")
send(s, {"do": "move", "forward": 1, "turn": 0})
answer(s)
check("the simulator's stick goes to the simulator, never to the real wheels", Sim.asked == [("POST", "/api/robot/move", {"forward": 1, "turn": 0})] and len(wheels.got) == n, (head, Sim.asked))
s.close()
robot_service.SERVICE = None
s, head = line()
check("without a robot base, too", " 503 " in head, head)

print("%d passed, %d failed" % (good, bad))
sys.exit(bool(bad))
