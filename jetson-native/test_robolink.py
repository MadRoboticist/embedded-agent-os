#!/usr/bin/env python3
"""His connection to the tele-op app: the gate, passes, commands, the tunnel, telling the app, and a mission. The app and the Mega are
made up here, and the door (robolink_door.py) runs inside this program. test_robolink_door.py has it as it really runs."""
import hashlib
import hmac
import http.client
import http.server
import json
import os
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time

HOME = tempfile.mkdtemp()
os.environ["HOME"] = os.environ["AGENT_WEIGHTS_ROOT"] = HOME
import drive_to
import map_share
import robolink
import robolink_door
import robot_service

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail if not ok else "")


def wait(test, s=5):
    end = time.monotonic() + s
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.03)
    return False


class Threads(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True


class Mega(object):
    last = None

    def __init__(self, port="made up"):
        self.auto, self.estop, self.sent, self.ser, self.status_time, self.by = 0, 0, (0, 0), True, 0.0, None
        Mega.last = self

    def open(self):
        return True

    def close(self):
        pass

    def poll_status(self):
        self.status_time = time.monotonic()
        return {"fw": 12, "connected": 1, "xbox": 0, "autonomy": self.auto, "estop": self.estop, "source": "usb" if self.auto else "idle", "x": self.sent[0], "y": self.sent[1], "dial": 0}

    def send_drive(self, x, y, dial=0, l_arm=128, r_arm=128, estop=False, enable=False, clear=False, release=False, wake=False):
        self.auto = 0 if estop or release or not enable else 1
        self.estop = 1 if estop else 0 if clear else self.estop
        self.sent, self.dial, self.arms = ((x, y) if self.auto else (0, 0)), dial, (l_arm, r_arm)
        return True


class Page(http.server.BaseHTTPRequestHandler):
    """Stands in for his web page."""
    seen = []

    def log_message(self, *a):
        pass

    def _send(self, code, body, kind):
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj).encode(), "application/json")

    def do_GET(self):
        if self.path.startswith("/_robolink/"):
            return robolink.answer(self)
        Page.seen.append((self.path, dict(self.headers.items())))
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(b"his page")

    def do_POST(self):
        if self.path.startswith("/_robolink/"):
            return robolink.answer(self)
        body = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        Page.seen.append((self.path, body))
        if b"slow" in body:
            time.sleep(0.8)
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class App(http.server.BaseHTTPRequestHandler):
    """Stands in for the functions of the app."""
    robots, calls, taken, down, mission, loses, guests = {}, [], "taken", False, None, False, True

    def log_message(self, *a):
        pass

    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        name = self.path.rsplit("/", 1)[-1]
        App.calls.append((name, d))
        code, out = self.answer(name, d)
        if code is None:
            return
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(out).encode())

    def answer(self, name, d):
        if App.down:
            return 500, {"error": "down"}
        r, pw = d["robot_id"], d["password"]
        if d.get("action") == "register" and r not in App.robots and r != App.taken:
            App.robots[r] = pw
        if App.robots.get(r) != pw:
            return 401, {"error": "wrong password"}
        if name == "robotCommandStream":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'data: {"type": "connected"}\n\ndata: ' + json.dumps({"commands": [{"id": "e1", "command_type": "emergency_stop", "payload": "{}"}]}).encode() + b"\n\n")
            self.wfile.flush()
            time.sleep(1)
            return None, None
        if name == "robotMissions":
            return 200, App.mission(d)
        if d["action"] == "change":
            if d["new_id"] == App.taken:
                return 409, {"error": "There is a robot with this name already."}
            del App.robots[r]
            App.robots[d["new_id"]] = d["new_password"]
        return 200, {**({"guests": bool(d["guest_password"])} if "guest_password" in d and App.guests else {}), "claimed": False, "now": time.time() * 1000 + 5000, "mission": False, "door": bool(d.get("door")) and not App.loses}


def serve(handler):
    s = Threads(("127.0.0.1", 0), handler)
    t = threading.Thread(target=s.serve_forever)
    t.daemon = True
    t.start()
    return s.server_address[1]


def ask(url, method="GET", path="/", body=None, **head):
    con = http.client.HTTPConnection(url.split("//")[1], timeout=10)
    con.request(method, path, body, dict((k.replace("_", "-"), v) for k, v in head.items()))
    r = con.getresponse()
    data = r.read()
    try:
        data = json.loads(data.decode())
    except ValueError:
        pass
    return r.status, data, r


def a_pass(secret, ahead=60):
    until = str(int((time.time() + ahead) * 1000 + robolink.TUNNEL.skew))
    return until + "." + hmac.new(secret.encode(), ("pass|" + until).encode(), hashlib.sha256).hexdigest()


# A tunnel that is none: it says the address of the gate itself
fake = os.path.join(HOME, "tunnel.py")
with open(fake, "w") as f:
    f.write("#!%s\nimport sys, time, os\nopen(%r, 'a').write(str(os.getpid()) + '\\n')\nprint('INF |  ' + sys.argv[-1] + '  |', flush=True)\ntime.sleep(600)\n" % (sys.executable, HOME + "/pids"))
os.chmod(fake, os.stat(fake).st_mode | stat.S_IXUSR)
os.environ["ROBOLINK_TUNNEL"] = fake
robolink.SOON_S = 0.2

svc = robot_service.SERVICE = robot_service.RobotService(Mega, lambda: "made up").start()
d = drive_to.start(lambda: svc, lambda: None)
wait(lambda: svc.status()["fresh"])
app = "http://127.0.0.1:%d" % serve(App)
page_port = serve(Page)
door = robolink_door.Main(page_port)
threading.Thread(target=door.run, daemon=True).start()
robolink.Door.LOOK_S = 0.1
robolink.start(page_port, lambda cam, width: (b"\xff\xd8 " + str(width).encode() if width else b"") if cam == "front" else None)

check("off until it is set up", not robolink.LINK.ready() and robolink.TUNNEL.url is None and not App.calls)
check("needs all three", robolink.act({"app": app, "robot_id": "twisty", "password": ""}) and robolink.act({"app": app, "robot_id": "twisty", "password": "short"})
      and robolink.act({"app": "ftp://x", "robot_id": "twisty", "password": "correct horse"}) and robolink.act({"app": app, "robot_id": "../x", "password": "correct horse"}))
check("set up on his page", robolink.act({"app": app, "robot_id": "twisty", "password": "correct horse"}) is None)
check("he connects by himself, with his door", wait(lambda: any(c[1].get("door") for c in App.calls), 15) and App.robots == {"twisty": "correct horse"}, App.calls[-1:])
s = robolink.state()
check("the page says so, never the password", s["known"] and s["door"] and not s["claimed"] and "Open him there" in s["note"] and "horse" not in json.dumps(s), s)
n = len(App.calls)
time.sleep(1.5)
check("then he is quiet, because calls cost", len(App.calls) == n, App.calls[n:])
guest = lambda: [c[1].get("guest_password") for c in App.calls if c[1].get("action") == "register"][-1]
check("no guests until somebody wants them", guest() == "" and not s["has_guest_password"] and s["guests"] == "none", s)
check("a guest password is long enough, and not his own", robolink.act({"guest_password": "short"}) and robolink.act({"guest_password": "correct horse"}) and not robolink.state()["has_guest_password"])
check("it is set on his page, and he tells the app", robolink.act({"guest_password": "just looking"}) is None and wait(lambda: guest() == "just looking" and robolink.state()["guests"] == "in"), robolink.state())
check("the page never shows it, and only his own user can read it", "looking" not in json.dumps(robolink.state()) and os.stat(map_share._path()).st_mode & 0o77 == 0)
check("his own password can't become the same one", robolink.act({"app": app, "robot_id": "twisty", "password": "just looking"}) and map_share.settings()["password"] == "correct horse")
check("saving the rest leaves it", robolink.act({"app": app, "robot_id": "twisty", "password": ""}) is None and map_share.settings()["guest_password"] == "just looking")
App.guests = False
robolink.LINK.wake()
check("an app that is too old for guests: the page says so", wait(lambda: robolink.state()["guests"] == "old app"), robolink.state())
App.guests = True
check("and it can be taken away", robolink.act({"guest_password": ""}) is None and wait(lambda: guest() == "" and robolink.state()["guests"] == "none") and not robolink.state()["has_guest_password"], robolink.state())
time.sleep(0.5)
told = [c[1]["door"] for c in App.calls if c[1].get("door")][-1]
url, key = told["url"], a_pass(told["secret"])

# ---- the gate
code, page, _ = ask(url)
check("without a pass nobody sees his page", code == 401 and b"Robolink" in page and not Page.seen)
for name, p in (("none", ""), ("another secret", a_pass("0" * 64)), ("an old one", a_pass(told["secret"], -1)), ("one that lasts too long", a_pass(told["secret"], 9e6)), ("nonsense", "1.x"), ("too long a number", "9" * 30 + "." + "a" * 64)):
    check("no way in with %s" % name, ask(url, path="/_robolink/live", X_Robolink=p)[0] == 401 and ask(url, "POST", "/_robolink/do", b"{}", X_Robolink=p)[0] == 401)
check("the app's clock counts, not his", abs(robolink.TUNNEL.skew - 5000) < 500, robolink.TUNNEL.skew)
code, live, r = ask(url, path="/_robolink/live", X_Robolink=key)
check("with one the app sees him", code == 200 and live["robot_id"] == "twisty" and live["cameras"] == ["front"] and live["armed"] is False and r.getheader("Access-Control-Allow-Origin") == "*", live)
check("a picture", ask(url, path="/_robolink/frame?cam=front&w=320", X_Robolink=key)[1] == b"\xff\xd8 320" and ask(url, path="/_robolink/frame?cam=back", X_Robolink=key)[0] == 404)
check("only through the door, not at the port of his page", ask("http://127.0.0.1:%d" % page_port, path="/_robolink/live", X_Robolink=key)[0] == 404
      and ask("http://127.0.0.1:%d" % page_port, "POST", "/_robolink/do", b"{}", X_Door_Key="x")[0] == 404)
check("browsers may ask beforehand", ask(url, "OPTIONS", "/_robolink/do")[0] == 204 and ask(url, "OPTIONS", "/api/robot/move")[0] == 403)
path = ask(url, "POST", "/_robolink/ticket", b"{}", X_Robolink=key)[1]["path"]
code, _, r = ask(url, path=path)
cookie = r.getheader("Set-Cookie")
check("a ticket opens his page", code == 302 and r.getheader("Location") == "/" and "HttpOnly" in cookie and "Secure" in cookie and "SameSite=Lax" in cookie, cookie)
check("but only once", ask(url, path=path)[0] == 401)
visit = cookie.split(";")[0]
code, page, _ = ask(url, path="/?x=1", Cookie=visit)
check("his page comes through", code == 200 and page == b"his page" and Page.seen[-1][0] == "/?x=1" and "Cookie" not in Page.seen[-1][1], Page.seen[-1:])
host = url.split("//")[1]
check("and what is pressed there", ask(url, "POST", "/api/chat", b'{"a": 1}', Cookie=visit, Origin=url)[1] == {"a": 1})
n = len(Page.seen)
check("other sites can't use the visit", ask(url, "POST", "/api/robot/estop", b"{}", Cookie=visit, Origin="https://evil.example")[0] == 403 and ask(url, "POST", "/api/x", b"{}", Cookie=visit)[0] == 403 and len(Page.seen) == n)
check("nor drive with it", ask(url, "POST", "/_robolink/do", b'{"commands": []}', Cookie=visit)[0] == 401 and ask(url, path="/_robolink/frame", Cookie=visit)[0] == 200)

# ---- answers that take long
robolink_door.JOB_S = 0.3
J = "/_robolink/job?path=/api/chat"
check("a quick answer comes at once", ask(url, "POST", J, b'{"q": 1}', X_Robolink=key)[:2] == (200, {"q": 1}))
code, first, _ = ask(url, "POST", J, b'{"q": "slow"}', Cookie=visit, Origin=url)
check("a slow one is fetched later", code == 202 and wait(lambda: ask(url, path="/_robolink/job?id=" + first["job"], Cookie=visit)[:2] == (200, {"q": "slow"}), 3), (code, first))
check("one that nobody asked for", ask(url, path="/_robolink/job?id=x", X_Robolink=key)[0] == 404)
n = len(Page.seen)
check("the same gate for it", ask(url, "POST", J, b"{}")[0] == 401 and ask(url, "POST", J, b"{}", Cookie=visit, Origin="https://evil.example")[0] == 403 and ask(url, path="/_robolink/job?id=" + first["job"])[0] == 401 and len(Page.seen) == n)
check("no terminal from the internet, however it is written", all(ask(url, "POST", p, b"{}", Cookie=visit, Origin=url)[0] == 403 for p in ("/api/terminal", "/api/terminal?x=1", "/api/%74erminal", "/sim/api/terminal"))
      and ask(url, "POST", "/_robolink/job?path=/api/terminal", b"{}", X_Robolink=key)[0] == 403)
check("only for his page, and never to move him", all(ask(url, "POST", "/_robolink/job?path=" + p, b"{}", X_Robolink=key)[0] == 400 for p in ("/api/robot/move", "http://x/", "/api/../x", "//x", "")) and len(Page.seen) == n)

# ---- the app doesn't keep his address
robolink.SURE_S = 0.1
App.loses, robolink.DOOR_WAIT_S = True, 0
robolink.LINK.wake()
check("he notices that the app lost his address, says so, and listens through the app", wait(lambda: robolink.LINK.lost and robolink.LINK.relay, 8) and "did not keep" in robolink.state()["note"], robolink.state())
App.loses = False
robolink.LINK.wake()
check("until the app has it", wait(lambda: not robolink.LINK.lost and not robolink.LINK.relay, 8) and "did not" not in robolink.state()["note"], robolink.state())
robolink.DOOR_WAIT_S, robolink.SURE_S = 45.0, 30.0
wait(lambda: any(c[1].get("ack") == ["e1"] for c in App.calls), 5)
svc.clear_estop()

# ---- commands
seq = [0]


def do(kind, session="s", at=None, **payload):
    seq[0] += 1
    body = {"commands": [{"command_type": kind, "payload": dict(payload, session=session, seq=payload.get("seq", seq[0]))}]}
    if at is not None:
        body["at"] = at
    return ask(url, "POST", "/_robolink/do", json.dumps(body).encode(), X_Robolink=key)[1]


mega = Mega.last
go = dict(forward=100, turn=0, max_speed=50)
check("he doesn't move before somebody takes control", not do("drive", **go)["ok"] and mega.sent == (0, 0))
check("taking control", do("take_control")["ok"] and svc.status()["armed"])
check("driving", do("drive", **go)["ok"] and wait(lambda: mega.sent == (100, 0), 1) and mega.dial == 7, (mega.sent, mega.dial))
check("nothing more comes: he stops by himself", wait(lambda: mega.sent == (0, 0), 0.9))
do("drive", seq=1000, **go)
do("drive", seq=1001, forward=0, turn=0, max_speed=50)
check("letting go stops him at once", wait(lambda: mega.sent == (0, 0), 0.3))
do("drive", seq=999, **go)
time.sleep(0.15)
check("a movement that comes after the stop is not carried out", mega.sent == (0, 0))
seq[0] = 1001
now = ask(url, path="/_robolink/live", X_Robolink=key)[1]["now"]
check("nor one that was long under way", "slow" in (do("drive", at=now - 1500, **go)["error"] or "") and mega.sent == (0, 0) and do("drive", at=now, **go)["ok"])
do("drive", forward=0)
check("nonsense", not do("drive", forward="x")["ok"] and not do("fly")["ok"] and not do("left_arm", action="elbow_up")["ok"] and ask(url, "POST", "/_robolink/do", b"[]", X_Robolink=key)[0] == 400)
do("left_arm", action="shoulder_up")
up = wait(lambda: mega.arms[0] < 128, 0.5) and mega.arms[1] == 128
do("right_arm", action="shoulder_up")
check("arms, the same way as on his page", up and wait(lambda: mega.arms[1] != 128, 0.5) and wait(lambda: mega.arms == (128, 128), 1.2), mega.arms)
svc.run_plan([{"forward": 0.3, "turn": 0.0, "left": None, "right": None, "seconds": 5.0, "dial": None, "say": "x"}])
wait(svc.agent_moving, 1)
do("drive", forward=0)
check("a stop of somebody who didn't drive ends nothing", svc.agent_moving())
do("drive", **go)
check("driving takes over from the agent, which then waits", svc.paused() and do("resume")["ok"] and not svc.paused())
check("emergency stop, however late", do("emergency_stop", at=now - 99999)["ok"] and wait(lambda: mega.estop == 1, 1) and not do("drive", **go)["ok"])
check("only the button for it ends it", do("clear_stop")["ok"] and wait(lambda: mega.estop == 0, 1))
check("the wheels stay with nobody after it", not do("drive", **go)["ok"])

# ---- name and password
old = told["secret"]
check("a name that is taken: he keeps his", robolink.act({"app": app, "robot_id": "taken", "password": ""}) is None and wait(lambda: "already" in robolink.state()["note"]) and robolink.state()["robot_id"] == "twisty", robolink.state())
check("a new name and password", robolink.act({"app": app, "robot_id": "Twisty 2", "password": "another horse"}) is None and wait(lambda: App.robots == {"Twisty 2": "another horse"}), App.robots)
check("end what was open", wait(lambda: ask(url, path="/_robolink/live", X_Robolink=key)[0] == 401) and ask(url, Cookie=visit)[0] == 401)

# ---- a mission
key = a_pass(robolink.TUNNEL.secret)
said, spot, going = [], {"id": "t1", "x": 1.0, "y": 2.0, "label": "Door"}, [True]


def mission(q):
    said.append(q.get("task"))
    if q.get("task") and q["task"]["state"] in ("done", "left"):
        going[0] = False
    return {"on": going[0], "name": "Look", "task": spot if going[0] else None, "others": [{"robot_id": "rover", "x": 0.0, "y": 5.0}], "why": ""}


App.mission = staticmethod(mission)
robolink.frames = lambda: ("a" * 32, (10.0, 0.0, 0.0), (-10.0, 0.0, 0.0))
robolink.MISSION._ready = lambda: d.state != "going"
driven = []


def plan(x, y):
    driven.append((round(x, 2), round(y, 2)))
    d.state = "ready"
    return {"ok": True}


def go_on():
    d.state, d.outcome, d._token = "going", "", "tok"
    return {"ok": True}


d.plan, d.go = plan, go_on
ask(url, "POST", "/_robolink/mission", b"{}", X_Robolink=key)
check("he sets off to his spot, on his own map", wait(lambda: d.state == "going") and driven == [(-9.0, 2.0)] and svc.status()["armed"], (driven, said))
check("and sees the other robot there as something in his way", wait(lambda: drive_to.OTHERS[0]() == [("rover", -10.0, 5.0)]), drive_to.OTHERS[0]())
d.stop("Done: he is at Door.")
robolink.MISSION.wake()
check("he says that he is there", wait(lambda: said[-1] and said[-1]["state"] == "done" and said[-1]["id"] == "t1") and robolink.MISSION.task is None, said)
going[0] = True
robolink.MISSION.wake()
wait(lambda: d.state == "going")
d.stop("Stopped.")
robolink.MISSION.wake()
check("somebody stops him: he leaves the mission", wait(lambda: said[-1] and said[-1]["state"] == "left") and d.state == "", said[-2:])
svc.disarm()
mega.poll_status, real = (lambda: dict(real(), xbox=1, autonomy=0)), mega.poll_status
time.sleep(0.2)
going[0], before = True, len(driven)
robolink.MISSION.wake()
check("not while an Xbox controller is connected and he has no control", wait(lambda: said[-1] and said[-1]["state"] == "left") and len(driven) == before, said[-1])
mega.poll_status = real
time.sleep(0.2)
going[0] = True
robolink.MISSION.wake()
wait(lambda: d.state == "going")
robolink.QUIET_S, App.down = 0.5, True
robolink.MISSION._heard -= 1
robolink.MISSION.wake()
check("without the app he stops", wait(lambda: d.state == "") and "lost the app" in d.note, d.note)
App.down = False
going[0] = False

# ---- in another network
n, was = len(App.calls), robolink.TUNNEL.url
door.tunnel._tries = 6
robolink.moved()
check("in another network: he looks at his tunnel, keeps it if it still works, and tells the app at once", wait(lambda: len(App.calls) > n and not door.tunnel._soon.is_set(), 4) and robolink.TUNNEL.url == was and door.tunnel._tries == 0, App.calls[n:])

# ---- the door starts again: the tunnel stays, as Cloudflare gives out only so many addresses
pids = lambda: open(HOME + "/pids").read().split()
had, old, port = pids(), door.tunnel, door.tunnel.port
old.stop(stay=True)
wait(lambda: not old._thread.is_alive(), 5)
check("the tunnel goes on without it", robolink_door._is_tunnel(int(had[-1]), port))
new = door.tunnel = robolink_door.Tunnel(port, door.gate.name, robolink_door.wanted, lambda: None).start()
check("the next one takes it over, with the same address", wait(lambda: new.url == was, 8) and pids() == had, (new.url, new.note, pids(), had))
new.moved()
wait(lambda: not new._soon.is_set(), 4)
hub, robolink_door.HUB = robolink_door.HUB, ("127.0.0.1", 1)
new._through, asked = lambda url: asked.append(1), []
for i in range(6):
    n = len(asked)
    new.moved()
    wait(lambda: len(asked) > n, 4)
check("no internet for a while: he keeps the tunnel", new.url == was and pids() == had, new.note)
robolink_door.HUB = ("127.0.0.1", port)
for i in range(5):
    n = len(asked)
    new.moved()
    wait(lambda: len(asked) > n, 4)
check("it leads nowhere: the app is told, but he waits for it", wait(lambda: new.url is None, 3) and pids() == had and "broken" in new.note, new.note)
del new._through
new.moved()
check("and it comes back", wait(lambda: new.url == was, 5) and pids() == had)
robolink_door.HUB = hub

# ---- a new address that nobody knows yet
listed, real = [], robolink_door._addresses
robolink_door._addresses = lambda host: listed
check("not known yet: he doesn't ask the router for it", not new._through("https://made-up.invalid") and "isn't known" in new._how, new._how)


class Names(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({"Status": 0, "Answer": [{"type": 5, "data": "x."}, {"type": 1, "data": "104.16.1.1"}] if "known" in self.path else []}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


robolink_door._addresses, names, robolink_door.NAMES = real, robolink_door.NAMES, "http://127.0.0.1:%d/dns-query" % serve(Names)
check("the list of names", real("known.example") == ["104.16.1.1"] and real("new.example") == [])
robolink_door.NAMES = "http://127.0.0.1:9/dns-query"
check("no list: None, then the usual way", real("known.example") is None)
robolink_door.NAMES = names
check("try again, from his page", robolink.act({"again": True}) is None and new._tries == 0)

# ---- no door: through the app
for c in App.calls:
    c[1].pop("ack", None)
robolink.DOOR_WAIT_S = 0
os.environ["ROBOLINK_TUNNEL"] = "/bin/false"
n = len(App.calls)
os.kill(int(open(HOME + "/pids").read().split()[-1]), 15)
check("the tunnel breaks: the app hears it", wait(lambda: any(c[1].get("door", 1) is None for c in App.calls[n:]), 8) and wait(lambda: robolink.state()["door_note"], 3), robolink.state())
check("then the emergency stop comes through the app, and is confirmed", wait(lambda: mega.estop == 1, 30) and wait(lambda: any(c[1].get("ack") == ["e1"] for c in App.calls)), App.calls[-3:])

# ---- Cloudflare refuses
no = os.path.join(HOME, "no.py")
with open(no, "w") as f:
    f.write("#!%s\nopen(%r, 'a').write('x')\nprint('ERR quick tunnel provisioning failed with status 429')\n" % (sys.executable, HOME + "/asked"))
os.chmod(no, 0o755)
os.environ["ROBOLINK_TUNNEL"] = no
robolink.TUNNEL.poke()
asked = lambda: os.path.exists(HOME + "/asked") and len(open(HOME + "/asked").read())
check("refused: he says so and when he tries again", wait(lambda: "429" in robolink.TUNNEL.note and "again at" in robolink.TUNNEL.why, 8), robolink.TUNNEL.note)
n = asked()
t = robolink_door.Tunnel(port, "x", lambda: True, lambda: None).start()
time.sleep(1.5)
check("started again meanwhile: he doesn't ask at once", asked() == n and "again at" in t.note, (n, asked(), t.note))
t.poke()
check("but does when a person wants him to", wait(lambda: asked() > n, 5))
t.stop()
robolink.stop()
check("he signs off when he stops", App.calls[-1][1].get("action") == "offline", App.calls[-1])
svc.stop()
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
