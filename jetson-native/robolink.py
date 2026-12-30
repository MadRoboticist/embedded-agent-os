#!/usr/bin/env python3
"""His connection to the tele-op app (robolink-control), so that people reach him from anywhere.

It begins when he starts, as soon as the address of the app, his name and his password are set on his page (Settings, Robolink).
A new name adds him to the app; the first person who opens him there with the password owns him.

Two ways lead to him:
  - The door. cloudflared keeps a tunnel open from here to an address of its own, and gate() answers there. Browsers get in only
    with a pass that the app signs with a secret which he makes at every start. Video, driving, his position and this whole page
    go straight through it, which is fast and costs the app nothing.
  - The app itself, only while there is no door: its command stream brings commands, but there is no video.
The app hears from him when something changes, and every BEAT_S. Base44 counts calls, so not more often.

Someone at the app is in the same position as someone at the web page: they have to take control, the joystick and the Xbox go
first, and he moves only while a button there is held, for HOLD_S after the last sign of it.

Missions: the app shares the spots of a mission out to the robots that are on its map. He takes one at a time, drives there with
drive_to.py, and says how it went. If somebody stops him or takes over he leaves the mission until a person lets him go on.
Python 3.6. Test: test_robolink.py
"""
import hashlib
import hmac
import http.client
import http.server
import json
import math
import os
import platform
import re
import secrets
import signal
import socket
import socketserver
import subprocess
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import awareness
import drive_to
import map_share
import maps
import robot_base
import rest
import robot_service
import stitch
import weight_index
import wifi

BEAT_S = 600.0
ALONE_S = 60.0               # without a door nobody can see for themselves whether he is there, so he says it more often
SOON_S = 5.0                # changes that come together are told together
HOLD_S = 0.6                # he goes on for so long after the last sign that a button is held
OLD_MS = 1000               # a movement that was under way for longer doesn't count
BESIDE_M = 0.4              # near enough to a spot of a mission, when he can't get closer
JOB_S = 20.0                # an answer that takes longer is fetched in parts: Cloudflare gives up on a request after 100 s
SURE_S = 30.0               # so long after news the app is asked once more whether it has them
QUIET_S = 15.0              # without the app for so long he stops a drive of a mission
PASS_MS = 2 * 3600000
VISIT_S = 12 * 3600
TICKET_S = 180              # long enough to carry the link to another browser by hand
DOOR_WAIT_S = 45.0          # no door after this: commands come through the app
MIN_PASSWORD = 8
VERSION = "2026.12.2"
SHA256 = "4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947"
PROGRAM = "https://github.com/cloudflare/cloudflared/releases/download/%s/cloudflared-linux-arm64" % VERSION
MAX_BODY = 64 * 1024 * 1024
Problem = map_share.Problem


def call(function, timeout=15, who=None, **data):
    """Ask a function of the app. Raises Problem."""
    s = who or map_share.settings()
    app = map_share.settings()["app"]
    body = json.dumps(dict(data, robot_id=s["robot_id"], password=s["password"])).encode("utf-8")
    req = urllib.request.Request(app + "/functions/" + function, body, {"Content-Type": "application/json"})
    try:
        with map_share._OPEN.open(req, timeout=timeout) as r:
            got = json.loads(r.read(1000000).decode("utf-8"))
        if not isinstance(got, dict):
            raise ValueError("no object")
        return got
    except urllib.error.HTTPError as e:
        try:
            got = json.loads(e.read(100000).decode("utf-8"))
            why = got.get("error") if isinstance(got, dict) else None
        except (ValueError, OSError):
            why = None
        if e.code == 404 and not why:
            why = "The app doesn't answer at that address. Is it right, and is the app's newest version published?"
        raise Problem(str(why or "The app answered with error %d." % e.code)[:200], e.code)
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise Problem("The app can't be reached: %s" % str(e)[:120])


# ----------------------------------------------------------------- where he is, as all robots on that map say it

def frames():
    """(id of the map, where his origin is in the app's frame, the app's origin in his) or None if that map isn't in the app."""
    w = awareness.MAP
    if w is None or w.stitch is None:
        return None
    i = w.m["map"]
    there, mine = maps.app_frame(i) if maps.good_id(i) else None, w.stitch.poses()
    if not there or not mine:
        return None
    out, back = maps.between(there, mine), maps.between(mine, there)
    return (i, out, back) if out and back else None


def place():
    """{"map_id", "map_name", "pose"}: the pose only when he is sure of it."""
    w = awareness.MAP
    if w is None or w.stitch is None:
        return {"map_id": "", "map_name": "", "pose": None}
    i, f = w.m["map"], frames()
    sure = f and f[0] == i and w.trusted() and w.m["pose"]["err"] < 1.0
    p = stitch.add(f[1], w._pose()) if sure else None
    return {"map_id": "" if w.m["lost"] and w.stitch.views else i, "map_name": maps.info(i).get("name") or "",
            "pose": dict(zip("xyh", [round(float(v), 3) for v in p])) if p else None}


# ----------------------------------------------------------------- what somebody at the app commands

class Hands(object):
    """Carries out commands, from the door and from the app's stream alike."""
    def __init__(self):
        self._lock, self._last, self._held = threading.Lock(), {}, set()

    def do(self, commands, at=None):
        """at: when it was sent, by clock(). Returns {"ok", "error"}."""
        error = None
        for c in commands[:8] if isinstance(commands, list) else []:
            kind = c.get("command_type") if isinstance(c, dict) else None
            data = c.get("payload")
            if not isinstance(data, dict):
                try:
                    data = json.loads(data or "{}")
                except (TypeError, ValueError):
                    data = {}
            if kind != "emergency_stop" and at is not None and clock() - at > OLD_MS:
                res = {"ok": False, "error": "The connection is too slow: that command took longer than a second."}
            else:
                res = self._one(kind, data if isinstance(data, dict) else {})
            if not res.get("ok"):
                error = error or res.get("error") or "That did not work."
        return {"ok": error is None, "error": error}

    def _newer(self, kind, data):
        """False for a movement that something sent later has overtaken."""
        key, n = (str(data.get("session"))[:40], kind), data.get("seq")
        if not isinstance(n, (int, float)):
            return True
        with self._lock:
            if n <= self._last.get(key, -1):
                return False
            if len(self._last) > 200:
                self._last.clear()
            self._last[key] = n
            return True

    def _one(self, kind, data):
        svc = robot_service.SERVICE
        if svc is None:
            return {"ok": False, "error": "The robot base is turned off."}
        if kind == "emergency_stop":
            return svc.estop()
        if kind == "clear_stop":
            return svc.clear_estop()
        if kind == "take_control":
            return svc.arm("Somebody took control from Robolink")
        if kind == "release":
            return svc.disarm()
        if kind == "resume":
            return svc.resume()
        if kind == "stop":
            return svc.stop_all(by_controls=True)
        if kind == "arm_power":
            return svc.set_arm_power(data.get("up"), data.get("down"))
        if kind == "camera":
            return {"ok": True}
        if kind not in ("drive", "left_arm", "right_arm"):
            return {"ok": False, "error": "He doesn't know that command."}
        if not self._newer(kind, data):
            return {"ok": True}
        if kind == "drive":
            try:
                forward, turn, top = [max(-100.0, min(100.0, float(data.get(k) or 0))) / 100 for k in ("forward", "turn", "max_speed")]
            except (TypeError, ValueError):
                return {"ok": False, "error": "Not a movement."}
            if not (forward or turn) or top <= 0:
                return self._end(kind, lambda: svc.halt(by_controls=True))
            dial = max(1, int(round(top * robot_base.MAX_DIAL)))
            if svc.dial != dial:
                svc.set_dial(dial)
            res = svc.move(forward, turn, HOLD_S)
        else:
            side, action = kind.split("_")[0], data.get("action")
            if action == "stop":
                return self._end(kind, lambda: svc.arms(seconds=0.05, **{side: 0}))
            if action not in ("shoulder_up", "shoulder_down"):
                return {"ok": False, "error": "His arms only go up and down."}
            res = svc.arms(seconds=HOLD_S, **{side: action[9:]})
        if res.get("ok"):
            self._held.add(kind)
        return res

    def _end(self, kind, stop):
        """Only what was moved from there is stopped from there: a page that says stop three times must not end something else."""
        if kind not in self._held:
            return {"ok": True}
        self._held.discard(kind)
        stop()
        return {"ok": True}


def clock():
    return int(time.monotonic() * 1000)


def live():
    """What the app shows of him, many times a minute."""
    svc, d, f = robot_service.SERVICE, drive_to.DRIVE, frames()
    st = svc.status() if svc else {}
    stat = st.get("stat") or {}
    out = dict(place(), now=clock(), robot_id=map_share.settings()["robot_id"], estopped=bool(stat.get("estop")), armed=bool(stat.get("autonomy")),
               paused=bool(st.get("agent_paused")), wheels=bool(stat.get("connected")), blocked=(st.get("drive_blocked") if svc else "The robot base is turned off."),
               by={"joy": "the joystick", "xbox": "the Xbox controller"}.get(stat.get("source")) if stat.get("source") in ("joy", "xbox") else None,
               moving=bool(st.get("moving")), speed=int(round(100.0 * st.get("dial", 0) / robot_base.MAX_DIAL)), note=st.get("note") or "",
               arms="up_down", arm_up=st.get("arm_power"), arm_down=st.get("arm_down"), cameras=[c for c, on in (("front", GATE.frame("front", 0) is not None), ("back", GATE.frame("back", 0) is not None)) if on],
               doing=doing(), asleep=rest.asleep(), wifi=wifi.WIFI.where()[0], ip_address=wifi.WIFI.where()[1], way=[], mission=MISSION.words())
    if d is not None and f and d.state == "going":
        out["way"] = [[round(v, 2) for v in stitch.add(f[1], (p[0], p[1], 0.0))[:2]] for p in d.show()["way"]]
    return out


def doing():
    d = drive_to.DRIVE
    if d is not None and d.state == "going":
        return "Driving to %s" % d.name
    svc = robot_service.SERVICE
    return "Moving" if svc is not None and svc.agent_moving() else ""


# ----------------------------------------------------------------- the gate at the end of the tunnel

THROUGH = "X-Through-Robolink"      # his page sees by it that a request came from outside


def _at_home_only(path):
    """A terminal has nothing to do on the internet. However somebody writes the path."""
    return "terminal" in urllib.parse.unquote(urllib.parse.unquote(path)).lower()


NO_ENTRY = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Robot</title></head>
<body style="background:#0d0f12;color:#e8e8e8;font-family:sans-serif;padding:24px"><h2>Open this robot from Robolink</h2>
<p>You are not signed in here, or it was too long ago. Choose the robot in the Robolink app and press "Its own page".</p></body></html>"""
DROP = ("connection", "keep-alive", "transfer-encoding", "upgrade", "proxy-connection", "te", "trailer", "server", "date")


class Gate(object):
    """Lets people with a pass in to his page. It listens only on this machine; the tunnel leads here."""
    def __init__(self, port, frame):
        self.page_port, self.frame = port, frame            # frame(camera, width) -> JPEG or None; width 0 only asks whether there is one
        self.secret, self.name = secrets.token_hex(32), secrets.token_hex(8)
        self.skew = 0                                       # the app's clock minus this one, in ms: he may start with a wrong date
        self._lock, self._tickets, self._visits = threading.Lock(), {}, {}
        self.server, self.jobs = None, Jobs()

    def start(self, port=0):
        """port: the one of the time before, to which a tunnel may still lead."""
        gate = self

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads, allow_reuse_address, request_queue_size = True, True, 64

            def handle_error(self, request, client_address):
                pass                    # a browser that went away
        handler = type("Handler", (Visitor,), {"gate": gate})
        try:
            self.server = Server(("127.0.0.1", port), handler)
        except (OSError, OverflowError):                    # somebody else has it: a tunnel that led there is of no use then
            self.server = Server(("127.0.0.1", 0), handler)
        t = threading.Thread(target=self.server.serve_forever, name="robolink-gate")
        t.daemon = True
        t.start()
        return self.server.server_address[1]

    def stop(self):
        if self.server is not None:
            self.server.shutdown()
            self.server.server_close()
            self.server = None

    def new_secret(self):
        """Ends every pass and visit."""
        with self._lock:
            self.secret = secrets.token_hex(32)
            self._tickets, self._visits = {}, {}

    def good_pass(self, text):
        until, _, sig = str(text or "").partition(".")
        if not until.isdigit() or len(until) > 16 or not re.match(r"^[0-9a-f]{64}$", sig):
            return False
        want = hmac.new(self.secret.encode("ascii"), ("pass|" + until).encode("ascii"), hashlib.sha256).hexdigest()
        left = int(until) - (time.time() * 1000 + self.skew)
        return hmac.compare_digest(want, sig) and 0 < left < PASS_MS

    def ticket(self):
        with self._lock:
            now = time.monotonic()
            self._tickets = dict((k, v) for k, v in self._tickets.items() if v > now)
            t = secrets.token_urlsafe(32)
            self._tickets[t] = now + TICKET_S
            return t

    def enter(self, ticket):
        """A ticket works once. Returns the visit for the cookie, or None."""
        with self._lock:
            now = time.monotonic()
            if self._tickets.pop(ticket, 0) < now:
                return None
            self._visits = dict((k, v) for k, v in self._visits.items() if v > now)
            v = secrets.token_urlsafe(32)
            self._visits[v] = now + VISIT_S
            return v

    def visiting(self, cookies):
        m = re.search(r"(?:^|;\s*)twisty_visit=([\w-]{20,100})", cookies or "")
        with self._lock:
            return bool(m) and self._visits.get(m.group(1), 0) > time.monotonic()


class Jobs(object):
    """Requests to his page that may take minutes, like a chat answer. Whoever asked comes back for the answer."""
    MOST, KEEP_S = 20, 900

    def __init__(self):
        self._all, self._lock = {}, threading.Lock()

    def begin(self, port, path, body):
        """Returns the id, or None if too many are under way."""
        job = {"at": time.monotonic(), "done": threading.Event(), "status": 0, "body": b""}
        with self._lock:
            self._all = dict((k, j) for k, j in self._all.items() if time.monotonic() - j["at"] < self.KEEP_S)
            if len(self._all) >= self.MOST:
                for k in sorted((k for k, j in self._all.items() if j["done"].is_set()), key=lambda k: self._all[k]["at"])[:5]:
                    del self._all[k]
            if len(self._all) >= self.MOST:
                return None
            i = secrets.token_urlsafe(16)
            self._all[i] = job

        def run():
            con = http.client.HTTPConnection("127.0.0.1", port, timeout=self.KEEP_S)
            try:
                con.request("POST", path, body, {"Content-Type": "application/json", THROUGH: "1"})
                res = con.getresponse()
                job["body"], job["status"] = res.read(), res.status
            except (OSError, http.client.HTTPException) as e:
                job["body"], job["status"] = json.dumps({"ok": False, "error": "His page doesn't answer: %s" % str(e)[:80]}).encode("utf-8"), 502
            finally:
                con.close()
                job["done"].set()
        t = threading.Thread(target=run, name="robolink-job")
        t.daemon = True
        t.start()
        return i

    def answer(self, i, wait):
        """(status, body), None: not yet, False: unknown."""
        with self._lock:
            job = self._all.get(i)
        if job is None:
            return False
        return (job["status"], job["body"]) if job["done"].wait(wait) else None


class Visitor(http.server.BaseHTTPRequestHandler):
    gate, protocol_version, timeout = None, "HTTP/1.1", 60

    def log_message(self, *a):
        pass

    def _out(self, code, body=b"", kind="application/json", more=()):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode("utf-8")
        self.send_response(code)
        for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")) + tuple(more):
            self.send_header(k, v)
        if self.path.startswith("/_robolink/"):
            # Any page may ask, but only a pass in the header opens. No cookie counts for other sites
            self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _body(self):
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            n = -1
        if n < 0 or n > MAX_BODY or self.headers.get("Transfer-Encoding"):
            self.close_connection = True
            self._out(413, {"error": "Too big."})
            return None
        return self.rfile.read(n) if n else b""

    def do_OPTIONS(self):
        if not self.path.startswith("/_robolink/"):
            return self._out(403, {"error": "No."})
        self._out(204, b"", more=(("Access-Control-Allow-Methods", "GET, POST"), ("Access-Control-Allow-Headers", "x-robolink, content-type"), ("Access-Control-Max-Age", "7200")))

    def _handle(self):
        body = self._body()
        if body is None:
            return
        g, (path, _, query) = self.gate, self.path.partition("?")
        q = urllib.parse.parse_qs(query)
        if path == "/_robolink/ping":
            return self._out(200, {"name": g.name})
        if path == "/_robolink/enter" and self.command == "GET":
            visit = g.enter((q.get("ticket") or [""])[0])
            if not visit:
                return self._out(401, NO_ENTRY.encode("utf-8"), "text/html; charset=utf-8")
            return self._out(302, more=(("Location", "/"), ("Referrer-Policy", "no-referrer"),
                                        ("Set-Cookie", "twisty_visit=%s; Path=/; Max-Age=%d; HttpOnly; Secure; SameSite=Lax" % (visit, VISIT_S))))
        inside = g.visiting(self.headers.get("Cookie"))
        if path.startswith("/_robolink/"):
            if not g.good_pass(self.headers.get("X-Robolink")):
                if not (inside and path in ("/_robolink/frame", "/_robolink/job")):
                    return self._out(401, {"error": "This pass is not valid any more."})
                if self._foreign():
                    return self._out(403, {"error": "That came from another page."})
            return self._app(path, q, body)
        if not inside:
            return self._out(401, NO_ENTRY.encode("utf-8"), "text/html; charset=utf-8")
        # Another site can't use the visit of somebody who is signed in here
        if self._foreign():
            return self._out(403, {"error": "That came from another page."})
        self._pass_on(body)

    def _foreign(self):
        origin = self.headers.get("Origin")
        return self.command not in ("GET", "HEAD") and (not origin or origin.split("://")[-1] != self.headers.get("Host"))

    def _job(self, q, body):
        """POST ?path=/api/...: ask his page. GET ?id=...: is the answer there? {"job": id} means: come back."""
        g = self.gate
        if self.command == "POST":
            path = (q.get("path") or [""])[0]
            if not re.match(r"^(?:/sim)?/api/(?!robot/)[\w/-]{1,80}$", path):
                return self._out(400, {"error": "Not a path of his page."})
            if _at_home_only(path):
                return self._out(403, {"ok": False, "error": "The terminal only opens on the network at home."})
            i = g.jobs.begin(g.page_port, path, body)
            if i is None:
                return self._out(429, {"ok": False, "error": "He is still busy with other questions."})
        else:
            i = (q.get("id") or [""])[0]
        got = g.jobs.answer(i, JOB_S)
        if got is False:
            return self._out(404, {"ok": False, "error": "He doesn't know that question any more. He was probably restarted."})
        if got is None:
            return self._out(202, {"job": i})
        self._out(got[0], got[1])

    do_GET = do_POST = do_DELETE = do_HEAD = _handle

    def _app(self, path, q, body):
        if LINK is not None:
            LINK.opened()
        if path == "/_robolink/live":
            return self._out(200, live())
        if path == "/_robolink/frame":
            try:
                width = max(160, min(1280, int((q.get("w") or ["640"])[0])))
            except ValueError:
                width = 640
            jpeg = self.gate.frame((q.get("cam") or ["front"])[0], width)
            return self._out(200, jpeg, "image/jpeg") if jpeg else self._out(404, {"error": "This camera shows nothing."})
        if path == "/_robolink/job":
            return self._job(q, body)
        if self.command != "POST":
            return self._out(405, {"error": "Use POST"})
        if path == "/_robolink/ticket":
            return self._out(200, {"path": "/_robolink/enter?ticket=" + self.gate.ticket()})
        if path == "/_robolink/mission":
            MISSION.wake()
            return self._out(200, {"ok": True})
        if path == "/_robolink/do":
            try:
                data = json.loads(body.decode("utf-8"))
                commands, at = data["commands"], data.get("at")
            except (ValueError, KeyError, TypeError):
                return self._out(400, {"error": "Not a command."})
            return self._out(200, HANDS.do(commands, at if isinstance(at, (int, float)) else None))
        self._out(404, {"error": "not found"})

    def _pass_on(self, body):
        """His own page, as it is at home."""
        if _at_home_only(self.path.partition("?")[0]):
            return self._out(403, {"ok": False, "error": "The terminal only opens on the network at home."})
        con = http.client.HTTPConnection("127.0.0.1", self.gate.page_port, timeout=300)
        try:
            head = dict((k, v) for k, v in self.headers.items() if k.lower() not in DROP + ("cookie", "content-length", "accept-encoding", "x-robolink", THROUGH.lower()))
            head[THROUGH] = "1"
            con.request(self.command, self.path, body or (b"" if self.command == "POST" else None), head)
            res = con.getresponse()
            self.send_response(res.status)
            sized = res.getheader("Content-Length") is not None
            for k, v in res.getheaders():
                if k.lower() not in DROP:
                    self.send_header(k, v)
            self.send_header("X-Frame-Options", "DENY")
            if not sized:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            while self.command != "HEAD":
                part = res.read1(65536) if hasattr(res, "read1") else res.read(65536)
                if not part:
                    break
                self.wfile.write(part)
        except (OSError, http.client.HTTPException) as e:
            self.close_connection = True
            if not getattr(self, "_headers_buffer", None) and "res" not in locals():
                self._out(502, {"ok": False, "error": "His page doesn't answer: %s" % str(e)[:80]})
        finally:
            con.close()


# ----------------------------------------------------------------- the tunnel

def _tunnel_file(name):
    return os.path.join(weight_index.INDEX_ROOT, "tools", name)


def _kept():
    """The tunnel of the program before this one: {"pid", "port", "url"}, and "refused": [when, how often] by Cloudflare."""
    try:
        with open(_tunnel_file("tunnel.json"), encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) else {}
    except (OSError, ValueError):
        return {}


def _keep(**what):
    got = dict(_kept(), **what)
    try:
        if not os.path.isdir(_tunnel_file("")):
            os.makedirs(_tunnel_file(""))
        with open(_tunnel_file("tunnel.json.tmp"), "w", encoding="utf-8") as f:
            json.dump(got, f)
        os.replace(_tunnel_file("tunnel.json.tmp"), _tunnel_file("tunnel.json"))
    except OSError as e:
        print("[robolink] %s" % e)


def _online():
    try:
        socket.create_connection(HUB, 5).close()
        return True
    except OSError:
        return False


def _is_tunnel(pid, port):
    """Whether that process is a tunnel to that port, and not something else that got its number."""
    try:
        with open("/proc/%d/cmdline" % pid, "rb") as f:
            said = f.read().split(b"\0")
        return b"--no-autoupdate" in said and ("http://127.0.0.1:%d" % port).encode("ascii") in said
    except (OSError, TypeError, ValueError):
        return False


def _kill(pid, port):
    for sig in (signal.SIGTERM, signal.SIGKILL):
        for _ in range(30):
            try:
                os.waitpid(pid, os.WNOHANG)         # if it is a child of this very program
            except OSError:
                pass
            if not _is_tunnel(pid, port):
                return
            if _ == 0:
                try:
                    os.kill(pid, sig)
                except OSError:
                    return
            time.sleep(0.1)


HUB = ("api.trycloudflare.com", 443)            # gives out the addresses
REFUSED = re.compile(r"\b429\b|too many requests|\b1015\b|rate.?limit", re.I)
OFFLINE = re.compile(r"no such host|unreachable|dial tcp|lookup |could not be fetched", re.I)


NAMES = "https://1.1.1.1/dns-query"             # Cloudflare's own list of names


def _addresses(host):
    """The IP addresses of a name by Cloudflare's own list, [] if it isn't in there yet, None if that can't be asked. A router that is asked
    for a new name too early may remember for half an hour that there is none, for everyone in the house. So this is asked instead."""
    try:
        req = urllib.request.Request(NAMES + "?type=A&name=" + urllib.parse.quote(host), headers={"Accept": "application/dns-json", "User-Agent": "robot"})
        with urllib.request.urlopen(req, timeout=8) as r:
            got = json.loads(r.read(20000).decode("utf-8"))
        return [a["data"] for a in got.get("Answer") or [] if a.get("type") == 1 and re.match(r"^[\d.]{7,15}$", str(a.get("data")))]
    except (OSError, ValueError, KeyError, TypeError, AttributeError, http.client.HTTPException):
        return None


class Tunnel(object):
    """Keeps cloudflared running. url is None until the way through it has been tried out from here.

    Cloudflare gives out only so many addresses and then refuses for a while (429). So the tunnel stays when his program restarts,
    for an update for example, and the next one takes it over: tunnel.json says which it is."""
    def __init__(self, port, name, wanted, changed):
        self.port, self.name, self.wanted, self.changed = port, name, wanted, changed
        self.url, self.note, self.why = None, "", ""        # why: how it failed last
        self._how, self._http2 = "", False                  # what the last look through it found; the way for networks that block the usual one
        self._stop, self._again, self._pid = threading.Event(), threading.Event(), None
        self._soon, self._tries, self._stay = threading.Event(), 0, False
        self._thread = threading.Thread(target=self._run, name="robolink-tunnel")
        self._thread.daemon = True

    def start(self):
        self._thread.start()
        return self

    def stop(self, stay=False):
        """stay: the tunnel is for the program that comes next."""
        self._stay = stay
        self._stop.set()
        self._again.set()
        if not stay:
            self._end()

    def poke(self):
        self._again.set()

    def moved(self):
        """He is in another network: look at once whether the way still leads here, and don't sit out the wait after old failures."""
        self._tries = 0
        self._soon.set()
        self._again.set()

    def _end(self):
        pid, self._pid = self._pid, None
        if self.url:
            self.url = None
            self.changed()
        if pid is not None:
            _kill(pid, self.port)
            _keep(pid=None, url=None)

    @staticmethod
    def program():
        """Path of cloudflared, fetched once and checked. Raises Problem."""
        own = os.environ.get("ROBOLINK_TUNNEL")
        if own:
            return own
        if platform.machine() not in ("aarch64", "arm64"):
            raise Problem("There is no tunnel program for this kind of computer.")
        folder = os.path.join(weight_index.INDEX_ROOT, "tools")
        path = os.path.join(folder, "cloudflared-" + VERSION)

        def digest(p):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for part in iter(lambda: f.read(1 << 20), b""):
                    h.update(part)
            return h.hexdigest()
        if os.path.exists(path) and digest(path) == SHA256:
            return path
        if not os.path.isdir(folder):
            os.makedirs(folder)
        try:
            with urllib.request.urlopen(PROGRAM, timeout=60) as r, open(path + ".part", "wb") as f:
                for part in iter(lambda: r.read(1 << 20), b""):
                    f.write(part)
        except (OSError, http.client.HTTPException) as e:
            raise Problem("The tunnel program could not be fetched: %s" % str(e)[:100])
        if digest(path + ".part") != SHA256:
            os.remove(path + ".part")
            raise Problem("The tunnel program that came is not the right one, so it isn't used.")
        os.chmod(path + ".part", 0o755)
        os.replace(path + ".part", path)
        return path

    def _through(self, url):
        """Whether that address leads to this robot. If not, _how says what is wrong."""
        at, con = urllib.parse.urlsplit(url), None
        try:
            if at.scheme == "https":
                ips = _addresses(at.hostname)
                if ips == []:
                    self._how = "its new address isn't known on the internet yet"
                    return False
                con = http.client.HTTPSConnection(at.hostname, timeout=10)
                if ips:
                    con._create_connection = lambda to, *a, **k: socket.create_connection((ips[0], to[1]), *a, **k)
            else:
                con = http.client.HTTPConnection(at.hostname, at.port, timeout=10)
            con.request("GET", "/_robolink/ping", headers={"User-Agent": "robot"})
            r = con.getresponse()
            data = r.read(1000)
            if r.status != 200:
                self._how = "Cloudflare has no connection to him (error %d)" % r.status
                return False
            self._how = "somebody else answers there"
            return json.loads(data.decode("utf-8")).get("name") == self.name
        except (ValueError, AttributeError):
            self._how = "something else answers there"
        except (OSError, http.client.HTTPException) as e:
            self._how = str(e)[:80] or type(e).__name__
        finally:
            if con is not None:
                con.close()
        return False

    def _once(self):
        """Run it until it fails or isn't wanted. Returns whether it ever worked."""
        was, log = _kept(), _tunnel_file("tunnel.log")
        found, old = [], _is_tunnel(was.get("pid"), was.get("port"))
        if old and was.get("port") == self.port and was.get("url"):
            self._pid = was["pid"]
            found.append(was["url"])
            self.note = "Taking over the direct way of before..."
        else:
            if old:
                _kill(was["pid"], was["port"])
            self.note = "Fetching the tunnel program..." if not os.environ.get("ROBOLINK_TUNNEL") else ""
            path = self.program()
            self.note = "Opening the direct way to him..."
            home = _tunnel_file("")             # a config file in the real home would get in the way
            if not os.path.isdir(home):
                os.makedirs(home)
            with open(log, "wb") as out:        # not a pipe: it goes on when this program has ended
                self._pid = subprocess.Popen(
                    [path, "tunnel", "--no-autoupdate", "--grace-period", "1s"] + (["--protocol", "http2"] if self._http2 else []) + ["--url", "http://127.0.0.1:%d" % self.port],
                    stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT, env=dict(os.environ, HOME=home), start_new_session=True).pid
            _keep(pid=self._pid, port=self.port, url=None)

        def said():
            try:
                with open(log, "rb") as f:
                    f.seek(max(0, os.path.getsize(log) - 20000))
                    return [l.strip() for l in f.read().decode("utf-8", "replace").split("\n") if l.strip()]
            except OSError:
                return []

        def alive():
            try:
                if os.waitpid(self._pid, os.WNOHANG)[0]:
                    return False
            except OSError:                     # not a child: taken over
                return _is_tunnel(self._pid, self.port)
            return True
        began, bad, worked, look = time.monotonic(), 0, False, 0.0
        while not self._stop.is_set() and self.wanted():
            if self._pid is None or not alive():
                last = said()
                raise Problem("The tunnel ended: %s" % (last[-1][-120:] if last else "no reason given"))
            if not found:
                for line in said():
                    m = re.search(r"(https://[a-z0-9-]+\.trycloudflare\.com|http://127\.0\.0\.1:\d+)(?=[\s|]|$)", line)
                    if m and "api.trycloudflare" not in m.group(1) and "--url" not in line:
                        found.append(m.group(1))
                        _keep(url=m.group(1), refused=None)
                        break
            now = time.monotonic()
            if found and (now >= look or self._soon.is_set()):
                self._soon.clear()
                if self._through(found[0]):
                    bad, worked, look, self.note, self.why = 0, True, now + 60, "", ""
                    if not self.url:
                        self.url = found[0]
                        self.changed()
                else:
                    # Without internet it isn't the tunnel's fault: it keeps its address and connects again by itself
                    bad, look = bad + _online(), time.monotonic() + (10 if worked else 5)
                    if not self.url and not worked:
                        self.note = "Opening the direct way to him. That can take some minutes: %s." % self._how
                    if bad >= 4 and self.url:
                        self.url, self.note = None, "The direct way is broken. He waits for it to come back..."
                        self.changed()
                    if bad >= (30 if worked else 90):       # Cloudflare doesn't give out new ones for ever, so not too soon
                        lines = said()
                        if not worked and not any("Registered tunnel connection" in l for l in lines):
                            self._http2 = not self._http2
                        wrong = next((l for l in reversed(lines) if " ERR " in l), "")
                        raise Problem("The tunnel doesn't lead here: %s.%s" % (self._how, " It says: " + wrong[-120:] if wrong else ""))
            elif not found and now - began > 90:
                last = said()
                raise Problem("The tunnel got no address: %s" % (last[-1][-120:] if last else "no reason given"))
            self._stop.wait(0.5)
        return worked

    def _run(self):
        at, times = _kept().get("refused") or [0, 0]            # also from before a restart: asking again at once makes it last longer
        left = at + min(1800, 300 * 2 ** min(max(times, 1) - 1, 5)) - time.time()
        if 0 < left <= 1800 and self.wanted():
            self._refused(left)
        while not self._stop.is_set():
            self._again.clear()
            if not self.wanted():
                self.note = ""
                self._again.wait(5)
                continue
            began = time.monotonic()
            try:
                self._once()
            except Problem as e:
                self.note = str(e)
            except Exception as e:
                self.note = "The tunnel failed: %s" % str(e)[:100]
            if self._stay:
                return
            self._end()
            if self._stop.is_set() or not self.wanted():
                continue
            print("[robolink] %s" % self.note)
            self._tries = 0 if time.monotonic() - began > 600 else self._tries + 1
            if REFUSED.search(self.note):
                times = int((_kept().get("refused") or [0, 0])[1]) + 1
                _keep(refused=[time.time(), times])
                self._refused(min(1800, 300 * 2 ** min(times - 1, 5)))
            else:
                self.why = self.note
                # Without internet nothing was asked for, so that may be tried more often
                self._again.wait(min(120 if OFFLINE.search(self.note) else 900, 10 * 2 ** min(self._tries, 10)))

    def _refused(self, wait):
        self.note = self.why = "Cloudflare gives him no address right now, because he asked for too many (error 429). He tries again at about %s." % time.strftime("%H:%M", time.localtime(time.time() + wait + 30))
        self._again.wait(wait)


# ----------------------------------------------------------------- being known to the app

def beat():
    """How often the app hears from him. It takes him for offline when he misses it."""
    return BEAT_S if TUNNEL is not None and TUNNEL.url and not (LINK is not None and LINK.lost) else ALONE_S


class Link(object):
    def __init__(self):
        self.note, self.known, self.claimed, self.at, self.relay = "", False, False, 0.0, False
        self._stop, self._wake, self._told, self._told_at = threading.Event(), threading.Event(), None, -1e6
        self._stream, self._opened_at = None, -1e6
        self.lost, self._sure = False, True                 # lost: the app says that it has no address of him, though he gave one
        self._began, self._saying = time.monotonic(), threading.Lock()

    def ready(self):
        s = map_share.settings()
        return bool(s["link"] and s["app"] and s["robot_id"] and s["password"])

    def start(self):
        for target in (self._run, self._listen):
            t = threading.Thread(target=target, name="robolink")
            t.daemon = True
            t.start()
        return self

    def wake(self):
        self._wake.set()

    def opened(self):
        """Somebody came in with a pass, so by now he belongs to a person."""
        if self.known and not self.claimed and time.monotonic() - self._opened_at > 30:
            self._opened_at = time.monotonic()
            self.wake()

    def stop(self):
        self._stop.set()
        self._wake.set()
        self._hang_up()
        if self.known and self.ready():
            def bye():
                mine = self._saying.acquire(timeout=1.5)
                try:
                    call("robotConnect", 3, action="offline", door=None)
                except Problem:
                    pass
                finally:
                    if mine:
                        self._saying.release()
            t = threading.Thread(target=bye)
            t.daemon = True
            t.start()
            t.join(3.0)

    def _news(self):
        svc, at = robot_service.SERVICE, place()
        st = (svc.status().get("stat") if svc else None) or {}
        url = TUNNEL.url if TUNNEL else None
        # Without a door the app is the only one who can tell people that he is stopped
        return {"door": {"url": url, "secret": GATE.secret} if url else None, "door_note": TUNNEL.why[:200] if TUNNEL and self.relay and not url else "", "ip_address": wifi.WIFI.where()[1], "map_id": at["map_id"], "map_name": at["map_name"], "estopped": bool(st.get("estop")) if not url else False}, at["pose"]

    def tell(self):
        """Raises Problem."""
        s = map_share.settings()
        if s["was"]:
            self._rename(s)
            s = map_share.settings()
        news, pose = self._news()
        got = call("robotConnect", action="register", robot_name=s["robot_id"], beat_s=beat(), camera_active=bool(news["door"]), pose=pose, doing=doing(), **news)
        if isinstance(got.get("now"), (int, float)):
            GATE.skew = got["now"] - time.time() * 1000
        self._sure = news == self._told
        self._told, self._told_at, self.known, self.at = news, time.monotonic(), True, time.time()
        self.lost = bool(news["door"]) and got.get("door") is False
        was, self.claimed = self.claimed, got.get("claimed") is not False
        if self.claimed and not was and map_share.SHARE is not None:
            map_share.SHARE.look()              # before, the app had no maps for him
        self.note = "! The app did not keep the address for his video. He tries again every minute, and commands go through the app until then." if self.lost else "" if self.claimed else "He is in the app. Open him there with his name and password, and he is yours."
        if got.get("mission"):
            MISSION.wake()

    def _rename(self, s):
        """His name or password was changed here."""
        was = s["was"]
        try:
            call("robotConnect", who=was, action="change", new_id=s["robot_id"], new_password=s["password"])
        except Problem as e:
            if e.status == 401:                 # the app doesn't know him under the old one, so there is nothing to change
                pass
            elif e.status in (400, 409):
                map_share.save(dict(s, robot_id=was["robot_id"], password=was["password"], was=None))
                raise Problem("%s He keeps the old name and password." % e, e.status)
            else:
                raise
        map_share.save(dict(map_share.settings(), was=None))

    def _run(self):
        tries = 0
        while not self._stop.is_set():
            self._wake.wait(1.0)
            asked = self._wake.is_set()
            self._wake.clear()
            if self._stop.is_set():
                return
            if not self.ready():
                if self.known:
                    self.known = False
                    try:
                        call("robotConnect", 5, action="offline", door=None)
                    except Problem:
                        pass
                self.note, self._told = "", None
                continue
            now = time.monotonic()
            self.relay = (not TUNNEL.url or self.lost) and now - self._began > DOOR_WAIT_S
            try:
                news = self._news()[0]
            except Exception as e:
                print("[robolink] %r" % e)
                continue
            due = asked or news != self._told or now - self._told_at > (ALONE_S if self.lost else beat() if self._sure else SURE_S)
            if not due or (not asked and now - self._told_at < SOON_S * (1 if tries == 0 else min(60, 3 * 2 ** tries))):
                continue
            if self._told is None and not asked and not TUNNEL.url and now - self._began < DOOR_WAIT_S and self.known:
                continue
            try:
                self.tell()
                tries = 0
            except Problem as e:
                self.note, self._told_at, tries = "! " + str(e), now, tries + 1
            except Exception as e:
                print("[robolink] %r" % e)
                self.note, self._told_at, tries = "! %s" % str(e)[:100], now, tries + 1

    # ---------------------------------------------------------------- commands through the app, while there is no door
    def _hang_up(self):
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    def _listen(self):
        while not self._stop.wait(1.0):
            if not (self.relay and self.known and self.ready()):
                continue
            began = time.monotonic()
            try:
                self._hear()
            except (OSError, ValueError, AttributeError, http.client.HTTPException) as e:
                print("[robolink] stream: %s" % str(e)[:100])
            self._hang_up()
            self._stop.wait(2.0 if time.monotonic() - began > 30 else 20.0)

    def _hear(self):
        s = map_share.settings()
        req = urllib.request.Request(s["app"] + "/functions/robotCommandStream", json.dumps({"robot_id": s["robot_id"], "password": s["password"]}).encode("utf-8"), {"Content-Type": "application/json"})
        with map_share._OPEN.open(req, timeout=6) as r:
            self._stream = r
            while self.relay and self.ready() and not self._stop.is_set():
                line = r.readline(100000)
                if not line:
                    return
                if not line.startswith(b"data:"):
                    continue
                got = json.loads(line[5:].decode("utf-8"))
                rows = got.get("commands") or []
                for c in rows:
                    res = HANDS.do([c])
                    if c.get("command_type") == "emergency_stop" and res["ok"]:
                        with self._saying:              # after signing off this would make him look present again
                            if not self._stop.is_set():
                                call("robotConnect", 5, action="heartbeat", estopped=True, beat_s=beat(), ack=[c.get("id")])


# ----------------------------------------------------------------- missions with other robots

class Mission(object):
    def __init__(self):
        self.on, self.name, self.task, self.why, self.others = False, "", None, "", []
        self._heard = 0.0
        self._stop, self._wake = threading.Event(), threading.Event()

    def start(self):
        drive_to.OTHERS[0] = self.near
        t = threading.Thread(target=self._run, name="robolink-mission")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()

    def wake(self):
        self._wake.set()

    def words(self):
        return {"name": self.name, "task": self.task["label"] or "a spot" if self.task else "", "why": self.why} if self.on else None

    def near(self):
        """The other robots, on his own map."""
        f = frames() if self.others else None
        if not f:
            return []
        out = []
        for o in self.others:
            p = stitch.add(f[2], (o["x"], o["y"], 0.0))
            out.append((str(o["robot_id"])[:40], p[0], p[1]))
        return out

    def _ready(self):
        w, d, svc = awareness.MAP, drive_to.DRIVE, robot_service.SERVICE
        return bool(w and d and svc and not rest.asleep() and d.state != "going" and w.trusted() and frames())

    def round(self):
        """Tell the app how it goes, and do what it says. Returns how long to wait, None: until there is a mission. Raises Problem."""
        d, said = drive_to.DRIVE, None
        if self.task:
            if d.state == "going":
                said = {"state": "going", "note": d.note}
            else:
                said = {"state": {"done": "done", "failed": "failed"}.get(d.outcome, "left"), "note": d.note}
            if said["state"] == "failed" and self._beside(self.task):
                said["state"] = "done"
            said["id"] = self.task["id"]
        got = self._report(said)
        if said and said["state"] != "going":
            self.task = None
        return self._obey(got)

    def _report(self, said):
        at = place()
        got = call("robotMissions", 8, action="report", task=said, can=self._ready(), doing=doing(), beat_s=60 if self.on else beat(), **at)
        self._heard = time.monotonic()
        self.on, self.name, self.why = got.get("on") is True, str(got.get("name") or ""), str(got.get("why") or "")
        self.others = [o for o in got.get("others") or [] if isinstance(o, dict) and all(isinstance(o.get(k), (int, float)) for k in "xy")]
        return got

    def _obey(self, got):
        d, t = drive_to.DRIVE, got.get("task")
        if self.task and (not self.on or not t or t["id"] != self.task["id"]):
            self.task = None
            d.stop("The mission was stopped in the app.")
        if not self.on:
            return None
        if t and not self.task:
            why = self._begin(t)
            if why:
                return self._obey(self._report(dict(why, id=t["id"])))
        return 3.0 if self.task else 8.0

    @staticmethod
    def _beside(t):
        """Whether he stands next to the spot, though he could not get exactly there."""
        p = place()["pose"]
        return bool(p) and math.hypot(p["x"] - t["x"], p["y"] - t["y"]) <= BESIDE_M

    def _begin(self, t):
        """Returns None or how it failed."""
        d, svc, f = drive_to.DRIVE, robot_service.SERVICE, frames()
        if not f:
            return {"state": "failed", "note": "He doesn't know where he is on this map."}
        x, y = stitch.add(f[2], (float(t["x"]), float(t["y"]), 0.0))[:2]
        why = svc.arm_by_voice() or svc.why_blocked()       # as when somebody tells him to drive
        if why:
            return {"state": "left", "note": why}
        res = d.plan(float(x), float(y))
        if not res["ok"]:
            return {"state": "failed", "note": res["error"]}
        d.name = t.get("label") or "a spot of the mission"
        res = d.go()
        if not res["ok"]:
            return {"state": "left", "note": res["error"]}
        self.task = {"id": t["id"], "label": str(t.get("label") or ""), "x": float(t["x"]), "y": float(t["y"])}
        return None

    def _run(self):
        wait = None
        while not self._stop.is_set():
            self._wake.wait(wait)
            self._wake.clear()
            if self._stop.is_set():
                break
            if not (LINK and LINK.known and LINK.ready()):
                wait = 5.0 if self.on else None
            else:
                try:
                    wait = self.round()
                except Problem as e:
                    self.why, wait = str(e), 4.0
                    if e.status in (401, 403, 404):
                        self.on, wait = False, None
                except Exception as e:
                    print("[robolink] mission: %r" % e)
                    self.why, wait = str(e)[:100], 8.0
            if self.task and time.monotonic() - self._heard > QUIET_S:
                # Nobody could stop him from the app now, and he doesn't hear where the others are. He asks for the spot again later
                self.task, self.why = None, "He lost the app, so he waits."
                drive_to.DRIVE.stop(self.why)
            if not self.on and not self.task:
                self.others = []


# ----------------------------------------------------------------- all together

GATE = TUNNEL = LINK = MISSION = None
HANDS = Hands()


def start(port, frame):
    """frame(camera, width) -> JPEG of "front" or "back", or None. Width 0: just whether there is one."""
    global GATE, TUNNEL, LINK, MISSION
    GATE = Gate(port, frame)
    try:
        inner = GATE.start(int(_kept().get("port") or 0))
    except (TypeError, ValueError):
        inner = GATE.start()
    MISSION, LINK = Mission(), Link()
    TUNNEL = Tunnel(inner, GATE.name, LINK.ready, LINK.wake).start()
    LINK.start()
    MISSION.start()


def stop():
    # update.py starts him again at once if this is there
    again = os.path.exists(os.path.join(weight_index.INDEX_ROOT, "update", "request.json"))
    for what in (MISSION, LINK, TUNNEL, GATE):
        if what is TUNNEL and what is not None:
            what.stop(stay=again)
        elif what is not None:
            what.stop()


def moved():
    """He is in another network."""
    if TUNNEL is not None:
        TUNNEL.moved()
        LINK.wake()


def state():
    s = map_share.settings()
    return {"ok": True, "on": s["link"], "app": s["app"], "robot_id": s["robot_id"], "has_password": bool(s["password"]), "known": bool(LINK and LINK.known), "claimed": bool(LINK and LINK.claimed),
            "note": LINK.note if LINK else "", "at": LINK.at if LINK else 0, "door": bool(TUNNEL and TUNNEL.url), "door_note": TUNNEL.note if TUNNEL else "", "told_door": bool(LINK and (LINK._told or {}).get("door")), "mission": MISSION.words() if MISSION else None}


def act(data):
    """{"on"} or {"app", "robot_id", "password"}, or {"again": true}: try the direct way at once. Returns None or what is wrong."""
    if data.get("again"):
        if TUNNEL is not None:
            TUNNEL.moved()
        return None
    s = map_share.settings()
    old = dict(s)
    if "app" in data:
        s["app"] = map_share.clean_app(data["app"])
        if data["app"] and not s["app"]:
            return "The address of the app begins with https://."
    if "robot_id" in data:
        s["robot_id"] = str(data["robot_id"] or "").strip()
        if not re.match(r"^\w[\w .-]{0,39}$", s["robot_id"], re.ASCII):
            return "A name has 1 to 40 letters, digits, spaces, dots or dashes, and begins with a letter or a digit."
    if data.get("password"):
        s["password"] = str(data["password"])
        if not MIN_PASSWORD <= len(s["password"]) <= 200:
            return "The password needs at least %d characters." % MIN_PASSWORD
    elif s["app"] != old["app"] and old["app"]:
        return "Type the password, too: it is for another address now."
    if "on" in data:
        s["link"] = data["on"] is True
    if ("app" in data or "robot_id" in data) and not (s["app"] and s["password"]):
        return "Fill in the address of the app, a name and a password."
    if s["app"] != old["app"]:
        s["was"] = None
    elif (s["robot_id"], s["password"]) != (old["robot_id"], old["password"]) and old["robot_id"] and old["password"] and not s["was"]:
        s["was"] = {"robot_id": old["robot_id"], "password": old["password"]}
    map_share.save(s)
    if LINK is not None:
        if s["password"] != old["password"]:
            GATE.new_secret()
        LINK._began = time.monotonic()
        LINK.wake()
        TUNNEL.poke()
    return None
