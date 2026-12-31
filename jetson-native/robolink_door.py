#!/usr/bin/env python3
"""His door to the internet: a small program of its own, so that somebody who is with him through Robolink stays connected while
the agent restarts, for an update for example.

It holds the Cloudflare tunnel, the passes and who is signed in. Everything else it asks the agent on this machine, at the port of
his page: the page itself, and what the app shows and commands (robolink.py). While the agent is away it says so, and it never
answers a command itself, least of all an E-stop.

  - twisty-door.service runs it when "run.sh autostart on" was chosen, so it also outlives a crash of the agent. Else the agent
    starts it, and then it outlives everything but a stop of the service.
  - door.json, for his own user only: the secret, who is signed in, and where the agent reaches this program (Control). It counts
    until the TX1 restarts. tunnel.json says which tunnel is running, so the next one of this program takes it over.
  - A new version of this file is taken into use when the agent of that version asks for it. The tunnel stays, and so does everybody
    who is signed in: they notice a second or two without an answer.

Python 3.6, standard library only: it always runs, on a computer with little memory. Test: test_robolink_door.py
"""
import fcntl
import hashlib
import hmac
import http.client
import http.server
import json
import os
import platform
import re
import secrets
import signal
import socket
import socketserver
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import weight_index

JOB_S = 20.0                # an answer that takes longer is fetched in parts: Cloudflare gives up on a request after 100 s
PASS_MS = 2 * 3600000
# What somebody with the guest password gets. It is a list of what is allowed, so anything new is closed to guests until it is put here
GUEST_CHAT = "/api/guest/chat"      # where their chat leads, see guest_chat.py. An agent too old for guests doesn't know it, and does nothing
GUEST_SEES = ("now", "robot_id", "estopped", "armed", "paused", "wheels", "moving", "speed", "cameras", "doing", "asleep")     # of robolink.live(): not where he is, nor his network
GUEST_BODY = 20000
VISIT_S = 12 * 3600
TICKET_S = 180              # long enough to carry the link to another browser by hand
AGENT_S = 10.0              # so long the agent may take for a picture or a command
LATE_S = 600.0              # a start takes a few minutes. After this something is wrong
VERSION = "2026.12.2"
SHA256 = "4dcab96c353485a9b7f3919c2762f2875560553469460c821a696b6f16e2d947"
PROGRAM = "https://github.com/cloudflare/cloudflared/releases/download/%s/cloudflared-linux-arm64" % VERSION
MAX_BODY = 64 * 1024 * 1024


class Problem(Exception):
    pass


def _tunnel_file(name):
    return os.path.join(weight_index.INDEX_ROOT, "tools", name)


FILE = _tunnel_file("door.json")


def _boot():
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except OSError:
        return ""


def kept():
    """What this program knows since the TX1 was switched on, {} if nothing."""
    try:
        with open(FILE, encoding="utf-8") as f:
            got = json.load(f)
        return got if isinstance(got, dict) and got.get("boot") == _boot() else {}
    except (OSError, ValueError):
        return {}


def digest():
    """Which version of this file is on the disk."""
    try:
        with open(os.path.abspath(__file__), "rb") as f:
            return hashlib.sha256(f.read()).hexdigest()
    except OSError:
        return ""


CODE = digest()             # the one that runs


def wanted():
    """Whether he is to be reached: the settings of map_share.py, read here without all that it needs."""
    folder = os.path.expanduser((os.environ.get("AGENT_CONFIG_DIR") or "").strip() or "~/.config/agent")
    try:
        with open(os.path.join(folder, "map_share.json"), encoding="utf-8") as f:
            s = json.load(f)
        return s.get("link") is not False and bool(s.get("app") and s.get("robot_id") and s.get("password"))
    except (OSError, ValueError, AttributeError):
        return False


# ----------------------------------------------------------------- the gate at the end of the tunnel

THROUGH = "X-Through-Robolink"      # his page sees by it that a request came from outside


KEY = "X-Door-Key"                  # this program and the agent know each other by it


def _at_home_only(path):
    """A terminal has nothing to do on the internet. However somebody writes the path."""
    return "terminal" in urllib.parse.unquote(urllib.parse.unquote(path)).lower()


NO_ENTRY = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Robot</title></head>
<body style="background:#0d0f12;color:#e8e8e8;font-family:sans-serif;padding:24px"><h2>Open this robot from Robolink</h2>
<p>You are not signed in here, or it was too long ago. Choose the robot in the Robolink app and press "Its own page".</p></body></html>"""
WAIT = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Starting</title><style>body{background:#0d1014;color:#e6edf3;font:15px sans-serif;margin:14px}
pre{white-space:pre-wrap;background:#12161b;border:1px solid #2c3642;border-radius:10px;padding:10px;font-size:12px}</style></head>
<body><h3>You are connected, but his program is not running</h3><p id="t"></p>
<p><b>Nothing here can move or stop him now.</b> In an emergency use the Guide button of the Xbox controller or cut the power.</p><pre id="l"></pre><script>
function go(){fetch('/api/update').then(function(r){return r.json().then(function(s){
if(r.ok&&s.state!=='updating'){location.replace('/');return}
document.getElementById('t').innerText=s.step;document.getElementById('l').innerText=s.log;
})}).catch(function(){}).then(function(){setTimeout(go,1500)})}
go()</script></body></html>"""
DROP = ("connection", "keep-alive", "transfer-encoding", "upgrade", "proxy-connection", "te", "trailer", "server", "date")


class Gate(object):
    """Lets people with a pass in to his page. It listens only on this machine; the tunnel leads here."""
    def __init__(self, port):
        was = kept()
        self.page_port = port
        self.secret, self.name = was.get("secret") or secrets.token_hex(32), was.get("name") or secrets.token_hex(8)
        self.key = was.get("key") or secrets.token_hex(32)
        self.skew = was.get("skew") or 0                    # the app's clock minus this one, in ms: he may start with a wrong date
        self.control = 0                                    # the port of Control
        self._lock, self._tickets, self._visits = threading.Lock(), {}, dict(was.get("visits") or {})
        self.server, self.jobs, self._away = None, Jobs(), None

    def keep(self):
        """For the next one of this program. Called with the lock held."""
        new = FILE + ".tmp"
        try:
            if not os.path.isdir(os.path.dirname(FILE)):
                os.makedirs(os.path.dirname(FILE))
            with os.fdopen(os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
                json.dump({"boot": _boot(), "secret": self.secret, "name": self.name, "key": self.key, "skew": self.skew, "control": self.control, "visits": self._visits}, f)
            os.replace(new, FILE)
        except OSError as e:
            print("[door] %s" % e)

    def heard(self, there):
        """Whether the agent answered."""
        self._away = None if there else self._away or time.monotonic()

    def away(self):
        """What to say while he doesn't."""
        s = time.monotonic() - (self._away or time.monotonic())
        if s > LATE_S:
            return "His program has not answered for %d minutes, so something is wrong. If this goes on, switch the TX1 off and on." % (s / 60)
        return "His program is not running. After an update or a restart it comes back by itself, in up to a few minutes."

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
        t = threading.Thread(target=self.server.serve_forever, name="door-gate")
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
            self.keep()

    def set_skew(self, ms):
        with self._lock:
            self.skew = ms
            self.keep()

    def good_pass(self, text, kind="pass"):
        """kind: "pass" or "guest". The app signs which one it is, so neither can be made into the other."""
        until, _, sig = str(text or "").partition(".")
        if not until.isdigit() or len(until) > 16 or not re.match(r"^[0-9a-f]{64}$", sig):
            return False
        want = hmac.new(self.secret.encode("ascii"), (kind + "|" + until).encode("ascii"), hashlib.sha256).hexdigest()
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
            self.keep()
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
        t = threading.Thread(target=run, name="door-job")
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
            if g.good_pass(self.headers.get("X-Robolink"), "guest"):       # also if this browser has a visit from before
                return self._guest(path, q, body)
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

    def _guest(self, path, q, body):
        """Somebody with the guest password: sees him, talks with him, and can stop him in an emergency. Nothing else."""
        post = self.command == "POST"
        if len(body) > GUEST_BODY:
            return self._out(413, {"error": "Too big."})
        if path == "/_robolink/live" and not post:
            return self._app(path, q, b"", lambda got: dict(((k, got[k]) for k in GUEST_SEES if k in got), guest=True))
        if path == "/_robolink/frame" and not post:
            return self._app(path, q, b"")
        if path == "/_robolink/job" and not post:
            return self._job(q, b"")
        if post and path in ("/_robolink/do", "/_robolink/job"):
            try:
                data = json.loads(body.decode("utf-8"))
                if path == "/_robolink/do":
                    if data["commands"] and all(c["command_type"] == "emergency_stop" for c in data["commands"]):
                        return self._app(path, q, b'{"commands": [{"command_type": "emergency_stop", "payload": {}}]}')
                elif q.get("path") == ["/api/chat"]:
                    said = {"message": str(data.get("message") or ""), "conversation_id": data.get("conversation_id")}
                    return self._job({"path": [GUEST_CHAT]}, json.dumps(said).encode("utf-8"))
            except (ValueError, KeyError, TypeError, AttributeError):
                return self._out(400, {"error": "Not a command."})
        self._out(403, {"ok": False, "error": "A guest can't do that."})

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

    def _app(self, path, q, body, only=None):
        """What the app asks. The agent answers it, see answer() in robolink.py. only(answer): what of it may be told."""
        if path == "/_robolink/job":
            return self._job(q, body)
        if path == "/_robolink/ticket" and self.command == "POST":
            return self._out(200, {"path": "/_robolink/enter?ticket=" + self.gate.ticket()})
        if path not in ("/_robolink/live", "/_robolink/frame", "/_robolink/do", "/_robolink/mission"):
            return self._out(404, {"error": "not found"})
        con = http.client.HTTPConnection("127.0.0.1", self.gate.page_port, timeout=AGENT_S)
        try:
            con.request("POST" if self.command == "POST" else "GET", self.path, body or (b"" if self.command == "POST" else None), {"Content-Type": "application/json", KEY: self.gate.key})
            res = con.getresponse()
            got = res.status, res.read(), res.getheader("Content-Type") or "application/json"
        except (OSError, http.client.HTTPException):
            got = None
        finally:
            con.close()
        self.gate.heard(got is not None and got[0] != 503)
        if got is None or got[0] == 503:                    # 503: update.py is at that port
            return self._out(503, {"error": ("E-STOP NOT CONFIRMED. " if b"emergency_stop" in body else "") + self.gate.away(), "down": True})
        if only is not None and got[0] == 200:
            try:
                got = 200, json.dumps(only(json.loads(got[1].decode("utf-8")))).encode("utf-8"), got[2]
            except (ValueError, TypeError):
                got = 502, b'{"error": "He gave no proper answer."}', "application/json"
        self._out(*got)

    def _pass_on(self, body):
        """His own page, as it is at home."""
        path = self.path.partition("?")[0]
        if _at_home_only(path):
            return self._out(403, {"ok": False, "error": "The terminal only opens on the network at home."})
        con, res = http.client.HTTPConnection("127.0.0.1", self.gate.page_port, timeout=300), None
        try:
            head = dict((k, v) for k, v in self.headers.items() if k.lower() not in DROP + ("cookie", "content-length", "accept-encoding", "x-robolink", THROUGH.lower(), KEY.lower()))
            head[THROUGH] = "1"
            con.request(self.command, self.path, body or (b"" if self.command == "POST" else None), head)
            res = con.getresponse()
            early = res.getheader("X-Not-Yet") is not None  # not_yet.py: he is starting. Of all he only answers in the chat
            if early and (res.status != 200 or path != "/api/chat"):
                res.read()
                return self._down(path)
            if res.status == 503 and path != "/api/update":
                said = res.read()
                if b'"updating"' in said:                   # update.py
                    return self._down(path)
                self.gate.heard(True)
                return self._out(503, said, res.getheader("Content-Type") or "application/json")
            self.gate.heard(not early)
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
            if res is None and isinstance(e, socket.timeout):
                self._out(502, {"ok": False, "error": "His page doesn't answer: %s" % str(e)[:80]})
            elif res is None:
                self._down(path)
        finally:
            con.close()

    def _down(self, path):
        """The agent is away. What his page asks gets no JSON, which it takes for "no answer from the TX1" everywhere: the buttons go off,
        and an E-stop is called not confirmed. Only what an open page waits for with is answered, as update.py does it."""
        self.gate.heard(False)
        if path == "/api/update" and self.command == "GET":
            return self._out(503, {"ok": False, "state": "updating", "step": self.gate.away(), "log": _update_log()})
        if path in ("/", "/index.html") and self.command in ("GET", "HEAD"):
            return self._out(200, WAIT.encode("utf-8"), "text/html; charset=utf-8", (("X-Frame-Options", "DENY"),))
        self._out(503, self.gate.away().encode("utf-8"), "text/plain; charset=utf-8")


def _update_log():
    """The end of what the update said, if there was one just now."""
    path = os.path.join(weight_index.INDEX_ROOT, "update", "log.txt")
    try:
        if time.time() - os.path.getmtime(path) > 1800:
            return ""
        with open(path, "rb") as f:
            f.seek(max(0, os.path.getsize(path) - 3000))
            return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", f.read().decode("utf-8", "replace"))
    except OSError:
        return ""


# ----------------------------------------------------------------- the tunnel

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
        print("[door] %s" % e)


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

    Cloudflare gives out only so many addresses and then refuses for a while (429). So the tunnel stays when this program restarts,
    and the next one takes it over: tunnel.json says which it is."""
    def __init__(self, port, name, wanted, changed):
        self.port, self.name, self.wanted, self.changed = port, name, wanted, changed
        self.url, self.note, self.why = None, "", ""        # why: how it failed last
        self._how, self._http2 = "", False                  # what the last look through it found; the way for networks that block the usual one
        self._stop, self._again, self._pid = threading.Event(), threading.Event(), None
        self._soon, self._tries, self._stay = threading.Event(), 0, False
        self._thread = threading.Thread(target=self._run, name="door-tunnel")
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
            print("[door] %s" % self.note)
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


# ----------------------------------------------------------------- all together

class Main(object):
    def __init__(self, port):
        self.gate = Gate(port)
        try:
            inner = self.gate.start(int(_kept().get("port") or 0))
        except (TypeError, ValueError):
            inner = self.gate.start()
        self.tunnel = Tunnel(inner, self.gate.name, wanted, lambda: None).start()
        self.how, self.over = None, threading.Event()       # how: "stop", "leave" (the tunnel stays) or "renew"
        self.server = self._control()
        with self.gate._lock:
            self.gate.control = self.server.server_address[1]
            self.gate.keep()

    def end(self, how):
        self.how = self.how or how
        self.over.set()

    def state(self):
        t = self.tunnel
        return {"url": t.url, "note": t.note, "why": t.why, "secret": self.gate.secret, "skew": self.gate.skew, "code": CODE, "pid": os.getpid()}

    def act(self, data):
        what = data.get("do")
        if what == "moved":
            self.tunnel.moved()
        elif what == "poke":
            self.tunnel.poke()
        elif what == "secret":
            self.gate.new_secret()
        elif what == "skew" and isinstance(data.get("ms"), (int, float)):
            self.gate.set_skew(data["ms"])
        elif what in ("stop", "renew"):
            self.end(what)
        return self.state()

    def _control(self):
        """What the agent tells this program. At a port of its own, because the tunnel leads to the other one."""
        main = self

        class Control(http.server.BaseHTTPRequestHandler):
            timeout = 10

            def log_message(self, *a):
                pass

            def do_POST(self):
                if not hmac.compare_digest((self.headers.get(KEY) or "").encode("utf-8"), main.gate.key.encode("ascii")):
                    return self.send_error(403)
                try:
                    data = json.loads(self.rfile.read(min(10000, int(self.headers.get("Content-Length") or 0))).decode("utf-8"))
                    body = json.dumps(main.act(data)).encode("utf-8")
                except (ValueError, AttributeError):
                    return self.send_error(400)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
            daemon_threads = True
        server = Server(("127.0.0.1", 0), Control)
        t = threading.Thread(target=server.serve_forever, name="door-control")
        t.daemon = True
        t.start()
        return server

    def run(self):
        """Until it is told to end. Returns how."""
        gone = 0
        while not self.over.wait(2.0):
            # He was taken to a version without this program. That one opens the way itself, and takes the tunnel over
            gone = 0 if os.path.exists(os.path.abspath(__file__)) else gone + 1
            if gone > 1:
                self.end("leave")
        time.sleep(0.2)                                     # the answer to whoever asked for it
        self.tunnel.stop(stay=self.how != "stop")
        self.tunnel._thread.join(15)
        self.gate.stop()
        if self.how != "renew":
            try:
                os.remove(FILE)
            except OSError:
                pass
        return self.how


def main():
    if not os.path.isdir(_tunnel_file("")):
        os.makedirs(_tunnel_file(""))
    lock = open(_tunnel_file("door.lock"), "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        print("[door] It is running already.")
        return 0
    try:
        port = int(os.environ.get("AGENT_PORT") or 8888)
    except ValueError:
        port = 8888
    door = Main(port)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *a: door.end("stop"))
    print("[door] Open for port %d" % port)
    sys.stdout.flush()
    if door.run() == "renew":
        print("[door] A new version of this program")
        sys.stdout.flush()
        os.execv(sys.executable, [sys.executable, os.path.abspath(__file__)])       # the lock goes with this one
    return 0


if __name__ == "__main__":
    sys.exit(main())
