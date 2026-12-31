#!/usr/bin/env python3
"""The simulator: the page at /sim/ is his normal page, but for a made-up Twisty in a made-up room (virtual.py).

He runs as a second program beside the real one, so one person can drive the real robot while another uses the simulator. Which of them a command
is for never depends on a switch that somebody else could have changed: it is in the address. The server gives the page at /sim/ out with every
address in it below /sim/, and what comes in there only goes to the program made here. When that isn't running it fails; it never goes to the real one.

What belongs to the TX1 and not to a robot (training, people, Wi-Fi, updates, keys) is the same on both pages. Voice is the real robot's.
Each world has a folder of its own, for its map and its chats. The program ends when nobody has used it for a while.

Python 3.6 compatible. Test: test_sim_mode.py
"""
import http.client
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time

import stick_line

ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights")
DIR = os.path.join(ROOT, "sim")
HERE = os.path.dirname(os.path.abspath(__file__))
IDLE_S = 600.0                  # so long without a request, and it ends
START_S = 90.0
FREE_MB = 450                   # it takes about 200; the rest is for the real one
# What he knows about himself when a world is entered: how he is built, where the sensors sit, how strong his arms are
ABOUT_HIM = ("simulator.json", "sensors.json", "lidar.json", "arms.json", "creep.json", "creep_hand.json", "commands.json", "index.json", "models.json")
OURS = re.compile(r"^(?:/video_feed|/api/(?:awareness|sim|world|sensors(?:/picture)?|camera(?:/pair)?|scene_graph|overlay|detect|chat(?:/cancel)?|context/clear|history/clear|"
                  r"map/\w+|robot/\w+|conversations?(?:/[\w./-]*)?))$")
NOT_HERE = {"/api/terminal": "The terminal belongs to the real TX1. Leave Sim for it.", "/api/feedback": "Nothing is learned from the simulator: he only trains on what is true.", "/api/fix": "Nothing is learned from the simulator: he only trains on what is true.",
            "/api/learn": "Nothing is learned from the simulator: he only trains on what is true.", "/api/robot/controller": "The Xbox controller belongs to the real robot.",
            "/api/robot/record": "Drives in the simulator are not recorded: he only trains on what is true."}
# These parts of the answer of /api/status are about a robot, the rest is about the TX1
ABOUT_ROBOT = ("detections", "status", "detector_status", "detector_ok", "camera_ok", "camera_error", "camera_fps", "camera_source", "detect_fps", "overlays",
               "context_messages", "history_messages_used", "history_total", "chat_waiting", "scene_graph", "trt_detector")


def good_world(i):
    return i == "room" or bool(re.match(r"^[\w-]{8,64}$", str(i or "")))


def page(html):
    """His page, for the simulator."""
    for quote in "'\"":
        for path in ("/api/", "/video_feed"):
            html = html.replace(quote + path, quote + "/sim" + path)
    return html.replace("<body", "<body data-sim=\"1\"", 1)


def _free_mb():
    try:
        with open("/proc/meminfo") as f:
            return int(re.search(r"MemAvailable:\s+(\d+)", f.read()).group(1)) // 1024
    except (OSError, IOError, AttributeError):
        return None


class Sim(object):
    def __init__(self, port, worlds=None, things=None):
        """worlds() -> [{"id", "name"}] of his maps. things(id) -> (things, where he stood) on one of them."""
        self.port, self.worlds, self.things = port, worlds or (lambda: []), things
        self._lock = threading.RLock()
        self._proc, self._to, self.error, self._used, self._ready = None, None, "", 0.0, False
        self.world = "room"
        try:
            with open(os.path.join(DIR, "last.json")) as f:
                got = json.load(f).get("world")
            self.world = got if good_world(got) else "room"
        except (OSError, IOError, ValueError, AttributeError):
            pass

    # ------------------------------------------------------------- the program

    def running(self):
        p = self._proc
        return p is not None and p.poll() is None

    def ready(self):
        return self._ready and self.running()

    def ensure(self):
        """Somebody uses it: start it if need be. Returns whether it answers already."""
        self._used = time.monotonic()
        if self.ready():
            return True
        with self._lock:
            if self._proc is not None and not self.running():
                self._died(self._proc)
            if not self.running() and not self.error:
                self._start()
        return False

    def again(self):
        self.error = ""

    def _start(self):
        free = _free_mb()
        if free is not None and free < FREE_MB:
            self.error = "Too little memory is free for the simulator now: %d MB, and it needs %d." % (free, FREE_MB)
            return
        folder = os.path.join(DIR, self.world)
        try:
            if not os.path.isdir(folder):
                os.makedirs(folder)
            for name in ABOUT_HIM:
                if os.path.exists(os.path.join(ROOT, name)):
                    shutil.copyfile(os.path.join(ROOT, name), os.path.join(folder, name))
            if self.world != "room" and not os.path.exists(os.path.join(folder, "world.json")):
                things, begin = self.things(self.world)
                with open(os.path.join(folder, "world.json"), "w", encoding="utf-8") as f:
                    json.dump({"things": things, "begin": begin, "at": None}, f)
            with open(os.path.join(DIR, "last.json"), "w") as f:
                json.dump({"world": self.world}, f)
            s = socket.socket()
            s.bind(("127.0.0.1", 0))
            self._to = s.getsockname()[1]
            s.close()
            env = dict(os.environ, AGENT_WEIGHTS_ROOT=folder, AGENT_PORT=str(self._to), AGENT_SIM_FROM=str(self.port), AGENT_SIM_REAL=ROOT, AGENT_CAN_UPDATE="0", AGENT_SPEECH="0", PYTHONUNBUFFERED="1")
            for k in ("ROBOT_PORT", "LIDAR_PORT", "AGENT_TRAINING_QUEUE_PATH", "AGENT_REVIEW_QUEUE_DIR", "AGENT_CUSTOM_CLASSES_PATH"):
                env.pop(k, None)
            log = open(os.path.join(DIR, "log.txt"), "wb")
            try:
                self._proc = subprocess.Popen([sys.executable, os.path.join(HERE, "virtual.py")], env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, cwd=HERE)
            finally:
                log.close()
        except Exception as e:
            self.error = "The simulator can't start: %s" % str(e)[:150]
            return
        self._ready = False
        t = threading.Thread(target=self._watch, args=(self._proc,), name="simulator")
        t.daemon = True
        t.start()

    def _watch(self, proc):
        began = time.monotonic()
        while proc.poll() is None:
            if not self._ready:
                try:
                    self._ask("GET", "/api/world", timeout=2)
                    self._ready = True
                except (OSError, http.client.HTTPException, ValueError):
                    if time.monotonic() - began > START_S:
                        self.error = "The simulator did not start in %d seconds." % START_S
                        break
            elif time.monotonic() - self._used > IDLE_S:
                break
            time.sleep(0.3 if not self._ready else 1.0)
        else:
            self._died(proc)
            return
        with self._lock:                        # not used any more, or it didn't come up
            if self._proc is proc:
                self._proc, self._ready = None, False
        self._end(proc)

    def _died(self, proc):
        """It ended by itself. It isn't started again before somebody opens the page anew."""
        with self._lock:
            if self._proc is proc:
                self._proc, self._ready = None, False
                self.error = "The simulator stopped: %s" % (self._last_words() or "it gave no reason")

    @staticmethod
    def _last_words():
        try:
            with open(os.path.join(DIR, "log.txt"), "rb") as f:
                lines = [l for l in f.read()[-4000:].decode("utf-8", "replace").splitlines() if l.strip()]
            return lines[-1][:200] if lines else ""
        except (OSError, IOError):
            return ""

    @staticmethod
    def _end(proc):
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)

    def stop(self):
        with self._lock:
            proc, self._proc, self._ready = self._proc, None, False
        self._end(proc)

    def enter(self, world):
        """Another world. Returns None or why not."""
        if not good_world(world) or world != "room" and world not in [w["id"] for w in self.worlds()]:
            return "There is no such world."
        self.stop()
        with self._lock:
            self.world, self.error = world, ""
        self.ensure()
        return None

    # ------------------------------------------------------------- the way there

    def _ask(self, how, path, body=None, timeout=20):
        con = http.client.HTTPConnection("127.0.0.1", self._to, timeout=timeout)
        try:
            con.request(how, path, body, {"Content-Type": "application/json"} if body is not None else {})
            return json.loads(con.getresponse().read().decode("utf-8"))
        finally:
            con.close()

    def words(self):
        """What the page shows about the world itself."""
        out = {"ok": True}
        if self.ready():
            try:
                out = self._ask("GET", "/api/world", timeout=3)
            except (OSError, http.client.HTTPException, ValueError):
                pass
        return dict(out, world=self.world, worlds=[{"id": "room", "name": "Made-up room"}] + self.worlds())

    def status(self, real):
        """The answer of /api/status for the page of the simulator."""
        out = dict(real, sim=True)
        for k in ABOUT_ROBOT:
            out.pop(k, None)
        got = self._ask("GET", "/api/status", timeout=8)
        out.update((k, v) for k, v in got.items() if k in ABOUT_ROBOT or k.startswith("conversation") or k.startswith("active_conv"))
        return out

    def forward(self, handler, path, body):
        """Hand a request on, and its answer back as it comes: the camera's never ends."""
        con = http.client.HTTPConnection("127.0.0.1", self._to, timeout=200)
        started = False
        try:
            head = dict((k, handler.headers[k]) for k in ("Content-Type", "X-Map") if handler.headers.get(k))
            con.request(handler.command, path, body if handler.command == "POST" else None, head)
            res = con.getresponse()
            handler.send_response(res.status)
            started = True
            size = res.getheader("Content-Length")
            for k in ("Content-Type", "Content-Length", "Content-Disposition", "Cache-Control"):
                if res.getheader(k):
                    handler.send_header(k, res.getheader(k))
            if size is None:
                handler.send_header("Connection", "close")
                handler.close_connection = True
            handler.end_headers()
            while True:
                data = res.read1(65536) if size is None else res.read(65536)
                if not data:
                    break
                handler.wfile.write(data)
                self._used = time.monotonic()
        except (OSError, http.client.HTTPException) as e:
            if started:
                handler.close_connection = True
            else:
                handler._json({"ok": False, "error": "The simulator doesn't answer: %s" % str(e)[:80]}, 503)
        finally:
            con.close()


WAIT = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Simulator</title>%s</head>
<body style="background:#0d0f12;color:#e8e8e8;font-family:sans-serif;padding:24px;text-align:center"><h2>%s</h2><p>%s</p>
<p><a href="/" style="color:#8ab4ff">Back to the real robot</a></p></body></html>"""

SIM = None


def serve(handler):
    """Answer a request below /sim/. True: done. False: it is about the TX1, so it goes on as if it had come without /sim."""
    path, _, query = handler.path[len("/sim"):].partition("?")
    if path == "":
        handler.send_response(302)
        handler.send_header("Location", "/sim/")
        handler.send_header("Content-Length", "0")
        handler.end_headers()
        return True
    if SIM is None:
        handler._json({"ok": False, "error": "He is still starting."}, 503)
        return True
    if path == "/" and handler.command == "GET":
        SIM.again()
        up = SIM.ensure()
        import agent_server
        if up:
            handler._send_html(page(agent_server.load_web_ui()))
        elif SIM.error:
            handler._send_html(WAIT % ("", "The simulator is not running", SIM.error.replace("<", "&lt;")))
        else:
            handler._send_html(WAIT % ('<meta http-equiv="refresh" content="2">', "Starting the simulator...", "This takes about half a minute. The real robot is not affected."))
        return True
    if handler.command == "POST" and path in NOT_HERE:
        handler.rfile.read(int(handler.headers.get("Content-Length") or 0))
        handler._json({"ok": False, "error": NOT_HERE[path]})
        return True
    up = SIM.ensure()
    if path == "/api/status":
        import agent_server
        try:
            if not up:
                raise OSError("not up")
            handler._json(SIM.status(agent_server.status()))
        except (OSError, http.client.HTTPException, ValueError):
            handler._json({"ok": False, "error": SIM.error or "The simulator is starting."}, 503)
        return True
    if path == "/api/robot/stick" and up and stick_line.wanted(handler):
        def do(what, said):
            SIM.ensure()
            try:
                return SIM._ask("POST", "/api/robot/" + what, json.dumps(said), timeout=4)
            except (OSError, http.client.HTTPException, ValueError):
                return {"ok": False, "error": "The simulator doesn't answer."}
        stick_line.serve(handler, do)
        return True
    if not OURS.match(path):
        handler.path = handler.path[len("/sim"):]
        return False
    body = handler.rfile.read(int(handler.headers.get("Content-Length") or 0)) if handler.command == "POST" else None
    if path == "/api/world":
        why = None
        if body is not None:
            try:
                data = json.loads(body.decode("utf-8"))
            except ValueError:
                data = {}
            if "json" not in (handler.headers.get("Content-Type") or ""):
                why = "JSON only"
            elif isinstance(data, dict) and data.get("to"):
                why = SIM.enter(str(data["to"]))
            elif up:
                try:
                    why = SIM._ask("POST", path, json.dumps(data)).get("error")
                except (OSError, http.client.HTTPException, ValueError):
                    why = "The simulator doesn't answer."
        handler._json(dict(SIM.words(), **({"ok": False, "error": why} if why else {})))
        return True
    if not up:
        handler._json({"ok": False, "error": SIM.error or "The simulator is starting."}, 503)
        return True
    if path == "/api/chat":
        import agent_server
        agent_server.note_user_input(path)          # training makes room for the answer, as always
    SIM.forward(handler, handler.path[len("/sim"):], body)
    return True


def start(port, worlds=None, things=None):
    global SIM
    SIM = Sim(port, worlds, things)
    return SIM


def stop():
    if SIM is not None:
        SIM.stop()
