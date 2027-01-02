#!/usr/bin/env python3
"""
TX1 local agent web UI + API on port 8888.

  GET  /              mobile-friendly dark UI (camera left, chat right)
  GET  /video_feed    MJPEG stream
  GET  /api/status    camera, VLM/LLM health, indices, active overlays
  POST /api/chat      local indexed-weights VLM/LLM; Grok/Claude only if explicit
  POST /api/overlay   set or clear live SVG video overlays
  POST /api/feedback  save good / bad ratings (never calls Grok/Claude)
  POST /api/fix       explicit Grok/Claude fix of the output or the index model
  POST /api/index     switch active index or add a new one
  POST /api/models    save the Grok / Claude model picks (never calls them)
  POST /api/poweroff  the same, then switch the TX1 off
  POST /api/sleep     {on}: put him to sleep or wake him, see rest.py
  POST /api/reboot    the same, then restart the TX1
  POST /api/restart   the same, then restart the base controller and the agent; the TX1 stays on
  POST /api/shutdown  Exit button: cancel training, stop llama-server, release camera, exit
  GET  /api/conversations        list saved conversations (newest first)
  GET  /api/conversation[?id=]   full saved conversation (default: active)
  POST /api/conversations/new|select|rename|delete   manage saved conversations
  GET  /api/people          who he knows, and the faces he saw lately; POST adds, names and removes (faces.py)
  GET  /api/robot/status    robot base link, telemetry, and why it cannot move
  POST /api/robot/estop|clear_estop|arm|disarm|move|arms|halt|resume|record|arm_power|dial|controller   (see robot_service.py)

Python 3.6 compatible (no ThreadingHTTPServer).
"""
import math
import os
import re
import shutil
import sys
import json
import signal
import time
import socket
import subprocess
import socketserver
import tempfile
import threading
import traceback
from urllib.parse import parse_qs, unquote, urlparse
from http.server import HTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import weight_index
import xbox_link
import lora_trainer
import agent_router
import api_use
import local_agent
import lookups
import people_track
import stitch
import chat_turns
import conversation_store
import creep
import camera_set
import camera_stream
import exam
import experts
import guest_chat
import idle_learning
import meaning
import drives as drive_space
import memory_use
import methods
import training_sets
import web_trainer
import vision_detector
import review_queue
import trt_detector
import custom_classes
import scene_graph
import drive_recorder
import bag
import brake_ear
import brake_sound
import motion_priority
import music
import music_find
import not_yet
import performance
import scheduler
import pc_train
import practice
import study_log
import terminal
import robot_language
import robot_service
import seek
import sim_mode
import simulator
import awareness
import relief
import rest
import around
import depth
import rs_reset
import drive_to
import map_msgs
import timers
import map_share
import robolink
import robolink_door
import wifi
import faces
import gyro
import lidar
import listen_in
import maps
import sensors
import alive
import planner
import speech
import stick_line
import voice
import voice_log
import update

PORT = int(os.environ.get("AGENT_PORT", "8888"))
MODEL_LABEL = os.environ.get("AGENT_MODEL_LABEL", "SmolVLM-500M" if agent_router.VLM_MODE else "Qwen-0.5B")

VISION = None
HISTORY = []
HISTORY_LOCK = threading.Lock()
HISTORY_MAX = 200
LAST_CONTEXT = {"context_messages": 0, "history_messages_used": 0}
# questions for the camera that looks backward
UPWARD = re.compile(r"\b(?:face|upper|top|third|upward) (?:facing )?camera\b", re.I)
DOWNWARD = re.compile(r"\b(?:floor|ground|main) (?:facing )?camera\b|\b(?:on|at) the (?:floor|ground)\b", re.I)
BEHIND = re.compile(r"\b(?:behind (?:you|him|twisty)|in back of (?:you|him)|(?:back|rear|native|built-?in|second|backward) (?:facing )?camera)\b", re.I)
BACKWARD = re.compile(r"\b(?:behind (?:you|him|twisty)|in back of (?:you|him)|(?:back|rear|backward) (?:facing )?camera)\b", re.I)
SENSORS = re.compile(r"^(?:(?:hey |ok )?twisty,? )?(?:what|which) (?:sensors?|cameras?)(?: and (?:sensors?|cameras?))? (?:do|can|are|does)\b[a-z ]*\??$", re.I)
OVERLAYS = []
OVERLAY_LOCK = threading.Lock()
# So long a mark stays on the picture: the dashed box where he looked closer, and what he drew. Later he or the thing may have moved
ZOOM_SHOWN_S, MARKS_SHOWN_S = 10.0, 60.0
MARKED_AT = [0.0]
SCENE_GRAPH = scene_graph.SceneGraph()
PERCEPTION_STOP = threading.Event()
PERCEPTION_THREAD = [None]
SERVER = None
SHUTTING_DOWN = threading.Event()


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


WEB_UI_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web_ui.html")
WEB_UI_MISSING = (
    "<!DOCTYPE html><html><head><meta charset='utf-8'><title>TX1 Local Agent</title></head>"
    "<body style='background:#0d0f12;color:#e8e8e8;font-family:sans-serif;padding:20px'>"
    "<h2>Web UI file missing</h2><p>jetson-native/web_ui.html could not be read. "
    "Run <code>git pull</code> in the repo, then refresh this page. The agent itself keeps running.</p>"
    "</body></html>"
)


def load_web_ui():
    """Read web_ui.html from disk on every call so UI updates need only git pull + refresh."""
    try:
        with open(WEB_UI_PATH, "r", encoding="utf-8") as f:
            return f.read()
    except (IOError, OSError, UnicodeDecodeError) as e:
        print("web UI load failed: %s" % e)
        return WEB_UI_MISSING


# Loaded once at import for callers/tests that read agent_server.HTML;
# GET / re-reads the file on every request.
HTML = load_web_ui()


def _json_body(handler):
    length = int(handler.headers.get("Content-Length") or 0)
    if length <= 0:
        return {}
    raw = handler.rfile.read(length)
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def set_overlays(items, camera=""):
    """camera: whose picture they were drawn for, "" for the main one, "third" for the front one beside it."""
    norm = []
    if isinstance(items, list):
        for it in items:
            n = agent_router._normalize_overlay_item(it)
            if n is not None:
                norm.append(dict(n, camera="third") if camera == "third" or it.get("camera") == "third" else n)
    with OVERLAY_LOCK:
        OVERLAYS[:] = norm
        MARKED_AT[0] = time.monotonic()
        return list(OVERLAYS)


def get_overlays():
    with OVERLAY_LOCK:
        age = time.monotonic() - MARKED_AT[0]
        OVERLAYS[:] = [o for o in OVERLAYS if age < (ZOOM_SHOWN_S if o.get("dashed") else MARKS_SHOWN_S)]
        return list(OVERLAYS)



# The page asks for /api/robot/status every second and gives up after 4 s. Building it can wait on the SSD,
# the recorder or the map, so a thread keeps a copy and the request only returns that copy.
# Each part is gathered with a time limit; if one stalls, the keeper reuses its last good value instead of freezing.
_ROBOT_STATUS = {"at": 0.0, "out": None, "parts": {}, "said": 0.0}
_ROBOT_STATUS_LOCK = threading.Lock()
_ROBOT_STATUS_THREAD = [None]
STATUS_PART_TIMEOUT_S = 0.5
_STATUS_PARTS = {}
_STATUS_PARTS_LOCK = threading.Lock()


def _gather_part(name, fn, default, timeout_s=None):
    """Run one status part with a bounded timeout; reuse its last good value if slow or still in flight."""
    limit = STATUS_PART_TIMEOUT_S if timeout_s is None else float(timeout_s)
    t0 = time.monotonic()
    with _STATUS_PARTS_LOCK:
        st = _STATUS_PARTS.get(name)
        if st is None:
            st = {"has": False, "val": default, "busy": False, "done": threading.Event(), "said": 0.0}
            _STATUS_PARTS[name] = st
        already_busy = st["busy"]
        if not already_busy:
            st["busy"] = True
            st["done"] = threading.Event()
        done_ev = st["done"]

    if not already_busy:
        def _work():
            try:
                res = fn()
                with _STATUS_PARTS_LOCK:
                    st["val"] = res
                    st["has"] = True
            except Exception:
                pass
            finally:
                with _STATUS_PARTS_LOCK:
                    st["busy"] = False
                    done_ev.set()
        threading.Thread(target=_work, name="status-" + name, daemon=True).start()

    finished = done_ev.wait(limit)
    elapsed = time.monotonic() - t0
    with _STATUS_PARTS_LOCK:
        val = st["val"] if st["has"] else default
        if not finished:
            now = time.monotonic()
            if now - st["said"] > 5.0:
                st["said"] = now
                performance.event("status part %s timed out after %.1f s" % (name, limit), waited="reused last value")
    return val, elapsed


def build_robot_status():
    """The robot status the page shows. Each part has a time limit so one slow part cannot freeze the keeper."""
    parts = {}
    svc = robot_service.SERVICE
    if svc:
        got, parts["robot"] = _gather_part("robot", svc.status, {"ok": True, "link": "starting", "fresh": False, "stat": None})
        out = dict(got)
    else:
        out = {"ok": False, "link": "disabled"}
        parts["robot"] = 0.0
    if svc and brake_ear.EAR:
        out["brake"], parts["brake"] = _gather_part("brake", brake_ear.EAR.state, None)
    else:
        parts["brake"] = 0.0
    if svc:
        stat_val, pad_val = out.get("stat"), out.pop("pad", None)
        out["controllers"], parts["controllers"] = _gather_part(
            "controllers", lambda: xbox_link.LINK.status(stat_val, pad_val), None)
    else:
        parts["controllers"] = 0.0
    out["map_msg"], parts["map"] = _gather_part(
        "map", lambda: map_msgs.gather(drive_to.DRIVE, around.AROUND, awareness.MAP), None)
    def _plan_part():
        d = drive_to.DRIVE
        return d.show().get("plan") if d is not None and d.state == "looking" else None
    out["plan"], parts["plan"] = _gather_part("plan", _plan_part, None)
    out["front_camera"], parts["front_camera"] = _gather_part("front_camera", rs_reset.status, None)
    out["relief"] = relief.GATE.status()       # kept by relief's own watch; waits for nothing
    return out, parts


def _keep_robot_status():
    while not SHUTTING_DOWN.is_set():
        began = time.monotonic()
        try:
            out, parts = build_robot_status()
            with _ROBOT_STATUS_LOCK:
                _ROBOT_STATUS["out"] = out
                _ROBOT_STATUS["at"] = time.monotonic()
                _ROBOT_STATUS["parts"] = parts
            took = time.monotonic() - began
            if took > 1.0:
                slow = ", ".join("%s %.1f s" % (k, v) for k, v in sorted(parts.items(), key=lambda kv: -kv[1]) if v >= 0.05)
                performance.event("status took %.1f s to gather" % took, waited=slow or "unknown")
        except Exception as e:
            print("[status] %s" % e)
        SHUTTING_DOWN.wait(0.25)


def start_robot_status_keeper():
    xbox_link.LINK.start()
    if _ROBOT_STATUS_THREAD[0] is None:
        t = threading.Thread(target=_keep_robot_status, name="robot-status", daemon=True)
        _ROBOT_STATUS_THREAD[0] = t
        t.start()


def robot_status_snapshot():
    """The latest saved status, without waiting for the SSD, the recorder or the map."""
    start_robot_status_keeper()
    with _ROBOT_STATUS_LOCK:
        out = _ROBOT_STATUS["out"]
        at = _ROBOT_STATUS["at"]
    if out is None:
        return {"ok": True, "link": "starting", "fresh": False, "stat": None, "status_age": 0.0}
    age = max(0.0, time.monotonic() - at)
    if age > 1.0 and time.monotonic() - _ROBOT_STATUS["said"] > 5.0:
        _ROBOT_STATUS["said"] = time.monotonic()
        performance.event("status copy is %.1f s old" % age, waited="the status keeper is still gathering")
    snap = dict(out)
    snap["status_age"] = round(age, 1)
    return snap

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, body):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        self.send_header("Pragma", "no-cache")
        self.send_header("Expires", "0")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        try:
            text = json.dumps(obj, allow_nan=False)
        except ValueError:                      # no browser can read NaN, and one such number would hide everything else
            text = json.dumps(json.loads(json.dumps(obj), parse_constant=lambda c: None))
        self._send(code, text, "application/json")

    def do_GET(self):
        if re.match(r"/sim(?:[/?]|$)", self.path) and sim_mode.serve(self):
            return
        path = self.path.split("?", 1)[0]
        if path.startswith("/_robolink/"):
            robolink.answer(self)
            return
        if path in ("/", "/index.html"):
            update.page_open(True)
            self._send_html(load_web_ui())
            return
        if path == "/video_feed":
            self._stream("second" if "second" in self.path else "third" if "third" in self.path else None)
            return
        if path == "/api/routines":
            self._json(timers.listing())
            return
        if path == "/api/train/status":
            job = None
            if "?" in self.path:
                q = parse_qs(self.path.split("?", 1)[1])
                job = (q.get("job") or [None])[0]
            self._json(lora_trainer.job_status(job))
            return
        if path == "/api/status":
            self._json(status())
            return
        if path == "/api/sim":
            self._json(simulator.request())
            return
        if path == "/api/world" and "virtual" in sys.modules:       # only in the simulator, see sim_mode.py
            self._json(sys.modules["virtual"].request())
            return
        if path == "/api/sensors":
            self._json(sensors.SENSORS.request() if sensors.SENSORS else {"ok": False, "error": "He is still starting."})
            return
        if path == "/api/log":
            body = alive.log()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="twisty-log-%s.zip"' % time.strftime("%Y%m%d-%H%M"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/brakes":
            self._json(dict(brake_sound.RECORDER.state(), brake=brake_ear.EAR.state()) if brake_sound.RECORDER else {"ok": False, "error": "He is still starting."})
            return
        if path == "/api/brakes/now":           # asked several times a second while somebody drives
            self._json({"ok": brake_ear.EAR is not None, "brake": brake_ear.EAR.state() if brake_ear.EAR else None})
            return
        if path == "/api/brakes/file":
            body = brake_sound.RECORDER.zip() if brake_sound.RECORDER else None
            if body is None:
                self._json({"ok": False, "error": "There is no finished recording."}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="twisty-brakes-%s.zip"' % time.strftime("%Y%m%d-%H%M"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/alive":
            self._json(alive.state())
            return
        if path == "/api/sensors/picture":
            jpg = _robolink_frame(parse_qs(urlparse(self.path).query).get("id", [""])[0], 480)
            if jpg:
                self._send(200, jpg, "image/jpeg")
            else:
                self._json({"ok": False, "error": "no picture"}, 404)
            return
        if path == "/api/awareness":
            self._json(his_map())
            return
        if path == "/api/map/raw":
            st = awareness.MAP.stitch if awareness.MAP else None
            if st is None or not st.views:
                self._json({"ok": False, "error": "There are no photos on this map yet."}, 404)
                return
            body = awareness.MAP.raw_file()
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Disposition", 'attachment; filename="twisty-map-%s.zip"' % time.strftime("%Y%m%d-%H%M"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path in ("/api/map/shape", "/api/map/photos"):
            with relief.RELIEF.lock:
                data = (relief.RELIEF.files.get("fresh" if "fresh" in self.path else "whole") or (None, None))[path != "/api/map/shape"]
            if data is None:
                self._json({"ok": False, "error": "There is nothing yet."}, 404)
            else:
                self._send(200, data, "application/octet-stream" if path == "/api/map/shape" else "image/jpeg")
            return
        if path in ("/api/map/floor", "/api/map/points", "/api/map/solid", "/api/map/laser", "/api/map/eye"):
            st = awareness.MAP.stitch if awareness.MAP else None
            if path == "/api/map/eye":
                back = "back" in self.path
                # The page asks for each camera by itself, all with the same t: then their pictures are from the same moment
                got = VISION.same_moment("third" if "face" in self.path else "second" if back else "", parse_qs(urlparse(self.path).query).get("t", [""])[0]) if VISION else None
                img = vision_detector.small_jpeg(got[1], 320, 60) if got else None
            elif path == "/api/map/solid":
                self._json(awareness.MAP.solid.picture() if awareness.MAP else {"v": 0, "cell": 0.1, "at": []})
                return
            elif path == "/api/map/laser":
                self._json(awareness.MAP.votes.picture() if awareness.MAP else {"v": 0, "cell": 0.1, "cubes": []})
                return
            elif path == "/api/map/points":
                v, dots = st.cloud() if st else (0, [])
                self._json({"v": v, "dots": dots})
                return
            else:
                pic = (st.drawn() if awareness.MAP.draws else st.picture()) if st else None
                img = pic[1] if pic else None
            if img is None:
                self._json({"ok": False, "error": "There is no picture."}, 404)
            else:
                self._send(200, img, "image/jpeg")
            return
        if path == "/api/robolink":
            self._json(robolink.state())
            return
        if path == "/api/wifi":
            self._json(wifi.WIFI.state())
            return
        if path == "/api/robot/stick":
            self._stick_line()
            return
        if path == "/api/robot/log":
            svc = robot_service.SERVICE
            self._json(svc.wheel_log() if svc else {"ok": False, "error": "The robot base is turned off."})
            return
        if path == "/api/music":
            self._json(music.MUSIC.state() if music.MUSIC else {"songs": [], "lists": [], "queue": [], "note": "It is not running."})
            return
        if path == "/api/lookups":
            self._json(lookups.state())
            return
        if path == "/api/scheduler":
            self._json(scheduler.setting())
            return
        if path == "/api/performance":
            q = parse_qs(self.path.partition("?")[2])
            after = (q.get("after") or [""])[0]
            if after and (len(after) > 12 or not after.isdigit()):
                self._json({"ok": False, "error": "after must be a sample number"}, 400)
                return
            self._json(performance.view(int(after) if after else None, (q.get("session") or [None])[0]))
            return
        if path == "/api/follow":
            self._json(people_track.FOLLOW.state() if people_track.FOLLOW else {"ok": True, "on": False, "last": ""})
            return
        if path == "/api/follow/picture":       # what he sees now, or a photo of one of his questions
            q, f = parse_qs(urlparse(self.path).query), people_track.FOLLOW
            n = q.get("n", ["0"])[0]
            img = None if f is None else f.photo(q["q"][0], int(n) if n.isdigit() else 0) if q.get("q") else f.picture()
            if img is None:
                self._json({"ok": False, "error": "picture not found"}, 404)
            else:
                self._send(200, img, "image/jpeg")
            return
        if path == "/api/people":
            self._json(faces.PEOPLE.state() if faces.PEOPLE else {"ok": False, "error": "It is not running."})
            return
        if path == "/api/people/picture":
            q = parse_qs(urlparse(self.path).query)
            img = faces.PEOPLE.image(q.get("id", [""])[0], q.get("p", [""])[0], q.get("face", [""])[0]) if faces.PEOPLE else None
            if img is None:
                self._json({"ok": False, "error": "picture not found"}, 404)
            else:
                self._send(200, img, "image/jpeg")
            return
        if path == "/api/update":
            checking = parse_qs(urlparse(self.path).query).get("check")
            try:
                out = update.check_answer(checking[0]) if checking else update.status()
            except Exception as e:
                traceback.print_exc()
                out = update.check_failed("Something went wrong on the robot (%s). His log has the details." % e.__class__.__name__)
            self._json(out)
            return
        if path == "/api/drives":
            rec = drive_recorder.RECORDER
            drives = rec.list() if rec else []
            out = {"ok": True, "version": drive_recorder.DriveRecorder.version(drives), "test": rec.status()["test"] if rec else None, "goals": rec.status()["goals"] if rec else "", "learned": rec.status()["learned"] if rec else False}
            if rec:
                out.update(shortest=rec.shortest(), short=[n for g in rec.short_ones() for n in g], short_drives=len(rec.short_ones()))
            if parse_qs(urlparse(self.path).query).get("have", [""])[0] != out["version"]:      # the page asks every 3 seconds
                out["drives"] = drives
            self._json(out)
            return
        if path == "/api/memory":
            self._json(dict(memory_use.look(), drives=drive_space.look(memory_use._data())))
            return
        if path == "/api/train/study":
            m = re.search(r"days=(\d{1,4})", self.path)
            self._json(study_log.summary(int(m.group(1)) if m else 0))
            return
        if path == "/api/train/exam":
            self._json(exam.results())
            return
        if path == "/api/train/experts":
            self._json(experts.shown())
            return
        if path == "/api/train/methods":
            self._json(methods.results())
            return
        if path == "/api/train/report":
            body = json.dumps(methods.report(), indent=1).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Disposition", 'attachment; filename="twisty-training-%s.json"' % time.strftime("%Y%m%d"))
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if path == "/api/train/history":
            self._json({"ok": True, "jobs": lora_trainer.history_for_page()})
            return
        if path == "/api/camera_set":
            self._json(camera_set.SET.status() if camera_set.SET else {"ok": False, "error": "It is not running."})
            return
        if path == "/api/bags":
            self._json({"ok": True, "bags": bag.listed(), "small": bag.SHRINK.state() if bag.SHRINK is not None else None, "note": bag.BAG.note if bag.BAG is not None else "It is turned off."})
            return
        if path == "/api/bags/file":
            name = parse_qs(urlparse(self.path).query).get("id", [""])[0]
            small = bag.part(name)
            if small:
                self.send_response(200)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Length", str(os.path.getsize(small)))
                self.send_header("Content-Disposition", 'attachment; filename="%s"' % name)
                self.end_headers()
                try:
                    with open(small, "rb") as f:
                        shutil.copyfileobj(f, self.wfile)
                except (BrokenPipeError, ConnectionResetError, socket.error):
                    self.close_connection = True
                return
            if name not in bag.names() or bag.BAG is not None and name == bag.BAG.name:
                self._json({"ok": False, "error": "There is no such recording."}, 404)
                return
            self.send_response(200)
            self.send_header("Content-Type", "application/x-tar")
            self.send_header("Content-Disposition", 'attachment; filename="twisty-drive-%s.tar"' % name)
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True
            try:
                bag.send(name, self.wfile)
            except (BrokenPipeError, ConnectionResetError, socket.error):
                pass
            return
        if path == "/api/drives/rows":
            rec = drive_recorder.RECORDER
            rows = rec.rows(parse_qs(urlparse(self.path).query).get("id", [""])[0]) if rec else None
            self._json({"ok": rows is not None, "rows": rows or {}})
            return
        if path == "/api/drives/frame":
            rec, q = drive_recorder.RECORDER, parse_qs(urlparse(self.path).query)
            img = rec.frame(q.get("id", [""])[0], q.get("f", [""])[0]) if rec else None
            if img is None:
                self._json({"ok": False, "error": "frame not found"}, 404)
            else:
                self._send(200, img, "image/jpeg")
            return
        if path == "/api/camera/pair":
            q = parse_qs(urlparse(self.path).query)
            both = _camera_pair(q.get("top", [""])[0], q.get("after", [""])[0])
            if both:
                self._send(200, both, "application/octet-stream")
            else:
                self._json({"ok": False, "error": "One of the two cameras gives no picture."}, 404)
            return
        if path == "/api/camera":
            second = VISION.second if VISION else None
            third = VISION.third if VISION else None
            self._json(dict(VISION.cameras() if VISION else {"cameras": [], "camera": None}, second=second.state() if second else None, third=dict(third.state(), why=sensors.SENSORS.face_place()[1] if sensors.SENSORS and third.frame() is not None else None) if third else None, unused=vision_detector.unused()))
            return
        if path == "/api/commands":
            lis = speech.LISTENER
            self._json({"wake": lis.wake if lis else speech.WAKE, "mic": lis.mic if lis else None, "take": robot_language.TAKE[0], "help": robot_language.HELP,
                        "custom": [{"say": k, "do": v} for k, v in sorted(robot_language.CUSTOM.items())]})
            return
        if path == "/api/ears/line":
            if stick_line.wanted(self):
                listen_in.line(self)
            else:
                self._json({"ok": False, "error": "This is the line of his microphone."}, 400)
            return
        if path == "/api/ears":
            self._ears()
            return
        if path == "/api/speech/status":
            self._json(dict(speech.LISTENER.status() if speech.LISTENER else {"on": False, "mic": None}, voice=voice.VOICE.state() if voice.VOICE else None))
            return
        if path == "/api/speech/log":
            log = speech.LISTENER.record if speech.LISTENER else None
            if "text" in parse_qs(urlparse(self.path).query, keep_blank_values=True):
                body = (log.text() if log else "").encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/plain; charset=utf-8")
                self.send_header("Content-Disposition", 'attachment; filename="twisty-voice-log-%s.txt"' % time.strftime("%Y%m%d-%H%M"))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._json({"ok": log is not None, "rows": log.rows() if log else [], "error": log.error if log else "Speech is not running.", "words": voice_log.WORDS, "not_his": voice_log.NOT_HIS})
            return
        if path == "/api/robot/status":
            began = time.monotonic()
            out = robot_status_snapshot()
            took = time.monotonic() - began
            if took > 1.0:
                performance.event("status reply took %.1f s" % took, waited="serving the saved status")
            self._json(out)
            return
        if path == "/api/scene_graph":
            snap = SCENE_GRAPH.snapshot()
            try:
                snap["daemon"] = trt_detector.daemon_status()
            except Exception:
                snap["daemon"] = {"running": False, "mode": "unavailable"}
            snap["summary"] = SCENE_GRAPH.prompt_summary()
            self._json(snap)
            return
        if path == "/api/review-queue":
            self._json(review_queue.list_items())
            return
        if path == "/api/custom-classes":
            classes = custom_classes.list_classes()
            self._json({"ok": True, "classes": classes, "count": len(classes),
                        "max_classes": custom_classes.max_classes(),
                        "threshold": custom_classes.default_threshold()})
            return
        if path.startswith("/api/review-queue/") and path.endswith("/image"):
            item_id = path[len("/api/review-queue/"):-len("/image")].strip("/")
            img = review_queue.get_image_bytes(item_id)
            if not img:
                self._json({"ok": False, "error": "review item not found"}, 404)
                return
            self._send(200, img, "image/jpeg")
            return
        if path == "/api/keys":
            self._json(agent_router.keys_status())
            return
        if path == "/api/lessons":
            self._json(practice.status())
            return
        if path == "/api/topics":
            q = parse_qs(self.path.partition("?")[2])
            self._json(experts.topics(q.get("prompt", [""])[0][:2000], q.get("index", [None])[0]))
            return
        if path == "/api/api_use":
            self._json({"ok": True, "sent": api_use.recent()})
            return
        if path == "/api/indices":
            self._json({"indices": index_summaries()})
            return
        if path == "/api/conversations":
            self._json({
                "ok": True,
                "active_id": conversation_store.active_id(),
                "conversations": conversation_store.list_conversations(),
            })
            return
        if path == "/api/conversation" or path.startswith("/api/conversations/"):
            cid = None
            if path.startswith("/api/conversations/"):
                cid = path[len("/api/conversations/"):].strip("/") or None
            elif "?" in self.path:
                q = parse_qs(self.path.split("?", 1)[1])
                cid = (q.get("id") or [None])[0]
                if cid:
                    cid = unquote(cid)
            if cid in ("new", "select", "rename", "delete"):
                self._json({"ok": False, "error": "use POST"}, 405)
                return
            conv = conversation_store.resolve(cid)
            if conv is None:
                self._json({"ok": False, "error": "conversation not found"}, 404)
                return
            self._json({"ok": True, "active_id": conversation_store.active_id(), "conversation": conv})
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        if re.match(r"/sim(?:[/?]|$)", self.path) and sim_mode.serve(self):
            return
        path = self.path.split("?", 1)[0]
        if path == "/api/music/upload":     # the body is the song itself
            self._song()
            return
        if path == "/api/map/raw":          # the body is a file with the photos of a map
            self._map_file()
            return
        if path.startswith("/_robolink/"):
            robolink.answer(self)
            return
        if path == "/api/pc/talk":          # the PC that trains for him, see pc_train.py
            self._pc_talk()
            return
        data = _json_body(self)
        if path == "/api/routines":
            # A JSON content type cannot be sent cross-site without a preflight, so other web pages cannot add routines.
            if "application/json" not in (self.headers.get("Content-Type") or "").lower():
                self._json({"ok": False, "error": "Content-Type must be application/json"}, 415)
            else:
                self._json(timers.change(data if isinstance(data, dict) else {}))
            return
        # Robot commands come first: note_user_input() can wait seconds for training to yield.
        if path.startswith("/api/robot/"):
            self._robot(path[len("/api/robot/"):], data)
            return
        if path == "/api/world" and "virtual" in sys.modules:
            self._json(sys.modules["virtual"].request(data))
            return
        if path == "/api/sim":              # his measurements; never moves the robot
            self._json(simulator.request(data))
            return
        if path == "/api/awareness":        # his map; "look", "restitch" and "names" are the only things here that ask an API
            self._json(his_map(data))
            return
        if path == "/api/robolink":
            why = robolink.act(data) if "application/json" in (self.headers.get("Content-Type") or "") else "Content-Type must be application/json"
            self._json(dict(robolink.state(), **({"ok": False, "error": why} if why else {})))
            return
        if path == "/api/terminal":
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                self._json({"ok": False, "error": "JSON only"}, 415)
            elif self.headers.get(robolink.THROUGH) or os.environ.get("AGENT_SIM_FROM"):
                self._json({"ok": False, "error": "The terminal only opens on the network at home, not through Robolink or in Sim."}, 403)
            else:
                self._json(terminal.TERMINAL.act(data))
            return
        if path == "/api/wifi":
            why = wifi.WIFI.act(data) if "application/json" in (self.headers.get("Content-Type") or "") else "Content-Type must be application/json"
            self._json(dict(wifi.WIFI.state(), **({"ok": False, "error": why} if why else {})))
            return
        if path == "/api/people":           # another web site open in the same browser can't send this type
            self._json(faces.PEOPLE.act(data) if faces.PEOPLE and "application/json" in (self.headers.get("Content-Type") or "") else {"ok": False, "error": "It is not running."})
            return
        if path == "/api/update":
            self._update(data)
            return
        if path == "/api/camera_set":
            cs = camera_set.SET
            act = {"collect": lambda: cs.collect(True), "pause": lambda: cs.collect(False), "discard": cs.discard, "train": cs.train}.get(data.get("action")) if cs else None
            self._json(act() if act else {"ok": False, "error": "unknown action"})
            return
        if path == "/api/bags/small":
            why = bag.shrink(data.get("id"))
            self._json({"ok": why is None, "error": why})
            return
        if path == "/api/drives":
            rec = drive_recorder.RECORDER
            if rec and data.get("action") == "label" and "ids" in data:
                self._json(rec.label_all(data["ids"], data.get("text"), data.get("stuck")))
                return
            if rec and data.get("action") == "label":
                self._json(rec.label(data.get("id"), data.get("text"), data.get("frame"), data.get("remove"), data.get("stuck")))
                return
            if rec and data.get("action") in ("shortest", "delete_short"):
                self._json(rec.set_shortest(data.get("seconds")) if data["action"] == "shortest" else rec.delete_short(data.get("ids")))
                return
            self._json(rec.act(data.get("action"), data.get("ids")) if rec
                       else {"ok": False, "error": "The recorder is not running."})
            return
        if path == "/api/sensors":
            self._json(sensors.SENSORS.request(data) if sensors.SENSORS else {"ok": False, "error": "He is still starting."})
            return
        if path == "/api/camera":
            if isinstance(data.get("second"), dict) and VISION and VISION.second:
                why = VISION.second.change(data["second"])
                self._json({"ok": not why, "error": why})
                return
            self._json(VISION.choose(data.get("camera")) if VISION else {"ok": False, "error": "The camera is not running."})
            return
        if path == "/api/brakes":
            rec = brake_sound.RECORDER
            act = {"start": rec.start, "stop": rec.stop}.get(data.get("action")) if rec else None
            self._json(act() if act else {"ok": False, "error": "He is still starting." if rec is None else "unknown action"})
            return
        if path == "/api/commands":
            self._commands(data)
            return
        if path == "/api/follow":
            self._json(self._follow(data))
            return
        if path == "/api/scheduler":
            if "application/json" not in (self.headers.get("Content-Type") or "").lower():
                self._json({"ok": False, "error": "JSON only"}, 415)
            else:
                self._json(_scheduler_configure(data))
            return
        if path == "/api/lookups":
            ok = "application/json" in (self.headers.get("Content-Type") or "")
            self._json(lookups.configure(data) if ok else {"ok": False, "error": "JSON only"})
            return
        if path == "/api/voice":
            self._json(voice.VOICE.configure(data) if voice.VOICE else {"ok": False, "error": "His voice is not running."})
            return
        if path == "/api/music/find":
            try:
                if "application/json" not in (self.headers.get("Content-Type") or ""):
                    raise music_find.Problem("It is not running.")
                self._json({"ok": True, "found": music_find.search(str(data.get("in") or ""), data.get("q"))})
            except music_find.Problem as e:
                self._json({"ok": False, "error": str(e)})
            return
        if path == "/api/music":
            ok = music.MUSIC and "application/json" in (self.headers.get("Content-Type") or "")
            if ok:
                note_use()
            self._json(music.MUSIC.act(data) if ok else {"ok": False, "error": "It is not running."})
            return
        if path == "/api/speech":
            lis = speech.LISTENER
            if not lis:
                self._json({"ok": False, "error": "Speech is not running."})
            else:
                self._json(lis.teach_name() if data.get("what") == "name" else lis.get_better() if data.get("what") == "better" else lis.record.clear() if data.get("what") == "clear log" else lis.review(data) if "what" in data else lis.configure(data))
            return
        if path == "/api/chat/cancel":
            n = chat_turns.cancel(str(data["id"]) if data.get("id") else None)
            self._json({"ok": n > 0, "error": None if n else "He has already answered that."})
            return
        if path == "/api/chat":
            self._chat_turn(path, data)
            return
        if path == robolink_door.GUEST_CHAT:        # somebody with the guest password: only talks, see guest_chat.py
            self._json(guest_chat.answer(data, _guest_not_ready, note_user_input, _guest_view, _guest_near, _about_view, _guest_doing, _guest_himself))
            return
        if path in TRAIN_NOW_PATHS and data.get("now", True):
            motion_priority.use_over()
        if path in USER_INPUT_PATHS or path.startswith("/api/review-queue/"):
            note_user_input(path)
        if path == "/api/overlay":
            self._overlay(data)
            return
        if path == "/api/detect":
            self._detect()
            return
        if path == "/api/feedback":
            self._feedback(data)
            return
        if path == "/api/fix":
            self._fix(data)
            return
        if path == "/api/index":
            self._index(data)
            return
        if path == "/api/models":
            self._models(data)
            return
        if path == "/api/keys":
            self._keys(data)
            return
        if path == "/api/context/clear" or path == "/api/history/clear":
            self._context_clear()
            return
        if path == "/api/conversation/message":
            self._message_edit(data)
            return
        if path == "/api/conversations/new":
            self._conv_new(data)
            return
        if path == "/api/conversations/select":
            self._conv_select(data)
            return
        if path == "/api/conversations/rename":
            self._conv_rename(data)
            return
        if path == "/api/conversations/delete":
            self._conv_delete(data)
            return
        if path == "/api/learn":
            self._learn(data)
            return
        if path == "/api/learn/idle":
            self._learn_idle(data)
            return
        if path == "/api/memory":
            # Another web site open in the same browser can send a form here, but not this type.
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                self._json({"ok": False, "error": "JSON only"}, 415)
            else:
                self._json(memory_use.choose(data.get("off")))
            return
        if path == "/api/poweroff":
            self._poweroff("poweroff")
            return
        if path == "/api/reboot":
            self._poweroff("reboot")
            return
        if path == "/api/restart":
            self._poweroff("restart")
            return
        if path == "/api/sleep":
            if "application/json" not in (self.headers.get("Content-Type") or ""):
                self._json({"ok": False, "error": "JSON only"}, 415)
            else:
                said = go_to_sleep() if data.get("on") is True else wake_up(True)
                self._json({"ok": True, "asleep": rest.asleep(), "message": said})
            return
        if path == "/api/shutdown":
            self._shutdown()
            return
        if path.startswith("/api/review-queue/"):
            self._review_post(path, data)
            return
        if path.startswith("/api/custom-classes/") and path.endswith("/enrich"):
            from urllib.parse import unquote
            label = unquote(path[len("/api/custom-classes/"):-len("/enrich")]).strip("/")
            self._json(*custom_class_enrich(label, data))
            return
        if path == "/api/topics/delete":
            # Another web site open in the same browser can send a form here, but not this type.
            ok = "application/json" in (self.headers.get("Content-Type") or "")
            self._json(experts.delete_topic(data.get("id"), data.get("to") or None) if ok else {"ok": False, "error": "JSON only"})
            return
        if path == "/api/train/methods":
            self._json(methods.act(data))
            return
        if path == "/api/train/pc":          # also to look, because Robolink's way in only asks with POST
            ok = "application/json" in (self.headers.get("Content-Type") or "")
            self._json(pc_train.act(data) if ok else {"ok": False, "error": "JSON only"})
            return
        if path == "/api/pc/program":
            self._pc_program()
            return
        if path == "/api/train/experts" and data.get("do") in ("add", "teach", "look"):
            self._json(experts.add(data) if data["do"] == "add" else experts.teach(data) if data["do"] == "teach" else experts.look(_ahead_jpeg()[0]))
            return
        if path == "/api/train/experts":
            self._json(experts.tidy(data.get("ids")) if data.get("do") == "tidy" else experts.delete(data.get("id")) if data.get("do") == "delete" else experts.start_over(data.get("id")) if data.get("do") == "reset" else experts.set_hours(data))
            return
        if path == "/api/train/exam":
            job = exam.start(idle=False)
            self._json({"ok": bool(job), "error": None if job else "An exam is waiting or running already."})
            return
        if path == "/api/train/queue":
            job = str(data.get("job") or "")
            if data.get("action") == "clear":
                self._json(clear_training_queue())
                return
            if data.get("action") == "clear_results":
                self._json(lora_trainer.clear_history())
                return
            self._json(lora_trainer.move_job(job, data.get("before")) if data.get("action") == "move" else lora_trainer.remove_job(job)
                       if data.get("action") == "remove" else {"ok": False, "error": "action must be move or remove"})
            return
        if path == "/api/train/lesson":
            self._json(practice.train_lesson(data.get("conversation_id") or conversation_store.active_id(), str(data.get("message_id") or ""), bool(data.get("now"))))
            return
        if path == "/api/train/pause":
            self._json(lora_trainer.pause_training() if data.get("on") else lora_trainer.resume_training())
            return
        if path == "/api/train/cancel":
            clear_all = bool(data.get("all")) or bool(data.get("clear_queue"))
            self._json(lora_trainer.cancel_active_training(
                reason="Training canceled from the UI",
                cancel_queued=clear_all,
            ))
            return
        self._json({"error": "not found"}, 404)

    def do_DELETE(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/review-queue":
            n = review_queue.clear_all()
            self._json({"ok": True, "deleted_count": n, "count": 0})
            return
        if path.startswith("/api/custom-classes/"):
            from urllib.parse import unquote
            label = unquote(path[len("/api/custom-classes/"):]).strip("/")
            if not label or "/" in label or not custom_classes.delete_class(label):
                self._json({"ok": False, "deleted": False, "error": "custom class not found",
                            "count": len(custom_classes.list_classes())}, 404)
                return
            self._json({"ok": True, "deleted": label, "count": len(custom_classes.list_classes())})
            return
        if path.startswith("/api/review-queue/"):
            item_id = path[len("/api/review-queue/"):].strip("/")
            if not item_id or "/" in item_id or not review_queue.delete_item(item_id):
                self._json({"ok": False, "error": "review item not found", "deleted": False,
                            "count": review_queue.count()}, 404)
                return
            self._json({"ok": True, "deleted": item_id, "count": review_queue.count()})
            return
        self._json({"error": "not found"}, 404)

    def _pc_talk(self):
        self.close_connection = True        # what is left of a refused one is not read
        try:
            if self.headers.get(robolink.THROUGH) or os.environ.get("AGENT_SIM_FROM"):
                raise pc_train.Denied()
            out, signed = pc_train.talk(self.headers.get("X-Pc"), self.headers.get("X-Number"), self.headers.get("X-Sign"), int(self.headers.get("Content-Length") or 0), self.rfile.read)
        except (pc_train.Denied, ValueError, TypeError, AttributeError):
            self._json({"ok": False}, 403)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(out)))
        self.send_header("X-Sign", signed)
        self.end_headers()
        self.wfile.write(out)

    def _pc_program(self):
        """The file for his owner's PC. It has the key in it, so it is given out at home only."""
        if "application/json" not in (self.headers.get("Content-Type") or "") or self.headers.get(robolink.THROUGH) or os.environ.get("AGENT_SIM_FROM"):
            self._json({"ok": False, "error": "This only works on his own page, on the network at home."}, 403)
            return
        try:
            body = pc_train.program(self.headers.get("Host"))
        except pc_train.Problem as e:
            self._json({"ok": False, "error": str(e)}, 409)
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Disposition", 'attachment; filename="Twisty trainer.cmd"')
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _song(self):
        """A file for his music. Another web site open in the same browser can't send this header."""
        self.close_connection = True        # what is left of a refused one is not read
        if not music.MUSIC or not self.headers.get("X-Music"):
            self._json({"ok": False, "error": "It is not running."})
            return
        name = parse_qs(self.path.partition("?")[2]).get("name", [""])[0]
        try:
            song = music.MUSIC.add_file(name, self.rfile, int(self.headers.get("Content-Length") or 0))
            self._json({"ok": True, "song": song})
        except (music.Problem, OSError, IOError, ValueError) as e:
            self._json({"ok": False, "error": str(e)[:200]})

    def _map_file(self):
        """A map from a file, see maps.from_photos(). Another web site open in the same browser can't send this header."""
        self.close_connection = True
        size = int(self.headers.get("Content-Length") or 0)
        if not awareness.MAP or awareness.MAP.stitch is None or not self.headers.get("X-Map"):
            self._json({"ok": False, "error": "His map is not running."})
            return
        if not 0 < size <= maps.MAX_PHOTOS:
            self._json({"ok": False, "error": "A map can have up to %d MB." % (maps.MAX_PHOTOS >> 20)})
            return
        if not os.path.isdir(maps.ROOT):
            os.makedirs(maps.ROOT)
        got, name = tempfile.mkstemp(suffix=".zip", prefix="map-", dir=maps.ROOT)
        try:
            with os.fdopen(got, "wb") as f:     # beside his maps, on the SSD
                while size:
                    part = self.rfile.read(min(size, 1 << 16))
                    if not part:
                        raise ValueError("The connection broke off before the map was there.")
                    f.write(part)
                    size -= len(part)
            why = awareness.MAP.from_file(name, re.sub(r"\.zip$", "", parse_qs(self.path.partition("?")[2]).get("name", [""])[0])[:60])
            if why:
                raise ValueError(why)
            self._json({"ok": True})
        except (OSError, IOError, ValueError) as e:
            if os.path.exists(name):
                os.remove(name)
            self._json({"ok": False, "error": str(e)[:200]})

    @staticmethod
    def _let_go(svc, data):
        """Stop, or a stick that was let go. Whether the phone took the finger away can't be told from his side, so the page says it, for the log."""
        if data.get("all") is True:
            return svc.stop_all(by_controls=True)
        if data.get("why") == "swipe":
            svc.note("the phone took the touch away while the stick was held, so he stops")
        return svc.halt(by_controls=True)

    def _ears(self):
        """What his microphone hears, bit by bit, see listen_in.py."""
        after = parse_qs(urlparse(self.path).query).get("after", [""])[0]
        sound, new = listen_in.EARS.get(int(after) if after.isdigit() and len(after) < 12 else -1)
        if not sound:
            self._json({"ok": False, "error": listen_in.why(), "next": new})
            return
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(sound)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Next", str(new))
        self.end_headers()
        self.wfile.write(sound)

    def _stick_line(self):
        """What a person holds on the page, see stick_line.py."""
        svc = robot_service.SERVICE
        if svc is None or not stick_line.wanted(self):
            self._json({"ok": False, "error": "The robot base is disabled (ROBOT_BASE=0)." if svc is None else "This is the line of the drive stick."}, 503 if svc is None else 400)
            return
        does = {"move": lambda d: svc.move(d.get("forward", 0), d.get("turn", 0), d.get("seconds", 0.5), by="the page's direct line"),
                "arms": lambda d: svc.arms(d.get("left"), d.get("right"), d.get("seconds", 0.5)),
                "halt": lambda d: self._let_go(svc, d),
                "estop": lambda d: svc.estop()}
        stick_line.serve(self, lambda what, d: does[what](d))

    def _robot(self, action, data):
        svc = robot_service.SERVICE
        if svc is None:
            self._json({"ok": False, "error": "The robot base is disabled (ROBOT_BASE=0)."}, 503)
            return
        if action == "estop":
            self._json(svc.estop())
            return
        # A JSON content type cannot be sent cross-site without a preflight, which this
        # server never approves, so other web pages cannot drive the robot.
        if "application/json" not in (self.headers.get("Content-Type") or "").lower():
            self._json({"ok": False, "error": "Content-Type must be application/json"}, 415)
            return
        if action == "clear_estop":
            res = svc.clear_estop()
        elif action == "reconnect":
            res = svc.reconnect()
        elif action == "wake":
            res = svc.wake_wheels()
        elif action == "arm":
            res = svc.arm()
        elif action == "disarm":
            res = svc.disarm()
        elif action == "arms":
            res = svc.arms(data.get("left"), data.get("right"), data.get("seconds", 0.5))
        elif action == "record":
            rec = drive_recorder.RECORDER
            res = rec.set_on(data.get("on") is True) if rec else {"ok": False, "error": "The recorder is not running."}
        elif action == "suggest":
            rec = drive_recorder.RECORDER
            res = rec.set_suggest(data.get("on") is True) if rec else {"ok": False, "error": "The recorder is not running."}
        elif action == "arm_power":
            res = svc.set_arm_power(data.get("percent"), data.get("down"))
        elif action == "controller":
            res = xbox_link.LINK.change(data)
        elif action == "dial":
            res = svc.set_dial(data.get("dial"))
        elif action == "halt":
            res = self._let_go(svc, data)
        elif action == "resume":
            res = svc.resume()
        elif action == "move":
            res = svc.move(data.get("forward", 0), data.get("turn", 0), data.get("seconds", 0.5))
        else:
            self._json({"ok": False, "error": "not found"}, 404)
            return
        self._json(res)

    def _chat_turn(self, path, data):
        """One message, typed or spoken, for the robot or the model. Can be canceled until it is answered."""
        text = str(data.get("message") or data.get("text") or "")
        if data.get("missed"):
            self._missed(text, data)
            return
        data["stopped"], data["say"] = "", None
        rest = None if data.get("heard") else robot_language.stop_first(text)       # spoken: speech.py has stopped him already
        if rest is not None:
            if music.MUSIC:
                music.MUSIC.stop()
            data["stopped"], data["say"] = stop_by_chat(), chat_turns.correction(rest) if chat_turns.correction(rest) is not None else rest
        instead = chat_turns.correction(text) if chat_turns.waiting() else None
        if instead is not None:
            chat_turns.cancel()
            if not instead:
                self._json({"ok": True, "reply": "", "canceled": True})
                return
            data["message"] = instead
            text = instead
        note_use()
        turn = chat_turns.begin(text, data.get("heard"), data.get("conversation_id") or conversation_store.active_id(), data.get("turn"))
        try:
            if self._robot_chat(data):
                return
            why = self._not_ready(data)
            if why:
                turn.commit()
                self._no_answer(why, data)
                return
            note_user_input(path, answers=_ready_answer(text if data.get("say") is None else data["say"], data) is None)
            self._chat(data)
        except chat_turns.Canceled:
            self._json({"ok": True, "reply": "", "canceled": True})
        except ConnectionError:         # the page is gone
            raise
        except Exception:
            traceback.print_exc()
            if turn.done or not text.strip():       # it is in the chat already
                raise
            self._no_answer(not_yet.FAILED, data)
        finally:
            chat_turns.end(turn)
            note_use()

    def _follow(self, data):
        """The page: a tap on a photo of his question, or stop."""
        f = people_track.FOLLOW
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            return {"ok": False, "error": "JSON only"}
        if f is None:
            return {"ok": False, "error": "He is still starting."}
        what, n = data.get("action"), data.get("n")
        if what == "stop":
            f.end("You told him to stop.")
        elif what == "pick" and (n is None or isinstance(n, int) and not isinstance(n, bool)):
            _follow_tell(f.answer(data.get("question"), n))
        else:
            return {"ok": False, "error": "unknown action"}
        return f.state()

    def _not_ready(self, data):
        """What he says if only the language model could answer this and it is loading, or None."""
        text = str(data.get("say") or data.get("message") or data.get("text") or "")
        if not text.strip() or not (lora_trainer.RELOADING[0] or weight_index.llama_state(agent_router.LLAMA_URL, 1) == "loading"):
            return None
        if agent_router.explicit_external_provider(text, *[data.get(k) for k in ("ask_grok", "ask_claude", "ask_api", "provider")]) is not None \
                or local_agent.detect_direct_command(text) or training_sets.known_index(text)[1] or _plain_scene(text, data.get("index")):
            return None
        return not_yet.answer("model")

    def _no_answer(self, reply, data):
        """The question stays in the chat, with the reason why he has no answer to it. See not_yet.py."""
        reply = " ".join(t for t in (data.get("stopped"), reply) if t)
        res = not_yet.keep(str(data.get("message") or data.get("text") or ""), reply, data.get("conversation_id"), data.get("heard"))
        voice.say(reply, typed=not data.get("heard"))
        self._json(res)

    def _missed(self, text, data):
        """He was asked this when he couldn't hear or answer it, see speech.py and unsentShow() on the page. Goes into the chat, and nothing is done about it."""
        if data.get("turn") and any(t["id"] == str(data["turn"]) for t in chat_turns.waiting()):
            self._json({"ok": True})    # it did arrive, and he is at it
            return
        ago = data.get("ago")
        if isinstance(ago, (int, float)):       # only the answer got lost
            conv = conversation_store.resolve(data.get("conversation_id") or None) or {}
            if any(m.get("role") == "user" and m.get("content") == text and (m.get("ts") or 0) > time.time() - ago - 2 for m in conv.get("messages") or []):
                self._json({"ok": True})
                return
        if text.strip():
            not_yet.keep(text, data["missed"] if data["missed"] in not_yet.lines() else not_yet.AWAY, data.get("conversation_id"), data.get("heard"))
        self._json({"ok": True})

    def _robot_chat(self, data):
        """Answer the message here if it is about moving the robot. See robot_language.py."""
        svc = robot_service.SERVICE
        typed = str(data.get("message") or data.get("text") or "")
        text = typed if data.get("say") is None else data["say"]
        api = data.get("ask_api") or data.get("ask_grok") or data.get("ask_claude")
        reply, how = None if api else _sure(data, text), "direct command"
        if isinstance(reply, tuple):
            text, reply = reply[0], None
        if reply is None and not api:
            reply = power_reply(text)
        if data.get("say") == "":
            reply, data["stopped"] = data["stopped"] or "Stopped.", ""
        cmd = {} if api or reply is not None else robot_language.parse(text) or {}
        if cmd.get("cmd") == "chat":
            lis = speech.LISTENER
            reply = lis.chat_mode(cmd["on"]) if lis is not None and lis.on and lis.mic else "I have no microphone that listens now, so there is no chat mode."
        if cmd.get("cmd") in ("halt", "estop") and music.MUSIC:
            music.MUSIC.stop()
        if (cmd.get("cmd") in ("halt", "estop") or data.get("say") == "") and people_track.FOLLOW:
            if people_track.FOLLOW.on and reply is None and svc is None:
                reply = "OK, I don't follow you any more."
            people_track.FOLLOW.end("You told him to stop.")
        if reply is None:
            if rest.asleep() and not data.get("heard"):
                wake_up()
            if cmd.get("cmd") == "music":
                reply, how = music.MUSIC.command(cmd) if music.MUSIC else "I can't play music now.", "his music"
        if reply is None:
            reply, how = robot_chat_reply(svc, text, bool(data.get("ask_api") or data.get("ask_grok")), bool(data.get("heard"))) if svc else (None, None)
        follows = False
        if reply is None and people_track.FOLLOW is not None and not api:
            reply, how = people_track.FOLLOW.chat(text, stopped=data.get("say") is not None), "who he follows"
            follows = reply is not None
        if reply is None and faces.PEOPLE is not None and not api:
            reply, how = faces.PEOPLE.chat(text), "who is there"
        if reply is None and awareness.MAP is not None and not api:
            reply, how = awareness.MAP.chat(text), "his map"
        if reply is None and SENSORS.match(training_sets.as_you(text).strip()):
            reply, how = _sensors(), "his sensors"
        if reply is None and not api and not training_sets.known_index(text)[1]:
            reply, how = _his_place(text) or training_sets.how_known(text, _said_last(data.get("conversation_id"))), "himself"
        looked = False
        if reply is None and not api:
            reply, how = lookups.chat(text, facts=not agent_router.no_fact(text))
            looked = reply is not None
            if looked and chat_turns.current() is not None:
                chat_turns.current().commit()
        if reply is None:
            return False
        note_activity()
        reply, text = " ".join(t for t in (data.get("stopped"), reply) if t), typed
        result = {"reply": reply, "index": "robot_control",
                  "route_method": how, "source": how if looked or follows or how in ("his map", "who is there") else "robot base", "overlays": []}
        try:
            conv = conversation_store.resolve(data.get("conversation_id") or None)
            if conv is not None:
                if conv["id"] == conversation_store.active_id():
                    _remember_turn(text, result)
                saved, umsg, bmsg = conversation_store.append_turn(conv["id"], text, result, heard=data.get("heard"), no_training=looked or follows or data.get("unnamed") is True)       # the weather of today is no lesson
                if saved is not None:
                    result.update(conversation_id=saved["id"], conversation_version=saved["version"],
                                  user_message_id=umsg["id"], assistant_message_id=bmsg["id"],
                                  conversation_title=saved.get("title"))
        except Exception as e:
            result["conversation_save_error"] = str(e)
        voice.say(reply, typed=not data.get("heard"), anyway=True)
        self._json(result)
        return True

    def _review_post(self, path, data):
        rest = path[len("/api/review-queue/"):].strip("/")
        parts = rest.split("/")
        if len(parts) != 2 or parts[1] not in ("autofill", "label", "illegible"):
            self._json({"ok": False, "error": "not found"}, 404)
            return
        item_id, action = parts
        item = review_queue.get_item(item_id, include_fingerprint=True)
        if item is None:
            self._json({"ok": False, "error": "review item not found"}, 404)
            return
        if action == "autofill":
            self._json(*review_autofill(item_id, data))
            return
        if action == "label":
            desc = data.get("description")
            if not isinstance(desc, str) or not desc.strip():
                self._json({"ok": False, "error": "description is required"}, 400)
                return
            img = review_queue.get_image_bytes(item_id)
            res, code = review_train(item, desc.strip(), illegible=False, index_id=data.get("index"))
            if res.get("ok"):
                res["custom_class"] = register_review_custom_class(img, desc.strip(), data)
            self._json(res, code)
            return
        note = data.get("note")
        self._json(*review_train(item, note.strip() if isinstance(note, str) else "",
                                 illegible=True, index_id=data.get("index")))

    def _update(self, data):
        # Another web site open in the same browser can send a form here, but not this type.
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            self._json({"ok": False, "error": "JSON only"}, 415)
            return
        if data.get("action") in ("check", "look"):        # look: only what is known already, without asking GitHub
            def prepare():
                svc = robot_service.SERVICE
                now = svc.status() if svc else {}
                return (now.get("stat") or {}).get("fw"), xbox_link.LINK.firmware(now.get("stat"), now.get("pad"))
            fetch = data["action"] == "check"
            try:
                out = update.begin_check(fetch, prepare) if data.get("later") is True else update.page_check(fetch, prepare)
            except Exception as e:
                traceback.print_exc()
                out = update.check_failed("Something went wrong on the robot (%s). His log has the details." % e.__class__.__name__)
            self._json(out)
            return
        if data.get("action") == "page":
            self._json(update.update_page(data.get("branch")))
            return
        if data.get("action") == "base":
            self._json(update.switch_base(data.get("branch")))
            return
        if data.get("action") == "delete_finished":
            if self.headers.get(robolink.THROUGH) or os.environ.get("AGENT_SIM_FROM"):
                self._json({"ok": False, "error": "Branches can only be deleted on the network at home, not through Robolink or in Sim. Nothing was deleted."}, 403)
                return
            self._json(update.delete_finished(data.get("branches")))
            return
        if data.get("action") != "apply":
            self._json({"ok": False, "error": "action must be check, look, page, base, delete_finished or apply"}, 400)
        else:
            res = update.request(data.get("pull") is True, data.get("scripts"), data.get("branch"))
            if res["ok"]:
                self._shutdown(stand_still=True)
            else:
                self._json(res)

    def _commands(self, data):
        """Add or remove a command the operator made up."""
        lis = speech.LISTENER
        if data.get("remove"):
            res = robot_language.custom_remove(str(data["remove"]))
        else:
            say = " ".join(str(data.get("say") or "").lower().replace(",", " ").split())
            if lis and say.startswith(lis.wake + " "):
                say = say[len(lis.wake) + 1:]
            unknown = lis.unknown(robot_language.custom_check(say, "")[0]) if lis else None
            res = {"ok": False, "error": "The speech model does not know the word \"%s\", so he would not hear it. Choose another phrase." % unknown} \
                if unknown else robot_language.custom_add(say, data.get("do"))
        if res["ok"] and lis:
            lis.relearn()
        self._json(res)

    def _poweroff(self, what):
        # Another web site open in the same browser can send a form here, but not this type.
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            self._json({"ok": False, "error": "JSON only"}, 415)
        elif what == "restart":
            res = update.request_restart()
            if res["ok"]:
                self._shutdown(reset_base=True, stand_still=True)
            else:
                self._json(res)
        elif power_why(what):
            self._json({"ok": False, "error": power_why(what)})
        else:
            POWEROFF[0] = what
            self._shutdown(stand_still=True)

    def _shutdown(self, reset_base=False, stand_still=False):
        """Exit button: stop training, llama-server and the camera, then exit the agent.
        stand_still: first stop whatever moves him, also a joystick or Xbox that is pushed right now (E-stop)."""
        stopped, estop = stop_everything(reset_base, stand_still)
        self._json({
            "ok": True,
            "stopped": stopped,
            "autostart": os.path.exists(update.UNIT),
            "estop": estop,
            "message": "Agent, llama-server, and background training stopped.",
        })
        try:
            self.wfile.flush()
        except Exception:
            pass
        schedule_exit(SERVER)

    def _stream(self, extra=None):
        # Each new picture is encoded once and shared by every page; a page gets it when it is new, and a slow page
        # skips to the newest instead of collecting old ones. See camera_stream.py.
        query = self.path.split("?", 1)[1] if "?" in self.path else ""
        camera_stream.serve(self, VISION, query, SHUTTING_DOWN)

    def _chat(self, data):
        note_activity()
        CHAT_INFLIGHT[0] += 1
        try:
            return self._chat_inner(data)
        finally:
            CHAT_INFLIGHT[0] = max(0, CHAT_INFLIGHT[0] - 1)
            note_activity()

    def _chat_inner(self, data):
        started, turn = time.monotonic(), chat_turns.current()
        typed = str(data.get("message") or data.get("text") or "")
        text = data.get("say") or typed
        ask = bool(data.get("ask_grok"))
        ask_claude = bool(data.get("ask_claude"))
        ask_api = bool(data.get("ask_api"))
        req_provider = data.get("provider") or None
        if isinstance(req_provider, str):
            req_provider = req_provider.strip().lower() or None
        else:
            req_provider = None
        override = data.get("index") or None
        dets, img, camera = _look(text) if _ready_answer(text, data) is None else (None, None, "")
        req_cid = data.get("conversation_id") or None
        conv = conversation_store.resolve(req_cid)
        if conv is None:
            self._json({"reply": "", "error": "conversation not found", "conversation_id": req_cid}, 404)
            return
        conv_id = conv["id"]
        is_active = conv_id == conversation_store.active_id()
        if is_active:
            with HISTORY_LOCK:
                hist = list(HISTORY)
        else:
            hist = conversation_store.history_for_model(conv_id, max_turns=HISTORY_MAX)
        explicit_cloud = agent_router.explicit_external_provider(
            text, ask, ask_claude, ask_api, req_provider) is not None
        if explicit_cloud:
            result = agent_router.handle_chat(
                text,
                ask_grok_flag=ask,
                ask_claude_flag=ask_claude,
                index_override=override,
                detections=dets,
                history=hist,
                image_jpeg=img,
                grok_model=data.get("grok_model") or None,
                claude_model=data.get("claude_model") or None,
                model=data.get("model") or None,
                ask_api_flag=ask_api,
                provider=req_provider,
            )
        else:
            sees = _plain_scene(text, override)
            who = faces.PEOPLE.context() if faces.PEOPLE and not sees else ""
            if who:                     # names stay on the robot, so the APIs above don't get this
                dets = dict(dets) if isinstance(dets, dict) else {"detections": list(dets or [])}
                dets["scene_graph"] = (dets["scene_graph"] + "\n" if dets.get("scene_graph") else "") + who
            if sees:
                reply, img = _sees(text)
                there = faces.PEOPLE.words("back" if BEHIND.search(text) else "") if img and faces.PEOPLE else ""
                result = {"reply": reply + (" There is %s." % there if there else ""), "index": "vision_scene", "route_method": "his cameras", "source": "local", "overlays": [], "error": None}
            else:
                result = local_agent.handle_local_chat(
                    text,
                    index_override=override,
                    detections=dets,
                    history=hist,
                    image_jpeg=img,
                )
                _call_it_a_guess(result, img, text)
        if result.get("error") and result.get("source") == "local" and result.get("route_method") != "local_tool":
            state = "loading" if lora_trainer.RELOADING[0] else weight_index.llama_state(agent_router.LLAMA_URL)
            if state:
                result = not_yet.result(not_yet.answer("model") if state == "loading" else not_yet.NOT_RUNNING)
            elif str(result.get("reply") or "").startswith(conversation_store.MODEL_ERROR):
                result["no_answer"] = True      # shown, but neither read by the model later nor used for training
        if not result.get("reply") and text.strip():        # else the question would vanish from the chat
            print("[chat] no answer to %r: %s" % (text[:200], result.get("error") or "empty"))
            result.update(no_answer=True, reply="That didn't work: %s" % str(result["error"])[:300] if result.get("error") else not_yet.NOTHING)
        if turn is not None:
            turn.commit()
        result["seconds"] = int(round(time.monotonic() - started))
        if data.get("stopped") and result.get("reply"):
            result["reply"] = data["stopped"] + " " + result["reply"]
        if result.get("clear_overlay"):
            set_overlays([])
        elif result.get("overlays") and camera != "second":
            result["overlays"] = set_overlays(result["overlays"], camera)
        if result.get("reply"):
            voice.say(result["reply"], typed=not data.get("heard"))
            if is_active and not result.get("no_answer"):
                _remember_turn(typed, result)
            try:
                saved, umsg, bmsg = conversation_store.append_turn(conv_id, typed, result, heard=data.get("heard"), no_training=data.get("unnamed") is True or result.get("no_answer") is True)
                if saved is not None and umsg.get("no_training"):       # nobody said that it was meant for him
                    threading.Thread(target=agent_router.exclude_from_training, args=(text, result["reply"], umsg["ts"] - result["seconds"] - 1)).start()
                if saved is not None:
                    result["conversation_id"] = saved["id"]
                    result["conversation_version"] = saved["version"]
                    result["user_message_id"] = umsg["id"]
                    result["assistant_message_id"] = bmsg["id"]
                    keep_frame(bmsg["id"], img)
                    result["conversation_title"] = saved.get("title")
            except Exception as e:
                result["conversation_save_error"] = str(e)
        if "conversation_id" not in result:
            cur = conversation_store.get(conv_id) or {}
            result["conversation_id"] = conv_id
            result["conversation_version"] = cur.get("version")
        if result.get("train_job_id"):
            _watch_job_for_conversation(result.get("train_job_id"), conv_id, "learn", None, text)
        _note_context(result)
        self._json(result)

    def _context_clear(self):
        with HISTORY_LOCK:
            del HISTORY[:]
            LAST_CONTEXT["context_messages"] = 0
            LAST_CONTEXT["history_messages_used"] = 0
        out = {"ok": True, "context_messages": 0, "history_total": 0}
        try:
            conv = conversation_store.clear_messages()
            if conv is not None:
                out["conversation_id"] = conv["id"]
                out["conversation_version"] = conv["version"]
        except Exception as e:
            out["conversation_save_error"] = str(e)
        self._json(out)

    def _conv_new(self, data):
        title = data.get("title")
        conv = conversation_store.create(title if isinstance(title, str) else None)
        _load_history_from_store(conv)
        with HISTORY_LOCK:
            LAST_CONTEXT["context_messages"] = 0
            LAST_CONTEXT["history_messages_used"] = 0
        ov = set_overlays([])
        self._json({"ok": True, "conversation": conv, "active_id": conv["id"], "overlays": ov,
                    "context_messages": 0})

    def _conv_select(self, data):
        cid = data.get("id") or data.get("conversation_id")
        conv = conversation_store.select(cid)
        if conv is None:
            self._json({"ok": False, "error": "conversation not found"}, 404)
            return
        _load_history_from_store(conv)
        ov = _restore_overlays_for(conv)
        self._json({"ok": True, "conversation": conv, "active_id": conv["id"], "overlays": ov,
                    "context_messages": len(_history_snapshot())})

    def _conv_rename(self, data):
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            self._json({"ok": False, "error": "title required"}, 400)
            return
        conv = conversation_store.rename(data.get("id") or data.get("conversation_id"), title)
        if conv is None:
            self._json({"ok": False, "error": "conversation not found"}, 404)
            return
        self._json({"ok": True, "conversation": conv, "active_id": conversation_store.active_id()})

    def _conv_delete(self, data):
        cid = data.get("id") or data.get("conversation_id")
        before = conversation_store.active_id()
        deleted, active = conversation_store.delete(cid)
        if not deleted:
            self._json({"ok": False, "error": "conversation not found"}, 404)
            return
        ov = get_overlays()
        if active["id"] != before or str(cid) == before:
            _load_history_from_store(active)
            ov = _restore_overlays_for(active)
        self._json({"ok": True, "deleted": str(cid), "conversation": active, "active_id": active["id"],
                    "overlays": ov, "conversations": conversation_store.list_conversations()})


    def _detect(self):
        note_activity()
        st = trt_detector.status()
        if not st.get("available"):
            missing = "tx1-detect binary" if not st.get("binary") else "yolov5n.engine"
            self._json({"ok": False, "available": False, "detections": [], "overlays": get_overlays(),
                        "error": "TensorRT detector not built yet (%s missing). Run: bash jetson-native/setup_detector.sh" % missing})
            return
        jpg = _grab_camera_jpeg()
        if not jpg:
            self._json({"ok": False, "available": True, "detections": [], "overlays": get_overlays(),
                        "error": "No camera frame available."})
            return
        res = trt_detector.detect_jpeg(jpg)
        if not res.get("ok"):
            self._json({"ok": False, "available": True, "ready": res.get("ready", True), "detections": [], "overlays": get_overlays(),
                        "error": ("My object detector isn't ready yet. Try again in a moment." if res.get("ready") is False and res.get("why") == trt_detector.NOT_READY
                                  else res.get("error") or "detection failed")})
            return
        dets = res.get("detections") or []
        try:
            SCENE_GRAPH.update(dets, frame_jpeg=jpg)
        except Exception:
            pass
        overlays = trt_detector.detections_to_overlays(dets)
        set_overlays(overlays)
        self._json({"ok": True, "available": True, "detections": dets, "overlays": overlays,
                    "elapsed_ms": res.get("elapsed_ms")})

    def _overlay(self, data):
        if data.get("clear"):
            ov = set_overlays([])
            self._json({"ok": True, "overlays": ov})
            return
        if "overlays" in data and isinstance(data.get("overlays"), list):
            ov = set_overlays(data["overlays"])
            self._json({"ok": True, "overlays": ov})
            return
        self._json({"ok": True, "overlays": get_overlays()})

    def _message_edit(self, data):
        """A person corrects their own message, or keeps it out of the training data.

        text: the corrected words. remember: apply the correction whenever the microphone hears the
        same again. train: false excludes the message, true takes it back. heard_right: grade."""
        cid, mid = data.get("conversation_id") or None, data.get("message_id")
        user, bot = conversation_store.turn_of(cid, mid)
        if user is None or user.get("id") != mid:
            self._json({"ok": False, "error": "message not found"}, 404)
            return
        old, reply = user.get("content") or "", (bot or {}).get("content") or ""
        heard, lis = user.get("heard"), speech.LISTENER
        fields = {}
        text = " ".join(str(data.get("text") or "").split())
        if text and text != old:
            # What was recorded belongs to the wrong words. A new rating records the right ones.
            agent_router.exclude_from_training(agent_router.strip_slash_command(old), reply, user.get("ts") or 0)
            fields.update(content=text, original=user.get("original") or old)
            if bot is not None and bot.get("rating"):
                conversation_store.update_message(cid, bot["id"], {"rating": None})
            if heard and lis:
                lis.learn(heard, text, bool(data.get("remember")))
        if "train" in data:
            fields["no_training"] = data["train"] is not True
            if not text or text == old:
                agent_router.exclude_from_training(agent_router.strip_slash_command(old), reply,
                                                   user.get("ts") or 0, fields["no_training"])
            if heard and lis:
                lis.log("excluded" if fields["no_training"] else "included", heard, old, text or old)
        if data.get("heard_right") and heard:
            fields["heard_right"] = True
            if lis:
                lis.log("good", heard, old, old)
        conv, msg = conversation_store.update_message(cid, mid, fields)
        if conv["id"] == conversation_store.active_id():
            _load_history_from_store(conv)
        self._json({"ok": True, "message": msg, "conversation_id": conv["id"], "conversation_version": conv["version"]})

    def _no_training(self, data):
        """The user message a rating or fix is about, if it is excluded from training."""
        mid = data.get("message_id")
        user = conversation_store.turn_of(data.get("conversation_id") or None, mid)[0] if mid else None
        return user if user and user.get("no_training") else None

    def _feedback(self, data):
        kind = data.get("type") or "good"
        if kind == "back":              # a skipped one goes on the list again
            res = practice.bring_back(str(data.get("prompt") or ""), str(data.get("response") or ""))
            self._json(dict(res, saved=res["ok"]))
            return
        if kind == "wipe":              # skipped ones, for good: one, or all of them
            if data.get("all") is not True and not (data.get("prompt") and data.get("response")):
                self._json({"saved": False, "error": "Which one?"}, 400)
                return
            res = practice.delete_skipped() if data.get("all") is True else practice.delete_skipped(str(data["prompt"]), str(data["response"]))
            self._json(dict(res, saved=res["ok"]))
            return
        if kind == "forget":            # a bad answer that is not worth a right one
            n = agent_router.exclude_from_training(str(data.get("prompt") or ""), str(data.get("response") or ""), 0)
            self._json({"saved": True, "forgotten": n})
            return
        if kind not in ("good", "bad", "correction"):
            self._json({"saved": False, "error": "type must be good or bad"}, 400)
            return
        index_id = data.get("index") or (weight_index.get_active() or {}).get("id") or "general"
        entry = weight_index.get_index(index_id)
        index_id = entry["id"] if entry else "general"
        rec = {
            "type": kind,
            "prompt": str(data.get("prompt") or ""),
            "response": conversation_store.plain(data.get("response")),
        }
        if data.get("message_id"):
            rec["message_id"] = str(data["message_id"])
        if kind in ("good", "bad"):
            rec["rating"] = kind
        moved = False
        if kind == "correction" and not self._no_training(data):
            chosen = str(data.get("topic") or "")
            if chosen and chosen not in [t["id"] for t in experts.topics()["topics"]]:
                self._json({"saved": False, "error": "That topic is gone. Choose another one."}, 400)
                return
            was = index_id
            index_id, moved = (chosen, chosen != was) if chosen else _where_it_belongs(rec["prompt"], index_id)
            entry = weight_index.get_index(index_id)
        if kind == "bad":
            rec["bad_reply"] = rec["response"]
            if index_id == "robot_control":
                meaning.wrong(rec["prompt"])
        if kind == "correction":
            rec["correction"] = str(data.get("correction") or "")
            if not rec["correction"].strip():
                self._json({"saved": False, "error": "empty correction"}, 400)
                return
        skip = self._no_training(data) is not None
        visual = bool(entry and agent_router._index_is_visual(entry, rec["prompt"]))
        if visual and not skip:         # a Bad one keeps its picture too, for the right answer that may come later
            seen = frame_of(data.get("message_id"))
            if seen:
                rec["image_path"] = agent_router.save_snapshot(index_id, seen, tag="rated")      # encoded when it is trained on
            else:
                before = [r["image_path"] for r in weight_index.load_examples(index_id) if r.get("type") == "bad" and r.get("prompt") == rec["prompt"]
                          and r.get("response") == rec["response"] and os.path.isfile(r.get("image_path") or "")]
                if before:
                    rec["image_path"] = before[-1]
        path = None if skip else weight_index.record_example(index_id, rec)
        if not skip and kind == "correction" and chosen:
            try:
                _choose_topic(rec, index_id, entry)
            except Exception as e:
                print("[feedback] %s" % e)
        if not skip and kind == "good" and rec["prompt"].strip() and index_id != "router":
            try:
                agent_router.record_routing_example(
                    rec["prompt"], index_id,
                    index_id in ("vision_scene", "vision_overlay") or "camera" in (entry.get("tools") or []) if entry else False,
                    source="feedback")
            except Exception:
                pass
        out = {"saved": True, "index": index_id, "path": path}
        if skip:
            out["note"] = "This message is not used for training."
        elif kind != "bad":
            out["note"] = "The picture of this answer is gone, so he can't learn from it." if visual and not rec.get("image_path") else "He practices it when he is idle."
            if moved:
                out["note"] = "Saved under %s, which answers this from now on. " % index_id + out["note"]
        if kind == "good" and not skip:
            try:
                job = lora_trainer.maybe_auto_train(index_id)
                if job:
                    out["train_job"] = job["job_id"]
            except Exception:
                pass
        if kind in ("good", "bad"):
            try:
                conv, msg = conversation_store.find_assistant_message(
                    data.get("conversation_id") or None,
                    data.get("message_id") or None,
                    rec["response"], rec["prompt"])
                if msg is not None and msg.get("role") == "assistant":
                    conv, msg = conversation_store.rate_message(conv["id"], msg["id"], kind, path)
                    _history_changed(conv)
                    out["conversation_id"] = conv["id"]
                    out["conversation_version"] = conv["version"]
                    out["message_id"] = msg["id"]
            except Exception as e:
                out["conversation_save_error"] = str(e)
        else:
            try:
                conv, msg = conversation_store.find_assistant_message(data.get("conversation_id") or None, data.get("message_id") or None, rec["response"], rec["prompt"])
                if msg is not None:
                    conv, msg = conversation_store.correct_message(conv["id"], msg["id"], rec["correction"], "you")
                    _history_changed(conv)
            except Exception as e:
                out["conversation_save_error"] = str(e)
        self._json(out)

    def _fix(self, data):
        note_activity()
        """Explicit Grok/Claude fix. Only reached when a fix button is clicked."""
        mode = str(data.get("mode") or "").strip().lower()
        action = str(data.get("action") or "").strip().lower()
        if not mode and action in ("fix_model", "fix_output"):
            mode = action.split("_", 1)[1]
        provider = str(data.get("provider") or "").strip().lower()
        if mode not in ("output", "model"):
            self._json({"ok": False, "error": "mode must be output or model"}, 400)
            return
        if not provider:
            provider = agent_router.get_active_selection()[0]
        provider = agent_router.normalize_provider(provider) or provider
        if provider not in agent_router.PROVIDERS:
            self._json({"ok": False, "error": "provider must be one of: %s"
                        % ", ".join(agent_router.PROVIDER_ORDER)}, 400)
            return
        prompt = str(data.get("prompt") or "")
        bad_reply = conversation_store.plain(data.get("response") or data.get("bad_reply"))
        skip = self._no_training(data)
        if skip and mode == "model":
            self._json({"ok": False, "mode": mode, "provider": provider,
                        "error": "This message is excluded from training."})
            return
        index_id, chosen_topic = data.get("index") or None, str(data.get("topic") or "")
        if chosen_topic in [t["id"] for t in experts.topics()["topics"]]:       # the lessons go where the page says, not to the one that got it wrong
            index_id = chosen_topic
        about = weight_index.get_index(index_id) if index_id else None
        dets = VISION.get_latest_detections() if VISION else None
        img = frame_of(data.get("message_id"))
        if about and not agent_router._index_is_visual(about, prompt):
            img = dets = None       # not about what he sees: a picture costs money, and the answer would tell of it
        elif img:
            dets = None      # it is what he was looking at, not what is in front of him now
        elif data.get("message_id"):
            dets = None      # never the picture of now for an answer about another one: he would learn something false
            entry = weight_index.get_index(index_id) if index_id else None
            if entry and "camera" in (entry.get("tools") or []) and entry["id"] != "vision_overlay":
                self._json({"ok": False, "mode": mode, "provider": provider,
                            "error": "The picture this answer was about is no longer kept, so nothing was sent. Ask him the question again and fix that answer."})
                return
        elif VISION is not None:
            img, other = _ahead_jpeg()
            if other:
                dets = None         # the boxes belong to the other picture
        chosen = data.get("grok_model") if provider == "grok" else (
            data.get("claude_model") if provider == "claude" else None)
        if chosen in (None, ""):
            chosen = data.get("model") or None
        try:
            if mode == "model" and not data.get("wait"):
                result = agent_router.start_fix_model_job(
                    provider, prompt, bad_reply, index_id=index_id,
                    image_jpeg=img, detections=dets, model=chosen,
                )
            else:
                if mode == "model":
                    # Queue on the high-priority scheduler and wait for it to finish.
                    sub = agent_router.start_fix_model_job(
                        provider, prompt, bad_reply, index_id=index_id,
                        image_jpeg=img, detections=dets, model=chosen,
                    )
                    if not sub.get("ok"):
                        result = sub
                    else:
                        st = lora_trainer.wait_for_job(sub["job_id"], timeout=3600)
                        result = st.get("result") if isinstance(st.get("result"), dict) else {
                            "ok": st.get("state") == "done", "mode": "model", "provider": provider,
                            "index": st.get("index"), "error": st.get("error") or st.get("message"),
                        }
                else:
                    result = agent_router.supervised_fix(
                        mode, provider, prompt, bad_reply, index_id=index_id,
                        image_jpeg=img, detections=dets, model=chosen,
                    )
        except Exception as e:
            result = {"ok": False, "mode": mode, "provider": provider, "error": "Fix failed: %s" % e}
        if result.get("ok") and mode == "output" and result.get("overlays"):
            set_overlays(result["overlays"])
        if skip:
            agent_router.exclude_from_training(prompt, bad_reply, skip.get("ts") or 0)
        try:
            _record_fix(data, mode, provider, result)
            _history_changed(conversation_store.get(result.get("conversation_id")))
        except Exception as e:
            if isinstance(result, dict):
                result["conversation_save_error"] = str(e)
        self._json(result)

    def _learn(self, data):
        note_activity()
        topic = str(data.get("topic") or data.get("query") or "").strip()
        if not topic:
            self._json({"ok": False, "error": "topic is required"}, 400)
            return
        query = str(data.get("query") or topic).strip()
        include_images = bool(data.get("include_images", True))
        image_count = int(data.get("image_count") or 6)
        res = web_trainer.start_web_learn_job(
            topic, query=query, include_images=include_images, image_count=image_count
        )
        self._json(res, 200 if res.get("ok") else 400)

    def _learn_idle(self, data):
        if "enabled" not in data:
            self._json({"ok": False, "error": "enabled is required"}, 400)
            return
        res = agent_router.set_idle_auto_learn(data.get("enabled"))
        res.update(idle_status_fields())
        self._json(res, 200 if res.get("ok") else 400)

    def _models(self, data):
        """Save API model picks (legacy Grok/Claude or unified active provider/model). Does not call any API."""
        grok = data.get("grok_model")
        claude = data.get("claude_model")
        if grok is not None and not isinstance(grok, str):
            grok = str(grok)
        if claude is not None and not isinstance(claude, str):
            claude = str(claude)
        extra = {}
        for p in agent_router.PROVIDER_ORDER:
            k = p + "_model"
            if p not in ("grok", "claude") and data.get(k) is not None:
                extra[k] = str(data.get(k))
        active_provider = data.get("active_provider")
        active_model = data.get("active_model")
        provider = data.get("provider")
        model = data.get("model")
        result = agent_router.save_model_selection(
            grok, claude,
            active_provider=str(active_provider) if active_provider is not None else None,
            active_model=str(active_model) if active_model is not None else None,
            provider=str(provider) if provider is not None else None,
            model=str(model) if model is not None else None,
            **extra)
        self._json(result, 200 if result.get("ok") else 400)

    def _keys(self, data):
        """Save or clear API keys from the browser. Response only contains masked keys."""
        result = agent_router.save_keys(data)
        self._json(result, 200 if result.get("ok") else 400)

    def _index(self, data):
        if data.get("add"):
            name = str(data.get("name") or "").strip()
            if not name:
                self._json({"ok": False, "error": "name required"}, 400)
                return
            entry = weight_index.add_adapter(
                name,
                str(data.get("path") or ""),
                str(data.get("description") or ""),
                str(data.get("system_prompt") or ""),
                data.get("tools") if isinstance(data.get("tools"), list) else None,
            )
            self._json({"ok": True, "added": entry, "indices": weight_index.list_indices()})
            return
        name = data.get("index") or data.get("name")
        entry = weight_index.get_index(name)
        if entry is None:
            self._json({"ok": False, "error": "unknown index"}, 404)
            return
        weight_index.set_active_quiet(entry["id"])
        swap = weight_index.apply_index_weights(entry["id"])
        self._json({"ok": True, "active_index": entry["id"], "weights": swap})



# ------------------------------------------------------------------ review queue (active learning)

REVIEW_PROMPT = "What object is in this zoomed-in camera view?"
REVIEW_ILLEGIBLE_REPLY = ("This view is too blurry, dark, or occluded to identify clearly - "
                          "I cannot read or recognize what it is.")
REVIEW_AUTOFILL_PROMPT = ("Describe the main object in this cropped camera image in 1 to 2 short sentences "
                          "(start with a clear object name). If it is too blurry, dark, or occluded to "
                          "identify, say it is illegible.")


def _review_index(index_id=None):
    if index_id:
        entry = weight_index.get_index(index_id)
        if entry is not None:
            return entry["id"]
    if weight_index.get_index("vision_scene") is not None:
        return "vision_scene"
    return (weight_index.get_active() or {}).get("id") or "general"


def _review_labels_dir():
    root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", weight_index.INDEX_ROOT))
    d = os.path.join(root, "review_labels")
    if not os.path.isdir(d):
        os.makedirs(d)
    return d


def review_autofill(item_id, data):
    """Explicit click only: ask the selected API vision model to describe one queued crop.

    Does not modify or remove the queue item.
    """
    data = data if isinstance(data, dict) else {}
    active_provider, _active_model = agent_router.get_active_selection()
    provider = data.get("provider") or active_provider
    if not isinstance(provider, str):
        provider = active_provider
    provider = agent_router.normalize_provider(provider.strip().lower()) or provider.strip().lower()
    if provider not in agent_router.PROVIDERS:
        return {"ok": False, "error": "provider must be one of: %s" % ", ".join(agent_router.PROVIDER_ORDER)}, 400
    model = data.get("model") or None
    if model in ("", None):
        model = None
    elif not isinstance(model, str) or not agent_router.valid_model_id(model):
        return {"ok": False, "error": "invalid model id", "provider": provider}, 400
    img = review_queue.get_image_bytes(item_id)
    if not img:
        return {"ok": False, "error": "review item not found"}, 404
    try:
        used_model = model or agent_router.resolve_call_model(provider, with_image=True)
    except Exception:
        used_model = model
    try:
        with api_use.asked("Describe a picture in the review list"):
            text = agent_router.call_provider(
                provider,
                "You describe objects in camera images briefly and accurately.",
                REVIEW_AUTOFILL_PROMPT,
                image_jpeg=img,
                max_tokens=200,
                model=used_model,
            )
    except Exception as e:
        return {"ok": False, "error": "%s auto-fill failed: %s" % (agent_router._provider_label(provider), e),
                "provider": provider, "model": used_model}, 502
    desc = (text or "").strip()
    if not desc:
        return {"ok": False, "error": "%s returned an empty description" % agent_router._provider_label(provider),
                "provider": provider, "model": used_model}, 502
    return {"ok": True, "description": desc, "provider": provider, "model": used_model, "id": item_id}, 200


def review_train(item, description, illegible=False, index_id=None):
    """Turn a reviewed crop into supervised examples and queue high-priority LoRA training.

    Saves the crop durably under review_labels/, encodes it with tx1-img-embed inside
    the training job when available (visual + text pair), logs the examples, removes
    the item from the review queue, and submits a fix_model-priority job. No API calls.
    """
    item_id = item["id"]
    img = review_queue.get_image_bytes(item_id)
    if not img:
        return {"ok": False, "error": "review image missing"}, 404
    index_id = _review_index(index_id)
    try:
        label_path = os.path.join(_review_labels_dir(), item_id + ".jpg")
        with open(label_path, "wb") as f:
            f.write(img)
    except (IOError, OSError) as e:
        return {"ok": False, "error": "could not save crop: %s" % e}, 500

    # Encode the crop now (local tx1-img-embed, when installed) so the visual
    # example is on disk before the item leaves the queue.
    emb = ""
    if lora_trainer.img_embed_binary() and lora_trainer.mmproj_path():
        try:
            er = web_trainer.encode_image_embedding(label_path)
            if er.get("ok") and er.get("out"):
                emb = er["out"]
        except Exception:
            emb = ""
    if illegible:
        reply = REVIEW_ILLEGIBLE_REPLY
        if description:
            reply += " Note: " + description[:300]
        source = "review_illegible"
    else:
        reply = description
        source = "review_label"
    pairs = [
        {"prompt": REVIEW_PROMPT, "reply": reply},
        {"prompt": "Describe what you see in this zoomed-in camera crop.", "reply": reply},
    ]
    if not illegible:
        pairs.append({"prompt": "Identify the object in this close-up camera view.", "reply": reply})

    note = "" if emb else " (no visual embedding; text-only)"
    for i, pr in enumerate(pairs):
        rec = {
            "type": "fix_model_example",
            "source": source,
            "prompt": pr["prompt"],
            "ideal_reply": pr["reply"],
            "review_item": item_id,
            "image_path": label_path,
        }
        if emb:
            rec["image_emb"] = emb
        weight_index.record_example(index_id, rec)

    def worker(job):
        try:
            train_pairs = lora_trainer.training_pairs(index_id)
            focus = []
            for pr in pairs:
                fp = {"prompt": pr["prompt"], "reply": pr["reply"], "source": source}
                if emb:
                    fp["image_emb"] = emb
                focus.append(fp)
            lora_trainer.set_fix_batch_hint(focus_pairs=focus, new_count=len(focus))
            res = lora_trainer.run_training(index_id, pairs=train_pairs, job=job,
                                            reason="fix model (review queue)")
            if res.get("ok"):
                lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), result=res,
                                        message="Learned your review %s for index '%s'%s." % (
                                            "illegible crop" if illegible else "label", index_id, note))
            elif lora_trainer.job_canceled(job):
                lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now(),
                                        message="Review training canceled")
            else:
                lora_trainer.update_job(job, state="error", finished=lora_trainer._now(),
                                        error=res.get("error"),
                                        message="Review training failed: %s" % (res.get("error") or ""))
        except Exception as e:
            lora_trainer.update_job(job, state="error", finished=lora_trainer._now(), error=str(e),
                                    message="Review training crashed: %s" % e)

    if illegible:
        review_queue.record_illegible_fingerprint(item.get("fingerprint"))
    review_queue.delete_item(item_id)
    job, queued, pos = lora_trainer.submit_job(index_id, "fix_model", worker, source="review_queue")
    return {"ok": True, "index": index_id, "job_id": job["job_id"], "queued": bool(queued),
            "queue_position": pos, "queued_count": review_queue.count(),
            "illegible": bool(illegible), "examples": len(pairs)}, 200


def _truthy(v, default):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return default


def register_review_custom_class(img, description, data):
    """Save a reviewed crop as a custom detector class prototype (local, instant).

    Web-photo enrichment, when requested, runs in a background daemon thread so
    Save & Train returns immediately. Never calls a cloud API.
    """
    if not _truthy(data.get("add_custom_class"), True):
        return {"ok": False, "skipped": True, "error": "custom class disabled for this crop"}
    if not img:
        return {"ok": False, "error": "review image missing"}
    name = data.get("class_name")
    label = custom_classes.normalize_class_label(name) if isinstance(name, str) and name.strip() else ""
    if not label:
        label = custom_classes.normalize_class_label(description)
    if not label:
        return {"ok": False, "error": "could not derive a short class name"}
    try:
        res = custom_classes.add_prototype(label, img, source="review_queue")
    except Exception as e:
        return {"ok": False, "error": str(e)[:160], "label": label}
    if res.get("ok") and _truthy(data.get("enrich_web"), False):
        custom_classes.enrich_in_background(res["label"], 4, CUSTOM_WEB_FETCHER)
        res["web_enrichment"] = "started"
    return res


CUSTOM_WEB_FETCHER = None  # tests inject a mock fetcher; None uses Wikimedia Commons


def custom_class_enrich(label, data):
    clean = custom_classes.normalize_class_label(label) or (label or "").strip().lower()
    if not clean or clean not in custom_classes.class_labels():
        return {"ok": False, "error": "custom class not found", "label": clean, "added": 0}, 404
    try:
        n = int(data.get("max_images", 4))
    except (TypeError, ValueError):
        n = 4
    res = custom_classes.enrich_from_web(clean, max_images=n, fetcher=CUSTOM_WEB_FETCHER)
    return res, (200 if res.get("ok") else 502)


def _load_history_from_store(conv=None):
    """Mirror a saved conversation into HISTORY (legacy in-memory model context)."""
    if conv is None:
        conv = conversation_store.ensure_active()
    items = conversation_store.history_for_model(conv["id"], max_turns=HISTORY_MAX)
    with HISTORY_LOCK:
        del HISTORY[:]
        for m in items:
            HISTORY.append({"role": m["role"], "text": m["text"], "index": m.get("index"), "ts": m.get("ts")})
    return conv


def _where_it_belongs(question, index_id):
    """(index, whether it is another one): the skill that answers this question now. A right answer taught to the one that wrongly
    got it ("What color is an apple" went to the camera) would never be used."""
    try:
        if agent_router.is_followup(question) or index_id == "robot_control":
            return index_id, False
        now = agent_router.decide(question, agent_router.route(question))["index"]
        if weight_index.get_index(now) and now not in (index_id, "robot_control", "vision_overlay"):
            return now, True
    except Exception as e:
        print("[feedback] %s" % e)
    return index_id, False


def _choose_topic(rec, index_id, entry):
    """A person said where this right answer goes. The question goes there as well from now on, and an earlier right answer to it that is
    somewhere else doesn't count any more."""
    q = rec["prompt"]
    if agent_router.is_followup(q) or not q.strip():
        return
    agent_router.record_routing_example(q, index_id, "camera" in (entry.get("tools") or []), source=agent_router.CHOSEN)
    same = agent_router.normalize_route_text(q)
    for e in weight_index.list_indices():
        if e["id"] == index_id or e["id"] == "router":
            continue
        with weight_index._LOCK:
            rows, n = weight_index.load_examples(e["id"], excluded=True), 0
            for r in rows:
                if r.get("type") == "correction" and not r.get("excluded") and agent_router.normalize_route_text(r.get("prompt")) == same:
                    r["excluded"], n = True, n + 1
            if n:
                weight_index.rewrite_examples(e["id"], rows)


def _history_changed(conv):
    """After a reply of this chat was rated or corrected."""
    if conv and conv.get("id") == conversation_store.active_id():
        _load_history_from_store(conv)


def _restore_overlays_for(conv):
    """Show the overlays from the conversation's last drawing reply, unless it is so old that they had gone."""
    last = None
    for m in reversed((conv or {}).get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("overlays") or m.get("clear_overlay")):
            last = m
            break
    if last is None or last.get("clear_overlay") or time.time() - (last.get("ts") or 0) >= MARKS_SHOWN_S:
        return set_overlays([])
    return set_overlays([o for o in last.get("overlays") or [] if not (isinstance(o, dict) and o.get("dashed"))])


def _fix_label(provider):
    p = agent_router.normalize_provider(provider)
    if p:
        return agent_router.PROVIDERS[p]["label"]
    return "Grok" if provider == "grok" else ("Claude" if provider == "claude" else str(provider))


def _record_fix(data, mode, provider, result):
    """Persist a Fix output / Fix model result into the saved conversation."""
    if not isinstance(result, dict):
        return
    label = _fix_label(provider)
    conv, target = conversation_store.find_assistant_message(
        data.get("conversation_id") or None,
        data.get("message_id") or None,
        str(data.get("response") or data.get("bad_reply") or ""),
        str(data.get("prompt") or ""))
    conv_id = conv["id"] if conv is not None else conversation_store.active_id()
    if mode == "model" and result.get("async") and result.get("job_id") and result.get("ok"):
        if target is not None:
            conversation_store.update_message(conv_id, target["id"], {
                "fix_note": "Fix model (%s) started" % label})
        _watch_job_for_conversation(result["job_id"], conv_id, "fix_model", provider,
                                    str(data.get("prompt") or ""), target["id"] if target else None)
        cur = conversation_store.get(conv_id) or {}
        result["conversation_id"] = conv_id
        result["conversation_version"] = cur.get("version")
        return
    if not result.get("ok"):
        return
    if target is not None:
        note = ("Fixed output from %s" if mode == "output" else "Model fix from %s applied") % label
        if mode == "output" and result.get("reply"):
            conv, target = conversation_store.correct_message(conv_id, target["id"], result["reply"], label)
            conversation_store.update_message(conv_id, target["id"], {"fix_note": note})
            result["in_place"] = True
        else:
            conv, target = conversation_store.update_message(conv_id, target["id"], {"fix_note": note})
    if mode == "output" and result.get("reply"):
        meta = conversation_store.assistant_meta(result)
        meta.update({"kind": "fix", "fix_mode": "output", "fix_provider": provider, "in_place": target is not None})
        conv, msg = conversation_store.append_assistant(conv_id, result["reply"], meta)
        if msg is not None:
            result["assistant_message_id"] = msg["id"]
            keep_frame(msg["id"], frame_of(target["id"]) if target else None)       # rating the fixed answer needs it as well
    elif mode == "model":
        meta = conversation_store.assistant_meta(result)
        meta.update({"kind": "fix", "fix_mode": "model", "fix_provider": provider})
        conv, msg = conversation_store.append_assistant(
            conv_id, result.get("summary") or "Model updated.", meta)
    if conv is not None:
        result["conversation_id"] = conv["id"]
        result["conversation_version"] = conv["version"]


def _watch_job_for_conversation(job_id, conv_id, kind, provider, prompt, target_id=None):
    """When a background job ends, save its outcome into the conversation."""
    def _run():
        try:
            st = lora_trainer.wait_for_job(job_id, timeout=7200)
        except Exception:
            return
        try:
            state = (st or {}).get("state")
            res = st.get("result") if isinstance(st.get("result"), dict) else {}
            label = _fix_label(provider) if provider else ""
            if kind == "fix_model":
                if state == "done" and res.get("ok", True):
                    note = "Model weights updated by %s for %s" % (label, res.get("index") or "-")
                    meta = conversation_store.assistant_meta(res)
                    meta.update({"kind": "fix", "fix_mode": "model", "fix_provider": provider,
                                 "source": res.get("source") or ("%s_fix_model" % provider)})
                    if target_id:
                        conversation_store.update_message(conv_id, target_id, {"fix_note": note})
                    conversation_store.append_assistant(conv_id, res.get("summary") or "Model weights updated.", meta)
                    if res.get("reply"):
                        msg = conversation_store.append_assistant(conv_id, res.get("reply"),
                                                                  conversation_store.assistant_meta(res))[1]
                        if msg and target_id:
                            keep_frame(msg["id"], frame_of(target_id))
                elif target_id:
                    msg = (st or {}).get("message") or ("Training canceled" if state == "canceled" else "Fix model failed")
                    conversation_store.update_message(conv_id, target_id, {"fix_note": msg})
            elif kind == "learn":
                if state == "done":
                    meta = {"kind": "fix", "fix_mode": "learn", "source": "web training"}
                    conversation_store.append_assistant(
                        conv_id, res.get("summary") or (st or {}).get("message") or "Web training finished.", meta)
        except Exception:
            pass

    t = threading.Thread(target=_run)
    t.daemon = True
    t.start()
    return t


def _history_snapshot():
    with HISTORY_LOCK:
        return list(HISTORY)


FRAMES_DIR = os.path.join(weight_index.INDEX_ROOT, "frames")
FRAMES_MAX = 200


def _frame_path(message_id):
    mid = str(message_id or "")
    return os.path.join(FRAMES_DIR, mid + ".jpg") if re.match(r"^[A-Za-z0-9_-]{1,80}$", mid) else None


def keep_frame(message_id, jpeg):
    """Keep the picture an answer was about, for rating or fixing it later. The newest FRAMES_MAX stay."""
    path = _frame_path(message_id)
    if not path or not jpeg:
        return
    try:
        os.makedirs(FRAMES_DIR, exist_ok=True)
        with open(path, "wb") as f:
            f.write(jpeg)
        files = [os.path.join(FRAMES_DIR, n) for n in os.listdir(FRAMES_DIR) if n.endswith(".jpg")]
        for old in sorted(files, key=os.path.getmtime)[:-FRAMES_MAX]:
            os.remove(old)
    except OSError as e:
        print("[chat] can't keep the picture: %s" % e)


def frame_of(message_id):
    path = _frame_path(message_id)
    try:
        with open(path, "rb") as f:
            return f.read()
    except (OSError, TypeError):
        return None


def _remember_turn(text, result):
    idx = result.get("index")
    now = time.time()
    with HISTORY_LOCK:
        HISTORY.append({"role": "user", "text": text, "index": idx, "ts": now})
        HISTORY.append({"role": "assistant", "text": result.get("reply") or "", "index": idx, "ts": time.time()})
        if len(HISTORY) > HISTORY_MAX:
            del HISTORY[:-HISTORY_MAX]


def _note_context(result):
    if not isinstance(result, dict):
        return
    with HISTORY_LOCK:
        total = len(HISTORY)
        if result.get("context_messages") is None:
            result["context_messages"] = 0
        result["history_total"] = total
        LAST_CONTEXT["context_messages"] = int(result.get("context_messages") or 0)
        LAST_CONTEXT["history_messages_used"] = int(result.get("history_messages_used") or 0)


def context_status():
    with HISTORY_LOCK:
        total = len(HISTORY)
        last = dict(LAST_CONTEXT)
    n_ctx = agent_router.llama_context_size()
    return {
        "context_messages": last.get("context_messages", 0),
        "updates": update.WAITING[0],
        "history_messages_used": last.get("history_messages_used", 0),
        "history_total": total,
        "context_size": n_ctx,
        "context_size_source": agent_router.context_size_source(),
    }


def index_summaries():
    summaries = []
    for e in weight_index.list_indices():
        prog = weight_index.index_progress(e)
        summaries.append({
            "id": e.get("id"),
            "name": e.get("name"),
            "description": e.get("description"),
            "has_lora": bool(e.get("path")) and os.path.isfile(os.path.expanduser(e.get("path") or "")),
            "auto_created": prog["auto_created"],
            "example_count": prog["example_count"],
            "min_examples_for_lora": prog["min_examples_for_lora"],
            "ready_for_lora": prog["ready_for_lora"],
            "usage_count": prog["usage_count"],
            "keywords": prog["keywords"],
            "examples_file": e.get("examples_file"),
        })
    return summaries


def status():
    update.page_open()
    dets = VISION.get_latest_detections() if VISION else {
        "detections": [], "status": "vision not started", "detector_ok": False,
        "yolo_enabled": False, "camera_ok": False, "camera_fps": 0, "detect_fps": 0,
    }
    active = weight_index.get_active() or {}
    indices = index_summaries()
    out = dict(dets)
    out["detector_status"] = dets.get("status", "")
    out.update({
        "active_index": active.get("id"),
        "indices": indices,
        "llama_ok": weight_index.llama_health(),
        "loaded_loras": weight_index.get_lora_adapters(),
        "vlm_mode": agent_router.VLM_MODE,
        "model_label": MODEL_LABEL,
        "overlays": get_overlays(),
    })
    out.update(context_status())
    out["training"] = lora_trainer.job_status()
    if isinstance(out["training"], dict):
        try:
            held = lora_trainer.queue_held()
            out["training"]["queue_held"] = held
            out["training"]["paused"] = motion_priority.held()
            out["training"]["paused_by_you"] = lora_trainer.paused()
            out["training"]["in_use"] = motion_priority.in_use()
            out["training"]["pending_restored"] = lora_trainer.restored_pending_count() if held else 0
        except Exception:
            out["training"]["queue_held"] = False
            out["training"]["pending_restored"] = 0
    out["training_busy"] = lora_trainer.training_busy()
    out["auto_train_every"] = lora_trainer.auto_train_every()
    out.update(idle_status_fields())
    try:
        out.update(trt_detector.policy_status())
    except Exception:
        out["responsiveness_mode"] = "idle"
    try:
        _tt, _nl, _tm = lora_trainer.train_resource_settings()
        out["train_threads_next"] = _tt
        out["train_nice_next"] = _nl
    except Exception:
        pass
    try:
        out["router_pending_examples"] = agent_router.router_pending_count()
        out["router_train_every"] = agent_router.router_train_every()
    except Exception:
        pass
    out.update(review_queue.status_fields())
    out["chat_training"] = practice.waiting()
    try:
        out.update(custom_classes.status_fields())
    except Exception:
        out["custom_classes_count"] = 0
    try:
        trt_st = trt_detector.status()
        trt_st["daemon"] = trt_detector.daemon_status()
        out["trt_detector"] = trt_st
    except Exception as e:
        out["trt_detector"] = {"available": False, "binary": None, "engine": None,
                               "model": "yolov5n", "error": str(e)[:120]}
    try:
        sg_snap = SCENE_GRAPH.snapshot()
        out["scene_graph"] = {
            "track_count": sg_snap.get("track_count", 0),
            "free_space": (sg_snap.get("free_space") or {}).get("status", "clear"),
            "moving": bool((sg_snap.get("motion") or {}).get("moving")),
            "fps": sg_snap.get("fps", 0.0),
        }
    except Exception:
        out["scene_graph"] = {"track_count": 0, "free_space": "clear", "moving": False, "fps": 0.0}
    out.update(agent_router.model_selection_status())
    try:
        out.update(conversation_store.status_fields())
        out["chat_waiting"] = chat_turns.waiting()
    except Exception as e:
        out["conversation_error"] = str(e)
    return out


def stop_camera():
    """Stop the capture loop and release the CSI camera so nvargus-daemon frees it."""
    v = VISION
    if v is None:
        return False
    try:
        for extra in (v.second, v.third):
            if extra is not None:
                extra.stop()
        v.stop()
        return True
    except Exception:
        return False


def stop_everything(reset_base=False, stand_still=False):
    """Before he exits. Returns (what was stopped, whether the E-stop had to be set). See Handler._shutdown()."""
    svc, estop = robot_service.SERVICE, False
    if stand_still and svc is not None:
        estop = svc.others_moving() is not None
        svc.stop_all(by_controls=True)
    speech.stop()
    music.stop()
    voice.stop()
    sim_mode.stop()
    robot_service.stop(reset_base)
    drive_to.stop()
    around.stop()
    map_share.stop()
    robolink.stop()
    terminal.TERMINAL.stop()
    awareness.stop()
    faces.stop()
    try:
        stopped = lora_trainer.cancel_all_processes(stop_llama=True)
    except Exception as e:
        stopped = {"error": str(e)}
    cam = stop_camera()
    if isinstance(stopped, dict):
        stopped["camera_released"] = bool(cam)
    SHUTTING_DOWN.set()
    stopped_idle = stop_idle_watcher()
    if isinstance(stopped, dict):
        stopped["idle_watcher_stopped"] = bool(stopped_idle)
    return stopped, estop


POWEROFF = [None]         # "poweroff" or "reboot": what the TX1 does once the agent has stopped


def power_why(what):
    """Why he can't do this: "restart" (himself), "reboot" or "poweroff" (the TX1). None if he can."""
    if what == "restart":
        return None if os.environ.get("AGENT_CAN_UPDATE") == "1" else update.request_restart()["error"]
    if update.service_can_power() or update.can_sudo():
        return None
    return ("Twisty may not do this yet. Restart the TX1 once from its own screen (power symbol at the top right). After that it works."
            if os.path.exists(update.UNIT) else "This needs your password. In a terminal run: sudo " + what)


POWER_WAIT_S = 6.0        # said, not pressed: it may have been heard wrong, and nobody can talk him back on
POWER_SAID = [None]       # what he does when that is over: [what]. A list of its own for each time, so that an old timer finds out
POWER_WORDS = {"restart": ("restart", "on"), "reboot": ("restart the TX1", "on"), "poweroff": ("shut down", "on. After that only the power button or switching the power off and on wakes me")}
POWER_LOCK = threading.Lock()


def power_said(what):
    """Somebody told him to restart or shut down. Returns the answer."""
    why = power_why(what)
    if why:
        return why
    if robot_service.SERVICE is not None:
        robot_service.SERVICE.halt()
    mine = [what]
    with POWER_LOCK:
        POWER_SAID[0] = mine
    t = threading.Timer(POWER_WAIT_S, _power_now, (mine,))
    t.daemon = True
    t.start()
    return "I %s in %d seconds. Say \"cancel\" to keep me %s." % (POWER_WORDS[what][0], POWER_WAIT_S, POWER_WORDS[what][1])


def power_cancel():
    """Whether there was something to cancel."""
    with POWER_LOCK:
        was, POWER_SAID[0] = POWER_SAID[0], None
    return was is not None


def _power_now(mine):
    with POWER_LOCK:
        if POWER_SAID[0] is not mine:
            return
        POWER_SAID[0] = None
    what = mine[0]
    if what == "restart":
        res = update.request_restart()
        if not res["ok"]:
            conversation_store.append_assistant(None, res["error"], {"source": "robot base", "index": "robot_control"})
            return
    else:
        POWEROFF[0] = what
    try:
        stop_everything(reset_base=what == "restart", stand_still=True)
    except Exception as e:
        print("[power] stopping: %r" % e)
    schedule_exit(SERVER)


REST_LOCK = threading.Lock()


def go_to_sleep():
    """See rest.py. Returns the answer."""
    svc = robot_service.SERVICE
    if svc is not None and svc.others_moving():
        return "Somebody is driving me with the %s, so I stay awake." % robot_service.WHO[svc.others_moving()]
    with REST_LOCK:
        if not rest.asleep():
            ROBOT_PENDING[0] = None
            drive_to.stop()
            around.stop()
            if svc is not None:
                svc.halt()
                if ((svc.status().get("stat") or {}).get("autonomy")):
                    svc.disarm()
            rest.sleep()
            t = threading.Thread(target=_sleeping, name="sleep")
            t.daemon = True
            t.start()
    lis = speech.LISTENER
    hears = lis is not None and lis.on and lis.mic
    return "Good night. My cameras are off and I go on training. " + \
        ("I only listen for \"%s, wake up\" now." % lis.wake.capitalize() if hears else "I have no microphone now, so wake me on this page, or drive me.") + \
        ("" if agent_router.get_idle_auto_learn() or operator_queued() else " But nothing is queued, and learning in idle time is off on the Training tab.")


def wake_up(aloud=False):
    """Returns the answer. aloud: nobody else will say it."""
    with REST_LOCK:
        if not rest.asleep():
            return "I'm awake."
        rest.wake()
        note_activity()
        if VISION is not None:
            VISION.woken()
        if awareness.MAP is not None:
            awareness.MAP.woken()
    t = threading.Thread(target=note_user_input)     # training makes room. That can take seconds
    t.daemon = True
    t.start()
    if aloud:
        voice.greet(5.0)
    return voice.greeting()


def _sleeping():
    """Until he wakes: makes room for training, and wakes him when somebody drives him or something moves him."""
    try:
        motion_priority.end_hold()
        motion_priority.use_over()
        trt_detector.reset_user_activity()
        LAST_ACTIVITY_TS[0] = 0.0
        trt_detector.apply_trt_policy(True)
        relief.NET.let_go("he is asleep")
    except Exception as e:
        print("[sleep] %r" % e)
    while rest.asleep() and not SHUTTING_DOWN.is_set():
        svc = robot_service.SERVICE
        try:
            by = svc.human_control() if svc is not None else None
            if by and (max(abs(by["x"]), abs(by["y"])) > 10 or max(abs(by["left"]), abs(by["right"])) > 0.16) or svc is not None and svc.agent_moving():
                wake_up(True)
                return
        except Exception as e:
            print("[sleep] %r" % e)
        time.sleep(0.2)


def stop_by_chat():
    """Somebody typed "stop" and more. He stops at once, like at "Twisty stop", before the rest is looked at.
    Returns what to say about it, "" if he stood still."""
    on, svc = power_cancel(), robot_service.SERVICE
    ROBOT_PENDING[0] = HELD_BACK[0] = None          # what he had asked about, or could not do
    said = ""
    if svc is not None:
        moving = svc.agent_moving() or svc.others_moving()
        res = svc.stop_all()
        said = (res.get("message") or res.get("error") or "") if moving else ""
    return " ".join(t for t in (said, "OK, I stay on." if on else "") if t)


def power_reply(text):
    """The answer if this is about sleeping, waking, restarting or shutting down, else None. Written to him, anything else wakes him."""
    cmd = robot_language.parse(text) or {}
    if POWER_SAID[0] is not None and (cmd.get("cmd") in ("halt", "estop") or robot_language.answer(text) is False):
        if power_cancel():
            if cmd.get("cmd") == "estop":
                return None                 # and that as well
            return "OK, I stay on."
    if cmd.get("cmd") != "power":
        return None
    return go_to_sleep() if cmd["what"] == "sleep" else wake_up() if cmd["what"] == "wake" else power_said(cmd["what"])


def _exit_worker(server, delay):
    time.sleep(delay)
    alive.stop()
    try:
        if server is not None:
            server.shutdown()
            server.server_close()
    except Exception:
        pass
    stop_camera()
    if POWEROFF[0]:
        print("Switching the TX1 off." if POWEROFF[0] == "poweroff" else "Restarting the TX1.")
        try:
            if update.service_can_power():
                with open(os.path.join(weight_index.INDEX_ROOT, "power"), "w") as f:
                    f.write(POWEROFF[0])
            else:
                subprocess.call(["sudo", "-n", "systemctl", POWEROFF[0]], stdin=subprocess.DEVNULL, timeout=20)
        except Exception as e:
            print("%s failed: %s" % (POWEROFF[0], e))
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


def schedule_exit(server, delay=0.35):
    """Exit shortly after the shutdown response is sent.

    AGENT_TEST_NO_EXIT=1 keeps the process alive so unit tests can call
    POST /api/shutdown without killing the test runner.
    """
    if os.environ.get("AGENT_TEST_NO_EXIT") == "1":
        return False
    t = threading.Thread(target=_exit_worker, args=(server, delay))
    t.daemon = True
    t.start()
    return True


def _signal_shutdown(signum, frame):
    # Do not call server.shutdown() here: the handler runs on the main thread,
    # which is inside serve_forever(), and that would deadlock.
    if SHUTTING_DOWN.is_set():
        return
    SHUTTING_DOWN.set()

    def _cleanup_and_exit():
        alive.stop()
        speech.stop()
        music.stop()
        voice.stop()
        sim_mode.stop()
        robot_service.stop()
        drive_to.stop()
        around.stop()
        map_share.stop()
        robolink.stop()
        terminal.TERMINAL.stop()
        awareness.stop()
        faces.stop()
        people_track.stop()
        stop_perception_loop(wait_s=1.0)
        stop_idle_watcher(wait_s=1.0)
        try:
            lora_trainer.cancel_all_processes(stop_llama=True)
        except Exception:
            pass
        stop_camera()
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)

    t = threading.Thread(target=_cleanup_and_exit)
    t.daemon = True
    t.start()



# ------------------------------------------------------------------ idle camera auto-learn

LAST_ACTIVITY_TS = [time.time()]
IDLE_STATE = {
    "last_look_ts": 0.0,
    "last_note": "",
    "thread": None,
}
IDLE_STOP = threading.Event()
IDLE_LOCK = threading.Lock()


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def idle_learn_seconds():
    return max(1.0, _env_float("AGENT_IDLE_LEARN_SECONDS", 90))


ROBOT_PENDING = [None]     # (steps, expiry) waiting for "go"
ROBOT_CONFIRM_S = 30.0


def _robot_model(messages, grammar):
    """The local model with every adapter off. Raises RuntimeError if it is unavailable."""
    if not agent_router.LLM_LOCK.acquire(timeout=10):
        raise RuntimeError("busy")
    try:
        return agent_router.llama_chat(messages, lora=web_trainer._base_lora_request(), max_tokens=80,
                                       temperature=0.0, timeout=30, grammar=grammar)
    finally:
        agent_router.LLM_LOCK.release()


def _until_he_sees(svc, cmd, spoken):
    """Start turning or driving until he sees something. Returns what to say, or None: that was no order to move."""
    thing = re.sub(r"^(?:a|an|the|my|your|some|any) ", "", cmd["see"])
    who = thing in ("me", "us", "somebody", "anybody", "someone", "anyone")
    query = "person" if who else thing
    # Every word must belong to the thing: a detector that knows chairs can't tell a wheel chair or a red one.
    known = trt_detector.known_thing(query)
    if not known:
        if not cmd["asked"]:
            return None                     # "look for a job"
        hint = " It is on my map, so you can say \"go to the %s\"." % thing if awareness.MAP is not None and awareness.MAP.find_thing(thing) else \
            " I can look for a person, chair, car, motorcycle, dog and about 75 other things, and what you teach the detector."
        return "My object detector doesn't know what %s looks like, so I didn't move.%s" % (cmd["see"], hint)
    if not trt_detector.available():
        return "I can't look for things while I move, because my object detector isn't installed. I didn't move."
    if not trt_detector.running():
        trt_detector.begin()
        return "My object detector isn't ready yet, so I can't look for %s. I didn't move. Ask me again in a moment." % ("you" if who else thing)
    if seek.SEEK is None:
        return "I can't look for things now."
    why = (svc.arm_by_voice() if spoken else None) or svc.why_blocked()
    return why or seek.SEEK.start(cmd["do"], "you" if thing in ("me", "us") else cmd["see"], lambda seen: trt_detector.match_detections(seen, query), cmd["speed"])


def _seek_look():
    """What the detector sees in a picture taken now, or None. It is paused for motion, but here motion needs it."""
    got = VISION.fresh_frame() if VISION is not None else None
    if got is None:
        SEEK_WHY[0] = "my camera gives no picture"
        return None
    if got[0] == SEEK_FRAME[0]:
        return None                         # the same picture again says nothing about where he is now
    if not trt_detector.running():
        relief.NET.let_go("the object detector needs the memory")
    jpeg = vision_detector.small_jpeg(got[1], 640, 85)
    seen, why = trt_detector.look_moving(jpeg)
    if seen is None:
        if SEEK_WHY[0] != "my object detector doesn't work: " + why:
            print("[seek] no look: %s" % why)
        SEEK_WHY[0] = "my object detector doesn't work: " + why
        return None
    SEEK_FRAME[0] = got[0]
    SCENE_GRAPH.update(seen, frame_jpeg=jpeg)          # the boxes on the page
    return seen


def _seek_told(text):
    """How it ended goes into the conversation, and the detector rests again while he may go on moving."""
    trt_detector.need(0)
    conversation_store.append_assistant(None, text, {"source": "robot base", "index": "robot_control"})
    voice.say(text)


def _around_told(text):
    conversation_store.append_assistant(None, text, {"source": "robot base", "index": "robot_control"})
    voice.say(text)


SEEK_FRAME, SEEK_WHY = [None], [""]


def _sure(data, text):
    """Heard, but neither his name nor the order was clear (speech.py): he asks first. Returns what he says, (the order,) once it was confirmed, or None."""
    pending = ROBOT_PENDING[0]
    if pending is not None and pending[0][0] == "say":
        ROBOT_PENDING[0] = None
        yes = robot_language.answer(text) if time.monotonic() < pending[1] else None
        if yes is not None:
            return (pending[0][1],) if yes else "OK, I don't do that."
    if data.get("unsure") is not True:
        return None
    ROBOT_PENDING[0] = ("say", text), time.monotonic() + ROBOT_CONFIRM_S
    return "I'm not sure I heard that right. Did you say \"%s\"? Say \"go\" or \"cancel\"." % text


def robot_plan_waiting():
    """Whether "cancel" means something now."""
    if POWER_SAID[0] is not None:
        return True
    p = ROBOT_PENDING[0]
    return p is not None and time.monotonic() < p[1]


HELD_BACK, HELD_BACK_S = [None], 120.0          # (what he was told to do and couldn't, until when a message may be about that)


def _told(svc, text, for_api=False, spoken=False):
    """Do that. If he can't now, a later message may ask for it again."""
    reply, how = _robot_chat_reply(svc, text, for_api, spoken)
    if how == "direct command" and reply and hasattr(svc, "why_blocked") and reply == svc.why_blocked():
        HELD_BACK[0] = text, time.monotonic() + HELD_BACK_S
    return reply, how


def robot_chat_reply(svc, text, for_api=False, spoken=False):
    """Returns (reply, how), or (None, None) if the message is not for the robot."""
    held, HELD_BACK[0] = HELD_BACK[0], None
    now, pending = time.monotonic(), ROBOT_PENDING[0]
    if held is None or now >= held[1] or for_api:
        return _told(svc, text, for_api, spoken)
    cmd = (robot_language.parse(text) or {}).get("cmd")
    if cmd is not None and cmd != "ask" or pending is not None and now < pending[1]:
        return _told(svc, text, for_api, spoken)            # another command, or the answer to a question of his
    svc.planning = True                     # clears the TX1 for a moment
    motion_priority.note_motion()
    try:
        meant = meaning.same(held[0], text, _robot_model if cmd is None else None)      # "ask": may be an order of its own
    except Exception as e:
        print("[robot] what that meant: %s" % e)
        meant = None
    finally:
        svc.planning = False
    if meant == "yes":
        return _told(svc, held[0], False, spoken)
    if meant is None:
        HELD_BACK[0] = held                 # about something else. What he was told may still come up
        return _told(svc, text, for_api, spoken)
    why = svc.why_blocked()
    if why and not spoken:
        HELD_BACK[0] = held[0], now + HELD_BACK_S
        return why, "local planner"
    ROBOT_PENDING[0] = (("again", held[0], text), time.monotonic() + ROBOT_CONFIRM_S)
    return "Do you mean I should do this now: \"%s\"? Say \"go\" or \"cancel\", and I remember what you meant." % held[0], "local planner"


def _robot_chat_reply(svc, text, for_api=False, spoken=False):
    pending, ROBOT_PENDING[0] = ROBOT_PENDING[0], None
    if pending is not None and time.monotonic() < pending[1]:
        yes = robot_language.answer(text)
        if yes is not None:
            again = pending[0] if isinstance(pending[0], tuple) else None
            if again:
                meaning.learn(again[1], again[2], yes)
                if yes:
                    return _told(svc, again[1], False, spoken)
            if not yes:
                if pending[0] == "way" and drive_to.DRIVE:
                    drive_to.DRIVE.stop("")
                return "OK, I won't move.", "direct command"
            why = svc.arm_by_voice() if spoken else None
            if pending[0] == "way":
                res = {"ok": False, "error": why} if why else drive_to.DRIVE.go()
                return res.get("error") or "On my way. Say \"Twisty stop\" to stop me.", "his map"
            return why or robot_service.run_command(svc, {"cmd": "plan", "steps": pending[0]}), "confirmed plan"
    cmd = robot_language.parse(text)
    if cmd is not None and cmd["cmd"] == "until" and not for_api:
        reply = _until_he_sees(svc, cmd, spoken)
        if reply is not None:
            return reply, "direct command"
        cmd = None
    if cmd is not None and cmd["cmd"] in ("around", "creep"):
        if for_api or around.AROUND is None:
            return None, None
        return ((svc.arm_by_voice() if spoken else None) or around.AROUND.start(cmd["cmd"])
                or ("I find out how slowly I can turn. That takes a few minutes. I may turn around twice, and I drive a little forward and back." if cmd["cmd"] == "creep" else
                    "I turn slowly once around and take photos for my map. That takes a few minutes.") + " Say \"Twisty stop\" to stop me."), "his map"
    where = planner.destination(text) if not for_api and (cmd is None or cmd["cmd"] == "ask") else None
    if where and awareness.MAP is not None and drive_to.DRIVE is not None:
        hits = awareness.MAP.find_thing(where)
        if hits:
            why = svc.arm_by_voice() if spoken else None
            res = {"ok": False, "error": why} if why else drive_to.DRIVE.plan(thing=hits)
            if not res["ok"]:
                return res["error"], "his map"
            ROBOT_PENDING[0] = ("way", time.monotonic() + 60)
            return "I know a way to the %s, it is on my map on the Map tab. Say \"go\" and I drive there, or \"cancel\"." % where, "his map"
    if where:
        # A guess at the driving steps would send him blindly.
        return "I don't know where the %s is. Add it to my map on the Map tab, or tap the spot there. You can also tell me the steps, like \"drive forward for 2 seconds, then turn left\"." % where, "his map"
    if cmd is None or (cmd["cmd"] in ("ask", "refuse") and for_api) or (cmd["cmd"] == "resume" and not svc.paused()):
        return None, None
    why = svc.arm_by_voice() if spoken and cmd["cmd"] in ("plan", "ask") else None
    if why:
        return why, "direct command"
    if cmd["cmd"] != "ask":
        return robot_service.run_command(svc, cmd, spoken), "direct command"
    why = svc.why_blocked()
    if why:
        return why, "direct command"
    svc.planning = True      # clears the TX1 for planning
    motion_priority.note_motion()
    try:
        steps = robot_language.translate(cmd["text"], _robot_model)
    except Exception as e:
        print("[robot] planning failed: %s" % e)
        return "The local model isn't available to work that out. " + robot_language.EXAMPLE, "local planner"
    finally:
        svc.planning = False
    if svc.paused():
        return robot_service.TAKEN_OVER, "local planner"
    if chat_turns.current() is not None:
        chat_turns.current().commit()
    if not steps:
        return "I couldn't turn that into a movement, so I didn't move. " + robot_language.EXAMPLE, "local planner"
    ROBOT_PENDING[0] = (steps, time.monotonic() + ROBOT_CONFIRM_S)
    return ("I think you mean: %s. Say \"go\" to do it or \"cancel\"." % robot_language.describe(steps)), "local planner"


USER_INPUT_PATHS = set([
    "/api/chat", "/api/detect", "/api/feedback", "/api/fix", "/api/learn", "/api/index",
    "/api/overlay", "/api/train/cancel", "/api/review-queue",
])


# Buttons that ask for training: he doesn't wait first because he was just used. Looking after his training is no use of him.
TRAIN_NOW_PATHS = ("/api/fix", "/api/learn", "/api/train/lesson")


def note_use():
    """A person uses him: training waits. See motion_priority.py."""
    if not rest.asleep():
        motion_priority.note_use()


def _no_idle_work():
    return motion_priority.held() or lora_trainer.paused()


def note_user_input(path="", answers=True):
    """User provided input: enter active mode, yield/free RAM, then wake TRT if RAM allows.
    answers: False if he has the answer already, so that nothing has to make room or start for it."""
    note_activity()
    if path in ("", "/api/chat", "/api/detect"):
        note_use()
    try:
        trt_detector.note_user_activity()
    except Exception:
        pass
    if not answers:
        return
    # 1) Always yield CPU from a running trainer first.
    try:
        lora_trainer.yield_running_trainer_to_user()
    except Exception:
        pass
    # 2) If training is using the RAM and free RAM is under the floor, pause a
    #    low-priority background job (never a user Fix/Learn job) and re-queue it.
    try:
        if lora_trainer.training_busy():
            free_mb = trt_detector.available_ram_mb()
            if free_mb is not None and free_mb < trt_detector.trt_min_free_mb():
                lora_trainer.preempt_idle_training_for_ram(wait_s=2.5)
    except Exception:
        pass
    # 3) Then apply the TRT wake/pause policy with whatever RAM is now free.
    try:
        busy = lora_trainer.working()
        trt_detector.apply_trt_policy(busy, start=True)
    except Exception:
        pass


def note_activity():
    if rest.asleep():
        return                          # his answer "Good night" must not hold up training
    LAST_ACTIVITY_TS[0] = time.time()


def page_version():
    """Changes when web_ui.html does, so that a page that was opened before an update notices."""
    try:
        st = os.stat(WEB_UI_PATH)
        return "%d-%d" % (st.st_mtime, st.st_size)
    except OSError:
        return ""


def idle_status_fields():
    enabled = agent_router.get_idle_auto_learn()
    return {
        "idle_auto_learn": bool(enabled),
        "asleep": rest.asleep(),
        "idle_last": idle_learning.last().get("text") or "",
        "page": page_version(),
        "following": bool(people_track.FOLLOW and people_track.FOLLOW.on),
        "faces_waiting": faces.PEOPLE.waiting() if faces.PEOPLE else 0,
        "idle_last_at": idle_learning.last().get("when") or 0,
        "idle_note": IDLE_STATE.get("last_note") or "",
    }


def _grab_camera_jpeg():
    v = VISION
    if v is None:
        return None
    try:
        jpg = v.get_latest_raw_jpeg(max_width=512, quality=80)
    except Exception:
        jpg = None
    return jpg or None


def clear_training_queue():
    """Takes out all that waits. What he works on now goes on. The drives are back under New drives."""
    rec, n = drive_recorder.RECORDER, 0
    for j in lora_trainer.scheduler_snapshot()[1]:
        n += bool(lora_trainer.remove_job(j["job_id"]).get("ok"))
    drives = rec.clear_queue() if rec else 0
    return {"ok": True, "removed": max(n, drives)}


def _ahead_jpeg(width=512, quality=80):
    """(picture, whether it is not the main one) to recognize and describe things in. With a camera beside the main one that looks ahead it is that one: the
    main one then sees little but floor."""
    v = VISION
    third = getattr(v, "third", None)
    if v is not None and third is not None and simulator.TWO_AHEAD:
        jpg = third.jpeg(width, quality)
        if jpg:
            return jpg, True
    try:
        return (v.get_latest_raw_jpeg(max_width=width, quality=quality) or None) if v is not None else None, False
    except Exception:
        return None, False


def _sensors():
    """What he can sense with at this moment, in words."""
    out = []
    if VISION:
        s = VISION.second.state() if VISION.second else {}
        main = "the floor camera, looking down in front of me" if simulator.TWO_AHEAD else "the main camera"
        out.append(main if VISION.camera_ok else main + " (no picture now)")
        if s.get("live"):
            out.append("the %s, %s" % (s["name"].lower() or "second camera", "looking backward" if s["points"] == "back" else "which nobody has told me the direction of"))
    if VISION and VISION.third and VISION.third.frame() is not None:
        out.append("the front camera, looking ahead")
    if lidar.SCANNER and lidar.SCANNER.set["on"]:
        out.append("the laser scanner" + ("" if lidar.SCANNER.dots() else " (it measures nothing now)"))
    if gyro.GYRO.live():
        out.append("the motion sensor, which feels how I turn")
    if speech.LISTENER is not None and speech.LISTENER.mic:
        out.append("the microphone")
    if _wheels_told() is not None:
        out.append("what the wheels are told to do")
    return "I can use " + "; ".join(out) + "." if out else "I have no working sensor now."


def _wheels_told():
    svc = robot_service.SERVICE
    return None if svc is None else svc.wheels()


def _wheels_since(since):
    """All that the wheels were told since then, see RobotService.told_since."""
    svc = robot_service.SERVICE
    if svc is None or since is None:
        return time.monotonic(), []
    now, parts = svc.told_since(since)
    return now, [(dt, None) for dt, _ in parts] if _wheels_idle() else parts


def _sensors_now():
    """For the drives that are recorded, all that he measures: around him by the laser scanner ("scan") and the depth camera ("deep"), how fast he turns ("spin") and
    whether he feels that he rolls ("rolls") by the motion sensor, and where he is by all of them together ("odo": metres and radians from anywhere), with what of
    that was really measured, not only taken from the wheels ("saw": w the way, t the turn). What isn't there is left out."""
    out, s, m = {}, lidar.SCANNER, awareness.MAP
    if s is not None and s.set["on"]:
        dots = s.dots()
        if dots:
            out["scan"] = drive_recorder.around(dots)
    if gyro.GYRO.live():
        out["spin"] = round(math.degrees(gyro.GYRO.rate), 1)
        rolls = gyro.GYRO.rolls()
        if rolls is not None:
            out["rolls"] = int(rolls)
    if m is not None:
        if not simulator.TWO_AHEAD:
            out["main"] = "front"
        deep = m._deep
        if deep and not deep[2] and time.monotonic() - deep[3] < 1.0:
            out["deep"] = drive_recorder.around((x / 100.0, y / 100.0) for x, y, top in deep[0].tolist() if top)
        out["odo"] = [round(float(v), 4) for v in m.odo]
        if m.fusion is not None:
            by = m.fusion.state()
            out["saw"] = ("w" if by["way"] else "") + ("t" if by["turn"] else "")
        else:
            out["saw"] = {"gyro": "t", "wheels": "", "": ""}.get(m.by, "wt")
    out["ages"] = _ages()
    return out


def _about_him():
    """What a recording of bag.py needs to be understood later: how he is built and set."""
    m, g, d = awareness.MAP, gyro.GYRO, depth.DEPTH
    out = {"commit": update.START, "sizes": simulator.sizes(), "mounts": {"main": simulator.mount(), "back": simulator.mount(True)}, "two_ahead": bool(simulator.TWO_AHEAD),
           "cameras": dict((k, c) for k, c in (("main", VISION.camera_source), ("back", VISION.second and VISION.second.camera), ("front", VISION.third and VISION.third.camera))),
           "lenses": simulator.LENS, "map": m.m.get("map") if m is not None else None, "lidar": dict(lidar.SCANNER.set) if lidar.SCANNER is not None else None,
           "gyro": {"zero": g.zero, "up": g.up, "scale": g.scale, "lessons": g.lessons}}
    if sensors.SENSORS is not None:
        out["mounts"]["front"] = sensors.SENSORS.face_place()[0]
    deep = d.newest() if d is not None else None
    if deep:
        out["depth"] = {"lens": deep[1], "sits": deep[2], "size": d.size}
    try:
        with open(awareness._turn_file(), encoding="utf-8") as f:
            out["camera_turn"] = json.load(f)
    except (OSError, IOError, ValueError):
        pass
    return out


def _ages():
    """How many seconds ago each of his sensors measured what it says now."""
    now, at, s, d = time.monotonic(), {}, lidar.SCANNER, depth.DEPTH
    for name, got in (("main", VISION.fresh_frame() if VISION else None), ("back", VISION.second.frame() if VISION and VISION.second else None),
                      ("front", VISION.third.frame() if VISION and VISION.third else None)):
        if got is not None:
            at[name] = got.at
    turn = s.newest() if s is not None and s.set["on"] else None
    if turn:
        at["scan"] = turn[1]
    deep = d.newest() if d is not None else None
    if deep:
        at["deep"] = deep[3]
    if gyro.GYRO.live():
        at["spin"] = gyro.GYRO.counts_at()
    return dict((k, round(max(0.0, now - v), 3)) for k, v in at.items())


def _wheels_idle():
    """He is told to move, but nothing changes ahead, and the motion sensor feels nothing: he is switched off or stuck. One of them alone may be wrong.
    Then what the wheels are told still counts, or he would stay where he was on his map while a person drives him."""
    rec, m = drive_recorder.RECORDER, awareness.MAP
    if rec is None or not rec.still or m is not None and m.by not in ("", "wheels", "gyro"):
        return False
    if gyro.GYRO.live() and (abs(gyro.GYRO.rate) > 0.03 or gyro.GYRO.rolls()):
        return False
    return True


def _feels_moving():
    """Whether the motion sensor feels that he turns or rolls, None if it can't tell."""
    if not gyro.GYRO.live():
        return None
    return abs(gyro.GYRO.rate) > 0.03 or gyro.GYRO.rolls()


def _view_ahead():
    """JPEG of the camera that looks ahead, "" if it has no picture now, None if the main camera is the one that looks ahead."""
    third = VISION.third if VISION else None
    return None if third is None else third.jpeg(320, 60) or ""


def _camera_frame():
    """(number, picture) as it came from the camera, or None. Not to be written to."""
    return VISION.fresh_frame() if VISION is not None else None


def _faces_wait():
    """Planning and driving by himself need all the processor time. While a person drives he looks now and then: that is when he meets people."""
    drive = drive_to.DRIVE
    return motion_priority.held() or drive is not None and drive.state in ("looking", "going") or around.busy()


def _faces_slow():
    """While he trains he looks less often. Never not at all: he trains most of the time, and people come by."""
    return motion_priority.held() or lora_trainer.working() and not trt_detector.is_user_active()


def _drives_himself():
    return robot_service.SERVICE is not None and robot_service.SERVICE.agent_moving()


def _on_the_move():
    svc = robot_service.SERVICE
    return svc is not None and bool(svc.agent_moving() or svc.others_moving())


def _may_ask():
    """Whether a question of his own fits in now."""
    svc = robot_service.SERVICE
    wheels = svc.wheels() if svc is not None else None
    return not (chat_turns.waiting() or CHAT_INFLIGHT[0] or robot_plan_waiting() or wheels and max(abs(wheels[0]), abs(wheels[1])) > 6)         # a stick at rest isn't quite 0


def _ask_in_chat(text, face):
    """A question of his own about a face, in the conversation that is open. Returns where it is, or None: not now."""
    if not _may_ask():
        return None
    conv, msg = conversation_store.append_assistant(None, text, {"source": "who is there", "face": face, "face_img": "face=" + face})
    voice.say(text.split(" Say \"")[0], asks=True)          # he listens for the name then, see speech.py
    return [conv["id"], msg["id"]] if msg else None


def _tell_in_chat(text, source="his timers"):
    """Something he says by himself, such as that a timer is over."""
    msg = conversation_store.append_assistant(None, text, {"source": source})[1]
    return voice.say(text, anyway=True) or msg is not None


def _follow_tell(text):
    return _tell_in_chat(text, "who he follows")


def _follow_ask(text, q):
    """Which of these people, with their photos. See people_track.Follow."""
    if not _may_ask():
        return None
    hint = " Say \"Twisty, yes\" or \"Twisty, no\", or tap below." if q["n"] == 1 else " Tap the photo, or say \"Twisty, the one on the left\"."
    conv, msg = conversation_store.append_assistant(None, text + hint, {"source": "who he follows", "follow": q})
    voice.say(text, asks=True)
    return [conv["id"], msg["id"]] if msg else None


def _follow_told(ref, text, n):
    """That question is answered or over: the message shows what came of it."""
    msg = conversation_store.update_message(ref[0], ref[1], {})[1]
    if msg and msg.get("follow"):
        conversation_store.update_message(ref[0], ref[1], {"follow": dict(msg["follow"], done=text or "Not answered.", pick=n)})


def _follow_known(name):
    p = faces.PEOPLE.named(name) if faces.PEOPLE is not None and faces.PEOPLE.set["on"] else None
    return (p["id"], p["name"]) if p and p["pictures"] else None


FOLLOW_FRAME = [None]


def _follow_see(now):
    """Who stands before him in a picture taken now, for people_track.py: by the camera that looks ahead, with all that measures distances."""
    note_use()                              # training waits
    third = VISION.third if VISION is not None else None
    ahead = simulator.TWO_AHEAD and third is not None and third.frame() is not None
    got = third.frame() if ahead else _camera_frame()
    if got is None:
        return "my camera gives no picture"
    if FOLLOW_FRAME[0] == (ahead, got[0]):
        return None
    mount = sensors.SENSORS.face_place()[0] if ahead and sensors.SENSORS is not None else None if ahead else simulator.mount()
    if mount is None:
        return "I don't know how my front camera sits"
    if not trt_detector.available():
        return "my object detector isn't installed"
    if trt_detector.too_old():
        why = trt_detector.rebuild()
        if why:
            return why
    if not trt_detector.running():
        relief.NET.let_go("the object detector needs the memory")
        people_track.FOLLOW.starting = True
    stood = awareness.MAP.odo_at(vision_detector.taken(got)) if awareness.MAP is not None else (0.0, 0.0, 0.0)        # when it was taken: to look at it takes a while
    found, why = trt_detector.look_moving(vision_detector.small_jpeg(got[1], 640, 85), 10.0)
    people_track.FOLLOW.starting = False
    if found is None:
        return "my object detector doesn't work: " + why
    FOLLOW_FRAME[0] = ahead, got[0]
    img, np = got[1], people_track.np
    deep = depth.DEPTH.newest() if depth.DEPTH is not None else None
    if deep is not None:
        raw, lens, sits, at = deep
        deep = depth.points(raw, lens, 6.5).dot(depth.axes(sits)) + np.array(depth.eye(sits)) if time.monotonic() - at < 0.6 and not sits["back"] else None
    beams = [b[:3] for b in lidar.SCANNER.beams() if b[3]] if lidar.SCANNER is not None else []
    known = []
    if faces.PEOPLE is not None:
        with faces.PEOPLE.lock:
            known = [(s.who, faces.PEOPLE._name(s), list(s.box)) for s in faces.PEOPLE.here() if s.state == "known" and s.cam == ("up" if ahead else "")
                     and time.time() - s.last < 0.4 + faces.PEOPLE.ms / 1000.0]
    lens = stitch.Lens(mount, img.shape[1], img.shape[0])
    return got[0], img, people_track.looks(img, found, lens, deep, np.array(beams) if beams else None, known), stood


def _face_told(ref, name, picture):
    """That question is answered: the message shows the name instead of asking."""
    conversation_store.update_message(ref[0], ref[1], {"face": None, "face_img": picture or None, "face_name": name or None})


def _boxes_seen():
    """What the detector sees at this moment."""
    snap = SCENE_GRAPH.snapshot()
    if snap["age_s"] is None or snap["age_s"] > 2.0:
        return []
    return [t for t in snap["tracks"] if not t["missed"] and t["conf"] >= awareness.MAP_SURE]


def _map_picture(provider, system, text, jpeg, what="look"):
    """The pictures for his map, shown to the chosen API in one request. Only the buttons Look around, Re-stitch and Name everything lead here."""
    provider = agent_router.normalize_provider(provider) or agent_router.get_active_selection()[0]
    if not agent_router.provider_ready(provider):
        raise RuntimeError("%s has no API key yet. Add one under Settings." % agent_router.PROVIDERS[provider]["label"])
    model = agent_router.resolve_call_model(provider, with_image=True)
    button = api_use.asked("Re-stitch his map") if what == "restitch" else api_use.asked("Name everything on his map") if what == "names" else api_use.asked("Look around, on his map")
    with button:
        got = agent_router._extract_json_object(agent_router.call_provider(provider, system, text, image_jpeg=jpeg, max_tokens=2500 if what == "look" else 6000, model=model, json_mode=True))
    if got is None:
        raise RuntimeError("%s did not answer with a map" % agent_router.PROVIDERS[provider]["label"])
    return got


def his_map(data=None):
    """The state of his map for the page, with the way that he is going."""
    data = data if isinstance(data, dict) else {}
    if data.get("action") == "go":
        if rest.asleep() and data.get("do") != "stop":
            wake_up()
        if data.get("do") in ("around", "creep"):
            drive_to.stop()
            why = around.AROUND.start(data["do"]) if around.AROUND else "It is not running."
        elif data.get("do") != "stop" and around.AROUND is not None and around.AROUND.busy():
            why = "He is turning around for his map. Press Stop first, or wait until he is done."     # a finger on the map must not end that
        else:
            if around.AROUND is not None and around.AROUND.busy():
                print("[around] stopped with the button on the page")
            around.stop()
            why = drive_to.request(data, later=True)     # looking for a way can take seconds: the page doesn't wait for it
        out = awareness.request()
        if why:
            out.update(ok=False, error=why)
            map_msgs.refused(why)
    elif data.get("action") == "creep":
        why = creep.forget_hand() if data.get("reset") else creep.set_by_hand(data.get("kind"), data.get("which"), data.get("percent"))
        out = awareness.request()
        if why:
            out.update(ok=False, error=why)
    elif data.get("action") == "share":     # "where" is the button that sends a photo to the app, see map_share.py
        why = map_share.SHARE.act(data, lambda: VISION.get_latest_raw_jpeg(800, 82) if VISION else None) if map_share.SHARE else "It is not running."
        out = awareness.request()
        if why:
            out.update(ok=False, error=why)
    else:
        if data.get("action") in ("map", "clear", "pose", "restitch") and data.get("do") != "mapping":
            drive_to.stop()                 # the way was found on the map as it was
            if around.AROUND is not None and around.AROUND.busy():
                print("[around] stopped by a change of the map: %s %s" % (data.get("action"), data.get("do") or ""))
            around.stop()
        out = awareness.request(data)
    if drive_to.DRIVE is not None and out.get("size"):
        out["go"] = drive_to.DRIVE.show()
        turn = around.AROUND
        if turn is not None and not out["go"]["state"] and (turn.busy() or time.monotonic() - turn.ended < 300):
            out["go"] = turn.show()
    if robot_service.SERVICE is not None:
        out["arms"] = dict(robot_service.SERVICE.arms_at)
    out["creep"] = creep.words(creep.known())
    out["creep_set"] = {"now": creep.table(), "hand": creep.by_hand(), "found": creep.found() is not None}
    if map_share.SHARE is not None:
        out["share"] = map_share.SHARE.state()
    second = VISION.second if VISION else None
    out["eyes"] = {"front": bool(VISION and VISION.fresh_frame() is not None), "back": bool(second and second.set["points"] == "back" and second.behind() is not None)}
    if sensors.SENSORS is not None and VISION and VISION.third and VISION.third.frame() is not None:
        out["eyes"]["up"] = sensors.SENSORS.face_place()[0]
    return out


def _ready_answer(text, data):
    """His answer to a greeting, other small talk or a question about himself, which he says without the model and without looking, or None."""
    if data.get("index") or agent_router.explicit_external_provider(text, *[data.get(k) for k in ("ask_grok", "ask_claude", "ask_api", "provider")]) is not None \
            or local_agent.detect_direct_command(text):
        return None
    return training_sets.known_index(text)[1]


def _look(text):
    """(what he recognizes and knows of what is around him, the picture, which camera took it: "" is the main one) for a question: from the camera that it is about."""
    dets = VISION.get_latest_detections() if VISION else None
    img = VISION.get_latest_raw_jpeg(max_width=512, quality=80) if VISION else None
    sg_summary = SCENE_GRAPH.prompt_summary()
    if sg_summary:
        dets = dict(dets) if isinstance(dets, dict) else {"detections": list(dets or [])}
        dets["scene_graph"] = sg_summary
    second = getattr(VISION, "second", None)
    behind = second.jpeg() if second and BEHIND.search(text) and second.set["points"] == "back" else None
    if behind:                      # the boxes belong to the other picture
        img, dets = behind, {"detections": [], "scene_graph": "This picture is from the camera that looks backward: it shows what is behind the robot."}
        sg_summary = dets["scene_graph"]
    elif VISION and BACKWARD.search(text):      # another picture doesn't show that
        img, dets, sg_summary = None, None, ""
    third = getattr(VISION, "third", None)
    above = third.jpeg() if third and not behind and not BACKWARD.search(text) and (UPWARD.search(text) or simulator.TWO_AHEAD and not DOWNWARD.search(text)) else None
    if above:                       # what he looks at is ahead of him. The camera beside it sees the floor before his wheels
        seen = {}
        if agent_router.keyword_route(text)["use_vision"] and trt_detector.available() and not lora_trainer.working():
            if trt_detector.running():
                seen = trt_detector.detect_jpeg(above, timeout=3.0)
            else:                       # it takes up to half a minute to start. The model has the picture, so the answer doesn't wait for it
                trt_detector.begin()
        img, dets = above, {"detections": (seen.get("detections") or []) if seen.get("ok") else [], "scene_graph": "This picture is from the front camera: it looks ahead."}
        sg_summary = dets["scene_graph"]
    around = awareness.MAP.summary() if awareness.MAP else ""
    close = awareness.MAP.close_words() if awareness.MAP else ""
    if close:
        around = (around + ". " if around else "") + "Measured close to him: " + close
    if around:
        dets = dict(dets) if isinstance(dets, dict) else {"detections": list(dets or [])}
        dets["scene_graph"] = (sg_summary + "\n" if sg_summary else "") + "From his map, may be out of view: " + around
    return dets, img, "second" if behind else "third" if above else ""


def _greetings():
    """What he answers to greetings and thanks. Recorded like the lines of not_yet.py, so that he says it at once and not only when his voice is loaded."""
    out = []
    for text in ("hello", "good morning", "good afternoon", "good evening", "good night", "goodbye", "thank you", "how are you", "huh"):
        a = training_sets.small_answer(text)
        if a and a not in out:
            out.append(a)
    return out


def _guest_not_ready():
    if rest.asleep():
        return "I am asleep now, and a guest can't wake me."
    svc, drive = robot_service.SERVICE, drive_to.DRIVE
    if svc is not None and svc.agent_moving() or drive is not None and drive.state == "going":
        return "I am driving, and I need my head for that. Ask me again when I have stopped. I can still tell you what I am doing."      # the language model also plans what he does
    state = "loading" if lora_trainer.RELOADING[0] else weight_index.llama_state(agent_router.LLAMA_URL, 1)
    return not_yet.answer("model") if state == "loading" else not_yet.NOT_RUNNING if state else None


NEAR = re.compile(r"^(?:(?:hey |ok )?twisty,? )?(?:what(?:'s| is| things are| do you know is)|is there (?:anything|something)|what do you have) (?:(?P<near>(?:all )?(?:around|near|nearby|close to|next to|beside)(?: you)?|on your map)|(?:to|on) your (?P<side>left|right)(?: side)?)(?: now| right now)?$")


def _guest_near(text):
    """What is around him by his map, for a guest who asks. Reading only: awareness.MAP.chat(), which others get, also takes corrections."""
    s = re.sub(r"\s+", " ", text.lower().replace(u"\u2019", "'")).strip(" .!?")
    if not awareness.MAP:
        return None
    m = re.match(r"^(?:(?:hey |ok )?twisty,? )?(?:where(?:'s| is| are)|how far (?:away )?(?:is|are)) (?:the |your |a )?([a-z' -]{2,40}?)(?: from you| away)?$", s)
    if m:
        return awareness.MAP.where(m.group(1))
    m = NEAR.match(s)
    if not m:
        return None
    if m.group("side"):
        return awareness.MAP.close_words({"left": (5, 6, 7), "right": (1, 2, 3)}[m.group("side")]) or None
    got, close = awareness.MAP.summary(), awareness.MAP.close_words()
    return " ".join((["From my map: %s." % got] if got else []) + (["Close to me: " + close] if close else [])) or None


DOING = re.compile(r"^(?:(?:so|and|hey|hi|ok),? )?(?:twisty,? )?(?:what(?:'s| is| are|'re) (?:you|he|twisty) (?:doing|up to|busy with|working on)|where(?:'s| is| are|'re) (?:you|he|twisty) (?:going|driving|headed|heading)(?: to)?"
                   r"|(?:are you|is he|is twisty) (?:driving|moving|mapping|busy|standing still|parked|asleep|sleeping|awake|stopped|going somewhere|being driven|learning|training|exploring)(?: by yourself| yourself| by hand| a map| somewhere)?"
                   r"|who(?:'s| is) (?:driving|controlling|steering)(?: you| him| twisty)?|why (?:are you|did you|have you|is he|did he) (?:not moving|stop|stopped|standing still|moving|driving))(?: here| there)?(?: right now| now| at the moment)?,?(?: twisty)?$")


PLACE = re.compile(r"^(?:(?:so|and|hey|hi|ok),? )?(?:twisty,? )?where (?:are you|is (?:he|twisty|the robot|this robot))(?: now| right now| at the moment| at)?(?: twisty)?$")
PRIVATE = re.compile(r"\bpass ?(?:word|code|phrase)s?\b|\bip (?:address|number)|\bwi-?fi\b|\bssid\b|\bapi keys?\b|\b(?:your|his|its|the robot's|the owner's|home) (?:\w+ )?(?:ip|address|location|url|link|network|phone number|e-?mail|owner|operator|creator|builder|maker)\b"
                     r"|\bwhat (?:city|town|state|street|country|address) (?:are|is|do|does) (?:you|he|it|this|the robot|twisty)\b|\bwhere (?:do|does) (?:you|he|it|the owner|the robot|twisty) live\b"
                     r"|\bwho (?:owns|built|made|created|programmed|designed) (?:you|him|it|this|the robot|this robot|twisty)\b|\bwhose robot\b")
NOT_TOLD = "I don't tell guests that: anything about my owner, my passwords, my network or my address."


def _said_last(conversation_id):
    """His last answer in a conversation."""
    conv = conversation_store.resolve(conversation_id or None) or {}
    return next((conversation_store.plain(m.get("content")) for m in reversed(conv.get("messages") or []) if m.get("role") == "assistant"), "")


def _his_place(text):
    """Where he is, by his map, if somebody asks that."""
    if not PLACE.match(re.sub(r"\s+", " ", text.lower().replace(u"\u2019", "'")).strip(" .!?")):
        return None
    w = awareness.MAP
    near = [n for d in (0, 90, 180, 270) for n in w.toward(d, 45, 1)] if w and w.trusted() else []
    said = "I know where I am on my map. Near me there: %s." % "; ".join(near) if near else \
        "I know where I am on my map, but it has no names for what is near me." if w and w.trusted() else "I don't know where I am right now: I haven't found my place on my map."
    training_sets.TOLD.append(said)
    return said


def _guest_himself(text):
    """What a guest may hear about him that isn't in his list of facts."""
    s = text.lower().replace(u"\u2019", "'")
    if PRIVATE.search(s):
        return NOT_TOLD
    if SENSORS.match(training_sets.as_you(text).strip()):
        said = _sensors()
        training_sets.TOLD.append(said)
        return said
    return _his_place(text)


def _guest_doing(text):
    """What he is doing, for a guest who asks: from what he knows of himself, so also while he drives and without the language model."""
    if not DOING.match(re.sub(r"\s+", " ", text.lower().replace(u"\u2019", "'")).strip(" .!?")):
        return None
    if rest.asleep():
        return "I am asleep."
    svc, drive, w = robot_service.SERVICE, drive_to.DRIVE, awareness.MAP
    now = svc.status() if svc is not None else {}
    stat = now.get("stat") or {}
    hand = svc.human_control() if svc is not None else None
    maps = " I add what I see to my map on the way." if w and w.m["mapping"] and w.placed() and not w.unsure else ""
    if stat.get("estop") or now.get("estop_pending"):
        return "I am standing still, because my emergency stop is on."
    if around.busy():
        return "I am turning on the spot by myself, to look around."
    if drive is not None and drive.state == "going":
        return "I am driving to %s by myself.%s" % ("a spot on my map" if drive.name == "the spot you tapped" else drive.name, maps)
    if svc is not None and svc.agent_moving():
        step = now.get("step") or ""
        if " until he sees " in step:           # it may be somebody's name
            return "I am looking for something, by myself."
        return "I am moving by myself." + maps
    if hand and svc._pushed(hand):
        return "Somebody is driving me by hand%s.%s" % ({"xbox": " with the Xbox controller", "joy": " with my joystick"}.get(hand["by"], ""), maps)
    learns = " I am learning from what I was taught." if lora_trainer.working() else ""
    if not now.get("fresh"):
        return "I can't tell whether I am moving: I have no connection to my wheels now." + learns
    return "I am standing still." + learns


SCENE = re.compile(r"^(?:(?:so|and|hey|hi|ok),? )?(?:twisty,? )?(?:(?:can you |could you |please )?(?:tell me |describe )?what (?:do |can |are |does )?(?:you|he|twisty|(?:your|the|his) [a-z]+ camera) (?:see|sees|seeing|looking at|notice)|what(?:'s| is| are|'re)(?: (?:there|that))?"
                   r"|(?:can you |could you |please )?describe (?:the |your |this )?(?:room|scene|surroundings|view|place|area|picture|workshop|garage)|(?:is|are) (?:there )?(?:anybody|anyone|somebody|someone|anything|something|people)(?: there)?"
                   r"|(?:do|can) you see (?:anybody|anyone|somebody|someone|anything|something|people))(?P<rest>(?:,? (?:in|on|at|of|to|the|a|your|you|him|front|ahead|behind|back|floor|ground|there|here|around|right|now|room|view|camera|picture|with|from|through|near|twisty|moment))*)$")
SURE = 0.45         # from here on he tells a guest that something is there


def _asks_scene(text):
    """Whether somebody wants to know what there is to see, and not something about one thing in it."""
    s = re.sub(r"\s+", " ", text.lower().replace(u"\u2019", "'")).strip(" .!?")
    m = SCENE.match(s)
    return bool(m and (not re.search(r"what(?:'s| is| are|'re)\b", s) or re.search(r"\b(?:see|seeing|looking|noticing|there|here|front|ahead|behind|back|around|near|room|view|picture|floor|ground)\b", s)))


def _plain_scene(text, index=None):
    """Whether _sees() answers this. Not if somebody taught him an answer to it, or chose who answers."""
    return not index and _asks_scene(text) and not training_sets.known_index(text)[1]


def _call_it_a_guess(result, jpeg, text=""):
    """What the small language model says about a picture is often wrong, and without a picture it makes something up. He says so."""
    if result.get("index") == "general" and result.get("source") == "local" and result.get("reply") and not result.get("error") and not result.get("tool_used") \
            and result.get("route_method") not in ("local_tool", "known_answer", "taught") and lookups.is_fact(text):
        result["reply"] += conversation_store.UNCHECKED         # nothing was found, see lookups.py, so he made that up
        return
    if result.get("index") != "vision_scene" or result.get("source") != "local" or result.get("route_method") in ("local_tool", "known_answer") \
            or not result.get("reply") or result.get("error") or result.get("overlays") or result.get("tool_used") or (result.get("trt_detector") or {}).get("ok"):
        return
    result["reply"] += conversation_store.GUESS if jpeg and agent_router.VLM_MODE else conversation_store.UNSEEN


def _count_words(labels):
    """"a chair, 2 bottles"."""
    out = []
    for n in sorted(set(labels), key=labels.index):
        k = labels.count(n)
        out.append("%d %s" % (k, "people" if n == "person" else n if n.endswith("s") else n + "s") if k > 1 else n if n.endswith("s") else ("an " if n[:1] in "aeiou" else "a ") + n)
    return ", ".join(out)


def _asked_camera(text):
    """(which camera a question is about, its picture, or None, why there is none)"""
    if not VISION:
        return "", None, "My cameras are off, so I can't see anything."
    second, third = getattr(VISION, "second", None), getattr(VISION, "third", None)
    if BEHIND.search(text):
        name, jpeg = "back", second.jpeg() if second and second.set["points"] == "back" else None
        return name, jpeg, None if jpeg else "I get no picture from behind me now, so I can't tell."
    ahead = third is not None and (UPWARD.search(text) or simulator.TWO_AHEAD and not DOWNWARD.search(text))
    jpeg = third.jpeg() if ahead else VISION.get_latest_raw_jpeg(max_width=512, quality=80)
    name = "front" if ahead or not simulator.TWO_AHEAD else "floor"
    return name, jpeg, None if jpeg else "I get no picture from my %s camera now, so I can't tell." % name


def _sees(text):
    """(what there is to see where somebody asks about, the picture, or None). From his detector and his map only: the small language model
    takes a dark workshop for a road sign."""
    name, jpeg, why = _asked_camera(text)
    if why:
        return why, None
    got = trt_detector.detect_jpeg(jpeg, timeout=3.0) if trt_detector.available() and not lora_trainer.working() else {}
    labels = [str(d.get("label") or "") for d in got.get("detections") or [] if (d.get("conf") or 0) >= SURE and d.get("label")]
    w, known = awareness.MAP, []
    if w and w.trusted() and name != "floor":
        known = w.toward(180 if name == "back" else 0)
    out = []
    if labels:
        out.append("With my %s camera I recognize %s." % (name, _count_words(labels)))
    elif got.get("ok"):
        out.append("I get a picture from my %s camera, but I recognize nothing in it for sure." % name)
    elif got.get("ready") is False:
        out.append("I get a picture from my %s camera, but my object detector isn't ready yet, so I can't name what is in it. Ask me again in a moment." % name)
    else:
        out.append("I get a picture from my %s camera, but I can't name what is in it right now." % name)
    if known:
        out.append("From my map, %s me: %s." % ("behind" if name == "back" else "ahead of", "; ".join(known)))
    return " ".join(out), jpeg


def _guest_view(text):
    """(what he recognizes, the picture) for the language model, if a guest asks something about the picture. Otherwise his answer."""
    why = _asked_camera(text)[2]
    return why or (_look(text)[:2] if agent_router.VLM_MODE and not _asks_scene(text) else _sees(text)[0])


def _about_view(text):
    """Whether the words name a direction or a camera, which the router may not take for a question about what he sees."""
    return bool(BEHIND.search(text) or UPWARD.search(text))


def _camera_pair(top, after, width=640, quality=70, names=True):
    """The pictures of two cameras from the same moment, see VisionSystem.pair()."""
    try:
        after = float(after)
    except (TypeError, ValueError):
        after = 0.0
    return VISION.pair(top, after, width, quality, names=names) if VISION is not None and top in ("second", "third") else None


def _robolink_frame(camera, width, after=0.0):
    """A picture for the tele-op app, see robolink.py. "up+front" or "back+front": both of the same moment, for his own page."""
    if camera in ("up+front", "back+front"):
        return _camera_pair("third" if camera == "up+front" else "second", after, width, 60, names=False)
    extra = {"back": "second", "up": "third"}.get(camera)
    cam = getattr(VISION, extra, None) if extra else None
    if VISION is None or extra and cam is None:
        return None
    if not width:
        return (cam.frame() if cam else VISION.fresh_frame()) and b""
    return cam.jpeg(width, 60) if cam else VISION.get_latest_raw_jpeg(width, 60)


def _map_detect(jpeg):
    """Boxes of the detector in a picture that he kept while he drove, or None if it has to wait."""
    if not trt_detector.available() or trt_detector.daemon_paused() or motion_priority.moving():
        return None
    got = trt_detector.detect_jpeg(jpeg)
    return got.get("detections") or [] if got.get("ok") else None


def _map_lesson(provider, jpeg, words):
    """What an API saw in a picture for his map also teaches the local model to describe that picture."""
    index_id = _review_index()
    path = agent_router.save_snapshot(index_id, jpeg, tag="api") if words else ""
    if path:
        weight_index.record_example(index_id, {"type": "api_answer", "source": "%s_map" % (agent_router.normalize_provider(provider) or agent_router.get_active_selection()[0]),
                                               "prompt": "What do you see?", "response": words, "ideal_reply": words, "image_path": path})
        lora_trainer.maybe_auto_train(index_id)


def operator_queued():
    """Whether anything trains or waits for it, drives that are queued but have no job yet included."""
    rec = drive_recorder.RECORDER
    return lora_trainer.training_busy() or bool(rec is not None and rec.waits())


def idle_learn_tick(now=None):
    """One idle check: guess what is in view and study captioned web pictures of it (idle_learning.py).

    Uses only the local model. Returns a short reason string (for tests/status).
    """
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    if _no_idle_work():
        return "motion"
    if not agent_router.get_idle_auto_learn():
        return "disabled"
    if now - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return "active"
    if trt_detector.is_user_active(now):
        return "user_active"
    if now - IDLE_STATE["last_look_ts"] < _env_float("AGENT_IDLE_LEARN_COOLDOWN", 180):
        return "cooldown"
    if operator_queued():
        return "training"
    if not weight_index.llama_health():
        return "llama_down"
    jpeg = _ahead_jpeg()[0] or _grab_camera_jpeg()
    if not jpeg:
        return "no_frame"
    IDLE_STATE["last_look_ts"] = now
    rec = drive_recorder.RECORDER
    subject = idle_learning.guess(jpeg, rec.any_picture if rec else None,
                                  lambda: time.time() - LAST_ACTIVITY_TS[0] < idle_learn_seconds() or _no_idle_work() or operator_queued())
    if not subject:
        return "nothing_new"
    if operator_queued() or time.time() - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return "active"
    idle_learning.start(subject)
    return "started"


CHAT_INFLIGHT = [0]


def queue_resume_idle_seconds():
    return max(0.0, _env_float("AGENT_QUEUE_RESUME_IDLE_SECONDS", 15))


def maybe_resume_restored_queue(now=None, llama_ok=None):
    """Start restored training jobs once the agent is idle and llama-server is healthy.

    Returns a short reason string (for tests/status).
    """
    now = time.time() if now is None else now
    if not lora_trainer.queue_held():
        return "not_held"
    if SHUTTING_DOWN.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    active, _queued = lora_trainer.scheduler_snapshot()
    if active is not None:
        return "training"
    if CHAT_INFLIGHT[0] > 0:
        return "chat_busy"
    if now - LAST_ACTIVITY_TS[0] < queue_resume_idle_seconds():
        return "active"
    healthy = llama_ok() if llama_ok is not None else weight_index.llama_health()
    if not healthy:
        return "llama_down"
    # Re-check chat right before releasing.
    if CHAT_INFLIGHT[0] > 0 or time.time() - LAST_ACTIVITY_TS[0] < queue_resume_idle_seconds():
        return "active"
    lora_trainer.resume_pending_queue()
    return "resumed"



def maybe_idle_maintenance(now=None):
    """Once an hour, while idle and not training: merge similar indices and prune stale ones."""
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or lora_trainer.shutdown_requested():
        return None
    if trt_detector.is_user_active(now) or lora_trainer.training_busy() or _no_idle_work():
        return None
    res = weight_index.idle_maintenance(now=now)
    if res and (res.get("merged") or res.get("pruned")):
        IDLE_STATE["last_maintenance"] = res
    return res



def maybe_idle_router_training(now=None):
    """Idle time: train the router when it is due. Returns True if a job was queued."""
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return False
    if trt_detector.is_user_active(now) or operator_queued() or _no_idle_work():
        return False
    if not agent_router.get_idle_auto_learn():
        return False
    if now - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return False
    needed, reason = agent_router.router_needs_idle_training(now=now, user_active=False)
    if not needed:
        return False
    job = agent_router.start_idle_router_training(now=now)
    if job:
        IDLE_STATE["last_router_train_reason"] = reason
        IDLE_STATE["last_note"] = "Idle router training queued (%s)" % reason
        return True
    return False


def maybe_more_of_drives(now=None):
    """Idle time: go on with drives he has only learned a part of. True if something was queued."""
    now = time.time() if now is None else now
    rec = drive_recorder.RECORDER
    if rec is None or SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return False
    if trt_detector.is_user_active(now) or operator_queued() or _no_idle_work() or not agent_router.get_idle_auto_learn():
        return False
    if now - LAST_ACTIVITY_TS[0] < idle_learn_seconds() or not weight_index.llama_health():
        return False
    return rec.more() or rec.start_contest() is not None


def maybe_practice(now=None):
    """Idle time: practise what he was taught (practice.py). True if a round was queued."""
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return False
    if trt_detector.is_user_active(now) or operator_queued() or _no_idle_work() or not agent_router.get_idle_auto_learn():
        return False
    if now - LAST_ACTIVITY_TS[0] < idle_learn_seconds() or not weight_index.llama_health() or not practice.start(now):
        return False
    return True


def maybe_exam(now=None):
    """Idle time: test him when his training has changed, at most once a day (exam.py). True if it was queued."""
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return False
    if trt_detector.is_user_active(now) or operator_queued() or _no_idle_work() or not agent_router.get_idle_auto_learn():
        return False
    return now - LAST_ACTIVITY_TS[0] >= idle_learn_seconds() and bool(weight_index.llama_health()) and exam.start(now=now) is not None


def maybe_trial(now=None):
    """Idle time: compare ways to train him (methods.py), at most once a day. True if a trial was queued."""
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return False
    if trt_detector.is_user_active(now) or operator_queued() or _no_idle_work() or not agent_router.get_idle_auto_learn():
        return False
    return now - LAST_ACTIVITY_TS[0] >= idle_learn_seconds() and bool(weight_index.llama_health()) and methods.start(now=now) is not None


def _turns_path():
    return os.path.join(weight_index.INDEX_ROOT, "idle_turns.json")


def _turn_of(kinds, last):
    """The kinds in the order they get a chance: the one after the last comes first."""
    names = [k for k, _ in kinds]
    at = names.index(last) + 1 if last in names else 0
    return kinds[at:] + kinds[:at]


def use_idle_time(now=None):
    """Start one thing to learn, if nothing is queued: the queue always comes first. The router comes first and then every other time,
    as long as it has something to learn, because every question depends on it. Between that practice, web
    training and, once a day, a comparison of training methods take turns. If one has nothing to do, it is the next one's turn. Practice is what he was taught and, every
    other time, the rest of his drives. Whose turn it is survives a restart."""
    if "turn" not in IDLE_STATE:
        try:
            with open(_turns_path()) as f:
                got = json.load(f)
            IDLE_STATE.update(turn=got.get("turn"), practiced=got.get("practiced"), routed=got.get("routed"))
        except (OSError, IOError, ValueError, AttributeError):
            IDLE_STATE.update(turn=None, practiced=None, routed=None)

    def practice_turn():
        for kind, run in _turn_of([("lessons", lambda: maybe_practice(now)), ("drives", lambda: maybe_more_of_drives(now))], IDLE_STATE["practiced"]):
            if run():
                IDLE_STATE["practiced"] = kind
                return True
        return False

    def save():
        try:
            with open(_turns_path() + ".tmp", "w") as f:
                json.dump({"turn": IDLE_STATE["turn"], "practiced": IDLE_STATE["practiced"], "routed": IDLE_STATE.get("routed")}, f)
            os.replace(_turns_path() + ".tmp", _turns_path())
        except (OSError, IOError) as e:
            print("[idle] can't save whose turn it is: %s" % e)

    if maybe_exam(now):                 # takes nobody's turn
        return True
    if not IDLE_STATE.get("routed") and maybe_idle_router_training(now):
        IDLE_STATE["routed"] = True
        save()
        return True
    for kind, run in _turn_of([("practice", practice_turn), ("web", lambda: idle_learn_tick(now) == "started"), ("trial", lambda: maybe_trial(now))], IDLE_STATE["turn"]):
        if run():
            IDLE_STATE.update(turn=kind, routed=False)
            save()
            return True
    if maybe_idle_router_training(now):         # nobody else has anything to do
        IDLE_STATE["routed"] = True
        save()
        return True
    return False


def _idle_loop():
    poll = max(0.2, _env_float("AGENT_IDLE_LEARN_POLL", 5))
    while not IDLE_STOP.is_set() and not SHUTTING_DOWN.is_set():
        try:
            maybe_resume_restored_queue()
        except Exception as e:
            IDLE_STATE["last_note"] = "Queue resume check error: %s" % str(e)[:120]
        try:
            use_idle_time()
        except Exception as e:
            IDLE_STATE["last_note"] = "Idle learning error: %s" % str(e)[:120]
        try:
            maybe_idle_maintenance()
        except Exception:
            pass
        IDLE_STOP.wait(poll)


def start_idle_watcher():
    with IDLE_LOCK:
        t = IDLE_STATE.get("thread")
        if t is not None and t.is_alive():
            return t
        IDLE_STOP.clear()
        LAST_ACTIVITY_TS[0] = time.time()
        t = threading.Thread(target=_idle_loop, name="idle-camera-learn")
        t.daemon = True
        IDLE_STATE["thread"] = t
        t.start()
        return t


def stop_idle_watcher(wait_s=3.0):
    IDLE_STOP.set()
    t = IDLE_STATE.get("thread")
    if t is not None and t.is_alive() and t is not threading.current_thread():
        t.join(wait_s)
    return not (t is not None and t.is_alive())


def _sample_scheduler_state():
    """Collect live TX1 telemetry and current operating mode for the adaptive scheduler."""
    aw = awareness.MAP
    drive = drive_to.DRIVE
    svc = robot_service.SERVICE
    look_age = 0.0
    if aw is not None and hasattr(aw, "topics"):
        a = aw.topics.age("around")
        if a is not None:
            look_age = a
    if drive is not None and hasattr(drive, "topics"):
        da = drive.topics.age("look")
        if da is not None:
            look_age = max(look_age, da)
    driving = bool((drive is not None and drive.state == "going") or (svc is not None and svc.agent_moving()))
    planning = bool((drive is not None and drive.state == "looking") or motion_priority.held())
    listening = bool(motion_priority.TALKS[0]())
    mode = "driving" if driving else "planning" if planning else "listening" if listening else "idle"
    mem = performance.mem_info_mb()
    state = {
        "look_age": look_age,
        "wheel_late": performance.late_gap_s("wheels"),
        "drive_steps_s": float(drive.rate) if (drive is not None and driving) else 0.0,
        "voice_lag": performance.late_gap_s("microphone"),
        "cpu_load": performance.cpu_load(),
        "gpu_load": performance.gpu_load() / 100.0,
        "ram_used": mem["used_frac"],
    }
    return state, mode, mem["free"]


_ADAPTIVE_DETECT = [False]
_ADAPTIVE_DETECT_LOCK = threading.Lock()


def _detector_scheduler_hz():
    """Use the adaptive rate, and give the detector back its fixed rate when adaptive scheduling ends."""
    with _ADAPTIVE_DETECT_LOCK:
        hz = scheduler.knob("detect_hz")
        if hz is not None:
            _ADAPTIVE_DETECT[0] = True
            trt_detector.set_rate(hz)
        elif _ADAPTIVE_DETECT[0]:
            _ADAPTIVE_DETECT[0] = False
            trt_detector.clear_scheduler_rate()
        return hz


def _performance_observe():
    aw, drive, svc = awareness.MAP, drive_to.DRIVE, robot_service.SERVICE
    look_age = None
    if aw is not None and hasattr(aw, "topics"):
        look_age = aw.topics.age("around")
    if drive is not None and hasattr(drive, "topics"):
        da = drive.topics.age("look")
        if da is not None:
            look_age = da if look_age is None else max(look_age, da)
    driving = bool((drive is not None and drive.state == "going") or (svc is not None and svc.agent_moving()))
    planning = bool((drive is not None and drive.state == "looking") or motion_priority.held())
    listening = bool(motion_priority.TALKS[0]())
    mode = "driving" if driving else "planning" if planning else "listening" if listening else "idle"
    return {"look_age": look_age, "drive_steps_s": float(drive.rate) if (drive is not None and driving) else 0.0}, mode


def _scheduler_configure(data):
    out = scheduler.configure(data)
    _detector_scheduler_hz()
    return out


def perception_hz():
    base = max(0.2, min(10.0, _env_float("AGENT_PERCEPTION_HZ", 2.0)))
    sched_hz = _detector_scheduler_hz()
    if sched_hz is not None:
        return max(0.2, min(10.0, float(sched_hz))) if sched_hz > 0.0 else 0.5
    rate = trt_detector.get_rate()
    if rate is not None and rate > 0.0:
        return max(0.2, min(10.0, float(rate)))
    return base


def perception_tick(grab_frame=None, detect_fn=None):
    """One System 1 perception step: run TRT detector (if not training) + update SceneGraph."""
    if SHUTTING_DOWN.is_set() or PERCEPTION_STOP.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    sched_hz = _detector_scheduler_hz()
    if sched_hz is not None:
        if sched_hz <= 0.0:
            return "throttled"
    elif motion_priority.moving():
        return "motion"
    if rest.asleep():
        trt_detector.apply_trt_policy(True)
        return "asleep"
    if lora_trainer.working():
        try:
            pol = trt_detector.apply_trt_policy(True)
        except Exception:
            pol = {"paused": True}
        if pol.get("paused"):
            return "training_paused"
        # User is active and RAM is fine: keep perceiving while training runs.
    else:
        try:
            trt_detector.apply_trt_policy(False)
        except Exception:
            pass
    jpg = (grab_frame or _grab_camera_jpeg)()
    if not jpg:
        return "no_frame"
    dets = []
    if detect_fn is not None:
        res = detect_fn(jpg)
        if isinstance(res, dict) and res.get("ok"):
            dets = res.get("detections") or []
    elif trt_detector.is_available():
        res = trt_detector.detect_jpeg(jpg, timeout=5.0)
        if res.get("throttled"):
            return "throttled"
        if res.get("ok"):
            dets = res.get("detections") or []
    SCENE_GRAPH.update(dets, frame_jpeg=jpg)
    return "ok"


def _perception_loop():
    while not PERCEPTION_STOP.is_set() and not SHUTTING_DOWN.is_set():
        t0 = time.time()
        try:
            st = perception_tick()
        except Exception:
            st = "error"
        period = 1.0 / perception_hz()
        if st in ("training_paused", "asleep", "no_frame", "error"):
            period = max(period, 1.5)
        wait = max(0.05, period - (time.time() - t0))
        PERCEPTION_STOP.wait(wait)


def start_perception_loop():
    if str(os.environ.get("AGENT_PERCEPTION_ENABLED", "1")).strip().lower() in ("0", "false", "no", "off"):
        return None
    t = PERCEPTION_THREAD[0]
    if t is not None and t.is_alive():
        return t
    PERCEPTION_STOP.clear()
    t = threading.Thread(target=_perception_loop, name="system1-perception")
    t.daemon = True
    PERCEPTION_THREAD[0] = t
    t.start()
    return t


def stop_perception_loop(wait_s=2.0):
    PERCEPTION_STOP.set()
    t = PERCEPTION_THREAD[0]
    if t is not None and t.is_alive() and t is not threading.current_thread():
        t.join(wait_s)
    try:
        trt_detector.stop_daemon()
    except Exception:
        pass
    return not (t is not None and t.is_alive())

def _early_ears(device):
    """While his hearing loads: he says so when somebody talks."""
    def told():
        v = voice.VOICE
        text = not_yet.answer("hearing", v.kept if v._maker is None else None) if v is not None else None
        return text if text and v.say(text) else None
    return not_yet.Ears(device, told, lambda: voice.VOICE is not None and voice.VOICE.speaking())


def start_senses(record=True):
    """All that he senses and moves with, and what drives him by it. The simulator (virtual.py) starts the same, on made-up hardware."""
    global VISION
    # Python lets one thread at a time run and changes over every 5 ms. What asks for many short things of OpenCV or numpy, as the laser
    # scanner's matching does, then waits that long each time, and his map comes late.
    sys.setswitchinterval(0.001)
    robot_service.start()
    agent_router.FACTS[:] = [lambda: robot_service.SERVICE.facts() if robot_service.SERVICE is not None else "",
                             lambda reply: robot_service.SERVICE.put_right(reply) if robot_service.SERVICE is not None else reply]
    VISION = vision_detector.get_vision()
    VISION.start()
    if robot_service.SERVICE is not None and record:
        drive_recorder.start(robot_service.SERVICE.human_control, _grab_camera_jpeg, lambda: VISION.camera_error)
        drive_recorder.RECORDER.sensors = _sensors_now
    second = vision_detector.get_second()
    second.start()
    third = vision_detector.get_third()
    third.start()
    relief.GATE.enable()                # draw walls only while he is idle and has memory to spare
    awareness.start(_grab_camera_jpeg, _wheels_told, _boxes_seen, _map_picture, _camera_frame, second.behind,
                    lambda: second.jpeg() if second.behind() else None, _map_lesson, _map_detect)
    awareness.MAP.told = _wheels_since
    if record or os.environ.get("ROBOT_BAG") == "sim":          # in the simulator only if it is asked for
        bag.start(on=lambda: drive_recorder.RECORDER is None or drive_recorder.RECORDER.on, about=_about_him, pose=lambda: awareness.MAP.now,
                  cameras={"main": VISION.fresh_frame, "back": second.frame, "front": third.frame})
    if drive_recorder.RECORDER is not None:
        drive_recorder.RECORDER.ahead = _view_ahead
        drive_recorder.RECORDER.cameras = {"front": lambda: third.jpeg(512, 80) if simulator.TWO_AHEAD else None, "back": lambda: second.jpeg(512, 80) if second.behind() else None}
    for user in (robot_service.SERVICE, drive_recorder.RECORDER):
        if user is not None:
            user.steering = awareness.MAP.steering
    drive_to.start(lambda: robot_service.SERVICE, lambda: awareness.MAP)
    around.start(lambda: robot_service.SERVICE, lambda: awareness.MAP, _around_told)
    seek.start(lambda: robot_service.SERVICE, _seek_look, _seek_told, lambda: drive_to.DRIVE._room(False), lambda: awareness.MAP, lambda: SEEK_WHY[0])


def main_virtual():
    """The robot of the simulator. It has no part in what belongs to the TX1: training, voice, Wi-Fi, Robolink, updates, power."""
    global SERVER
    weight_index.ensure_index()
    try:
        _load_history_from_store()
    except Exception as e:
        print("conversation store load failed: %s" % e)
    start_senses(record=False)
    lookups.start(_tell_in_chat, lambda: [p["name"] for p in list(faces.PEOPLE.people)] if faces.PEOPLE else [])
    sensors.start(lambda: VISION, awareness.camera_moved, lambda: len(awareness.MAP.stitch.views) if awareness.MAP and awareness.MAP.stitch else 0)
    awareness.MAP.depth = depth.start(sensors.SENSORS.sits).take
    awareness.MAP.shape = depth.DEPTH.shape
    awareness.MAP.up = sensors.SENSORS.face_photo
    people_track.start(_follow_see, _follow_ask, _follow_told, _follow_tell, _follow_known)
    start_perception_loop()
    SERVER = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    SERVER.serve_forever()


def main():
    global VISION, SERVER
    performance.name_threads()
    for k in ("MALLOC_ARENA_MAX", "MALLOC_MMAP_THRESHOLD_"):       # from start_agent.sh, for this program and not for the ones it starts
        os.environ.pop(k, None)
    try:
        import cv2
        cv2.setNumThreads(2)        # by itself it takes all four cores for each small step, which costs more than it saves
    except ImportError:
        pass
    weight_index.ensure_index()
    weight_index.ensure_router_index()
    try:
        lora_trainer.set_aside_bad_lessons()
        training_sets.install()
    except Exception as e:
        print("training sets: %s" % e)
    try:
        restored = lora_trainer.restore_persisted_queue()
        if restored.get("count"):
            print("Restored %d training job(s) from last session; they resume when idle." % restored["count"])
    except Exception as e:
        print("training queue restore failed: %s" % e)
    try:
        _load_history_from_store()
    except Exception as e:
        print("conversation store load failed: %s" % e)
    start_senses()
    map_share.start(lambda: awareness.MAP, lambda: bool(robot_service.SERVICE and robot_service.SERVICE.agent_moving()))
    robolink.start(PORT, _robolink_frame)
    wifi.WIFI.changed.append(robolink.moved)
    wifi.WIFI.name = lambda: map_share.settings()["robot_id"]
    wifi.WIFI.start()
    second, third = vision_detector.get_second(), vision_detector.get_third()
    faces.start(_camera_frame, _faces_wait, _ask_in_chat, VISION.show_faces, _faces_slow, _face_told, second.face_frame, second.show_faces, third.face_frame, third.show_faces)
    lookups.start(_tell_in_chat, lambda: [p["name"] for p in list(faces.PEOPLE.people)] if faces.PEOPLE else [])
    sensors.start(lambda: VISION, awareness.camera_moved, lambda: len(awareness.MAP.stitch.views) if awareness.MAP and awareness.MAP.stitch else 0)
    awareness.MAP.depth = depth.start(sensors.SENSORS.sits).take
    awareness.MAP.shape = depth.DEPTH.shape
    awareness.MAP.up = sensors.SENSORS.face_photo
    people_track.start(_follow_see, _follow_ask, _follow_told, _follow_tell, _follow_known)
    camera_set.start(lambda: _ahead_jpeg(512, 85)[0])
    try:
        idle_learning.undo_untested()
    except Exception as e:
        print("[idle] could not undo untested training: %s" % e)
    try:
        pc_train.start()
    except Exception as e:
        print("[cloud] %s" % e)
    start_perception_loop()
    trt_detector.keep_resident()        # starts the detector once, in the background at low priority, when nobody drives him
    start_idle_watcher()
    alive.start([lambda: "Wi-Fi %s, address %s" % tuple(w or "none" for w in wifi.WIFI.where()),
                 lambda: "Robolink %s" % ("direct way open" if robolink.TUNNEL and robolink.TUNNEL.url else "no direct way (%s)" % (robolink.TUNNEL.note or robolink.TUNNEL.why if robolink.TUNNEL else "off")),
                 lambda: simulator.called("front") + (" ok" if VISION.camera_ok else ": %s" % (VISION.camera_error or "no picture"))])
    scheduler.start(_sample_scheduler_state, low_ram_cb=trt_detector.stop_for_low_ram, restore=True)
    performance.OBSERVE[0] = _performance_observe
    performance.FIXED_DETECT[0] = lambda: max(0.2, min(10.0, _env_float("AGENT_PERCEPTION_HZ", 2.0)))
    timers.start(say=lambda text: _tell_in_chat(text, "his routines"), photo=_grab_camera_jpeg)
    performance.start([lambda: dict({"photos": len(awareness.MAP.stitch.views) if awareness.MAP and awareness.MAP.stitch else 0,
                                     "training": bool(lora_trainer.training_busy()), "driving": bool(robot_service.SERVICE and robot_service.SERVICE.agent_moving())},
                                    **(timers.performance_more() or {}),
                                    **({"scheduler": scheduler.status()} if scheduler.enabled() else {}),
                                     detector=trt_detector.resident_status(), relief=relief.GATE.status())])
    sim_mode.start(PORT, lambda: [{"id": m["id"], "name": m["name"] or "A map without a name"} for m in awareness.MAP.all_maps()], awareness.MAP.for_simulator)
    not_yet.hand_over()
    start_robot_status_keeper()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    SERVER = server
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _signal_shutdown)
        except Exception:
            pass
    brake_ear.start(robot_service.SERVICE, _feels_moving)
    brake_sound.start(lambda: robot_service.SERVICE)
    speech.start(PORT, robot_service.SERVICE, robot_plan_waiting, _early_ears).voice = voice.start(lambda: speech.LISTENER.wake, _on_the_move)
    speech.LISTENER.music = voice.VOICE.music = music.start(_drives_himself)
    motion_priority.ANSWERS[0] = lambda: CHAT_INFLIGHT[0] > 0
    voice.VOICE.chatting = motion_priority.TALKS[0] = speech.LISTENER.chatting
    voice.VOICE.keep = not_yet.lines() + _greetings()
    voice.greet(loading=speech.LISTENER.loading)
    update.confirm_later()
    update.look_for_updates()
    print("TX1 agent UI on port %d (%s)" % (PORT, MODEL_LABEL))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        scheduler.stop()
        performance.stop()
        bag.stop()
        alive.stop()
        speech.stop()
        music.stop()
        voice.stop()
        sim_mode.stop()
        robot_service.stop()
        drive_to.stop()
        around.stop()
        map_share.stop()
        robolink.stop()
        terminal.TERMINAL.stop()
        awareness.stop()
        faces.stop()
        people_track.stop()
        stop_perception_loop(wait_s=1.0)
        stop_idle_watcher(wait_s=1.0)
        try:
            lora_trainer.cancel_all_processes(stop_llama=True)
        except Exception:
            pass
        stop_camera()
        server.server_close()


if __name__ == "__main__":
    main()
