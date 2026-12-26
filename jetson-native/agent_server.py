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
  POST /api/shutdown  Exit button: cancel training, stop llama-server, release camera, exit
  GET  /api/conversations        list saved conversations (newest first)
  GET  /api/conversation[?id=]   full saved conversation (default: active)
  POST /api/conversations/new|select|rename|delete   manage saved conversations
  GET  /api/robot/status    robot base link, telemetry, and why it cannot move
  POST /api/robot/estop|clear_estop|arm|disarm|move|arms|halt|resume|record|arm_power|dial   (see robot_service.py)

Python 3.6 compatible (no ThreadingHTTPServer).
"""
import os
import re
import sys
import json
import signal
import time
import socket
import subprocess
import socketserver
import threading
from urllib.parse import parse_qs, unquote, urlparse
from http.server import HTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import weight_index
import lora_trainer
import agent_router
import local_agent
import chat_turns
import conversation_store
import camera_set
import training_sets
import web_trainer
import vision_detector
import zoom_crop
import review_queue
import trt_detector
import custom_classes
import scene_graph
import drive_recorder
import motion_priority
import robot_language
import robot_service
import speech
import update

PORT = int(os.environ.get("AGENT_PORT", "8888"))
MODEL_LABEL = os.environ.get("AGENT_MODEL_LABEL", "SmolVLM-500M" if agent_router.VLM_MODE else "Qwen-0.5B")

VISION = None
HISTORY = []
HISTORY_LOCK = threading.Lock()
HISTORY_MAX = 200
LAST_CONTEXT = {"context_messages": 0, "history_messages_used": 0}
OVERLAYS = []
OVERLAY_LOCK = threading.Lock()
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


def set_overlays(items):
    norm = []
    if isinstance(items, list):
        for it in items:
            n = agent_router._normalize_overlay_item(it)
            if n is not None:
                norm.append(n)
    with OVERLAY_LOCK:
        OVERLAYS[:] = norm
        return list(OVERLAYS)


def get_overlays():
    with OVERLAY_LOCK:
        return list(OVERLAYS)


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
        self._send(code, json.dumps(obj), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path in ("/", "/index.html"):
            self._send_html(load_web_ui())
            return
        if path == "/video_feed":
            self._stream()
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
        if path == "/api/update":
            self._json(update.status())
            return
        if path == "/api/drives":
            rec = drive_recorder.RECORDER
            self._json({"ok": True, "drives": rec.list() if rec else []})
            return
        if path == "/api/camera_set":
            self._json(camera_set.SET.status() if camera_set.SET else {"ok": False, "error": "It is not running."})
            return
        if path == "/api/drives/frame":
            rec, q = drive_recorder.RECORDER, parse_qs(urlparse(self.path).query)
            img = rec.frame(q.get("id", [""])[0], q.get("f", [""])[0]) if rec else None
            if img is None:
                self._json({"ok": False, "error": "frame not found"}, 404)
            else:
                self._send(200, img, "image/jpeg")
            return
        if path == "/api/camera":
            self._json(VISION.cameras() if VISION else {"cameras": [], "camera": None})
            return
        if path == "/api/commands":
            lis = speech.LISTENER
            self._json({"wake": lis.wake if lis else speech.WAKE, "mic": lis.mic if lis else None, "take": robot_language.TAKE[0], "help": robot_language.HELP,
                        "custom": [{"say": k, "do": v} for k, v in sorted(robot_language.CUSTOM.items())]})
            return
        if path == "/api/speech/status":
            self._json(speech.LISTENER.status() if speech.LISTENER else {"on": False, "mic": None})
            return
        if path == "/api/robot/status":
            svc = robot_service.SERVICE
            self._json(svc.status() if svc else {"ok": False, "link": "disabled"})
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
        path = self.path.split("?", 1)[0]
        data = _json_body(self)
        # Robot commands come first: note_user_input() can wait seconds for training to yield.
        if path.startswith("/api/robot/"):
            self._robot(path[len("/api/robot/"):], data)
            return
        if path == "/api/update":
            self._update(data)
            return
        if path == "/api/camera_set":
            cs = camera_set.SET
            act = {"collect": lambda: cs.collect(True), "pause": lambda: cs.collect(False), "discard": cs.discard, "train": cs.train}.get(data.get("action")) if cs else None
            self._json(act() if act else {"ok": False, "error": "unknown action"})
            return
        if path == "/api/drives":
            rec = drive_recorder.RECORDER
            self._json(rec.act(data.get("action"), data.get("ids")) if rec
                       else {"ok": False, "error": "The recorder is not running."})
            return
        if path == "/api/camera":
            self._json(VISION.choose(data.get("camera")) if VISION else {"ok": False, "error": "The camera is not running."})
            return
        if path == "/api/commands":
            self._commands(data)
            return
        if path == "/api/speech":
            lis = speech.LISTENER
            if not lis:
                self._json({"ok": False, "error": "Speech is not running."})
            else:
                self._json(lis.teach_name() if data.get("what") == "name" else lis.review(data) if "what" in data else lis.configure(data))
            return
        if path == "/api/chat/cancel":
            n = chat_turns.cancel(str(data["id"]) if data.get("id") else None)
            self._json({"ok": n > 0, "error": None if n else "He has already answered that."})
            return
        if path == "/api/chat":
            self._chat_turn(path, data)
            return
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
        if path == "/api/poweroff":
            self._poweroff()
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
        elif action == "arm":
            res = svc.arm()
        elif action == "disarm":
            res = svc.disarm()
        elif action == "arms":
            res = svc.arms(data.get("left"), data.get("right"), data.get("seconds", 0.5))
        elif action == "record":
            rec = drive_recorder.RECORDER
            res = rec.set_on(data.get("on") is True) if rec else {"ok": False, "error": "The recorder is not running."}
        elif action == "arm_power":
            res = svc.set_arm_power(data.get("percent"))
        elif action == "dial":
            res = svc.set_dial(data.get("dial"))
        elif action == "halt":
            res = svc.halt(by_controls=True)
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
        instead = chat_turns.correction(text) if chat_turns.waiting() else None
        if instead is not None:
            chat_turns.cancel()
            if not instead:
                self._json({"ok": True, "reply": "", "canceled": True})
                return
            data["message"] = instead
            text = instead
        turn = chat_turns.begin(text, data.get("heard"), data.get("conversation_id") or conversation_store.active_id(), data.get("turn"))
        try:
            if self._robot_chat(data):
                return
            note_user_input(path)
            self._chat(data)
        except chat_turns.Canceled:
            self._json({"ok": True, "reply": "", "canceled": True})
        finally:
            chat_turns.end(turn)

    def _robot_chat(self, data):
        """Answer the message here if it is about moving the robot. See robot_language.py."""
        svc = robot_service.SERVICE
        if svc is None:
            return False
        text = str(data.get("message") or data.get("text") or "")
        reply, how = robot_chat_reply(svc, text, bool(data.get("ask_api") or data.get("ask_grok")), bool(data.get("heard")))
        if reply is None:
            return False
        note_activity()
        result = {"reply": reply, "index": "robot_control",
                  "route_method": how, "source": "robot base", "overlays": []}
        try:
            conv = conversation_store.resolve(data.get("conversation_id") or None)
            if conv is not None:
                if conv["id"] == conversation_store.active_id():
                    _remember_turn(text, result)
                saved, umsg, bmsg = conversation_store.append_turn(conv["id"], text, result, heard=data.get("heard"))
                if saved is not None:
                    result.update(conversation_id=saved["id"], conversation_version=saved["version"],
                                  user_message_id=umsg["id"], assistant_message_id=bmsg["id"],
                                  conversation_title=saved.get("title"))
        except Exception as e:
            result["conversation_save_error"] = str(e)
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
        if data.get("action") == "check":
            svc = robot_service.SERVICE
            self._json(update.status(fetch=True, firmware=((svc.status() if svc else {}).get("stat") or {}).get("fw")))
            return
        if data.get("action") == "page":
            self._json(update.update_page())
            return
        svc = robot_service.SERVICE
        if data.get("action") != "apply":
            self._json({"ok": False, "error": "action must be check, page or apply"}, 400)
        elif svc is not None and (svc.agent_moving() or svc.human_control() is not None):
            self._json({"ok": False, "error": "The robot is being driven. Stop first."})
        else:
            res = update.request(data.get("pull") is True, data.get("scripts"))
            if res["ok"]:
                self._shutdown()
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

    def _poweroff(self):
        # Another web site open in the same browser can send a form here, but not this type.
        svc = robot_service.SERVICE
        if "application/json" not in (self.headers.get("Content-Type") or ""):
            self._json({"ok": False, "error": "JSON only"}, 415)
        elif svc is not None and (svc.agent_moving() or svc.human_control() is not None):
            self._json({"ok": False, "error": "The robot is being driven. Stop first."})
        elif not update.can_sudo():
            self._json({"ok": False, "error": "This needs your password. In a terminal run: sudo poweroff"})
        else:
            POWEROFF[0] = True
            self._shutdown()

    def _shutdown(self):
        """Exit button: stop training, llama-server and the camera, then exit the agent."""
        speech.stop()
        robot_service.stop()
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
        self._json({
            "ok": True,
            "stopped": stopped,
            "message": "Agent, llama-server, and background training stopped.",
        })
        try:
            self.wfile.flush()
        except Exception:
            pass
        schedule_exit(SERVER)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while not SHUTTING_DOWN.is_set():
                jpg = VISION.get_latest_jpeg() if VISION else None
                if jpg is None and VISION is not None:
                    jpg = VISION.placeholder_jpeg()
                if jpg:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpg)).encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                time.sleep(0.08)
        except (BrokenPipeError, ConnectionResetError, socket.error):
            return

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
        text = str(data.get("message") or data.get("text") or "")
        ask = bool(data.get("ask_grok"))
        ask_claude = bool(data.get("ask_claude"))
        ask_api = bool(data.get("ask_api"))
        req_provider = data.get("provider") or None
        if isinstance(req_provider, str):
            req_provider = req_provider.strip().lower() or None
        else:
            req_provider = None
        override = data.get("index") or None
        dets = VISION.get_latest_detections() if VISION else None
        img = VISION.get_latest_raw_jpeg(max_width=512, quality=80) if VISION else None
        sg_summary = SCENE_GRAPH.prompt_summary()
        if sg_summary:
            dets = dict(dets) if isinstance(dets, dict) else {"detections": list(dets or [])}
            dets["scene_graph"] = sg_summary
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
            result = local_agent.handle_local_chat(
                text,
                index_override=override,
                detections=dets,
                history=hist,
                image_jpeg=img,
            )
        if turn is not None:
            turn.commit()
        result["seconds"] = int(round(time.monotonic() - started))
        if result.get("clear_overlay"):
            set_overlays([])
        elif result.get("overlays"):
            set_overlays(result["overlays"])
        if result.get("reply"):
            if is_active:
                _remember_turn(text, result)
            try:
                saved, umsg, bmsg = conversation_store.append_turn(conv_id, text, result, heard=data.get("heard"))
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
            self._json({"ok": False, "available": True, "detections": [], "overlays": get_overlays(),
                        "error": res.get("error") or "detection failed"})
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
        if kind not in ("good", "bad", "correction"):
            self._json({"saved": False, "error": "type must be good or bad"}, 400)
            return
        index_id = data.get("index") or (weight_index.get_active() or {}).get("id") or "general"
        entry = weight_index.get_index(index_id)
        index_id = entry["id"] if entry else "general"
        rec = {
            "type": kind,
            "prompt": str(data.get("prompt") or ""),
            "response": str(data.get("response") or ""),
        }
        if kind in ("good", "bad"):
            rec["rating"] = kind
        if kind == "bad":
            rec["bad_reply"] = rec["response"]
        if kind == "correction":
            rec["correction"] = str(data.get("correction") or "")
            if not rec["correction"].strip():
                self._json({"saved": False, "error": "empty correction"}, 400)
                return
        skip = self._no_training(data) is not None
        if kind != "bad" and not skip and entry and agent_router._index_is_visual(entry, rec["prompt"]):
            seen = frame_of(data.get("message_id"))
            if seen:
                rec["image_path"] = agent_router.save_snapshot(index_id, seen, tag="rated")      # encoded when it is trained on
        path = None if skip else weight_index.record_example(index_id, rec)
        if not skip and kind in ("good", "correction") and rec["prompt"].strip() and index_id != "router":
            try:
                agent_router.record_routing_example(
                    rec["prompt"], index_id,
                    index_id in ("vision_scene", "vision_overlay") or "camera" in (entry.get("tools") or []) if entry else False,
                    source="correction:feedback" if kind == "correction" else "feedback")
            except Exception:
                pass
        out = {"saved": True, "index": index_id, "path": path}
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
                    out["conversation_id"] = conv["id"]
                    out["conversation_version"] = conv["version"]
                    out["message_id"] = msg["id"]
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
        bad_reply = str(data.get("response") or data.get("bad_reply") or "")
        skip = self._no_training(data)
        if skip and mode == "model":
            self._json({"ok": False, "mode": mode, "provider": provider,
                        "error": "This message is excluded from training."})
            return
        index_id = data.get("index") or None
        dets = VISION.get_latest_detections() if VISION else None
        img = frame_of(data.get("message_id"))
        if img:
            dets = None      # it is what he was looking at, not what is in front of him now
        elif VISION is not None:
            try:
                img = VISION.get_latest_raw_jpeg(max_width=512, quality=80)
            except Exception:
                img = None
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
        if result.get("ok") and mode == "output" and result.get("reply"):
            with HISTORY_LOCK:
                HISTORY.append({"role": "assistant", "text": result["reply"], "index": result.get("index"), "ts": time.time()})
                if len(HISTORY) > HISTORY_MAX:
                    del HISTORY[:-HISTORY_MAX]
        if skip:
            agent_router.exclude_from_training(prompt, bad_reply, skip.get("ts") or 0)
        elif isinstance(result, dict) and result.get("ok") and prompt.strip():
            try:
                fixed_idx = result.get("index") or index_id
                if fixed_idx and fixed_idx != "router" and weight_index.get_index(fixed_idx):
                    fe = weight_index.get_index(fixed_idx) or {}
                    agent_router.record_routing_example(
                        prompt, fixed_idx,
                        fixed_idx in ("vision_scene", "vision_overlay") or "camera" in (fe.get("tools") or []),
                        source="correction:fix_" + mode)
            except Exception:
                pass
        try:
            _record_fix(data, mode, provider, result)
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


def _restore_overlays_for(conv):
    """Show the overlays from the conversation's last drawing reply."""
    last = None
    for m in reversed((conv or {}).get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("overlays") or m.get("clear_overlay")):
            last = m
            break
    if last is None or last.get("clear_overlay"):
        return set_overlays([])
    return set_overlays(last.get("overlays") or [])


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
        conv, target = conversation_store.update_message(conv_id, target["id"], {"fix_note": note})
    if mode == "output" and result.get("reply"):
        meta = conversation_store.assistant_meta(result)
        meta.update({"kind": "fix", "fix_mode": "output", "fix_provider": provider})
        conv, msg = conversation_store.append_assistant(conv_id, result["reply"], meta)
        if msg is not None:
            result["assistant_message_id"] = msg["id"]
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
                        conversation_store.append_assistant(conv_id, res.get("reply"),
                                                            conversation_store.assistant_meta(res))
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
        v.stop()
        return True
    except Exception:
        return False


POWEROFF = [False]        # switch the TX1 off once the agent has stopped


def _exit_worker(server, delay):
    time.sleep(delay)
    try:
        if server is not None:
            server.shutdown()
            server.server_close()
    except Exception:
        pass
    stop_camera()
    if POWEROFF[0]:
        print("Switching the TX1 off.")
        try:
            subprocess.call(["sudo", "-n", "systemctl", "poweroff"], stdin=subprocess.DEVNULL, timeout=20)
        except Exception as e:
            print("poweroff failed: %s" % e)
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
        speech.stop()
        robot_service.stop()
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
    "last_job_ts": 0.0,
    "last_topic": None,
    "last_check_ts": 0.0,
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


def idle_learn_cooldown():
    return max(0.0, _env_float("AGENT_IDLE_LEARN_COOLDOWN", 180))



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


def robot_plan_waiting():
    p = ROBOT_PENDING[0]
    return p is not None and time.monotonic() < p[1]


def robot_chat_reply(svc, text, for_api=False, spoken=False):
    """Returns (reply, how), or (None, None) if the message is not for the robot."""
    pending, ROBOT_PENDING[0] = ROBOT_PENDING[0], None
    if pending is not None and time.monotonic() < pending[1]:
        yes = robot_language.answer(text)
        if yes is not None:
            if not yes:
                return "OK, I won't move.", "direct command"
            why = svc.arm_by_voice() if spoken else None
            return why or robot_service.run_command(svc, {"cmd": "plan", "steps": pending[0]}), "confirmed plan"
    cmd = robot_language.parse(text)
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


def note_user_input(path=""):
    """User provided input: enter active mode, yield/free RAM, then wake TRT if RAM allows."""
    note_activity()
    try:
        trt_detector.note_user_activity()
    except Exception:
        pass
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
        busy = lora_trainer.training_busy()
        trt_detector.apply_trt_policy(busy, start=True)
    except Exception:
        pass


def note_activity():
    LAST_ACTIVITY_TS[0] = time.time()


def idle_status_fields():
    now = time.time()
    enabled = agent_router.get_idle_auto_learn()
    wait_idle = idle_learn_seconds() - (now - LAST_ACTIVITY_TS[0])
    wait_cool = idle_learn_cooldown() - (now - float(IDLE_STATE.get("last_job_ts") or 0.0))
    nxt = max(0.0, wait_idle, wait_cool)
    return {
        "idle_auto_learn": bool(enabled),
        "idle_next_in_s": int(round(nxt)) if enabled else None,
        "idle_last_topic": IDLE_STATE.get("last_topic"),
        "idle_last_zoom": bool(IDLE_STATE.get("last_zoom_retry")),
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


def idle_trt_box(jpg, now=None):
    """Pick a fresh detected object box from on-demand TensorRT, or None."""
    if not jpg:
        return None
    try:
        if not trt_detector.available():
            return None
        res = trt_detector.detect_jpeg(jpg)
    except Exception:
        return None
    if not res.get("ok"):
        return None
    dets = res.get("detections") or []
    if not dets:
        return None
    try:
        learned = web_trainer.load_idle_learned()
    except Exception:
        learned = {}
    now = time.time() if now is None else now
    window = getattr(web_trainer, "IDLE_LEARNED_WINDOW_S", 24 * 3600)
    fresh = []
    for d in dets:
        label = str(d.get("label") or "").strip().lower()
        ts = learned.get(label)
        if ts is None or (now - float(ts)) >= window:
            fresh.append(d)
    if not fresh:
        return None
    fresh.sort(key=lambda d: float(d.get("conf") or 0.0), reverse=True)
    return trt_detector.detection_box_pct(fresh[0])


def _idle_describe_crop(crop, used, zoom_fn, now, info):
    """Ask local SmolVLM about an already-cropped zoom region (TensorRT box path)."""
    info["crop"] = crop
    if not agent_router.LLM_LOCK.acquire(False):
        return None, None, "llm busy"
    try:
        text = zoom_fn(crop) or ""
    except Exception as e:
        return None, used, "zoom look failed: %s" % str(e)[:100]
    finally:
        agent_router.LLM_LOCK.release()
    info["text"] = text
    cands = [c for c in web_trainer.parse_camera_topics(text) if not web_trainer.is_vague_topic(c)]
    says_unsure = local_agent.reply_signals_uncertainty(text)
    topic = web_trainer.pick_idle_topic(cands, now=now) if (cands and not says_unsure) else None
    if not topic:
        unsure = (not cands) or says_unsure
        info["outcome"] = "uncertain" if unsure else "recent"
        return None, used, "zoom retry found nothing new"
    info["outcome"] = "fresh"
    return topic, used, ""


def _idle_stage2_zoom(jpg, describe_zoom=None, locate=None, now=None, allow_real=True, info=None):
    """Zoom-in local retry: locate the main object, crop it, ask local SmolVLM again.

    Returns (topic, crop_box, note). topic is None when the zoom did not find a
    fresh, specific object. Only local llama-server calls are made.
    If info is a dict it receives crop (zoomed JPEG), text (zoom answer), and
    outcome: "fresh", "uncertain" (empty/vague/unsure answer), "recent"
    (clear answer, but already learned in the last 24h) or "skipped".
    """
    if info is None:
        info = {}
    info["outcome"] = "skipped"
    locate_fn = locate if locate is not None else (web_trainer.locate_camera_object if allow_real else None)
    zoom_fn = describe_zoom if describe_zoom is not None else (web_trainer.describe_zoomed_crop if allow_real else None)
    if zoom_fn is None:
        # A test injected only the wide-frame describe(); do not reach the real model.
        return None, None, "zoom retry unavailable"
    # On-demand TensorRT first: crop a real detected object (skipping labels
    # already learned in the last 24h). Falls back to SmolVLM locate below.
    trt_box = idle_trt_box(jpg, now=now)
    if trt_box is not None:
        info["trt_box"] = True
        crop, used = zoom_crop.crop_jpeg_region(jpg, trt_box["x"], trt_box["y"], trt_box["w"], trt_box["h"])
        if crop:
            return _idle_describe_crop(crop, used, zoom_fn, now, info)
    raw_box = ""
    if locate_fn is not None:
        if not agent_router.LLM_LOCK.acquire(False):
            return None, None, "llm busy"
        try:
            raw_box = locate_fn(jpg) or ""
        except Exception:
            raw_box = ""
        finally:
            agent_router.LLM_LOCK.release()
    box = zoom_crop.parse_box_coords(raw_box)
    crop, used = zoom_crop.crop_jpeg_region(jpg, box["x"], box["y"], box["w"], box["h"])
    if not crop and not box.get("fallback"):
        box = zoom_crop.parse_box_coords("")
        crop, used = zoom_crop.crop_jpeg_region(jpg, box["x"], box["y"], box["w"], box["h"])
    if not crop:
        return None, None, "could not crop camera frame"
    info["crop"] = crop
    if not agent_router.LLM_LOCK.acquire(False):
        return None, None, "llm busy"
    try:
        text = zoom_fn(crop) or ""
    except Exception as e:
        return None, used, "zoom look failed: %s" % str(e)[:100]
    finally:
        agent_router.LLM_LOCK.release()
    info["text"] = text
    cands = [c for c in web_trainer.parse_camera_topics(text) if not web_trainer.is_vague_topic(c)]
    says_unsure = local_agent.reply_signals_uncertainty(text)
    topic = web_trainer.pick_idle_topic(cands, now=now) if (cands and not says_unsure) else None
    if not topic:
        unsure = (not cands) or says_unsure
        info["outcome"] = "uncertain" if unsure else "recent"
        return None, used, "zoom retry found nothing new"
    info["outcome"] = "fresh"
    return topic, used, ""


def queue_uncertain_crop(crop, local_guess="", crop_box=None, source="idle_camera",
                         reason="uncertain_after_zoom", wide_guess=""):
    """Save an uncertain zoomed crop to the local review queue (never calls an API)."""
    if not crop:
        return {"queued": False, "reason": "no_crop"}
    try:
        return review_queue.enqueue(crop, local_guess=local_guess, crop_box=crop_box,
                                    source=source, reason=reason, wide_guess=wide_guess)
    except Exception as e:
        return {"queued": False, "reason": "error", "error": str(e)[:120]}


def _annotate_zoom_job(job_id, crop_box):
    """Attach zoom metadata to a submitted idle job so the Training Monitor can show it."""
    try:
        with lora_trainer.TRAIN_LOCK:
            job = lora_trainer._JOBS.get(job_id)
            if job is not None:
                job["zoom_retry"] = True
                if crop_box:
                    job["crop_box"] = [crop_box.get("x"), crop_box.get("y"),
                                       crop_box.get("w"), crop_box.get("h")]
        lora_trainer.save_queue()
    except Exception:
        pass


def idle_learn_tick(now=None, grab_frame=None, describe=None, llama_ok=None,
                   locate=None, describe_zoom=None):
    """One idle-watcher check. Returns a short reason string (for tests/status).

    Stage 1: local SmolVLM names objects in the wide frame.
    Stage 2 (only when stage 1 is empty, vague, or already learned in 24h):
    zoom into the main object and ask the local SmolVLM again.
    """
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    if motion_priority.held():
        return "motion"
    if not agent_router.get_idle_auto_learn():
        return "disabled"
    if now - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return "active"
    try:
        if trt_detector.is_user_active(now):
            return "user_active"
    except Exception:
        pass
    last_job = float(IDLE_STATE.get("last_job_ts") or 0.0)
    if last_job and now - last_job < idle_learn_cooldown():
        return "cooldown"
    if lora_trainer.training_busy():
        return "training"
    healthy = llama_ok() if llama_ok is not None else weight_index.llama_health()
    if not healthy:
        return "llama_down"
    jpg = (grab_frame or _grab_camera_jpeg)()
    if not jpg:
        IDLE_STATE["last_note"] = "No camera frame"
        return "no_frame"
    # Only the local model looks at the camera; skip if a chat is using it.
    if not agent_router.LLM_LOCK.acquire(False):
        return "llm_busy"
    try:
        text = (describe or web_trainer.describe_camera_objects)(jpg)
    except Exception as e:
        IDLE_STATE["last_note"] = "Camera look failed: %s" % str(e)[:120]
        return "describe_failed"
    finally:
        agent_router.LLM_LOCK.release()
    IDLE_STATE["last_check_ts"] = now
    candidates = web_trainer.parse_camera_topics(text)
    specific = [c for c in candidates if not web_trainer.is_vague_topic(c)]
    topic = web_trainer.pick_idle_topic(specific, now=now) if specific else None
    zoom_used = False
    crop_box = None
    if not topic:
        if not candidates:
            miss = "no_topics"
            IDLE_STATE["last_note"] = "No clear objects in view"
        elif not specific:
            miss = "no_topics"
            IDLE_STATE["last_note"] = "Only vague objects in view"
        else:
            miss = "all_recent"
            IDLE_STATE["last_note"] = "Already learned what the camera sees recently"
        # Stage 2: zoom-in local retry (still only the local SmolVLM).
        if lora_trainer.training_busy() or time.time() - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
            return "active"
        z_info = {}
        z_topic, crop_box, z_note = _idle_stage2_zoom(
            jpg, describe_zoom=describe_zoom, locate=locate, now=now,
            allow_real=(describe is None or describe_zoom is not None or locate is not None),
            info=z_info)
        if z_note == "llm busy":
            return "llm_busy"
        if not z_topic:
            if z_note:
                IDLE_STATE["last_note"] = IDLE_STATE["last_note"] + "; " + z_note
            # Still unsure after zooming in (not merely a known topic seen recently):
            # save the zoomed crop for David to describe. Local only, zero API cost.
            if z_info.get("outcome") == "uncertain" and z_info.get("crop"):
                q = queue_uncertain_crop(z_info.get("crop"), local_guess=z_info.get("text") or "",
                                         crop_box=crop_box, source="idle_camera",
                                         reason="uncertain_after_zoom", wide_guess=text or "")
                if q.get("queued"):
                    IDLE_STATE["last_note"] += "; saved zoomed crop for review"
                    IDLE_STATE["last_review_id"] = q.get("id")
                    return miss  # uncertain crop saved for review
            return miss
        topic = z_topic
        zoom_used = True
    # Re-check right before submitting: the user may have started chatting/training.
    if lora_trainer.training_busy() or time.time() - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return "active"
    cam_crop = (z_info.get("crop") if (zoom_used and z_info.get("crop")) else jpg)
    try:
        res = web_trainer.start_web_learn_job(
            topic, query=topic, include_images=True, source="idle_camera",
            camera_jpeg=cam_crop)
    except TypeError:
        # Test stubs with the legacy signature (topic, query=..., include_images=..., source=...)
        res = web_trainer.start_web_learn_job(topic, query=topic, include_images=True, source="idle_camera")
    if not res.get("ok"):
        IDLE_STATE["last_note"] = "Could not start idle learning: %s" % (res.get("error") or "")
        return "start_failed"
    if zoom_used:
        _annotate_zoom_job(res.get("job_id"), crop_box)
    IDLE_STATE["last_job_ts"] = time.time()
    IDLE_STATE["last_topic"] = topic
    IDLE_STATE["last_zoom_retry"] = bool(zoom_used)
    if zoom_used:
        IDLE_STATE["last_note"] = "Idle camera (zoomed): %s" % topic
    else:
        IDLE_STATE["last_note"] = "Idle camera learning: %s" % topic
    # Note: 24h idle_learned mark is recorded inside run_web_learn ONLY after training succeeds.
    return "started_zoomed" if zoom_used else "started"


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
    if trt_detector.is_user_active(now) or lora_trainer.training_busy() or motion_priority.held():
        return None
    res = weight_index.idle_maintenance(now=now)
    if res and (res.get("merged") or res.get("pruned")):
        IDLE_STATE["last_maintenance"] = res
    return res



def maybe_idle_router_training(now=None):
    """Idle time: train the router first when it is due. Returns True if a job was queued."""
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return False
    if trt_detector.is_user_active(now) or lora_trainer.training_busy() or motion_priority.held():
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


def _idle_loop():
    poll = max(0.2, _env_float("AGENT_IDLE_LEARN_POLL", 5))
    while not IDLE_STOP.is_set() and not SHUTTING_DOWN.is_set():
        try:
            maybe_resume_restored_queue()
        except Exception as e:
            IDLE_STATE["last_note"] = "Queue resume check error: %s" % str(e)[:120]
        router_started = False
        try:
            router_started = maybe_idle_router_training()
        except Exception as e:
            IDLE_STATE["last_note"] = "Idle router check error: %s" % str(e)[:120]
        if not router_started:
            try:
                idle_learn_tick()
            except Exception as e:
                IDLE_STATE["last_note"] = "Idle watcher error: %s" % str(e)[:120]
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


def perception_hz():
    return max(0.2, min(10.0, _env_float("AGENT_PERCEPTION_HZ", 2.0)))


def perception_tick(grab_frame=None, detect_fn=None):
    """One System 1 perception step: run TRT detector (if not training) + update SceneGraph."""
    if SHUTTING_DOWN.is_set() or PERCEPTION_STOP.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    if motion_priority.held():
        return "motion"
    if lora_trainer.training_busy():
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
        if st in ("training_paused", "no_frame", "error"):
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

def main():
    global VISION, SERVER
    weight_index.ensure_index()
    weight_index.ensure_router_index()
    try:
        lora_trainer.repair_camera_lessons()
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
    robot_service.start()
    VISION = vision_detector.get_vision()
    VISION.start()
    if robot_service.SERVICE is not None:
        drive_recorder.start(robot_service.SERVICE.human_control, _grab_camera_jpeg)
    camera_set.start(lambda: VISION.get_latest_raw_jpeg(max_width=512, quality=85))
    start_perception_loop()
    start_idle_watcher()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    SERVER = server
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _signal_shutdown)
        except Exception:
            pass
    speech.start(PORT, robot_service.SERVICE, robot_plan_waiting)
    update.confirm_later()
    print("TX1 agent UI on port %d (%s)" % (PORT, MODEL_LABEL))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        speech.stop()
        robot_service.stop()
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
