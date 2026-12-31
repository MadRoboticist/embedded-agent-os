#!/usr/bin/env python3
"""A question while the front camera is on goes through trt_detector.py, which is not replaced here: only its program is missing. No robot, no model needed."""
import json
import os
import sys
import tempfile
import threading
import types
import urllib.request
from http.server import BaseHTTPRequestHandler, HTTPServer
from socketserver import ThreadingMixIn


class Server(ThreadingMixIn, HTTPServer):
    daemon_threads = True


class Llama(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _out(self, body):
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._out(b"[]" if "lora" in self.path else b"{}")

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        self._out(b'{"choices": [{"message": {"content": "Red."}}]}')


def serve(handler):
    s = Server(("127.0.0.1", 0), handler)
    threading.Thread(target=s.serve_forever, daemon=True).start()
    return "http://127.0.0.1:%d" % s.server_port


for k in ("http_proxy", "HTTP_PROXY", "ROBOT_PORT"):
    os.environ.pop(k, None)
os.environ.update(AGENT_WEIGHTS_ROOT=tempfile.mkdtemp(), AGENT_TEST_NO_EXIT="1", AGENT_SPEECH="0", LLAMA_URL=serve(Llama))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
import agent_server
import lookups
import simulator
import trt_detector

lookups._pages = lambda words: []       # no internet
sizes = []
jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
agent_server.VISION = types.SimpleNamespace(second=None, third=types.SimpleNamespace(jpeg=lambda *a, **k: sizes.append(a) or jpeg), get_latest_detections=lambda: {"detections": [], "status": "ok"},
                                            get_latest_raw_jpeg=lambda **k: jpeg, camera_ok=True, camera_error="")
simulator.TWO_AHEAD = True
page, bad = serve(agent_server.Handler), 0
for built in (False, True):
    trt_detector.find_binary = lambda: "/nowhere/tx1-detect" if built else ""
    trt_detector.find_engine = lambda: "/nowhere/yolov5n.engine" if built else ""
    for text in ("what color is an apple", "what does the front camera see"):
        ask = urllib.request.Request(page + "/api/chat", json.dumps({"message": text}).encode(), {"Content-Type": "application/json"})
        got = json.loads(urllib.request.urlopen(ask, timeout=60).read().decode())
        ok = got.get("reply") == "Red."
        bad += not ok
        print("PASS" if ok else "FAIL", "%r, detector %s" % (text, "there" if built else "missing"), "" if ok else got)
ok = (0, 92) not in sizes
del sizes[:]
ask = urllib.request.Request(page + "/api/chat", json.dumps({"message": "what does this label say"}).encode(), {"Content-Type": "application/json"})
got = json.loads(urllib.request.urlopen(ask, timeout=60).read().decode())
ok = ok and got.get("reply") == "Red." and got.get("index") == "vision_scene" and not got.get("overlays") and (0, 92) in sizes
bad += not ok
print("PASS" if ok else "FAIL", "reading, and only that, takes the front camera's picture as sharp as it is", "" if ok else (got, sizes))
sys.stdout.flush()
os._exit(1 if bad else 0)
