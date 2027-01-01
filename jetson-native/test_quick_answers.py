#!/usr/bin/env python3
"""Nobody waits for the object detector before he answers, however long it takes to start. Run: python3 jetson-native/test_quick_answers.py"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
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
import not_yet
import simulator
import training_sets
import trt_detector
import weight_index

lookups._pages = lambda words: []       # no internet
jpeg = cv2.imencode(".jpg", np.zeros((48, 64, 3), np.uint8))[1].tobytes()
agent_server.VISION = types.SimpleNamespace(second=None, third=types.SimpleNamespace(jpeg=lambda *a, **k: jpeg), get_latest_detections=lambda: {"detections": [], "status": "ok"},
                                            get_latest_raw_jpeg=lambda **k: jpeg, camera_ok=True, camera_error="")
simulator.TWO_AHEAD = True
weight_index.ensure_index()
training_sets.install()

# A detector that takes long to start, as the real one does when CUDA and the engine come from the disk
slow = os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "tx1-detect")
with open(slow, "w") as f:
    f.write("#!/bin/sh\n# --daemon\nexec sleep 8\n")
os.chmod(slow, os.stat(slow).st_mode | stat.S_IXUSR)
trt_detector.find_binary = trt_detector.find_engine = lambda: slow
trt_detector.ram_ok_for_trt = lambda *a: True
page, bad = serve(agent_server.Handler), 0


def check(what, ok, more=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", what, "" if ok else more)


def ask(text):
    began = time.monotonic()
    req = urllib.request.Request(page + "/api/chat", json.dumps({"message": text, "heard": text}).encode(), {"Content-Type": "application/json"})
    got = json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    return got, time.monotonic() - began


trt_detector._DAEMON_PAUSED[0] = True   # he was training
for text, says in (("good morning", "Good morning! I'm ready when you are."), ("hello", "Hello! Good to see you."), ("who are you", "I'm Twisty"), ("huh", "Sorry, I didn't catch that.")):
    got, took = ask(text)
    check("%r is answered at once" % text, got.get("reply", "").startswith(says) and took < 2, (got, took))
check("and the detector isn't started for that", not trt_detector._LOCK.locked() and trt_detector.daemon_paused())
got, took = ask("what color is an apple")
check("a question for the model doesn't wait for the detector", got.get("reply") == "Red." and took < 2, (got, took))
time.sleep(0.3)
check("it starts beside that", trt_detector._LOCK.locked())
got, took = ask("what color is the wall")
check("nor does one about the picture, while it is starting", got.get("reply", "").startswith("Red.") and took < 2, (got, took))

lines = agent_server._greetings()
check("his answers to greetings are recorded", "Hello! Good to see you." in lines and "Good morning! I'm ready when you are." in lines and not set(lines) & set(not_yet.lines()), lines)
sys.stdout.flush()
os._exit(1 if bad else 0)
