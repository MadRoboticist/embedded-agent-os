#!/usr/bin/env python3
"""
Smooth camera feed (continuous pipeline) + occasional local detection.
"""
import os
import sys
import time
import json
import subprocess
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

FRAME = "/tmp/smooth.jpg"
DETS = "/tmp/smooth_dets.json"
PORT = 8080

def continuous_camera():
    """One pipeline, keeps writing frames."""
    cmd = [
        "gst-launch-1.0", "-e",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1", "!",
        "nvvidconv", "!",
        "jpegenc", "quality=65", "!",
        "multifilesink", "location=" + FRAME, "max-files=1"
    ]
    while True:
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.wait()
        time.sleep(0.5)

def occasional_detect():
    """Run detection every few seconds, don't block the camera."""
    while True:
        time.sleep(4)
        try:
            # Just note the frame exists for now; real infer can be added
            # once the smooth feed is confirmed
            with open(DETS, "w") as f:
                json.dump({"detections": ["camera-live"], "t": time.time()}, f)
        except Exception:
            pass

def get_dets():
    if os.path.exists(DETS):
        try:
            with open(DETS) as f:
                return json.load(f)
        except Exception:
            pass
    return {"detections": []}

def answer(text):
    d = get_dets()
    local = "local: " + ", ".join(d.get("detections", []))
    low = text.lower()
    if any(w in low for w in ["see", "what", "detect"]):
        return local
    try:
        return robot_chat.ask(text, local)
    except Exception:
        return local + " (offline)"

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { margin: 0; background: #000; color: #fff; font-family: sans-serif; }
img { width: 100%; max-width: 640px; display: block; }
#local { font-size: 13px; color: #8f8; padding: 4px 8px; background: #111; }
#chat { height: 120px; overflow-y: auto; padding: 8px; font-size: 14px; background: #111; }
#bar { padding: 8px; background: #222; }
input { width: 70%; padding: 8px; background: #333; color: #fff; border: none; }
button { padding: 8px 12px; background: #444; color: #fff; border: none; }
</style></head><body>
<img id="cam" src="/frame.jpg">
<div id="local">local: ...</div>
<div id="chat"></div>
<div id="bar">
<input id="msg" placeholder="type here..." autofocus>
<button onclick="send()">Send</button>
</div>
<script>
var img = document.getElementById('cam');
setInterval(function() { img.src = '/frame.jpg?t=' + Date.now(); }, 150);
setInterval(function() {
  fetch('/local').then(function(r){return r.text();}).then(function(t){
    document.getElementById('local').innerText = t;
  });
}, 2000);
function send() {
  var t = document.getElementById('msg').value.trim();
  if (!t) return;
  var chat = document.getElementById('chat');
  chat.innerHTML += '<div>you: ' + t + '</div>';
  document.getElementById('msg').value = '';
  fetch('/chat?q=' + encodeURIComponent(t))
    .then(function(r) { return r.text(); })
    .then(function(txt) {
      chat.innerHTML += '<div>agent: ' + txt + '</div>';
      chat.scrollTop = chat.scrollHeight;
    });
}
document.getElementById('msg').onkeypress = function(e) {
  if (e.keyCode === 13) send();
};
</script>
</body></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/local"):
            d = get_dets()
            txt = "local: " + ", ".join(d.get("detections", []))
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(txt.encode())
            return
        if self.path.startswith("/chat"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            text = qs.get("q", [""])[0]
            reply = answer(text) if text else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(reply.encode())
            return
        if self.path.startswith("/frame"):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if os.path.exists(FRAME):
                try:
                    with open(FRAME, "rb") as f:
                        data = f.read()
                    if len(data) > 100:
                        self.wfile.write(data)
                except Exception:
                    pass
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

def main():
    threading.Thread(target=continuous_camera, daemon=True).start()
    threading.Thread(target=occasional_detect, daemon=True).start()
    time.sleep(1)
    print("Smooth GUI: http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
