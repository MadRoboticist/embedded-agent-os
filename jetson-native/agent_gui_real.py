#!/usr/bin/env python3
"""
Agent GUI with real local TensorRT detection at low res.
Offline-capable for vision questions.
"""
import os
import sys
import time
import json
import subprocess
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

FRAME = "/tmp/real_frame.jpg"
DETS = "/tmp/real_dets.json"
PORT = 8080

def start_detect():
    subprocess.Popen(
        ["python3", os.path.join(os.path.dirname(__file__), "real_local_detect.py")],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
    )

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
    dets = d.get("detections", [])
    local = "local: " + (", ".join(dets) if dets else "nothing")
    low = text.lower()
    if any(w in low for w in ["see", "what", "detect", "object", "room"]):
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
img { width: 100%; max-width: 480px; display: block; }
#local { font-size: 13px; color: #8f8; padding: 4px 8px; background: #111; }
#chat { height: 130px; overflow-y: auto; padding: 8px; font-size: 14px; background: #111; }
#bar { padding: 8px; background: #222; }
input { width: 70%; padding: 8px; background: #333; color: #fff; border: none; }
button { padding: 8px 12px; background: #444; color: #fff; border: none; }
</style></head><body>
<img id="cam" src="/frame.jpg">
<div id="local">local: starting...</div>
<div id="chat"></div>
<div id="bar">
<input id="msg" placeholder="ask what you see..." autofocus>
<button onclick="send()">Send</button>
</div>
<script>
var img = document.getElementById('cam');
setInterval(function() { img.src = '/frame.jpg?t=' + Date.now(); }, 800);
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
            dets = d.get("detections", [])
            txt = "local: " + (", ".join(dets) if dets else "nothing")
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
                    if len(data) > 50:
                        self.wfile.write(data)
                except Exception:
                    pass
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

def main():
    start_detect()
    time.sleep(2)
    print("Real local GUI: http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
