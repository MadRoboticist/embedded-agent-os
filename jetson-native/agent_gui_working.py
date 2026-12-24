#!/usr/bin/env python3
"""
Working camera GUI.
Continuous GStreamer pipeline writes frames to /tmp/live.jpg.
Web server serves the latest frame. Chat included.
"""
import os
import sys
import time
import subprocess
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

FRAME = "/tmp/live.jpg"
PORT = 8080

def camera_process():
    """One long-running pipeline. Writes frames continuously."""
    cmd = [
        "gst-launch-1.0", "-e",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1", "!",
        "nvvidconv", "!",
        "jpegenc", "quality=70", "!",
        "multifilesink", "location=" + FRAME, "max-files=1"
    ]
    # Keep restarting if it dies
    while True:
        print("Starting camera pipeline...")
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.wait()
        print("Pipeline exited, restarting in 1s")
        time.sleep(1)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { margin: 0; background: #000; color: #fff; font-family: sans-serif; }
img { width: 100%; max-width: 640px; display: block; }
#chat { height: 120px; overflow-y: auto; padding: 8px; font-size: 14px; background: #111; }
#bar { padding: 8px; background: #222; }
input { width: 70%; padding: 8px; background: #333; color: #fff; border: none; }
button { padding: 8px 12px; background: #444; color: #fff; border: none; }
</style></head><body>
<img id="cam" src="/frame.jpg">
<div id="chat"></div>
<div id="bar">
<input id="msg" placeholder="type here..." autofocus>
<button onclick="send()">Send</button>
</div>
<script>
var img = document.getElementById('cam');
function refresh() {
  img.src = '/frame.jpg?t=' + Date.now();
}
setInterval(refresh, 200);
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
        if self.path.startswith("/chat"):
            qs = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            text = qs.get("q", [""])[0]
            reply = robot_chat.ask(text, "camera") if text else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(reply.encode())
            return
        if self.path.startswith("/frame"):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store, no-cache")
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
    threading.Thread(target=camera_process, daemon=True).start()
    time.sleep(2)
    print("Open http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
