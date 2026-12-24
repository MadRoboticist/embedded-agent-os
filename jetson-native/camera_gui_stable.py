#!/usr/bin/env python3
"""
Stable camera GUI. Uses GPU for capture (nvarguscamerasrc) but does not
load the heavy nvinfer model that crashed the TX1.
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

FRAME = "/tmp/stable_frame.jpg"
PORT = 8080

def capture_loop():
    """Lightweight GPU capture loop."""
    cmd = [
        "gst-launch-1.0", "-q",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=10/1", "!",
        "nvvidconv", "!",
        "jpegenc", "!",
        "multifilesink", "location=" + FRAME, "max-files=1"
    ]
    while True:
        try:
            subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        time.sleep(0.2)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 8px; background: #111; color: #eee; }
img { width: 100%; max-width: 640px; border: 1px solid #333; background: #000; }
#chat { height: 150px; overflow-y: auto; border: 1px solid #333; padding: 6px; margin: 8px 0; font-size: 14px; }
input { width: 68%; padding: 8px; background: #222; color: #eee; border: 1px solid #444; }
button { padding: 8px 14px; background: #333; color: #eee; border: 1px solid #555; }
</style></head><body>
<img id="cam" src="/frame.jpg?t=0">
<div id="chat"></div>
<input id="msg" placeholder="type here..." autofocus>
<button onclick="send()">Send</button>
<script>
function refresh() {
  var img = document.getElementById('cam');
  img.src = '/frame.jpg?t=' + Date.now();
}
setInterval(refresh, 400);
function send() {
  var t = document.getElementById('msg').value.trim();
  if (!t) return;
  var chat = document.getElementById('chat');
  chat.innerHTML += '<div><b>you:</b> ' + t + '</div>';
  document.getElementById('msg').value = '';
  fetch('/chat?q=' + encodeURIComponent(t))
    .then(r => r.text())
    .then(txt => {
      chat.innerHTML += '<div><b>agent:</b> ' + txt + '</div>';
      chat.scrollTop = chat.scrollHeight;
    });
}
document.getElementById('msg').addEventListener('keypress', function(e) {
  if (e.key === 'Enter') send();
});
</script>
</body></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/chat"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            text = q.get("q", [""])[0]
            reply = robot_chat.ask(text, "camera active") if text else ""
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
                        self.wfile.write(f.read())
                except Exception:
                    pass
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

def main():
    threading.Thread(target=capture_loop, daemon=True).start()
    print("GPU camera GUI on http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
