#!/usr/bin/env python3
"""
Simple web GUI: shows latest camera frame and a chat box.
Open http://<jetson-ip>:8080 in a browser (or on the touchscreen).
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

FRAME = "/tmp/gui_frame.jpg"
PORT = 8080

def capture_loop():
    # Continuous pipeline writes frames; we just keep it alive
    cmd = [
        "gst-launch-1.0", "-e",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1", "!",
        "nvvidconv", "!",
        "jpegenc", "!",
        "multifilesink", "location=" + FRAME, "max-files=1"
    ]
    while True:
        try:
            subprocess.call(cmd)
        except Exception:
            pass
        time.sleep(1)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 10px; background: #111; color: #eee; }
img { max-width: 100%; border: 1px solid #444; background: #222; }
#chat { height: 200px; overflow-y: auto; border: 1px solid #444; padding: 8px; margin: 10px 0; }
input { width: 70%; padding: 8px; }
button { padding: 8px 16px; }
</style></head><body>
<h3>TX1 Agent</h3>
<img id="cam" src="/frame.jpg?t=0" onerror="this.style.display='none'" onload="this.style.display='block'">
<div id="chat"></div>
<input id="msg" placeholder="type a message...">
<button onclick="send()">Send</button>
<script>
function refresh() {
  var img = document.getElementById('cam');
  img.src = '/frame.jpg?t=' + Date.now();
}
setInterval(refresh, 500);
function send() {
  var t = document.getElementById('msg').value;
  if (!t) return;
  document.getElementById('chat').innerHTML += '<div><b>you:</b> ' + t + '</div>';
  document.getElementById('msg').value = '';
  fetch('/chat?q=' + encodeURIComponent(t)).then(r => r.text()).then(txt => {
    document.getElementById('chat').innerHTML += '<div><b>agent:</b> ' + txt + '</div>';
  });
}
document.getElementById('msg').addEventListener('keypress', function(e) {
  if (e.key === 'Enter') send();
});
</script>
</body></html>"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/chat"):
            q = urllib.parse.urlparse(self.path).query
            params = urllib.parse.parse_qs(q)
            text = params.get("q", [""])[0]
            cam = "live frame"
            reply = robot_chat.ask(text, cam) if text else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(reply.encode())
            return
        if self.path.startswith("/frame"):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if os.path.exists(FRAME):
                with open(FRAME, "rb") as f:
                    self.wfile.write(f.read())
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

def main():
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    print("Open http://<jetson-ip>:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
