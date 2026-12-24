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
    while True:
        cmd = [
            "gst-launch-1.0", "-e",
            "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
            "video/x-raw(memory:NVMM),width=640,height=480,framerate=30/1", "!",
            "nvvidconv", "!", "jpegenc", "!",
            "filesink", "location=" + FRAME
        ]
        try:
            subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        time.sleep(0.5)

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path.startswith("/frame"):
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.end_headers()
            if os.path.exists(FRAME):
                with open(FRAME, "rb") as f:
                    self.wfile.write(f.read())
            return
        # main page
        html = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 10px; background: #111; color: #eee; }
img { max-width: 100%; border: 1px solid #444; }
#chat { height: 200px; overflow-y: auto; border: 1px solid #444; padding: 8px; margin: 10px 0; }
input { width: 70%; padding: 8px; }
button { padding: 8px 16px; }
</style></head><body>
<h3>TX1 Agent</h3>
<img id="cam" src="/frame.jpg?t=0">
<div id="chat"></div>
<input id="msg" placeholder="type a message...">
<button onclick="send()">Send</button>
<script>
function refresh() {
  document.getElementById('cam').src = '/frame.jpg?t=' + Date.now();
}
setInterval(refresh, 1000);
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
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(html.encode())

    def do_GET_chat(self):
        pass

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
            self.end_headers()
            if os.path.exists(FRAME):
                with open(FRAME, "rb") as f:
                    self.wfile.write(f.read())
            return
        # page
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        html = open(__file__).read().split('html = """')[1].split('"""')[0]
        self.wfile.write(html.encode())

def main():
    t = threading.Thread(target=capture_loop, daemon=True)
    t.start()
    print("Open http://<jetson-ip>:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
