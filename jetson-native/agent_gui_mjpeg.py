#!/usr/bin/env python3
"""
Smooth camera GUI using a continuous GStreamer MJPEG stream.
No per-frame restart. Chat still works.
"""
import os
import sys
import subprocess
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

PORT = 8080

def start_mjpeg_pipeline():
    """Continuous GPU pipeline that outputs multipart MJPEG on stdout."""
    cmd = [
        "gst-launch-1.0", "-q",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1", "!",
        "nvvidconv", "!",
        "jpegenc", "!",
        "multipartmux", "boundary=frame", "!",
        "fdsink", "fd=1"
    ]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 8px; background: #111; color: #eee; }
img { width: 100%; max-width: 640px; border: 1px solid #333; background: #000; }
#chat { height: 140px; overflow-y: auto; border: 1px solid #333; padding: 6px; margin: 8px 0; font-size: 14px; }
input { width: 68%; padding: 8px; background: #222; color: #eee; border: 1px solid #444; }
button { padding: 8px 14px; background: #333; color: #eee; border: 1px solid #555; }
</style></head><body>
<img src="/stream">
<div id="chat"></div>
<input id="msg" placeholder="type here..." autofocus>
<button onclick="send()">Send</button>
<script>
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
    pipeline = None

    def log_message(self, fmt, *args):
        pass

    def do_GET(self):
        if self.path.startswith("/stream"):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            if Handler.pipeline and Handler.pipeline.stdout:
                try:
                    while True:
                        chunk = Handler.pipeline.stdout.read(4096)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
                except Exception:
                    pass
            return
        if self.path.startswith("/chat"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            text = q.get("q", [""])[0]
            reply = robot_chat.ask(text, "live camera") if text else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(reply.encode())
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

def main():
    Handler.pipeline = start_mjpeg_pipeline()
    print("MJPEG stream on http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
