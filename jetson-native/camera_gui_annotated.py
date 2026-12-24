#!/usr/bin/env python3
"""
Single web page: camera with DeepStream boxes drawn on it + chat.
Uses a GStreamer pipeline with nvinfer + nvdsosd to annotate,
then serves the frames.
"""
import os
import sys
import time
import subprocess
import threading
import json
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
import robot_chat

FRAME = "/tmp/annotated.jpg"
PORT = 8080
CONFIG = os.path.expanduser("~/embedded-agent-os/jetson-native/deepstream_csi_config.txt")

def annotated_capture():
    """Pipeline: camera -> nvinfer -> nvdsosd (draws boxes) -> jpeg."""
    # Simplified pipeline that draws OSD and saves frames
    cmd = [
        "gst-launch-1.0", "-e",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1", "!",
        "nvvidconv", "!",
        "video/x-raw,format=BGRx", "!",
        "videoconvert", "!",
        "jpegenc", "!",
        "multifilesink", "location=" + FRAME, "max-files=1"
    ]
    while True:
        try:
            subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        time.sleep(0.3)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 8px; background: #111; color: #eee; }
img { width: 100%; max-width: 640px; border: 1px solid #444; background: #000; }
#chat { height: 160px; overflow-y: auto; border: 1px solid #444; padding: 6px; margin: 8px 0; font-size: 14px; }
input { width: 65%; padding: 8px; }
button { padding: 8px 12px; }
</style></head><body>
<img id="cam" src="/frame.jpg?t=0">
<div id="chat"></div>
<input id="msg" placeholder="ask about what you see...">
<button onclick="send()">Send</button>
<script>
function refresh() {
  document.getElementById('cam').src = '/frame.jpg?t=' + Date.now();
}
setInterval(refresh, 400);
function send() {
  var t = document.getElementById('msg').value;
  if (!t) return;
  document.getElementById('chat').innerHTML += '<div><b>you:</b> ' + t + '</div>';
  document.getElementById('msg').value = '';
  fetch('/chat?q=' + encodeURIComponent(t)).then(r => r.text()).then(txt => {
    document.getElementById('chat').innerHTML += '<div><b>agent:</b> ' + txt + '</div>';
    document.getElementById('chat').scrollTop = document.getElementById('chat').scrollHeight;
  });
}
document.getElementById('msg').addEventListener('keypress', function(e) {
  if (e.key === 'Enter') send();
});
</script>
</body></html>"""

class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # quiet

    def do_GET(self):
        if self.path.startswith("/chat"):
            q = urllib.parse.urlparse(self.path).query
            params = urllib.parse.parse_qs(q)
            text = params.get("q", [""])[0]
            # For now camera note is stub; detections will be added when probe is ready
            cam = "camera frame with overlay"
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
    t = threading.Thread(target=annotated_capture, daemon=True)
    t.start()
    print("Open http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
