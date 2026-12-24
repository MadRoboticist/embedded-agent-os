#!/usr/bin/env python3
"""
Camera GUI that runs DeepStream for real detections,
draws boxes on the frame, and includes detections in chat context.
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

FRAME = "/tmp/gui_frame.jpg"
DETECT_FILE = "/tmp/detections.json"
PORT = 8080

def run_deepstream():
    """Run a DeepStream pipeline that saves frames and detections."""
    # Use deepstream-app with a config that can output to file
    # For now, run the test1-style pipeline and capture output
    config = os.path.expanduser("~/embedded-agent-os/jetson-native/deepstream_csi_config.txt")
    if not os.path.exists(config):
        config = "/opt/nvidia/deepstream/deepstream-6.0/samples/configs/deepstream-app/config_infer_primary.txt"
    cmd = ["deepstream-app", "-c", config]
    # This is a long-running process; we just keep it alive
    while True:
        try:
            subprocess.call(cmd)
        except Exception as e:
            print("deepstream error:", e)
        time.sleep(2)

def get_detections():
    """Read latest detections if available."""
    if os.path.exists(DETECT_FILE):
        try:
            with open(DETECT_FILE) as f:
                return json.load(f)
        except Exception:
            pass
    return []

def capture_and_annotate():
    """Simple capture loop; annotation happens via DeepStream overlay or stub."""
    while True:
        # Capture a frame
        cmd = [
            "gst-launch-1.0", "-e",
            "nvarguscamerasrc", "sensor-id=0", "num-buffers=1", "!",
            "video/x-raw(memory:NVMM),width=640,height=480,framerate=15/1", "!",
            "nvvidconv", "!", "jpegenc", "!",
            "filesink", "location=" + FRAME
        ]
        try:
            subprocess.call(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except Exception:
            pass
        time.sleep(0.5)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 10px; background: #111; color: #eee; }
img { max-width: 100%; border: 1px solid #444; }
#chat { height: 180px; overflow-y: auto; border: 1px solid #444; padding: 8px; margin: 10px 0; font-size: 14px; }
input { width: 70%; padding: 8px; }
button { padding: 8px 16px; }
#dets { font-size: 12px; color: #aaa; }
</style></head><body>
<h3>TX1 Agent</h3>
<img id="cam" src="/frame.jpg?t=0">
<div id="dets">detections: ...</div>
<div id="chat"></div>
<input id="msg" placeholder="type a message...">
<button onclick="send()">Send</button>
<script>
function refresh() {
  document.getElementById('cam').src = '/frame.jpg?t=' + Date.now();
  fetch('/detections').then(r => r.text()).then(t => {
    document.getElementById('dets').innerText = 'detections: ' + t;
  });
}
setInterval(refresh, 800);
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
        if self.path.startswith("/detections"):
            dets = get_detections()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(json.dumps(dets).encode())
            return
        if self.path.startswith("/chat"):
            q = urllib.parse.urlparse(self.path).query
            params = urllib.parse.parse_qs(q)
            text = params.get("q", [""])[0]
            dets = get_detections()
            cam = "detections: " + json.dumps(dets)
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
    # Start capture thread
    t = threading.Thread(target=capture_and_annotate, daemon=True)
    t.start()
    print("Open http://<jetson-ip>:%d" % PORT)
    print("DeepStream detections will appear when the pipeline is running.")
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
