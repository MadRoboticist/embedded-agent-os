#!/usr/bin/env python3
"""
Camera GUI that actually sends the current frame to Grok
so the agent can see and describe what's in view.
"""
import os
import sys
import time
import base64
import json
import subprocess
import threading
import urllib.request
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

FRAME = "/tmp/live.jpg"
PORT = 8080
KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")

def get_key():
    with open(KEY_PATH) as f:
        return f.read().strip()

def camera_process():
    cmd = [
        "gst-launch-1.0", "-e",
        "nvarguscamerasrc", "sensor-id=0", "!",
        "video/x-raw(memory:NVMM),width=640,height=480,framerate=10/1", "!",
        "nvvidconv", "!",
        "jpegenc", "quality=60", "!",
        "multifilesink", "location=" + FRAME, "max-files=1"
    ]
    while True:
        p = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        p.wait()
        time.sleep(1)

def ask_with_image(text):
    """Send text + current frame to Grok."""
    if not os.path.exists(FRAME):
        return "no frame yet"
    with open(FRAME, "rb") as f:
        img_b64 = base64.b64encode(f.read()).decode()
    key = get_key()
    messages = [{
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + img_b64}}
        ]
    }]
    data = {"model": "grok-2-vision-1212", "messages": messages, "temperature": 0.2}
    req = urllib.request.Request(
        "https://api.x.ai/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read().decode())
            return result["choices"][0]["message"]["content"]
    except Exception as e:
        return "vision error: " + str(e)

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { margin: 0; background: #000; color: #fff; font-family: sans-serif; }
img { width: 100%; max-width: 640px; display: block; }
#chat { height: 140px; overflow-y: auto; padding: 8px; font-size: 14px; background: #111; }
#bar { padding: 8px; background: #222; }
input { width: 70%; padding: 8px; background: #333; color: #fff; border: none; }
button { padding: 8px 12px; background: #444; color: #fff; border: none; }
</style></head><body>
<img id="cam" src="/frame.jpg">
<div id="chat"></div>
<div id="bar">
<input id="msg" placeholder="ask what you see..." autofocus>
<button onclick="send()">Send</button>
</div>
<script>
var img = document.getElementById('cam');
setInterval(function() { img.src = '/frame.jpg?t=' + Date.now(); }, 300);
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
            reply = ask_with_image(text) if text else ""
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
    threading.Thread(target=camera_process, daemon=True).start()
    time.sleep(2)
    print("Vision GUI: http://localhost:%d" % PORT)
    print("Ask 'what do you see' and it will send the frame to Grok.")
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
