#!/usr/bin/env python3
"""
Web GUI for the agent. Shows camera and chat.
Uses agent_core for real (light) camera context.
"""
import os
import sys
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

sys.path.insert(0, os.path.dirname(__file__))
import agent_core

PORT = 8080

HTML = """<!DOCTYPE html>
<html><head><title>TX1 Agent</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
body { font-family: sans-serif; margin: 8px; background: #111; color: #eee; }
img { width: 100%; max-width: 480px; border: 1px solid #333; background: #000; }
#ctx { font-size: 12px; color: #888; margin: 4px 0; }
#chat { height: 160px; overflow-y: auto; border: 1px solid #333; padding: 6px; margin: 8px 0; font-size: 14px; }
input { width: 68%; padding: 8px; background: #222; color: #eee; border: 1px solid #444; }
button { padding: 8px 14px; background: #333; color: #eee; border: 1px solid #555; }
</style></head><body>
<img id="cam" src="/frame.jpg?t=0">
<div id="ctx">context: ...</div>
<div id="chat"></div>
<input id="msg" placeholder="type here..." autofocus>
<button onclick="send()">Send</button>
<script>
function refresh() {
  document.getElementById('cam').src = '/frame.jpg?t=' + Date.now();
  fetch('/context').then(r => r.text()).then(t => {
    document.getElementById('ctx').innerText = 'context: ' + t;
  });
}
setInterval(refresh, 1000);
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
        if self.path.startswith("/context"):
            import json
            ctx = agent_core.hub.get_context()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(json.dumps(ctx).encode())
            return
        if self.path.startswith("/chat"):
            q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            text = q.get("q", [""])[0]
            reply = agent_core.ask(text) if text else ""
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
            frame = agent_core.FRAME
            if os.path.exists(frame):
                try:
                    with open(frame, "rb") as f:
                        self.wfile.write(f.read())
                except Exception:
                    pass
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html")
        self.end_headers()
        self.wfile.write(HTML.encode())

def main():
    threading.Thread(target=agent_core.light_capture, daemon=True).start()
    print("Agent GUI: http://localhost:%d" % PORT)
    HTTPServer(("0.0.0.0", PORT), Handler).serve_forever()

if __name__ == "__main__":
    main()
