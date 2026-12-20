#!/usr/bin/env python3
"""
Base GUI for the agentic OS.
Simple local web UI (keyboard + mouse) that the agent owns and can rewrite.
Serves status, accepts goals, and shows logs.
"""
import json
import time
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import parse_qs, urlparse

STATUS = Path("/var/lib/agent/wake_status.json")
MISSION = Path("/opt/agent/mission.json")
LOG = Path("/var/log/agent.log")

HTML = """<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Agent OS</title>
<style>
body { font-family: sans-serif; margin: 2em; background: #111; color: #eee; }
h1 { color: #4af; }
button, input { font-size: 1em; padding: 0.4em; margin: 0.2em; }
pre { background: #222; padding: 1em; overflow: auto; max-height: 300px; }
</style>
</head>
<body>
<h1>Agent OS</h1>
<p>The agent owns this interface and can rewrite it.</p>
<div id="status">Loading...</div>
<form method="POST" action="/goal">
  <input name="goal" size="50" placeholder="Enter a goal">
  <button type="submit">Set goal</button>
</form>
<h2>Log</h2>
<pre id="log"></pre>
<script>
async function refresh() {
  const s = await fetch('/status').then(r => r.json());
  document.getElementById('status').innerText = JSON.stringify(s, null, 2);
  const l = await fetch('/log').then(r => r.text());
  document.getElementById('log').innerText = l.slice(-2000);
}
setInterval(refresh, 2000);
refresh();
</script>
</body>
</html>
"""

class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        path = urlparse(self.path).path
        if path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html")
            self.end_headers()
            self.wfile.write(HTML.encode())
        elif path == "/status":
            data = {}
            if STATUS.exists():
                data = json.loads(STATUS.read_text())
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())
        elif path == "/log":
            text = LOG.read_text()[-4000:] if LOG.exists() else ""
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.end_headers()
            self.wfile.write(text.encode())
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path == "/goal":
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length).decode()
            qs = parse_qs(body)
            goal = qs.get("goal", [""])[0]
            if goal:
                mission = {"goal": goal, "mode": "autonomous", "created": time.time()}
                MISSION.write_text(json.dumps(mission, indent=2))
            self.send_response(303)
            self.send_header("Location", "/")
            self.end_headers()
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass

def main():
    server = HTTPServer(("0.0.0.0", 8080), Handler)
    print("[gui] Serving on http://0.0.0.0:8080")
    server.serve_forever()

if __name__ == "__main__":
    main()
