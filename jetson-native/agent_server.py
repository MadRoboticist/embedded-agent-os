#!/usr/bin/env python3
"""
TX1 local agent web UI + API on port 8888.

  GET  /              mobile-friendly dark UI
  GET  /video_feed    MJPEG stream
  GET  /api/status    detections, indices, llama health, detector status
  POST /api/chat      local indexed-weights agent; Grok only if ask_grok or /grok
  POST /api/feedback  save good / correction examples
  POST /api/index     switch active index or add a new one

Python 3.6 compatible (no ThreadingHTTPServer).
"""
import os
import sys
import json
import time
import socket
import socketserver
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import weight_index
import agent_router
import vision_detector

PORT = int(os.environ.get("AGENT_PORT", "8888"))

VISION = None
HISTORY = []
HISTORY_LOCK = threading.Lock()


class ThreadingHTTPServer(socketserver.ThreadingMixIn, HTTPServer):
    daemon_threads = True
    allow_reuse_address = True


HTML = r"""<!DOCTYPE html>
<html><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>TX1 Local Agent</title>
<style>
* { box-sizing: border-box; }
body { margin: 0; background: #0d0f12; color: #e8e8e8; font-family: -apple-system, system-ui, sans-serif; }
.wrap { display: flex; flex-direction: column; gap: 10px; padding: 10px; min-height: 100vh; }
.left { display: flex; flex-direction: column; min-width: 0; }
.right { display: flex; flex-direction: column; min-width: 0; }
@media (min-width: 720px) {
  .wrap { flex-direction: row; align-items: stretch; height: 100vh; overflow: hidden; }
  .left { flex: 1.25; overflow-y: auto; }
  .right { flex: 1; min-height: 0; }
}
.video { position: relative; background: #000; border-radius: 10px; overflow: hidden; }
.video img { width: 100%; max-height: 75vh; object-fit: contain; display: block; }
.pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; }
.pill { background: #1b2129; border: 1px solid #2c3642; border-radius: 999px; padding: 4px 10px; font-size: 13px; }
.pill.ok { border-color: #2e7d4f; color: #9be7b5; }
.pill.warn { border-color: #8a6d1f; color: #f0d27a; }
.row { display: flex; gap: 6px; align-items: center; margin: 6px 0; }
select, input, textarea { background: #171c22; color: #eee; border: 1px solid #33404d; border-radius: 8px; padding: 10px; font-size: 16px; }
select { flex: 1; }
input { flex: 1; min-width: 0; }
button { background: #263241; color: #fff; border: 1px solid #3a4a5c; border-radius: 8px; padding: 10px 12px; font-size: 15px; white-space: nowrap; }
button.grok { background: #3a2a55; border-color: #6b4fa0; }
button.good { background: #1e3d2c; }
#chat { background: #12161b; border-radius: 10px; padding: 8px; flex: 1; min-height: 200px; overflow-y: auto; }
.msg { margin: 6px 0; padding: 8px 10px; border-radius: 10px; white-space: pre-wrap; line-height: 1.35; }
.you { background: #1d2a3a; margin-left: 18%; }
.bot { background: #1a1f26; margin-right: 12%; }
.meta { font-size: 12px; color: #9aa7b4; margin-top: 4px; }
.fb { display: flex; gap: 6px; margin-top: 6px; }
.small { font-size: 12px; color: #8b98a5; }
</style></head>
<body><div class="wrap">
<div class="left">
  <div class="video"><img id="cam" src="/video_feed" alt="camera"></div>
  <div class="pills">
    <span class="pill" id="detPill">detections: ...</span>
    <span class="pill" id="fpsPill">fps: ...</span>
    <span class="pill" id="llmPill">local LLM: ...</span>
    <span class="pill" id="idxPill">index: ...</span>
  </div>
  <div class="small" id="detStatus"></div>
</div>
<div class="right">
  <div class="row">
    <label class="small" for="idx">Weight index</label>
    <select id="idx" onchange="switchIndex()"></select>
  </div>
  <div id="chat"></div>
  <div class="row">
    <input id="msg" placeholder="Ask the local agent..." autocomplete="off">
    <button onclick="send(false)">Send</button>
    <button class="grok" onclick="send(true)">Ask Grok</button>
  </div>
  <div class="small">Replies come from the local model. Grok is only used when you tap Ask Grok or start a message with /grok.</div>
</div>
</div>
<script>
var last = null;
var manualIndex = "";
function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function(c) {
    return {"&":"&amp;","<":"&lt;",">":"&gt;","\"":"&quot;","'":"&#39;"}[c];
  });
}
function addMsg(role, text, meta) {
  var chat = document.getElementById('chat');
  var div = document.createElement('div');
  div.className = 'msg ' + (role === 'you' ? 'you' : 'bot');
  div.innerHTML = esc(text) + (meta ? '<div class="meta">' + esc(meta) + '</div>' : '');
  chat.appendChild(div);
  chat.scrollTop = chat.scrollHeight;
  return div;
}
function refresh() {
  fetch('/api/status').then(function(r){ return r.json(); }).then(function(s) {
    var dets = s.detections || [];
    var counts = {};
    dets.forEach(function(d){ counts[d.label] = (counts[d.label] || 0) + 1; });
    var parts = Object.keys(counts).map(function(k){ return counts[k] > 1 ? counts[k] + ' ' + k : k; });
    document.getElementById('detPill').innerText = parts.length ? parts.join(', ') : 'no objects';
    document.getElementById('fpsPill').innerText = 'cam ' + (s.camera_fps || 0) + ' fps' + (s.detector_ok ? ' / det ' + (s.detect_fps || 0) + ' fps' : '');
    var llm = document.getElementById('llmPill');
    llm.innerText = s.llama_ok ? 'local LLM: ready' : 'local LLM: offline';
    llm.className = 'pill ' + (s.llama_ok ? 'ok' : 'warn');
    document.getElementById('idxPill').innerText = 'index: ' + (s.active_index || '-');
    document.getElementById('detStatus').innerText = s.detector_status || '';
    var sel = document.getElementById('idx');
    var names = (s.indices || []).map(function(i){ return i.id; });
    if (sel.options.length !== names.length + 1) {
      sel.innerHTML = '<option value="">Auto (router picks)</option>';
      names.forEach(function(n) {
        var o = document.createElement('option');
        o.value = n; o.text = n;
        sel.appendChild(o);
      });
      sel.value = manualIndex;
    }
  }).catch(function(){});
}
function switchIndex() {
  var v = document.getElementById('idx').value;
  manualIndex = v;
  if (!v) return;
  fetch('/api/index', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({index: v})})
    .then(function(r){ return r.json(); }).then(function(){ refresh(); });
}
function send(grok) {
  var inp = document.getElementById('msg');
  var t = inp.value.trim();
  if (!t) return;
  inp.value = '';
  addMsg('you', t);
  var pending = addMsg('bot', grok ? 'Asking Grok...' : 'Thinking locally...');
  fetch('/api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: t, ask_grok: !!grok, index: manualIndex || null})})
    .then(function(r){ return r.json(); })
    .then(function(res) {
      pending.childNodes[0].nodeValue = res.reply || res.error || '(no reply)';
      var meta = document.createElement('div');
      meta.className = 'meta';
      meta.innerText = (res.source || '') + ' | index ' + (res.index || '-') + (res.route_method ? ' | ' + res.route_method : '') + (res.weights ? ' | ' + res.weights : '');
      pending.appendChild(meta);
      last = {prompt: t.replace(/^[/]grok\s*/i, ''), response: res.reply || '', index: res.index || ''};
      var fb = document.createElement('div');
      fb.className = 'fb';
      var g = document.createElement('button');
      g.className = 'good'; g.innerText = '👍 Good';
      g.onclick = function(){ feedback('good', last, fb); };
      var c = document.createElement('button');
      c.innerText = '✏️ Correct';
      c.onclick = function(){ feedback('correction', last, fb); };
      fb.appendChild(g); fb.appendChild(c);
      pending.appendChild(fb);
      document.getElementById('chat').scrollTop = document.getElementById('chat').scrollHeight;
      refresh();
    })
    .catch(function(e){ pending.childNodes[0].nodeValue = 'Request failed: ' + e; });
}
function feedback(kind, item, fb) {
  if (!item) return;
  var correction = "";
  if (kind === 'correction') {
    correction = prompt('What should it have said?') || "";
    if (!correction.trim()) return;
  }
  fetch('/api/feedback', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({type: kind, prompt: item.prompt, response: item.response, correction: correction, index: item.index})})
    .then(function(r){ return r.json(); })
    .then(function(res){ fb.innerHTML = '<span class="small">' + esc(res.saved ? 'Saved for ' + res.index : (res.error || 'not saved')) + '</span>'; });
}
document.getElementById('msg').addEventListener('keypress', function(e) {
  if (e.key === 'Enter' || e.keyCode === 13) send(false);
});
refresh();
setInterval(refresh, 1500);
</script>
</body></html>
"""


def _json_body(handler):
    length = int(handler.headers.get("Content-Length") or 0)
    if length <= 0:
        return {}
    raw = handler.rfile.read(length)
    try:
        data = json.loads(raw.decode("utf-8"))
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        pass

    def _send(self, code, body, ctype):
        if isinstance(body, str):
            body = body.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj), "application/json")

    def do_GET(self):
        path = self.path.split("?", 1)[0]
        if path == "/":
            self._send(200, HTML, "text/html; charset=utf-8")
            return
        if path == "/video_feed":
            self._stream()
            return
        if path == "/api/status":
            self._json(status())
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        data = _json_body(self)
        if path == "/api/chat":
            self._chat(data)
            return
        if path == "/api/feedback":
            self._feedback(data)
            return
        if path == "/api/index":
            self._index(data)
            return
        self._json({"error": "not found"}, 404)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while True:
                jpg = VISION.get_latest_jpeg() if VISION else None
                if jpg is None and VISION is not None:
                    jpg = VISION.placeholder_jpeg()
                if jpg:
                    self.wfile.write(b"--frame\r\n")
                    self.wfile.write(b"Content-Type: image/jpeg\r\n")
                    self.wfile.write(("Content-Length: %d\r\n\r\n" % len(jpg)).encode("ascii"))
                    self.wfile.write(jpg)
                    self.wfile.write(b"\r\n")
                    self.wfile.flush()
                time.sleep(0.08)
        except (BrokenPipeError, ConnectionResetError, socket.error):
            return

    def _chat(self, data):
        text = str(data.get("message") or data.get("text") or "")
        ask = bool(data.get("ask_grok"))
        override = data.get("index") or None
        dets = VISION.get_latest_detections() if VISION else None
        with HISTORY_LOCK:
            hist = list(HISTORY)
        result = agent_router.handle_chat(text, ask_grok_flag=ask, index_override=override,
                                          detections=dets, history=hist)
        if result.get("reply"):
            with HISTORY_LOCK:
                HISTORY.append({"role": "user", "content": text})
                HISTORY.append({"role": "assistant", "content": result["reply"]})
                del HISTORY[:-8]
        self._json(result)

    def _feedback(self, data):
        kind = data.get("type") or "good"
        if kind not in ("good", "correction"):
            self._json({"saved": False, "error": "type must be good or correction"}, 400)
            return
        index_id = data.get("index") or (weight_index.get_active() or {}).get("id") or "general"
        entry = weight_index.get_index(index_id)
        index_id = entry["id"] if entry else "general"
        rec = {
            "type": kind,
            "prompt": str(data.get("prompt") or ""),
            "response": str(data.get("response") or ""),
        }
        if kind == "correction":
            rec["correction"] = str(data.get("correction") or "")
            if not rec["correction"].strip():
                self._json({"saved": False, "error": "empty correction"}, 400)
                return
        path = weight_index.log_example(index_id, rec)
        self._json({"saved": True, "index": index_id, "path": path})

    def _index(self, data):
        if data.get("add"):
            name = str(data.get("name") or "").strip()
            if not name:
                self._json({"ok": False, "error": "name required"}, 400)
                return
            entry = weight_index.add_adapter(
                name,
                str(data.get("path") or ""),
                str(data.get("description") or ""),
                str(data.get("system_prompt") or ""),
                data.get("tools") if isinstance(data.get("tools"), list) else None,
            )
            self._json({"ok": True, "added": entry, "indices": weight_index.list_indices()})
            return
        name = data.get("index") or data.get("name")
        entry = weight_index.get_index(name)
        if entry is None:
            self._json({"ok": False, "error": "unknown index"}, 404)
            return
        weight_index.set_active_quiet(entry["id"])
        swap = weight_index.apply_index_weights(entry["id"])
        self._json({"ok": True, "active_index": entry["id"], "weights": swap})


def status():
    dets = VISION.get_latest_detections() if VISION else {
        "detections": [], "status": "vision not started", "detector_ok": False,
        "camera_ok": False, "camera_fps": 0, "detect_fps": 0,
    }
    active = weight_index.get_active() or {}
    indices = []
    for e in weight_index.list_indices():
        indices.append({
            "id": e.get("id"),
            "name": e.get("name"),
            "description": e.get("description"),
            "has_lora": bool(e.get("path")) and os.path.isfile(os.path.expanduser(e.get("path") or "")),
        })
    out = dict(dets)
    out["detector_status"] = dets.get("status", "")
    out.update({
        "active_index": active.get("id"),
        "indices": indices,
        "llama_ok": weight_index.llama_health(),
        "loaded_loras": weight_index.get_lora_adapters(),
    })
    return out


def main():
    global VISION
    weight_index.ensure_index()
    VISION = vision_detector.get_vision()
    VISION.start()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    print("TX1 agent UI on port %d" % PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        VISION.stop()
        server.server_close()


if __name__ == "__main__":
    main()
