#!/usr/bin/env python3
"""
TX1 local agent web UI + API on port 8888.

  GET  /              mobile-friendly dark UI (camera left, chat right)
  GET  /video_feed    MJPEG stream
  GET  /api/status    camera, VLM/LLM health, indices, active overlays
  POST /api/chat      local indexed-weights VLM/LLM; Grok/Claude only if explicit
  POST /api/overlay   set or clear live SVG video overlays
  POST /api/feedback  save good / bad ratings (never calls Grok/Claude)
  POST /api/fix       explicit Grok/Claude fix of the output or the index model
  POST /api/index     switch active index or add a new one
  POST /api/models    save the Grok / Claude model picks (never calls them)
  POST /api/shutdown  Exit button: cancel training, stop llama-server, release camera, exit
  GET  /api/conversations        list saved conversations (newest first)
  GET  /api/conversation[?id=]   full saved conversation (default: active)
  POST /api/conversations/new|select|rename|delete   manage saved conversations

Python 3.6 compatible (no ThreadingHTTPServer).
"""
import os
import sys
import json
import signal
import time
import socket
import socketserver
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import weight_index
import lora_trainer
import agent_router
import local_agent
import conversation_store
import web_trainer
import vision_detector
import zoom_crop
import review_queue
import trt_detector
import custom_classes
import scene_graph

PORT = int(os.environ.get("AGENT_PORT", "8888"))
MODEL_LABEL = os.environ.get("AGENT_MODEL_LABEL", "SmolVLM-500M" if agent_router.VLM_MODE else "Qwen-0.5B")

VISION = None
HISTORY = []
HISTORY_LOCK = threading.Lock()
HISTORY_MAX = 200
LAST_CONTEXT = {"context_messages": 0, "history_messages_used": 0}
OVERLAYS = []
OVERLAY_LOCK = threading.Lock()
SCENE_GRAPH = scene_graph.SceneGraph()
PERCEPTION_STOP = threading.Event()
PERCEPTION_THREAD = [None]
SERVER = None
SHUTTING_DOWN = threading.Event()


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
.video { position: relative; background: #000; border-radius: 10px; overflow: hidden; display: flex; justify-content: center; align-items: center; }
/* overflow:hidden lets a flex column squash the video to 0 on short landscape screens; keep its height. */
.video { flex-shrink: 0; }
.video-stage { position: relative; display: inline-block; max-width: 100%; line-height: 0; }
.video-stage img { width: 100%; max-height: 75vh; object-fit: contain; display: block; }
.video-stage svg#overlay { position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; }
.pills { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0; align-items: center; }
.pill { background: #1b2129; border: 1px solid #2c3642; border-radius: 999px; padding: 4px 10px; font-size: 13px; }
.pill.ok { border-color: #2e7d4f; color: #9be7b5; }
.pill.warn { border-color: #8a6d1f; color: #f0d27a; }
.row { display: flex; gap: 6px; align-items: center; margin: 6px 0; }
select, input, textarea { background: #171c22; color: #eee; border: 1px solid #33404d; border-radius: 8px; padding: 10px; font-size: 16px; }
select { flex: 1; }
input { flex: 1; min-width: 0; }
button { background: #263241; color: #fff; border: 1px solid #3a4a5c; border-radius: 8px; padding: 10px 12px; font-size: 15px; white-space: nowrap; cursor: pointer; }
button.mini { padding: 4px 10px; font-size: 13px; border-radius: 999px; }
button.grok { background: #3a2a55; border-color: #6b4fa0; }
button.claude { background: #3f2e1f; border-color: #9c6b3b; }
button.good { background: #1e3d2c; }
button.bad { background: #45232a; border-color: #8a3b48; }
button.on { outline: 2px solid #9be7b5; }
button.exit { background: #4a1f26; border-color: #a33b4a; color: #ffb3bd; margin-left: auto; }
button:disabled, input:disabled, select:disabled { opacity: 0.45; cursor: default; }
#exitBanner { display: none; margin: 8px; padding: 12px 14px; border-radius: 8px; background: #3a1c22; border: 1px solid #a33b4a; color: #ffd6db; font-weight: 600; text-align: center; }
button[disabled] { opacity: 0.55; cursor: default; }
.fb { flex-wrap: wrap; align-items: center; }
.fixstrip { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px; padding: 6px; border: 1px dashed #3a4a5c; border-radius: 8px; align-items: center; }
.fixstrip .small { width: 100%; }
.fixerr { color: #f0a0a0; }
.fixmsg { border-left: 3px solid #6b4fa0; }
#chat { background: #12161b; border-radius: 10px; padding: 8px; flex: 1; min-height: 200px; overflow-y: auto; }
.msg { margin: 6px 0; padding: 8px 10px; border-radius: 10px; white-space: pre-wrap; line-height: 1.35; }
.you { background: #1d2a3a; margin-left: 18%; }
.bot { background: #1a1f26; margin-right: 12%; }
.meta { font-size: 12px; color: #9aa7b4; margin-top: 4px; }
.fb { display: flex; gap: 6px; margin-top: 6px; }
.small { font-size: 12px; color: #8b98a5; }
.modelsel { flex-wrap: wrap; gap: 4px 6px; margin-top: 0; }
.modelsel label { white-space: nowrap; }
.modelsel select { flex: 1 1 150px; min-width: 0; padding: 6px 8px; font-size: 14px; }
.modelsel input { flex: 1 1 120px; padding: 6px 8px; font-size: 14px; }
.modelsel button { padding: 6px 10px; font-size: 13px; }
.keydrawer { max-height: 60vh; }
.keyrow { display: grid; grid-template-columns: 110px minmax(0, 1fr) auto auto; gap: 6px; align-items: center; padding: 6px 4px; border-top: 1px solid #222b35; }
.keyrow .keyname { font-size: 14px; }
.keyrow .keystat { font-size: 12px; color: #8b98a5; grid-column: 2 / 5; }
.keyrow .keystat.set { color: #9be7b5; }
.keyrow input { padding: 7px 8px; font-size: 14px; width: 100%; }
.keyextra { grid-column: 2 / 5; display: flex; gap: 6px; flex-wrap: wrap; }
.keyextra input { flex: 1 1 140px; }
@media (max-width: 520px) {
  .keyrow { grid-template-columns: minmax(0, 1fr) auto auto; }
  .keyrow .keyname { grid-column: 1 / 4; }
  .keyrow .keystat { grid-column: 1 / 4; }
  .keyextra { grid-column: 1 / 4; }
}
.fixusing { font-size: 12px; color: #9aa7b4; }
button.apiask { min-width: 96px; }
.chatdrawer { display: none; background: #12161b; border: 1px solid #2c3642; border-radius: 10px; padding: 6px; margin: 0 0 6px 0; max-height: 42vh; overflow-y: auto; }
.chatdrawer.open { display: block; }
.convitem { display: flex; gap: 6px; align-items: center; padding: 7px 8px; border-radius: 8px; cursor: pointer; border: 1px solid transparent; }
.convitem:hover { background: #1a212a; }
.convitem.active { background: #1d2a3a; border-color: #3a5a80; }
.convmain { flex: 1; min-width: 0; }
.convtitle { font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.convsub { font-size: 12px; color: #8b98a5; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.convitem button { padding: 3px 8px; font-size: 12px; }
.rated { font-size: 12px; margin-left: 4px; }
.rated.good { color: #9be7b5; }
.rated.bad { color: #f0a0a0; }
.reviewdrawer { max-height: 70vh; }
.reviewhead { flex-wrap: wrap; margin: 2px 4px 6px 4px; }
.reviewhead .grow { flex: 1; }
.rqcard { display: flex; gap: 10px; padding: 8px 4px; border-top: 1px solid #222b35; align-items: flex-start; }
.rqcard img { width: 132px; max-width: 38%; height: auto; border-radius: 8px; background: #000; flex: 0 0 auto; }
.rqbody { flex: 1; min-width: 0; display: flex; flex-direction: column; gap: 6px; }
.rqbody textarea { width: 100%; min-height: 64px; resize: vertical; font-size: 15px; padding: 7px 8px; }
.rqactions { display: flex; flex-wrap: wrap; gap: 6px; }
.rqactions button { padding: 7px 10px; font-size: 13px; }
button.rqsave { background: #1e3d2c; border-color: #2e7d4f; }
button.rqdelete { background: transparent; border-color: #8a3b48; color: #f0a0a0; }
.rqmsg { font-size: 12px; color: #9be7b5; }
.rqmsg.err { color: #f0a0a0; }
.rqempty { padding: 10px 6px; }
.rqclass { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center; }
.rqclass input[type=text] { flex: 1 1 160px; min-width: 0; font-size: 14px; padding: 6px 8px; }
.rqclass label { font-size: 13px; color: #c7d0d9; display: inline-flex; align-items: center; gap: 5px; cursor: pointer; }
.ccsection { border-top: 1px solid #2a3542; margin-top: 8px; padding: 6px 4px 2px 4px; }
.cchead { display: flex; align-items: center; gap: 8px; cursor: pointer; font-size: 14px; padding: 4px 0; }
.cchead .grow { flex: 1; }
.ccrow { display: flex; flex-wrap: wrap; align-items: center; gap: 6px; padding: 5px 0; border-top: 1px solid #1c242d; }
.ccrow .cclabel { flex: 1 1 140px; min-width: 0; font-size: 14px; overflow-wrap: anywhere; }
.ccrow .cccounts { color: #8b98a5; font-size: 12px; }
.ccrow button { padding: 5px 9px; font-size: 12px; }
.ccrow button.ccdel { background: transparent; border-color: #8a3b48; color: #f0a0a0; }
.ccmsg { font-size: 12px; color: #9be7b5; }
.ccmsg.err { color: #f0a0a0; }
#reviewBtn .rqbadge { background: #8a6d1f; color: #fff; border-radius: 999px; padding: 0 6px; margin-left: 4px; font-size: 12px; }
@media (max-width: 520px) {
  .rqcard { flex-direction: column; }
  .rqcard img { width: 100%; max-width: 100%; max-height: 240px; object-fit: contain; }
}
#talkHead { flex-wrap: wrap; }
.newidx { display: inline-block; margin-top: 6px; background: #1a2a24; border: 1px solid #2e7d4f; color: #9be7b5; border-radius: 999px; padding: 2px 8px; font-size: 12px; }
/* Hidden = the whole Training Monitor card goes away (display only; training itself keeps running). */
#trainMonitor.tm-collapsed { display: none !important; }
#trainPaneBtn.running::before { content: ''; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #f0b35a; margin-right: 5px; vertical-align: middle; }
.phonetabs { display: none; }
#tabTraining.running::before { content: ''; display: inline-block; width: 8px; height: 8px; border-radius: 50%; background: #f0b35a; margin-right: 5px; vertical-align: middle; }
#tmToggleBtn { margin-left: auto; }
#trainPaneBtn.on { outline: 2px solid #9be7b5; }
/* Phone layout: the page itself never scrolls. The live video stays pinned at the top,
   one compact tab bar (Chat | Training | Controls) sits under it, and the selected tab
   gets the rest of the screen. Chat is the default tab. */
@media (max-width: 719px) {
  html, body { height: 100%; overflow: hidden; overscroll-behavior: none; }
  body { display: flex; flex-direction: column; height: 100vh; height: 100dvh; }
  .wrap { flex: 1 1 auto; min-height: 0; height: auto; overflow: hidden; gap: 4px; padding: 6px; }
  .left { flex: 0 0 auto; position: sticky; top: 0; z-index: 6; background: #0d0f12; }
  /* Fixed-height video pane so it keeps its size before the stream arrives or if the camera drops. */
  .video { height: 28vh; max-height: 28vh; flex: 0 0 auto; }
  .video-stage { height: 100%; max-width: 100%; display: inline-flex; align-items: center; justify-content: center; }
  .video-stage img { width: auto; height: auto; max-width: 100%; max-height: 100%; object-fit: contain; }
  .phonetabs { display: flex; flex: 0 0 auto; gap: 4px; margin: 4px 0 0 0; padding: 3px; background: #12161b; border: 1px solid #2c3642; border-radius: 10px; }
  .phonetab { flex: 1 1 0; min-width: 0; padding: 7px 6px; font-size: 14px; border-radius: 8px; background: transparent; border-color: transparent; color: #c7d0d9; }
  .phonetab.active { background: #263241; border-color: #3a5a80; color: #fff; font-weight: 600; }
  #detStatus:empty { display: none; }
  /* The yellow training banner repeats the Training tab / Training Monitor. */
  #trainStrip { display: none !important; }
  #trainPaneBtn { display: none !important; }
  .right { flex: 1 1 auto; min-height: 0; overflow: hidden; }
  .right > .row, .right > .small { flex: 0 0 auto; }
  .right .chatdrawer { flex: 0 0 auto; max-height: 60vh; -webkit-overflow-scrolling: touch; }
  #chat { flex: 1 1 auto; min-height: 0; overflow-y: auto; -webkit-overflow-scrolling: touch; overscroll-behavior: contain; }
  .right > .small:last-child { display: none; }

  /* Chat tab: only the scrollable chat and the input bar below the tabs. */
  body.phone-tab-chat .pills, body.phone-tab-chat #detStatus, body.phone-tab-chat #trainMonitor,
  body.phone-tab-chat #talkHead, body.phone-tab-chat #idxRow, body.phone-tab-chat #apiModelRow,
  body.phone-tab-chat .right > .chatdrawer { display: none !important; }

  /* Training tab: the full Training Monitor fills the lower pane and scrolls there. */
  body.phone-tab-training .left { flex: 1 1 auto; min-height: 0; display: flex; flex-direction: column; }
  body.phone-tab-training .right, body.phone-tab-training .pills, body.phone-tab-training #detStatus { display: none !important; }
  body.phone-tab-training #trainMonitor, body.phone-tab-training #trainMonitor.tm-collapsed { display: block !important; flex: 1 1 auto; min-height: 0; overflow-y: auto; -webkit-overflow-scrolling: touch; margin-top: 6px !important; }
  body.phone-tab-training #tmToggleBtn { display: none !important; }

  /* Controls tab: status, detector actions, chat tools, drawers, and model pickers. */
  body.phone-tab-controls .left { flex: 0 1 auto; min-height: 0; overflow-y: auto; }
  body.phone-tab-controls #trainMonitor { display: none !important; }
  body.phone-tab-controls .right { flex: 1 1 auto; overflow-y: auto; -webkit-overflow-scrolling: touch; }
  body.phone-tab-controls #chat, body.phone-tab-controls #sendRow { display: none !important; }
  body.phone-tab-controls .right .chatdrawer { max-height: none; }
}
</style></head>
<body class="phone-tab-chat"><div id="exitBanner">Agent stopped — safe to close this tab.</div>
<div class="wrap">
<div class="left">
  <div class="video">
    <div class="video-stage">
      <img id="cam" src="/video_feed" alt="camera">
      <svg id="overlay" viewBox="0 0 1000 1000" preserveAspectRatio="none"></svg>
    </div>
  </div>
  <div class="phonetabs" id="phoneTabs" role="tablist">
    <button type="button" class="phonetab" id="tabChat" role="tab" onclick="setPhoneTab('chat')">Chat</button>
    <button type="button" class="phonetab" id="tabTraining" role="tab" onclick="setPhoneTab('training')">Training</button>
    <button type="button" class="phonetab" id="tabControls" role="tab" onclick="setPhoneTab('controls')">Controls</button>
  </div>
  <div class="pills">
    <span class="pill" id="modelPill">model: ...</span>
    <span class="pill" id="ovPill">overlays: 0</span>
    <span class="pill" id="idxPill">index: ...</span>
    <button class="mini" id="clearOvBtn" onclick="clearOverlay()">Clear overlay</button>
    <span class="pill" id="trtPill" title="On-demand TensorRT YOLOv5n detector">TRT: ...</span>
    <button class="mini" id="detectBtn" onclick="runDetect()" title="Run the on-demand TensorRT detector on the live frame">Detect</button>
    <button class="mini" id="trainPaneBtn" onclick="toggleTrainMonitor()" aria-pressed="true" title="Show or hide the Training Monitor (does not stop training)">Show training</button>
  </div>
  <div class="small" id="detStatus"></div>

  <div id="trainMonitor" style="margin-top:10px; background:#12161b; border:1px solid #2c3642; border-radius:10px; padding:10px 12px;">
    <div class="row tmhead" style="margin:0 0 8px 0; flex-wrap:wrap;">
      <strong style="font-size:14px;">Training Monitor</strong>
      <span class="pill" id="tmState">Idle</span>
      <span class="small" id="tmJob">No training yet</span>
      <button class="mini" id="tmToggleBtn" onclick="toggleTrainMonitor()" aria-expanded="true" title="Hide the Training Monitor (does not stop training)">Hide training</button>
      <button class="mini bad" id="tmCancelBtn" style="display:none;" onclick="cancelTraining()">Cancel</button>
    </div>
    <div id="tmBody">
    <div id="tmGrid" style="display:grid; grid-template-columns: repeat(auto-fit, minmax(130px, 1fr)); gap:6px;"></div>
    <svg id="tmSpark" viewBox="0 0 320 90" preserveAspectRatio="none" style="width:100%; height:90px; margin-top:8px; background:#0d1014; border-radius:6px; display:none;"></svg>
    <div class="small" id="tmQueue" style="margin-top:6px;"></div>
    <div class="small" id="tmLog" style="margin-top:4px; color:#c9d3dd;"></div>
    <div class="row" id="tmLearnRow" style="margin:8px 0 0 0; flex-wrap:wrap; gap:6px; align-items:center;">
      <button class="mini" id="idleLearnBtn" onclick="toggleIdleLearn()" title="When idle, the local model looks at the camera and learns about what it sees">Idle camera learn: On</button>
      <span class="small" id="idleLearnInfo"></span>
      <input id="learnTopicInput" type="text" placeholder="Learn topic..." maxlength="120" style="flex:1; min-width:120px; background:#0d1014; color:#e6edf3; border:1px solid #2c3642; border-radius:6px; padding:5px 7px;" onkeydown="if(event.key==='Enter'){learnTopic();}">
      <button class="mini" id="learnTopicBtn" onclick="learnTopic()">Learn</button>
    </div>
    <div class="small" id="learnTopicNote" style="margin-top:4px;"></div>
    </div>
  </div>
</div>
<div class="right">
  <div class="row" id="talkHead">
    <span class="pill" id="ctxPill">Context: 0 msgs</span>
    <button class="mini" id="chatsBtn" onclick="toggleChats()">Chats</button>
    <button class="mini" id="newChatBtn" onclick="newChat()">New chat</button>
    <button class="mini" id="clearCtxBtn" onclick="clearContext()">Clear</button>
    <button class="mini" id="apiKeysBtn" onclick="toggleKeys()">API keys</button>
    <button class="mini" id="reviewBtn" onclick="toggleReview()" title="Uncertain camera crops waiting for your description">Review</button>
    <button class="mini exit" id="exitBtn" onclick="exitAgent()">Exit</button>
  </div>
  <div class="chatdrawer" id="chatDrawer"><div id="chatList"></div></div>
  <div class="chatdrawer reviewdrawer" id="reviewPanel">
    <div class="row reviewhead">
      <strong style="font-size:14px;">Review Queue</strong>
      <span class="small grow" id="reviewStats">0 / 20</span>
      <button class="mini bad" id="reviewClearBtn" onclick="clearReviewQueue()">Clear all</button>
      <button class="mini" onclick="toggleReview(false)">Close</button>
    </div>
    <div class="small" id="reviewNote" style="margin:0 4px 4px 4px;"></div>
    <div id="reviewList"></div>
    <div class="ccsection" id="customClassesSection">
      <div class="cchead" id="customClassesHead" onclick="toggleCustomClasses()" title="Detector classes learned from your review crops">
        <strong class="grow" id="customClassesTitle">Custom detector classes (0)</strong>
        <span class="small" id="customClassesToggle">Hide</span>
      </div>
      <div id="customClassesBody">
        <div class="small" id="customClassesNote" style="margin:2px 0 4px 0;">Save &amp; Train on a crop to teach the on-demand detector a new class. Custom boxes are drawn in amber with a &#9733;.</div>
        <div id="customClassesList"></div>
      </div>
    </div>
  </div>
  <div class="chatdrawer keydrawer" id="keysPanel">
    <div class="row" style="margin:2px 4px 6px 4px;">
      <strong style="font-size:14px;">API keys</strong>
      <span class="small" style="flex:1;">Saved on the TX1 (owner-only files). Keys are never shown again, only masked.</span>
      <button class="mini" onclick="toggleKeys(false)">Close</button>
    </div>
    <div id="keysList"></div>
  </div>
  <div class="row" id="trainStrip" style="display:none; flex-wrap: wrap; padding: 6px 8px; border: 1px solid #8a6d1f; border-radius: 8px; background: #2a2414;">
    <span class="small" id="trainStripText" style="color:#f0d27a; flex: 1;"></span>
    <button class="mini bad" id="cancelTrainBtn" onclick="cancelTraining()">Cancel training</button>
  </div>
  <div class="row" id="idxRow">
    <label class="small" for="idx">Weight index</label>
    <select id="idx" onchange="switchIndex()"></select>
  </div>
  <div class="row modelsel" id="apiModelRow">
    <label class="small" for="apiModelSel">API model</label>
    <select id="apiModelSel" onchange="onApiModelPick()"></select>
    <input id="apiModelCustom" placeholder="custom model id" style="display:none" autocomplete="off">
    <button class="mini" id="apiModelUse" style="display:none" onclick="saveCustomApiModel()">Use</button>
    <span class="small" id="modelSelStatus"></span>
  </div>
  <div id="chat"></div>
  <div class="row" id="sendRow">
    <input id="msg" placeholder="Ask what's on camera or say 'point out...'" autocomplete="off">
    <button onclick="send('local')">Send</button>
    <button class="grok apiask" id="askApiBtn" onclick="send('api')">Ask API</button>
  </div>
  <div class="small">Send uses the local model. The Ask button (or /api, /grok, /claude, /openai, /gemini, /openrouter, /base44) uses the selected API model.</div>
</div>
</div>
<script>
var last = null;
var manualIndex = "";
var lastOverlaySig = "";
var modelSel = {grok: '', claude: ''};
var apiSel = {provider: 'grok', model: 'grok-4.7', label: 'Grok'};
var apiProviders = [];
var agentStopped = false;
var refreshTimer = null;
var modelSelBusy = {api: false};
var CUSTOM = '__custom__';
var PROVIDER_LABELS = {grok: 'Grok', claude: 'Claude', openai: 'OpenAI', gemini: 'Gemini', openrouter: 'OpenRouter', base44: 'Base44'};
function providerLabel(p) { return PROVIDER_LABELS[p] || p || 'API'; }
function fillApiModelSelect() {
  var sel = document.getElementById('apiModelSel');
  if (!sel || !apiProviders.length) return;
  if (modelSelBusy.api || document.activeElement === sel) return;
  var custom = document.getElementById('apiModelCustom');
  if (custom && custom.style.display !== 'none' && sel.value === CUSTOM) return;
  var current = apiSel.provider + '::' + apiSel.model;
  var sig = JSON.stringify(apiProviders) + '|' + current;
  if (sel._sig === sig) return;
  sel._sig = sig;
  while (sel.firstChild) sel.removeChild(sel.firstChild);
  apiProviders.forEach(function(pr) {
    var g = document.createElement('optgroup');
    g.label = pr.group + (pr.configured ? ' \u2022 key set' : ' \u2022 no key');
    (pr.models || []).forEach(function(m) {
      var o = document.createElement('option');
      o.value = pr.id + '::' + m.id;
      o.text = (m.label && m.label !== m.id) ? (m.label + ' - ' + m.id) : m.id;
      g.appendChild(o);
    });
    var cu = document.createElement('option');
    cu.value = pr.id + '::' + CUSTOM;
    cu.text = 'Custom ' + pr.label + ' model...';
    g.appendChild(cu);
    sel.appendChild(g);
  });
  sel.value = current;
}
function updateApiLabels() {
  var btn = document.getElementById('askApiBtn');
  if (btn) btn.innerText = 'Ask ' + providerLabel(apiSel.provider);
  var autos = document.querySelectorAll('.rqauto');
  for (var a = 0; a < autos.length; a++) {
    if (!autos[a].disabled) autos[a].innerText = 'Auto-fill with ' + providerLabel(apiSel.provider);
  }
  var txt = 'Using ' + providerLabel(apiSel.provider) + ' (' + apiSel.model + ')';
  var subs = document.querySelectorAll('.fixusing');
  for (var i = 0; i < subs.length; i++) subs[i].innerText = txt;
}
function syncModelSelectors(s) {
  if (s.grok_model) modelSel.grok = s.grok_model;
  if (s.claude_model) modelSel.claude = s.claude_model;
  if (Array.isArray(s.providers)) apiProviders = s.providers;
  if (s.active_provider) apiSel.provider = s.active_provider;
  if (s.active_model) apiSel.model = s.active_model;
  fillApiModelSelect();
  updateApiLabels();
}
function showCustom(show) {
  document.getElementById('apiModelCustom').style.display = show ? '' : 'none';
  document.getElementById('apiModelUse').style.display = show ? '' : 'none';
}
function saveApiModelPick(provider, id) {
  modelSelBusy.api = true;
  var st = document.getElementById('modelSelStatus');
  return postJSON('/api/models', {active_provider: provider, active_model: id}).then(function(res) {
    modelSelBusy.api = false;
    var sel = document.getElementById('apiModelSel');
    sel._sig = null;
    if (!res.ok) {
      st.innerText = res.error || 'Could not save model';
      refresh();
      return;
    }
    showCustom(false);
    syncModelSelectors(res);
    st.innerText = 'API model: ' + providerLabel(res.active_provider) + ' ' + res.active_model;
  }).catch(function(e) {
    modelSelBusy.api = false;
    st.innerText = 'Could not save model: ' + e;
  });
}
function splitPick(v) {
  var i = String(v || '').indexOf('::');
  if (i < 0) return [apiSel.provider, v];
  return [v.slice(0, i), v.slice(i + 2)];
}
function onApiModelPick() {
  var sel = document.getElementById('apiModelSel');
  var parts = splitPick(sel.value);
  if (parts[1] === CUSTOM) {
    showCustom(true);
    var inp = document.getElementById('apiModelCustom');
    inp.value = '';
    inp.placeholder = 'custom ' + providerLabel(parts[0]) + ' model id';
    inp._provider = parts[0];
    inp.focus();
    return;
  }
  showCustom(false);
  if (parts[1]) saveApiModelPick(parts[0], parts[1]);
}
function saveCustomApiModel() {
  var inp = document.getElementById('apiModelCustom');
  var v = inp.value.trim();
  if (!v) return;
  saveApiModelPick(inp._provider || apiSel.provider, v);
}
function modelMeta(res) {
  var src = res.source || '';
  if (res.model && isApiSource(src)) return src + ' | ' + res.model;
  return src;
}
function isApiSource(src) {
  src = String(src || '');
  return ['grok', 'claude', 'openai', 'gemini', 'openrouter', 'base44'].some(function(p) { return src.indexOf(p) === 0; });
}
function esc(s) {
  return String(s == null ? "" : s).replace(/[&<>"']/g, function(c) {
    return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;"}[c];
  });
}
function svgEl(tag, attrs) {
  var el = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (var k in attrs) {
    if (attrs.hasOwnProperty(k)) el.setAttribute(k, String(attrs[k]));
  }
  return el;
}
function drawTag(svg, x, y, text, color) {
  if (!text) return;
  var padX = 8, h = 30;
  var w = Math.max(48, text.length * 13 + padX * 2);
  var rx = Math.max(4, Math.min(1000 - w - 4, x));
  var ry = Math.max(4, Math.min(1000 - h - 4, y));
  svg.appendChild(svgEl("rect", {
    x: rx, y: ry, width: w, height: h, rx: 6,
    fill: "rgba(13,15,18,0.82)", stroke: color, "stroke-width": 2
  }));
  var t = svgEl("text", {
    x: rx + padX, y: ry + 21, fill: "#ffffff",
    "font-size": 20, "font-family": "-apple-system,system-ui,sans-serif", "font-weight": "600"
  });
  t.textContent = text;
  svg.appendChild(t);
}
function renderOverlays(items) {
  items = Array.isArray(items) ? items : [];
  var sig = JSON.stringify(items);
  if (sig === lastOverlaySig) return;
  lastOverlaySig = sig;
  var svg = document.getElementById("overlay");
  while (svg.firstChild) svg.removeChild(svg.firstChild);
  var defs = svgEl("defs", {});
  items.forEach(function(it, idx) {
    var col = it.color || "#38bdf8";
    if (it.type === "arrow") {
      var m = svgEl("marker", {
        id: "ah-" + idx, markerWidth: 10, markerHeight: 10,
        refX: 8, refY: 5, orient: "auto", markerUnits: "strokeWidth"
      });
      m.appendChild(svgEl("path", { d: "M0,1 L9,5 L0,9 z", fill: col }));
      defs.appendChild(m);
    }
  });
  svg.appendChild(defs);
  items.forEach(function(it, idx) {
    var col = it.color || "#38bdf8";
    if (it.type === "box") {
      var boxAttrs = {
        x: it.x, y: it.y, width: it.w, height: it.h, rx: 8,
        fill: col, "fill-opacity": 0.14, stroke: col, "stroke-width": 4
      };
      if (it.dashed) boxAttrs["stroke-dasharray"] = "14 9";
      svg.appendChild(svgEl("rect", boxAttrs));
      if (it.label) drawTag(svg, it.x, it.y - 34, it.label, col);
    } else if (it.type === "circle") {
      svg.appendChild(svgEl("circle", {
        cx: it.x, cy: it.y, r: it.r,
        fill: col, "fill-opacity": 0.14, stroke: col, "stroke-width": 4
      }));
      if (it.label) drawTag(svg, it.x - it.r, it.y - it.r - 34, it.label, col);
    } else if (it.type === "arrow") {
      svg.appendChild(svgEl("line", {
        x1: it.x1, y1: it.y1, x2: it.x2, y2: it.y2,
        stroke: col, "stroke-width": 5, "stroke-linecap": "round",
        "marker-end": "url(#ah-" + idx + ")"
      }));
      if (it.label) drawTag(svg, (it.x1 + it.x2) / 2, (it.y1 + it.y2) / 2 - 34, it.label, col);
    } else if (it.type === "line") {
      svg.appendChild(svgEl("line", {
        x1: it.x1, y1: it.y1, x2: it.x2, y2: it.y2,
        stroke: col, "stroke-width": 4, "stroke-linecap": "round"
      }));
      if (it.label) drawTag(svg, (it.x1 + it.x2) / 2, (it.y1 + it.y2) / 2 - 34, it.label, col);
    } else if (it.type === "label") {
      drawTag(svg, it.x, it.y, it.label || "", col);
    }
  });
  var pill = document.getElementById("ovPill");
  if (pill) {
    pill.innerText = "overlays: " + items.length;
    pill.className = "pill" + (items.length ? " ok" : "");
  }
}
function renderTrtPill(s) {
  var pill = document.getElementById('trtPill');
  if (!pill) return;
  var t = s && s.trt_detector ? s.trt_detector : null;
  if (t && t.available) {
    var dmode = t.daemon && t.daemon.mode ? t.daemon.mode : '';
    var sg = s && s.scene_graph ? s.scene_graph : null;
    if (dmode === 'daemon' && sg) {
      pill.innerText = 'TRT: daemon · ' + (sg.track_count || 0) + ' trk · ' + (sg.free_space || 'clear');
    } else if (dmode === 'paused') {
      pill.innerText = 'TRT: paused (training)';
    } else {
      pill.innerText = 'TRT: on-demand';
    }
    pill.style.color = '#4ade80';
    pill.style.opacity = '0.85';
  } else {
    pill.innerText = 'TRT: not built';
    pill.style.color = '';
    pill.style.opacity = '0.55';
  }
}
var TRT_STATUS_UNTIL = 0;
function runDetect() {
  var btn = document.getElementById('detectBtn');
  var st = document.getElementById('detStatus');
  if (btn) btn.disabled = true;
  if (st) st.innerText = 'Running on-demand TensorRT detector...';
  fetch('/api/detect', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'})
    .then(function(r){ return r.json(); })
    .then(function(res) {
      if (btn) btn.disabled = false;
      if (!res.ok) {
        if (st) st.innerText = res.error || 'Detect failed';
        return;
      }
      var dets = res.detections || [];
      if (st) {
        if (!dets.length) {
          st.innerText = 'TensorRT: no objects detected (' + (res.elapsed_ms || 0) + ' ms)';
        } else {
          st.innerText = 'TensorRT: ' + dets.map(function(d){ return d.label + ' ' + Math.round((d.conf || 0) * 100) + '%'; }).join(', ')
            + ' (' + (res.elapsed_ms || 0) + ' ms)';
        }
      }
      TRT_STATUS_UNTIL = Date.now() + 8000;
      renderOverlays(res.overlays || []);
    })
    .catch(function(e) {
      if (btn) btn.disabled = false;
      if (st) st.innerText = 'Detect failed: ' + e;
    });
}
function clearOverlay() {
  fetch('/api/overlay', {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({clear: true})
  }).then(function(r){ return r.json(); }).then(function(res) {
    renderOverlays(res.overlays || []);
  }).catch(function(){});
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
function ctxLabel(n) {
  n = parseInt(n, 10);
  if (isNaN(n) || n < 0) n = 0;
  return 'Context: ' + n + (n === 1 ? ' msg' : ' msgs');
}
function setContextPill(n) {
  var pill = document.getElementById('ctxPill');
  if (pill) pill.innerText = ctxLabel(n);
}

function tmKind(j) {
  if (!j) return '';
  var k = j.kind || 'training';
  if (k === 'fix_model') return 'Fix model' + (j.provider ? ' (' + providerLabel(j.provider) + ')' : '');
  if (k === 'web_learn') {
    if (j.source === 'idle_camera') return j.zoom_retry ? 'Idle camera (zoomed) web training' : 'Idle camera web training';
    return 'Web training';
  }
  if (k === 'auto_incremental') return 'Auto incremental training';
  return k;
}
function tmNum(x, d) {
  if (x === null || x === undefined || x === '' || isNaN(parseFloat(x))) return '-';
  return parseFloat(x).toFixed(d === undefined ? 3 : d);
}
function tmCell(label, value) {
  return '<div style="background:#171c22; border:1px solid #26313d; border-radius:6px; padding:5px 7px;"><div class="small">' + label + '</div><div style="font-size:14px;">' + value + '</div></div>';
}
function tmSpark(hist) {
  var svg = document.getElementById('tmSpark');
  if (!svg) return;
  if (!hist || !hist.length) { svg.style.display = 'none'; svg.innerHTML = ''; return; }
  svg.style.display = 'block';
  var W = 320, H = 90, pad = 6;
  var vals = [];
  hist.forEach(function(h){ if (h.loss != null) vals.push(h.loss); if (h.pass_avg != null) vals.push(h.pass_avg); });
  var lo = Math.min.apply(null, vals), hi = Math.max.apply(null, vals);
  if (!isFinite(lo) || !isFinite(hi)) { svg.style.display = 'none'; return; }
  if (hi - lo < 1e-6) { hi += 0.5; lo -= 0.5; }
  var n = hist.length;
  function X(i) { return pad + (n === 1 ? (W - 2 * pad) / 2 : i * (W - 2 * pad) / (n - 1)); }
  function Y(v) { return H - pad - (v - lo) * (H - 2 * pad) / (hi - lo); }
  var parts = [];
  parts.push('<text x="4" y="10" fill="#6f7d8a" font-size="9">' + hi.toFixed(2) + '</text>');
  parts.push('<text x="4" y="' + (H - 3) + '" fill="#6f7d8a" font-size="9">' + lo.toFixed(2) + '</text>');
  var line = [];
  hist.forEach(function(h, i){
    if (h.loss == null) return;
    parts.push('<circle cx="' + X(i).toFixed(1) + '" cy="' + Y(h.loss).toFixed(1) + '" r="2.2" fill="#7fb3ff"></circle>');
  });
  hist.forEach(function(h, i){
    if (h.pass_avg == null) return;
    line.push(X(i).toFixed(1) + ',' + Y(h.pass_avg).toFixed(1));
  });
  if (line.length > 1) parts.push('<polyline points="' + line.join(' ') + '" fill="none" stroke="#f0b35a" stroke-width="1.8"></polyline>');
  svg.innerHTML = parts.join('');
}
function renderTrainingMonitor(t) {
  var pill = document.getElementById('tmState');
  if (!pill || !t) return;
  var act = t.active || null;
  var queued = t.queued || [];
  var j = act;
  var label = 'Idle', cls = 'pill';
  if (act) { label = 'Training'; cls = 'pill warn'; }
  else if (queued.length) {
    var nRest = t.pending_restored || 0;
    label = nRest ? ('Queued (' + queued.length + ' \u00b7 resumes when idle)') : 'Queued';
    cls = 'pill warn'; j = queued[0];
  }
  else if (t.last_done) {
    j = t.last_done;
    label = j.state === 'done' ? 'Done' : (j.state === 'canceled' ? 'Canceled' : 'Failed');
    cls = j.state === 'done' ? 'pill ok' : 'pill warn';
  }
  pill.className = cls;
  pill.innerText = label;
  var jobTxt = document.getElementById('tmJob');
  if (j) {
    jobTxt.innerText = tmKind(j) + ' \u00b7 index ' + (j.index || '-') + (!act && !queued.length ? ' \u00b7 last run' : '');
  } else {
    jobTxt.innerText = 'No training yet';
  }
  var cb = document.getElementById('tmCancelBtn');
  if (cb) cb.style.display = (act || queued.length) ? '' : 'none';
  var grid = document.getElementById('tmGrid');
  if (j) {
    var passTxt = (j.pass_num != null) ? (' (Pass ' + j.pass_num + ')') : '';
    var accumTxt = (j.accum != null && Number(j.accum) > 1) ? (' \u00b7 \u00d7' + j.accum + ' samples/step') : '';
    var p1 = j.pass1_avg, cur = j.pass_avg;
    var passAvg = (p1 != null && parseFloat(p1) > 0 && j.pass_num && j.pass_num >= 2) ? (tmNum(p1, 2) + ' \u2192 ' + tmNum(cur, 2)) : tmNum(cur != null ? cur : p1);
    var sample = (j.sample_idx != null) ? ('#' + j.sample_idx + (j.num_samples ? '/' + j.num_samples : '') + ' \u00b7 ' + tmNum(j.loss)) : tmNum(j.loss);
    var lr = (j.lr != null) ? Number(j.lr).toExponential(1) : '-';
    var ra = lr + ' / ' + (j.rank != null ? j.rank : '-') + (j.alpha != null ? (', \u03b1 ' + j.alpha) : '');
    var el = (j.elapsed_s != null) ? (j.elapsed_s + 's') : '-';
    grid.innerHTML =
      tmCell('Step', (j.step || 0) + '/' + (j.steps || '?') + passTxt + accumTxt) +
      tmCell('Pass avg loss', passAvg) +
      tmCell('Sample loss', sample) +
      tmCell('Grad norm', tmNum(j.grad_norm)) +
      tmCell('LR / Rank', ra) +
      tmCell('Elapsed', el);
  } else {
    grid.innerHTML = '';
  }
  tmSpark(j ? j.loss_history : null);
  var q = document.getElementById('tmQueue');
  if (queued.length) {
    q.innerText = 'Queue (' + queued.length + '): ' + queued.map(function(x, i){
      return '#' + (i + 1) + ' ' + tmKind(x) + ' on ' + (x.index || '-') + (x.message && x.message.indexOf('Paused') === 0 ? ' (paused, will resume)' : '') + (x.restored && t.queue_held ? ' (restored, resumes when idle)' : '');
    }).join(' \u00b7 ');
  } else {
    q.innerText = '';
  }
  var log = document.getElementById('tmLog');
  log.innerText = j && j.message ? j.message : '';
  TRAIN_PANE_STATUS = t;
  updateTrainPaneLabel();
}
function updateTrainStrip(t) {
  var strip = document.getElementById('trainStrip');
  var txt = document.getElementById('trainStripText');
  if (!strip || !txt) return;
  var act = t && t.active ? t.active : null;
  var qlen = (t && t.queue_len) ? t.queue_len : 0;
  var waiting = (!act && t && t.state === 'queued') ? t : null;
  if (!act && !waiting && qlen === 0) {
    if (t && t.state === 'canceled' && strip.getAttribute('data-show-cancel') === '1') {
      strip.style.display = 'flex';
      txt.innerText = 'Training canceled: ' + (t.kind || 'training') + ' on ' + (t.index || '-');
      var cb = document.getElementById('cancelTrainBtn');
      if (cb) cb.style.display = 'none';
      return;
    }
    strip.style.display = 'none';
    strip.removeAttribute('data-show-cancel');
    return;
  }
  strip.style.display = 'flex';
  var cb2 = document.getElementById('cancelTrainBtn');
  if (cb2) { cb2.style.display = ''; cb2.disabled = false; }
  var line = '';
  var j = act || waiting;
  if (j) {
    var step = '';
    if (j.steps) step = ', step ' + (j.step || 0) + '/' + j.steps;
    var el = (j.elapsed_s != null && act) ? (', ' + j.elapsed_s + 's') : '';
    line = 'Training ' + (j.state || '') + ': ' + (j.kind || 'training') + ' on index ' + (j.index || '-') + step + el;
    if (j.message) line += ' | ' + j.message;
  }
  if (qlen > 0) {
    var names = (t.queued || []).map(function(q){ return (q.kind || 'job') + ' ' + (q.index || ''); }).join(', ');
    line += (line ? ' ' : '') + '· ' + qlen + ' queued' + (names ? (' (' + names + ')') : '');
  }
  txt.innerText = line;
}
var IDLE_LEARN_ON = true;
function renderIdleLearn(s) {
  var btn = document.getElementById('idleLearnBtn');
  if (!btn || !s) return;
  IDLE_LEARN_ON = !!s.idle_auto_learn;
  btn.innerText = 'Idle camera learn: ' + (IDLE_LEARN_ON ? 'On' : 'Off');
  btn.className = IDLE_LEARN_ON ? 'mini ok' : 'mini';
  var info = document.getElementById('idleLearnInfo');
  if (info) {
    var bits = [];
    if (s.idle_last_topic) bits.push('last camera topic: ' + (s.idle_last_zoom ? '(zoomed) ' : '') + s.idle_last_topic);
    if (IDLE_LEARN_ON && s.idle_next_in_s != null && !(s.training && s.training.active)) bits.push('next check in ~' + s.idle_next_in_s + 's');
    info.innerText = bits.join(' \u00b7 ');
  }
}
function toggleIdleLearn() {
  fetch('/api/learn/idle', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({enabled: !IDLE_LEARN_ON})})
    .then(function(r){ return r.json(); })
    .then(function(res){ renderIdleLearn(res); })
    .catch(function(e){ var n = document.getElementById('learnTopicNote'); if (n) n.innerText = 'Could not change idle learning: ' + e; });
}
function learnTopic() {
  var inp = document.getElementById('learnTopicInput');
  var note = document.getElementById('learnTopicNote');
  var topic = inp ? inp.value.trim() : '';
  if (!topic) { if (note) note.innerText = 'Type a topic to learn first.'; return; }
  if (note) note.innerText = 'Starting web learning for "' + topic + '"...';
  fetch('/api/learn', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify({topic: topic})})
    .then(function(r){ return r.json(); })
    .then(function(res){
      if (res && res.ok) {
        if (note) note.innerText = res.queued ? ('Queued web learning for "' + topic + '" (#' + (res.queue_position || 1) + ').') : ('Started web learning for "' + topic + '".');
        if (inp) inp.value = '';
      } else if (note) {
        note.innerText = 'Could not start learning: ' + ((res && res.error) || 'unknown error');
      }
    })
    .catch(function(e){ if (note) note.innerText = 'Could not start learning: ' + e; });
}

function cancelTraining() {
  var cb = document.getElementById('cancelTrainBtn');
  if (cb) { cb.disabled = true; cb.innerText = 'Canceling...'; }
  postJSON('/api/train/cancel', {}).then(function(){
    var strip = document.getElementById('trainStrip');
    if (strip) strip.setAttribute('data-show-cancel', '1');
    if (cb) { cb.innerText = 'Cancel training'; }
    refresh();
    setTimeout(function(){ var st = document.getElementById('trainStrip'); if (st) st.removeAttribute('data-show-cancel'); refresh(); }, 4000);
  }).catch(function(){ if (cb) { cb.disabled = false; cb.innerText = 'Cancel training'; } });
}
function clearContext() {
  postJSON('/api/context/clear', {}).then(function(res) {
    setContextPill(res && res.context_messages != null ? res.context_messages : 0);
    noteConv(res);
    loadConversation(null, true);
  }).catch(function(){});
}
function refresh() {
  if (agentStopped) return;
  fetch('/api/status').then(function(r){ return r.json(); }).then(function(s) {
    syncConversation(s);
    reviewCountBadge(s);
    if (reviewOpen) loadReviewQueue();
    if (s.context_messages != null) setContextPill(s.context_messages);
    updateTrainStrip(s.training);
    renderTrainingMonitor(s.training);
    renderIdleLearn(s);
    var mp = document.getElementById('modelPill');
    var prefix = s.vlm_mode ? 'VLM: ' : 'LLM: ';
    var lbl = s.model_label || (s.vlm_mode ? 'SmolVLM-500M' : 'Qwen-0.5B');
    mp.innerText = prefix + lbl + (s.llama_ok ? '' : ' (offline)');
    mp.className = 'pill ' + (s.llama_ok ? 'ok' : 'warn');
    document.getElementById('idxPill').innerText = 'index: ' + (s.active_index || '-');
    if (Date.now() < TRT_STATUS_UNTIL) {
      // keep the Detect button result visible for a few seconds
    } else if (s.yolo_enabled && s.detections && s.detections.length) {
      var counts = {};
      s.detections.forEach(function(d){ counts[d.label] = (counts[d.label] || 0) + 1; });
      var parts = Object.keys(counts).map(function(k){ return counts[k] > 1 ? counts[k] + ' ' + k : k; });
      document.getElementById('detStatus').innerText = 'YOLO: ' + parts.join(', ');
    } else {
      document.getElementById('detStatus').innerText = s.camera_ok ? (s.vlm_mode ? 'Live VLM vision ready' : 'Camera live (fallback LLM mode)') : (s.detector_status || 'Waiting for camera...');
    }
    renderTrtPill(s);
    renderOverlays(s.overlays || []);
    syncModelSelectors(s);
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
function send(target) {
  var inp = document.getElementById('msg');
  var t = inp.value.trim();
  if (!t) return;
  inp.value = '';
  var askApi = (target === 'api' || target === 'grok' || target === 'claude' || target === true);
  var slashProv = slashProviderOf(t);
  chatBusy++;
  var sendConv = convId;
  addMsg('you', t);
  var waitProv = slashProv ? (slashProv === 'api' ? apiSel.provider : slashProv) : (askApi ? apiSel.provider : '');
  var waitTxt = waitProv ? ('Asking ' + providerLabel(waitProv) + '...') : 'Thinking locally...';
  var pending = addMsg('bot', waitTxt);
  fetch('/api/chat', {method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify({message: t, ask_api: askApi, provider: askApi ? apiSel.provider : null, index: manualIndex || null,
      conversation_id: sendConv || null})})
    .then(function(r){ return r.json(); })
    .then(function(res) {
      noteConv(res);
      pending.childNodes[0].nodeValue = res.reply || res.error || '(no reply)';
      if (res.clear_overlay) {
        renderOverlays([]);
      } else if (res.overlays && res.overlays.length) {
        renderOverlays(res.overlays);
      }
      if (res.train_job_id) {
        var learnNote = document.createElement('div');
        learnNote.className = 'meta';
        learnNote.innerText = 'Web training job started...';
        pending.appendChild(learnNote);
        pollLearnJob(res.train_job_id, learnNote);
      }
      var meta = document.createElement('div');
      meta.className = 'meta';
      var ovNote = (res.overlays && res.overlays.length) ? (' | ' + res.overlays.length + ' overlay' + (res.overlays.length > 1 ? 's' : '')) : '';
      var ctxNote = '';
      if (res.context_messages != null) {
        ctxNote = ' | ctx ' + res.context_messages + (res.context_messages === 1 ? ' msg' : ' msgs');
        setContextPill(res.context_messages);
      }
      meta.innerText = modelMeta(res) + ' | index ' + (res.index || '-') + (res.route_method ? ' | ' + res.route_method : '') + (res.weights ? ' | ' + res.weights : '') + ovNote + ctxNote;
      pending.appendChild(meta);
      if (res.auto_created_index) {
        var badge = document.createElement('span');
        badge.className = 'newidx';
        var nid = res.auto_created_id || res.index || '';
        badge.innerText = 'New index created: ' + nid;
        if (res.auto_created_description) badge.title = res.auto_created_description;
        pending.appendChild(badge);
      }
      var item = {prompt: stripCmd(t), response: res.reply || '', index: res.index || '',
        message_id: res.assistant_message_id || null, conversation_id: res.conversation_id || sendConv || null};
      attachFeedback(pending, item);
      document.getElementById('chat').scrollTop = document.getElementById('chat').scrollHeight;
      if (res.train_job_id) watchJobSaved(res.train_job_id);
      chatDone();
      refresh();
    })
    .catch(function(e){ pending.childNodes[0].nodeValue = 'Request failed: ' + e; chatDone(); });
}
function pollLearnJob(jobId, note) {
  if (agentStopped) return;
  fetch('/api/train/status?job=' + encodeURIComponent(jobId))
    .then(function(r){ return r.json(); })
    .then(function(st) {
      if (st && st.message) note.innerText = st.message;
      if (!st || st.state === 'done' || st.state === 'failed' || st.state === 'canceled' || st.state === 'error') {
        refresh();
        return;
      }
      setTimeout(function(){ pollLearnJob(jobId, note); }, 1500);
    })
    .catch(function(){ setTimeout(function(){ pollLearnJob(jobId, note); }, 2500); });
}
function postJSON(url, body) {
  return fetch(url, {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
    .then(function(r){ return r.json(); });
}
function attachFeedback(div, item) {
  var fb = document.createElement('div');
  fb.className = 'fb';
  var g = document.createElement('button');
  g.className = 'mini good'; g.innerText = 'Good';
  var b = document.createElement('button');
  b.className = 'mini bad'; b.innerText = 'Bad';
  var status = document.createElement('span');
  status.className = 'small';
  g.onclick = function(){ rate('good', item, g, b, status, div); };
  b.onclick = function(){ rate('bad', item, g, b, status, div); };
  fb.appendChild(g); fb.appendChild(b); fb.appendChild(status);
  div.appendChild(fb);
  div._fb = fb;
}
function rate(kind, item, g, b, status, div) {
  postJSON('/api/feedback', {type: kind, prompt: item.prompt, response: item.response, index: item.index,
      message_id: item.message_id || null, conversation_id: item.conversation_id || convId || null})
    .then(function(res) {
      if (!res.saved) { status.innerText = res.error || 'not saved'; return; }
      noteConv(res);
      g.className = 'mini good' + (kind === 'good' ? ' on' : '');
      b.className = 'mini bad' + (kind === 'bad' ? ' on' : '');
      status.innerText = kind === 'good' ? 'Saved as good' : 'Saved as bad';
      if (kind === 'bad') showFixStrip(div, item);
      else if (div && div._strip) { div._strip.parentNode.removeChild(div._strip); div._strip = null; }
    })
    .catch(function(e){ status.innerText = 'Feedback failed: ' + e; });
}
function showFixStrip(div, item) {
  if (div._strip) return;
  var strip = document.createElement('div');
  strip.className = 'fixstrip';
  var note = document.createElement('span');
  note.className = 'small';
  note.innerText = 'Have the selected API model fix it:';
  strip.appendChild(note);
  var buttons = [];
  [['output', 'Fix output'], ['model', 'Fix model']].forEach(function(spec) {
    var btn = document.createElement('button');
    btn.className = 'mini grok';
    btn.innerText = spec[1];
    btn.onclick = function(){ runFix(spec[0], apiSel.provider, item, strip, buttons, note); };
    buttons.push(btn);
    strip.appendChild(btn);
  });
  var using = document.createElement('span');
  using.className = 'fixusing';
  using.innerText = 'Using ' + providerLabel(apiSel.provider) + ' (' + apiSel.model + ')';
  strip.appendChild(using);
  div.appendChild(strip);
  div._strip = strip;
  document.getElementById('chat').scrollTop = document.getElementById('chat').scrollHeight;
}
function pollTrain(jobId, mode, label, item, strip, buttons, note) {
  if (agentStopped) return;
  fetch('/api/train/status?job=' + encodeURIComponent(jobId))
    .then(function(r){ return r.json(); })
    .then(function(st) {
      if (st.state === 'done') {
        buttons.forEach(function(x){ x.disabled = false; });
        chatDone();
        var res = st.result || {};
        note.className = 'small';
        note.innerText = 'Model weights updated by ' + label + ' for ' + (res.index || item.index || '-');
        var m = addMsg('bot', res.summary || 'Model weights updated.');
        m.className += ' fixmsg';
        var meta = document.createElement('div');
        meta.className = 'meta';
        meta.innerText = (modelMeta(res) || label) + ' | index ' + (res.index || '-') + ' | local weights after LoRA training';
        m.appendChild(meta);
        if (res.overlays && res.overlays.length) renderOverlays(res.overlays);
        if (res.reply) attachFeedback(m, {prompt: item.prompt, response: res.reply || '', index: res.index || item.index});
        refresh();
        return;
      }
      if (st.state === 'canceled') {
        buttons.forEach(function(x){ x.disabled = false; });
        chatDone();
        note.className = 'small';
        note.innerText = st.message || 'Training canceled';
        return;
      }
      if (st.state === 'error') {
        buttons.forEach(function(x){ x.disabled = false; });
        chatDone();
        note.className = 'small fixerr';
        var msg = st.error || st.message || 'Training failed';
        var raw = st.result && st.result.raw;
        if (raw) msg += ' Reply preview: ' + raw;
        note.innerText = msg;
        return;
      }
      note.className = 'small';
      if (st.state === 'queued') {
        note.innerText = st.message && st.message.indexOf('Paused') === 0 ? st.message : ('Queued — will run after current training finishes' + (st.message && st.message.indexOf('Queued (#') === 0 ? '' : ''));
      } else {
        note.innerText = st.message || 'Training...';
      }
      setTimeout(function(){ pollTrain(jobId, mode, label, item, strip, buttons, note); }, 1500);
    })
    .catch(function(e){
      buttons.forEach(function(x){ x.disabled = false; });
      chatDone();
      note.className = 'small fixerr';
      note.innerText = 'Training status failed: ' + e;
    });
}
function runFix(mode, provider, item, strip, buttons, note) {
  provider = apiSel.provider || provider;
  var label = providerLabel(provider);
  buttons.forEach(function(x){ x.disabled = true; });
  note.className = 'small';
  note.innerText = 'Asking ' + label + (mode === 'output' ? ' to fix the output...' : ' to fix the model...');
  chatBusy++;
  postJSON('/api/fix', {mode: mode, provider: provider, prompt: item.prompt, response: item.response, index: item.index,
    message_id: item.message_id || null, conversation_id: item.conversation_id || convId || null})
    .then(function(res) {
      buttons.forEach(function(x){ x.disabled = false; });
      noteConv(res);
      if (!res.ok) {
        note.className = 'small fixerr';
        note.innerText = (res.error || 'Fix failed') + (res.raw ? (' Reply preview: ' + res.raw) : '');
        chatDone();
        return;
      }
      if (mode === 'model' && res.async && res.job_id) {
        if (res.queued) note.innerText = res.message || ('Queued (#' + res.queue_position + ') — will run after current training finishes');
        refresh();
        pollTrain(res.job_id, mode, label, item, strip, buttons, note);
        return;
      }
      chatDone();
      note.innerText = mode === 'output' ? ('Fixed output from ' + label + ' saved for ' + res.index) : ('Model fix from ' + label + ' applied to ' + res.index);
      if (mode === 'output' && res.training) note.innerText += '. ' + res.training;
      var m;
      if (mode === 'output') {
        m = addMsg('bot', res.reply || '');
        m.className += ' fixmsg';
        var meta = document.createElement('div');
        meta.className = 'meta';
        meta.innerText = (modelMeta(res) || label) + ' | index ' + (res.index || '-') + ((res.overlays && res.overlays.length) ? (' | ' + res.overlays.length + ' overlay' + (res.overlays.length > 1 ? 's' : '')) : '');
        m.appendChild(meta);
        if (res.overlays && res.overlays.length) renderOverlays(res.overlays);
        attachFeedback(m, {prompt: item.prompt, response: res.reply || '', index: res.index || item.index});
      } else {
        m = addMsg('bot', res.summary || 'Model updated.');
        m.className += ' fixmsg';
        var meta2 = document.createElement('div');
        meta2.className = 'meta';
        meta2.innerText = (modelMeta(res) || label) + ' | index ' + (res.index || '-');
        m.appendChild(meta2);
      }
      refresh();
    })
    .catch(function(e){
      buttons.forEach(function(x){ x.disabled = false; });
      chatDone();
      note.className = 'small fixerr';
      note.innerText = 'Fix failed: ' + e;
    });
}
function watchJobSaved(jobId) {
  // Background job (e.g. Fix model) saves its result into the conversation when it ends;
  // the status poll then redraws the chat from the saved copy.
  if (agentStopped) return;
  fetch('/api/train/status?job=' + encodeURIComponent(jobId))
    .then(function(r){ return r.json(); })
    .then(function(st) {
      if (!st || st.state === 'done' || st.state === 'failed' || st.state === 'canceled' || st.state === 'error') {
        convReloadPending = true;
        if (chatBusy === 0) { convReloadPending = false; loadConversation(null); }
        return;
      }
      setTimeout(function(){ watchJobSaved(jobId); }, 2000);
    })
    .catch(function(){ setTimeout(function(){ watchJobSaved(jobId); }, 3000); });
}
document.getElementById('msg').addEventListener('keypress', function(e) {
  if (e.key === 'Enter' || e.keyCode === 13) send('local');
});
function showStopped() {
  agentStopped = true;
  if (refreshTimer !== null) { clearInterval(refreshTimer); refreshTimer = null; }
  var cam = document.getElementById('cam');
  if (cam) { cam.removeAttribute('src'); }
  var controls = document.querySelectorAll('button, input, select, textarea');
  for (var i = 0; i < controls.length; i++) { controls[i].disabled = true; }
  var banner = document.getElementById('exitBanner');
  if (banner) { banner.style.display = 'block'; }
}
function exitAgent() {
  if (agentStopped) return;
  if (!window.confirm('Stop the agent, llama-server, and any running training?')) return;
  var btn = document.getElementById('exitBtn');
  if (btn) { btn.disabled = true; btn.innerText = 'Exiting...'; }
  fetch('/api/shutdown', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: '{}'})
    .then(function(r){ return r.json(); })
    .then(function(){ showStopped(); })
    .catch(function(){
      // The server closes the connection as it exits; that still means it stopped.
      showStopped();
    });
}

// ---- Saved conversations (persisted on the TX1, shared across devices) ----
var convId = null;
var convVersion = null;
var chatBusy = 0;
var convLoading = false;
var convReloadPending = false;
var drawerOpen = false;
var listSig = '';
function relTime(ts) {
  if (!ts) return '';
  var d = (Date.now() / 1000) - ts;
  if (d < 60) return 'just now';
  if (d < 3600) return Math.floor(d / 60) + ' min ago';
  if (d < 86400) return Math.floor(d / 3600) + ' h ago';
  if (d < 7 * 86400) return Math.floor(d / 86400) + ' d ago';
  var dt = new Date(ts * 1000);
  return dt.toLocaleDateString();
}
function stripCmd(t) {
  return String(t || '').replace(/^[/](openrouter|openai|gemini|base44|grok|claude|api)(?=$|[\s:,-])[\s:,-]*/i, '');
}
function slashProviderOf(t) {
  var m = String(t || '').trim().match(/^[/](openrouter|openai|gemini|base44|grok|claude|api)(?=$|[\s:,-])/i);
  return m ? m[1].toLowerCase() : '';
}
function metaLine(m) {
  var src = m.source || '';
  var parts = [];
  if (m.model && (src.indexOf('grok') === 0 || src.indexOf('claude') === 0)) parts.push(src + ' | ' + m.model);
  else if (src) parts.push(src);
  parts.push('index ' + (m.index || '-'));
  if (m.route_method) parts.push(m.route_method);
  if (m.weights) parts.push(m.weights);
  if (m.overlays && m.overlays.length) parts.push(m.overlays.length + ' overlay' + (m.overlays.length > 1 ? 's' : ''));
  if (m.context_messages != null && m.kind !== 'fix') parts.push('ctx ' + m.context_messages + (m.context_messages === 1 ? ' msg' : ' msgs'));
  return parts.join(' | ');
}
function renderConversation(conv) {
  if (!conv) return;
  var chat = document.getElementById('chat');
  var nearBottom = (chat.scrollHeight - chat.scrollTop - chat.clientHeight) < 60;
  while (chat.firstChild) chat.removeChild(chat.firstChild);
  var msgs = conv.messages || [];
  var lastUser = '';
  if (!msgs.length) {
    var empty = document.createElement('div');
    empty.className = 'small';
    empty.style.padding = '8px';
    empty.innerText = 'No messages yet. Ask something to start this chat.';
    chat.appendChild(empty);
  }
  msgs.forEach(function(m) {
    if (m.role === 'user') {
      lastUser = stripCmd(m.content);
      addMsg('you', m.content || '');
      return;
    }
    var div = addMsg('bot', m.content || '');
    if (m.kind === 'fix') div.className += ' fixmsg';
    var meta = document.createElement('div');
    meta.className = 'meta';
    meta.innerText = metaLine(m);
    div.appendChild(meta);
    if (m.auto_created_index) {
      var badge = document.createElement('span');
      badge.className = 'newidx';
      badge.innerText = 'New index created: ' + (m.auto_created_id || m.index || '');
      div.appendChild(badge);
    }
    if (m.kind === 'fix' && m.fix_note && !m.content) {
      var fn = document.createElement('div');
      fn.className = 'meta';
      fn.innerText = m.fix_note;
      div.appendChild(fn);
    }
    if (m.kind !== 'fix' || m.content) {
      var item = {prompt: lastUser, response: m.content || '', index: m.index || '',
                  message_id: m.id, conversation_id: conv.id};
      attachFeedback(div, item);
      applyRating(div, m.rating, item);
    }
    if (m.fix_note && m.kind !== 'fix') {
      var note = document.createElement('div');
      note.className = 'meta fixnote';
      note.innerText = m.fix_note;
      div.appendChild(note);
    }
  });
  if (nearBottom) chat.scrollTop = chat.scrollHeight;
  convId = conv.id;
  convVersion = conv.version;
  var btn = document.getElementById('chatsBtn');
  if (btn && conv.title) btn.title = 'Current chat: ' + conv.title;
}
function applyRating(div, rating, item) {
  if (!div || !div._fb || !rating) return;
  var btns = div._fb.getElementsByTagName('button');
  var status = div._fb.getElementsByTagName('span')[0];
  if (btns.length >= 2) {
    btns[0].className = 'mini good' + (rating === 'good' ? ' on' : '');
    btns[1].className = 'mini bad' + (rating === 'bad' ? ' on' : '');
  }
  if (status) status.innerText = rating === 'good' ? 'Saved as good' : (rating === 'bad' ? 'Saved as bad' : '');
  if (rating === 'bad') showFixStrip(div, item);
}
function loadConversation(id, force) {
  if (convLoading) { convReloadPending = true; return Promise.resolve(); }
  convLoading = true;
  var url = '/api/conversation' + (id ? ('?id=' + encodeURIComponent(id)) : '');
  return fetch(url).then(function(r){ return r.json(); }).then(function(res) {
    convLoading = false;
    if (res && res.ok && res.conversation) {
      if (chatBusy > 0 && !force) { convReloadPending = true; }
      else renderConversation(res.conversation);
    }
    if (convReloadPending && chatBusy === 0) { convReloadPending = false; loadConversation(null); }
    if (drawerOpen) loadConversationList();
  }).catch(function(){ convLoading = false; });
}
function syncConversation(s) {
  if (!s || s.active_conversation_id == null) return;
  if (convId === null) { loadConversation(null); return; }
  if (s.active_conversation_id !== convId || s.conversation_version !== convVersion) {
    if (chatBusy > 0) { convReloadPending = true; return; }
    loadConversation(null);
  } else if (convReloadPending && chatBusy === 0) {
    convReloadPending = false;
    loadConversation(null);
  }
}
function chatDone() {
  chatBusy = Math.max(0, chatBusy - 1);
  if (chatBusy === 0 && convReloadPending) {
    convReloadPending = false;
    loadConversation(null);
  }
}
function noteConv(res) {
  // Track the version our own action produced so the poll does not redraw needlessly.
  if (res && res.conversation_id && res.conversation_id === convId && res.conversation_version != null) {
    convVersion = res.conversation_version;
  }
}
var keysOpen = false;
var keysState = null;
function toggleKeys(force) {
  keysOpen = (force === undefined) ? !keysOpen : !!force;
  var d = document.getElementById('keysPanel');
  if (d) d.className = 'chatdrawer keydrawer' + (keysOpen ? ' open' : '');
  var b = document.getElementById('apiKeysBtn');
  if (b) b.className = 'mini' + (keysOpen ? ' on' : '');
  if (keysOpen) loadKeys();
}
function loadKeys() {
  return fetch('/api/keys').then(function(r){ return r.json(); }).then(function(res) {
    keysState = res;
    renderKeys(res);
  }).catch(function(e) {
    var list = document.getElementById('keysList');
    if (list) list.innerText = 'Could not load key status: ' + e;
  });
}
function renderKeys(res) {
  var list = document.getElementById('keysList');
  if (!list || !res || !res.providers) return;
  var active = document.activeElement;
  if (active && list.contains(active) && active.tagName === 'INPUT' && active.value) return;
  while (list.firstChild) list.removeChild(list.firstChild);
  ['grok', 'claude', 'openai', 'gemini', 'openrouter', 'base44'].forEach(function(p) {
    var info = res.providers[p] || {};
    var row = document.createElement('div');
    row.className = 'keyrow';
    var name = document.createElement('div');
    name.className = 'keyname';
    name.innerText = providerLabel(p);
    row.appendChild(name);
    var inp = document.createElement('input');
    inp.type = 'password';
    inp.id = 'keyInput_' + p;
    inp.autocomplete = 'off';
    inp.placeholder = info.configured ? 'Paste a new key to replace' : 'Paste ' + providerLabel(p) + ' API key';
    row.appendChild(inp);
    var save = document.createElement('button');
    save.className = 'mini';
    save.innerText = 'Save';
    save.onclick = function(){ saveKey(p, false); };
    row.appendChild(save);
    var clr = document.createElement('button');
    clr.className = 'mini bad';
    clr.innerText = 'Clear';
    clr.disabled = !info.configured || info.source === 'env';
    clr.onclick = function(){ saveKey(p, true); };
    row.appendChild(clr);
    var stat = document.createElement('div');
    stat.className = 'keystat' + (info.configured ? ' set' : '');
    stat.id = 'keyStat_' + p;
    if (info.configured) {
      stat.innerText = 'Saved: ' + (info.masked || '****') + (info.source === 'env' ? ' (from environment)' : '');
    } else {
      stat.innerText = 'Not set';
    }
    row.appendChild(stat);
    if (p === 'base44') {
      var extra = document.createElement('div');
      extra.className = 'keyextra';
      var app = document.createElement('input');
      app.id = 'base44AppId';
      app.placeholder = 'Base44 App ID';
      app.autocomplete = 'off';
      app.value = (info.extra && info.extra.app_id) || '';
      extra.appendChild(app);
      var ep = document.createElement('input');
      ep.id = 'base44Endpoint';
      ep.placeholder = 'Optional endpoint URL';
      ep.autocomplete = 'off';
      ep.value = (info.extra && info.extra.endpoint_url) || '';
      extra.appendChild(ep);
      row.appendChild(extra);
      if (info.configured && !info.ready) stat.innerText += ' - add App ID or endpoint URL';
    }
    list.appendChild(row);
  });
}
function saveKey(p, clear) {
  var inp = document.getElementById('keyInput_' + p);
  var body = {provider: p};
  if (clear) body.clear = true;
  else if (inp && inp.value.trim()) body.key = inp.value.trim();
  if (p === 'base44') {
    var app = document.getElementById('base44AppId');
    var ep = document.getElementById('base44Endpoint');
    if (app) body.app_id = app.value.trim();
    if (ep) body.endpoint_url = ep.value.trim();
  }
  if (!clear && !body.key && p !== 'base44') return;
  return postJSON('/api/keys', body).then(function(res) {
    if (inp) inp.value = '';
    keysState = res;
    var list = document.getElementById('keysList');
    if (list && document.activeElement && list.contains(document.activeElement)) document.activeElement.blur();
    renderKeys(res);
    var stat = document.getElementById('keyStat_' + p);
    if (stat && !res.ok) { stat.className = 'keystat'; stat.innerText = res.error || 'Could not save key'; }
    refresh();
  }).catch(function(e) {
    var stat = document.getElementById('keyStat_' + p);
    if (stat) stat.innerText = 'Could not save key: ' + e;
  });
}
function toggleChats() {
  drawerOpen = !drawerOpen;
  var d = document.getElementById('chatDrawer');
  if (d) d.className = 'chatdrawer' + (drawerOpen ? ' open' : '');
  var b = document.getElementById('chatsBtn');
  if (b) b.className = 'mini' + (drawerOpen ? ' on' : '');
  if (drawerOpen) loadConversationList();
}
function loadConversationList() {
  return fetch('/api/conversations').then(function(r){ return r.json(); }).then(function(res) {
    if (res && res.ok) renderConversationList(res);
  }).catch(function(){});
}
function renderConversationList(res) {
  var list = document.getElementById('chatList');
  if (!list) return;
  var convs = res.conversations || [];
  var sig = JSON.stringify(convs.map(function(c){ return [c.id, c.title, c.version, c.message_count, c.id === res.active_id]; }));
  if (sig === listSig && list.firstChild) {
    // still refresh relative times below
  }
  listSig = sig;
  while (list.firstChild) list.removeChild(list.firstChild);
  var head = document.createElement('div');
  head.className = 'small';
  head.style.padding = '2px 8px 6px 8px';
  head.innerText = convs.length + (convs.length === 1 ? ' saved chat' : ' saved chats') + ' \u00b7 synced across your devices';
  list.appendChild(head);
  convs.forEach(function(c) {
    var row = document.createElement('div');
    row.className = 'convitem' + (c.id === res.active_id ? ' active' : '');
    row.setAttribute('data-id', c.id);
    var main = document.createElement('div');
    main.className = 'convmain';
    var t = document.createElement('div');
    t.className = 'convtitle';
    t.innerText = c.title || 'New chat';
    var sub = document.createElement('div');
    sub.className = 'convsub';
    var n = c.message_count || 0;
    sub.innerText = n + (n === 1 ? ' message' : ' messages') + ' \u00b7 ' + relTime(c.updated_ts) + (c.preview ? (' \u00b7 ' + c.preview) : '');
    main.appendChild(t);
    main.appendChild(sub);
    main.onclick = function(){ selectChat(c.id); };
    row.appendChild(main);
    var rb = document.createElement('button');
    rb.className = 'mini';
    rb.innerText = 'Rename';
    rb.onclick = function(e){ if (e) e.stopPropagation(); renameChat(c.id, c.title); };
    var db = document.createElement('button');
    db.className = 'mini bad';
    db.innerText = 'Delete';
    db.onclick = function(e){ if (e) e.stopPropagation(); deleteChat(c.id, c.title); };
    row.appendChild(rb);
    row.appendChild(db);
    list.appendChild(row);
  });
}
function selectChat(id) {
  postJSON('/api/conversations/select', {id: id}).then(function(res) {
    if (!res.ok) return;
    renderConversation(res.conversation);
    if (res.overlays) renderOverlays(res.overlays);
    if (res.context_messages != null) setContextPill(res.context_messages);
    loadConversationList();
    refresh();
  }).catch(function(){});
}
function newChat() {
  postJSON('/api/conversations/new', {}).then(function(res) {
    if (!res.ok) return;
    renderConversation(res.conversation);
    renderOverlays(res.overlays || []);
    setContextPill(0);
    if (drawerOpen) loadConversationList();
    var inp = document.getElementById('msg');
    if (inp) inp.focus();
    refresh();
  }).catch(function(){});
}
function renameChat(id, current) {
  var t = window.prompt('Rename chat', current || '');
  if (t === null) return;
  t = t.trim();
  if (!t) return;
  postJSON('/api/conversations/rename', {id: id, title: t}).then(function(res) {
    if (res.ok && res.conversation && res.conversation.id === convId) convVersion = res.conversation.version;
    loadConversationList();
  }).catch(function(){});
}
function deleteChat(id, title) {
  if (!window.confirm('Delete chat "' + (title || 'New chat') + '"? This cannot be undone.')) return;
  postJSON('/api/conversations/delete', {id: id}).then(function(res) {
    if (!res.ok) return;
    if (id === convId && res.conversation) {
      renderConversation(res.conversation);
      if (res.overlays) renderOverlays(res.overlays);
    }
    loadConversationList();
    refresh();
  }).catch(function(){});
}

var reviewOpen = false;
var reviewDrafts = {};
var reviewBusy = {};
var reviewClassDrafts = {};
var reviewWebDrafts = {};
function reviewCountBadge(s) {
  var btn = document.getElementById('reviewBtn');
  if (!btn || !s) return;
  var n = s.review_queue_count || 0;
  var txt = n > 0 ? ('Review (' + n + ')') : 'Review';
  if (btn._txt !== txt) { btn.innerText = txt; btn._txt = txt; }
  btn.className = n > 0 ? 'mini warn' : 'mini';
}
function toggleReview(force) {
  var panel = document.getElementById('reviewPanel');
  if (!panel) return;
  reviewOpen = (force === undefined) ? !reviewOpen : !!force;
  panel.className = reviewOpen ? 'chatdrawer reviewdrawer open' : 'chatdrawer reviewdrawer';
  if (reviewOpen) {
    toggleChatsSafe(false);
    loadReviewQueue();
    loadCustomClasses();
  }
}
function toggleChatsSafe(open) {
  var d = document.getElementById('chatDrawer');
  if (d && !open && typeof drawerOpen !== 'undefined' && drawerOpen) { toggleChats(); }
  var k = document.getElementById('keysPanel');
  if (k && k.className.indexOf('open') >= 0) k.className = 'chatdrawer keydrawer';
}
function fmtMB(b) { return ((b || 0) / (1024 * 1024)).toFixed(1) + ' MB'; }
function reviewSourceLabel(src) {
  if (src === 'chat') return 'Chat';
  if (src === 'idle_camera') return 'Idle camera';
  return src || 'Camera';
}
function loadReviewQueue() {
  fetch('/api/review-queue').then(function(r){ return r.json(); }).then(renderReviewQueue).catch(function(e){
    var n = document.getElementById('reviewNote'); if (n) n.innerText = 'Could not load review queue: ' + e;
  });
}
function renderReviewQueue(res) {
  var list = document.getElementById('reviewList');
  var stats = document.getElementById('reviewStats');
  if (!list || !res) return;
  var items = res.items || [];
  if (stats) stats.innerText = (res.count || 0) + ' / ' + (res.max_items || 20) + ' \u00b7 ' + fmtMB(res.total_bytes) + ' of ' + fmtMB(res.max_bytes);
  var ids = {};
  items.forEach(function(it){ ids[it.id] = true; });
  // Keep cards whose textarea is being edited; rebuild otherwise.
  var existing = {};
  var cards = list.querySelectorAll('.rqcard');
  for (var i = 0; i < cards.length; i++) existing[cards[i].getAttribute('data-id')] = cards[i];
  var sig = items.map(function(it){ return it.id; }).join(',');
  if (list._sig === sig) return;
  list._sig = sig;
  var keep = {};
  for (var k in existing) {
    if (ids[k]) {
      var ta = existing[k].querySelector('textarea');
      if (ta) reviewDrafts[k] = ta.value;
      var ci = existing[k].querySelector('.rqclassname');
      if (ci) reviewClassDrafts[k] = ci.value;
    }
  }
  while (list.firstChild) list.removeChild(list.firstChild);
  if (!items.length) {
    var e = document.createElement('div');
    e.className = 'small rqempty';
    e.innerText = "No uncertain crops waiting. When the local model isn't sure about something after zooming in, it saves a crop here.";
    list.appendChild(e);
    return;
  }
  items.forEach(function(it){ list.appendChild(reviewCard(it)); });
}
function reviewCard(it) {
  var card = document.createElement('div');
  card.className = 'rqcard';
  card.setAttribute('data-id', it.id);
  var img = document.createElement('img');
  img.src = '/api/review-queue/' + encodeURIComponent(it.id) + '/image';
  img.alt = 'queued crop';
  card.appendChild(img);
  var body = document.createElement('div');
  body.className = 'rqbody';
  var meta = document.createElement('div');
  meta.className = 'small';
  var bits = [reviewSourceLabel(it.source)];
  if (it.time) bits.push(String(it.time).replace('T', ' '));
  if (it.local_guess) bits.push('local guess: ' + it.local_guess);
  meta.innerText = bits.join(' \u00b7 ');
  body.appendChild(meta);
  var ta = document.createElement('textarea');
  ta.placeholder = 'Describe this object...';
  ta.value = reviewDrafts[it.id] || '';
  ta.oninput = function(){ reviewDrafts[it.id] = ta.value; };
  body.appendChild(ta);
  var crow = document.createElement('div');
  crow.className = 'rqclass';
  var cin = document.createElement('input');
  cin.type = 'text';
  cin.className = 'rqclassname';
  cin.maxLength = 60;
  cin.placeholder = 'Class name (optional), e.g. stepper motor';
  cin.value = reviewClassDrafts[it.id] || '';
  cin.oninput = function(){ reviewClassDrafts[it.id] = cin.value; };
  crow.appendChild(cin);
  var wlab = document.createElement('label');
  var wcb = document.createElement('input');
  wcb.type = 'checkbox';
  wcb.className = 'rqweb';
  wcb.checked = !!reviewWebDrafts[it.id];
  wcb.onchange = function(){ reviewWebDrafts[it.id] = wcb.checked; };
  wlab.appendChild(wcb);
  wlab.appendChild(document.createTextNode('Also enrich with web photos'));
  crow.appendChild(wlab);
  body.appendChild(crow);
  var row = document.createElement('div');
  row.className = 'rqactions';
  var auto = document.createElement('button');
  auto.className = 'grok rqauto';
  auto.innerText = 'Auto-fill with ' + providerLabel(apiSel.provider);
  auto.onclick = function(){ autofillReview(it.id, card); };
  var save = document.createElement('button');
  save.className = 'rqsave';
  save.innerText = 'Save & Train';
  save.onclick = function(){ labelReview(it.id, card); };
  var ill = document.createElement('button');
  ill.className = 'rqill';
  ill.innerText = 'Mark illegible';
  ill.onclick = function(){ illegibleReview(it.id, card); };
  var del = document.createElement('button');
  del.className = 'rqdelete';
  del.innerText = 'Delete';
  del.onclick = function(){ deleteReview(it.id); };
  row.appendChild(auto); row.appendChild(save); row.appendChild(ill); row.appendChild(del);
  body.appendChild(row);
  var msg = document.createElement('div');
  msg.className = 'rqmsg';
  body.appendChild(msg);
  card.appendChild(body);
  return card;
}
function reviewMsg(card, text, err) {
  var m = card ? card.querySelector('.rqmsg') : null;
  if (m) { m.innerText = text || ''; m.className = err ? 'rqmsg err' : 'rqmsg'; }
}
function reviewNote(text) { var n = document.getElementById('reviewNote'); if (n) n.innerText = text || ''; }
function afterReviewChange() {
  var list = document.getElementById('reviewList');
  if (list) list._sig = null;
  loadReviewQueue();
  refresh();
}
var customClassesOpen = true;
function toggleCustomClasses() {
  customClassesOpen = !customClassesOpen;
  var b = document.getElementById('customClassesBody');
  var t = document.getElementById('customClassesToggle');
  if (b) b.style.display = customClassesOpen ? '' : 'none';
  if (t) t.innerText = customClassesOpen ? 'Hide' : 'Show';
}
function loadCustomClasses() {
  fetch('/api/custom-classes').then(function(r){ return r.json(); }).then(renderCustomClasses).catch(function(){});
}
function renderCustomClasses(res) {
  var list = document.getElementById('customClassesList');
  var title = document.getElementById('customClassesTitle');
  if (!list || !res) return;
  var classes = res.classes || [];
  if (title) title.innerText = 'Custom detector classes (' + classes.length + ')';
  while (list.firstChild) list.removeChild(list.firstChild);
  if (!classes.length) {
    var e = document.createElement('div');
    e.className = 'small ccempty';
    e.innerText = 'No custom classes yet.';
    list.appendChild(e);
    return;
  }
  classes.forEach(function(c){
    var row = document.createElement('div');
    row.className = 'ccrow';
    row.setAttribute('data-label', c.label);
    var lab = document.createElement('span');
    lab.className = 'cclabel';
    lab.appendChild(document.createTextNode(c.label + ' '));
    var cnt = document.createElement('span');
    cnt.className = 'cccounts';
    cnt.innerText = '\u00b7 ' + (c.camera_count || 0) + ' cam / ' + (c.web_count || 0) + ' web';
    lab.appendChild(cnt);
    row.appendChild(lab);
    var web = document.createElement('button');
    web.className = 'ccweb';
    web.innerText = '+ Web photos';
    web.onclick = function(){ enrichCustomClass(c.label, row, web); };
    var del = document.createElement('button');
    del.className = 'ccdel';
    del.innerText = 'Delete';
    del.onclick = function(){ deleteCustomClass(c.label); };
    row.appendChild(web); row.appendChild(del);
    var msg = document.createElement('span');
    msg.className = 'ccmsg';
    row.appendChild(msg);
    list.appendChild(row);
  });
}
function enrichCustomClass(label, row, btn) {
  var msg = row.querySelector('.ccmsg');
  btn.disabled = true;
  var old = btn.innerText;
  btn.innerText = 'Fetching...';
  if (msg) { msg.innerText = ''; msg.className = 'ccmsg'; }
  postJSON('/api/custom-classes/' + encodeURIComponent(label) + '/enrich', {}).then(function(res){
    if (res && res.ok) {
      loadCustomClasses();
      var n = document.getElementById('customClassesNote');
      if (n) n.innerText = 'Added ' + (res.added || 0) + ' web photo(s) to \u201c' + label + '\u201d (' + (res.total_prototypes || 0) + ' prototypes).';
    } else if (msg) {
      msg.innerText = 'Web photos failed: ' + ((res && res.error) || 'unknown error');
      msg.className = 'ccmsg err';
    }
  }).catch(function(e){ if (msg) { msg.innerText = 'Web photos failed: ' + e; msg.className = 'ccmsg err'; } })
    .then(function(){ btn.disabled = false; btn.innerText = old; });
}
function deleteCustomClass(label) {
  fetch('/api/custom-classes/' + encodeURIComponent(label), {method: 'DELETE'}).then(function(r){ return r.json(); }).then(function(res){
    var n = document.getElementById('customClassesNote');
    if (n) n.innerText = (res && res.ok) ? ('Deleted custom class \u201c' + label + '\u201d.') : ('Could not delete: ' + ((res && res.error) || 'unknown error'));
    loadCustomClasses();
  }).catch(function(){});
}
function autofillReview(id, card) {
  var btn = card.querySelector('.rqauto');
  var ta = card.querySelector('textarea');
  if (btn) { btn.disabled = true; btn.innerText = 'Auto-filling with ' + providerLabel(apiSel.provider) + '...'; }
  reviewMsg(card, '');
  fetch('/api/review-queue/' + encodeURIComponent(id) + '/autofill', {method: 'POST', headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({provider: apiSel.provider, model: apiSel.model})})
    .then(function(r){ return r.json(); })
    .then(function(res){
      if (res && res.ok) {
        ta.value = res.description || '';
        reviewDrafts[id] = ta.value;
        reviewMsg(card, 'Auto-filled by ' + providerLabel(res.provider) + '. Edit it, then Save & Train.');
      } else {
        reviewMsg(card, 'Auto-fill failed: ' + ((res && res.error) || 'unknown error'), true);
      }
    })
    .catch(function(e){ reviewMsg(card, 'Auto-fill failed: ' + e, true); })
    .then(function(){ if (btn) { btn.disabled = false; btn.innerText = 'Auto-fill with ' + providerLabel(apiSel.provider); } });
}
function labelReview(id, card) {
  var ta = card.querySelector('textarea');
  var desc = (ta.value || '').trim();
  if (!desc) { reviewMsg(card, 'Type a description first (or Auto-fill and edit it).', true); return; }
  reviewMsg(card, 'Saving and queueing training...');
  var cin = card.querySelector('.rqclassname');
  var wcb = card.querySelector('.rqweb');
  var payload = {description: desc, add_custom_class: true};
  if (cin && (cin.value || '').trim()) payload.class_name = cin.value.trim();
  payload.enrich_web = !!(wcb && wcb.checked);
  postJSON('/api/review-queue/' + encodeURIComponent(id) + '/label', payload).then(function(res){
    if (res && res.ok) {
      delete reviewDrafts[id];
      delete reviewClassDrafts[id];
      delete reviewWebDrafts[id];
      var note = 'Saved your description to index ' + res.index + ' and queued training.';
      var cc = res.custom_class;
      if (cc && cc.ok && cc.label) {
        note = 'Saved, queued training, and added custom class \u201c' + cc.label + '\u201d' + (cc.duplicate ? ' (crop already learned)' : '') + '.';
        if (cc.web_enrichment === 'started') note += ' Fetching web photos in the background.';
      } else if (cc && cc.error) {
        note += ' Custom class not added: ' + cc.error + '.';
      }
      reviewNote(note);
      afterReviewChange();
      loadCustomClasses();
    } else reviewMsg(card, 'Could not save: ' + ((res && res.error) || 'unknown error'), true);
  }).catch(function(e){ reviewMsg(card, 'Could not save: ' + e, true); });
}
function illegibleReview(id, card) {
  reviewMsg(card, 'Marking illegible...');
  postJSON('/api/review-queue/' + encodeURIComponent(id) + '/illegible', {}).then(function(res){
    if (res && res.ok) {
      delete reviewDrafts[id];
      reviewNote('Marked illegible. The model will learn this crop is unreadable.');
      afterReviewChange();
    } else reviewMsg(card, 'Could not mark illegible: ' + ((res && res.error) || 'unknown error'), true);
  }).catch(function(e){ reviewMsg(card, 'Could not mark illegible: ' + e, true); });
}
function deleteReview(id) {
  fetch('/api/review-queue/' + encodeURIComponent(id), {method: 'DELETE'}).then(function(r){ return r.json(); }).then(function(res){
    if (res && res.ok) { delete reviewDrafts[id]; reviewNote('Deleted.'); }
    afterReviewChange();
  }).catch(function(){});
}
var reviewClearArmed = false;
function clearReviewQueue() {
  var btn = document.getElementById('reviewClearBtn');
  if (!reviewClearArmed) {
    reviewClearArmed = true;
    if (btn) btn.innerText = 'Confirm clear all';
    reviewNote('Click "Confirm clear all" to delete every queued crop.');
    setTimeout(function(){ reviewClearArmed = false; if (btn) btn.innerText = 'Clear all'; }, 5000);
    return;
  }
  reviewClearArmed = false;
  if (btn) btn.innerText = 'Clear all';
  fetch('/api/review-queue', {method: 'DELETE'}).then(function(r){ return r.json(); }).then(function(res){
    reviewDrafts = {};
    reviewNote('Cleared ' + ((res && res.deleted_count) || 0) + ' queued crop(s).');
    afterReviewChange();
  }).catch(function(){});
}
var TRAIN_PANE_KEY = 'tx1TrainMonitor';
function trainPaneIsPhone() {
  return !!(window.matchMedia && window.matchMedia('(max-width: 719px)').matches);
}
function storedTrainPane() {
  try {
    var v = localStorage.getItem(TRAIN_PANE_KEY);
    if (v === 'open' || v === 'closed') return v;
  } catch (e) {}
  return null;
}
function applyTrainPane(open) {
  var mon = document.getElementById('trainMonitor');
  if (!mon) return;
  var collapsed = (' ' + mon.className + ' ').indexOf(' tm-collapsed ') >= 0;
  if (open && collapsed) mon.className = (' ' + mon.className + ' ').replace(' tm-collapsed ', ' ').replace(/^\s+|\s+$/g, '');
  if (!open && !collapsed) mon.className += ' tm-collapsed';
  updateTrainPaneLabel();
}
var TRAIN_PANE_STATUS = null;
function trainPaneProgress() {
  var t = TRAIN_PANE_STATUS;
  if (!t) return '';
  var act = t.active || null;
  if (act) {
    if (act.steps) return ' (' + (act.step || 0) + '/' + act.steps + ')';
    return ' (running)';
  }
  if ((t.queued || []).length) return ' (queued)';
  return '';
}
// Labels describe visibility only (Show training / Hide training). This never starts, stops,
// pauses, or disables training or idle learning; it only changes whether the card is displayed.
function updateTrainPaneLabel() {
  var open = trainPaneOpen();
  var prog = trainPaneProgress();
  var btn = document.getElementById('tmToggleBtn');
  if (btn) {
    btn.innerText = 'Hide training';
    btn.setAttribute('aria-expanded', 'true');
  }
  var bar = document.getElementById('trainPaneBtn');
  if (bar) {
    bar.innerText = open ? 'Hide training' : ('Show training' + prog);
    bar.setAttribute('aria-pressed', open ? 'true' : 'false');
    bar.title = (open ? 'Hide' : 'Show') + ' the Training Monitor (does not stop training)';
    var cls = (' ' + bar.className + ' ').replace(' on ', ' ').replace(' running ', ' ');
    if (open) cls += 'on ';
    if (prog) cls += 'running ';
    bar.className = cls.replace(/^\s+|\s+$/g, '');
  }
  var tab = document.getElementById('tabTraining');
  if (tab) {
    tab.innerText = 'Training' + prog;
    var tcls = (' ' + tab.className + ' ').replace(' running ', ' ');
    if (prog) tcls += 'running ';
    tab.className = tcls.replace(/^\s+|\s+$/g, '');
  }
}
function trainPaneOpen() {
  var mon = document.getElementById('trainMonitor');
  return !mon || (' ' + mon.className + ' ').indexOf(' tm-collapsed ') < 0;
}
function toggleTrainMonitor() {
  var open = !trainPaneOpen();
  applyTrainPane(open);
  try { localStorage.setItem(TRAIN_PANE_KEY, open ? 'open' : 'closed'); } catch (e) {}
}
function initTrainPane() {
  var stored = storedTrainPane();
  // No saved choice yet: open on desktop, collapsed on phones so the video and chat fill the screen.
  applyTrainPane(stored === null ? !trainPaneIsPhone() : stored === 'open');
}
initTrainPane();
window.addEventListener('resize', function() {
  if (storedTrainPane() === null) applyTrainPane(!trainPaneIsPhone());
});

// Phone tabs (Chat | Training | Controls). Switching tabs only changes what is displayed;
// it never starts, stops, pauses, or disables training or idle learning.
var PHONE_TAB_KEY = 'tx1PhoneTab';
var phoneTabCurrent = 'chat';
function storedPhoneTab() {
  try {
    var v = localStorage.getItem(PHONE_TAB_KEY);
    if (v === 'chat' || v === 'training' || v === 'controls') return v;
  } catch (e) {}
  return 'chat';
}
function setPhoneTab(tab, save) {
  if (tab !== 'training' && tab !== 'controls') tab = 'chat';
  phoneTabCurrent = tab;
  var b = document.body;
  var cls = (' ' + b.className + ' ').replace(' phone-tab-chat ', ' ').replace(' phone-tab-training ', ' ').replace(' phone-tab-controls ', ' ');
  b.className = (cls + 'phone-tab-' + tab + ' ').replace(/^\s+|\s+$/g, '');
  var ids = {chat: 'tabChat', training: 'tabTraining', controls: 'tabControls'};
  for (var k in ids) {
    if (!ids.hasOwnProperty(k)) continue;
    var el = document.getElementById(ids[k]);
    if (!el) continue;
    var on = k === tab;
    var c = (' ' + el.className + ' ').replace(' active ', ' ');
    if (on) c += 'active ';
    el.className = c.replace(/^\s+|\s+$/g, '');
    el.setAttribute('aria-selected', on ? 'true' : 'false');
  }
  if (save !== false) {
    try { localStorage.setItem(PHONE_TAB_KEY, tab); } catch (e) {}
  }
  if (tab === 'chat') {
    var chat = document.getElementById('chat');
    if (chat) chat.scrollTop = chat.scrollHeight;
  }
}
// Opening Chats, API keys, or Review always lands on the Controls tab on phones,
// where those drawers are shown.
function phoneShowControlsForDrawer() {
  if (trainPaneIsPhone() && phoneTabCurrent !== 'controls') setPhoneTab('controls');
}
(function() {
  var names = ['toggleChats', 'toggleKeys', 'toggleReview'];
  for (var i = 0; i < names.length; i++) {
    (function(name) {
      var orig = window[name];
      if (typeof orig !== 'function') return;
      window[name] = function(force) {
        var wasOpen = false;
        if (name === 'toggleChats') wasOpen = !!drawerOpen;
        if (name === 'toggleKeys') wasOpen = !!keysOpen;
        if (name === 'toggleReview') wasOpen = !!reviewOpen;
        var opening = (force === undefined) ? !wasOpen : !!force;
        if (opening) phoneShowControlsForDrawer();
        return orig.apply(this, arguments);
      };
    })(names[i]);
  }
})();
setPhoneTab(storedPhoneTab(), false);
loadConversation(null);
refresh();
refreshTimer = setInterval(refresh, 1500);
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


def set_overlays(items):
    norm = []
    if isinstance(items, list):
        for it in items:
            n = agent_router._normalize_overlay_item(it)
            if n is not None:
                norm.append(n)
    with OVERLAY_LOCK:
        OVERLAYS[:] = norm
        return list(OVERLAYS)


def get_overlays():
    with OVERLAY_LOCK:
        return list(OVERLAYS)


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
        if path == "/api/train/status":
            job = None
            if "?" in self.path:
                from urllib.parse import parse_qs
                q = parse_qs(self.path.split("?", 1)[1])
                job = (q.get("job") or [None])[0]
            self._json(lora_trainer.job_status(job))
            return
        if path == "/api/status":
            self._json(status())
            return
        if path == "/api/scene_graph":
            snap = SCENE_GRAPH.snapshot()
            try:
                snap["daemon"] = trt_detector.daemon_status()
            except Exception:
                snap["daemon"] = {"running": False, "mode": "unavailable"}
            snap["summary"] = SCENE_GRAPH.prompt_summary()
            self._json(snap)
            return
        if path == "/api/review-queue":
            self._json(review_queue.list_items())
            return
        if path == "/api/custom-classes":
            classes = custom_classes.list_classes()
            self._json({"ok": True, "classes": classes, "count": len(classes),
                        "max_classes": custom_classes.max_classes(),
                        "threshold": custom_classes.default_threshold()})
            return
        if path.startswith("/api/review-queue/") and path.endswith("/image"):
            item_id = path[len("/api/review-queue/"):-len("/image")].strip("/")
            img = review_queue.get_image_bytes(item_id)
            if not img:
                self._json({"ok": False, "error": "review item not found"}, 404)
                return
            self._send(200, img, "image/jpeg")
            return
        if path == "/api/keys":
            self._json(agent_router.keys_status())
            return
        if path == "/api/indices":
            self._json({"indices": index_summaries()})
            return
        if path == "/api/conversations":
            self._json({
                "ok": True,
                "active_id": conversation_store.active_id(),
                "conversations": conversation_store.list_conversations(),
            })
            return
        if path == "/api/conversation" or path.startswith("/api/conversations/"):
            cid = None
            if path.startswith("/api/conversations/"):
                cid = path[len("/api/conversations/"):].strip("/") or None
            elif "?" in self.path:
                from urllib.parse import parse_qs, unquote
                q = parse_qs(self.path.split("?", 1)[1])
                cid = (q.get("id") or [None])[0]
                if cid:
                    cid = unquote(cid)
            if cid in ("new", "select", "rename", "delete"):
                self._json({"ok": False, "error": "use POST"}, 405)
                return
            conv = conversation_store.resolve(cid)
            if conv is None:
                self._json({"ok": False, "error": "conversation not found"}, 404)
                return
            self._json({"ok": True, "active_id": conversation_store.active_id(), "conversation": conv})
            return
        self._json({"error": "not found"}, 404)

    def do_POST(self):
        path = self.path.split("?", 1)[0]
        data = _json_body(self)
        if path == "/api/chat":
            self._chat(data)
            return
        if path == "/api/overlay":
            self._overlay(data)
            return
        if path == "/api/detect":
            self._detect()
            return
        if path == "/api/feedback":
            self._feedback(data)
            return
        if path == "/api/fix":
            self._fix(data)
            return
        if path == "/api/index":
            self._index(data)
            return
        if path == "/api/models":
            self._models(data)
            return
        if path == "/api/keys":
            self._keys(data)
            return
        if path == "/api/context/clear" or path == "/api/history/clear":
            self._context_clear()
            return
        if path == "/api/conversations/new":
            self._conv_new(data)
            return
        if path == "/api/conversations/select":
            self._conv_select(data)
            return
        if path == "/api/conversations/rename":
            self._conv_rename(data)
            return
        if path == "/api/conversations/delete":
            self._conv_delete(data)
            return
        if path == "/api/learn":
            self._learn(data)
            return
        if path == "/api/learn/idle":
            self._learn_idle(data)
            return
        if path == "/api/shutdown":
            self._shutdown()
            return
        if path.startswith("/api/review-queue/"):
            self._review_post(path, data)
            return
        if path.startswith("/api/custom-classes/") and path.endswith("/enrich"):
            from urllib.parse import unquote
            label = unquote(path[len("/api/custom-classes/"):-len("/enrich")]).strip("/")
            self._json(*custom_class_enrich(label, data))
            return
        if path == "/api/train/cancel":
            clear_all = bool(data.get("all")) or bool(data.get("clear_queue"))
            self._json(lora_trainer.cancel_active_training(
                reason="Training canceled from the UI",
                cancel_queued=clear_all,
            ))
            return
        self._json({"error": "not found"}, 404)

    def do_DELETE(self):
        path = self.path.split("?", 1)[0]
        if path == "/api/review-queue":
            n = review_queue.clear_all()
            self._json({"ok": True, "deleted_count": n, "count": 0})
            return
        if path.startswith("/api/custom-classes/"):
            from urllib.parse import unquote
            label = unquote(path[len("/api/custom-classes/"):]).strip("/")
            if not label or "/" in label or not custom_classes.delete_class(label):
                self._json({"ok": False, "deleted": False, "error": "custom class not found",
                            "count": len(custom_classes.list_classes())}, 404)
                return
            self._json({"ok": True, "deleted": label, "count": len(custom_classes.list_classes())})
            return
        if path.startswith("/api/review-queue/"):
            item_id = path[len("/api/review-queue/"):].strip("/")
            if not item_id or "/" in item_id or not review_queue.delete_item(item_id):
                self._json({"ok": False, "error": "review item not found", "deleted": False,
                            "count": review_queue.count()}, 404)
                return
            self._json({"ok": True, "deleted": item_id, "count": review_queue.count()})
            return
        self._json({"error": "not found"}, 404)

    def _review_post(self, path, data):
        rest = path[len("/api/review-queue/"):].strip("/")
        parts = rest.split("/")
        if len(parts) != 2 or parts[1] not in ("autofill", "label", "illegible"):
            self._json({"ok": False, "error": "not found"}, 404)
            return
        item_id, action = parts
        item = review_queue.get_item(item_id, include_fingerprint=True)
        if item is None:
            self._json({"ok": False, "error": "review item not found"}, 404)
            return
        if action == "autofill":
            self._json(*review_autofill(item_id, data))
            return
        if action == "label":
            desc = data.get("description")
            if not isinstance(desc, str) or not desc.strip():
                self._json({"ok": False, "error": "description is required"}, 400)
                return
            img = review_queue.get_image_bytes(item_id)
            res, code = review_train(item, desc.strip(), illegible=False, index_id=data.get("index"))
            if res.get("ok"):
                res["custom_class"] = register_review_custom_class(img, desc.strip(), data)
            self._json(res, code)
            return
        note = data.get("note")
        self._json(*review_train(item, note.strip() if isinstance(note, str) else "",
                                 illegible=True, index_id=data.get("index")))

    def _shutdown(self):
        """Exit button: stop training, llama-server and the camera, then exit the agent."""
        try:
            stopped = lora_trainer.cancel_all_processes(stop_llama=True)
        except Exception as e:
            stopped = {"error": str(e)}
        cam = stop_camera()
        if isinstance(stopped, dict):
            stopped["camera_released"] = bool(cam)
        SHUTTING_DOWN.set()
        stopped_idle = stop_idle_watcher()
        if isinstance(stopped, dict):
            stopped["idle_watcher_stopped"] = bool(stopped_idle)
        self._json({
            "ok": True,
            "stopped": stopped,
            "message": "Agent, llama-server, and background training stopped.",
        })
        try:
            self.wfile.flush()
        except Exception:
            pass
        schedule_exit(SERVER)

    def _stream(self):
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        try:
            while not SHUTTING_DOWN.is_set():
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
        note_activity()
        CHAT_INFLIGHT[0] += 1
        try:
            return self._chat_inner(data)
        finally:
            CHAT_INFLIGHT[0] = max(0, CHAT_INFLIGHT[0] - 1)
            note_activity()

    def _chat_inner(self, data):
        text = str(data.get("message") or data.get("text") or "")
        ask = bool(data.get("ask_grok"))
        ask_claude = bool(data.get("ask_claude"))
        ask_api = bool(data.get("ask_api"))
        req_provider = data.get("provider") or None
        if isinstance(req_provider, str):
            req_provider = req_provider.strip().lower() or None
        else:
            req_provider = None
        override = data.get("index") or None
        dets = VISION.get_latest_detections() if VISION else None
        img = VISION.get_latest_raw_jpeg(max_width=512, quality=80) if VISION else None
        sg_summary = SCENE_GRAPH.prompt_summary()
        if sg_summary:
            dets = dict(dets) if isinstance(dets, dict) else {"detections": list(dets or [])}
            dets["scene_graph"] = sg_summary
        req_cid = data.get("conversation_id") or None
        conv = conversation_store.resolve(req_cid)
        if conv is None:
            self._json({"reply": "", "error": "conversation not found", "conversation_id": req_cid}, 404)
            return
        conv_id = conv["id"]
        is_active = conv_id == conversation_store.active_id()
        if is_active:
            with HISTORY_LOCK:
                hist = list(HISTORY)
        else:
            hist = conversation_store.history_for_model(conv_id, max_turns=HISTORY_MAX)
        explicit_cloud = agent_router.explicit_external_provider(
            text, ask, ask_claude, ask_api, req_provider) is not None
        if explicit_cloud:
            result = agent_router.handle_chat(
                text,
                ask_grok_flag=ask,
                ask_claude_flag=ask_claude,
                index_override=override,
                detections=dets,
                history=hist,
                image_jpeg=img,
                grok_model=data.get("grok_model") or None,
                claude_model=data.get("claude_model") or None,
                model=data.get("model") or None,
                ask_api_flag=ask_api,
                provider=req_provider,
            )
        else:
            result = local_agent.handle_local_chat(
                text,
                index_override=override,
                detections=dets,
                history=hist,
                image_jpeg=img,
            )
        if result.get("clear_overlay"):
            set_overlays([])
        elif result.get("overlays"):
            set_overlays(result["overlays"])
        if result.get("reply"):
            if is_active:
                _remember_turn(text, result)
            try:
                saved, umsg, bmsg = conversation_store.append_turn(conv_id, text, result)
                if saved is not None:
                    result["conversation_id"] = saved["id"]
                    result["conversation_version"] = saved["version"]
                    result["user_message_id"] = umsg["id"]
                    result["assistant_message_id"] = bmsg["id"]
                    result["conversation_title"] = saved.get("title")
            except Exception as e:
                result["conversation_save_error"] = str(e)
        if "conversation_id" not in result:
            cur = conversation_store.get(conv_id) or {}
            result["conversation_id"] = conv_id
            result["conversation_version"] = cur.get("version")
        if result.get("train_job_id"):
            _watch_job_for_conversation(result.get("train_job_id"), conv_id, "learn", None, text)
        _note_context(result)
        self._json(result)

    def _context_clear(self):
        with HISTORY_LOCK:
            del HISTORY[:]
            LAST_CONTEXT["context_messages"] = 0
            LAST_CONTEXT["history_messages_used"] = 0
        out = {"ok": True, "context_messages": 0, "history_total": 0}
        try:
            conv = conversation_store.clear_messages()
            if conv is not None:
                out["conversation_id"] = conv["id"]
                out["conversation_version"] = conv["version"]
        except Exception as e:
            out["conversation_save_error"] = str(e)
        self._json(out)

    def _conv_new(self, data):
        title = data.get("title")
        conv = conversation_store.create(title if isinstance(title, str) else None)
        _load_history_from_store(conv)
        with HISTORY_LOCK:
            LAST_CONTEXT["context_messages"] = 0
            LAST_CONTEXT["history_messages_used"] = 0
        ov = set_overlays([])
        self._json({"ok": True, "conversation": conv, "active_id": conv["id"], "overlays": ov,
                    "context_messages": 0})

    def _conv_select(self, data):
        cid = data.get("id") or data.get("conversation_id")
        conv = conversation_store.select(cid)
        if conv is None:
            self._json({"ok": False, "error": "conversation not found"}, 404)
            return
        _load_history_from_store(conv)
        ov = _restore_overlays_for(conv)
        self._json({"ok": True, "conversation": conv, "active_id": conv["id"], "overlays": ov,
                    "context_messages": len(_history_snapshot())})

    def _conv_rename(self, data):
        title = data.get("title")
        if not isinstance(title, str) or not title.strip():
            self._json({"ok": False, "error": "title required"}, 400)
            return
        conv = conversation_store.rename(data.get("id") or data.get("conversation_id"), title)
        if conv is None:
            self._json({"ok": False, "error": "conversation not found"}, 404)
            return
        self._json({"ok": True, "conversation": conv, "active_id": conversation_store.active_id()})

    def _conv_delete(self, data):
        cid = data.get("id") or data.get("conversation_id")
        before = conversation_store.active_id()
        deleted, active = conversation_store.delete(cid)
        if not deleted:
            self._json({"ok": False, "error": "conversation not found"}, 404)
            return
        ov = get_overlays()
        if active["id"] != before or str(cid) == before:
            _load_history_from_store(active)
            ov = _restore_overlays_for(active)
        self._json({"ok": True, "deleted": str(cid), "conversation": active, "active_id": active["id"],
                    "overlays": ov, "conversations": conversation_store.list_conversations()})


    def _detect(self):
        note_activity()
        st = trt_detector.status()
        if not st.get("available"):
            missing = "tx1-detect binary" if not st.get("binary") else "yolov5n.engine"
            self._json({"ok": False, "available": False, "detections": [], "overlays": get_overlays(),
                        "error": "TensorRT detector not built yet (%s missing). Run: bash jetson-native/setup_detector.sh" % missing})
            return
        jpg = _grab_camera_jpeg()
        if not jpg:
            self._json({"ok": False, "available": True, "detections": [], "overlays": get_overlays(),
                        "error": "No camera frame available."})
            return
        res = trt_detector.detect_jpeg(jpg)
        if not res.get("ok"):
            self._json({"ok": False, "available": True, "detections": [], "overlays": get_overlays(),
                        "error": res.get("error") or "detection failed"})
            return
        dets = res.get("detections") or []
        try:
            SCENE_GRAPH.update(dets, frame_jpeg=jpg)
        except Exception:
            pass
        overlays = trt_detector.detections_to_overlays(dets)
        set_overlays(overlays)
        self._json({"ok": True, "available": True, "detections": dets, "overlays": overlays,
                    "elapsed_ms": res.get("elapsed_ms")})

    def _overlay(self, data):
        if data.get("clear"):
            ov = set_overlays([])
            self._json({"ok": True, "overlays": ov})
            return
        if "overlays" in data and isinstance(data.get("overlays"), list):
            ov = set_overlays(data["overlays"])
            self._json({"ok": True, "overlays": ov})
            return
        self._json({"ok": True, "overlays": get_overlays()})

    def _feedback(self, data):
        kind = data.get("type") or "good"
        if kind not in ("good", "bad", "correction"):
            self._json({"saved": False, "error": "type must be good or bad"}, 400)
            return
        index_id = data.get("index") or (weight_index.get_active() or {}).get("id") or "general"
        entry = weight_index.get_index(index_id)
        index_id = entry["id"] if entry else "general"
        rec = {
            "type": kind,
            "prompt": str(data.get("prompt") or ""),
            "response": str(data.get("response") or ""),
        }
        if kind in ("good", "bad"):
            rec["rating"] = kind
        if kind == "bad":
            rec["bad_reply"] = rec["response"]
        if kind == "correction":
            rec["correction"] = str(data.get("correction") or "")
            if not rec["correction"].strip():
                self._json({"saved": False, "error": "empty correction"}, 400)
                return
        path = weight_index.record_example(index_id, rec)
        out = {"saved": True, "index": index_id, "path": path}
        if kind == "good":
            try:
                job = lora_trainer.maybe_auto_train(index_id)
                if job:
                    out["train_job"] = job["job_id"]
            except Exception:
                pass
        if kind in ("good", "bad"):
            try:
                conv, msg = conversation_store.find_assistant_message(
                    data.get("conversation_id") or None,
                    data.get("message_id") or None,
                    rec["response"], rec["prompt"])
                if msg is not None and msg.get("role") == "assistant":
                    conv, msg = conversation_store.rate_message(conv["id"], msg["id"], kind, path)
                    out["conversation_id"] = conv["id"]
                    out["conversation_version"] = conv["version"]
                    out["message_id"] = msg["id"]
            except Exception as e:
                out["conversation_save_error"] = str(e)
        self._json(out)

    def _fix(self, data):
        note_activity()
        """Explicit Grok/Claude fix. Only reached when a fix button is clicked."""
        mode = str(data.get("mode") or "").strip().lower()
        action = str(data.get("action") or "").strip().lower()
        if not mode and action in ("fix_model", "fix_output"):
            mode = action.split("_", 1)[1]
        provider = str(data.get("provider") or "").strip().lower()
        if mode not in ("output", "model"):
            self._json({"ok": False, "error": "mode must be output or model"}, 400)
            return
        if not provider:
            provider = agent_router.get_active_selection()[0]
        provider = agent_router.normalize_provider(provider) or provider
        if provider not in agent_router.PROVIDERS:
            self._json({"ok": False, "error": "provider must be one of: %s"
                        % ", ".join(agent_router.PROVIDER_ORDER)}, 400)
            return
        prompt = str(data.get("prompt") or "")
        bad_reply = str(data.get("response") or data.get("bad_reply") or "")
        index_id = data.get("index") or None
        dets = VISION.get_latest_detections() if VISION else None
        img = None
        if VISION is not None:
            try:
                img = VISION.get_latest_raw_jpeg(max_width=512, quality=80)
            except Exception:
                img = None
        chosen = data.get("grok_model") if provider == "grok" else (
            data.get("claude_model") if provider == "claude" else None)
        if chosen in (None, ""):
            chosen = data.get("model") or None
        try:
            if mode == "model" and not data.get("wait"):
                result = agent_router.start_fix_model_job(
                    provider, prompt, bad_reply, index_id=index_id,
                    image_jpeg=img, detections=dets, model=chosen,
                )
            else:
                if mode == "model":
                    # Queue on the high-priority scheduler and wait for it to finish.
                    sub = agent_router.start_fix_model_job(
                        provider, prompt, bad_reply, index_id=index_id,
                        image_jpeg=img, detections=dets, model=chosen,
                    )
                    if not sub.get("ok"):
                        result = sub
                    else:
                        st = lora_trainer.wait_for_job(sub["job_id"], timeout=3600)
                        result = st.get("result") if isinstance(st.get("result"), dict) else {
                            "ok": st.get("state") == "done", "mode": "model", "provider": provider,
                            "index": st.get("index"), "error": st.get("error") or st.get("message"),
                        }
                else:
                    result = agent_router.supervised_fix(
                        mode, provider, prompt, bad_reply, index_id=index_id,
                        image_jpeg=img, detections=dets, model=chosen,
                    )
        except Exception as e:
            result = {"ok": False, "mode": mode, "provider": provider, "error": "Fix failed: %s" % e}
        if result.get("ok") and mode == "output" and result.get("overlays"):
            set_overlays(result["overlays"])
        if result.get("ok") and mode == "output" and result.get("reply"):
            with HISTORY_LOCK:
                HISTORY.append({"role": "assistant", "text": result["reply"], "index": result.get("index"), "ts": time.time()})
                if len(HISTORY) > HISTORY_MAX:
                    del HISTORY[:-HISTORY_MAX]
        try:
            _record_fix(data, mode, provider, result)
        except Exception as e:
            if isinstance(result, dict):
                result["conversation_save_error"] = str(e)
        self._json(result)

    def _learn(self, data):
        note_activity()
        topic = str(data.get("topic") or data.get("query") or "").strip()
        if not topic:
            self._json({"ok": False, "error": "topic is required"}, 400)
            return
        query = str(data.get("query") or topic).strip()
        include_images = bool(data.get("include_images", True))
        image_count = int(data.get("image_count") or 6)
        res = web_trainer.start_web_learn_job(
            topic, query=query, include_images=include_images, image_count=image_count
        )
        self._json(res, 200 if res.get("ok") else 400)

    def _learn_idle(self, data):
        if "enabled" not in data:
            self._json({"ok": False, "error": "enabled is required"}, 400)
            return
        res = agent_router.set_idle_auto_learn(data.get("enabled"))
        res.update(idle_status_fields())
        self._json(res, 200 if res.get("ok") else 400)

    def _models(self, data):
        """Save API model picks (legacy Grok/Claude or unified active provider/model). Does not call any API."""
        grok = data.get("grok_model")
        claude = data.get("claude_model")
        if grok is not None and not isinstance(grok, str):
            grok = str(grok)
        if claude is not None and not isinstance(claude, str):
            claude = str(claude)
        extra = {}
        for p in agent_router.PROVIDER_ORDER:
            k = p + "_model"
            if p not in ("grok", "claude") and data.get(k) is not None:
                extra[k] = str(data.get(k))
        active_provider = data.get("active_provider")
        active_model = data.get("active_model")
        provider = data.get("provider")
        model = data.get("model")
        result = agent_router.save_model_selection(
            grok, claude,
            active_provider=str(active_provider) if active_provider is not None else None,
            active_model=str(active_model) if active_model is not None else None,
            provider=str(provider) if provider is not None else None,
            model=str(model) if model is not None else None,
            **extra)
        self._json(result, 200 if result.get("ok") else 400)

    def _keys(self, data):
        """Save or clear API keys from the browser. Response only contains masked keys."""
        result = agent_router.save_keys(data)
        self._json(result, 200 if result.get("ok") else 400)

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



# ------------------------------------------------------------------ review queue (active learning)

REVIEW_PROMPT = "What object is in this zoomed-in camera view?"
REVIEW_ILLEGIBLE_REPLY = ("This view is too blurry, dark, or occluded to identify clearly - "
                          "I cannot read or recognize what it is.")
REVIEW_AUTOFILL_PROMPT = ("Describe the main object in this cropped camera image in 1 to 2 short sentences "
                          "(start with a clear object name). If it is too blurry, dark, or occluded to "
                          "identify, say it is illegible.")


def _review_index(index_id=None):
    if index_id:
        entry = weight_index.get_index(index_id)
        if entry is not None:
            return entry["id"]
    if weight_index.get_index("vision_scene") is not None:
        return "vision_scene"
    return (weight_index.get_active() or {}).get("id") or "general"


def _review_labels_dir():
    root = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", weight_index.INDEX_ROOT))
    d = os.path.join(root, "review_labels")
    if not os.path.isdir(d):
        os.makedirs(d)
    return d


def review_autofill(item_id, data):
    """Explicit click only: ask the selected API vision model to describe one queued crop.

    Does not modify or remove the queue item.
    """
    data = data if isinstance(data, dict) else {}
    active_provider, _active_model = agent_router.get_active_selection()
    provider = data.get("provider") or active_provider
    if not isinstance(provider, str):
        provider = active_provider
    provider = agent_router.normalize_provider(provider.strip().lower()) or provider.strip().lower()
    if provider not in agent_router.PROVIDERS:
        return {"ok": False, "error": "provider must be one of: %s" % ", ".join(agent_router.PROVIDER_ORDER)}, 400
    model = data.get("model") or None
    if model in ("", None):
        model = None
    elif not isinstance(model, str) or not agent_router.valid_model_id(model):
        return {"ok": False, "error": "invalid model id", "provider": provider}, 400
    img = review_queue.get_image_bytes(item_id)
    if not img:
        return {"ok": False, "error": "review item not found"}, 404
    try:
        used_model = model or agent_router.resolve_call_model(provider, with_image=True)
    except Exception:
        used_model = model
    try:
        text = agent_router.call_provider(
            provider,
            "You describe objects in camera images briefly and accurately.",
            REVIEW_AUTOFILL_PROMPT,
            image_jpeg=img,
            max_tokens=200,
            model=used_model,
        )
    except Exception as e:
        return {"ok": False, "error": "%s auto-fill failed: %s" % (agent_router._provider_label(provider), e),
                "provider": provider, "model": used_model}, 502
    desc = (text or "").strip()
    if not desc:
        return {"ok": False, "error": "%s returned an empty description" % agent_router._provider_label(provider),
                "provider": provider, "model": used_model}, 502
    return {"ok": True, "description": desc, "provider": provider, "model": used_model, "id": item_id}, 200


def review_train(item, description, illegible=False, index_id=None):
    """Turn a reviewed crop into supervised examples and queue high-priority LoRA training.

    Saves the crop durably under review_labels/, encodes it with tx1-img-embed inside
    the training job when available (visual + text pair), logs the examples, removes
    the item from the review queue, and submits a fix_model-priority job. No API calls.
    """
    item_id = item["id"]
    img = review_queue.get_image_bytes(item_id)
    if not img:
        return {"ok": False, "error": "review image missing"}, 404
    index_id = _review_index(index_id)
    try:
        label_path = os.path.join(_review_labels_dir(), item_id + ".jpg")
        with open(label_path, "wb") as f:
            f.write(img)
    except (IOError, OSError) as e:
        return {"ok": False, "error": "could not save crop: %s" % e}, 500

    # Encode the crop now (local tx1-img-embed, when installed) so the visual
    # example is on disk before the item leaves the queue.
    emb = ""
    if lora_trainer.img_embed_binary() and lora_trainer.mmproj_path():
        try:
            er = web_trainer.encode_image_embedding(label_path)
            if er.get("ok") and er.get("out"):
                emb = er["out"]
        except Exception:
            emb = ""
    if illegible:
        reply = REVIEW_ILLEGIBLE_REPLY
        if description:
            reply += " Note: " + description[:300]
        source = "review_illegible"
    else:
        reply = description
        source = "review_label"
    pairs = [
        {"prompt": REVIEW_PROMPT, "reply": reply},
        {"prompt": "Describe what you see in this zoomed-in camera crop.", "reply": reply},
    ]
    if not illegible:
        pairs.append({"prompt": "Identify the object in this close-up camera view.", "reply": reply})

    note = "" if emb else " (no visual embedding; text-only)"
    for i, pr in enumerate(pairs):
        rec = {
            "type": "fix_model_example",
            "source": source,
            "prompt": pr["prompt"],
            "ideal_reply": pr["reply"],
            "review_item": item_id,
            "image_path": label_path,
        }
        if emb:
            rec["image_emb"] = emb
        weight_index.record_example(index_id, rec)

    def worker(job):
        try:
            train_pairs = lora_trainer.training_pairs(index_id)
            focus = []
            for pr in pairs:
                fp = {"prompt": pr["prompt"], "reply": pr["reply"], "source": source}
                if emb:
                    fp["image_emb"] = emb
                focus.append(fp)
            lora_trainer.set_fix_batch_hint(focus_pairs=focus, new_count=len(focus))
            res = lora_trainer.run_training(index_id, pairs=train_pairs, job=job,
                                            reason="fix model (review queue)")
            if res.get("ok"):
                lora_trainer.update_job(job, state="done", finished=lora_trainer._now(), result=res,
                                        message="Learned your review %s for index '%s'%s." % (
                                            "illegible crop" if illegible else "label", index_id, note))
            elif lora_trainer.job_canceled(job):
                lora_trainer.update_job(job, state="canceled", finished=lora_trainer._now(),
                                        message="Review training canceled")
            else:
                lora_trainer.update_job(job, state="error", finished=lora_trainer._now(),
                                        error=res.get("error"),
                                        message="Review training failed: %s" % (res.get("error") or ""))
        except Exception as e:
            lora_trainer.update_job(job, state="error", finished=lora_trainer._now(), error=str(e),
                                    message="Review training crashed: %s" % e)

    if illegible:
        review_queue.record_illegible_fingerprint(item.get("fingerprint"))
    review_queue.delete_item(item_id)
    job, queued, pos = lora_trainer.submit_job(index_id, "fix_model", worker, source="review_queue")
    return {"ok": True, "index": index_id, "job_id": job["job_id"], "queued": bool(queued),
            "queue_position": pos, "queued_count": review_queue.count(),
            "illegible": bool(illegible), "examples": len(pairs)}, 200


def _truthy(v, default):
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return default


def register_review_custom_class(img, description, data):
    """Save a reviewed crop as a custom detector class prototype (local, instant).

    Web-photo enrichment, when requested, runs in a background daemon thread so
    Save & Train returns immediately. Never calls a cloud API.
    """
    if not _truthy(data.get("add_custom_class"), True):
        return {"ok": False, "skipped": True, "error": "custom class disabled for this crop"}
    if not img:
        return {"ok": False, "error": "review image missing"}
    name = data.get("class_name")
    label = custom_classes.normalize_class_label(name) if isinstance(name, str) and name.strip() else ""
    if not label:
        label = custom_classes.normalize_class_label(description)
    if not label:
        return {"ok": False, "error": "could not derive a short class name"}
    try:
        res = custom_classes.add_prototype(label, img, source="review_queue")
    except Exception as e:
        return {"ok": False, "error": str(e)[:160], "label": label}
    if res.get("ok") and _truthy(data.get("enrich_web"), False):
        custom_classes.enrich_in_background(res["label"], 4, CUSTOM_WEB_FETCHER)
        res["web_enrichment"] = "started"
    return res


CUSTOM_WEB_FETCHER = None  # tests inject a mock fetcher; None uses Wikimedia Commons


def custom_class_enrich(label, data):
    clean = custom_classes.normalize_class_label(label) or (label or "").strip().lower()
    if not clean or clean not in custom_classes.class_labels():
        return {"ok": False, "error": "custom class not found", "label": clean, "added": 0}, 404
    try:
        n = int(data.get("max_images", 4))
    except (TypeError, ValueError):
        n = 4
    res = custom_classes.enrich_from_web(clean, max_images=n, fetcher=CUSTOM_WEB_FETCHER)
    return res, (200 if res.get("ok") else 502)


def _load_history_from_store(conv=None):
    """Mirror a saved conversation into HISTORY (legacy in-memory model context)."""
    if conv is None:
        conv = conversation_store.ensure_active()
    items = conversation_store.history_for_model(conv["id"], max_turns=HISTORY_MAX)
    with HISTORY_LOCK:
        del HISTORY[:]
        for m in items:
            HISTORY.append({"role": m["role"], "text": m["text"], "index": m.get("index"), "ts": m.get("ts")})
    return conv


def _restore_overlays_for(conv):
    """Show the overlays from the conversation's last drawing reply."""
    last = None
    for m in reversed((conv or {}).get("messages") or []):
        if isinstance(m, dict) and m.get("role") == "assistant" and (m.get("overlays") or m.get("clear_overlay")):
            last = m
            break
    if last is None or last.get("clear_overlay"):
        return set_overlays([])
    return set_overlays(last.get("overlays") or [])


def _fix_label(provider):
    p = agent_router.normalize_provider(provider)
    if p:
        return agent_router.PROVIDERS[p]["label"]
    return "Grok" if provider == "grok" else ("Claude" if provider == "claude" else str(provider))


def _record_fix(data, mode, provider, result):
    """Persist a Fix output / Fix model result into the saved conversation."""
    if not isinstance(result, dict):
        return
    label = _fix_label(provider)
    conv, target = conversation_store.find_assistant_message(
        data.get("conversation_id") or None,
        data.get("message_id") or None,
        str(data.get("response") or data.get("bad_reply") or ""),
        str(data.get("prompt") or ""))
    conv_id = conv["id"] if conv is not None else conversation_store.active_id()
    if mode == "model" and result.get("async") and result.get("job_id") and result.get("ok"):
        if target is not None:
            conversation_store.update_message(conv_id, target["id"], {
                "fix_note": "Fix model (%s) started" % label})
        _watch_job_for_conversation(result["job_id"], conv_id, "fix_model", provider,
                                    str(data.get("prompt") or ""), target["id"] if target else None)
        cur = conversation_store.get(conv_id) or {}
        result["conversation_id"] = conv_id
        result["conversation_version"] = cur.get("version")
        return
    if not result.get("ok"):
        return
    if target is not None:
        note = ("Fixed output from %s" if mode == "output" else "Model fix from %s applied") % label
        conv, target = conversation_store.update_message(conv_id, target["id"], {"fix_note": note})
    if mode == "output" and result.get("reply"):
        meta = conversation_store.assistant_meta(result)
        meta.update({"kind": "fix", "fix_mode": "output", "fix_provider": provider})
        conv, msg = conversation_store.append_assistant(conv_id, result["reply"], meta)
        if msg is not None:
            result["assistant_message_id"] = msg["id"]
    elif mode == "model":
        meta = conversation_store.assistant_meta(result)
        meta.update({"kind": "fix", "fix_mode": "model", "fix_provider": provider})
        conv, msg = conversation_store.append_assistant(
            conv_id, result.get("summary") or "Model updated.", meta)
    if conv is not None:
        result["conversation_id"] = conv["id"]
        result["conversation_version"] = conv["version"]


def _watch_job_for_conversation(job_id, conv_id, kind, provider, prompt, target_id=None):
    """When a background job ends, save its outcome into the conversation."""
    def _run():
        try:
            st = lora_trainer.wait_for_job(job_id, timeout=7200)
        except Exception:
            return
        try:
            state = (st or {}).get("state")
            res = st.get("result") if isinstance(st.get("result"), dict) else {}
            label = _fix_label(provider) if provider else ""
            if kind == "fix_model":
                if state == "done" and res.get("ok", True):
                    note = "Model weights updated by %s for %s" % (label, res.get("index") or "-")
                    meta = conversation_store.assistant_meta(res)
                    meta.update({"kind": "fix", "fix_mode": "model", "fix_provider": provider,
                                 "source": res.get("source") or ("%s_fix_model" % provider)})
                    if target_id:
                        conversation_store.update_message(conv_id, target_id, {"fix_note": note})
                    conversation_store.append_assistant(conv_id, res.get("summary") or "Model weights updated.", meta)
                    if res.get("reply"):
                        conversation_store.append_assistant(conv_id, res.get("reply"),
                                                            conversation_store.assistant_meta(res))
                elif target_id:
                    msg = (st or {}).get("message") or ("Training canceled" if state == "canceled" else "Fix model failed")
                    conversation_store.update_message(conv_id, target_id, {"fix_note": msg})
            elif kind == "learn":
                if state == "done":
                    meta = {"kind": "fix", "fix_mode": "learn", "source": "web training"}
                    conversation_store.append_assistant(
                        conv_id, res.get("summary") or (st or {}).get("message") or "Web training finished.", meta)
        except Exception:
            pass

    t = threading.Thread(target=_run)
    t.daemon = True
    t.start()
    return t


def _history_snapshot():
    with HISTORY_LOCK:
        return list(HISTORY)


def _remember_turn(text, result):
    idx = result.get("index")
    now = time.time()
    with HISTORY_LOCK:
        HISTORY.append({"role": "user", "text": text, "index": idx, "ts": now})
        HISTORY.append({"role": "assistant", "text": result.get("reply") or "", "index": idx, "ts": time.time()})
        if len(HISTORY) > HISTORY_MAX:
            del HISTORY[:-HISTORY_MAX]


def _note_context(result):
    if not isinstance(result, dict):
        return
    with HISTORY_LOCK:
        total = len(HISTORY)
        if result.get("context_messages") is None:
            result["context_messages"] = 0
        result["history_total"] = total
        LAST_CONTEXT["context_messages"] = int(result.get("context_messages") or 0)
        LAST_CONTEXT["history_messages_used"] = int(result.get("history_messages_used") or 0)


def context_status():
    with HISTORY_LOCK:
        total = len(HISTORY)
        last = dict(LAST_CONTEXT)
    n_ctx = agent_router.llama_context_size()
    return {
        "context_messages": last.get("context_messages", 0),
        "history_messages_used": last.get("history_messages_used", 0),
        "history_total": total,
        "context_size": n_ctx,
        "context_size_source": agent_router.context_size_source(),
    }


def index_summaries():
    summaries = []
    for e in weight_index.list_indices():
        prog = weight_index.index_progress(e)
        summaries.append({
            "id": e.get("id"),
            "name": e.get("name"),
            "description": e.get("description"),
            "has_lora": bool(e.get("path")) and os.path.isfile(os.path.expanduser(e.get("path") or "")),
            "auto_created": prog["auto_created"],
            "example_count": prog["example_count"],
            "min_examples_for_lora": prog["min_examples_for_lora"],
            "ready_for_lora": prog["ready_for_lora"],
            "usage_count": prog["usage_count"],
            "keywords": prog["keywords"],
            "examples_file": e.get("examples_file"),
        })
    return summaries


def status():
    dets = VISION.get_latest_detections() if VISION else {
        "detections": [], "status": "vision not started", "detector_ok": False,
        "yolo_enabled": False, "camera_ok": False, "camera_fps": 0, "detect_fps": 0,
    }
    active = weight_index.get_active() or {}
    indices = index_summaries()
    out = dict(dets)
    out["detector_status"] = dets.get("status", "")
    out.update({
        "active_index": active.get("id"),
        "indices": indices,
        "llama_ok": weight_index.llama_health(),
        "loaded_loras": weight_index.get_lora_adapters(),
        "vlm_mode": agent_router.VLM_MODE,
        "model_label": MODEL_LABEL,
        "overlays": get_overlays(),
    })
    out.update(context_status())
    out["training"] = lora_trainer.job_status()
    if isinstance(out["training"], dict):
        try:
            held = lora_trainer.queue_held()
            out["training"]["queue_held"] = held
            out["training"]["pending_restored"] = lora_trainer.restored_pending_count() if held else 0
        except Exception:
            out["training"]["queue_held"] = False
            out["training"]["pending_restored"] = 0
    out["training_busy"] = lora_trainer.training_busy()
    out["auto_train_every"] = lora_trainer.auto_train_every()
    out.update(idle_status_fields())
    out.update(review_queue.status_fields())
    try:
        out.update(custom_classes.status_fields())
    except Exception:
        out["custom_classes_count"] = 0
    try:
        trt_st = trt_detector.status()
        trt_st["daemon"] = trt_detector.daemon_status()
        out["trt_detector"] = trt_st
    except Exception as e:
        out["trt_detector"] = {"available": False, "binary": None, "engine": None,
                               "model": "yolov5n", "error": str(e)[:120]}
    try:
        sg_snap = SCENE_GRAPH.snapshot()
        out["scene_graph"] = {
            "track_count": sg_snap.get("track_count", 0),
            "free_space": (sg_snap.get("free_space") or {}).get("status", "clear"),
            "moving": bool((sg_snap.get("motion") or {}).get("moving")),
            "fps": sg_snap.get("fps", 0.0),
        }
    except Exception:
        out["scene_graph"] = {"track_count": 0, "free_space": "clear", "moving": False, "fps": 0.0}
    out.update(agent_router.model_selection_status())
    try:
        out.update(conversation_store.status_fields())
    except Exception as e:
        out["conversation_error"] = str(e)
    return out


def stop_camera():
    """Stop the capture loop and release the CSI camera so nvargus-daemon frees it."""
    v = VISION
    if v is None:
        return False
    try:
        v.stop()
        return True
    except Exception:
        return False


def _exit_worker(server, delay):
    time.sleep(delay)
    try:
        if server is not None:
            server.shutdown()
            server.server_close()
    except Exception:
        pass
    stop_camera()
    try:
        sys.stdout.flush()
        sys.stderr.flush()
    except Exception:
        pass
    os._exit(0)


def schedule_exit(server, delay=0.35):
    """Exit shortly after the shutdown response is sent.

    AGENT_TEST_NO_EXIT=1 keeps the process alive so unit tests can call
    POST /api/shutdown without killing the test runner.
    """
    if os.environ.get("AGENT_TEST_NO_EXIT") == "1":
        return False
    t = threading.Thread(target=_exit_worker, args=(server, delay))
    t.daemon = True
    t.start()
    return True


def _signal_shutdown(signum, frame):
    # Do not call server.shutdown() here: the handler runs on the main thread,
    # which is inside serve_forever(), and that would deadlock.
    if SHUTTING_DOWN.is_set():
        return
    SHUTTING_DOWN.set()

    def _cleanup_and_exit():
        stop_perception_loop(wait_s=1.0)
        stop_idle_watcher(wait_s=1.0)
        try:
            lora_trainer.cancel_all_processes(stop_llama=True)
        except Exception:
            pass
        stop_camera()
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)

    t = threading.Thread(target=_cleanup_and_exit)
    t.daemon = True
    t.start()



# ------------------------------------------------------------------ idle camera auto-learn

LAST_ACTIVITY_TS = [time.time()]
IDLE_STATE = {
    "last_job_ts": 0.0,
    "last_topic": None,
    "last_check_ts": 0.0,
    "last_note": "",
    "thread": None,
}
IDLE_STOP = threading.Event()
IDLE_LOCK = threading.Lock()


def _env_float(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def idle_learn_seconds():
    return max(1.0, _env_float("AGENT_IDLE_LEARN_SECONDS", 90))


def idle_learn_cooldown():
    return max(0.0, _env_float("AGENT_IDLE_LEARN_COOLDOWN", 180))


def note_activity():
    LAST_ACTIVITY_TS[0] = time.time()


def idle_status_fields():
    now = time.time()
    enabled = agent_router.get_idle_auto_learn()
    wait_idle = idle_learn_seconds() - (now - LAST_ACTIVITY_TS[0])
    wait_cool = idle_learn_cooldown() - (now - float(IDLE_STATE.get("last_job_ts") or 0.0))
    nxt = max(0.0, wait_idle, wait_cool)
    return {
        "idle_auto_learn": bool(enabled),
        "idle_next_in_s": int(round(nxt)) if enabled else None,
        "idle_last_topic": IDLE_STATE.get("last_topic"),
        "idle_last_zoom": bool(IDLE_STATE.get("last_zoom_retry")),
        "idle_note": IDLE_STATE.get("last_note") or "",
    }


def _grab_camera_jpeg():
    v = VISION
    if v is None:
        return None
    try:
        jpg = v.get_latest_raw_jpeg(max_width=512, quality=80)
    except Exception:
        jpg = None
    return jpg or None


def idle_trt_box(jpg, now=None):
    """Pick a fresh detected object box from on-demand TensorRT, or None."""
    if not jpg:
        return None
    try:
        if not trt_detector.available():
            return None
        res = trt_detector.detect_jpeg(jpg)
    except Exception:
        return None
    if not res.get("ok"):
        return None
    dets = res.get("detections") or []
    if not dets:
        return None
    try:
        learned = web_trainer.load_idle_learned()
    except Exception:
        learned = {}
    now = time.time() if now is None else now
    window = getattr(web_trainer, "IDLE_LEARNED_WINDOW_S", 24 * 3600)
    fresh = []
    for d in dets:
        label = str(d.get("label") or "").strip().lower()
        ts = learned.get(label)
        if ts is None or (now - float(ts)) >= window:
            fresh.append(d)
    if not fresh:
        return None
    fresh.sort(key=lambda d: float(d.get("conf") or 0.0), reverse=True)
    return trt_detector.detection_box_pct(fresh[0])


def _idle_describe_crop(crop, used, zoom_fn, now, info):
    """Ask local SmolVLM about an already-cropped zoom region (TensorRT box path)."""
    info["crop"] = crop
    if not agent_router.LLM_LOCK.acquire(False):
        return None, None, "llm busy"
    try:
        text = zoom_fn(crop) or ""
    except Exception as e:
        return None, used, "zoom look failed: %s" % str(e)[:100]
    finally:
        agent_router.LLM_LOCK.release()
    info["text"] = text
    cands = [c for c in web_trainer.parse_camera_topics(text) if not web_trainer.is_vague_topic(c)]
    says_unsure = local_agent.reply_signals_uncertainty(text)
    topic = web_trainer.pick_idle_topic(cands, now=now) if (cands and not says_unsure) else None
    if not topic:
        unsure = (not cands) or says_unsure
        info["outcome"] = "uncertain" if unsure else "recent"
        return None, used, "zoom retry found nothing new"
    info["outcome"] = "fresh"
    return topic, used, ""


def _idle_stage2_zoom(jpg, describe_zoom=None, locate=None, now=None, allow_real=True, info=None):
    """Zoom-in local retry: locate the main object, crop it, ask local SmolVLM again.

    Returns (topic, crop_box, note). topic is None when the zoom did not find a
    fresh, specific object. Only local llama-server calls are made.
    If info is a dict it receives crop (zoomed JPEG), text (zoom answer), and
    outcome: "fresh", "uncertain" (empty/vague/unsure answer), "recent"
    (clear answer, but already learned in the last 24h) or "skipped".
    """
    if info is None:
        info = {}
    info["outcome"] = "skipped"
    locate_fn = locate if locate is not None else (web_trainer.locate_camera_object if allow_real else None)
    zoom_fn = describe_zoom if describe_zoom is not None else (web_trainer.describe_zoomed_crop if allow_real else None)
    if zoom_fn is None:
        # A test injected only the wide-frame describe(); do not reach the real model.
        return None, None, "zoom retry unavailable"
    # On-demand TensorRT first: crop a real detected object (skipping labels
    # already learned in the last 24h). Falls back to SmolVLM locate below.
    trt_box = idle_trt_box(jpg, now=now)
    if trt_box is not None:
        info["trt_box"] = True
        crop, used = zoom_crop.crop_jpeg_region(jpg, trt_box["x"], trt_box["y"], trt_box["w"], trt_box["h"])
        if crop:
            return _idle_describe_crop(crop, used, zoom_fn, now, info)
    raw_box = ""
    if locate_fn is not None:
        if not agent_router.LLM_LOCK.acquire(False):
            return None, None, "llm busy"
        try:
            raw_box = locate_fn(jpg) or ""
        except Exception:
            raw_box = ""
        finally:
            agent_router.LLM_LOCK.release()
    box = zoom_crop.parse_box_coords(raw_box)
    crop, used = zoom_crop.crop_jpeg_region(jpg, box["x"], box["y"], box["w"], box["h"])
    if not crop and not box.get("fallback"):
        box = zoom_crop.parse_box_coords("")
        crop, used = zoom_crop.crop_jpeg_region(jpg, box["x"], box["y"], box["w"], box["h"])
    if not crop:
        return None, None, "could not crop camera frame"
    info["crop"] = crop
    if not agent_router.LLM_LOCK.acquire(False):
        return None, None, "llm busy"
    try:
        text = zoom_fn(crop) or ""
    except Exception as e:
        return None, used, "zoom look failed: %s" % str(e)[:100]
    finally:
        agent_router.LLM_LOCK.release()
    info["text"] = text
    cands = [c for c in web_trainer.parse_camera_topics(text) if not web_trainer.is_vague_topic(c)]
    says_unsure = local_agent.reply_signals_uncertainty(text)
    topic = web_trainer.pick_idle_topic(cands, now=now) if (cands and not says_unsure) else None
    if not topic:
        unsure = (not cands) or says_unsure
        info["outcome"] = "uncertain" if unsure else "recent"
        return None, used, "zoom retry found nothing new"
    info["outcome"] = "fresh"
    return topic, used, ""


def queue_uncertain_crop(crop, local_guess="", crop_box=None, source="idle_camera",
                         reason="uncertain_after_zoom", wide_guess=""):
    """Save an uncertain zoomed crop to the local review queue (never calls an API)."""
    if not crop:
        return {"queued": False, "reason": "no_crop"}
    try:
        return review_queue.enqueue(crop, local_guess=local_guess, crop_box=crop_box,
                                    source=source, reason=reason, wide_guess=wide_guess)
    except Exception as e:
        return {"queued": False, "reason": "error", "error": str(e)[:120]}


def _annotate_zoom_job(job_id, crop_box):
    """Attach zoom metadata to a submitted idle job so the Training Monitor can show it."""
    try:
        with lora_trainer.TRAIN_LOCK:
            job = lora_trainer._JOBS.get(job_id)
            if job is not None:
                job["zoom_retry"] = True
                if crop_box:
                    job["crop_box"] = [crop_box.get("x"), crop_box.get("y"),
                                       crop_box.get("w"), crop_box.get("h")]
        lora_trainer.save_queue()
    except Exception:
        pass


def idle_learn_tick(now=None, grab_frame=None, describe=None, llama_ok=None,
                   locate=None, describe_zoom=None):
    """One idle-watcher check. Returns a short reason string (for tests/status).

    Stage 1: local SmolVLM names objects in the wide frame.
    Stage 2 (only when stage 1 is empty, vague, or already learned in 24h):
    zoom into the main object and ask the local SmolVLM again.
    """
    now = time.time() if now is None else now
    if SHUTTING_DOWN.is_set() or IDLE_STOP.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    if not agent_router.get_idle_auto_learn():
        return "disabled"
    if now - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return "active"
    last_job = float(IDLE_STATE.get("last_job_ts") or 0.0)
    if last_job and now - last_job < idle_learn_cooldown():
        return "cooldown"
    if lora_trainer.training_busy():
        return "training"
    healthy = llama_ok() if llama_ok is not None else weight_index.llama_health()
    if not healthy:
        return "llama_down"
    jpg = (grab_frame or _grab_camera_jpeg)()
    if not jpg:
        IDLE_STATE["last_note"] = "No camera frame"
        return "no_frame"
    # Only the local model looks at the camera; skip if a chat is using it.
    if not agent_router.LLM_LOCK.acquire(False):
        return "llm_busy"
    try:
        text = (describe or web_trainer.describe_camera_objects)(jpg)
    except Exception as e:
        IDLE_STATE["last_note"] = "Camera look failed: %s" % str(e)[:120]
        return "describe_failed"
    finally:
        agent_router.LLM_LOCK.release()
    IDLE_STATE["last_check_ts"] = now
    candidates = web_trainer.parse_camera_topics(text)
    specific = [c for c in candidates if not web_trainer.is_vague_topic(c)]
    topic = web_trainer.pick_idle_topic(specific, now=now) if specific else None
    zoom_used = False
    crop_box = None
    if not topic:
        if not candidates:
            miss = "no_topics"
            IDLE_STATE["last_note"] = "No clear objects in view"
        elif not specific:
            miss = "no_topics"
            IDLE_STATE["last_note"] = "Only vague objects in view"
        else:
            miss = "all_recent"
            IDLE_STATE["last_note"] = "Already learned what the camera sees recently"
        # Stage 2: zoom-in local retry (still only the local SmolVLM).
        if lora_trainer.training_busy() or time.time() - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
            return "active"
        z_info = {}
        z_topic, crop_box, z_note = _idle_stage2_zoom(
            jpg, describe_zoom=describe_zoom, locate=locate, now=now,
            allow_real=(describe is None or describe_zoom is not None or locate is not None),
            info=z_info)
        if z_note == "llm busy":
            return "llm_busy"
        if not z_topic:
            if z_note:
                IDLE_STATE["last_note"] = IDLE_STATE["last_note"] + "; " + z_note
            # Still unsure after zooming in (not merely a known topic seen recently):
            # save the zoomed crop for David to describe. Local only, zero API cost.
            if z_info.get("outcome") == "uncertain" and z_info.get("crop"):
                q = queue_uncertain_crop(z_info.get("crop"), local_guess=z_info.get("text") or "",
                                         crop_box=crop_box, source="idle_camera",
                                         reason="uncertain_after_zoom", wide_guess=text or "")
                if q.get("queued"):
                    IDLE_STATE["last_note"] += "; saved zoomed crop for review"
                    IDLE_STATE["last_review_id"] = q.get("id")
                    return miss  # uncertain crop saved for review
            return miss
        topic = z_topic
        zoom_used = True
    # Re-check right before submitting: the user may have started chatting/training.
    if lora_trainer.training_busy() or time.time() - LAST_ACTIVITY_TS[0] < idle_learn_seconds():
        return "active"
    cam_crop = (z_info.get("crop") if (zoom_used and z_info.get("crop")) else jpg)
    try:
        res = web_trainer.start_web_learn_job(
            topic, query=topic, include_images=True, source="idle_camera",
            camera_jpeg=cam_crop)
    except TypeError:
        # Test stubs with the legacy signature (topic, query=..., include_images=..., source=...)
        res = web_trainer.start_web_learn_job(topic, query=topic, include_images=True, source="idle_camera")
    if not res.get("ok"):
        IDLE_STATE["last_note"] = "Could not start idle learning: %s" % (res.get("error") or "")
        return "start_failed"
    if zoom_used:
        _annotate_zoom_job(res.get("job_id"), crop_box)
    IDLE_STATE["last_job_ts"] = time.time()
    IDLE_STATE["last_topic"] = topic
    IDLE_STATE["last_zoom_retry"] = bool(zoom_used)
    if zoom_used:
        IDLE_STATE["last_note"] = "Idle camera (zoomed): %s" % topic
    else:
        IDLE_STATE["last_note"] = "Idle camera learning: %s" % topic
    # Note: 24h idle_learned mark is recorded inside run_web_learn ONLY after training succeeds.
    return "started_zoomed" if zoom_used else "started"


CHAT_INFLIGHT = [0]


def queue_resume_idle_seconds():
    return max(0.0, _env_float("AGENT_QUEUE_RESUME_IDLE_SECONDS", 15))


def maybe_resume_restored_queue(now=None, llama_ok=None):
    """Start restored training jobs once the agent is idle and llama-server is healthy.

    Returns a short reason string (for tests/status).
    """
    now = time.time() if now is None else now
    if not lora_trainer.queue_held():
        return "not_held"
    if SHUTTING_DOWN.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    active, _queued = lora_trainer.scheduler_snapshot()
    if active is not None:
        return "training"
    if CHAT_INFLIGHT[0] > 0:
        return "chat_busy"
    if now - LAST_ACTIVITY_TS[0] < queue_resume_idle_seconds():
        return "active"
    healthy = llama_ok() if llama_ok is not None else weight_index.llama_health()
    if not healthy:
        return "llama_down"
    # Re-check chat right before releasing.
    if CHAT_INFLIGHT[0] > 0 or time.time() - LAST_ACTIVITY_TS[0] < queue_resume_idle_seconds():
        return "active"
    lora_trainer.resume_pending_queue()
    return "resumed"


def _idle_loop():
    poll = max(0.2, _env_float("AGENT_IDLE_LEARN_POLL", 5))
    while not IDLE_STOP.is_set() and not SHUTTING_DOWN.is_set():
        try:
            maybe_resume_restored_queue()
        except Exception as e:
            IDLE_STATE["last_note"] = "Queue resume check error: %s" % str(e)[:120]
        try:
            idle_learn_tick()
        except Exception as e:
            IDLE_STATE["last_note"] = "Idle watcher error: %s" % str(e)[:120]
        IDLE_STOP.wait(poll)


def start_idle_watcher():
    with IDLE_LOCK:
        t = IDLE_STATE.get("thread")
        if t is not None and t.is_alive():
            return t
        IDLE_STOP.clear()
        LAST_ACTIVITY_TS[0] = time.time()
        t = threading.Thread(target=_idle_loop, name="idle-camera-learn")
        t.daemon = True
        IDLE_STATE["thread"] = t
        t.start()
        return t


def stop_idle_watcher(wait_s=3.0):
    IDLE_STOP.set()
    t = IDLE_STATE.get("thread")
    if t is not None and t.is_alive() and t is not threading.current_thread():
        t.join(wait_s)
    return not (t is not None and t.is_alive())


def perception_hz():
    return max(0.2, min(10.0, _env_float("AGENT_PERCEPTION_HZ", 2.0)))


def perception_tick(grab_frame=None, detect_fn=None):
    """One System 1 perception step: run TRT detector (if not training) + update SceneGraph."""
    if SHUTTING_DOWN.is_set() or PERCEPTION_STOP.is_set() or lora_trainer.shutdown_requested():
        return "shutdown"
    if lora_trainer.training_busy():
        try:
            trt_detector.pause_daemon()
        except Exception:
            pass
        return "training_paused"
    try:
        trt_detector.resume_daemon()
    except Exception:
        pass
    jpg = (grab_frame or _grab_camera_jpeg)()
    if not jpg:
        return "no_frame"
    dets = []
    if detect_fn is not None:
        res = detect_fn(jpg)
        if isinstance(res, dict) and res.get("ok"):
            dets = res.get("detections") or []
    elif trt_detector.is_available():
        res = trt_detector.detect_jpeg(jpg, timeout=5.0)
        if res.get("ok"):
            dets = res.get("detections") or []
    SCENE_GRAPH.update(dets, frame_jpeg=jpg)
    return "ok"


def _perception_loop():
    while not PERCEPTION_STOP.is_set() and not SHUTTING_DOWN.is_set():
        t0 = time.time()
        try:
            st = perception_tick()
        except Exception:
            st = "error"
        period = 1.0 / perception_hz()
        if st in ("training_paused", "no_frame", "error"):
            period = max(period, 1.5)
        wait = max(0.05, period - (time.time() - t0))
        PERCEPTION_STOP.wait(wait)


def start_perception_loop():
    if str(os.environ.get("AGENT_PERCEPTION_ENABLED", "1")).strip().lower() in ("0", "false", "no", "off"):
        return None
    t = PERCEPTION_THREAD[0]
    if t is not None and t.is_alive():
        return t
    PERCEPTION_STOP.clear()
    t = threading.Thread(target=_perception_loop, name="system1-perception")
    t.daemon = True
    PERCEPTION_THREAD[0] = t
    t.start()
    return t


def stop_perception_loop(wait_s=2.0):
    PERCEPTION_STOP.set()
    t = PERCEPTION_THREAD[0]
    if t is not None and t.is_alive() and t is not threading.current_thread():
        t.join(wait_s)
    try:
        trt_detector.stop_daemon()
    except Exception:
        pass
    return not (t is not None and t.is_alive())

def main():
    global VISION, SERVER
    weight_index.ensure_index()
    try:
        restored = lora_trainer.restore_persisted_queue()
        if restored.get("count"):
            print("Restored %d training job(s) from last session; they resume when idle." % restored["count"])
    except Exception as e:
        print("training queue restore failed: %s" % e)
    try:
        _load_history_from_store()
    except Exception as e:
        print("conversation store load failed: %s" % e)
    VISION = vision_detector.get_vision()
    VISION.start()
    start_perception_loop()
    start_idle_watcher()
    server = ThreadingHTTPServer(("0.0.0.0", PORT), Handler)
    SERVER = server
    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            signal.signal(sig, _signal_shutdown)
        except Exception:
            pass
    print("TX1 agent UI on port %d (%s)" % (PORT, MODEL_LABEL))
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        stop_perception_loop(wait_s=1.0)
        stop_idle_watcher(wait_s=1.0)
        try:
            lora_trainer.cancel_all_processes(stop_llama=True)
        except Exception:
            pass
        stop_camera()
        server.server_close()


if __name__ == "__main__":
    main()
