#!/usr/bin/env python3
"""Phone layout (pinned video + chat that scrolls on its own), Training Monitor toggle, detector CUDA paths.

Python 3.6 compatible. Stdlib only. Does not start the server or train anything.
"""
import ast
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


for fn in ("agent_server.py", "test_mobile_layout.py"):
    src = open(os.path.join(HERE, fn)).read()
    tree = ast.parse(src)
    bad = []
    if hasattr(ast, "NamedExpr") and any(isinstance(n, ast.NamedExpr) for n in ast.walk(tree)):
        bad.append("walrus")
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names):
            bad.append("future annotations")
        if isinstance(n, ast.Attribute) and n.attr in ("removeprefix", "removesuffix"):
            bad.append(n.attr)
    check("py3.6 compat %s" % fn, not bad, bad)

srv = open(os.path.join(HERE, "web_ui.html"), encoding="utf-8").read()  # UI lives in web_ui.html
style = srv.split("<style>", 1)[1].split("</style>", 1)[0]
mobile = ""
m = re.search(r"@media \(max-width: 719px\) \{(.*?)\n\}\n", style, re.S)
if m:
    mobile = m.group(1)
check("phone media query exists (max-width: 719px)", bool(mobile))
check("phone page locked to viewport height", "100dvh" in mobile and "100vh" in mobile and "overflow: hidden" in mobile)
check("phone video pinned at top (sticky)", ".left" in mobile and "position: sticky" in mobile and "top: 0" in mobile)
check("phone video pane has bounded height", ".video { height: 28vh" in mobile)
check("phone video uses object-fit contain", "object-fit: contain" in mobile)
chat_rule = re.search(r"#chat \{([^}]*)\}", mobile)
chat_css = chat_rule.group(1) if chat_rule else ""
check("phone chat scrolls inside its own box", "overflow-y: auto" in chat_css and "-webkit-overflow-scrolling: touch" in chat_css, chat_css)
check("phone chat can shrink (min-height: 0) and flexes", "min-height: 0" in chat_css and "flex: 1 1 auto" in chat_css, chat_css)
check("phone chat stops scroll chaining to the page", "overscroll-behavior: contain" in chat_css, chat_css)
check("phone chat column is bounded", ".right { flex: 1 1 auto; min-height: 0; overflow: hidden; }" in mobile)
check("phone drawers keep their height", ".right .chatdrawer { flex: 0 0 auto;" in mobile)
check("desktop side-by-side layout unchanged", "@media (min-width: 720px)" in style and "height: 100vh; overflow: hidden;" in style)

# Training Monitor toggle
import re as _re
script = "".join(_re.findall(r"<script>(.*?)</script>", srv, _re.S))
check("the page keeps to ES5: no let, const, arrows", script and not _re.search(r"(?m)^\s*(let|const) \w|=>", script))
check("old Show/Hide training pill removed", 'id="trainPaneBtn"' not in srv)
check("old Hide training header button removed", 'id="tmToggleBtn"' not in srv)
check("Training Monitor body wrapper exists", 'id="tmBody"' in srv)


# auto-scroll targets the chat element, not the window
check("new messages scroll the chat box", "chat.scrollTop = chat.scrollHeight;" in srv)
check("no window scrolling for chat", "window.scrollTo" not in srv and "scrollIntoView" not in srv)

setup = open(os.path.join(HERE, "setup_detector.sh")).read()
compile_lines = [ln for ln in setup.splitlines() if "tx1_detect" not in ln and "-std=c++11" in ln and "$CPP" in ln]
check("setup_detector.sh compile lines found", len(compile_lines) >= 2, compile_lines)
for ln in compile_lines:
    check("setup_detector.sh passes CUDA include path", "-I/usr/local/cuda/include" in ln, ln)
    check("setup_detector.sh passes CUDA lib path", "-L/usr/local/cuda/lib64" in ln, ln)


# Labels must say show/hide, never imply training is turned off
check("no 'Training: off' label", "Training: off" not in srv)
check("no 'Training: on' label", "Training: on" not in srv)

# Phone tabs
for tid in ("phoneTabs", "tabChat", "tabTraining", "tabPeople", "tabSim", "tabSettings"):
    check("phone tab bar has %s" % tid, ('id="%s"' % tid) in srv)
check("tab bar shown only on phones", ".phonetabs { display: none; }" in style and ".phonetabs { display: flex;" in mobile)
check("phone tab remembered in localStorage", "localStorage.setItem(PHONE_TAB_KEY, tab)" in srv and "localStorage.getItem(PHONE_TAB_KEY)" in srv)
check("phone defaults to Chat tab", "return 'chat';" in srv.split("function storedPhoneTab()", 1)[1].split("\n}", 1)[0])
check("the chat buttons sit above the input box", "body.phone-tab-chat #talkHead" not in mobile
      and 0 < srv.index('id="chat"') < srv.index('id="talkHead"') < srv.index('id="sendRow"') and "reviewBtn" not in srv)
check("Training tab scrolls the monitor", "body.phone-tab-training #trainMonitor" in mobile and "overflow-y: auto" in mobile.split("body.phone-tab-training #trainMonitor", 1)[1].split("}", 1)[0])
check("the Training tab only ever reads Training", not re.search(r"abTraining'\)\.innerText|innerText = 'Training' \+", srv) and "waitingBadge" not in srv)
check("no Controls tab: Drive has it all, the rest is in Settings", "ontrols'" not in srv.split("function setPhoneTab(", 1)[1].split("\n}\n", 1)[0] and "tabControls" not in srv and "robotPanel" not in srv
      and srv.index('id="mapDrive"') < srv.index('id="robotPill"') < srv.index('id="robotReal"') < srv.index('id="phoneTabs"') < srv.index('id="setDrive"') < srv.index('id="robotRecRow"') < srv.index('id="wheelLog"'))
check("help for a wheelbase that does not respond is inside Driving and arms", 'id="wheelLog"' in srv.split('id="setDrive"', 1)[1].split('id="setSensors"', 1)[0]
      and "</div></details>" not in srv.split('id="setDrive"', 1)[1].split('id="wheelLog"', 1)[0])
tab_fn = srv.split("function setPhoneTab(", 1)[1].split("\n}\n", 1)[0]
check("switching tabs never calls training APIs", "fetch(" not in tab_fn and "cancelTraining" not in tab_fn, tab_fn)
check("opening Chats on a phone goes to the Chat tab", "phoneShowChatForDrawer" in srv)
settings = srv.split('<div id="settings">', 1)[1].split('id="talkHead"', 1)[0]
for sid in ("speechWake", "speechTake", "cameraPick", "apiKeysBtn", "idxRow", "apiModelRow", "updCheck", "powerBtn"):
    check("Settings has %s" % sid, 'id="%s"' % sid in settings and srv.count('id="%s"' % sid) == 1)
check("video cannot be squashed to 0 on short landscape screens", ".video { flex-shrink: 0; }" in style)
check("old phone Controls panel removed", "controlsPanel" not in srv and "phoneBar" not in srv)


# Desktop Chat | Training tabs
for tid in ("deskTabs", "deskTabChat", "deskTabTraining", "deskTabPeople", "deskTabSim", "deskTabSettings"):
    check("desktop tab bar has %s" % tid, ('id="%s"' % tid) in srv)
desk = ""
m2 = re.search(r"@media \(min-width: 720px\) \{\n  \.desktabs(.*?\n)\}\n", style, re.S)
if m2:
    desk = m2.group(1)
check("desktop tab bar styled in desktop media query", bool(desk))
check("desktop tab bar hidden on phones by default", ".desktabs { display: none; }" in style)
check("desktop Chat tab hides Training Monitor", "body.desk-tab-chat #trainMonitor { display: none !important; }" in desk)
check("desktop Training tab shows the monitor", "body.desk-tab-training #trainMonitor { display: block !important;" in desk)
check("desktop Training tab hides chat, toolbar, pickers", "body.desk-tab-training #chat" in desk and "body.desk-tab-training #talkHead" in desk and "body.desk-tab-training #sendRow" in desk)
right_html = srv.split('<div class="right">', 1)[1]
left_html = srv.split('<div class="left">', 1)[1].split('<div class="right">', 1)[0]
check("Training Monitor moved into the right column", 'id="trainMonitor"' in right_html and 'id="trainMonitor"' not in left_html)
check("desktop tabs sit above the Training Monitor", right_html.index('id="deskTabs"') < right_html.index('id="trainMonitor"'))
check("Cancel training button is inside the Training Monitor", 'id="tmCancelBtn"' in right_html.split('id="trainMonitor"', 1)[1].split('id="talkHead"', 1)[0] and ">Cancel training</button>" in srv)
check("desktop tab remembered in localStorage", "localStorage.setItem(DESK_TAB_KEY, tab)" in srv and "localStorage.getItem(DESK_TAB_KEY)" in srv)
check("desktop defaults to Chat tab", "return 'chat';" in srv.split("function storedDesktopTab()", 1)[1].split("\n}", 1)[0])
desk_fn = srv.split("function setDesktopTab(", 1)[1].split("\n}\n", 1)[0]
check("desktop tab switching never calls training APIs", "fetch(" not in desk_fn and "cancelTraining" not in desk_fn, desk_fn)
check("phone Training tab shows monitor from the right column", "body.phone-tab-training .right { display: flex;" in mobile)


# Exit lives in the persistent top bar so it is visible on every tab and screen size.
check("exactly one Exit button", srv.count('id="exitBtn"') == 1, srv.count('id="exitBtn"'))
_topbar = srv.split('<header id="topBar">', 1)[1].split('</header>', 1)[0] if '<header id="topBar">' in srv else ''
check("Exit button is inside the persistent top bar", 'id="exitBtn"' in _topbar and 'onclick="exitAgent()"' in _topbar)
check("top bar sits before the main layout", '<header id="topBar">' in srv and srv.index('<header id="topBar">') < srv.index('<div class="wrap">'))
check("Take control and Release are beside the E-stop on every tab, also in full screen", _topbar.index('id="estopBtn"') < _topbar.index('id="robotArmBtn"') < _topbar.index('id="robotReleaseBtn"') and srv.count('id="robotArmBtn"') == 1
      and not re.search(r'(body|tab)[^{}]*#robot(Arm|Release)Btn[^{]*\{[^}]*display:\s*none', style))
check("Exit keeps red danger styling", 'button.exit { background: #4a1f26;' in style)
check("Exit keeps shutdown confirmation", "window.confirm('Stop the agent, llama-server, and any running training?')" in srv)
_talk = srv.split('id="talkHead"', 1)[1].split('</div>', 1)[0]
check("old Exit removed from chat header row", 'exitBtn' not in _talk)
check("no tab rule hides the top bar or Exit", not re.search(r'(phone|desk)-tab-[a-z]+[^{]*(#topBar|#exitBtn)[^{]*\{[^}]*display:\s*none', style))
check("top bar is compact on phones", '#topBar { padding: 3px 6px; min-height: 30px; }' in style)

# Driving over the whole screen, from any tab
_view = srv.split('id="view">', 1)[1].split('id="phoneTabs"', 1)[0]
_map = _view.split('id="simView">', 1)[1].split('id="mapDriveBtn"', 1)[0]
check("the Drive button belongs to the picture, not to the map alone", 'id="mapDrive"' in _view and _map.count("<div") + 1 == _map.count("</div>"), (_map.count("<div"), _map.count("</div>")))
check("no tab hides the Drive button", not re.search(r'#mapDriveBtn[^{]*\{[^}]*display:\s*none', style))
check("full screen keeps E-stop", not re.search(r'body\.(full|driving)[^{]*(#estopBtn|#topBar)\s*[,{][^}]*display:\s*none', style) and "body.full #topBar { position: relative; z-index: 51; }" in style)
_side = style[style.index("@media (orientation: landscape) {"):style.index("@media (orientation: landscape) and (max-height: 330px)")]
check("held sideways in full screen, what he does is told at the top, beside the small pictures", re.search(r"body\.full #mapWay[^{]*\{ top: 8px; bottom: auto; [^}]*--eyes", _side) and "setProperty('--eyes'" in srv)
check("held upright it stays below", "body.full #mapWay" not in style.replace(_side, ""))
check("opening, closing and turning it let go of the stick", "robotStopHold();" in srv.split("function mapDriveShow(on) {", 1)[1].split("\n}", 1)[0] and "addListener(function() { robotStopHold();" in srv)
check("all cubes at once are under What the map shows", srv.index('id="mapShow"') < srv.index('id="mapCubes"') < srv.index('data-l="stands"') and srv.count('id="mapCubes"') == 1)
check("a button for full screen is at the top, on every tab", 'id="fullBtn"' in _topbar and not re.search(r"#fullBtn[^{]*\{[^}]*display:\s*none", style))
check("the wait for an answer counts seconds", "waitTxt + ' ' + Math.round(" in srv)

check("the floor camera or the expected view can stand beside the front and back cameras", "'+ Floor camera'" in srv and "'+ Expected'" in srv and 'id="camFloor"' in srv)
check("and is only sent while it is shown", "viewFloorRun(flo && !document.hidden" in srv and "if (on) camPair(); else { document.getElementById('camFloor').src = CAM_BLANK" in srv)
check("both come in one answer and are changed together", "'/api/camera/pair?top='" in srv and "put(cam, urls[0]); put(below, urls[1]);" in srv)
check("the map can stand beside a camera or in its corner, and a touch on it there sends him nowhere", "'+ Map'" in srv and "'Map in the corner'" in srv and "if (viewMapBeside()) { if (ev === 'pointerup'" in srv)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
