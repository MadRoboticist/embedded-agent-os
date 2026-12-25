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
check("Training toggle button in status pills", 'id="trainPaneBtn"' in srv and 'onclick="toggleTrainMonitor()"' in srv)
check("Training toggle button in monitor header", 'id="tmToggleBtn"' in srv)
check("Training Monitor body wrapper exists", 'id="tmBody"' in srv)
check("collapsed class hides the whole Training Monitor card", "#trainMonitor.tm-collapsed { display: none !important; }" in style)
check("toggle state saved in localStorage", "localStorage.setItem(TRAIN_PANE_KEY" in srv and "localStorage.getItem(TRAIN_PANE_KEY)" in srv)
check("toggle defaults collapsed on phones, open on desktop", "stored === null ? !trainPaneIsPhone() : stored === 'open'" in srv)
check("toggle restored on load", "initTrainPane();" in srv)

# JS stays ES5-ish for old browsers: no arrows / let / const in the toggle code
toggle_js = srv.split("var TRAIN_PANE_KEY", 1)[1].split("loadConversation(null);", 1)[0] if "var TRAIN_PANE_KEY" in srv else ""
check("toggle JS present", bool(toggle_js))
check("toggle JS avoids let/const/arrow", not re.search(r"\b(let|const)\b|=>", toggle_js))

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
check("pill says Show training / Hide training", "'Show training'" in srv and "'Hide training'" in srv)
check("hidden running pill shows step, e.g. Show training (1/6)", "'Show training' + prog" in srv)
toggle_fn = srv.split("function toggleTrainMonitor() {", 1)[1].split("\n}", 1)[0]
check("toggle only changes display + localStorage", "fetch(" not in toggle_fn and "cancelTraining" not in toggle_fn and "idle" not in toggle_fn.lower(), toggle_fn)

# Phone tabs
for tid in ("phoneTabs", "tabChat", "tabTraining", "tabControls"):
    check("phone tab bar has %s" % tid, ('id="%s"' % tid) in srv)
check("tab bar shown only on phones", ".phonetabs { display: none; }" in style and ".phonetabs { display: flex;" in mobile)
check("phone tab remembered in localStorage", "localStorage.setItem(PHONE_TAB_KEY, tab)" in srv and "localStorage.getItem(PHONE_TAB_KEY)" in srv)
check("phone defaults to Chat tab", "return 'chat';" in srv.split("function storedPhoneTab()", 1)[1].split("\n}", 1)[0])
check("Chat tab hides status, toolbar, pickers, monitor", "body.phone-tab-chat .pills" in mobile and "body.phone-tab-chat #talkHead" in mobile and "body.phone-tab-chat #idxRow" in mobile)
check("yellow training banner hidden on phones", "#trainStrip { display: none !important; }" in mobile)
check("Training tab shows full monitor even if hidden on desktop", "body.phone-tab-training #trainMonitor.tm-collapsed { display: block !important;" in mobile)
check("Training tab scrolls the monitor", "body.phone-tab-training #trainMonitor" in mobile and "overflow-y: auto" in mobile.split("body.phone-tab-training #trainMonitor", 1)[1].split("}", 1)[0])
check("Training tab badge shows step", "tab.innerText = 'Training' + prog;" in srv)
check("Controls tab hides chat and input", "body.phone-tab-controls #chat, body.phone-tab-controls #sendRow { display: none !important; }" in mobile)
tab_fn = srv.split("function setPhoneTab(", 1)[1].split("\n}\n", 1)[0]
check("switching tabs never calls training APIs", "fetch(" not in tab_fn and "cancelTraining" not in tab_fn, tab_fn)
check("opening Chats/API keys/Review on phone goes to Controls tab", "phoneShowControlsForDrawer" in srv)
check("video cannot be squashed to 0 on short landscape screens", ".video { flex-shrink: 0; }" in style)
check("old phone Controls panel removed", "controlsPanel" not in srv and "phoneBar" not in srv)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
