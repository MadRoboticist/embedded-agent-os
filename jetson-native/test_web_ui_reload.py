#!/usr/bin/env python3
"""Web UI lives in web_ui.html and is re-read from disk on every GET / (hot reload).

Proves that editing web_ui.html changes the GET / and GET /index.html responses
without restarting or reimporting agent_server, that no-cache headers are sent,
and that a missing file returns a safe fallback page.

Python 3.6 compatible. Stdlib only.
"""
import ast
import os
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="tx1_web_ui_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TEST_NO_EXIT"] = "1"

import agent_server  # noqa: E402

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


for fn in ("agent_server.py", "test_web_ui_reload.py"):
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

ui_path = os.path.join(HERE, "web_ui.html")
check("web_ui.html exists next to agent_server.py", os.path.isfile(ui_path))
check("load_web_ui reads the default path", agent_server.WEB_UI_PATH == ui_path, agent_server.WEB_UI_PATH)
ui = open(ui_path, encoding="utf-8").read()
check("web_ui.html is the full page", ui.startswith("<!DOCTYPE html>") and "</html>" in ui and "<script>" in ui)
srv_src = open(os.path.join(HERE, "agent_server.py")).read()
check("HTML string no longer embedded in agent_server.py", "id=\"phoneTabs\"" not in srv_src and "<style>" not in srv_src and "HTML = r" not in srv_src)
check("agent_server.HTML populated at import", isinstance(agent_server.HTML, str) and agent_server.HTML == ui)

# Work on a temp copy so the repo file is never modified.
tmp_ui = os.path.join(TMP, "web_ui.html")
shutil.copyfile(ui_path, tmp_ui)
orig_path = agent_server.WEB_UI_PATH
agent_server.WEB_UI_PATH = tmp_ui

server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
port = server.server_address[1]
th = threading.Thread(target=server.serve_forever)
th.daemon = True
th.start()


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=15) as resp:
        return resp.status, dict((k.lower(), v) for k, v in resp.headers.items()), resp.read().decode("utf-8")


try:
    st, hd, body = get("/")
    check("GET / returns 200", st == 200, st)
    check("GET / serves web_ui.html", body == ui)
    cc = hd.get("cache-control", "")
    check("GET / Cache-Control has no-store", "no-store" in cc, cc)
    check("GET / Cache-Control has no-cache, must-revalidate", "no-cache" in cc and "must-revalidate" in cc, cc)
    check("GET / Pragma no-cache", hd.get("pragma", "").lower() == "no-cache", hd.get("pragma"))
    check("GET / is HTML utf-8", "text/html" in hd.get("content-type", ""), hd.get("content-type"))

    # deleting branches on GitHub: only on the network at home
    asked, was = [], agent_server.update.delete_finished
    agent_server.update.delete_finished = lambda b: asked.append(b) or {"ok": True, "error": ""}

    def delete(**head):
        req = urllib.request.Request("http://127.0.0.1:%d/api/update" % port, b'{"action": "delete_finished", "branches": {"agent": {"x": "1"}}}',
                                     dict({"Content-Type": "application/json"}, **head))
        try:
            return urllib.request.urlopen(req, timeout=15).status
        except urllib.error.HTTPError as e:
            return e.code
    st = delete(**{agent_server.robolink.THROUGH: "1"})
    check("branches can't be deleted through Robolink", st == 403 and not asked, (st, asked))
    st = delete()
    check("but at home", st == 200 and asked == [{"agent": {"x": "1"}}], (st, asked))
    agent_server.update.delete_finished = was

    # Edit the file on disk while the server keeps running.
    marker = "<!-- hot-reload-marker-1 -->"
    with open(tmp_ui, "a", encoding="utf-8") as f:
        f.write("\n" + marker + "\n")
    st, hd, body = get("/")
    check("GET / picks up edited web_ui.html without restart", marker in body)
    check("GET / after edit still no-store", "no-store" in hd.get("cache-control", ""))

    marker2 = "<!-- hot-reload-marker-2 -->"
    with open(tmp_ui, "w", encoding="utf-8") as f:
        f.write("<!DOCTYPE html><html><body>" + marker2 + "</body></html>")
    st, hd, body2 = get("/index.html")
    check("GET /index.html serves web_ui.html", st == 200 and marker2 in body2, st)
    check("GET /index.html Cache-Control no-store", "no-store" in hd.get("cache-control", ""))
    check("GET /index.html Pragma no-cache", hd.get("pragma", "").lower() == "no-cache")
    st, hd, body = get("/?v=123")
    check("GET / with query string serves web_ui.html", marker2 in body)

    os.remove(tmp_ui)
    st, hd, body = get("/")
    check("missing web_ui.html returns 200 fallback", st == 200 and "web_ui.html" in body and "missing" in body.lower(), st)
    check("missing file fallback still no-store", "no-store" in hd.get("cache-control", ""))
    check("load_web_ui fallback on missing file", "missing" in agent_server.load_web_ui().lower())

    shutil.copyfile(ui_path, tmp_ui)
    st, hd, body = get("/")
    check("restored web_ui.html served again without restart", body == ui)
finally:
    server.shutdown()
    server.server_close()
    agent_server.WEB_UI_PATH = orig_path
    shutil.rmtree(TMP, ignore_errors=True)

check("repo web_ui.html untouched", open(ui_path, encoding="utf-8").read() == ui)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
