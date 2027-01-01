#!/usr/bin/env python3
"""Checking for updates from the page: short requests, and always an answer with a reason. Local git only."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

T = tempfile.mkdtemp(prefix="updcheck-")
os.environ.update(AGENT_WEIGHTS_ROOT=os.path.join(T, "weights"), AGENT_SPEECH="0",
                  GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import update
import agent_server

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def sh(cmd, cwd=T):
    return subprocess.check_output(cmd, cwd=cwd, env=os.environ, stderr=subprocess.STDOUT, shell=True).decode().strip()


sh("git init -q --bare origin.git && git clone -q origin.git dev")
dev = os.path.join(T, "dev")
sh("git checkout -qb main && git commit -q --allow-empty -m one && git branch finished && git checkout -qb open && git commit -q --allow-empty -m open && git checkout -q main", dev)
sh("git commit -q --allow-empty -m two && git branch -f finished && git commit -q --allow-empty -m three && git push -q origin main finished open", dev)
sh("git clone -q -b main origin.git robot")
robot = os.path.join(T, "robot")
update.REPO, update.BASE = robot, os.path.join(T, "no-base")
agent_server.robot_service.SERVICE = None


class Xbox(object):
    def firmware(self, stat, pad):
        return ""


agent_server.xbox_link.LINK = Xbox()
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = "http://127.0.0.1:%d" % server.server_address[1]


def ask(data=None, check_id=None):
    if data is not None:
        req = urllib.request.Request(base + "/api/update", data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    else:
        req = base + "/api/update" + ("?check=" + check_id if check_id is not None else "")
    try:
        return json.loads(urllib.request.urlopen(req, timeout=10).read().decode())
    except Exception as e:
        return {"dropped": repr(e)}


def done(first, timeout=10):
    end = time.time() + timeout
    s = first
    while s.get("checking") and time.time() < end:
        time.sleep(0.05)
        s = ask(check_id=s["checking"])
    return s


real_git = update.git
real_status = update.status
try:
    s = done(ask({"action": "check", "later": True}))
    check("a check gives the version, branches and finished branches", s.get("ok") and s.get("branch") == "main"
          and s.get("branches") == ["main", "finished", "open"] and list(s.get("finished", {})) == ["finished"], s)

    gate = threading.Event()

    def slow(*a, **kw):
        if a and a[0] == "fetch":
            gate.wait(5)
        return real_git(*a, **kw)

    update.git = slow
    t = time.time()
    first = ask({"action": "check", "later": True})
    check("a slow check answers at once", first.get("checking") and time.time() - t < 2, first)
    again = ask({"action": "check", "later": True})
    check("a second click follows the same check", again.get("checking") == first.get("checking"), (first, again))
    check("it says it is still checking", ask(check_id=first.get("checking", "")).get("checking") == first.get("checking"))
    gate.set()
    s = done(first)
    check("and the result comes when it is ready", s.get("ok") and list(s.get("finished", {})) == ["finished"], s)
    update.git = real_git

    s = ask({"action": "check"})
    check("a page that waits for the answer still gets it", s.get("ok") and "finished" in s, s)
    s = done(ask({"action": "look", "later": True}))
    check("looking at what is known works too", s.get("ok") and s.get("branch") == "main", s)

    def broken(*a, **kw):
        raise RuntimeError("broken for the test")

    update.status = broken
    s = done(ask({"action": "check", "later": True}))
    check("an error is answered with a reason", s.get("ok") is False and "RuntimeError" in s.get("check_error", ""), s)
    s = ask({"action": "check"})
    check("also when the request waits", "RuntimeError" in s.get("check_error", ""), s)
    update.status = real_status

    update.CHECK_S = 1.0
    update._FETCHING.acquire()
    try:
        t = time.time()
        s = done(ask({"action": "check", "later": True}))
        check("waiting for another look ends in time", "took longer than 1 seconds" in s.get("check_error", "") and time.time() - t < 4, s)
    finally:
        update._FETCHING.release()

    fake = os.path.join(T, "fakebin")
    os.makedirs(fake)
    with open(os.path.join(fake, "git"), "w") as f:
        f.write("#!/bin/sh\nsleep 30\n")
    os.chmod(os.path.join(fake, "git"), 0o755)
    env = update.ENV
    update.ENV = dict(env, PATH=fake + os.pathsep + env.get("PATH", ""))
    try:
        t = time.time()
        s = done(ask({"action": "check", "later": True}))
        check("a hanging git and its child are stopped", "took longer than 1 seconds" in s.get("check_error", "") and time.time() - t < 4, s)
    finally:
        update.ENV = env
    check("the lock is free after a timeout", update._FETCHING.acquire(False))
    update._FETCHING.release()
    update.CHECK_S = 90.0

    def late(*a, **kw):
        if a and a[0] == "rev-list" and "--parents" in a:
            raise update.CheckLate()
        return real_git(*a, **kw)

    update.git = late
    s = done(ask({"action": "check", "later": True}))
    check("a timeout while finding finished branches offers none", s.get("check_error") and not update.FINISHED.get(robot), s)
    update.git = real_git

    from http.server import BaseHTTPRequestHandler
    api = {"pulls": {}, "calls": [], "fail": None, "delay": 0}

    class API(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            from urllib.parse import urlsplit, parse_qs
            u = urlsplit(self.path)
            api["calls"].append(self.path)
            if api["delay"]:
                time.sleep(api["delay"])
            if api["fail"]:
                self.send_response(api["fail"]); self.send_header("Content-Length", "0"); self.end_headers()
                return
            name = u.path.split("/")[2] + "/" + u.path.split("/")[3]
            page = int(parse_qs(u.query).get("page", ["1"])[0])
            pulls = api["pulls"].get(name, [])
            body = json.dumps(pulls[(page - 1) * 100:page * 100]).encode()
            try:
                self.send_response(200); self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                pass

    pr = lambda base, state="open": {"state": state, "base": {"ref": base}}
    sh("git checkout -qb side main && git commit -q --allow-empty -m side && git checkout -qb stacked && git commit -q --allow-empty -m stacked && git checkout -q main && git merge -q --no-ff -m side-merged side && git push -q origin main side stacked", dev)
    sh("git checkout -qb second && git commit -q --allow-empty -m second && git checkout -q main && git merge -q --no-ff -m second-merged second && git push -q origin main second", dev)
    sh("git push -q origin main:new-branch", dev)
    sh("git fetch -q && git checkout -q -b second origin/second", robot)
    sh("git clone -q -b main origin.git basetest")
    basetest = os.path.join(T, "basetest")

    for url, want in (("https://github.com/me/agent.git", ("me/agent", None)),
                      ("git@github.com:me/base.git", ("me/base", None)),
                      ("ssh://git@ssh.github.com:443/me/base.git", ("me/base", None)),
                      ("https://user:secret@github.com/me/agent.git", ("me/agent", "secret")),
                      ("https://example.com/me/agent.git", None), (os.path.join(T, "origin.git"), None)):
        check("GitHub address " + url.replace("secret", "***"), update.github_name(url) == want, update.github_name(url))

    api_server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), API)
    threading.Thread(target=api_server.serve_forever, daemon=True).start()
    saved = (update.GITHUB_API, update.github_repos, update.github_credential, update.PULLS_S, update.BASE)
    saved_tokens = dict((k, os.environ.pop(k)) for k in ("GITHUB_TOKEN", "GH_TOKEN") if k in os.environ)
    try:
        update.GITHUB_API = "http://127.0.0.1:%d" % api_server.server_address[1]
        update.github_repos = lambda repo: {("me/base" if repo == basetest else "me/agent"): None}
        update.github_credential = lambda repo, timeout: None
        update.BASE = basetest
        api["pulls"] = {"me/agent": [pr("main"), pr("side", "closed")], "me/base": []}
        del api["calls"][:]
        s = ask({"action": "check"})
        check("a finished branch goes although unfinished work starts from it", not s.get("check_error")
              and "side" in s.get("finished", {}) and not s.get("finished_note"), s)
        check("main, the current branch, new and unfinished ones stay", not ({"main", "second", "new-branch", "stacked", "open"} & set(s.get("finished", {}))), s)
        check("one request for each repository", sorted(c.split("?")[0] for c in api["calls"]) ==
              ["/repos/me/agent/pulls", "/repos/me/base/pulls"] and all("state=open" in c for c in api["calls"]), api["calls"])

        api["pulls"] = {"me/agent": [pr("main")], "me/base": [pr("side")]}
        s = ask({"action": "check"})
        check("an open pull request keeps its base in the robot base", "side" not in s.get("base", {}).get("finished", {})
              and "second" in s.get("base", {}).get("finished", {}) and "side" in s.get("finished", {}), s)

        api["pulls"] = {"me/agent": [pr("main")] * 100 + [pr("side")], "me/base": []}
        del api["calls"][:]
        s = ask({"action": "check"})
        check("also on a second page", "side" not in s.get("finished", {}) and
              any("me/agent" in c and "page=2" in c for c in api["calls"]), (api["calls"], s))
        r = update.delete_finished({"agent": {"side": sh("git rev-parse side", dev)}})
        check("and deleting it is refused", not r["ok"] and "side" in sh("git ls-remote --heads origin side", dev), r)

        api["pulls"] = {"me/agent": [], "me/base": []}
        api["fail"] = 403
        s = ask({"action": "check"})
        check("when GitHub doesn't say, branches that other work starts from stay, with a note", not s.get("check_error")
              and "side" not in s.get("finished", {}) and "could not be checked" in s.get("finished_note", "")
              and "could not be checked" in s.get("base", {}).get("finished_note", ""), s)
        r = update.delete_finished({"agent": {"side": sh("git rev-parse side", dev)}})
        check("and they are not deleted then", not r["ok"] and "side" in sh("git ls-remote --heads origin side", dev), r)

        api["fail"] = None
        api["delay"] = 1.0
        update.PULLS_S = 0.2
        t = time.time()
        got = update.open_pull_bases(robot)
        check("a GitHub that doesn't answer is given up in time", got is None and time.time() - t < 0.9, time.time() - t)
        api["delay"] = 0
        update.PULLS_S = saved[3]
        time.sleep(1.1)
        s = ask({"action": "check"})
        check("the note goes when GitHub answers again", not s.get("finished_note") and "side" in s.get("finished", {}), s)
    finally:
        update.GITHUB_API, update.github_repos, update.github_credential, update.PULLS_S, update.BASE = saved
        os.environ.update(saved_tokens)
        sh("git checkout -q main", robot)
        api_server.shutdown()
        api_server.server_close()

    sh("git remote set-url origin /nowhere/origin.git", robot)
    s = done(ask({"action": "check", "later": True}))
    check("when GitHub can't be reached the answer says so", s.get("error") and not s.get("finished"), s)
    sh("git remote set-url origin " + os.path.join(T, "origin.git"), robot)

    s = ask(check_id="unknown")
    check("an unknown check is answered with a reason", "no longer has this check" in s.get("check_error", ""), s)
    s = ask()
    check("the usual status still works", s.get("ok") and s.get("branch") == "main", s)
finally:
    server.shutdown()
    server.server_close()
    shutil.rmtree(T, ignore_errors=True)

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
