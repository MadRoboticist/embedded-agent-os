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
