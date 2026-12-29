#!/usr/bin/env python3
"""Starts the agent as run.sh does, in an empty folder, and looks whether it comes up and stays up. The other tests only start parts of it,
and a mistake in main() made every update to a version fall back. No robot, no cameras, no internet needed.

START_S: how many seconds it has to stay up, 25 if not given."""
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
STAY = float(os.environ.get("START_S", "25"))
failed = 0


def check(name, ok, info=""):
    global failed
    if not ok:
        failed += 1
        print("FAIL %s %s" % (name, info))


root = tempfile.mkdtemp()
s = socket.socket()
s.bind(("127.0.0.1", 0))
port = s.getsockname()[1]
s.close()
env = dict(os.environ, AGENT_WEIGHTS_ROOT=os.path.join(root, "data"), HOME=root, PYTHONIOENCODING="utf8")
os.makedirs(env["AGENT_WEIGHTS_ROOT"])
code = "import sys; sys.argv = ['agent_server.py']; import agent_server; agent_server.PORT = %d; agent_server.main()" % port
log = open(os.path.join(root, "log"), "w+")
p = subprocess.Popen([sys.executable, "-u", "-W", "ignore", "-c", code], cwd=HERE, env=env, stdout=log, stderr=subprocess.STDOUT)


def said():
    log.flush()
    with open(log.name, errors="replace") as f:
        return f.read()


def get(path):
    with urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10) as r:
        return r.read()


try:
    begin, up = time.time(), False
    while time.time() - begin < 60 and p.poll() is None and not up:
        time.sleep(0.5)
        try:
            up = b"<html" in get("/")
        except (OSError, IOError):
            pass
    check("it comes up", up, said()[-1500:])
    if up:
        for path in ("/api/sensors", "/api/awareness", "/api/update", "/api/status"):
            try:
                check(path, isinstance(json.loads(get(path).decode("utf-8")), dict))
            except Exception as e:
                check(path, False, repr(e))
        end = time.time() + STAY
        while time.time() < end and p.poll() is None:
            time.sleep(0.5)
        check("and stays up", p.poll() is None, said()[-1500:])
        check("without an error", "Traceback" not in said(), said()[-1500:])
finally:
    if p.poll() is None:
        p.terminate()
        try:
            p.wait(20)
        except subprocess.TimeoutExpired:
            p.kill()
print("failed: %d" % failed)
sys.exit(1 if failed else 0)
