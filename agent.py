#!/usr/bin/env python3
"""
Agent that can ask Grok for help and try to get torch working.
Python 3.5+. Run: python3 agent.py
"""
from __future__ import print_function
import os, sys, time, json, subprocess
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

def sh(cmd):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate()
        text = (o + e).decode("utf-8", "ignore")
        return p.returncode, text.strip()
    except Exception as ex:
        return 1, str(ex)

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k:
        return k
    p = os.path.expanduser("~/.xai_key")
    if os.path.exists(p):
        return open(p).read().strip()
    return ""

def ask_grok(prompt):
    key = get_key()
    if not key:
        return "No API key. Put it in ~/.xai_key"
    model = os.environ.get("XAI_MODEL", "grok-4")
    data = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "Help get Jetson TX1 Ubuntu Python 3.5 working. Short commands."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 400
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        resp = urlopen(req, timeout=30)
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]
    except Exception as e:
        return "Grok error: " + str(e)[:150]

def torch_status():
    code, out = sh("python3 -c 'import torch; print(torch.__version__)'")
    if code == 0:
        return "torch ok: " + out.split("\n")[-1]
    return "torch missing"

class Agent:
    def __init__(self):
        self.running = True

    def say(self, msg):
        print("agent>", msg)

    def handle(self, line):
        line = line.strip()
        if not line:
            return
        low = line.lower()
        if low in ("quit", "exit", "q"):
            self.running = False
            self.say("bye")
            return
        if low == "status":
            self.say(torch_status())
            self.say("key: " + ("yes" if get_key() else "no"))
            return
        if low in ("fix torch", "install torch", "get torch"):
            self.say("Asking Grok...")
            self.say(ask_grok("Python 3.5 Jetson TX1. pip broken. How to install torch? Exact commands."))
            self.say("Trying install...")
            code, out = sh("python3 -m pip install --user 'pip<21' 2>&1 | tail -3")
            self.say(out[-150:])
            code, out = sh("python3 -m pip install --user torch==1.7.1 2>&1 | tail -5")
            self.say(out[-200:])
            self.say(torch_status())
            return
        if low.startswith("ask "):
            self.say(ask_grok(line[4:]))
            return
        if low.startswith("run "):
            code, out = sh(line[4:])
            self.say(out[-400:] if out else "(no output)")
            return
        self.say(ask_grok(line))

    def run(self):
        self.say("ready. status | fix torch | ask ... | run ... | quit")
        self.say(torch_status())
        while self.running:
            try:
                line = input("you> ")
            except (EOFError, KeyboardInterrupt):
                break
            self.handle(line)

if __name__ == "__main__":
    Agent().run()
