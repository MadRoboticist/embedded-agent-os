#!/usr/bin/env python3
"""
Agent that asks Grok, extracts commands, and runs them.
Python 3.5+. Run: python3 agent.py
"""
from __future__ import print_function
import os, sys, time, json, subprocess, threading, re
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

def sh(cmd):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate()
        return p.returncode, (o + e).decode("utf-8", "ignore").strip()
    except Exception as ex:
        return 1, str(ex)

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k: return k
    p = os.path.expanduser("~/.xai_key")
    return open(p).read().strip() if os.path.exists(p) else ""

def ask_grok(prompt):
    key = get_key()
    if not key:
        return None
    data = json.dumps({
        "model": os.environ.get("XAI_MODEL", "grok-4"),
        "messages": [
            {"role": "system", "content": "Reply with shell commands only, one per line."},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 300
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        return json.loads(urlopen(req, timeout=25).read().decode())["choices"][0]["message"]["content"]
    except Exception:
        return None

def extract_commands(text):
    if not text:
        return []
    cmds = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        line = re.sub(r'^[\$>]\s*', '', line)
        if line:
            cmds.append(line)
    return cmds[:5]

def torch_ok():
    c, _ = sh("python3 -c 'import torch'")
    return c == 0

class Agent:
    def __init__(self):
        self.running = True
        self.goal = "install torch"

    def say(self, msg):
        print(time.strftime("%H:%M:%S"), msg)

    def act_on_goal(self):
        while self.running:
            if "torch" in self.goal.lower() and not torch_ok():
                self.say("Torch missing. Asking Grok...")
                reply = ask_grok("Install PyTorch on Jetson TX1 Python 3.5. Commands only.")
                if not reply:
                    self.say("No Grok reply")
                    time.sleep(15)
                    continue
                self.say("Got: " + reply[:120].replace("\n", " | "))
                for cmd in extract_commands(reply):
                    self.say("Run: " + cmd)
                    code, out = sh(cmd)
                    self.say("  " + (out[-100:] if out else "done"))
                self.say("Torch now: " + ("yes" if torch_ok() else "no"))
            else:
                c, temp = sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null")
                t = str(int(temp)//1000) if temp.isdigit() else "?"
                self.say("temp=%s torch=%s" % (t, "yes" if torch_ok() else "no"))
            time.sleep(12)

    def cli(self):
        self.say("Started. Goal: " + self.goal)
        self.say("status | goal <text> | quit")
        while self.running:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.running = False
                break
            if line in ("q", "quit"):
                self.running = False
                break
            if line == "status":
                self.say("goal=%s torch=%s" % (self.goal, "yes" if torch_ok() else "no"))
            elif line.startswith("goal "):
                self.goal = line[5:].strip()
                self.say("Goal: " + self.goal)

    def run(self):
        threading.Thread(target=self.act_on_goal).start()
        self.cli()

if __name__ == "__main__":
    Agent().run()
