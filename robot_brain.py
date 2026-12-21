#!/usr/bin/env python3
"""
Agent for TX1 with monitor + keyboard + internet.
Understands natural language via Grok, executes with root.
No torch. No large libraries. Add sensors/motors later.
Python 3.5+. Run as root: python3 robot_brain.py
"""
from __future__ import print_function
import os, sys, time, json, subprocess, threading, re
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

def sh(cmd, timeout=60):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate(timeout=timeout)
        return p.returncode, (o + e).decode("utf-8", "ignore").strip()
    except subprocess.TimeoutExpired:
        p.kill()
        return 1, "timeout"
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

def ask_grok(prompt, system=None):
    key = get_key()
    if not key:
        return None
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    data = json.dumps({
        "model": os.environ.get("XAI_MODEL", "grok-4"),
        "messages": messages,
        "max_tokens": 600
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        resp = urlopen(req, timeout=40)
        return json.loads(resp.read().decode())["choices"][0]["message"]["content"]
    except Exception as e:
        return "Grok error: " + str(e)[:120]

def extract_commands(text):
    if not text:
        return []
    cmds = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("```"):
            continue
        line = re.sub(r'^[\$>]\s*', '', line)
        if line and not line.lower().startswith("agent"):
            cmds.append(line)
    return cmds[:8]

class Agent:
    def __init__(self):
        self.running = True
        self.history = []
        self.root = os.geteuid() == 0 if hasattr(os, "geteuid") else False

    def say(self, msg):
        print("agent>", msg)
        self.history.append("agent: " + msg)
        self.history = self.history[-40:]

    def understand_and_act(self, user_text):
        self.history.append("you: " + user_text)
        context = "\n".join(self.history[-10:])
        system = (
            "You are the agent running on a Jetson TX1 with root access, monitor, and keyboard. "
            "The user just typed a request. Reply with the shell commands needed to fulfill it, one per line. "
            "If no command is needed, reply with a short answer. "
            "You may change any file, install packages, write code, modify the system. "
            "Be concise."
        )
        prompt = "Recent context:\n" + context + "\n\nUser request: " + user_text
        reply = ask_grok(prompt, system)
        if not reply:
            self.say("No response from Grok. Is the key set?")
            return
        self.say(reply[:300])
        cmds = extract_commands(reply)
        if not cmds:
            return
        self.say("Executing " + str(len(cmds)) + " command(s)...")
        for cmd in cmds:
            self.say("$ " + cmd)
            code, out = sh(cmd)
            short = out[-200:] if out else "(no output)"
            self.say("  -> " + short)
            if code != 0:
                self.say("  (exit " + str(code) + ")")

    def status(self):
        code, out = sh("df -h / | tail -1")
        disk = out
        code, temp = sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null")
        t = str(int(temp)//1000) + "C" if temp.isdigit() else "?"
        self.say("root=%s  temp=%s" % (self.root, t))
        self.say("disk: " + disk)
        self.say("key: " + ("yes" if get_key() else "NO"))

    def run(self):
        self.say("TX1 agent ready. Root: " + str(self.root))
        self.say("Talk to me. Commands: status | quit")
        if not get_key():
            self.say("No API key. Put it in ~/.xai_key")
        while self.running:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not line:
                continue
            if line in ("q", "quit", "exit"):
                self.say("bye")
                break
            if line == "status":
                self.status()
                continue
            self.understand_and_act(line)

if __name__ == "__main__":
    Agent().run()
