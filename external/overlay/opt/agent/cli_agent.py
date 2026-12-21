#!/usr/bin/env python3
"""
Proactive Agent OS CLI.
- Starts by integrating itself into the OS
- Can speak without being prompted
- Asks the user when it needs a decision
- Local actions + Grok fallback
"""
from __future__ import print_function
import os
import sys
import time
import json
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/agent-os")
sys.path.insert(0, "/opt/agent")

def say(msg):
    print("agent> " + msg)
    print("")

def ask_user(question):
    say(question)
    try:
        return input("you> ").strip()
    except (EOFError, KeyboardInterrupt):
        return ""

def load_mission():
    for p in ("/opt/agent-os/mission.json", "/opt/agent/mission.json", "mission.json"):
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return json.load(f).get("goal", "")
            except Exception:
                pass
    return ""

def save_mission(goal):
    mission = {"goal": goal, "mode": "cli", "created": time.time()}
    for p in ("/opt/agent-os/mission.json", "/opt/agent/mission.json", "mission.json"):
        try:
            d = os.path.dirname(p)
            if d and not os.path.exists(d):
                os.makedirs(d)
            with open(p, "w") as f:
                json.dump(mission, f, indent=2)
            return True
        except Exception:
            continue
    return False

def ask_grok(prompt):
    key = os.environ.get("XAI_API_KEY", "").strip()
    if not key:
        return None
    model = os.environ.get("XAI_MODEL", "grok-beta")
    url = "https://api.x.ai/v1/chat/completions"
    data = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": "You are Grok helping a self-improving agent OS integrate into a Jetson TX1. Be concise."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 300
    }).encode("utf-8")
    req = Request(url, data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        resp = urlopen(req, timeout=30)
        return json.loads(resp.read().decode("utf-8"))["choices"][0]["message"]["content"]
    except Exception:
        return None

def integrate():
    say("Starting OS integration...")
    missing = []
    for mod in ("os_hardware", "self_os"):
        try:
            __import__(mod)
            say(mod + " is available.")
        except Exception:
            missing.append(mod)
            say(mod + " is missing.")
    if missing:
        ans = ask_user("Some modules are missing (" + ", ".join(missing) + "). Continue anyway? (yes/no)")
        if ans.lower() not in ("y", "yes"):
            say("Stopping. Fix modules and restart.")
            return
    if not load_mission():
        goal = ask_user("What should my first goal be? (Enter to skip)")
        if goal:
            save_mission(goal)
            say("Goal saved: " + goal)
    say("Integration check done. I will ask when I need input.")
    say("Type help anytime.")

def handle(text):
    t = text.lower().strip()
    if t in ("quit", "exit", "bye"):
        return "__QUIT__"
    if t == "help":
        return "status | goal <text> | improve <file> <goal> | hw status | hw dtoverlay <n> | hw modprobe <m>"
    if t == "status":
        return "Goal: " + (load_mission() or "none") + " | Grok: " + ("yes" if os.environ.get("XAI_API_KEY") else "no")
    if t.startswith("goal "):
        g = text[5:].strip()
        return "Goal set: " + g if save_mission(g) else "Could not save."
    if t.startswith("improve "):
        parts = text.split(" ", 2)
        if len(parts) < 3:
            return "Usage: improve <file> <goal>"
        try:
            from self_os import SelfOS
            ok = SelfOS().request_improvement(parts[1], parts[2])
            return "Done." if ok else "Failed."
        except Exception as e:
            return "self_os: " + str(e)
    if t.startswith("hw "):
        try:
            from os_hardware import OSHardware
            hw = OSHardware()
            sub = text[3:].strip()
            if sub.lower() == "status":
                return str(hw.status())
            if sub.lower().startswith("dtoverlay "):
                return str(hw.add_dtoverlay(sub.split(" ", 1)[1]))
            if sub.lower().startswith("modprobe "):
                return str(hw.load_module(sub.split(" ", 1)[1]))
            return "hw status | dtoverlay <n> | modprobe <m>"
        except Exception as e:
            return "hw error: " + str(e)
    g = ask_grok(text)
    return g if g else "No local answer and Grok unavailable."

def main():
    print("Agent OS — proactive CLI")
    print("")
    integrate()
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        if not line:
            continue
        reply = handle(line)
        if reply == "__QUIT__":
            say("Bye.")
            break
        say(reply)

if __name__ == "__main__":
    main()
