#!/usr/bin/env python3
"""
Local self-improving Agent OS CLI.
Uses local modules first. Calls Grok only when needed.
Python 3.5+ stdlib safe.
"""
from __future__ import print_function
import os
import sys
import time
import json
try:
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
except ImportError:
    from urllib2 import Request, urlopen, HTTPError

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/agent-os")
sys.path.insert(0, "/opt/agent")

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
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are Grok assisting a local self-improving agent OS on a Jetson TX1. Give short, actionable answers."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 400
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        resp = urlopen(req, timeout=40)
        body = json.loads(resp.read().decode("utf-8"))
        return body["choices"][0]["message"]["content"]
    except Exception:
        return None

def local_status():
    lines = ["Agent OS local status", "Goal: " + (load_mission() or "none")]
    for name in ("os_hardware", "self_os", "hardware.interface"):
        try:
            __import__(name)
            lines.append(name + ": available")
        except Exception:
            lines.append(name + ": not loaded")
    lines.append("Grok key: " + ("yes" if os.environ.get("XAI_API_KEY") else "no"))
    return "\n".join(lines)

def handle_local(text):
    t = text.lower().strip()
    if t in ("quit", "exit", "bye"):
        return "__QUIT__"
    if t == "help":
        return (
            "Local commands:\n"
            "  status\n"
            "  goal <text>\n"
            "  improve <file> <goal>\n"
            "  hw status | hw dtoverlay <name> | hw modprobe <mod>\n"
            "  ask <question>\n"
            "  quit"
        )
    if t == "status":
        return local_status()
    if t.startswith("goal "):
        goal = text[5:].strip()
        if save_mission(goal):
            return "Goal set: " + goal
        return "Could not save goal."
    if t.startswith("improve "):
        parts = text.split(" ", 2)
        if len(parts) < 3:
            return "Usage: improve <file> <goal>"
        try:
            from self_os import SelfOS
            ok = SelfOS().request_improvement(parts[1], parts[2])
            return "Improvement applied." if ok else "Improvement failed."
        except Exception as e:
            return "self_os error: " + str(e)
    if t.startswith("hw "):
        try:
            from os_hardware import OSHardware
            hw = OSHardware()
            sub = t[3:].strip()
            if sub == "status":
                return str(hw.status())
            if sub.startswith("dtoverlay "):
                return str(hw.add_dtoverlay(sub.split(" ", 1)[1]))
            if sub.startswith("modprobe "):
                return str(hw.load_module(sub.split(" ", 1)[1]))
            return "hw commands: status | dtoverlay <n> | modprobe <m>"
        except Exception as e:
            return "os_hardware error: " + str(e)
    if t.startswith("ask "):
        ans = ask_grok(text[4:].strip())
        return ans if ans else "Grok unavailable."
    return None

def main():
    print("Agent OS CLI (local first)")
    print("Type 'help' for commands.")
    print("")
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        line = line.strip()
        if not line:
            continue
        reply = handle_local(line)
        if reply == "__QUIT__":
            print("Bye.")
            break
        if reply is None:
            reply = "Unknown command. Type 'help'."
        print("agent> " + reply)
        print("")

if __name__ == "__main__":
    main()
