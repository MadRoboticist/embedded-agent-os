#!/usr/bin/env python3
from __future__ import print_function
import os
import sys
import time
import json

def load_mission():
    paths = ["/opt/agent-os/mission.json", "/opt/agent/mission.json", "mission.json"]
    for p in paths:
        if os.path.exists(p):
            try:
                with open(p) as f:
                    return json.load(f).get("goal", "")
            except Exception:
                pass
    return ""

def save_mission(goal):
    mission = {"goal": goal, "mode": "cli", "created": time.time()}
    paths = ["/opt/agent-os/mission.json", "/opt/agent/mission.json", "mission.json"]
    for p in paths:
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
    key = os.environ.get("XAI_API_KEY", "")
    if not key:
        return None
    try:
        import requests
    except ImportError:
        return "(requests not installed — run: pip3 install requests)"
    try:
        url = "https://api.x.ai/v1/chat/completions"
        headers = {
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json"
        }
        data = {
            "model": "grok-4",
            "messages": [
                {"role": "system", "content": "You are Grok helping an embedded agent on a Jetson TX1. Be concise."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.3,
            "max_tokens": 512
        }
        resp = requests.post(url, headers=headers, json=data, timeout=45)
        resp.raise_for_status()
        return resp.json()["choices"][0]["message"]["content"]
    except Exception as e:
        return "(Grok call failed: " + str(e) + ")"

def simple_reply(text):
    t = text.lower().strip()
    if not t:
        return "Say something."
    if t in ("quit", "exit", "bye"):
        return "__QUIT__"
    if t.startswith("goal "):
        goal = text[5:].strip()
        if save_mission(goal):
            return "Goal set: " + goal
        return "Could not save goal."
    if t == "help":
        return "Commands: status | goal <text> | quit. Other text goes to Grok if key is set."
    if t == "status":
        has_key = "yes" if os.environ.get("XAI_API_KEY") else "no"
        return "Grok connected: " + has_key + ". Goal: " + (load_mission() or "none")
    grok = ask_grok(text)
    if grok:
        return grok
    return "Heard: " + text + " (no API key or Grok unavailable)"

def main():
    print("Agent OS CLI")
    if os.environ.get("XAI_API_KEY"):
        print("Grok connected.")
    else:
        print("No XAI_API_KEY set.")
    print("Type text. help / status / goal ... / quit")
    print("")
    while True:
        try:
            line = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print("")
            print("Bye.")
            break
        line = line.strip()
        reply = simple_reply(line)
        if reply == "__QUIT__":
            print("Bye.")
            break
        print("agent> " + reply)
        print("")

if __name__ == "__main__":
    main()
