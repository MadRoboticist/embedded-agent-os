#!/usr/bin/env python3
"""
Interactive CLI agent that can talk to Grok when XAI_API_KEY is set.
Compatible with Python 3.5+.
"""
from __future__ import print_function
import os
import sys
import time
import json
from pathlib import Path

def load_mission():
    for p in [Path("/opt/agent-os/mission.json"), Path("/opt/agent/mission.json")]:
        if p.exists():
            try:
                return json.loads(p.read_text()).get("goal", "")
            except Exception:
                pass
    return ""

def save_mission(goal):
    mission = {"goal": goal, "mode": "cli", "created": time.time()}
    for p in [Path("/opt/agent-os/mission.json"), Path("/opt/agent/mission.json"), Path("mission.json")]:
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(json.dumps(mission, indent=2))
            return True
        except Exception:
            continue
    return False

def ask_grok(prompt):
    key = os.getenv("XAI_API_KEY")
    if not key:
        return None
    try:
        import requests
        resp = requests.post(
            "https://api.x.ai/v1/chat/completions",
            headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
            json={
                "model": "grok-4",
                "messages": [
                    {"role": "system", "content": "You are Grok helping an embedded agent OS on a Jetson TX1. Be concise and practical."},
                    {"role": "user", "content": prompt}
                ],
                "temperature": 0.3,
                "max_tokens": 512
            },
            timeout=45
        )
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
    if t.startswith("goal ") or t.startswith("set goal "):
        parts = text.split(" ", 2)
        goal = parts[-1] if len(parts) > 1 else ""
        if save_mission(goal):
            return "Goal set: " + goal
        return "Could not save goal."
    if "help" in t:
        return "Commands: status | goal <text> | quit\nAnything else is sent to Grok if XAI_API_KEY is set."
    if "status" in t:
        grok = "yes" if os.getenv("XAI_API_KEY") else "no"
        return "CLI agent running. Grok connected: " + grok + ". Goal: " + (load_mission() or "none")
    grok_reply = ask_grok(text)
    if grok_reply:
        return grok_reply
    current = load_mission() or "none"
    return "Heard: " + text + "\n(No XAI_API_KEY set — local reply only. Goal: " + current + ")"

def main():
    print("Agent OS CLI")
    if os.getenv("XAI_API_KEY"):
        print("Grok connected.")
    else:
        print("No XAI_API_KEY — local replies only.")
    print("Type plain text. 'help' for commands, 'quit' to exit.")
    print("")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye.")
            break
        reply = simple_reply(line)
        if reply == "__QUIT__":
            print("Bye.")
            break
        print("agent> " + reply)
        print("")

if __name__ == "__main__":
    main()
