#!/usr/bin/env python3
"""
Interactive command-line agent.
Compatible with Python 3.5+ (no f-strings).
Talk in plain text. Type quit or exit to leave.
"""
from __future__ import print_function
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

def simple_reply(text):
    t = text.lower().strip()
    if not t:
        return "Say something."
    if t in ("quit", "exit", "bye"):
        return "__QUIT__"
    if "status" in t or "what are you" in t:
        return "I am the agent OS, running in CLI mode."
    if t.startswith("goal ") or t.startswith("set goal "):
        parts = text.split(" ", 2)
        goal = parts[-1] if len(parts) > 1 else ""
        if save_mission(goal):
            return "Goal set: " + goal
        return "Could not save goal."
    if "help" in t:
        return "Commands: status | goal <text> | quit\nOr just type normally."
    current = load_mission() or "none"
    return "Heard: " + text + "\n(Goal currently: " + current + ")"

def main():
    print("Agent OS CLI")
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
