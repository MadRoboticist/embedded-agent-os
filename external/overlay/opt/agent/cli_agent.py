#!/usr/bin/env python3
"""
Interactive command-line agent.
Talk to it in plain text. Type 'quit' or 'exit' to leave.
"""
import sys
import time
from pathlib import Path

def load_mission():
    p = Path("/opt/agent-os/mission.json")
    if not p.exists():
        p = Path("/opt/agent/mission.json")
    if p.exists():
        import json
        return json.loads(p.read_text()).get("goal", "")
    return ""

def simple_reply(text: str) -> str:
    t = text.lower().strip()
    if not t:
        return "Say something."
    if t in ("quit", "exit", "bye"):
        return "__QUIT__"
    if "status" in t or "what are you" in t:
        return "I am the agent OS, running in CLI mode. I can take goals and observe hardware when drivers are present."
    if t.startswith("goal ") or t.startswith("set goal "):
        goal = text.split(" ", 2)[-1]
        mission = {"goal": goal, "mode": "cli", "created": time.time()}
        for p in [Path("/opt/agent-os/mission.json"), Path("/opt/agent/mission.json")]:
            try:
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(__import__("json").dumps(mission, indent=2))
                return f"Goal set: {goal}"
            except Exception:
                continue
        return "Could not save goal."
    if "help" in t:
        return "Commands: status | goal <text> | quit\nOr just talk — I'll respond simply until the full model is loaded."
    return f"Heard: {text}\n(Full model reply would go here. Goal currently: {load_mission() or 'none'})"

def main():
    print("Agent OS CLI")
    print("Type plain text. 'help' for commands, 'quit' to exit.\n")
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
        print(f"agent> {reply}\n")

if __name__ == "__main__":
    main()
