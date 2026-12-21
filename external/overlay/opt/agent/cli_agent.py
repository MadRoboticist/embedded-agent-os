#!/usr/bin/env python3
"""CLI agent — stdlib only, Python 3.5 safe, better API errors."""
from __future__ import print_function
import os
import sys
import time
import json
try:
    from urllib.request import Request, urlopen
    from urllib.error import URLError, HTTPError
except ImportError:
    from urllib2 import Request, urlopen, URLError, HTTPError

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
    model = os.environ.get("XAI_MODEL", "grok-2-latest")
    url = "https://api.x.ai/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": "You are Grok helping an embedded agent on a Jetson TX1. Be concise."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.3,
        "max_tokens": 512
    }
    data = json.dumps(payload).encode("utf-8")
    req = Request(url, data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        resp = urlopen(req, timeout=45)
        body = resp.read().decode("utf-8")
        return json.loads(body)["choices"][0]["message"]["content"]
    except HTTPError as e:
        try:
            err_body = e.read().decode("utf-8")
        except Exception:
            err_body = ""
        return "(API error " + str(e.code) + ": " + err_body[:300] + ")"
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
        return "Commands: status | goal <text> | quit. Other text goes to Grok."
    if t == "status":
        has = "yes" if os.environ.get("XAI_API_KEY") else "no"
        model = os.environ.get("XAI_MODEL", "grok-2-latest")
        return "Grok: " + has + " model=" + model + " goal=" + (load_mission() or "none")
    reply = ask_grok(text)
    if reply:
        return reply
    return "Heard: " + text + " (no API key)"

def main():
    print("Agent OS CLI")
    if os.environ.get("XAI_API_KEY"):
        print("Grok connected. Model: " + os.environ.get("XAI_MODEL", "grok-2-latest"))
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
