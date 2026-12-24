#!/usr/bin/env python3
"""
Robot chat client. Keeps a conversation history tied to a robot ID
and sends it to Grok along with optional camera context.
"""
import os
import sys
import json
import time
import urllib.request

KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")
STATE_DIR = os.path.expanduser("~/ssd-weights/conversations")
ROBOT_ID = os.environ.get("ROBOT_ID", "tx1-agent-01")

def get_key():
    with open(KEY_PATH) as f:
        return f.read().strip()

def history_path():
    os.makedirs(STATE_DIR, exist_ok=True)
    return os.path.join(STATE_DIR, ROBOT_ID + ".json")

def load_history():
    p = history_path()
    if os.path.exists(p):
        with open(p) as f:
            return json.load(f)
    return []

def save_history(hist):
    with open(history_path(), "w") as f:
        json.dump(hist, f, indent=2)

def ask(user_text, camera_note=""):
    hist = load_history()
    system = (
        "You are the onboard assistant for robot %s. "
        "You can see through its camera and help it learn the environment. "
        "Keep replies short and practical." % ROBOT_ID
    )
    messages = [{"role": "system", "content": system}]
    messages.extend(hist[-10:])  # last 10 turns
    content = user_text
    if camera_note:
        content += "\n[Camera: %s]" % camera_note
    messages.append({"role": "user", "content": content})

    key = get_key()
    data = {
        "model": "grok-3",
        "messages": messages,
        "temperature": 0.3
    }
    req = urllib.request.Request(
        "https://api.x.ai/v1/chat/completions",
        data=json.dumps(data).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json"
        }
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        result = json.loads(resp.read().decode())
        reply = result["choices"][0]["message"]["content"]

    hist.append({"role": "user", "content": content})
    hist.append({"role": "assistant", "content": reply})
    save_history(hist)
    return reply

if __name__ == "__main__":
    text = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else "What do you see?"
    # stub camera note; later replace with real detection summary
    cam = "person and furniture visible"
    print(ask(text, cam))
