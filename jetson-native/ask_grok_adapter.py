#!/usr/bin/env python3
"""
Ask Grok for a small weight adapter / update and register it in the index.
Reads key from ~/.config/agent/xai_key
"""
import os
import sys
import json
import urllib.request

KEY_PATH = os.path.expanduser("~/.config/agent/xai_key")
INDEX_ROOT = os.path.expanduser("~/ssd-weights")
INDEX_FILE = os.path.join(INDEX_ROOT, "index.json")

def get_key():
    if not os.path.exists(KEY_PATH):
        print("No key at", KEY_PATH)
        sys.exit(1)
    with open(KEY_PATH) as f:
        return f.read().strip()

def ask_grok(prompt):
    key = get_key()
    url = "https://api.x.ai/v1/chat/completions"
    data = {
        "model": "grok-3",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(data).encode(),
        headers={
            "Authorization": "Bearer " + key,
            "Content-Type": "application/json"
        }
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            result = json.loads(resp.read().decode())
            return result["choices"][0]["message"]["content"]
    except Exception as e:
        print("API error:", e)
        return None

def register_adapter(name, content):
    os.makedirs(INDEX_ROOT, exist_ok=True)
    path = os.path.join(INDEX_ROOT, name + ".txt")
    with open(path, "w") as f:
        f.write(content)
    # update index
    if os.path.exists(INDEX_FILE):
        with open(INDEX_FILE) as f:
            data = json.load(f)
    else:
        data = {"adapters": [], "active": None}
    data["adapters"].append({"name": name, "path": path, "description": "from Grok"})
    with open(INDEX_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print("Registered:", path)

if __name__ == "__main__":
    prompt = " "
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
    else:
        prompt = "Describe a tiny adapter that would help a robot recognize a chair in a room."
    print("Asking Grok...")
    reply = ask_grok(prompt)
    if reply:
        print(reply[:500])
        register_adapter("grok-adapter-1", reply)
    else:
        print("No reply")
