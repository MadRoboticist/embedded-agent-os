#!/usr/bin/env python3
"""
One-file agent for the TX1.
Local decisions, rewrites its own behavior file.
Python 3.5+. Run: python3 agent.py
"""
from __future__ import print_function
import os, sys, time, json, subprocess

HOME = "/opt/agent-os"
try:
    os.makedirs(HOME)
except Exception:
    pass
BEHAVIOR = HOME + "/behavior.py"
STATE = HOME + "/state.json"

def sh(cmd):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate()
        return (o + e).decode("utf-8", "ignore").strip()
    except Exception:
        return ""

def observe():
    d = {}
    try:
        d["temp"] = int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
    except Exception:
        d["temp"] = -1
    ips = sh("hostname -I").split()
    d["ip"] = ips[0] if ips else "?"
    return d

def load_behavior():
    if not os.path.exists(BEHAVIOR):
        open(BEHAVIOR, "w").write("def act(obs):\n    return 'monitor'\n")
    if HOME not in sys.path:
        sys.path.insert(0, HOME)
    if "behavior" in sys.modules:
        del sys.modules["behavior"]
    import behavior
    return behavior

def save_state(st):
    json.dump(st, open(STATE, "w"))

def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            pass
    return {"gen": 0, "rewrites": 0}

def rewrite(temp):
    thresh = 55 if temp > 60 else 50
    code = "def act(obs):\n    t = obs.get('temp', 0)\n    if t > %d:\n        return 'throttle'\n    return 'monitor'\n" % thresh
    open(BEHAVIOR, "w").write(code)
    return thresh

def main():
    print("Agent running. Files in", HOME)
    print("Ctrl-C to stop.")
    st = load_state()
    beh = load_behavior()
    while True:
        obs = observe()
        action = beh.act(obs)
        st["gen"] += 1
        note = ""
        if st["gen"] % 8 == 0:
            thresh = rewrite(obs["temp"])
            st["rewrites"] += 1
            beh = load_behavior()
            note = "rewrote (thresh %d)" % thresh
        save_state(st)
        print("%s gen=%d temp=%s ip=%s action=%s rewrites=%d %s" % (
            time.strftime("%H:%M:%S"), st["gen"], obs["temp"], obs["ip"], action, st["rewrites"], note))
        time.sleep(1)

if __name__ == "__main__":
    main()
