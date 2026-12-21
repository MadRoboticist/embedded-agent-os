#!/usr/bin/env python3
"""
Self-improving agent. Python 3.5+.
Rewrites its own policy module, reloads it, and uses the new behavior.
"""
from __future__ import print_function
import os
import sys
import time
import json

AGENT = "/opt/agent-os"
POLICY = AGENT + "/policy.py"
STATE = AGENT + "/improver_state.json"

try:
    os.makedirs(AGENT)
except Exception:
    pass

SEED = '''
def decide(obs):
    if obs.get("temp", 0) > 50:
        return "cool"
    return "sense"

def describe():
    return "seed policy"
'''

def write_policy(code):
    open(POLICY, "w").write(code)
    if "policy" in sys.modules:
        del sys.modules["policy"]
    if AGENT not in sys.path:
        sys.path.insert(0, AGENT)
    import policy
    return policy

def load_policy():
    if not os.path.exists(POLICY):
        open(POLICY, "w").write(SEED)
    if AGENT not in sys.path:
        sys.path.insert(0, AGENT)
    if "policy" in sys.modules:
        del sys.modules["policy"]
    import policy
    return policy

def observe():
    d = {"temp": 40}
    try:
        t = int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
        d["temp"] = t
    except Exception:
        pass
    return d

def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            pass
    return {"generation": 0, "rewrites": 0, "last_action": ""}

def save_state(st):
    json.dump(st, open(STATE, "w"), indent=2)

def improve(obs, st):
    temp = obs.get("temp", 40)
    thresh = 45 if temp > 55 else 50
    code = "def decide(obs):\n"
    code += "    t = obs.get('temp', 0)\n"
    code += "    if t > %d:\n" % thresh
    code += "        return 'cool'\n"
    code += "    if t < 35:\n"
    code += "        return 'warm'\n"
    code += "    return 'sense'\n\n"
    code += "def describe():\n"
    code += "    return 'adapted threshold=%d gen=%d'\n" % (thresh, st["generation"])
    write_policy(code)
    st["rewrites"] += 1
    return "rewrote threshold=" + str(thresh)

def main():
    print("Self-improver")
    print("Policy file:", POLICY)
    st = load_state()
    policy = load_policy()
    print("Initial:", policy.describe())
    try:
        while True:
            obs = observe()
            action = policy.decide(obs)
            st["last_action"] = action
            st["generation"] += 1
            msg = ""
            if st["generation"] % 10 == 0:
                msg = improve(obs, st)
                policy = load_policy()
            save_state(st)
            print(time.strftime("%H:%M:%S"),
                  "gen", st["generation"],
                  "temp", obs.get("temp"),
                  "action", action,
                  "rewrites", st["rewrites"],
                  msg)
            time.sleep(1)
    except KeyboardInterrupt:
        save_state(st)
        print("Stopped")

if __name__ == "__main__":
    main()
