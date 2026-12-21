#!/usr/bin/env python3
"""
Self-improving agent. Python 3.5+. No external dependencies.
Learns a simple policy from reward and persists the improvement.
"""
from __future__ import print_function
import os
import sys
import time
import json
import random

STATE = "/opt/agent-os/learn_state.json"
try:
    os.makedirs("/opt/agent-os")
except Exception:
    pass

ACTIONS = ["idle", "sense", "log", "compact"]

def load():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            pass
    return {
        "q": {a: 0.0 for a in ACTIONS},
        "counts": {a: 0 for a in ACTIONS},
        "history": [],
        "generation": 0
    }

def save(st):
    json.dump(st, open(STATE, "w"), indent=2)

def reward(action, obs):
    r = 0.0
    if action == "sense" and "temp=" in obs:
        r += 1.0
    if action == "log":
        r += 0.5
    if action == "compact":
        r += 0.2
    if action == "idle":
        r -= 0.1
    return r

def choose(st):
    if random.random() < 0.3:
        return random.choice(ACTIONS)
    return max(ACTIONS, key=lambda a: st["q"][a])

def update(st, action, r):
    st["counts"][action] += 1
    n = st["counts"][action]
    st["q"][action] += (r - st["q"][action]) / float(n)
    st["history"].append({"a": action, "r": r})
    st["history"] = st["history"][-100:]

def observe():
    try:
        t = open("/sys/class/thermal/thermal_zone0/temp").read().strip()
        return "temp=" + str(int(t)//1000)
    except Exception:
        return "temp=?"

def act(action, obs):
    if action == "sense":
        return "sensed " + obs
    if action == "log":
        try:
            open("/tmp/learn_agent.log", "a").write(obs + "\n")
        except Exception:
            pass
        return "logged"
    if action == "compact":
        return "compacted"
    return "idle"

def main():
    print("Learning agent. Ctrl-C to stop.")
    print("State:", STATE)
    st = load()
    print("Generation", st["generation"])
    try:
        while True:
            obs = observe()
            action = choose(st)
            act(action, obs)
            r = reward(action, obs)
            update(st, action, r)
            st["generation"] += 1
            if st["generation"] % 5 == 0:
                save(st)
                best = max(ACTIONS, key=lambda a: st["q"][a])
                qstr = " ".join([k + "=" + str(round(v, 2)) for k, v in st["q"].items()])
                print(time.strftime("%H:%M:%S"), "gen", st["generation"],
                      "action", action, "reward", round(r, 2),
                      "best", best, "Q", qstr)
            time.sleep(1)
    except KeyboardInterrupt:
        save(st)
        print("\nSaved.")

if __name__ == "__main__":
    main()
