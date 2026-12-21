#!/usr/bin/env python3
"""
Local agent: talk, give tasks, it rewrites its own behavior.
Python 3.5+. Run: python3 agent.py
"""
from __future__ import print_function
import os, sys, time, json, subprocess, threading

HOME = "/opt/agent-os"
try:
    os.makedirs(HOME)
except Exception:
    pass
BEHAVIOR = HOME + "/behavior.py"
STATE = HOME + "/state.json"
TASKS = HOME + "/tasks.json"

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

def load_state():
    if os.path.exists(STATE):
        try:
            return json.load(open(STATE))
        except Exception:
            pass
    return {"gen": 0, "rewrites": 0, "tasks_done": 0}

def save_state(st):
    json.dump(st, open(STATE, "w"))

def load_tasks():
    if os.path.exists(TASKS):
        try:
            return json.load(open(TASKS))
        except Exception:
            pass
    return []

def save_tasks(tasks):
    json.dump(tasks, open(TASKS, "w"))

def rewrite(note):
    code = (
        "def act(obs):\n"
        "    t = obs.get('temp', 0)\n"
        "    if t > 55:\n"
        "        return 'hot'\n"
        "    return 'ok'\n"
        "# last rewrite: %s\n" % note
    )
    open(BEHAVIOR, "w").write(code)

class Agent:
    def __init__(self):
        self.state = load_state()
        self.tasks = load_tasks()
        self.behavior = load_behavior()
        self.running = True

    def say(self, msg):
        print("agent>", msg)

    def background(self):
        while self.running:
            obs = observe()
            action = self.behavior.act(obs)
            self.state["gen"] += 1
            if self.tasks:
                task = self.tasks.pop(0)
                result = self.do_task(task, obs)
                self.state["tasks_done"] += 1
                self.say("did: %s -> %s" % (task, result))
                save_tasks(self.tasks)
            if self.state["gen"] % 15 == 0:
                rewrite("gen %d" % self.state["gen"])
                self.behavior = load_behavior()
                self.state["rewrites"] += 1
                self.say("rewrote behavior (#%d)" % self.state["rewrites"])
            save_state(self.state)
            time.sleep(2)

    def do_task(self, task, obs):
        t = task.lower()
        if "temp" in t:
            return "temp=%sC" % obs["temp"]
        if "ip" in t:
            return "ip=%s" % obs["ip"]
        if "rewrite" in t or "improve" in t:
            rewrite(task)
            self.behavior = load_behavior()
            self.state["rewrites"] += 1
            return "rewrote"
        if t.startswith("run "):
            return sh(t[4:])[:300]
        return "noted"

    def handle(self, line):
        line = line.strip()
        if not line:
            return
        if line in ("quit", "exit", "q"):
            self.running = False
            self.say("bye")
            return
        if line == "status":
            self.say("gen=%d rewrites=%d done=%d pending=%d" % (
                self.state["gen"], self.state["rewrites"], self.state["tasks_done"], len(self.tasks)))
            return
        if line == "help":
            self.say("status | task <job> | rewrite | quit   or just type a job")
            return
        if line.startswith("task "):
            job = line[5:].strip()
            self.tasks.append(job)
            save_tasks(self.tasks)
            self.say("queued: " + job)
            return
        if line == "rewrite":
            rewrite("manual")
            self.behavior = load_behavior()
            self.state["rewrites"] += 1
            self.say("rewrote")
            return
        self.tasks.append(line)
        save_tasks(self.tasks)
        self.say("queued: " + line)

    def run(self):
        self.say("ready. type help")
        threading.Thread(target=self.background).start()
        while self.running:
            try:
                line = input("you> ")
            except (EOFError, KeyboardInterrupt):
                break
            self.handle(line)
        save_state(self.state)
        save_tasks(self.tasks)

if __name__ == "__main__":
    Agent().run()
