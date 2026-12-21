#!/usr/bin/env python3
"""
Agent OS harness.
Clean CLI + continuous integration worker that actually modifies the system.
"""
from __future__ import print_function
import os
import sys
import time
import json
import threading
import subprocess

STATE_FILE = "/var/lib/agent/harness_state.json"
os.makedirs("/var/lib/agent", exist_ok=True)

class Harness:
    def __init__(self):
        self.state = self._load()
        self.running = True
        self.lock = threading.Lock()
        self.worker = threading.Thread(target=self._work_loop)
        self.worker.daemon = True

    def _load(self):
        if os.path.exists(STATE_FILE):
            try:
                with open(STATE_FILE) as f:
                    return json.load(f)
            except Exception:
                pass
        return {"integrated": False, "steps_done": [], "goal": "", "log": []}

    def _save(self):
        with open(STATE_FILE, "w") as f:
            json.dump(self.state, f, indent=2)

    def log(self, msg):
        with self.lock:
            print("agent> " + msg)
            self.state["log"].append({"t": time.time(), "msg": msg})
            self.state["log"] = self.state["log"][-50:]
            self._save()

    def ask(self, question):
        self.log(question)
        try:
            return input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            return ""

    def run_cmd(self, cmd):
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            return r.returncode == 0, (r.stdout + r.stderr)[:200]
        except Exception as e:
            return False, str(e)

    def integrate_step(self):
        steps = self.state["steps_done"]
        if "dirs" not in steps:
            os.makedirs("/opt/agent-os", exist_ok=True)
            os.makedirs("/var/lib/agent", exist_ok=True)
            self.log("Created /opt/agent-os and state dirs.")
            steps.append("dirs")
            return
        if "modules" not in steps:
            for mod in ("i2c-dev", "spidev"):
                ok, out = self.run_cmd("modprobe " + mod)
                self.log("modprobe " + mod + ": " + ("ok" if ok else "failed"))
            steps.append("modules")
            return
        if "persist_modules" not in steps:
            conf = "/etc/modules-load.d/agent-os.conf"
            try:
                with open(conf, "w") as f:
                    f.write("i2c-dev\nspidev\n")
                self.log("Wrote " + conf)
            except Exception as e:
                self.log("Could not write modules conf: " + str(e))
            steps.append("persist_modules")
            return
        if not self.state.get("goal") and "goal_asked" not in steps:
            g = self.ask("Integration basics done. What is my primary goal?")
            if g:
                self.state["goal"] = g
                self.log("Goal set: " + g)
            steps.append("goal_asked")
            return
        if "done" not in steps:
            self.state["integrated"] = True
            steps.append("done")
            self.log("Core integration complete. Monitoring.")
            return
        time.sleep(5)

    def _work_loop(self):
        self.log("Harness worker started.")
        while self.running:
            try:
                self.integrate_step()
                self._save()
            except Exception as e:
                self.log("Worker error: " + str(e))
            time.sleep(1)

    def start(self):
        self.worker.start()
        self.cli()

    def cli(self):
        self.log("CLI ready. Type help.")
        while self.running:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                self.log("Shutting down.")
                self.running = False
                break
            if not line:
                continue
            self.handle(line)

    def handle(self, text):
        t = text.lower()
        if t in ("quit", "exit"):
            self.running = False
            self.log("Bye.")
            return
        if t == "help":
            self.log("status | goal <text> | log | quit")
            return
        if t == "status":
            self.log("Integrated: " + str(self.state.get("integrated")) +
                     " | Steps: " + ",".join(self.state.get("steps_done", [])) +
                     " | Goal: " + (self.state.get("goal") or "none"))
            return
        if t == "log":
            for entry in self.state.get("log", [])[-10:]:
                print("  " + entry["msg"])
            return
        if t.startswith("goal "):
            self.state["goal"] = text[5:].strip()
            self._save()
            self.log("Goal updated.")
            return
        self.log("Unknown. Type help. Worker continues in background.")

if __name__ == "__main__":
    Harness().start()
