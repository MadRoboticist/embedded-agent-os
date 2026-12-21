#!/usr/bin/env python3
"""
Agent OS harness with split-screen CLI.
Top: live agent activity. Bottom: your input.
Conversational: unknown input goes to Grok.
"""
from __future__ import print_function
import os
import sys
import time
import json
import threading
import subprocess
import curses

STATE_FILE = "/var/lib/agent/harness_state.json"
os.makedirs("/var/lib/agent", exist_ok=True)

class Harness:
    def __init__(self):
        self.state = self._load()
        self.running = True
        self.lock = threading.Lock()
        self.log_lines = []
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
        try:
            with open(STATE_FILE, "w") as f:
                json.dump(self.state, f, indent=2)
        except Exception:
            pass

    def log(self, msg):
        with self.lock:
            ts = time.strftime("%H:%M:%S")
            line = "[" + ts + "] " + msg
            self.log_lines.append(line)
            self.log_lines = self.log_lines[-200:]
            self.state["log"].append({"t": time.time(), "msg": msg})
            self.state["log"] = self.state["log"][-50:]
            self._save()

    def ask_grok(self, prompt):
        key = os.environ.get("XAI_API_KEY", "").strip()
        if not key:
            return None
        model = os.environ.get("XAI_MODEL", "grok-beta")
        try:
            from urllib.request import Request, urlopen
        except ImportError:
            from urllib2 import Request, urlopen
        url = "https://api.x.ai/v1/chat/completions"
        data = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "You are Grok helping an agent OS on a Jetson TX1. Be concise."},
                {"role": "user", "content": prompt}
            ],
            "temperature": 0.4,
            "max_tokens": 300
        }).encode("utf-8")
        req = Request(url, data=data)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Content-Type", "application/json")
        try:
            resp = urlopen(req, timeout=30)
            body = json.loads(resp.read().decode("utf-8"))
            return body["choices"][0]["message"]["content"]
        except Exception:
            return None

    def run_cmd(self, cmd):
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
            return r.returncode == 0, (r.stdout + r.stderr).strip()[:120]
        except Exception as e:
            return False, str(e)

    def integrate_step(self):
        steps = self.state.setdefault("steps_done", [])
        if "dirs" not in steps:
            os.makedirs("/opt/agent-os", exist_ok=True)
            os.makedirs("/var/lib/agent", exist_ok=True)
            self.log("Created agent directories")
            steps.append("dirs")
            return
        if "modules" not in steps:
            for mod in ("i2c-dev", "spidev"):
                ok, _ = self.run_cmd("modprobe " + mod)
                self.log("modprobe " + mod + ": " + ("ok" if ok else "skip"))
            steps.append("modules")
            return
        if "persist" not in steps:
            try:
                with open("/etc/modules-load.d/agent-os.conf", "w") as f:
                    f.write("i2c-dev\nspidev\n")
                self.log("Persisted modules")
            except Exception as e:
                self.log("Persist failed: " + str(e))
            steps.append("persist")
            return
        if not self.state.get("goal") and "goal" not in steps:
            self.log("Need a goal — type: goal <your goal>")
            steps.append("goal")
            return
        if "done" not in steps:
            self.state["integrated"] = True
            steps.append("done")
            self.log("Integration complete — monitoring")
            return
        time.sleep(3)

    def _work_loop(self):
        self.log("Worker started")
        while self.running:
            try:
                self.integrate_step()
            except Exception as e:
                self.log("Error: " + str(e))
            time.sleep(0.5)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.nodelay(False)
        stdscr.timeout(200)
        h, w = stdscr.getmaxyx()
        split = max(5, h - 4)
        log_win = curses.newwin(split, w, 0, 0)
        input_win = curses.newwin(h - split, w, split, 0)
        input_buf = ""
        while self.running:
            log_win.erase()
            log_win.box()
            log_win.addstr(0, 2, " Agent OS — activity ")
            with self.lock:
                lines = self.log_lines[-(split-2):]
            for i, line in enumerate(lines):
                if i + 1 < split - 1:
                    try:
                        log_win.addstr(i + 1, 1, line[:w-2])
                    except curses.error:
                        pass
            log_win.noutrefresh()
            input_win.erase()
            input_win.box()
            input_win.addstr(0, 2, " you ")
            try:
                input_win.addstr(1, 1, ("> " + input_buf)[:w-2])
            except curses.error:
                pass
            input_win.noutrefresh()
            curses.doupdate()
            ch = stdscr.getch()
            if ch == -1:
                continue
            if ch in (10, 13):
                self.handle(input_buf.strip())
                input_buf = ""
            elif ch in (127, 8, curses.KEY_BACKSPACE):
                input_buf = input_buf[:-1]
            elif 32 <= ch <= 126:
                input_buf += chr(ch)
            elif ch == 3:
                self.running = False

    def handle(self, text):
        if not text:
            return
        t = text.lower()
        if t in ("quit", "exit", "q"):
            self.running = False
            self.log("Shutting down")
            return
        if t == "help":
            self.log("Commands: status | goal <text> | quit  |  or just talk")
            return
        if t == "status":
            self.log("Integrated=" + str(self.state.get("integrated")) +
                     " steps=" + ",".join(self.state.get("steps_done", [])) +
                     " goal=" + (self.state.get("goal") or "none"))
            return
        if t.startswith("goal "):
            self.state["goal"] = text[5:].strip()
            self._save()
            self.log("Goal set: " + self.state["goal"])
            return
        reply = self.ask_grok(text)
        if reply:
            for line in reply.splitlines():
                self.log(line)
        else:
            self.log("No Grok reply (check XAI_API_KEY). Commands: status, goal, help, quit.")

    def start(self):
        self.worker.start()
        curses.wrapper(self.draw)

if __name__ == "__main__":
    Harness().start()
