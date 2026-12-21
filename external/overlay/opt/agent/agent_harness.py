#!/usr/bin/env python3
"""
Split-screen Agent OS.
Set model with: model <name>
Default: grok-4
"""
from __future__ import print_function
import os, sys, time, json, threading, subprocess, curses
try:
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError
except ImportError:
    from urllib2 import Request, urlopen, HTTPError

STATE = "/var/lib/agent/harness_state.json"
os.makedirs("/var/lib/agent", exist_ok=True)

class Harness:
    def __init__(self):
        self.state = {"steps_done": [], "goal": "", "integrated": False, "model": ""}
        if os.path.exists(STATE):
            try:
                self.state = json.load(open(STATE))
            except Exception:
                pass
        self.running = True
        self.lock = threading.Lock()
        self.lines = []
        self.worker = threading.Thread(target=self.work)
        self.worker.daemon = True

    def log(self, msg):
        with self.lock:
            self.lines.append("[" + time.strftime("%H:%M:%S") + "] " + msg)
            self.lines = self.lines[-150:]

    def save(self):
        try:
            json.dump(self.state, open(STATE, "w"), indent=2)
        except Exception:
            pass

    def get_key(self):
        key = os.environ.get("XAI_API_KEY", "").strip()
        if key:
            return key
        for path in ("/home/ubuntu/.xai_key", os.path.expanduser("~/.xai_key"), "/etc/xai_key"):
            if os.path.exists(path):
                try:
                    return open(path).read().strip()
                except Exception:
                    pass
        return ""

    def grok(self, prompt):
        key = self.get_key()
        if not key:
            return "No API key found in env or ~/.xai_key"
        model = self.state.get("model") or os.environ.get("XAI_MODEL", "grok-4")
        data = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": "You are Grok on a Jetson TX1 agent. Be brief."},
                {"role": "user", "content": prompt}
            ],
            "max_tokens": 200
        }).encode("utf-8")
        req = Request("https://api.x.ai/v1/chat/completions", data=data)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Content-Type", "application/json")
        try:
            resp = urlopen(req, timeout=25)
            return json.loads(resp.read().decode())["choices"][0]["message"]["content"]
        except HTTPError as e:
            body = ""
            try:
                body = e.read().decode()[:250]
            except Exception:
                pass
            return "API error " + str(e.code) + ": " + body
        except Exception as e:
            return "Grok failed: " + str(e)

    def work(self):
        self.log("Worker on")
        steps = self.state.setdefault("steps_done", [])
        if "dirs" not in steps:
            os.makedirs("/opt/agent-os", exist_ok=True)
            self.log("Dirs ready")
            steps.append("dirs")
            self.save()
        if "mods" not in steps:
            for m in ("i2c-dev",):
                subprocess.call(["modprobe", m], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                self.log("tried modprobe " + m)
            steps.append("mods")
            self.save()
        self.state["integrated"] = True
        self.log("Ready — type anything. model <name> to switch.")
        while self.running:
            time.sleep(2)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.timeout(150)
        h, w = stdscr.getmaxyx()
        split = h - 4
        top = curses.newwin(split, w, 0, 0)
        bot = curses.newwin(4, w, split, 0)
        buf = ""
        while self.running:
            top.erase()
            top.box()
            top.addstr(0, 2, " Agent ")
            with self.lock:
                show = self.lines[-(split-2):]
            for i, ln in enumerate(show):
                if i+1 < split-1:
                    try:
                        top.addstr(i+1, 1, ln[:w-2])
                    except curses.error:
                        pass
            top.noutrefresh()
            bot.erase()
            bot.box()
            bot.addstr(0, 2, " you ")
            try:
                bot.addstr(1, 1, ("> " + buf)[:w-2])
            except curses.error:
                pass
            bot.noutrefresh()
            curses.doupdate()
            c = stdscr.getch()
            if c == -1:
                continue
            if c in (10, 13):
                self.on_input(buf.strip())
                buf = ""
            elif c in (127, 8, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 32 <= c <= 126:
                buf += chr(c)
            elif c == 3:
                self.running = False

    def on_input(self, text):
        if not text:
            return
        t = text.lower()
        if t in ("quit", "exit", "q"):
            self.running = False
            self.log("Bye")
            return
        if t == "status":
            self.log("goal=" + (self.state.get("goal") or "none") + " model=" + (self.state.get("model") or "grok-4") + " key=" + ("yes" if self.get_key() else "NO"))
            return
        if t.startswith("goal "):
            self.state["goal"] = text[5:].strip()
            self.save()
            self.log("Goal: " + self.state["goal"])
            return
        if t.startswith("model "):
            self.state["model"] = text[6:].strip()
            self.save()
            self.log("Model set to: " + self.state["model"])
            return
        self.log("you: " + text)
        reply = self.grok(text)
        for line in (reply or "(empty)").splitlines():
            self.log(line)

    def start(self):
        self.worker.start()
        curses.wrapper(self.draw)

if __name__ == "__main__":
    Harness().start()
