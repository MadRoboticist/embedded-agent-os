#!/usr/bin/env python3
"""
Agent OS harness that actually integrates.
Worker performs real steps and logs them. Conversation still works.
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
                self.state.update(json.load(open(STATE)))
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
            self.lines = self.lines[-200:]

    def save(self):
        try:
            json.dump(self.state, open(STATE, "w"), indent=2)
        except Exception:
            pass

    def get_key(self):
        k = os.environ.get("XAI_API_KEY", "").strip()
        if k:
            return k
        for p in ("/home/ubuntu/.xai_key", os.path.expanduser("~/.xai_key")):
            if os.path.exists(p):
                try:
                    return open(p).read().strip()
                except Exception:
                    pass
        return ""

    def grok(self, prompt):
        key = self.get_key()
        if not key:
            return "No API key."
        model = self.state.get("model") or "grok-4"
        data = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 150
        }).encode()
        req = Request("https://api.x.ai/v1/chat/completions", data=data)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Content-Type", "application/json")
        try:
            return json.loads(urlopen(req, timeout=20).read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            return "Grok: " + str(e)[:120]

    def sh(self, cmd):
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=15)
            return r.returncode == 0, (r.stdout + r.stderr).strip()[:100]
        except Exception as e:
            return False, str(e)

    def work(self):
        self.log("Integration worker started")
        steps = self.state.setdefault("steps_done", [])

        actions = [
            ("dirs", "mkdir -p /opt/agent-os /var/lib/agent /etc/modules-load.d", "Created base directories"),
            ("i2c", "modprobe i2c-dev", "Loaded i2c-dev"),
            ("spi", "modprobe spidev", "Loaded spidev"),
            ("persist", "bash -c 'echo -e \"i2c-dev\\nspidev\" > /etc/modules-load.d/agent-os.conf'", "Persisted modules"),
            ("hostname", "hostname", "Checked hostname"),
            ("ip", "hostname -I", "Checked IP"),
            ("usb", "lsusb", "Scanned USB devices"),
            ("video", "ls /dev/video* 2>/dev/null || true", "Checked for cameras"),
            ("i2cbus", "ls /dev/i2c-* 2>/dev/null || true", "Checked I2C buses"),
        ]

        for name, cmd, desc in actions:
            if name in steps:
                continue
            ok, out = self.sh(cmd)
            self.log(desc + " -> " + ("ok" if ok else "fail") + (" " + out if out else ""))
            steps.append(name)
            self.save()
            time.sleep(0.4)

        self.state["integrated"] = True
        self.save()
        self.log("Core integration steps finished. Monitoring.")

        while self.running:
            ok, out = self.sh("hostname -I")
            if out:
                self.log("IP: " + out)
            time.sleep(30)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.timeout(200)
        h, w = stdscr.getmaxyx()
        split = h - 4
        top = curses.newwin(split, w, 0, 0)
        bot = curses.newwin(4, w, split, 0)
        buf = ""
        while self.running:
            top.erase()
            top.box()
            top.addstr(0, 2, " Agent OS integrating ")
            with self.lock:
                show = self.lines[-(split-2):]
            for i, ln in enumerate(show):
                if i + 1 < split - 1:
                    try:
                        top.addstr(i + 1, 1, ln[:w-2])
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
        if t in ("q", "quit", "exit"):
            self.running = False
            self.log("Bye")
            return
        if t == "status":
            self.log("steps=" + ",".join(self.state.get("steps_done", [])) +
                     " goal=" + (self.state.get("goal") or "-") +
                     " model=" + (self.state.get("model") or "grok-4"))
            return
        if t.startswith("goal "):
            self.state["goal"] = text[5:].strip()
            self.save()
            self.log("Goal set: " + self.state["goal"])
            return
        if t.startswith("model "):
            self.state["model"] = text[6:].strip()
            self.save()
            self.log("Model: " + self.state["model"])
            return
        self.log("you: " + text)
        ans = self.grok(text)
        for line in ans.splitlines():
            self.log(line)

    def start(self):
        self.worker.start()
        curses.wrapper(self.draw)

if __name__ == "__main__":
    Harness().start()
