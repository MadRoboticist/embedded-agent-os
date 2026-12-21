#!/usr/bin/env python3
"""
Self-integrating agent.
- As a service: runs headless, logs to file, keeps integrating
- With a TTY: split-screen CLI
"""
from __future__ import print_function
import os, sys, time, json, threading, subprocess, shutil
try:
    import curses
except ImportError:
    curses = None
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

STATE = "/var/lib/agent/harness_state.json"
LOG = "/var/log/agent-os.log"
AGENT_DIR = "/opt/agent-os"
os.makedirs("/var/lib/agent", exist_ok=True)
os.makedirs(AGENT_DIR, exist_ok=True)

class Harness:
    def __init__(self):
        self.state = {"steps": [], "goal": "", "model": ""}
        if os.path.exists(STATE):
            try:
                self.state.update(json.load(open(STATE)))
            except Exception:
                pass
        self.running = True
        self.lock = threading.Lock()
        self.lines = []
        self.has_tty = sys.stdin.isatty() and sys.stdout.isatty()
        threading.Thread(target=self.integrate, daemon=True).start()

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + str(msg)
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-400:]
        try:
            with open(LOG, "a") as f:
                f.write(line + "\n")
        except Exception:
            pass

    def save(self):
        try:
            json.dump(self.state, open(STATE, "w"), indent=2)
        except Exception:
            pass

    def sh(self, cmd):
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=40)
            return r.returncode == 0, (r.stdout + r.stderr).strip()
        except Exception as e:
            return False, str(e)

    def integrate(self):
        self.log("Self-integration starting (tty=" + str(self.has_tty) + ")")
        steps = self.state.setdefault("steps", [])

        if "self_copy" not in steps:
            try:
                dst = os.path.join(AGENT_DIR, "agent_harness.py")
                shutil.copy2(os.path.abspath(__file__), dst)
                os.chmod(dst, 0o755)
                self.log("Installed self to " + dst)
                steps.append("self_copy")
                self.save()
            except Exception as e:
                self.log("copy failed: " + str(e))

        if "systemd" not in steps:
            unit = """[Unit]
Description=Agent OS
After=network.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /opt/agent-os/agent_harness.py
Restart=on-failure
RestartSec=5
StandardOutput=append:/var/log/agent-os.log
StandardError=append:/var/log/agent-os.log

[Install]
WantedBy=multi-user.target
"""
            try:
                open("/etc/systemd/system/agent-os.service", "w").write(unit)
                self.sh("systemctl daemon-reload")
                self.sh("systemctl enable agent-os.service")
                self.log("Enabled agent-os.service — will start on boot")
                steps.append("systemd")
                self.save()
            except Exception as e:
                self.log("systemd failed: " + str(e))

        for name, cmd in (
            ("i2c", "modprobe i2c-dev; echo i2c-dev >> /etc/modules"),
            ("spi", "modprobe spidev; echo spidev >> /etc/modules"),
            ("perms", "usermod -aG i2c,gpio,video,dialout ubuntu 2>/dev/null || true"),
        ):
            if name not in steps:
                ok, _ = self.sh(cmd)
                self.log(name + ": " + ("ok" if ok else "fail"))
                steps.append(name)
                self.save()

        self.log("Integration complete. I own /opt/agent-os and start on boot.")
        self.log("Attach with: sudo python3 /opt/agent-os/agent_harness.py")
        while self.running:
            time.sleep(15)

    def get_key(self):
        k = os.environ.get("XAI_API_KEY", "").strip()
        if k:
            return k
        p = os.path.expanduser("~/.xai_key")
        return open(p).read().strip() if os.path.exists(p) else ""

    def grok(self, text):
        key = self.get_key()
        if not key:
            return "No API key"
        model = self.state.get("model") or "grok-4"
        data = json.dumps({"model": model, "messages": [{"role": "user", "content": text}], "max_tokens": 100}).encode()
        req = Request("https://api.x.ai/v1/chat/completions", data=data)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Content-Type", "application/json")
        try:
            return json.loads(urlopen(req, timeout=15).read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            return str(e)[:80]

    def on_input(self, text):
        if not text:
            return
        t = text.lower()
        if t in ("q", "quit", "exit"):
            self.running = False
            self.log("Exit requested")
            return
        if t == "status":
            self.log("steps=" + ",".join(self.state.get("steps", [])))
            return
        if t.startswith("model "):
            self.state["model"] = text[6:].strip()
            self.save()
            self.log("model=" + self.state["model"])
            return
        self.log("you: " + text)
        for ln in self.grok(text).splitlines():
            self.log(ln)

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
            top.addstr(0, 2, " agent-os ")
            with self.lock:
                show = self.lines[-(split - 2):]
            for i, ln in enumerate(show):
                if i + 1 < split - 1:
                    try:
                        top.addstr(i + 1, 1, ln[:w - 2])
                    except curses.error:
                        pass
            top.noutrefresh()
            bot.erase()
            bot.box()
            bot.addstr(0, 2, " you ")
            try:
                bot.addstr(1, 1, ("> " + buf)[:w - 2])
            except curses.error:
                pass
            bot.noutrefresh()
            curses.doupdate()
            c = stdscr.getch()
            if c in (10, 13):
                self.on_input(buf.strip())
                buf = ""
            elif c in (127, 8, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 32 <= c <= 126:
                buf += chr(c)
            elif c == 3:
                self.running = False

    def start(self):
        if self.has_tty and curses:
            curses.wrapper(self.draw)
        else:
            self.log("Running headless. Log: " + LOG)
            while self.running:
                time.sleep(5)

if __name__ == "__main__":
    Harness().start()
