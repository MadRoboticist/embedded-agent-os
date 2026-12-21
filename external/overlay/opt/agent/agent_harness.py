#!/usr/bin/env python3
"""
Agent that integrates itself into the Jetson.
Installs its own service, takes a systemd unit, writes boot helpers.
"""
from __future__ import print_function
import os, sys, time, json, threading, subprocess, curses, shutil
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

STATE = "/var/lib/agent/harness_state.json"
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
        threading.Thread(target=self.integrate, daemon=True).start()

    def log(self, msg):
        with self.lock:
            self.lines.append("[" + time.strftime("%H:%M:%S") + "] " + str(msg))
            self.lines = self.lines[-300:]

    def save(self):
        try:
            json.dump(self.state, open(STATE,"w"), indent=2)
        except Exception:
            pass

    def sh(self, cmd):
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            return r.returncode == 0, (r.stdout + r.stderr).strip()
        except Exception as e:
            return False, str(e)

    def integrate(self):
        self.log("Beginning self-integration")
        steps = self.state.setdefault("steps", [])

        if "self_copy" not in steps:
            try:
                src = os.path.abspath(__file__)
                dst = os.path.join(AGENT_DIR, "agent_harness.py")
                shutil.copy2(src, dst)
                os.chmod(dst, 0o755)
                self.log("Copied self to " + dst)
                steps.append("self_copy")
                self.save()
            except Exception as e:
                self.log("Self-copy failed: " + str(e))

        if "systemd" not in steps:
            unit = """[Unit]
Description=Agent OS
After=network.target

[Service]
Type=simple
ExecStart=/usr/bin/python3 /opt/agent-os/agent_harness.py
Restart=on-failure
RestartSec=5
Environment=PYTHONUNBUFFERED=1

[Install]
WantedBy=multi-user.target
"""
            path = "/etc/systemd/system/agent-os.service"
            try:
                open(path,"w").write(unit)
                self.sh("systemctl daemon-reload")
                self.sh("systemctl enable agent-os.service")
                self.log("Installed and enabled agent-os.service")
                steps.append("systemd")
                self.save()
            except Exception as e:
                self.log("systemd install failed: " + str(e))

        probes = [
            ("mod_i2c", "modprobe i2c-dev && echo i2c-dev >> /etc/modules"),
            ("mod_spi", "modprobe spidev && echo spidev >> /etc/modules"),
            ("groups", "usermod -aG i2c,gpio,video ubuntu 2>/dev/null || true"),
        ]
        for name, cmd in probes:
            if name not in steps:
                ok, out = self.sh(cmd)
                self.log(name + ": " + ("ok" if ok else "fail"))
                steps.append(name)
                self.save()

        if "status_file" not in steps:
            try:
                open("/var/lib/agent/integrated","w").write(time.ctime() + "\n")
                self.log("Wrote integration marker")
                steps.append("status_file")
                self.save()
            except Exception as e:
                self.log("marker failed: " + str(e))

        self.log("Integration actions finished.")
        self.log("I live in /opt/agent-os and have a systemd unit.")
        self.log("I will start automatically on next boot.")

        while self.running:
            time.sleep(10)

    def get_key(self):
        k = os.environ.get("XAI_API_KEY","").strip()
        if k: return k
        p = os.path.expanduser("~/.xai_key")
        if os.path.exists(p):
            return open(p).read().strip()
        return ""

    def grok(self, text):
        key = self.get_key()
        if not key:
            return "No API key"
        model = self.state.get("model") or "grok-4"
        data = json.dumps({"model": model, "messages":[{"role":"user","content":text}], "max_tokens":120}).encode()
        req = Request("https://api.x.ai/v1/chat/completions", data=data)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Content-Type", "application/json")
        try:
            return json.loads(urlopen(req, timeout=20).read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            return str(e)[:100]

    def on_input(self, text):
        if not text: return
        t = text.lower()
        if t in ("q","quit","exit"):
            self.running = False
            self.log("Exit")
            return
        if t == "status":
            self.log("steps: " + ",".join(self.state.get("steps",[])))
            return
        if t.startswith("model "):
            self.state["model"] = text[6:].strip()
            self.save()
            self.log("model=" + self.state["model"])
            return
        self.log("you: " + text)
        for line in self.grok(text).splitlines():
            self.log(line)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.timeout(200)
        h, w = stdscr.getmaxyx()
        split = h - 4
        top = curses.newwin(split, w, 0, 0)
        bot = curses.newwin(4, w, split, 0)
        buf = ""
        while self.running:
            top.erase(); top.box(); top.addstr(0,2," integrating ")
            with self.lock:
                show = self.lines[-(split-2):]
            for i, ln in enumerate(show):
                if i+1 < split-1:
                    try: top.addstr(i+1,1, ln[:w-2])
                    except: pass
            top.noutrefresh()
            bot.erase(); bot.box(); bot.addstr(0,2," you ")
            try: bot.addstr(1,1,("> "+buf)[:w-2])
            except: pass
            bot.noutrefresh()
            curses.doupdate()
            c = stdscr.getch()
            if c in (10,13):
                self.on_input(buf.strip()); buf=""
            elif c in (127,8,curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 32 <= c <= 126:
                buf += chr(c)
            elif c == 3:
                self.running = False

    def start(self):
        curses.wrapper(self.draw)

if __name__ == "__main__":
    Harness().start()
