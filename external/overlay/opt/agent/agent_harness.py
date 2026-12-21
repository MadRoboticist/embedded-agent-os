#!/usr/bin/env python3
"""
Self-integrating agent with local brain observe loop.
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
        self.brain = None
        try:
            from local_brain import LocalBrain
            self.brain = LocalBrain()
            self.log(self.brain.status())
        except Exception as e:
            self.log("brain import: " + str(e))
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
        self.log("Self-integration starting")
        steps = self.state.setdefault("steps", [])
        if "self_copy" not in steps:
            try:
                dst = os.path.join(AGENT_DIR, "agent_harness.py")
                shutil.copy2(os.path.abspath(__file__), dst)
                # also copy local_brain if present
                brain_src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "local_brain.py")
                if os.path.exists(brain_src):
                    shutil.copy2(brain_src, os.path.join(AGENT_DIR, "local_brain.py"))
                os.chmod(dst, 0o755)
                self.log("Installed self to " + dst)
                steps.append("self_copy")
                self.save()
            except Exception as e:
                self.log("copy failed: " + str(e))
        if "systemd" not in steps:
            unit = """[Unit]\nDescription=Agent OS\nAfter=network.target\n[Service]\nType=simple\nExecStart=/usr/bin/python3 /opt/agent-os/agent_harness.py\nRestart=on-failure\n[Install]\nWantedBy=multi-user.target\n"""
            try:
                open("/etc/systemd/system/agent-os.service","w").write(unit)
                self.sh("systemctl daemon-reload")
                self.sh("systemctl enable agent-os.service")
                self.log("Enabled agent-os.service")
                steps.append("systemd")
                self.save()
            except Exception as e:
                self.log("systemd: " + str(e))
        self.log("Integration steps done. Observe loop active.")
        tick = 0
        while self.running:
            tick += 1
            if self.brain and tick % 2 == 0:
                thought = self.brain.think("tick=" + str(tick))
                self.log("observe: " + thought)
            time.sleep(10)

    def get_key(self):
        k = os.environ.get("XAI_API_KEY","").strip()
        if k: return k
        p = os.path.expanduser("~/.xai_key")
        return open(p).read().strip() if os.path.exists(p) else ""

    def grok(self, text):
        key = self.get_key()
        if not key: return "No API key"
        model = self.state.get("model") or "grok-4"
        data = json.dumps({"model":model,"messages":[{"role":"user","content":text}],"max_tokens":80}).encode()
        req = Request("https://api.x.ai/v1/chat/completions", data=data)
        req.add_header("Authorization","Bearer "+key)
        req.add_header("Content-Type","application/json")
        try:
            return json.loads(urlopen(req, timeout=15).read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            return str(e)[:80]

    def on_input(self, text):
        if not text: return
        t = text.lower()
        if t in ("q","quit","exit"):
            self.running = False
            return
        if t == "status":
            brain = self.brain.status() if self.brain else "no brain"
            self.log("steps=" + ",".join(self.state.get("steps",[])) + " | " + brain)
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
            top.erase(); top.box(); top.addstr(0,2," agent-os ")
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
            bot.noutrefresh(); curses.doupdate()
            c = stdscr.getch()
            if c in (10,13):
                self.on_input(buf.strip()); buf=""
            elif c in (127,8,curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 32<=c<=126:
                buf += chr(c)
            elif c==3:
                self.running=False

    def start(self):
        if self.has_tty and curses:
            curses.wrapper(self.draw)
        else:
            self.log("Headless. Log: "+LOG)
            while self.running:
                time.sleep(5)

if __name__ == "__main__":
    Harness().start()
