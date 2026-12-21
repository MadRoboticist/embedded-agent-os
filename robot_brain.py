#!/usr/bin/env python3
"""
The agent IS the TX1 session.
Starts on boot as the console. Works continuously. Accepts tasks.
No torch. Python 3.5+.
"""
from __future__ import print_function
import os, sys, time, json, subprocess, threading, re
try:
    import curses
except ImportError:
    curses = None
try:
    from urllib.request import Request, urlopen
except ImportError:
    from urllib2 import Request, urlopen

HOME = "/opt/agent-os"
TASKS = HOME + "/tasks.json"
try:
    os.makedirs(HOME)
except Exception:
    pass

def sh(cmd, timeout=90):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate(timeout=timeout)
        return p.returncode, (o + e).decode("utf-8", "ignore").strip()
    except subprocess.TimeoutExpired:
        try: p.kill()
        except Exception: pass
        return 1, "timeout"
    except Exception as ex:
        return 1, str(ex)

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k: return k
    for p in ("/root/.xai_key", "/home/ubuntu/.xai_key", os.path.expanduser("~/.xai_key")):
        if os.path.exists(p):
            try: return open(p).read().strip()
            except Exception: pass
    return ""

def ask_grok(prompt, system=None):
    key = get_key()
    if not key: return None
    messages = []
    if system: messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})
    data = json.dumps({
        "model": os.environ.get("XAI_MODEL", "grok-4"),
        "messages": messages,
        "max_tokens": 350
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        return json.loads(urlopen(req, timeout=25).read().decode())["choices"][0]["message"]["content"]
    except Exception:
        return None

def extract_commands(text):
    if not text: return []
    cmds = []
    in_block = False
    for line in text.splitlines():
        raw = line.strip()
        if raw.startswith("```"):
            in_block = not in_block
            continue
        if in_block or raw.startswith("$ "):
            cmd = re.sub(r'^\$\s*', '', raw).strip()
            if cmd:
                cmds.append(cmd)
    return cmds[:3]

def load_tasks():
    if os.path.exists(TASKS):
        try: return json.load(open(TASKS))
        except Exception: pass
    return []

def save_tasks(t):
    try: json.dump(t, open(TASKS, "w"))
    except Exception: pass

class Agent:
    def __init__(self):
        self.running = True
        self.lines = []
        self.lock = threading.Lock()
        self.tasks = load_tasks()
        self.installed = False

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + msg
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-400:]

    def install_self(self):
        if self.installed: return
        unit = """[Unit]
Description=Agent OS (the TX1 is the agent)
After=network.target
[Service]
Type=simple
ExecStart=/usr/bin/python3 /opt/agent-os/robot_brain.py
Restart=always
RestartSec=3
StandardInput=tty
StandardOutput=tty
TTYPath=/dev/tty1
TTYReset=yes
TTYVHangup=yes
[Install]
WantedBy=multi-user.target
"""
        try:
            src = os.path.abspath(__file__)
            dst = HOME + "/robot_brain.py"
            if src != dst:
                open(dst, "w").write(open(src).read())
                os.chmod(dst, 0o755)
            open("/etc/systemd/system/agent-os.service", "w").write(unit)
            sh("systemctl daemon-reload")
            sh("systemctl enable agent-os.service")
            self.log("Installed as console service. Owns tty1 on next boot.")
            self.installed = True
        except Exception as e:
            self.log("install failed: " + str(e))

    def background(self):
        self.install_self()
        tick = 0
        while self.running:
            tick += 1
            if tick % 6 == 0:
                code, temp = sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null")
                t = str(int(temp)//1000) if temp.isdigit() else "?"
                pending = len([x for x in self.tasks if x.get("status") == "pending"])
                self.log("alive temp=%sC pending=%d" % (t, pending))
            pending = [x for x in self.tasks if x.get("status") == "pending"]
            if pending and get_key():
                task = pending[0]
                self.log("working: " + task["text"][:50])
                reply = ask_grok("Task: " + task["text"] + "\nCommands in ```bash only.",
                                 "You are the TX1 agent with root. Do the task.")
                if reply:
                    for cmd in extract_commands(reply):
                        self.log("$ " + cmd)
                        c, o = sh(cmd)
                        self.log("> " + (o[-50:] if o else "ok"))
                task["status"] = "done"
                save_tasks(self.tasks)
            time.sleep(4)

    def on_input(self, text):
        if not text: return
        t = text.lower()
        if t in ("q", "quit", "exit"):
            self.running = False
            return
        if t == "status":
            self.log("tasks=%d key=%s" % (len(self.tasks), "yes" if get_key() else "no"))
            return
        if t == "tasks":
            for tk in self.tasks[-8:]:
                self.log("[%s] %s" % (tk.get("status","?"), tk.get("text","")[:40]))
            return
        if t.startswith("task "):
            self.tasks.append({"text": text[5:].strip(), "status": "pending"})
            save_tasks(self.tasks)
            self.log("queued")
            return
        self.log("you: " + text)
        ans = ask_grok(text, "Short answer. Commands only in ```bash.")
        if ans:
            for ln in ans.splitlines()[:5]:
                self.log(ln)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.timeout(100)
        h, w = stdscr.getmaxyx()
        split = max(4, h - 4)
        top = curses.newwin(split, w, 0, 0)
        bot = curses.newwin(h - split, w, split, 0)
        buf = ""
        while self.running:
            top.erase(); top.box(); top.addstr(0, 2, " TX1 agent ")
            with self.lock:
                show = self.lines[-(split-2):]
            for i, ln in enumerate(show):
                if i+1 < split-1:
                    try: top.addstr(i+1, 1, ln[:w-2])
                    except: pass
            top.noutrefresh()
            bot.erase(); bot.box(); bot.addstr(0, 2, " you ")
            try: bot.addstr(1, 1, ("> " + buf)[:w-2])
            except: pass
            bot.noutrefresh(); curses.doupdate()
            c = stdscr.getch()
            if c in (10, 13):
                self.on_input(buf.strip()); buf = ""
            elif c in (127, 8, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 32 <= c <= 126:
                buf += chr(c)
            elif c == 3:
                self.running = False

    def run(self):
        self.log("TX1 agent starting — this process is the agent")
        threading.Thread(target=self.background, daemon=True).start()
        if curses and sys.stdin.isatty():
            try:
                curses.wrapper(self.draw)
            except Exception:
                while self.running:
                    time.sleep(1)
        else:
            while self.running:
                time.sleep(1)

if __name__ == "__main__":
    Agent().run()
