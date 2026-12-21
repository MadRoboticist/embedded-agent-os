#!/usr/bin/env python3
"""
Integrated TX1 robot brain.
Iterative tasks + local model + hardware/planner when available.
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
sys.path.insert(0, "/opt/agent")

def sh(cmd, timeout=120):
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
            if cmd: cmds.append(cmd)
    return cmds[:3]

def load_tasks():
    if os.path.exists(TASKS):
        try: return json.load(open(TASKS))
        except Exception: pass
    return []

def save_tasks(t):
    try: json.dump(t, open(TASKS, "w"))
    except Exception: pass

class LocalModel:
    def __init__(self):
        self.ready = False
        try:
            import torch
            import torch.nn as nn
            self.torch = torch
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model = nn.Sequential(
                nn.Embedding(256, 32),
                nn.Flatten(),
                nn.Linear(32*16, 64),
                nn.ReLU(),
                nn.Linear(64, 16)
            ).to(self.device)
            self.model.eval()
            self.ready = True
        except Exception:
            pass

    def think(self, text):
        if not self.ready: return None
        try:
            ids = self.torch.tensor([[min(ord(c),255) for c in (text+" "*16)[:16]]],
                                    dtype=self.torch.long, device=self.device)
            with self.torch.no_grad():
                out = self.model(ids)
            return "local " + str(float(out.mean()))[:6]
        except Exception:
            return None

class HardwareLayer:
    def __init__(self):
        self.hw = None
        try:
            from hardware.interface import HardwareInterface
            self.hw = HardwareInterface()
        except Exception:
            pass

    def observe(self):
        if self.hw:
            try: return self.hw.observe()
            except Exception: pass
        d = {"temp": -1}
        try:
            d["temp"] = int(open("/sys/class/thermal/thermal_zone0/temp").read()) // 1000
        except Exception: pass
        return d

class Agent:
    def __init__(self):
        self.running = True
        self.lines = []
        self.lock = threading.Lock()
        self.tasks = load_tasks()
        self.stop_current = False
        self.local = LocalModel()
        self.hw = HardwareLayer()

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + msg
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-400:]

    def install_self(self):
        unit = """[Unit]
Description=TX1 Agent Brain
After=network.target
[Service]
ExecStart=/usr/bin/python3 /opt/agent-os/robot_brain.py
Restart=always
StandardInput=tty
StandardOutput=tty
TTYPath=/dev/tty1
[Install]
WantedBy=multi-user.target
"""
        try:
            dst = HOME + "/robot_brain.py"
            if os.path.abspath(__file__) != dst:
                open(dst,"w").write(open(os.path.abspath(__file__)).read())
                os.chmod(dst, 0o755)
            open("/etc/systemd/system/agent-os.service","w").write(unit)
            sh("systemctl daemon-reload")
            sh("systemctl enable agent-os.service")
            self.log("installed as console service")
        except Exception as e:
            self.log("install: " + str(e))

    def work_task(self, task):
        history = []
        for attempt in range(10):
            if not self.running or self.stop_current:
                task["status"] = "stopped"
                return
            local = self.local.think(task["text"])
            prompt = "Task: " + task["text"] + "\n"
            if local: prompt += "Local: " + local + "\n"
            if history: prompt += "History:\n" + "\n".join(history[-4:]) + "\n"
            prompt += "If done reply DONE. Else next commands in ```bash."
            reply = ask_grok(prompt, "TX1 agent. Iterate until proven done.")
            if not reply:
                time.sleep(3)
                continue
            if "DONE" in reply.upper() and len(reply.strip()) < 40:
                self.log("DONE")
                task["status"] = "done"
                return
            self.log("try %d: %s" % (attempt+1, reply[:60].replace("\n"," ")))
            results = []
            for cmd in extract_commands(reply):
                self.log("$ " + cmd)
                c, o = sh(cmd)
                short = (o or "")[-50:]
                self.log("> " + short)
                results.append(short)
            history.append("; ".join(results))
            time.sleep(1)
        task["status"] = "max-attempts"

    def background(self):
        self.install_self()
        tick = 0
        while self.running:
            tick += 1
            obs = self.hw.observe()
            if tick % 5 == 0:
                pending = len([x for x in self.tasks if x.get("status")=="pending"])
                self.log("temp=%s pending=%d local=%s hw=%s" % (
                    obs.get("temp","?"), pending,
                    "yes" if self.local.ready else "no",
                    "yes" if self.hw.hw else "no"))
            pending = [t for t in self.tasks if t.get("status")=="pending"]
            if pending and get_key():
                self.stop_current = False
                self.log("task: " + pending[0]["text"][:35])
                self.work_task(pending[0])
                save_tasks(self.tasks)
            time.sleep(4)

    def on_input(self, text):
        if not text: return
        t = text.lower()
        if t in ("q","quit","exit"):
            self.running = False
            return
        if t == "stop":
            self.stop_current = True
            self.log("stop")
            return
        if t == "status":
            self.log("local=%s hw=%s pending=%d" % (
                "yes" if self.local.ready else "no",
                "yes" if self.hw.hw else "no",
                len([x for x in self.tasks if x.get("status")=="pending"])))
            return
        if t.startswith("task "):
            self.tasks.append({"text": text[5:].strip(), "status": "pending"})
            save_tasks(self.tasks)
            self.log("queued")
            return
        if t == "tasks":
            for tk in self.tasks[-5:]:
                self.log("[%s] %s" % (tk.get("status"), tk.get("text","")[:28]))
            return
        self.log("you: " + text)
        ans = ask_grok(text)
        if ans:
            for ln in ans.splitlines()[:3]:
                self.log(ln)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.timeout(100)
        h, w = stdscr.getmaxyx()
        split = max(4, h-4)
        top = curses.newwin(split, w, 0, 0)
        bot = curses.newwin(h-split, w, split, 0)
        buf = ""
        while self.running:
            top.erase(); top.box(); top.addstr(0,2," TX1 brain ")
            with self.lock:
                show = self.lines[-(split-2):]
            for i, ln in enumerate(show):
                if i+1 < split-1:
                    try: top.addstr(i+1,1,ln[:w-2])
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
                buf=buf[:-1]
            elif 32<=c<=126:
                buf+=chr(c)
            elif c==3:
                self.running=False

    def run(self):
        self.log("Integrated brain starting")
        self.log("local: %s  hw: %s" % ("yes" if self.local.ready else "no", "yes" if self.hw.hw else "no"))
        threading.Thread(target=self.background, daemon=True).start()
        if curses and sys.stdin.isatty():
            try: curses.wrapper(self.draw)
            except Exception:
                while self.running: time.sleep(1)
        else:
            while self.running: time.sleep(1)

if __name__ == "__main__":
    Agent().run()
