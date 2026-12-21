#!/usr/bin/env python3
"""
TX1 agent. Grok is forced to act as the local root agent.
Everything typed is queued as a task.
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
try: os.makedirs(HOME)
except Exception: pass

SYSTEM = (
    "You are executing directly on a Jetson TX1 with root access. "
    "You are NOT a remote chatbot. You CAN run commands on this machine. "
    "The agent will execute any commands you put in a ```bash block and return the output. "
    "Never say you cannot access hardware or that you are running on servers. "
    "If you need information, emit a command. If the task is proven complete, reply exactly DONE."
)

def sh(cmd, timeout=90):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        o, e = p.communicate(timeout=timeout)
        return p.returncode, (o + e).decode("utf-8", "ignore").strip()
    except Exception as ex:
        return 1, str(ex)

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k: return k
    for p in ("/root/.xai_key", "/home/ubuntu/.xai_key"):
        if os.path.exists(p):
            try: return open(p).read().strip()
            except Exception: pass
    return ""

def ask_grok(prompt):
    key = get_key()
    if not key: return None
    data = json.dumps({
        "model": os.environ.get("XAI_MODEL", "grok-4"),
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt}
        ],
        "max_tokens": 300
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
            if cmd and "```" not in cmd:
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
        self.stop_current = False

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + msg
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-300:]

    def work_task(self, task):
        history = []
        for attempt in range(10):
            if not self.running or self.stop_current:
                task["status"] = "stopped"
                return
            prompt = "Task: %s\nPrevious results:\n%s\nNext step or DONE." % (
                task["text"], "\n".join(history[-5:]) or "(none)")
            reply = ask_grok(prompt)
            if not reply:
                time.sleep(3)
                continue
            if reply.strip().upper() == "DONE":
                self.log("DONE")
                task["status"] = "done"
                return
            self.log("try %d: %s" % (attempt+1, reply[:60].replace("\n", " ")))
            cmds = extract_commands(reply)
            if not cmds:
                history.append("no commands")
                continue
            for cmd in cmds:
                self.log("$ " + cmd)
                code, out = sh(cmd)
                short = (out or "ok")[-50:]
                self.log("> " + short)
                history.append("%s -> %s" % (cmd, short))
            time.sleep(1)
        task["status"] = "max-attempts"

    def background(self):
        while self.running:
            pending = [t for t in self.tasks if t.get("status") == "pending"]
            if pending and get_key():
                self.stop_current = False
                self.log("working: " + pending[0]["text"][:35])
                self.work_task(pending[0])
                save_tasks(self.tasks)
            else:
                code, temp = sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null")
                t = str(int(temp)//1000) if temp.isdigit() else "?"
                self.log("idle temp=%sC" % t)
            time.sleep(5)

    def on_input(self, text):
        if not text: return
        t = text.lower()
        if t in ("q", "quit", "exit"):
            self.running = False
            return
        if t == "stop":
            self.stop_current = True
            self.log("stop")
            return
        if t == "status":
            self.log("pending=%d key=%s" % (
                len([x for x in self.tasks if x.get("status")=="pending"]),
                "yes" if get_key() else "no"))
            return
        self.tasks.append({"text": text, "status": "pending"})
        save_tasks(self.tasks)
        self.log("queued: " + text[:40])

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
        self.log("Agent ready. Everything you type is a task.")
        threading.Thread(target=self.background, daemon=True).start()
        if curses and sys.stdin.isatty():
            try: curses.wrapper(self.draw)
            except Exception:
                while self.running: time.sleep(1)
        else:
            while self.running: time.sleep(1)

if __name__ == "__main__":
    Agent().run()
