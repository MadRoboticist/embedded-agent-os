#!/usr/bin/env python3
"""
TX1 agent with task queue + background worker + split-screen CLI.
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

TASKS = "/opt/agent-os/tasks.json"
try:
    os.makedirs("/opt/agent-os")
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
    for p in (os.path.expanduser("~/.xai_key"), "/root/.xai_key", "/home/ubuntu/.xai_key"):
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
        "max_tokens": 400
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        return json.loads(urlopen(req, timeout=30).read().decode())["choices"][0]["message"]["content"]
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
            if cmd and not cmd.startswith("```"):
                cmds.append(cmd)
    return cmds[:4]

def load_tasks():
    if os.path.exists(TASKS):
        try: return json.load(open(TASKS))
        except Exception: pass
    return []

def save_tasks(tasks):
    try: json.dump(tasks, open(TASKS, "w"), indent=2)
    except Exception: pass

class Agent:
    def __init__(self):
        self.running = True
        self.lines = []
        self.lock = threading.Lock()
        self.root = os.geteuid() == 0 if hasattr(os, "geteuid") else False
        self.tasks = load_tasks()

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + str(msg)
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-300:]

    def add_task(self, text):
        self.tasks.append({"id": int(time.time()), "text": text, "status": "pending"})
        save_tasks(self.tasks)
        self.log("task queued: " + text)

    def background(self):
        tick = 0
        while self.running:
            tick += 1
            if tick % 4 == 0:
                code, temp = sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null")
                t = str(int(temp)//1000) + "C" if temp.isdigit() else "?"
                pending = len([x for x in self.tasks if x["status"] == "pending"])
                self.log("bg: temp=%s pending_tasks=%d" % (t, pending))
            pending = [x for x in self.tasks if x["status"] == "pending"]
            if pending and get_key():
                task = pending[0]
                self.log("bg: working on: " + task["text"][:60])
                reply = ask_grok(
                    "Task: " + task["text"] + "\nDo it. Put any shell commands in a ```bash block.",
                    "You are the agent on a Jetson TX1 with root. Fulfill the task."
                )
                if reply:
                    self.log("bg: " + reply[:120].replace("\n", " | "))
                    for cmd in extract_commands(reply):
                        self.log("bg $ " + cmd)
                        code, out = sh(cmd)
                        self.log("bg result: " + (out[-60:] if out else "ok"))
                task["status"] = "done"
                save_tasks(self.tasks)
                self.log("bg: task done")
            time.sleep(5)

    def understand_and_act(self, user_text):
        self.log("you: " + user_text)
        low = user_text.lower()
        if low.startswith("task ") or low.startswith("add task "):
            job = user_text.split(" ", 1)[1] if " " in user_text else user_text
            self.add_task(job)
            return
        if low == "tasks":
            if not self.tasks:
                self.log("no tasks")
            for t in self.tasks[-10:]:
                self.log("#%s [%s] %s" % (t["id"], t["status"], t["text"][:50]))
            return
        reply = ask_grok(user_text, "Answer normally. Commands only in ```bash blocks.")
        if not reply:
            self.log("No reply")
            return
        display = re.sub(r'```bash.*?```', '[cmd]', reply, flags=re.DOTALL)
        for ln in display.splitlines()[:6]:
            if ln.strip(): self.log(ln)
        for cmd in extract_commands(reply):
            self.log("$ " + cmd)
            code, out = sh(cmd)
            for ol in (out or "").splitlines()[-2:]:
                self.log("  " + ol)

    def draw(self, stdscr):
        curses.curs_set(1)
        stdscr.timeout(150)
        h, w = stdscr.getmaxyx()
        split = h - 4
        top = curses.newwin(split, w, 0, 0)
        bot = curses.newwin(4, w, split, 0)
        buf = ""
        while self.running:
            top.erase(); top.box(); top.addstr(0, 2, " agent ")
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
            if c == -1: continue
            if c in (10, 13):
                text = buf.strip(); buf = ""
                if text:
                    t = text.lower()
                    if t in ("q", "quit", "exit"):
                        self.running = False
                        self.log("bye")
                    elif t == "status":
                        pending = len([x for x in self.tasks if x["status"]=="pending"])
                        self.log("root=%s key=%s pending=%d" % (self.root, "yes" if get_key() else "NO", pending))
                    else:
                        threading.Thread(target=self.understand_and_act, args=(text,)).start()
            elif c in (127, 8, curses.KEY_BACKSPACE):
                buf = buf[:-1]
            elif 32 <= c <= 126:
                buf += chr(c)
            elif c == 3:
                self.running = False

    def run(self):
        self.log("TX1 agent ready. root=%s" % self.root)
        self.log("Task queue active. Type: task <job>   or just talk.")
        threading.Thread(target=self.background, daemon=True).start()
        if curses and sys.stdin.isatty():
            curses.wrapper(self.draw)
        else:
            while self.running:
                time.sleep(1)

if __name__ == "__main__":
    Agent().run()
