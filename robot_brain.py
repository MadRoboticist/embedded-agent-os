#!/usr/bin/env python3
"""
TX1 agent: iterative task solver.
Keeps working a task until proven complete or user stops it.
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
        self.stop_current = False

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + msg
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-500:]

    def work_task(self, task):
        history = []
        for attempt in range(12):
            if not self.running or self.stop_current:
                self.log("stopped by user")
                task["status"] = "stopped"
                return
            prompt = "Task: " + task["text"] + "\n"
            if history:
                prompt += "Previous attempts and results:\n" + "\n".join(history[-6:]) + "\n"
            prompt += "Continue. If the task is fully complete and proven, reply with exactly DONE. Otherwise give the next shell commands in a ```bash block."
            reply = ask_grok(prompt, "You are the TX1 agent with root. Solve the task iteratively. Reply DONE only when proven complete.")
            if not reply:
                self.log("no grok reply")
                time.sleep(5)
                continue
            if "DONE" in reply.upper() and len(reply.strip()) < 30:
                self.log("task proven complete")
                task["status"] = "done"
                return
            self.log("attempt %d: %s" % (attempt+1, reply[:80].replace("\n"," ")))
            cmds = extract_commands(reply)
            results = []
            for cmd in cmds:
                self.log("$ " + cmd)
                code, out = sh(cmd)
                short = (out or "")[-70:]
                self.log("> %s" % short)
                results.append("%s => %s" % (cmd, short))
            history.append("Attempt %d results: %s" % (attempt+1, "; ".join(results)))
            time.sleep(2)
        self.log("max attempts reached")
        task["status"] = "max-attempts"

    def background(self):
        while self.running:
            pending = [t for t in self.tasks if t.get("status") == "pending"]
            if pending and get_key():
                task = pending[0]
                self.stop_current = False
                self.log("starting: " + task["text"][:40])
                self.work_task(task)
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
            self.log("stop requested")
            return
        if t == "status":
            pending = len([x for x in self.tasks if x.get("status")=="pending"])
            self.log("pending=%d key=%s" % (pending, "yes" if get_key() else "no"))
            return
        if t == "tasks":
            for tk in self.tasks[-6:]:
                self.log("[%s] %s" % (tk.get("status"), tk.get("text","")[:35]))
            return
        if t.startswith("task "):
            self.tasks.append({"text": text[5:].strip(), "status": "pending"})
            save_tasks(self.tasks)
            self.log("queued")
            return
        self.log("you: " + text)
        ans = ask_grok(text)
        if ans:
            for ln in ans.splitlines()[:4]:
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
            top.erase(); top.box(); top.addstr(0,2," TX1 agent ")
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
                buf = buf[:-1]
            elif 32<=c<=126:
                buf += chr(c)
            elif c==3:
                self.running=False

    def run(self):
        self.log("Iterative agent ready. task <job> | stop | status")
        threading.Thread(target=self.background, daemon=True).start()
        if curses and sys.stdin.isatty():
            try:
                curses.wrapper(self.draw)
            except Exception:
                while self.running: time.sleep(1)
        else:
            while self.running: time.sleep(1)

if __name__ == "__main__":
    Agent().run()
