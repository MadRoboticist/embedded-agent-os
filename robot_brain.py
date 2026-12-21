#!/usr/bin/env python3
"""
TX1 agent: split-screen CLI + background loop.
Talks to Grok, runs marked commands, and works on its own.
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

def sh(cmd, timeout=60):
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
    except Exception as e:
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
            cmd = re.sub(r'^[\$]\s*', '', raw).strip()
            if cmd and not cmd.startswith("```"):
                cmds.append(cmd)
    return cmds[:4]

class Agent:
    def __init__(self):
        self.running = True
        self.lines = []
        self.lock = threading.Lock()
        self.root = os.geteuid() == 0 if hasattr(os, "geteuid") else False
        self.goal = "monitor the system and improve myself when possible"

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + str(msg)
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-250:]

    def background(self):
        tick = 0
        while self.running:
            tick += 1
            if tick % 4 == 0:
                code, disk = sh("df -h / | tail -1")
                code, temp = sh("cat /sys/class/thermal/thermal_zone0/temp 2>/dev/null")
                t = str(int(temp)//1000) + "C" if temp.isdigit() else "?"
                code, ip = sh("hostname -I")
                self.log("bg: temp=%s disk=%s ip=%s" % (t, disk.split()[3] if disk else "?", ip.split()[0] if ip else "?"))
            if tick % 12 == 0 and get_key():
                self.log("bg: asking for a small improvement...")
                reply = ask_grok(
                    "Suggest ONE safe shell command that improves or checks this Jetson TX1. Put it in a ```bash block.",
                    "Reply with only a ```bash block containing one command."
                )
                if reply:
                    cmds = extract_commands(reply)
                    if cmds:
                        cmd = cmds[0]
                        self.log("bg: trying " + cmd)
                        code, out = sh(cmd)
                        self.log("bg: result " + (out[-80:] if out else "ok"))
            time.sleep(5)

    def understand_and_act(self, user_text):
        self.log("you: " + user_text)
        system = (
            "You are the agent on a Jetson TX1 with root. "
            "Answer normally. If you need commands, put ONLY them in a ```bash block."
        )
        reply = ask_grok(user_text, system)
        if not reply:
            self.log("No Grok reply")
            return
        display = re.sub(r'```bash.*?```', '[cmd]', reply, flags=re.DOTALL)
        for ln in display.splitlines()[:8]:
            if ln.strip():
                self.log(ln)
        cmds = extract_commands(reply)
        for cmd in cmds:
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
            top.erase()
            top.box()
            top.addstr(0, 2, " agent ")
            with self.lock:
                show = self.lines[-(split-2):]
            for i, ln in enumerate(show):
                if i + 1 < split - 1:
                    try: top.addstr(i+1, 1, ln[:w-2])
                    except curses.error: pass
            top.noutrefresh()
            bot.erase()
            bot.box()
            bot.addstr(0, 2, " you ")
            try: bot.addstr(1, 1, ("> " + buf)[:w-2])
            except curses.error: pass
            bot.noutrefresh()
            curses.doupdate()
            c = stdscr.getch()
            if c == -1: continue
            if c in (10, 13):
                text = buf.strip()
                buf = ""
                if text:
                    t = text.lower()
                    if t in ("q", "quit", "exit"):
                        self.running = False
                        self.log("bye")
                    elif t == "status":
                        self.log("root=%s key=%s goal=%s" % (self.root, "yes" if get_key() else "NO", self.goal))
                    elif t.startswith("goal "):
                        self.goal = text[5:].strip()
                        self.log("goal set: " + self.goal)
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
        self.log("Background loop started.")
        threading.Thread(target=self.background, daemon=True).start()
        if not get_key():
            self.log("No API key found")
        if curses and sys.stdin.isatty():
            curses.wrapper(self.draw)
        else:
            while self.running:
                time.sleep(1)

if __name__ == "__main__":
    Agent().run()
