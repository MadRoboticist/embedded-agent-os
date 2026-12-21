#!/usr/bin/env python3
"""
TX1 agent: split-screen, talks to Grok, only runs clearly marked commands.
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
        "max_tokens": 500
    }).encode()
    req = Request("https://api.x.ai/v1/chat/completions", data=data)
    req.add_header("Authorization", "Bearer " + key)
    req.add_header("Content-Type", "application/json")
    try:
        return json.loads(urlopen(req, timeout=40).read().decode())["choices"][0]["message"]["content"]
    except Exception as e:
        return "Grok error: " + str(e)[:100]

def extract_commands(text):
    if not text: return []
    cmds = []
    in_block = False
    for line in text.splitlines():
        raw = line.strip()
        if raw.startswith("```"):
            in_block = not in_block
            continue
        if in_block or raw.startswith("$ ") or raw.startswith("# "):
            cmd = re.sub(r'^[\$#]\s*', '', raw).strip()
            if cmd and not cmd.startswith("```"):
                cmds.append(cmd)
    return cmds[:5]

class Agent:
    def __init__(self):
        self.running = True
        self.lines = []
        self.lock = threading.Lock()
        self.root = os.geteuid() == 0 if hasattr(os, "geteuid") else False

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + str(msg)
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-200:]

    def understand_and_act(self, user_text):
        self.log("you: " + user_text)
        system = (
            "You are the agent on a Jetson TX1 with root access. "
            "Answer the user normally. "
            "If you need to run shell commands, put ONLY the commands inside a ```bash block. "
            "Do not put explanations inside the block. "
            "Example:\n```bash\nls /tmp\n```"
        )
        reply = ask_grok(user_text, system)
        if not reply:
            self.log("No Grok reply (key missing?)")
            return
        display = re.sub(r'```bash.*?```', '[commands]', reply, flags=re.DOTALL)
        for ln in display.splitlines()[:10]:
            if ln.strip():
                self.log(ln)
        cmds = extract_commands(reply)
        if cmds:
            self.log("Running %d command(s)..." % len(cmds))
            for cmd in cmds:
                self.log("$ " + cmd)
                code, out = sh(cmd)
                for ol in (out or "(no output)").splitlines()[-3:]:
                    self.log("  " + ol)
                if code != 0:
                    self.log("  exit " + str(code))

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
                        self.log("root=%s key=%s" % (self.root, "yes" if get_key() else "NO"))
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
        if not get_key():
            self.log("No API key found")
        if curses and sys.stdin.isatty():
            curses.wrapper(self.draw)
        else:
            self.log("No TTY")
            while self.running:
                try:
                    line = input("you> ")
                except (EOFError, KeyboardInterrupt):
                    break
                if line.strip().lower() in ("q", "quit"):
                    break
                self.understand_and_act(line.strip())

if __name__ == "__main__":
    Agent().run()
