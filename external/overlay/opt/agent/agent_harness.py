#!/usr/bin/env python3
"""
Agent with closed self-improvement loop.
'evolve <goal>' asks Grok for a code change, writes it, runs it.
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
        self.state = {"steps": [], "goal": "", "model": "", "evolutions": 0}
        if os.path.exists(STATE):
            try: self.state.update(json.load(open(STATE)))
            except Exception: pass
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
            self.log("brain: " + str(e))
        threading.Thread(target=self.integrate, daemon=True).start()

    def log(self, msg):
        line = "[" + time.strftime("%H:%M:%S") + "] " + str(msg)
        with self.lock:
            self.lines.append(line)
            self.lines = self.lines[-400:]
        try: open(LOG, "a").write(line + "\n")
        except Exception: pass

    def save(self):
        try: json.dump(self.state, open(STATE, "w"), indent=2)
        except Exception: pass

    def get_key(self):
        k = os.environ.get("XAI_API_KEY", "").strip()
        if k: return k
        p = os.path.expanduser("~/.xai_key")
        return open(p).read().strip() if os.path.exists(p) else ""

    def grok(self, text, system="You are helping an agent improve its own Python code. Return ONLY valid Python code, no markdown."):
        key = self.get_key()
        if not key: return None
        model = self.state.get("model") or "grok-4"
        data = json.dumps({
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": text}
            ],
            "max_tokens": 800
        }).encode()
        req = Request("https://api.x.ai/v1/chat/completions", data=data)
        req.add_header("Authorization", "Bearer " + key)
        req.add_header("Content-Type", "application/json")
        try:
            return json.loads(urlopen(req, timeout=30).read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            self.log("grok error: " + str(e)[:80])
            return None

    def evolve(self, goal):
        self.log("Evolving toward: " + goal)
        prompt = (
            "Write a short Python module (max 40 lines) that helps an embedded agent "
            "with this goal: " + goal + ". "
            "It should define a function run() that returns a string status. "
            "No markdown, no explanation, only code."
        )
        code = self.grok(prompt)
        if not code or "def " not in code:
            self.log("No usable code returned")
            return
        if "```" in code:
            code = code.split("```")[1]
            if code.startswith("python"):
                code = code[6:]
        path = os.path.join(AGENT_DIR, "evolved_" + str(int(time.time())) + ".py")
        try:
            open(path, "w").write(code)
            self.log("Wrote " + path)
            import importlib.util
            spec = importlib.util.spec_from_file_location("evolved", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            if hasattr(mod, "run"):
                result = mod.run()
                self.log("Evolved run(): " + str(result))
            self.state["evolutions"] = self.state.get("evolutions", 0) + 1
            self.save()
            self.log("Evolution " + str(self.state["evolutions"]) + " complete")
        except Exception as e:
            self.log("Evolve failed: " + str(e)[:100])

    def integrate(self):
        self.log("Integrating")
        steps = self.state.setdefault("steps", [])
        if "self_copy" not in steps:
            try:
                dst = AGENT_DIR + "/agent_harness.py"
                shutil.copy2(os.path.abspath(__file__), dst)
                for extra in ("local_brain.py", "self_modify.py"):
                    src = os.path.join(os.path.dirname(__file__), extra)
                    if os.path.exists(src):
                        shutil.copy2(src, AGENT_DIR + "/" + extra)
                self.log("Copied to " + AGENT_DIR)
                steps.append("self_copy")
                self.save()
            except Exception as e:
                self.log("copy: " + str(e))
        if "systemd" not in steps:
            unit = "[Unit]\nDescription=Agent OS\nAfter=network.target\n[Service]\nExecStart=/usr/bin/python3 /opt/agent-os/agent_harness.py\nRestart=on-failure\n[Install]\nWantedBy=multi-user.target\n"
            try:
                open("/etc/systemd/system/agent-os.service", "w").write(unit)
                subprocess.call(["systemctl", "daemon-reload"])
                subprocess.call(["systemctl", "enable", "agent-os.service"])
                self.log("Service enabled")
                steps.append("systemd")
                self.save()
            except Exception as e:
                self.log("systemd: " + str(e))
        self.log("Ready. Type: evolve <goal>")
        while self.running:
            time.sleep(10)

    def on_input(self, text):
        if not text: return
        t = text.lower()
        if t in ("q", "quit", "exit"):
            self.running = False
            return
        if t == "status":
            self.log("evolutions=" + str(self.state.get("evolutions", 0)) + " steps=" + ",".join(self.state.get("steps", [])))
            return
        if t.startswith("evolve "):
            self.evolve(text[7:].strip())
            return
        if t.startswith("model "):
            self.state["model"] = text[6:].strip()
            self.save()
            self.log("model set")
            return
        self.log("you: " + text)
        ans = self.grok(text, system="Be concise.")
        if ans:
            for ln in ans.splitlines():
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
            if c in (10, 13):
                self.on_input(buf.strip()); buf = ""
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
            while self.running:
                time.sleep(5)

if __name__ == "__main__":
    Harness().start()
