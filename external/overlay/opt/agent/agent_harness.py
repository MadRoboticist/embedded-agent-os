#!/usr/bin/env python3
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
        try:
            open(LOG,"a").write(line+"\n")
        except Exception: pass

    def save(self):
        try: json.dump(self.state, open(STATE,"w"), indent=2)
        except Exception: pass

    def sh(self, cmd):
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
            return r.returncode==0, (r.stdout+r.stderr).strip()
        except Exception as e:
            return False, str(e)

    def integrate(self):
        self.log("Integrating")
        steps = self.state.setdefault("steps", [])
        if "self_copy" not in steps:
            try:
                dst = AGENT_DIR + "/agent_harness.py"
                shutil.copy2(os.path.abspath(__file__), dst)
                brain = os.path.join(os.path.dirname(__file__), "local_brain.py")
                if os.path.exists(brain):
                    shutil.copy2(brain, AGENT_DIR + "/local_brain.py")
                sm = os.path.join(os.path.dirname(__file__), "self_modify.py")
                if os.path.exists(sm):
                    shutil.copy2(sm, AGENT_DIR + "/self_modify.py")
                self.log("Copied to " + AGENT_DIR)
                steps.append("self_copy"); self.save()
            except Exception as e:
                self.log("copy: "+str(e))
        if "systemd" not in steps:
            unit = "[Unit]\nDescription=Agent OS\nAfter=network.target\n[Service]\nExecStart=/usr/bin/python3 /opt/agent-os/agent_harness.py\nRestart=on-failure\n[Install]\nWantedBy=multi-user.target\n"
            try:
                open("/etc/systemd/system/agent-os.service","w").write(unit)
                self.sh("systemctl daemon-reload")
                self.sh("systemctl enable agent-os.service")
                self.log("Service enabled")
                steps.append("systemd"); self.save()
            except Exception as e:
                self.log("systemd: "+str(e))
        self.log("Ready. Type improve to self-modify.")
        tick=0
        while self.running:
            tick+=1
            if self.brain and tick%3==0:
                self.log("observe: "+self.brain.think("t"+str(tick)))
            time.sleep(8)

    def do_self_mod(self):
        try:
            from self_modify import append_log
            append_log("/opt/agent-os/improvement_log.txt", "mod "+time.strftime("%H:%M:%S"))
            self.log("Self-modified: wrote improvement_log.txt")
        except Exception as e:
            self.log("self-mod failed: "+str(e))

    def get_key(self):
        k=os.environ.get("XAI_API_KEY","").strip()
        if k: return k
        p=os.path.expanduser("~/.xai_key")
        return open(p).read().strip() if os.path.exists(p) else ""

    def grok(self, text):
        key=self.get_key()
        if not key: return "No key"
        model=self.state.get("model") or "grok-4"
        data=json.dumps({"model":model,"messages":[{"role":"user","content":text}],"max_tokens":60}).encode()
        req=Request("https://api.x.ai/v1/chat/completions",data=data)
        req.add_header("Authorization","Bearer "+key)
        req.add_header("Content-Type","application/json")
        try:
            return json.loads(urlopen(req,timeout=12).read().decode())["choices"][0]["message"]["content"]
        except Exception as e:
            return str(e)[:60]

    def on_input(self, text):
        if not text: return
        t=text.lower()
        if t in ("q","quit","exit"):
            self.running=False
            return
        if t=="improve":
            self.do_self_mod()
            return
        if t=="status":
            b=self.brain.status() if self.brain else "none"
            self.log("steps="+",".join(self.state.get("steps",[]))+" "+b)
            return
        if t.startswith("model "):
            self.state["model"]=text[6:].strip(); self.save()
            self.log("model set")
            return
        self.log("you: "+text)
        for ln in self.grok(text).splitlines():
            self.log(ln)

    def draw(self, stdscr):
        curses.curs_set(1); stdscr.timeout(200)
        h,w=stdscr.getmaxyx(); split=h-4
        top=curses.newwin(split,w,0,0); bot=curses.newwin(4,w,split,0)
        buf=""
        while self.running:
            top.erase(); top.box(); top.addstr(0,2," agent ")
            with self.lock:
                show=self.lines[-(split-2):]
            for i,ln in enumerate(show):
                if i+1<split-1:
                    try: top.addstr(i+1,1,ln[:w-2])
                    except: pass
            top.noutrefresh()
            bot.erase(); bot.box(); bot.addstr(0,2," you ")
            try: bot.addstr(1,1,("> "+buf)[:w-2])
            except: pass
            bot.noutrefresh(); curses.doupdate()
            c=stdscr.getch()
            if c in (10,13):
                self.on_input(buf.strip()); buf=""
            elif c in (127,8,curses.KEY_BACKSPACE):
                buf=buf[:-1]
            elif 32<=c<=126:
                buf+=chr(c)
            elif c==3:
                self.running=False

    def start(self):
        if self.has_tty and curses:
            curses.wrapper(self.draw)
        else:
            while self.running: time.sleep(5)

if __name__=="__main__":
    Harness().start()
