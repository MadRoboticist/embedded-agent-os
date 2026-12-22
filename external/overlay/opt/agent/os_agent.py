#!/usr/bin/env python3
"""
Agent OS main entry point (CLI). Python 3.5 compatible (Ubuntu 16.04 / Jetson TX1).
Input is plain English. Uses a simple file (not FIFO) so input always arrives.
Responds even if AdaptiveBot fails to load.
"""
import os
import sys
import time
import json
import subprocess
import threading
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/agent-os")
sys.path.insert(0, "/opt/agent")

LOG_DIR = Path("/opt/agent-os/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
AGENT_LOG = LOG_DIR / "agent.log"
QUEUE_FILE = LOG_DIR / "queue.json"
CURRENT_FILE = LOG_DIR / "current.json"
INPUT_FILE = LOG_DIR / "input.txt"

def log(msg, also_print=True):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = "[{}] {}".format(ts, msg)
    try:
        with open(str(AGENT_LOG), "a") as f:
            f.write(line + "\n")
            f.flush()
    except Exception:
        pass
    if also_print:
        print(line)
        sys.stdout.flush()

def say(msg):
    log("agent> " + str(msg))

def load_json(path, default):
    try:
        return json.loads(path.read_text()) if path.exists() else default
    except Exception:
        return default

def save_json(path, data):
    try:
        path.write_text(json.dumps(data, indent=2))
    except Exception:
        pass

def set_current(task):
    save_json(CURRENT_FILE, {"task": task, "updated": time.time(), "status": "running"})

def clear_current():
    save_json(CURRENT_FILE, {"task": None, "updated": time.time(), "status": "idle"})

def add_to_queue(task):
    q = load_json(QUEUE_FILE, [])
    q.append({"task": task, "added": time.time()})
    save_json(QUEUE_FILE, q)

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k:
        return k
    p = Path.home() / ".xai_key"
    return p.read_text().strip() if p.exists() else ""

def probe_world():
    info = {
        "hostname": subprocess.getoutput("hostname").strip() or "unknown",
        "online": subprocess.call("ping -c 1 -W 2 8.8.8.8 >/dev/null 2>&1", shell=True) == 0,
        "cpu_temp": "?",
        "gpu": "none",
        "torch": False,
        "cuda": False,
        "root": os.geteuid() == 0,
        "l4t": "unknown"
    }
    try:
        t = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
        info["cpu_temp"] = "{}C".format(int(t) // 1000)
    except Exception:
        pass
    try:
        if Path("/etc/nv_tegra_release").exists():
            info["l4t"] = Path("/etc/nv_tegra_release").read_text().strip()[:80]
    except Exception:
        pass
    try:
        import torch
        info["torch"] = True
        info["cuda"] = torch.cuda.is_available()
        info["gpu"] = torch.cuda.get_device_name(0) if info["cuda"] else "cpu-only"
    except Exception:
        pass
    return info

def try_load_bot():
    try:
        from agent import AdaptiveBot
        return AdaptiveBot(conf_threshold=-1.5)
    except Exception as e:
        log("AdaptiveBot load failed: {}".format(e))
        return None

def simple_reply(text, info):
    t = text.lower()
    if any(w in t for w in ("status", "how are you", "what is going on", "hello", "hi", "wtf")):
        return "I'm the Agent OS on {}. Local model not loaded. Online={}. Temp={}.".format(
            info.get("hostname"), info.get("online"), info.get("cpu_temp"))
    if any(w in t for w in ("exit", "quit", "bye")):
        return "EXIT"
    if "help" in t:
        return "Just type plain English. Try: status, install pytorch, set a goal, push logs, exit."
    return "Got it: '{}'. Local brain is offline. Say 'status' or 'install pytorch so you can use the GPU'.".format(text)

def process_input(line, bot, info, goal_ref):
    if not line.strip():
        return
    log("received: " + line)
    t = line.lower().strip()

    if any(w in t for w in ("quit", "exit", "bye")):
        say("Shutting down.")
        clear_current()
        os._exit(0)

    if bot:
        try:
            ans = bot.answer(line)
            say(ans)
            return
        except Exception as e:
            say("Bot error: {}".format(e))

    reply = simple_reply(line, info)
    if reply == "EXIT":
        say("Shutting down.")
        clear_current()
        os._exit(0)
    say(reply)

def main():
    if not QUEUE_FILE.exists():
        save_json(QUEUE_FILE, [])
    clear_current()
    # Clear any old input
    try:
        INPUT_FILE.write_text("")
    except Exception:
        pass

    info = probe_world()
    log("=== Agent OS starting ===")
    say("Hello. I'm the Agent OS on {} (root={}).".format(info["hostname"], info["root"]))
    say("Talk to me in plain English in the input pane.")
    say("Temp={} online={} torch={}".format(info["cpu_temp"], info["online"], info["torch"]))
    if not info["torch"]:
        say("Local model isn't ready yet (Python 3.5 or torch missing).")
    if get_key():
        say("Grok fallback is available.")
    else:
        say("No Grok key set (optional).")

    bot = try_load_bot()
    goal_ref = [""]

    say("Ready. Just type what you want.")

    # Poll the input file
    last_size = 0
    while True:
        try:
            if INPUT_FILE.exists():
                data = INPUT_FILE.read_text()
                if len(data) > last_size:
                    new = data[last_size:]
                    last_size = len(data)
                    for line in new.splitlines():
                        line = line.strip()
                        if line:
                            log("you> " + line)
                            process_input(line, bot, info, goal_ref)
        except Exception as e:
            log("input error: {}".format(e))
        time.sleep(0.3)

if __name__ == "__main__":
    main()
