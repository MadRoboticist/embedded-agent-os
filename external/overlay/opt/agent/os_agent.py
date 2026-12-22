#!/usr/bin/env python3
"""
Agent OS main entry point (CLI). Python 3.5 compatible (Ubuntu 16.04 / Jetson TX1).
Input is plain English. Runs with root, logs everything,
maintains a task queue, and can self-install GPU/PyTorch.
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
INPUT_FIFO = LOG_DIR / "input.fifo"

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
    if "status" in t or "how are you" in t or "what is going on" in t or "hello" in t or "hi" in t:
        return "I'm the Agent OS on {}. Local model not loaded (Python 3.5 / no torch). Online={}. Temp={}.".format(
            info.get("hostname"), info.get("online"), info.get("cpu_temp"))
    if "exit" in t or "quit" in t or "bye" in t:
        return "EXIT"
    if "help" in t:
        return "Just type plain English. Try: status, install pytorch, set a goal, push logs, exit."
    return "Got it: '{}'. Local brain is offline right now. Say 'status' or 'install pytorch so you can use the GPU'.".format(text)

def process_input(line, bot, info, goal_ref):
    if not line.strip():
        return
    log("received: " + line)
    t = line.lower().strip()

    if t in ("quit", "exit", "bye") or "exit" in t or "quit" in t:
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

    # Fallback simple replies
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
    if not INPUT_FIFO.exists():
        try:
            os.mkfifo(str(INPUT_FIFO))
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

    def fifo_reader():
        log("FIFO reader started")
        while True:
            try:
                with open(str(INPUT_FIFO), "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            log("you> " + line)
                            process_input(line, bot, info, goal_ref)
            except Exception as e:
                log("FIFO error: {}".format(e))
                time.sleep(0.5)

    threading.Thread(target=fifo_reader, daemon=True).start()

    # Service mode: stay alive
    say("Running in service mode. Input via the you> pane.")
    while True:
        time.sleep(30)

if __name__ == "__main__":
    main()
