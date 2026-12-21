#!/usr/bin/env python3
"""
Agent OS main entry point (CLI).
Logs everything useful, maintains a task queue and current task,
and can be driven from the split-screen layout.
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
    line = f"[{ts}] {msg}"
    with open(AGENT_LOG, "a") as f:
        f.write(line + "\n")
    if also_print:
        print(line)
        sys.stdout.flush()

def say(msg):
    log(f"agent> {msg}")

def load_json(path, default):
    try:
        return json.loads(path.read_text()) if path.exists() else default
    except Exception:
        return default

def save_json(path, data):
    path.write_text(json.dumps(data, indent=2))

def set_current(task):
    save_json(CURRENT_FILE, {"task": task, "updated": time.time(), "status": "running"})

def clear_current():
    save_json(CURRENT_FILE, {"task": None, "updated": time.time(), "status": "idle"})

def add_to_queue(task):
    q = load_json(QUEUE_FILE, [])
    q.append({"task": task, "added": time.time()})
    save_json(QUEUE_FILE, q)

def pop_queue():
    q = load_json(QUEUE_FILE, [])
    if not q:
        return None
    item = q.pop(0)
    save_json(QUEUE_FILE, q)
    return item.get("task")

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
        "torch": False
    }
    try:
        t = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
        info["cpu_temp"] = f"{int(t)//1000}C"
    except Exception:
        pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-only"
        info["torch"] = True
    except Exception:
        pass
    return info

def try_load_bot():
    try:
        from agent import AdaptiveBot
        return AdaptiveBot(conf_threshold=-1.5)
    except Exception as e:
        log(f"AdaptiveBot load failed: {e}")
        return None

def process_command(line, bot, info, goal_ref):
    low = line.lower().strip()
    if not low:
        return
    if low in ("quit", "exit", "bye"):
        say("Shutting down.")
        clear_current()
        sys.exit(0)
    if low == "help":
        say("Commands: status | observe | goal <text> | queue <task> | agent <goal> | chat <query> | pushlogs | quit")
        return
    if low == "status":
        say(f"Goal: {goal_ref[0] or 'none'}")
        say(f"World: {json.dumps(info)}")
        say(f"Local model: {'yes' if bot else 'no'}")
        say(f"Grok: {'yes' if get_key() else 'no'}")
        return
    if low == "observe":
        if bot and hasattr(bot, "hardware"):
            obs = bot.hardware.observe()
            say(f"Observation: {json.dumps(obs, default=str)[:400]}")
        else:
            say(f"Basic: {json.dumps(info)}")
        return
    if low.startswith("goal "):
        goal_ref[0] = line[5:].strip()
        Path("/opt/agent-os/mission.json").write_text(json.dumps({"goal": goal_ref[0], "updated": time.time()}, indent=2))
        say(f"Goal set: {goal_ref[0]}")
        return
    if low.startswith("queue "):
        task = line[6:].strip()
        add_to_queue(task)
        say(f"Queued: {task}")
        return
    if low == "pushlogs":
        say("Pushing logs to repo...")
        subprocess.call(["/opt/agent-os/push-logs.sh"])
        return
    if low.startswith("agent ") or low == "agent":
        g = line[6:].strip() or goal_ref[0]
        if not g:
            say("No goal.")
            return
        set_current(f"agentic: {g}")
        say(f"Running agentic cycle for: {g}")
        if bot and hasattr(bot, "agentic"):
            try:
                bot.agentic.run(g, max_steps=4)
            except Exception as e:
                say(f"Agentic error: {e}")
        else:
            say("Agentic layer not available.")
        clear_current()
        return
    # Default: chat / answer
    set_current(f"chat: {line[:40]}")
    if bot:
        try:
            ans = bot.answer(line)
            say(ans)
        except Exception as e:
            say(f"Error: {e}")
    else:
        say("Local model offline. Install torch or set Grok key.")
    clear_current()

def main():
    # Init files
    if not QUEUE_FILE.exists():
        save_json(QUEUE_FILE, [])
    clear_current()
    if not INPUT_FIFO.exists():
        try:
            os.mkfifo(INPUT_FIFO)
        except Exception:
            pass

    info = probe_world()
    log("=== Agent OS starting ===")
    say(f"Hello. Agent OS on {info['hostname']}.")
    say(f"Temp={info['cpu_temp']} online={info['online']} gpu={info['gpu']}")
    if info["torch"]:
        say("Local open-weights model available. Grok used only on low confidence.")
    else:
        say("Local model not loaded (torch missing).")
    if get_key():
        say("Grok fallback ready.")
    else:
        say("No Grok key set.")

    bot = try_load_bot()
    goal_ref = [""]
    mission = Path("/opt/agent-os/mission.json")
    if mission.exists():
        try:
            goal_ref[0] = json.loads(mission.read_text()).get("goal", "")
            if goal_ref[0]:
                say(f"Loaded goal: {goal_ref[0]}")
        except Exception:
            pass

    say("Ready. Split-screen panes show output / input / queue / current task.")
    say("Type commands in the input pane or here. 'help' for list.")

    # Background thread that drains the FIFO for the input pane
    def fifo_reader():
        while True:
            try:
                with open(INPUT_FIFO, "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            log(f"you> {line}")
                            process_command(line, bot, info, goal_ref)
            except Exception:
                time.sleep(0.5)

    threading.Thread(target=fifo_reader, daemon=True).start()

    # Also accept direct stdin (when run alone)
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            say("Shutting down.")
            clear_current()
            break
        if line:
            process_command(line, bot, info, goal_ref)

if __name__ == "__main__":
    main()
