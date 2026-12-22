#!/usr/bin/env python3
"""
Agent OS main entry point (CLI). Python 3.5 compatible (Ubuntu 16.04 / Jetson TX1).
Input is plain English. Runs with root, logs everything,
maintains a task queue, and can self-install GPU/PyTorch.
Stays alive even when stdin is not a terminal (service mode).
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
    except Exception:
        pass
    if also_print:
        print(line)
        sys.stdout.flush()

def say(msg):
    log("agent> " + msg)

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

def run_setup_gpu():
    script = "/opt/agent-os/setup-gpu.sh"
    if not Path(script).exists():
        say("setup-gpu.sh missing. Re-run the install script.")
        return
    set_current("setup-gpu (PyTorch/CUDA)")
    say("Starting GPU/PyTorch setup (root). This can take a while...")
    say("Log: /opt/agent-os/logs/setup-gpu.log")
    try:
        subprocess.check_call(["sudo", "bash", script])
        say("Setup script finished. Check the log for details.")
    except Exception as e:
        say("Setup failed: {}".format(e))
    clear_current()
    info = probe_world()
    say("After setup — torch={} cuda={} gpu={}".format(info["torch"], info["cuda"], info["gpu"]))

def interpret(text):
    t = text.lower().strip()
    if any(w in t for w in ("quit", "exit", "bye", "shutdown", "stop the agent")):
        return "quit", None
    if any(w in t for w in ("help", "what can you do", "commands", "how do i")):
        return "help", None
    if any(w in t for w in ("status", "how are you", "what's your status", "system status", "are you ready")):
        return "status", None
    if any(w in t for w in ("setup gpu", "install torch", "install pytorch", "enable cuda", "use the gpu", "setupgpu", "get pytorch working")):
        return "setupgpu", None
    if any(w in t for w in ("observe", "what do you see", "sensors", "look around", "hardware status")):
        return "observe", None
    if any(w in t for w in ("push logs", "upload logs", "pushlogs", "send logs")):
        return "pushlogs", None
    if t.startswith("goal ") or "set goal" in t or "my goal is" in t or "i want you to" in t:
        for prefix in ("goal ", "set goal to ", "set goal ", "my goal is ", "i want you to "):
            if prefix in t:
                goal = text[t.find(prefix) + len(prefix):].strip()
                return "goal", goal
        return "goal", text
    if "queue" in t or "add task" in t or "remember to" in t:
        task = text
        for prefix in ("queue ", "add task ", "remember to "):
            if t.startswith(prefix):
                task = text[len(prefix):].strip()
                break
        return "queue", task
    if any(w in t for w in ("do it", "run agent", "execute", "go ahead", "start working", "agent ")):
        goal = text
        if t.startswith("agent "):
            goal = text[6:].strip()
        return "agent", goal
    return "chat", text

def process_input(line, bot, info, goal_ref):
    if not line.strip():
        return
    intent, arg = interpret(line)

    if intent == "quit":
        say("Shutting down.")
        clear_current()
        os._exit(0)
    if intent == "help":
        say("Just talk to me in plain English.")
        say("Examples: 'what's your status?', 'install pytorch so you can use the GPU', 'set a goal to explore the room', 'queue a task to check the camera', 'push the logs'.")
        return
    if intent == "status":
        say("Goal: {}".format(goal_ref[0] or "none"))
        say("Root: {} | L4T: {}".format(info.get("root"), str(info.get("l4t", "?"))[:40]))
        say("torch={} cuda={} gpu={}".format(info.get("torch"), info.get("cuda"), info.get("gpu")))
        say("Grok: {} | online={}".format("yes" if get_key() else "no", info.get("online")))
        return
    if intent == "setupgpu":
        say("Understood — I'll try to install PyTorch/CUDA so I can use the GPU.")
        run_setup_gpu()
        return
    if intent == "observe":
        if bot and hasattr(bot, "hardware"):
            obs = bot.hardware.observe()
            say("Here's what I see: {}".format(json.dumps(obs, default=str)[:400]))
        else:
            say("Basic probe: {}".format(json.dumps(info)))
        return
    if intent == "goal":
        goal_ref[0] = arg or line
        Path("/opt/agent-os/mission.json").write_text(json.dumps({"goal": goal_ref[0], "updated": time.time()}, indent=2))
        say("Goal set: {}".format(goal_ref[0]))
        return
    if intent == "queue":
        add_to_queue(arg or line)
        say("Queued: {}".format(arg or line))
        return
    if intent == "pushlogs":
        say("Pushing logs to the repo...")
        subprocess.call(["/opt/agent-os/push-logs.sh"])
        return
    if intent == "agent":
        g = arg or goal_ref[0]
        if not g:
            say("I don't have a goal yet. Tell me what you want me to do.")
            return
        set_current("agentic: {}".format(g))
        say("Working on: {}".format(g))
        if bot and hasattr(bot, "agentic"):
            try:
                bot.agentic.run(g, max_steps=4)
            except Exception as e:
                say("Agentic error: {}".format(e))
        else:
            say("Agentic layer not fully available yet.")
        clear_current()
        return

    set_current("thinking: {}".format(line[:40]))
    if bot:
        try:
            ans = bot.answer(line)
            say(ans)
        except Exception as e:
            say("Error: {}".format(e))
    else:
        say("I don't have my local model loaded yet. You can say 'install pytorch so you can use the GPU' and I'll try to set it up.")
    clear_current()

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
    say("L4T: {}".format(str(info["l4t"])[:60]))
    say("Temp={} online={} torch={} cuda={}".format(info["cpu_temp"], info["online"], info["torch"], info["cuda"]))
    if info["torch"] and info["cuda"]:
        say("Local open-weights model is ready on the GPU. I'll use Grok only when I'm not confident.")
    else:
        say("Local model isn't ready yet. You can say 'install pytorch so you can use the GPU' and I'll try.")
    if get_key():
        say("Grok fallback is available.")
    else:
        say("No Grok key set (optional).")

    bot = try_load_bot()
    goal_ref = [""]
    mission = Path("/opt/agent-os/mission.json")
    if mission.exists():
        try:
            goal_ref[0] = json.loads(mission.read_text()).get("goal", "")
            if goal_ref[0]:
                say("Loaded goal: {}".format(goal_ref[0]))
        except Exception:
            pass

    say("Ready. Just type what you want.")

    def fifo_reader():
        while True:
            try:
                with open(str(INPUT_FIFO), "r") as f:
                    for line in f:
                        line = line.strip()
                        if line:
                            log("you> " + line)
                            process_input(line, bot, info, goal_ref)
            except Exception:
                time.sleep(0.5)

    threading.Thread(target=fifo_reader, daemon=True).start()

    # Only read stdin if we actually have a terminal. Otherwise stay alive on the FIFO.
    if sys.stdin.isatty():
        while True:
            try:
                line = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                say("Shutting down.")
                clear_current()
                break
            if line:
                process_input(line, bot, info, goal_ref)
    else:
        say("Running in service mode (no terminal). Input via FIFO / tmux panes.")
        while True:
            time.sleep(60)

if __name__ == "__main__":
    main()
