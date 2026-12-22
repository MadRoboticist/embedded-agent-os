#!/usr/bin/env python3
"""
Agent OS (Python 3.5). Can run detection and setup steps.
"""
import os
import sys
import time
import subprocess
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/agent-os")

LOG_DIR = Path("/opt/agent-os/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
AGENT_LOG = LOG_DIR / "agent.log"
INPUT_FILE = LOG_DIR / "input.txt"
GOAL_FILE = LOG_DIR / "goal.txt"

def log(msg):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = "[{}] {}".format(ts, msg)
    try:
        with open(str(AGENT_LOG), "a") as f:
            f.write(line + "\n")
            f.flush()
    except Exception:
        pass
    print(line)
    sys.stdout.flush()

def say(msg):
    log("agent> " + str(msg))

def ensure_input_file():
    if not INPUT_FILE.exists():
        INPUT_FILE.write_text("")
    try:
        os.chmod(str(INPUT_FILE), 0o666)
    except Exception:
        pass

def run(cmd, timeout=60):
    try:
        out = subprocess.check_output(cmd, shell=True, stderr=subprocess.STDOUT,
                                      universal_newlines=True, timeout=timeout)
        return out.strip() or "(done)"
    except subprocess.CalledProcessError as e:
        return "error: " + (e.output or str(e)).strip()[:400]
    except Exception as e:
        return "error: " + str(e)

def probe():
    info = {"hostname": "unknown", "online": False, "cpu_temp": "?", "torch": False, "root": os.geteuid() == 0}
    try:
        info["hostname"] = subprocess.getoutput("hostname").strip() or "unknown"
    except Exception:
        pass
    try:
        info["online"] = subprocess.call("ping -c 1 -W 2 8.8.8.8 >/dev/null 2>&1", shell=True) == 0
    except Exception:
        pass
    try:
        t = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
        info["cpu_temp"] = "{}C".format(int(t) // 1000)
    except Exception:
        pass
    try:
        import torch
        info["torch"] = True
    except Exception:
        pass
    return info

def handle(line, info):
    t = line.lower().strip()

    if t in ("exit", "quit", "bye", "shutdown"):
        say("Stopping agent.")
        os._exit(0)

    if any(w in t for w in ("status", "hello", "hi", "hey", "how are you")):
        say("Agent OS on {} (root={}). Temp={} online={} torch={}.".format(
            info["hostname"], info["root"], info["cpu_temp"], info["online"], info["torch"]))
        if GOAL_FILE.exists():
            say("Goal: " + GOAL_FILE.read_text().strip())
        return

    if t.startswith("set goal"):
        goal = line.split(" ", 2)[-1] if " " in line else ""
        if goal:
            GOAL_FILE.write_text(goal)
            say("Goal set: " + goal)
        else:
            say("Usage: set goal <what you want>")
        return

    if "detect" in t or "probe" in t or "what hardware" in t or "gpu status" in t:
        say("Running hardware detection...")
        out = run("bash /opt/agent-os/setup-gpu.sh", timeout=30)
        # show last part
        lines = out.splitlines()
        say("\n".join(lines[-25:]) if lines else out)
        return

    if any(w in t for w in ("install pytorch", "install torch", "setup gpu", "get pytorch", "fix model")):
        say("Starting detection first, then will attempt install path.")
        out = run("bash /opt/agent-os/setup-gpu.sh", timeout=30)
        say("Detection done. Check /opt/agent-os/logs/setup-gpu.log for full output.")
        say("Next step depends on L4T/CUDA version found.")
        return

    if t.startswith("run "):
        cmd = line[4:].strip()
        if cmd:
            say("Running: " + cmd)
            say(run(cmd))
        return

    if "help" in t:
        say("Try: status, detect, set goal <text>, run <cmd>, install pytorch, exit")
        return

    say("Heard: '{}'".format(line))
    say("Local model not loaded. Say 'detect' to see hardware, or 'run <command>' to execute something.")

def main():
    ensure_input_file()
    info = probe()
    log("=== Agent OS starting ===")
    say("Agent OS on {} (root={}).".format(info["hostname"], info["root"]))
    say("Temp={} online={} torch={}".format(info["cpu_temp"], info["online"], info["torch"]))
    say("Ready. Type 'detect' or 'status'.")

    try:
        last = INPUT_FILE.stat().st_size
    except Exception:
        last = 0

    while True:
        try:
            ensure_input_file()
            size = INPUT_FILE.stat().st_size
            if size > last:
                with open(str(INPUT_FILE), "r") as f:
                    f.seek(last)
                    new = f.read()
                last = size
                for line in new.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    log("you> " + line)
                    handle(line, info)
            elif size < last:
                last = 0
        except Exception as e:
            log("poll error: {}".format(e))
        time.sleep(0.2)

if __name__ == "__main__":
    main()
