#!/usr/bin/env python3
"""
Agent OS (Python 3.5). Polls a world-writable input.txt.
"""
import os
import sys
import time
import json
import subprocess
from pathlib import Path
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/agent-os")

LOG_DIR = Path("/opt/agent-os/logs")
LOG_DIR.mkdir(parents=True, exist_ok=True)
AGENT_LOG = LOG_DIR / "agent.log"
QUEUE_FILE = LOG_DIR / "queue.json"
CURRENT_FILE = LOG_DIR / "current.json"
INPUT_FILE = LOG_DIR / "input.txt"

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

def probe():
    info = {"hostname": "unknown", "online": False, "cpu_temp": "?", "torch": False}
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
    return info

def simple_reply(text, info):
    t = text.lower()
    if any(w in t for w in ("hello", "hi", "hey", "status", "are you", "wtf", "fuck")):
        return "I'm here. Agent OS on {}. Temp={} online={}.".format(
            info.get("hostname"), info.get("cpu_temp"), info.get("online"))
    if any(w in t for w in ("exit", "quit", "bye")):
        return "EXIT"
    return "Got: '{}'. Local model offline. Try 'hello' or 'status'.".format(text)

def main():
    ensure_input_file()
    info = probe()
    log("=== Agent OS starting ===")
    say("Hello. Agent OS on {}.".format(info["hostname"]))
    say("Temp={} online={}".format(info["cpu_temp"], info["online"]))
    say("Ready. Type in the input pane.")

    # Remember how much we've already read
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
                    reply = simple_reply(line, info)
                    if reply == "EXIT":
                        say("Shutting down.")
                        os._exit(0)
                    say(reply)
            elif size < last:
                # file was truncated
                last = 0
        except Exception as e:
            log("poll error: {}".format(e))
        time.sleep(0.2)

if __name__ == "__main__":
    main()
