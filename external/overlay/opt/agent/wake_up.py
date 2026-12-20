#!/usr/bin/env python3
"""
Wake-up with self-discovery + Grok/Internet assistance + self-improvement hooks.
"""
import os
import time
import json
import subprocess
from pathlib import Path

STATUS_FILE = Path("/var/lib/agent/wake_status.json")
STATUS_FILE.parent.mkdir(parents=True, exist_ok=True)

def run(cmd):
    try:
        return subprocess.check_output(cmd, shell=True, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return ""

def probe():
    return {
        "time": time.time(),
        "hostname": run("hostname"),
        "ip": run("ip -4 addr show scope global"),
        "i2c": os.path.exists("/dev/i2c-1") or os.path.exists("/dev/i2c-0"),
        "serial_ama": os.path.exists("/dev/ttyAMA0"),
        "serial_usb": any(Path("/dev").glob("ttyUSB*")),
        "camera": os.path.exists("/dev/video0"),
        "gpio": Path("/sys/class/gpio").exists(),
        "pwm": Path("/sys/class/pwm").exists(),
        "online": bool(run("ping -c 1 -W 3 8.8.8.8")),
        "modules": run("lsmod")[:500]
    }

def ask_grok_for_help(missing: list) -> str:
    try:
        from grok_client import GrokClient
        g = GrokClient()
        if not g.available():
            return ""
        prompt = (
            "I am an embedded agentic OS on a Linux board (likely Raspberry Pi). "
            f"The following hardware interfaces are missing: {missing}. "
            "Give the exact kernel config options, device-tree overlays, or modprobe commands "
            "needed to enable them. Be concise and actionable."
        )
        return g.query(prompt) or ""
    except Exception:
        return ""

def apply_simple_fixes(status, advice):
    fixes = []
    for mod in ["i2c-dev", "spidev", "usbserial", "ftdi_sio"]:
        run(f"modprobe {mod}")
        fixes.append(f"modprobe {mod}")
    if advice:
        Path("/var/lib/agent/hardware_advice.txt").write_text(advice)
        fixes.append("saved Grok advice")
    return fixes

def enable_pi_config():
    config = Path("/boot/config.txt")
    if not config.exists():
        return
    needed = ["dtparam=i2c_arm=on", "dtparam=spi=on", "enable_uart=1"]
    text = config.read_text()
    changed = False
    for line in needed:
        if line not in text:
            text += f"\n{line}\n"
            changed = True
    if changed:
        config.write_text(text)
        print("[wake] Updated config.txt")

def main():
    print("[wake] Self-discovery starting...")
    enable_pi_config()
    status = probe()
    missing = [k for k, v in status.items() if k in ("i2c", "serial_usb", "camera", "pwm") and not v]
    advice = ""
    if missing and status["online"]:
        print(f"[wake] Missing {missing} — asking for help...")
        advice = ask_grok_for_help(missing)
    fixes = apply_simple_fixes(status, advice)
    status["missing"] = missing
    status["fixes_applied"] = fixes
    status["advice_received"] = bool(advice)
    STATUS_FILE.write_text(json.dumps(status, indent=2))
    print("[wake] Discovery complete")

    mission = {
        "goal": "explore, map, and enable any missing hardware using self-improvement",
        "mode": "autonomous",
        "missing_at_boot": missing
    }
    Path("/opt/agent/mission.json").write_text(json.dumps(mission, indent=2))
    os.system("python3 /opt/agent/agent_auto.py >> /var/log/agent.log 2>&1 &")

if __name__ == "__main__":
    main()
