#!/usr/bin/env python3
"""
First-boot / wake-up self-discovery.
Probes hardware, network, storage, and starts an autonomous baseline mission.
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
    status = {
        "time": time.time(),
        "hostname": run("hostname"),
        "interfaces": run("ip -br link"),
        "ip": run("ip -4 addr show scope global"),
        "i2c": os.path.exists("/dev/i2c-1"),
        "serial": any(Path(f"/dev/{d}").exists() for d in ["ttyAMA0", "ttyS0", "ttyUSB0"]),
        "camera": os.path.exists("/dev/video0"),
        "gpio": Path("/sys/class/gpio").exists(),
        "usb": run("lsusb") or "none",
        "disk": run("lsblk -o NAME,SIZE,MOUNTPOINT"),
        "online": False
    }
    status["online"] = bool(run("ping -c 1 -W 2 8.8.8.8"))
    return status

def enable_pi_interfaces():
    config = Path("/boot/config.txt")
    if not config.exists():
        return
    text = config.read_text()
    needed = [
        "dtparam=i2c_arm=on",
        "dtparam=spi=on",
        "enable_uart=1",
    ]
    changed = False
    for line in needed:
        if line not in text:
            text += f"\n{line}\n"
            changed = True
    if changed:
        config.write_text(text)
        print("[wake] Updated /boot/config.txt — reboot needed for full effect")

def start_autonomous():
    mission = {
        "goal": "explore and map the immediate area, report sensor status",
        "mode": "autonomous",
        "created": time.time()
    }
    Path("/opt/agent/mission.json").write_text(json.dumps(mission, indent=2))
    print("[wake] Mission written — starting agent")
    os.system("python3 /opt/agent/agent_auto.py >> /var/log/agent.log 2>&1 &")

def main():
    print("[wake] Starting self-discovery...")
    enable_pi_interfaces()
    status = probe()
    STATUS_FILE.write_text(json.dumps(status, indent=2))
    print("[wake] Status:", json.dumps(status, indent=2))
    start_autonomous()

if __name__ == "__main__":
    main()
