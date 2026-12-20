#!/usr/bin/env python3
"""
Thin autonomous entry that the wake-up path can call.
Loads mission.json and runs a simple explore loop using existing modules.
"""
import json
import time
from pathlib import Path

def main():
    mission_path = Path("/opt/agent/mission.json")
    if mission_path.exists():
        mission = json.loads(mission_path.read_text())
        print(f"[auto] Mission: {mission.get('goal')}")
    else:
        mission = {"goal": "observe and report"}

    try:
        from hardware.interface import HardwareInterface
        hw = HardwareInterface()
    except Exception as e:
        print("[auto] Hardware import failed:", e)
        hw = None

    print("[auto] Beginning self-discovery loop")
    for i in range(5):
        if hw:
            obs = hw.observe()
            print(f"[auto] Cycle {i+1}: estop={obs.get('estop')} drivers={obs.get('drivers')}")
        else:
            print(f"[auto] Cycle {i+1}: no hardware")
        time.sleep(2)
    print("[auto] Baseline discovery complete. Agent ready.")

if __name__ == "__main__":
    main()
