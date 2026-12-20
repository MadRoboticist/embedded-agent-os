#!/usr/bin/env python3
"""
Autonomous mode: uses discovery results and can trigger self-improvement.
"""
import json
import time
from pathlib import Path

def main():
    status_path = Path("/var/lib/agent/wake_status.json")
    mission_path = Path("/opt/agent/mission.json")
    status = json.loads(status_path.read_text()) if status_path.exists() else {}
    mission = json.loads(mission_path.read_text()) if mission_path.exists() else {}

    print(f"[auto] Mission: {mission.get('goal', 'observe')}")
    print(f"[auto] Missing at boot: {status.get('missing', [])}")

    try:
        from hardware.interface import HardwareInterface
        hw = HardwareInterface()
    except Exception as e:
        print("[auto] HW import failed:", e)
        hw = None

    advice_file = Path("/var/lib/agent/hardware_advice.txt")
    if advice_file.exists():
        print("[auto] Hardware advice available — can be applied via self_os")
        try:
            from self_os import SelfOS
            print("[auto] SelfOS ready for follow-up improvements")
        except Exception:
            pass

    for i in range(6):
        if hw:
            obs = hw.observe()
            print(f"[auto] {i+1}: estop={obs.get('estop')} lidar={len(obs.get('lidar_ranges',[]))} gps_fix={obs.get('gps',{}).get('fix')}")
        time.sleep(2)
    print("[auto] Discovery loop finished. System is self-aware and ready.")

if __name__ == "__main__":
    main()
