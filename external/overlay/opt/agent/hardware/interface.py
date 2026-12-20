"""
Hardware interface with real driver backend.
Falls back to simulation when hardware is not present.
"""
import time
from typing import Dict
try:
    from .drivers import HardwareDrivers
    REAL_DRIVERS = True
except Exception:
    REAL_DRIVERS = False

class HardwareInterface:
    def __init__(self):
        self.drivers = None
        if REAL_DRIVERS:
            try:
                self.drivers = HardwareDrivers()
                print("[HW] Real drivers loaded:", self.drivers.status())
            except Exception as e:
                print(f"[HW] Driver init failed ({e}), using stub")

    def observe(self) -> Dict:
        obs = {
            "timestamp": time.time(),
            "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
            "lidar_ranges": [1.5] * 36,
            "battery": 0.85,
            "drivers": False
        }
        if self.drivers:
            obs["drivers"] = True
            obs["driver_status"] = self.drivers.status()
        return obs

    def execute(self, action) -> bool:
        name = getattr(action, "name", "unknown")
        desc = getattr(action, "description", str(action))
        print(f"[HW] {desc}")

        if self.drivers and self.drivers.motors and name in ("move_forward", "forward"):
            self.drivers.motors.set_speeds(0.5, 0.5)
            time.sleep(0.3)
            self.drivers.motors.set_speeds(0, 0)
            return True
        if self.drivers and name in ("turn", "rotate"):
            if self.drivers.motors:
                self.drivers.motors.set_speeds(0.4, -0.4)
                time.sleep(0.3)
                self.drivers.motors.set_speeds(0, 0)
            return True

        time.sleep(min(getattr(action, "duration_s", 0.2), 0.5))
        return True

    def available_actions(self) -> list:
        return ["move_forward", "turn", "stop", "speak", "observe"]
