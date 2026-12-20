"""
Hardware interface using real LiDAR, IMU, GPS, motors when available.
"""
import time
from typing import Dict
try:
    from .drivers import HardwareDrivers
    REAL = True
except Exception:
    REAL = False

class HardwareInterface:
    def __init__(self):
        self.drivers = None
        if REAL:
            try:
                self.drivers = HardwareDrivers()
                print("[HW] Drivers:", self.drivers.status())
            except Exception as e:
                print("[HW] Init failed:", e)

    def observe(self) -> Dict:
        base = {
            "timestamp": time.time(),
            "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
            "lidar_ranges": [1.5] * 36,
            "imu": {"accel": [0, 0, 9.8], "gyro": [0, 0, 0]},
            "gps": {"lat": 0.0, "lon": 0.0, "fix": False},
            "battery": 0.85
        }
        if self.drivers:
            sensor = self.drivers.observe()
            base.update(sensor)
            base["drivers"] = self.drivers.status()
        return base

    def execute(self, action) -> bool:
        name = getattr(action, "name", "")
        print(f"[HW] {getattr(action, 'description', name)}")
        if self.drivers and self.drivers.motors:
            if name in ("move_forward", "forward"):
                self.drivers.motors.set_speeds(0.5, 0.5)
                time.sleep(0.4)
                self.drivers.motors.set_speeds(0, 0)
                return True
            if name in ("turn", "rotate"):
                self.drivers.motors.set_speeds(0.4, -0.4)
                time.sleep(0.4)
                self.drivers.motors.set_speeds(0, 0)
                return True
        time.sleep(0.1)
        return True
