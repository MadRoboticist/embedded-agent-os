"""
Hardware interface with LiDAR/IMU/GPS + occupancy grid hook + safety.
"""
import time
from typing import Dict
try:
    from .drivers import HardwareDrivers
    from .pwm_motor import DifferentialPWM
    from .safety import EmergencyStop, Watchdog
    REAL = True
except Exception:
    REAL = False

class HardwareInterface:
    def __init__(self):
        self.drivers = None
        self.estop = None
        self.watchdog = None
        if REAL:
            try:
                self.drivers = HardwareDrivers()
                try:
                    self.drivers.motors = DifferentialPWM()
                except Exception:
                    pass
                self.estop = EmergencyStop()
                self.watchdog = Watchdog(timeout=20.0, callback=self._on_watchdog)
                print("[HW] Drivers + safety ready:", self.drivers.status())
            except Exception as e:
                print("[HW] Init failed:", e)

    def _on_watchdog(self):
        print("[HW] Watchdog fired — stopping motors")
        if self.drivers and self.drivers.motors:
            self.drivers.motors.stop()

    def observe(self) -> Dict:
        if self.watchdog:
            self.watchdog.pet()
        if self.estop and self.estop.check():
            print("[HW] E-STOP active")
            return {"estop": True, "timestamp": time.time()}

        base = {
            "timestamp": time.time(),
            "pose": {"x": 0.0, "y": 0.0, "theta": 0.0},
            "lidar_ranges": [1.5] * 36,
            "imu": {"accel": [0, 0, 9.8], "gyro": [0, 0, 0]},
            "gps": {"lat": 0.0, "lon": 0.0, "fix": False},
            "battery": 0.85,
            "estop": False
        }
        if self.drivers:
            sensor = self.drivers.observe()
            base.update(sensor)
            base["drivers"] = self.drivers.status()
        return base

    def execute(self, action) -> bool:
        if self.estop and self.estop.check():
            print("[HW] E-STOP — ignoring action")
            return False
        if self.watchdog:
            self.watchdog.pet()
        name = getattr(action, "name", "")
        print(f"[HW] {getattr(action, 'description', name)}")
        if self.drivers and self.drivers.motors:
            if name in ("move_forward", "forward"):
                self.drivers.motors.set_speeds(0.5, 0.5)
                time.sleep(0.3)
                self.drivers.motors.stop()
                return True
            if name in ("turn", "rotate"):
                self.drivers.motors.set_speeds(0.4, -0.4)
                time.sleep(0.3)
                self.drivers.motors.stop()
                return True
            if name in ("stop", "halt"):
                self.drivers.motors.stop()
                return True
        time.sleep(0.05)
        return True
