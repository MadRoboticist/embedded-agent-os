"""
Emergency stop and simple software watchdog.
"""
import os
import time
import threading
from pathlib import Path

class EmergencyStop:
    def __init__(self, pin: int = 17):
        self.pin = pin
        self.triggered = False
        self._setup()

    def _setup(self):
        try:
            with open("/sys/class/gpio/export", "w") as f:
                f.write(str(self.pin))
        except OSError:
            pass
        try:
            base = Path(f"/sys/class/gpio/gpio{self.pin}")
            with open(base / "direction", "w") as f:
                f.write("in")
        except Exception:
            pass

    def check(self) -> bool:
        try:
            with open(f"/sys/class/gpio/gpio{self.pin}/value") as f:
                if f.read().strip() == "0":
                    self.triggered = True
        except Exception:
            pass
        return self.triggered

    def reset(self):
        self.triggered = False

class Watchdog:
    def __init__(self, timeout: float = 30.0, callback=None):
        self.timeout = timeout
        self.callback = callback
        self.last = time.time()
        self._stop = False
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def pet(self):
        self.last = time.time()

    def _run(self):
        while not self._stop:
            if time.time() - self.last > self.timeout:
                print("[WATCHDOG] Timeout — calling callback")
                if self.callback:
                    self.callback()
                self.last = time.time()
            time.sleep(1)

    def stop(self):
        self._stop = True
