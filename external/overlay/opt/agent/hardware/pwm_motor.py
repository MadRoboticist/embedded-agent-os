"""
Hardware PWM motor control via sysfs.
Falls back to GPIO on/off if PWM is unavailable.
"""
import os
import time
from pathlib import Path

class PWMMotor:
    def __init__(self, chip: int = 0, channel: int = 0, pin_fallback: int = 18):
        self.chip = chip
        self.channel = channel
        self.base = Path(f"/sys/class/pwm/pwmchip{chip}")
        self.pwm = self.base / f"pwm{channel}"
        self.fallback_pin = pin_fallback
        self.use_pwm = False
        self._setup()

    def _setup(self):
        if not self.base.exists():
            return
        try:
            if not self.pwm.exists():
                (self.base / "export").write_text(str(self.channel))
                time.sleep(0.1)
            (self.pwm / "period").write_text("1000000")
            (self.pwm / "enable").write_text("1")
            self.use_pwm = True
        except Exception:
            self.use_pwm = False

    def set_speed(self, speed: float):
        speed = max(-1.0, min(1.0, speed))
        if self.use_pwm:
            duty = int(abs(speed) * 1000000)
            try:
                (self.pwm / "duty_cycle").write_text(str(duty))
                return True
            except Exception:
                pass
        try:
            gpio = Path(f"/sys/class/gpio/gpio{self.fallback_pin}")
            if not gpio.exists():
                Path("/sys/class/gpio/export").write_text(str(self.fallback_pin))
            (gpio / "direction").write_text("out")
            (gpio / "value").write_text("1" if abs(speed) > 0.1 else "0")
            return True
        except Exception:
            return False

    def stop(self):
        self.set_speed(0)

class DifferentialPWM:
    def __init__(self):
        self.left = PWMMotor(chip=0, channel=0, pin_fallback=18)
        self.right = PWMMotor(chip=0, channel=1, pin_fallback=19)

    def set_speeds(self, left: float, right: float):
        self.left.set_speed(left)
        self.right.set_speed(right)

    def stop(self):
        self.left.stop()
        self.right.stop()
