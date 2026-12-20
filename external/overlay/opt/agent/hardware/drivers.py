"""
Real hardware drivers for embedded boards.
Uses Linux sysfs, /dev, and common libraries when available.
Falls back gracefully if hardware or modules are missing.
"""
import os
import time
import struct
from pathlib import Path
from typing import List, Optional, Dict

class GPIO:
    """sysfs GPIO (works on most embedded Linux boards)."""
    def __init__(self, pin: int, direction: str = "out"):
        self.pin = pin
        self.base = Path(f"/sys/class/gpio/gpio{pin}")
        self.export()
        self.set_direction(direction)

    def export(self):
        try:
            with open("/sys/class/gpio/export", "w") as f:
                f.write(str(self.pin))
        except OSError:
            pass

    def set_direction(self, direction: str):
        try:
            with open(self.base / "direction", "w") as f:
                f.write(direction)
        except Exception:
            pass

    def write(self, value: int):
        try:
            with open(self.base / "value", "w") as f:
                f.write("1" if value else "0")
            return True
        except Exception:
            return False

    def read(self) -> int:
        try:
            with open(self.base / "value") as f:
                return int(f.read().strip())
        except Exception:
            return 0

class I2C:
    """Simple I2C via /dev/i2c-* (requires i2c-dev)."""
    def __init__(self, bus: int = 1):
        self.bus = bus
        self.fd = None
        self.path = f"/dev/i2c-{bus}"

    def open(self):
        try:
            self.fd = os.open(self.path, os.O_RDWR)
            return True
        except Exception:
            return False

    def read_byte(self, addr: int, reg: int) -> Optional[int]:
        if self.fd is None and not self.open():
            return None
        try:
            import fcntl
            fcntl.ioctl(self.fd, 0x0703, addr)
            os.write(self.fd, bytes([reg]))
            return os.read(self.fd, 1)[0]
        except Exception:
            return None

    def close(self):
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None

class Serial:
    """Basic serial port (UART) for GPS, motor controllers, etc."""
    def __init__(self, device: str = "/dev/ttyAMA0", baud: int = 115200):
        self.device = device
        self.baud = baud
        self.fd = None

    def open(self):
        try:
            self.fd = os.open(self.device, os.O_RDWR | os.O_NOCTTY)
            return True
        except Exception:
            return False

    def write(self, data: bytes) -> bool:
        if self.fd is None and not self.open():
            return False
        try:
            os.write(self.fd, data)
            return True
        except Exception:
            return False

    def read(self, n: int = 64) -> bytes:
        if self.fd is None:
            return b""
        try:
            return os.read(self.fd, n)
        except Exception:
            return b""

class Camera:
    """V4L2 camera stub that can be extended with OpenCV or picamera2."""
    def __init__(self, device: str = "/dev/video0"):
        self.device = device
        self.available = os.path.exists(device)

    def capture_info(self) -> Dict:
        return {
            "device": self.device,
            "available": self.available,
            "note": "Use OpenCV or libcamera for actual frames"
        }

class MotorController:
    """Differential drive via GPIO PWM or serial ESC/motor driver."""
    def __init__(self, left_pin: int = 18, right_pin: int = 19):
        self.left = GPIO(left_pin, "out")
        self.right = GPIO(right_pin, "out")

    def set_speeds(self, left: float, right: float):
        self.left.write(1 if left > 0.1 else 0)
        self.right.write(1 if right > 0.1 else 0)
        return True

class HardwareDrivers:
    """Collection of real drivers. Safe to instantiate even without hardware."""
    def __init__(self):
        self.gpio_available = Path("/sys/class/gpio").exists()
        self.i2c = I2C(1)
        self.serial = Serial()
        self.camera = Camera()
        self.motors = None
        try:
            self.motors = MotorController()
        except Exception:
            pass

    def status(self) -> Dict:
        return {
            "gpio": self.gpio_available,
            "i2c": os.path.exists("/dev/i2c-1"),
            "serial": os.path.exists("/dev/ttyAMA0") or os.path.exists("/dev/ttyS0"),
            "camera": self.camera.available,
            "motors": self.motors is not None
        }
