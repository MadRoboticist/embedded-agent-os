"""
Real hardware drivers: GPIO, I2C, Serial, Camera, Motors,
plus LiDAR, IMU, and GPS.
Falls back gracefully when hardware is absent.
"""
import os
import time
import struct
from pathlib import Path
from typing import List, Optional, Dict

class GPIO:
    def __init__(self, pin: int, direction: str = "out"):
        self.pin = pin
        self.base = Path(f"/sys/class/gpio/gpio{pin}")
        try:
            with open("/sys/class/gpio/export", "w") as f:
                f.write(str(pin))
        except OSError:
            pass
        try:
            with open(self.base / "direction", "w") as f:
                f.write(direction)
        except Exception:
            pass

    def write(self, value: int) -> bool:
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
    def __init__(self, bus: int = 1):
        self.path = f"/dev/i2c-{bus}"
        self.fd = None

    def open(self) -> bool:
        try:
            self.fd = os.open(self.path, os.O_RDWR)
            return True
        except Exception:
            return False

    def read_bytes(self, addr: int, reg: int, length: int = 1) -> Optional[bytes]:
        if self.fd is None and not self.open():
            return None
        try:
            import fcntl
            fcntl.ioctl(self.fd, 0x0703, addr)
            os.write(self.fd, bytes([reg]))
            return os.read(self.fd, length)
        except Exception:
            return None

class SerialPort:
    def __init__(self, device: str = "/dev/ttyAMA0", baud: int = 115200):
        self.device = device
        self.fd = None

    def open(self) -> bool:
        try:
            self.fd = os.open(self.device, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
            return True
        except Exception:
            return False

    def read(self, n: int = 128) -> bytes:
        if self.fd is None and not self.open():
            return b""
        try:
            return os.read(self.fd, n)
        except Exception:
            return b""

    def write(self, data: bytes) -> bool:
        if self.fd is None and not self.open():
            return False
        try:
            os.write(self.fd, data)
            return True
        except Exception:
            return False

class Lidar:
    """Generic serial LiDAR (RPLidar-style or simple distance stream)."""
    def __init__(self, device: str = "/dev/ttyUSB0"):
        self.serial = SerialPort(device, 115200)
        self.available = os.path.exists(device)

    def read_ranges(self, n: int = 36) -> List[float]:
        if not self.available:
            return [1.5] * n
        raw = self.serial.read(256)
        if not raw:
            return [1.5] * n
        ranges = []
        for i in range(0, min(len(raw), n)):
            ranges.append(max(0.1, raw[i] / 100.0))
        while len(ranges) < n:
            ranges.append(1.5)
        return ranges[:n]

class IMU:
    """MPU6050-style IMU over I2C (addr 0x68)."""
    def __init__(self, bus: int = 1, addr: int = 0x68):
        self.i2c = I2C(bus)
        self.addr = addr
        self.available = os.path.exists(f"/dev/i2c-{bus}")

    def read(self) -> Dict:
        if not self.available:
            return {"accel": [0, 0, 9.8], "gyro": [0, 0, 0]}
        data = self.i2c.read_bytes(self.addr, 0x3B, 14)
        if not data or len(data) < 14:
            return {"accel": [0, 0, 9.8], "gyro": [0, 0, 0]}
        ax, ay, az = struct.unpack(">hhh", data[0:6])
        gx, gy, gz = struct.unpack(">hhh", data[8:14])
        return {
            "accel": [ax / 16384.0, ay / 16384.0, az / 16384.0],
            "gyro": [gx / 131.0, gy / 131.0, gz / 131.0]
        }

class GPS:
    """NMEA GPS over serial."""
    def __init__(self, device: str = "/dev/ttyUSB1"):
        self.serial = SerialPort(device, 9600)
        self.available = os.path.exists(device)

    def read(self) -> Dict:
        if not self.available:
            return {"lat": 0.0, "lon": 0.0, "fix": False}
        raw = self.serial.read(256).decode("ascii", errors="ignore")
        for line in raw.splitlines():
            if line.startswith("$GPGGA") or line.startswith("$GNGGA"):
                parts = line.split(",")
                if len(parts) > 5 and parts[2] and parts[4]:
                    try:
                        lat = float(parts[2][:2]) + float(parts[2][2:]) / 60.0
                        lon = float(parts[4][:3]) + float(parts[4][3:]) / 60.0
                        if parts[3] == "S":
                            lat = -lat
                        if parts[5] == "W":
                            lon = -lon
                        return {"lat": lat, "lon": lon, "fix": True}
                    except Exception:
                        pass
        return {"lat": 0.0, "lon": 0.0, "fix": False}

class MotorController:
    def __init__(self, left_pin: int = 18, right_pin: int = 19):
        self.left = GPIO(left_pin)
        self.right = GPIO(right_pin)

    def set_speeds(self, left: float, right: float):
        self.left.write(1 if left > 0.1 else 0)
        self.right.write(1 if right > 0.1 else 0)

class HardwareDrivers:
    def __init__(self):
        self.gpio_available = Path("/sys/class/gpio").exists()
        self.lidar = Lidar()
        self.imu = IMU()
        self.gps = GPS()
        self.motors = None
        try:
            self.motors = MotorController()
        except Exception:
            pass

    def status(self) -> Dict:
        return {
            "gpio": self.gpio_available,
            "lidar": self.lidar.available,
            "imu": self.imu.available,
            "gps": self.gps.available,
            "motors": self.motors is not None
        }

    def observe(self) -> Dict:
        return {
            "lidar_ranges": self.lidar.read_ranges(),
            "imu": self.imu.read(),
            "gps": self.gps.read()
        }
