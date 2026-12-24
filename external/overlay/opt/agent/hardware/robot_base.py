"""
USB serial driver for the Arduino Uno robot base.

Speaks the same protocol the ESP32 Xbox controller currently sends:
  Y <joyLH> X <joyLV> D <buttons> L <joyRH> R <joyRV>

Each value is a single raw byte (1-254). 128 is neutral.

Also provides a helper to compile + flash the Uno from the Jetson
using arduino-cli (or avrdude) over USB.
"""
import os
import time
import subprocess
from typing import Optional

try:
    import serial
except ImportError:
    serial = None


class RobotBase:
    """Talks to the Twisty Arduino over USB serial."""

    def __init__(self, device: str = "/dev/ttyACM0", baud: int = 115200):
        self.device = device
        self.baud = baud
        self.ser = None
        self.available = os.path.exists(device)

    def open(self) -> bool:
        if serial is None:
            print("[RobotBase] pyserial not installed")
            return False
        if not self.available:
            print(f"[RobotBase] {self.device} not found")
            return False
        try:
            self.ser = serial.Serial(self.device, self.baud, timeout=0.1)
            time.sleep(2)  # Uno resets on open
            return True
        except Exception as e:
            print(f"[RobotBase] open failed: {e}")
            return False

    def close(self):
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def _send(self, data: bytes) -> bool:
        if self.ser is None and not self.open():
            return False
        try:
            self.ser.write(data)
            return True
        except Exception as e:
            print(f"[RobotBase] write failed: {e}")
            return False

    def set_controls(self, x: int = 128, y: int = 128, d: int = 0,
                     l: int = 128, r: int = 128) -> bool:
        """
        Send one control packet.
        x, y, l, r: 1-254 (128 neutral)
        d: button byte (low nibble LB, high nibble RB)
        """
        def clamp(v):
            return max(1, min(254, int(v)))

        pkt = (
            b"Y" + bytes([clamp(y)]) +
            b"X" + bytes([clamp(x)]) +
            b"D" + bytes([clamp(d) & 0xFF]) +
            b"L" + bytes([clamp(l)]) +
            b"R" + bytes([clamp(r)])
        )
        return self._send(pkt)

    def drive(self, forward: float = 0.0, turn: float = 0.0) -> bool:
        """
        Simple differential drive.
        forward/turn in [-1.0, 1.0]
        """
        # Map to 1-254, 128 center
        y = int(128 + forward * 120)
        x = int(128 + turn * 120)
        return self.set_controls(x=x, y=y)

    def stop(self) -> bool:
        return self.set_controls(128, 128, 0, 128, 128)

    def arms(self, left: float = 0.0, right: float = 0.0) -> bool:
        """left/right in [-1.0, 1.0]"""
        l = int(128 + left * 120)
        r = int(128 + right * 120)
        return self.set_controls(l=l, r=r)


def flash_uno(sketch_dir: str, port: str = "/dev/ttyACM0") -> bool:
    """
    Compile and flash an Arduino Uno sketch using arduino-cli.
    Requires arduino-cli installed on the Jetson and the avr core.
    """
    if not os.path.isdir(sketch_dir):
        print(f"[flash] sketch dir not found: {sketch_dir}")
        return False

    cmd = [
        "arduino-cli", "compile", "--fqbn", "arduino:avr:uno",
        "--upload", "--port", port,
        sketch_dir
    ]
    print("[flash] running:", " ".join(cmd))
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        print(result.stdout)
        if result.returncode != 0:
            print(result.stderr)
            return False
        return True
    except FileNotFoundError:
        print("[flash] arduino-cli not found. Install with:")
        print("  curl -fsSL https://raw.githubusercontent.com/arduino/arduino-cli/master/install.sh | sh")
        print("  arduino-cli core update-index")
        print("  arduino-cli core install arduino:avr")
        return False
    except Exception as e:
        print(f"[flash] failed: {e}")
        return False


if __name__ == "__main__":
    # Quick test: open and send a short forward pulse
    base = RobotBase()
    if base.open():
        print("Connected. Driving forward 1s then stop.")
        base.drive(0.4, 0)
        time.sleep(1)
        base.stop()
        base.close()
    else:
        print("Could not open robot base")
