"""
USB serial driver for the Arduino Mega 2560 robot base.

TX1 -> Mega command, 10 bytes at 115200:
  [0xAA, 0x55, seq, x_int8, y_int8, dial_u8, l_arm_u8, r_arm_u8, flags, checksum]

checksum is the XOR of bytes 2..8 (seq through flags).
x_int8 / y_int8 are signed chair commands. The Mega clamps them to +/-60.
x is PG Drives X (forward/back). y is PG Drives Y (turn).
l_arm / r_arm: 128 = stopped.
flags bit 0 requests E-stop. USB cannot clear a latched E-stop.

Mega -> TX1 status, about 5 Hz and on changes:
  STAT {"connected":1,"xbox":1,"joy":0,"autonomy":0,"estop":0,"source":"xbox","dial":4}

Also provides helpers to compile + flash the Mega, and the ESP32, from the Jetson.
"""
import json
import os
import subprocess
import time
from typing import Dict, Optional

try:
    import serial
except ImportError:
    serial = None


SYNC0 = 0xAA
SYNC1 = 0x55
PACKET_LEN = 10
USB_MAX_SPEED = 60
FLAG_ESTOP = 0x01
ARM_STOP = 128


def xor_checksum(data):
    """XOR of an iterable of byte values."""
    cs = 0
    for b in data:
        cs ^= (b & 0xFF)
    return cs & 0xFF


def clamp_int(value, lo, hi):
    value = int(value)
    if value < lo:
        return lo
    if value > hi:
        return hi
    return value


def encode_drive_packet(seq, x, y, dial=0, l_arm=ARM_STOP, r_arm=ARM_STOP, estop=False):
    """Build one 10-byte TX1 -> Mega command.

    x and y are clamped to +/-USB_MAX_SPEED before they are packed as int8.
    """
    seq_b = int(seq) & 0xFF
    x_b = clamp_int(x, -USB_MAX_SPEED, USB_MAX_SPEED) & 0xFF
    y_b = clamp_int(y, -USB_MAX_SPEED, USB_MAX_SPEED) & 0xFF
    dial_b = clamp_int(dial, 0, 255)
    l_b = clamp_int(l_arm, 0, 255)
    r_b = clamp_int(r_arm, 0, 255)
    flags = FLAG_ESTOP if estop else 0
    body = bytes([seq_b, x_b, y_b, dial_b, l_b, r_b, flags])
    return bytes([SYNC0, SYNC1]) + body + bytes([xor_checksum(body)])


def packet_checksum_ok(packet):
    """True if packet is a 10-byte command with sync bytes and a matching XOR."""
    if packet is None or len(packet) != PACKET_LEN:
        return False
    if packet[0] != SYNC0 or packet[1] != SYNC1:
        return False
    return xor_checksum(packet[2:9]) == packet[9]


def parse_stat_line(line):
    """Parse one telemetry line. Returns a dict, or None if it is not STAT JSON."""
    if line is None:
        return None
    if isinstance(line, bytes):
        try:
            line = line.decode("utf-8", "replace")
        except Exception:
            return None
    line = line.strip()
    if not line.startswith("STAT "):
        return None
    payload = line[5:].strip()
    try:
        data = json.loads(payload)
    except ValueError:
        return None
    if not isinstance(data, dict):
        return None
    return data


class RobotBase:
    """Talks to the Twisty Mega 2560 over USB serial."""

    def __init__(self, device="/dev/ttyACM0", baud=115200):
        self.device = device
        self.baud = baud
        self.ser = None
        self.available = os.path.exists(device)
        self.seq = 0
        self._rx = b""
        self._status = None  # type: Optional[Dict]
        self._dial = 0
        self._l_arm = ARM_STOP
        self._r_arm = ARM_STOP

    def open(self):
        if serial is None:
            print("[RobotBase] pyserial not installed")
            return False
        if not self.available:
            self.available = os.path.exists(self.device)
        if not self.available:
            print("[RobotBase] {0} not found".format(self.device))
            return False
        try:
            self.ser = serial.Serial(self.device, self.baud, timeout=0.1)
            time.sleep(2)  # Mega resets when USB serial opens
            return True
        except Exception as e:
            print("[RobotBase] open failed: {0}".format(e))
            return False

    def close(self):
        if self.ser:
            try:
                self.ser.close()
            except Exception:
                pass
            self.ser = None

    def _send(self, data):
        if self.ser is None and not self.open():
            return False
        try:
            self.ser.write(data)
            return True
        except Exception as e:
            print("[RobotBase] write failed: {0}".format(e))
            return False

    def send_drive(self, x, y, dial=0, l_arm=ARM_STOP, r_arm=ARM_STOP, estop=False):
        """Send one framed command. x/y are signed and clamped to +/-60."""
        self._dial = clamp_int(dial, 0, 255)
        self._l_arm = clamp_int(l_arm, 0, 255)
        self._r_arm = clamp_int(r_arm, 0, 255)
        pkt = encode_drive_packet(
            self.seq, x, y, self._dial, self._l_arm, self._r_arm, estop=estop
        )
        self.seq = (self.seq + 1) & 0xFF
        return self._send(pkt)

    def drive(self, forward=0.0, turn=0.0):
        """forward/turn in [-1.0, 1.0], mapped to signed chair X/Y."""
        x = int(round(float(forward) * 100.0))
        y = int(round(float(turn) * 100.0))
        return self.send_drive(x, y, self._dial, self._l_arm, self._r_arm)

    def stop(self):
        """Zero drive and stop the arms. Does not clear a latched E-stop."""
        return self.send_drive(0, 0, self._dial, ARM_STOP, ARM_STOP, estop=False)

    def arms(self, left=0.0, right=0.0):
        """left/right in [-1.0, 1.0]. 0 is stopped (byte 128)."""
        l_arm = int(round(128.0 + float(left) * 120.0))
        r_arm = int(round(128.0 + float(right) * 120.0))
        return self.send_drive(0, 0, self._dial, l_arm, r_arm)

    def _read_available(self):
        if self.ser is None:
            return b""
        try:
            waiting = getattr(self.ser, "in_waiting", 0)
            if waiting:
                return self.ser.read(waiting)
            return self.ser.read(256)
        except Exception:
            return b""

    def poll_status(self):
        """Read pending serial data and keep the newest STAT object."""
        chunk = self._read_available()
        if chunk:
            self._rx += chunk
        while b"\n" in self._rx:
            line, self._rx = self._rx.split(b"\n", 1)
            parsed = parse_stat_line(line)
            if parsed is not None:
                self._status = parsed
        if len(self._rx) > 4096:
            self._rx = self._rx[-1024:]
        return self._status

    def get_status(self):
        """Return the latest parsed STAT dict, or None if none has arrived."""
        return self.poll_status()


def _flash(sketch_dir, fqbn, port):
    if not os.path.isdir(sketch_dir):
        print("[flash] sketch dir not found: {0}".format(sketch_dir))
        return False
    cmd = [
        "arduino-cli", "compile", "--fqbn", fqbn,
        "--upload", "--port", port,
        sketch_dir,
    ]
    print("[flash] running:", " ".join(cmd))
    try:
        result = subprocess.run(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            universal_newlines=True,
            timeout=180,
        )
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
        print("[flash] failed: {0}".format(e))
        return False


def flash_mega(sketch_dir, port="/dev/ttyACM0"):
    """Compile and flash the Mega 2560 Twisty sketch."""
    return _flash(sketch_dir, "arduino:avr:mega", port)


def flash_uno(sketch_dir, port="/dev/ttyACM0"):
    """Compatibility alias. The robot base is a Mega 2560."""
    return flash_mega(sketch_dir, port)


def flash_esp32(sketch_dir, port="/dev/ttyUSB0", fqbn="esp32:esp32:esp32"):
    """Compile and flash the ESP32 Xbox receiver."""
    return _flash(sketch_dir, fqbn, port)


if __name__ == "__main__":
    base = RobotBase()
    if base.open():
        print("Connected. Driving forward 1s then stop.")
        base.drive(0.4, 0)
        time.sleep(1)
        base.stop()
        print(base.get_status())
        base.close()
    else:
        print("Could not open robot base")
