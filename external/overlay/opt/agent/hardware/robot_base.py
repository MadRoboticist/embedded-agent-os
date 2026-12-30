"""
USB serial driver for the Arduino Mega 2560 robot base.

TX1 -> Mega command, 10 bytes at 115200:
  [0xAA, 0x55, seq, x_int8, y_int8, dial_u8, l_arm_u8, r_arm_u8, flags, checksum]

checksum is the XOR of bytes 2..8 (seq through flags).
x_int8 / y_int8 are signed chair commands. The Mega clamps them to +/-100.
x is PG Drives X (forward/back). y is PG Drives Y (turn).
l_arm / r_arm: 128 = stopped.
dial is limited to 0..14.
flags:
  bit 0  latch E-stop
  bit 1  enable: a rising edge asks for autonomy, with or without an Xbox connected.
         Refused if the manual controls were used in the last 2 seconds (from firmware 15 on: changed, or held far over).
         Dropping it releases control.
  bit 2  clear: a rising edge clears an E-stop that USB latched, never a Guide one.
  bit 3  release: gives up autonomy, however it was granted
  bit 4  wake: a rising edge starts a new session with the wheelbase (firmware 12)

Mega -> TX1 status, about 5 Hz and on changes:
  STAT {"fw":4,"connected":1,"xbox":1,"joy":0,"autonomy":0,"estop":0,"estop_by":"",
        "source":"xbox","dial":4,"x":0,"y":0,"btns":0,"lt":0,"rt":0,
        "lh":128,"lv":128,"rh":128,"rv":128,"usb_bad":0}

From firmware 10 on also, about the Xbox controllers that the ESP32 is mated with:
  PAD {"heard":1,"fw":1,"on":"4416225EB2D4","battery":80,"saved":["4416225EB2D4"]}

From firmware 13 on also, 20 times a second, from the motion sensor (see its README):
  IMU {"ok":1,"ms":61234,"cut":0,"g":[1200,-340,90211],"a":[12,-80,8190]}

This only frames packets. jetson-native/robot_service.py keeps them flowing: the
Mega stops the base when no packet arrives for 400 ms.

Also provides helpers to compile + flash the Mega, and the ESP32, from the Jetson.
"""
import glob
import json
import os
import subprocess
import termios
import time
from typing import Dict, Optional

try:
    import serial
except ImportError:
    serial = None


SYNC0 = 0xAA
SYNC1 = 0x55
PACKET_LEN = 10
USB_MAX_SPEED = 100
MAX_DIAL = 14
FLAG_ESTOP = 0x01
FLAG_ENABLE = 0x02
FLAG_CLEAR = 0x04
FLAG_RELEASE = 0x08
FLAG_WAKE = 0x10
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


def encode_drive_packet(seq, x, y, dial=0, l_arm=ARM_STOP, r_arm=ARM_STOP, estop=False,
                        enable=False, clear=False, release=False, wake=False):
    """Build one 10-byte TX1 -> Mega command.

    x and y are clamped to +/-USB_MAX_SPEED before they are packed as int8.
    """
    seq_b = int(seq) & 0xFF
    x_b = clamp_int(x, -USB_MAX_SPEED, USB_MAX_SPEED) & 0xFF
    y_b = clamp_int(y, -USB_MAX_SPEED, USB_MAX_SPEED) & 0xFF
    dial_b = clamp_int(dial, 0, MAX_DIAL)
    l_b = clamp_int(l_arm, 0, 255)
    r_b = clamp_int(r_arm, 0, 255)
    flags = ((FLAG_ESTOP if estop else 0) | (FLAG_ENABLE if enable else 0)
             | (FLAG_CLEAR if clear else 0) | (FLAG_RELEASE if release else 0)
             | (FLAG_WAKE if wake else 0))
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


def parse_wake_line(line):
    """What the joystick's power button put on its line: {"first": level, "us": [microseconds]}, or None."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    if not line.startswith("WAKE "):
        return None
    try:
        data = json.loads(line[5:])
        return {"first": int(data["first"]), "us": [int(n) for n in data["us"]]}
    except (ValueError, KeyError, TypeError):
        return None


def parse_pad_line(line):
    """Which Xbox controllers the ESP32 is mated with and which one is on, or None."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    if not line.startswith("PAD "):
        return None
    try:
        d = json.loads(line[4:])
        return {"heard": bool(d["heard"]), "on": str(d["on"]), "battery": int(d["battery"]), "saved": [str(a) for a in d["saved"]],
                "fw": int(d.get("fw") or 0)}      # of the ESP32. 0: it, or a Mega before firmware 16, doesn't tell
    except (ValueError, KeyError, TypeError):
        return None


def parse_imu_line(line):
    """What the motion sensor on the Mega says (firmware 13), or None. {"ok", "other"}, and if ok "ms", "cut", "g", "a"."""
    if isinstance(line, bytes):
        line = line.decode("utf-8", "replace")
    if not line.startswith("IMU "):
        return None
    try:
        d = json.loads(line[4:])
        if not d["ok"]:
            return {"ok": False, "other": bool(d["other"])}
        out = {"ok": True, "ms": int(d["ms"]), "cut": int(d["cut"]), "g": [int(v) for v in d["g"]], "a": [int(v) for v in d["a"]]}
        return out if len(out["g"]) == len(out["a"]) == 3 else None
    except (ValueError, KeyError, TypeError):
        return None


def keep_running(ser):
    """Closing the port must not drop DTR: the next open would then reset the Mega, and that ends
    its session with the wheelbase. Only the first open after the TX1 starts still resets it."""
    try:
        attrs = termios.tcgetattr(ser.fileno())
        attrs[2] &= ~termios.HUPCL
        termios.tcsetattr(ser.fileno(), termios.TCSANOW, attrs)
    except Exception as e:
        print("[RobotBase] the Mega will reset on every open: {0}".format(e))


def find_mega_port():
    """Path of the Mega, or None if it is absent or ambiguous.

    Only looks at names. Opening a port resets the board behind it, so ttyUSB
    ports (possibly the ESP32) are never guessed at. Set ROBOT_PORT for those.
    """
    override = os.environ.get("ROBOT_PORT", "").strip()
    if override:
        return override if os.path.exists(override) else None
    for pattern in ("/dev/serial/by-id/*[Aa]rduino*", "/dev/ttyACM*"):
        hits = glob.glob(pattern)
        if len(hits) == 1:
            return hits[0]
    return None


class RobotBase:
    """Talks to the Twisty Mega 2560 over USB serial."""

    def __init__(self, device="/dev/ttyACM0", baud=115200):
        self.device = device
        self.baud = baud
        self.ser = None
        self.error = None       # why open() failed
        self.available = os.path.exists(device)
        self.seq = 0
        self._rx = b""
        self._status = None  # type: Optional[Dict]
        self.status_time = 0.0  # time.monotonic() of the newest STAT
        self.wake = None        # the newest WAKE line, until someone takes it
        self.pad = None         # the newest PAD line
        self.imu = []           # (time.monotonic(), IMU line), until someone takes them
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
            self.ser = serial.Serial(self.device, self.baud, timeout=0.1, write_timeout=0.3)
            keep_running(self.ser)
            time.sleep(2)  # the first open resets the Mega
            self._rx = b""
            self._status = None
            self.status_time = 0.0
            return True
        except Exception as e:
            self.error = e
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
            self.close()  # the next send reopens the port
            return False

    def send_drive(self, x, y, dial=0, l_arm=ARM_STOP, r_arm=ARM_STOP, estop=False,
                   enable=False, clear=False, release=False, wake=False):
        """Send one framed command. x/y are signed and clamped to +/-100."""
        self._dial = clamp_int(dial, 0, MAX_DIAL)
        self._l_arm = clamp_int(l_arm, 0, 255)
        self._r_arm = clamp_int(r_arm, 0, 255)
        pkt = encode_drive_packet(
            self.seq, x, y, self._dial, self._l_arm, self._r_arm, estop=estop,
            enable=enable, clear=clear, release=release, wake=wake
        )
        self.seq = (self.seq + 1) & 0xFF
        return self._send(pkt)

    def send_arm_down(self, percent):
        """How hard the Xbox stick may push an arm down. The Mega keeps it and tells it in STAT; firmware before 14 skips it."""
        v = clamp_int(percent, 10, 100)
        return self._send(bytes(bytearray([SYNC0, 0x56, v, ~v & 0xFF])))

    def drive(self, forward=0.0, turn=0.0):
        """forward/turn in [-1.0, 1.0], mapped to signed chair X/Y. Arms stop.

        One call moves the base for at most 400 ms, and only while the Mega has
        granted autonomy.
        """
        x = int(round(float(forward) * 100.0))
        y = int(round(float(turn) * 100.0))
        return self.send_drive(x, y, self._dial)

    def stop(self):
        """Zero drive and stop the arms. Does not clear a latched E-stop."""
        return self.send_drive(0, 0, self._dial, ARM_STOP, ARM_STOP, estop=False)

    def arms(self, left=0.0, right=0.0):
        """left/right in [-1.0, 1.0]. 0 is stopped (byte 128). The base stops."""
        l_arm = int(round(128.0 + float(left) * 127.0))
        r_arm = int(round(128.0 + float(right) * 127.0))
        return self.send_drive(0, 0, self._dial, l_arm, r_arm)

    def _read_available(self):
        if self.ser is None:
            return b""
        try:
            waiting = getattr(self.ser, "in_waiting", 0)
            return self.ser.read(waiting) if waiting else b""
        except Exception as e:
            print("[RobotBase] read failed: {0}".format(e))
            self.close()
            return b""

    def poll_status(self):
        """Read pending serial data and keep the newest STAT object."""
        chunk = self._read_available()
        if chunk:
            self._rx += chunk
        while b"\n" in self._rx:
            line, self._rx = self._rx.split(b"\n", 1)
            self.wake = parse_wake_line(line) or self.wake
            self.pad = parse_pad_line(line) or self.pad
            imu = parse_imu_line(line)
            if imu is not None:
                self.imu = self.imu[-50:] + [(time.monotonic(), imu)]
            parsed = parse_stat_line(line)
            if parsed is not None:
                self._status = parsed
                self.status_time = time.monotonic()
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
    # Prints telemetry. Never moves the base.
    base = RobotBase(find_mega_port() or "/dev/ttyACM0")
    if base.open():
        for _ in range(20):
            print(base.get_status())
            time.sleep(0.25)
        base.close()
    else:
        print("Could not open robot base")
