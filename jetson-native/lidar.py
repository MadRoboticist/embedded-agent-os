"""The laser scanner (Slamtec RPLIDAR A2M8 on its USB adapter): distances all around him, ten times a second.

By it he follows how he moves, lines up his map and knows where he is on it (scans.py), and keeps clear of things when he drives himself
(near.py, drive_to.py). It does not stop a person who drives him.
Protocol: Slamtec's sl_lidar_cmd.h and sl_lidar_driver.cpp. The plain SCAN command gives 5 bytes per point.
LIDAR_PORT names the port, when there are more USB serial adapters of this kind.

Python 3.6 compatible.
"""
import glob
import json
import math
import os
import threading
import time

try:
    import serial
except ImportError:
    serial = None

import bag
import simulator
import votes

PATH = os.path.join(simulator.ROOT, "lidar.json")
BAUD = 115200
PWM = 660               # Slamtec's normal speed, about 10 turns a second
NEAR_M, FAR_M = 0.15, 12.0
STALE_S = 1.5
RETRY_S = 3.0
AGAIN_S = 0.6           # so long ago a turn may be to tell noise in the newest one
DEFAULTS = {"on": False, "turn": 0.0, "ahead": -16 * simulator.INCH, "right": 0.0, "height": 18 * simulator.INCH, "flip": False,
            "tilt": 0.0, "lean": 0.0}      # on his blue cover, read off a photo
STOP, SCAN, INFO, HEALTH, SET_PWM, BOARD = 0x25, 0x20, 0x50, 0x52, 0xF0, 0xFF


FLOOR_M, CEILING_M = 0.10, 2.1  # what is lower or higher than this isn't used: a scanner that is tipped sees the floor on one side, the ceiling on the other
SLOPE = 0.045                   # so much higher a metre away the floor may lie than thought: it slopes, and he leans on his springs
TIPPED = 40.0                   # degrees at most


def axes(s):
    """How the scanner looks to its own right and to its own front, each as (right, ahead, up). "tilt": degrees that it is tipped down toward
    his back, "lean": down to his right."""
    t, l = math.radians(s.get("tilt", 0.0)), math.radians(s.get("lean", 0.0))
    return (math.cos(l), math.sin(l) * math.sin(t), -math.sin(l) * math.cos(t)), (0.0, math.cos(t), math.sin(t))


def lowest(far, up, height):
    """What a point must be higher than, not to be the floor. far: metres from the scanner. Numbers or arrays. Only a beam that clearly goes down
    meets the floor, and the farther away, the less is known how high that lies there. Near him it stays exact."""
    return FLOOR_M + SLOPE * far * (height - up > 0.06 * far)


def tipped(angle, slope):
    """(tilt, lean) in degrees, of a scanner whose beam goes down most in this direction (radians to the right of his front), by slope: the sine of how far."""
    t = math.asin(max(-1.0, min(1.0, -math.cos(angle) * slope)))
    return math.degrees(t), math.degrees(math.asin(max(-1.0, min(1.0, math.sin(angle) * slope / math.cos(t)))))


class Problem(Exception):
    """Said to the user as it is."""


def adapters(root="/sys/bus/usb/devices"):
    """(how many adapters with its chip are on USB, their serial ports), whether or not there is a driver."""
    seen, ports = 0, []
    for d in sorted(glob.glob(root + "/*")):
        try:
            with open(d + "/idVendor") as v, open(d + "/idProduct") as p:
                if (v.read().strip(), p.read().strip()) != ("10c4", "ea60"):
                    continue
        except (OSError, IOError):
            continue
        seen += 1
        ports += ["/dev/" + os.path.basename(t) for t in glob.glob(d + "/*/ttyUSB*")]
    return seen, ports


def find_port():
    """The one adapter that can be it, or None. An ESP32 can have the same chip: then LIDAR_PORT decides."""
    own = os.environ.get("LIDAR_PORT", "").strip()
    hits = [own] if own and os.path.exists(own) else [] if own else glob.glob("/dev/serial/by-id/*CP210*")
    if not own and len(hits) < 2:
        ports = adapters()[1]
        if len(ports) > 1:                      # two with the same number of their own share one name there
            hits = ports
    if len(hits) > 1:
        hits = [h for h in hits if is_scanner(h)] or hits
    if len(hits) > 1:
        raise Problem("More than one USB adapter looks like the laser scanner. Set LIDAR_PORT to the right one: " + ", ".join(sorted(hits)))
    if not hits and not own:
        seen, ports = adapters()
        if len(ports) == 1:
            return ports[0]
        if seen and not ports:
            raise Problem("The TX1 sees the laser scanner's USB adapter, but has no driver for it (cp210x).")
    return hits[0] if hits else None


def command(code, payload=None):
    if payload is None:
        return bytes([0xA5, code])
    out = bytes([0xA5, code, len(payload)]) + payload
    check = 0
    for b in out:
        check ^= b
    return out + bytes([check])


def _answers(port):
    """Ask what is there who it is. Only a laser scanner answers this."""
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout, ser.write_timeout = port, BAUD, 0.1, 0.5
    ser.dtr, ser.rts = True, False      # RTS without DTR restarts an ESP32, and pyserial sets DTR first. So RTS falls here, DTR after that
    ser.open()
    try:
        try:
            ser.dtr = False
        except OSError:                 # a port without such lines
            pass
        ser.write(command(STOP))
        time.sleep(0.05)
        ser.reset_input_buffer()
        data, end = b"", time.monotonic() + 0.8
        ser.write(command(INFO))
        while time.monotonic() < end and b"\xa5\x5a\x14\0\0\0\x04" not in data:
            data += ser.read(64)
        return b"\xa5\x5a\x14\0\0\0\x04" in data
    finally:
        ser.close()


_WHO, _ASK = {}, threading.Lock()


def is_scanner(port, ask=_answers):
    """Whether the laser scanner is on this port. An ESP32 has the same USB chip, and must not be mistaken for it."""
    port = os.path.realpath(port)
    if SCANNER is not None and SCANNER.port and os.path.realpath(SCANNER.port) == port:
        return True
    with _ASK:
        try:
            st = os.stat(port)
            plugged = (st.st_ino, st.st_rdev)       # another one after unplugging
        except OSError:
            return False
        known = _WHO.get(port)
        if known and known[0] == plugged and time.monotonic() < known[2]:
            return known[1]
        try:
            got, keep = ask(port), 600.0
        except Exception:               # busy, or no permission: ask again later
            got, keep = False, 10.0
        _WHO[port] = (plugged, got, time.monotonic() + keep)
        return got


class Points(object):
    """Bytes of a scan -> whole turns of (degrees clockwise, meters)."""

    def __init__(self):
        self.buf, self.turn, self.begun, self.lost = b"", [], False, 4

    def feed(self, data):
        """The turns that these bytes complete."""
        buf, i, done = self.buf + data, 0, []
        while i + 5 <= len(buf):
            b = buf[i]
            # the start bit comes with its inverse, and the next byte has a fixed bit: else it is out of step
            angle = ((buf[i + 1] >> 1) | (buf[i + 2] << 7)) / 64.0
            fits = (b & 1) != ((b >> 1) & 1) and buf[i + 1] & 1 and angle < 361.0 and not (b & 1 and 20 < angle < 340)
            if not fits:
                self.lost = 4           # that many must fit in a row before they count again
                i += 1
                continue
            if self.lost:
                if i + 5 * self.lost > len(buf):
                    break
                if any((buf[k] & 1) == ((buf[k] >> 1) & 1) or not buf[k + 1] & 1 for k in range(i + 5, i + 5 * self.lost, 5)):
                    i += 1
                    continue
                self.lost = 0
            if b & 1:
                if self.begun and len(self.turn) >= 20:
                    done.append(self.turn)
                self.turn, self.begun = [], True
            dist = (buf[i + 3] | (buf[i + 4] << 8)) / 4000.0
            if NEAR_M <= dist <= FAR_M and len(self.turn) < 4000:
                self.turn.append((angle, dist))
            i += 5
        self.buf = buf[i:]
        return done


class Lidar(object):
    def __init__(self, make=None, find=None):
        self._make = make or (lambda port: serial.Serial(port, BAUD, timeout=0.1, write_timeout=0.5))
        self._find = find or find_port
        self._can = make is not None or serial is not None
        self._lock = threading.Lock()
        self._wake, self._quit = threading.Event(), False
        self._thread = None
        self.port = None                # while it is open
        self.note, self.model, self._turn, self._at, self._n = "", "", [], 0.0, 0
        self.stands = None              # () -> (x, y, heading) by his own count, to compare one turn with the next
        self._then, self._before, self._known = None, [], (None, None)       # how he stood at the newest turn; the turns before it: (turn, when, how he stood)
        self.set = dict(DEFAULTS)
        try:
            with open(PATH, encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("ahead") == 0.0 and saved.get("height") == 0.6:        # never placed: that was the default before he had one
                saved = dict((k, v) for k, v in saved.items() if k not in ("ahead", "height"))
            self.set.update((k, v) for k, v in saved.items() if k in DEFAULTS)
        except (OSError, ValueError, AttributeError):
            pass

    def start(self):
        self._thread = threading.Thread(target=self._run, name="lidar")
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._quit = True
        self._wake.set()
        if self._thread is not None:
            self._thread.join(3.0)

    def change(self, data):
        """{"on", "turn" (degrees to the right that its front is off), "ahead" (meters before the wheel axle), "right" (of his middle), "height", "flip",
        "tilt" and "lean" (degrees, see axes)}. None or what is wrong."""
        new = dict(self.set)
        try:
            for k in ("on", "flip"):
                if k in data:
                    new[k] = bool(data[k])
            if "turn" in data:
                new["turn"] = (float(data["turn"]) + 180.0) % 360.0 - 180.0
            for k in ("ahead", "right", "height"):
                if k in data:
                    new[k] = max(-2.0, min(2.0, float(data[k]))) if math.isfinite(float(data[k])) else float("nan")
            for k in ("tilt", "lean"):
                if k in data:
                    new[k] = max(-TIPPED, min(TIPPED, float(data[k]))) if math.isfinite(float(data[k])) else float("nan")
            if not all(math.isfinite(new[k]) for k in ("turn", "ahead", "right", "height", "tilt", "lean")):
                return "That is not a number."
        except (TypeError, ValueError):
            return "That is not a number."
        self.set = new
        self._wake.set()
        try:
            with open(PATH + ".tmp", "w", encoding="utf-8") as f:
                json.dump(new, f)
            os.replace(PATH + ".tmp", PATH)
        except (OSError, IOError) as e:
            return "Changed, but not remembered for the next start: %s" % e
        return None

    def newest(self):
        """(number, when it was complete, [(degrees clockwise, meters)]) of the newest turn, or None."""
        with self._lock:
            return (self._n, self._at, self._turn) if self._turn else None

    def dots(self):
        """[(right, forward)] in meters from the middle of his wheel axle, without himself, what is attached to him, and what he fits under."""
        top = simulator.size("height") + 0.15
        return [p[:2] for p in self.places() if p[2] < top]

    def places(self):
        """[(right, forward, up)], without the floor and the ceiling either, and without what no turn before this one hit."""
        return [p[:3] for p in self.beams() if p[3]]

    @staticmethod
    def _placed(turn, s):
        """[(right, forward, up)] of a turn, all of it."""
        ((rx, ry, rz), (_, fy, fz)), out = axes(s), []
        for angle, dist in turn:
            a = math.radians((-angle if s["flip"] else angle) + s["turn"])
            u, v = dist * math.sin(a), dist * math.cos(a)
            out.append((u * rx + s["right"], u * ry + v * fy + s["ahead"], u * rz + v * fz + s["height"]))
        return out

    def beams(self):
        """[(right, forward, up, whether it is a thing)] of the newest turn. The others are the floor, the ceiling, himself, or were hit only once."""
        s = self.set
        with self._lock:
            if not self._turn or time.monotonic() - self._at >= STALE_S:
                return []
            turn, then, before, key = self._turn, self._then, list(self._before), (self._n, id(s))
            if self._known[0] == key:
                return self._known[1]
        all_, (front, back, side) = self._placed(turn, s), simulator.shape()
        yes = [lowest(q[1], z, s["height"]) < z < CEILING_M and not (abs(x) <= side and -back <= y <= front) for (x, y, z), q in zip(all_, turn)]
        if votes.np is not None and before and any(yes):
            np = votes.np
            again = votes.twice(np.array([p[:2] for p, y in zip(all_, yes) if y]), then, [(np.array(self._placed(t, s)).reshape(-1, 3)[:, :2], h) for t, _, h in before]).tolist()
            again.reverse()
            yes = [y and again.pop() for y in yes]
        out = [p + (y,) for p, y in zip(all_, yes)]
        with self._lock:
            self._known = key, out
        return out

    def state(self):
        dots = self.places() if self.set["on"] else []
        step = max(1, int(math.ceil(len(dots) / 360.0)))
        return dict(self.set, note=self.note, model=self.model, n=self._n, ok=bool(dots),
                    dots=[[round(v, 2) for v in p] for p in dots[::step]])

    # ------------------------------------------------------------- the scanner

    def _run(self):
        while not self._quit:
            self._wake.clear()
            if not self.set["on"]:
                self.note = ""
                self._wake.wait()
                continue
            ser = None
            try:
                if not self._can:
                    raise Problem("pyserial is not installed (sudo apt-get install python3-serial)")
                port = self._find()
                if not port:
                    raise Problem("The laser scanner is not connected: the TX1 does not see its USB adapter. Try another cable, some only carry power.")
                self.note = "Starting the laser scanner..."
                ser = self._make(port)
                self.port = port
                self._scan(ser)
            except Problem as e:
                self.note = str(e)
            except Exception as e:
                self.note = "Twisty has no permission to use the laser scanner." if getattr(e, "errno", None) == 13 else "Laser scanner: %s" % str(e)[:120]
            finally:
                if ser is not None:
                    self._rest(ser)
                self.port = None
            with self._lock:
                self._turn, self._before = [], []
            if self.set["on"] and not self._quit:
                self._wake.clear()
                self._wake.wait(RETRY_S)

    def _rest(self, ser):
        """Laser and motor off."""
        try:
            ser.write(command(STOP))
            time.sleep(0.02)
            ser.write(command(SET_PWM, b"\0\0"))
            ser.dtr = True
            time.sleep(0.02)
        except Exception:
            pass
        try:
            ser.close()
        except Exception:
            pass

    def _answer(self, ser, code, kind, payload=None, wait_s=1.0):
        """The bytes of an answer of this kind, or None."""
        ser.write(command(code, payload))
        buf, end = b"", time.monotonic() + wait_s
        while time.monotonic() < end and not self._quit:
            buf += ser.read(64)
            at = buf.find(b"\xa5\x5a")
            while at >= 0 and len(buf) >= at + 7:
                size = int.from_bytes(buf[at + 2:at + 6], "little") & 0x3FFFFFFF
                if buf[at + 6] != kind or size > 64:
                    at = buf.find(b"\xa5\x5a", at + 2)
                    continue
                if len(buf) >= at + 7 + size:
                    return buf[at + 7:at + 7 + size]
                break
        return None

    @staticmethod
    def _waits(ser):
        """How many seconds of its measurements are still in line: while the TX1 is busy they pile up, and the turn that was just read is so much older."""
        try:
            return min(0.4, ser.in_waiting * 10.0 / ser.baudrate)
        except Exception:
            return 0.0

    def _scan(self, ser):
        ser.dtr = False                 # with some adapters this line is the motor switch
        ser.write(command(STOP))
        time.sleep(0.1)
        ser.reset_input_buffer()
        info = self._answer(ser, INFO, 0x04)
        if not info or len(info) < 20:
            raise Problem("Something is connected, but it does not answer as a laser scanner. Check the cable between the scanner and its adapter.")
        self.model = "A%dM%d, firmware %d.%02d" % (info[0] >> 4, info[0] & 15, info[2], info[1])
        health = self._answer(ser, HEALTH, 0x06)
        if health and health[0] == 2:
            raise Problem("The laser scanner reports a fault (code %d). Unplug it and plug it in again." % (health[1] | health[2] << 8))
        board = self._answer(ser, BOARD, 0xFF, b"\0\0\0\0", 0.5)
        if board and board[0] & 1:
            ser.write(command(SET_PWM, bytes([PWM & 255, PWM >> 8])))
        time.sleep(0.5)
        ser.reset_input_buffer()
        if self._answer(ser, SCAN, 0x81, wait_s=2.0) is None:
            raise Problem("The laser scanner does not start scanning.")
        points, last = Points(), time.monotonic() + 3.0      # the motor needs a moment
        while self.set["on"] and not self._quit:
            for turn in points.feed(ser.read(256)):
                last = time.monotonic() - self._waits(ser)
                stands = tuple(self.stands()) if self.stands is not None else (0.0, 0.0, 0.0)
                with self._lock:
                    if self._turn:
                        self._before = [b for b in self._before if last - b[1] < AGAIN_S][-1:] + [(self._turn, self._at, self._then)]
                    began, self._turn, self._at, self._n, self._then = self._at if self._turn else None, turn, last, self._n + 1, stands
                bag.put("laser", last, {"turn": turn, "began": began, "number": self._n})
                self.note = ""
            if time.monotonic() - last > STALE_S:
                raise Problem("The laser scanner stopped sending. Its motor may not be turning: it needs a strong USB port.")


SCANNER = None


def start():
    global SCANNER
    SCANNER = Lidar()
    SCANNER.start()


def stop():
    if SCANNER is not None:
        SCANNER.stop()
