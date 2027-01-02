#!/usr/bin/env python3
"""Which Xbox controller the ESP32 is paired with, and pairing another while it is plugged into the TX1.

The ESP32 remembers it itself and connects to no other. Its commands are in Xbox.ino of
robot-base-controller. Without the USB cable it still reports it by way of the Mega, see robot_service.py.

Python 3.6 compatible.
"""
import json
import os
import re
import threading
import time

import lidar
import update
import usb_ports
import weight_index

try:
    import serial
except ImportError:
    serial = None

CHIPS = ("10c4", "303a")        # on ESP32 boards
MAYBE = "1a86"                  # also, but on copies of the Mega too
MATE_S = 125.0                  # the ESP32 gives up after 120
ANSWER = re.compile(br'XBOX (\{[^{}\n]*\})')
ID = re.compile(r"^[0-9A-F]{12}$")
SILENT = "The ESP32 does not answer. It needs its new firmware: Settings, Software, Check for updates."
TELLS_FIRMWARE = 16             # the Mega passes on the version of the ESP32 from here on
OLD = "The ESP32 needs its new firmware for that: Settings, Software, Check for updates."


def names_path():
    return os.path.join(weight_index.INDEX_ROOT, "controllers.json")


def names():
    try:
        with open(names_path(), encoding="utf-8") as f:
            return dict((k, v) for k, v in json.load(f).items() if isinstance(v, str))
    except (OSError, ValueError, AttributeError):
        return {}


def rename(address, name):
    """Remember what a controller is called, "" to forget it."""
    if not ID.match(str(address)):
        return {"ok": False, "error": "That is not the ID of a controller."}
    known = names()
    name = " ".join(str(name or "").split())[:30]
    known.pop(address, None)
    if name:
        known[address] = name
    try:
        with open(names_path() + ".tmp", "w", encoding="utf-8") as f:
            json.dump(known, f, indent=1, sort_keys=True)
        os.replace(names_path() + ".tmp", names_path())
    except OSError as e:
        return {"ok": False, "error": "The name could not be saved: %s" % e}
    return {"ok": True}


def find_port():
    """The ESP32's port, or None. The laser scanner has the same chip, so that one is left out."""
    if lidar.SCANNER is not None and lidar.SCANNER.set.get("on") and not lidar.SCANNER.port:
        return None                     # it is just looking for its own
    found = usb_ports.devices()
    chips = CHIPS + ((MAYBE,) if any(d["vendor"] in usb_ports.ARDUINO for d in found) else ())
    ports = [p for d in found if d["vendor"] in chips for p in d["ports"] if d["vendor"] != "10c4" or not lidar.is_scanner(p)]
    return ports[0] if len(ports) == 1 else None


def command(text):
    cs = 0
    for b in text.encode("ascii"):
        cs ^= b
    return ("\n%s*%02X\n" % (text, cs)).encode("ascii")


def parse(data):
    """The newest answer in what the ESP32 sent, or None. The frames for the Mega are in between."""
    found = ANSWER.findall(data)
    for text in reversed(found):
        try:
            d = json.loads(text.decode("ascii"))
            return {"saved": [str(a) for a in d["saved"] if ID.match(str(a))], "on": str(d["on"]), "mating": bool(d["mating"]), "one": bool(d.get("one")),
                    "fw": int(d.get("fw") or 0)}
        except (ValueError, KeyError, TypeError):
            continue
    return None


def open_port(port):
    ser = serial.Serial()
    ser.port, ser.baudrate, ser.timeout, ser.write_timeout = port, 115200, 0.2, 1.0
    ser.dtr = ser.rts = False       # together these two would hold the ESP32 in reset
    ser.open()
    return ser


CACHE_REFRESH_S = 3.0


class XboxLink(object):
    def __init__(self, port=find_port, opener=open_port, cache=None):
        self._port, self._open = port, opener
        self._busy = threading.Lock()       # held while the port is open
        self._stop = threading.Event()
        self.mating = False
        self.note = ""
        self.read = None                    # (port, answer) of the last talk
        self._old = None
        self._use_cache = (port is find_port) if cache is None else bool(cache)
        self._cache_lock = threading.Lock()
        self._cached_port = None
        self._cached_names = {}
        self._cached_old = False
        self._cache_wake = threading.Event()
        self._cache_quit = threading.Event()
        self._cache_thread = None

    def start(self):
        """Start the background thread that caches USB port, controller names, and firmware check."""
        if not self._use_cache:
            return self
        with self._cache_lock:
            if self._cache_thread is not None and self._cache_thread.is_alive():
                return self
            t = threading.Thread(target=self._cache_loop, name="xbox-link", daemon=True)
            self._cache_thread = t
            t.start()
        return self

    def stop_cache(self):
        self._cache_quit.set()
        self._cache_wake.set()

    def _refresh_cache(self):
        try:
            port = self._port()
        except Exception:
            port = None
        try:
            known = names()
        except Exception:
            known = {}
        try:
            old = self.old()
        except Exception:
            old = False
        with self._cache_lock:
            self._cached_port = port
            self._cached_names = known
            self._cached_old = old

    def _cache_loop(self):
        while not self._cache_quit.is_set():
            self._refresh_cache()
            self._cache_wake.wait(CACHE_REFRESH_S)
            self._cache_wake.clear()

    def _talk(self, ser, text, seconds=6.0):
        """Send it until it is answered: opening the port may have restarted the ESP32."""
        end, sent, data = time.monotonic() + seconds, 0.0, b""
        while time.monotonic() < end:
            if time.monotonic() - sent > 1.0:
                ser.write(command(text))
                sent = time.monotonic()
            data = (data + (ser.read(256) or b""))[-4096:]
            got = parse(data)
            if got:
                return got
        return None

    def _with_port(self, work):
        port = self._port()
        if not port:
            return {"ok": False, "error": "The ESP32 is not plugged into the TX1."}
        if not self._busy.acquire(False):
            return {"ok": False, "error": "Still busy with the ESP32. Wait a moment."}
        ser = None
        try:
            ser = self._open(port)
            return work(ser, port)
        except Exception as e:              # pyserial raises more than its own errors when a cable is pulled
            return {"ok": False, "error": "The connection to the ESP32 failed: %s" % e}
        finally:
            if ser is not None:
                try:
                    ser.close()
                except Exception:
                    pass
            self._busy.release()

    def _say(self, text):
        def work(ser, port):
            got = self._talk(ser, text)
            if not got:
                self.read = (port, None)
                return {"ok": False, "error": SILENT}
            self.read = (port, got)
            return dict(got, ok=True)
        return self._with_port(work)

    def look(self):
        return self._say("XB LIST")

    def mate(self):
        """Let a new controller take the place of the present one. It goes on in the background, see status()."""
        if self.mating:
            return {"ok": True}
        started, first = threading.Event(), [None]

        def work(ser, port):
            got = self._talk(ser, "XB LIST")
            if got and not got["one"]:
                return {"ok": False, "error": OLD}
            old = got["saved"] if got else []
            if got:
                ser.write(command("XB MATE"))
                time.sleep(0.3)
                got = self._talk(ser, "XB LIST")
            self.read = (port, got)
            if not got:
                return {"ok": False, "error": SILENT}
            self.mating, self.note = True, ""
            self._stop.clear()
            started.set()
            end = time.monotonic() + MATE_S
            while time.monotonic() < end and not self._stop.is_set():
                got = self._talk(ser, "XB LIST", 3.0) or got    # it is silent for some seconds while it connects
                self.read = (port, got)
                if got["saved"] and got["saved"] != old:
                    for a in old:
                        rename(a, "")
                    self.note = "Paired."
                    return {"ok": True}
                if not got["mating"]:
                    break
                self._stop.wait(1.0)
            ser.write(command("XB STOP"))
            self._talk(ser, "XB LIST", 2.0)
            self.note = "" if self._stop.is_set() else "No new controller connected, so the present one stays."
            return {"ok": True}

        def run():
            res = self._with_port(work)
            if self.mating and not res["ok"]:
                self.note = res["error"]
            self.mating = False
            first[0] = res
            started.set()

        t = threading.Thread(target=run, name="mate")
        t.daemon = True
        t.start()
        started.wait(20)
        return first[0] or {"ok": True}

    def stop(self):
        self._stop.set()
        return {"ok": True}

    def change(self, data):
        do, address = data.get("do"), str(data.get("id") or "")
        if do == "name":
            res = rename(address, data.get("name"))
            if res.get("ok") and self._use_cache:
                with self._cache_lock:
                    self._cached_names = names()
                self._cache_wake.set()
            return res
        if do in ("look", "mate", "stop"):
            res = getattr(self, do)()
            if self._use_cache:
                self._cache_wake.set()
            return res
        return {"ok": False, "error": "Unknown action."}

    def old(self):
        """Whether the ESP32 was last flashed with something else than what is here. That can't change while the agent runs."""
        if self._old is None:
            self._old = update.esp32_outdated([])
        return self._old

    def firmware(self, stat, pad):
        """A sentence on the firmware the ESP32 has, only from what it says itself. stat, pad: what the Mega says, or None."""
        here = self.read[1] if self.read and self.read[0] == self._port() else None
        heard = bool(pad and pad["heard"])
        version = (pad["fw"] if heard else 0) or (here["fw"] if here else 0)
        if version:
            return "The ESP32 runs firmware version %d." % version
        if here or (heard and int((stat or {}).get("fw") or 0) >= TELLS_FIRMWARE):
            return "The ESP32 runs older firmware that doesn't tell its version."
        if not stat:
            return "The ESP32's firmware version is unknown: it comes by way of the Mega, which is not connected."
        if int(stat.get("fw") or 0) < TELLS_FIRMWARE:
            return "The ESP32's firmware version is unknown: the Mega needs firmware %d to pass it on." % TELLS_FIRMWARE
        return "Nothing is heard from the ESP32, so its firmware version is unknown."

    def status(self, stat, pad):
        """What the page shows. stat, pad: what the Mega says, or None. Never blocks on USB/disk when caching is on."""
        if self._use_cache:
            self.start()
            with self._cache_lock:
                port = self._cached_port
                known = dict(self._cached_names)
                old_fw = self._cached_old
        else:
            port = self._port()
            known = names()
            old_fw = self.old()
        if self.read and self.read[0] != port:
            self.read = None                # unplugged since
        here = self.read[1] if self.read else None
        heard = bool(pad and pad["heard"])
        told = here or (pad if heard else None) or {"saved": [], "on": ""}
        return {"plugged": bool(port), "looked": bool(self.read), "known": bool(here or heard),
                "old": not here["one"] if here else old_fw,
                "old_mega": bool(stat) and int(stat.get("fw") or 0) < 10, "xbox": bool(stat and stat.get("xbox")),
                "mating": self.mating, "note": self.note, "battery": pad["battery"] if heard else 0,
                "on": pad["on"] if heard else told["on"],
                "saved": [{"id": a, "name": known.get(a, "")} for a in told["saved"]]}


LINK = XboxLink()
