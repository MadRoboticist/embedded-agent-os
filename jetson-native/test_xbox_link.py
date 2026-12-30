#!/usr/bin/env python3
"""xbox_link.py against a made-up ESP32. No hardware."""
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="xbox-test-")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "external", "overlay", "opt", "agent", "hardware"))
import robot_base
import usb_ports
import xbox_link as xl

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


def wait(test, timeout=4.0):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


A, B = "4416225EB2D4", "441622A55A01"


class Esp(object):
    """Answers like Xbox.ino, with frames for the Mega in between."""
    saved, on, mating, old, deaf, closed, pulled, one = [A], A, 0, False, 0, 0, False, ',"one":1'

    def write(self, data):
        if self.pulled:
            raise OSError("device disconnected")
        for line in data.decode().split("\n"):
            if "*" not in line or self.old:
                continue
            text, cs = line.rsplit("*", 1)
            want = 0
            for c in text:
                want ^= ord(c)
            if int(cs, 16) != want:
                continue
            if Esp.deaf:
                Esp.deaf -= 1
                continue
            if text == "XB MATE":
                Esp.mating = 1
            elif text == "XB STOP":
                Esp.mating = 0
            self.out += b"\xa5\x5a\x80\x80{\n" + ('XBOX {"saved":[%s],"on":"%s","mating":%d%s}\n' % (",".join('"%s"' % a for a in Esp.saved), Esp.on, Esp.mating, Esp.one)).encode() + b"\xa5\x5b\x04"

    def __init__(self):
        self.out = b""

    def read(self, n):
        out, self.out = self.out[:n], self.out[n:]
        if not out:
            time.sleep(0.02)
        return out

    def close(self):
        Esp.closed += 1


port = ["/dev/ttyUSB0"]
link = xl.XboxLink(lambda: port[0], lambda p: Esp())
link._old = False
check("command with its check", xl.command("XB LIST") == b"\nXB LIST*%02X\n" % (ord("X") ^ ord("B") ^ 32 ^ ord("L") ^ ord("I") ^ ord("S") ^ ord("T")))
check("answers", xl.parse(b"XBOX {bad}") is None and xl.parse(b"") is None)
pad = robot_base.parse_pad_line(b'PAD {"heard":1,"on":"4416225EB2D4","battery":80,"saved":["4416225EB2D4"]}\r')
check("report of the Mega", pad == {"heard": True, "on": A, "battery": 80, "saved": [A], "fw": 0} and robot_base.parse_pad_line(b"PAD {") is None)
s = link.status({"fw": 10, "xbox": 1}, pad)
check("known without USB", s["known"] and s["saved"] == [{"id": A, "name": ""}] and s["battery"] == 80 and s["plugged"] and not s["looked"], s)
s = link.status({"fw": 9, "xbox": 1}, None)
check("older firmware", s["old_mega"] and not s["known"], s)
check("no Mega at all", not link.status(None, None)["known"])
Esp.deaf = 1
r = link.change({"do": "look"})
check("the list, although the first question got lost", r["ok"] and r["saved"] == [A] and Esp.closed == 1, r)
s = link.status(None, None)
check("shown without the Mega", s["known"] and s["looked"] and s["on"] == A, s)
check("named", link.change({"do": "name", "id": A, "name": "  Black   one"})["ok"] and link.status(None, None)["saved"][0]["name"] == "Black one")
check("mating starts", link.change({"do": "mate"})["ok"] and link.mating and Esp.mating == 1)
check("one at a time", not link.change({"do": "look"})["ok"])
Esp.saved, Esp.mating = [B], 0
check("the new one is noticed", wait(lambda: not link.mating) and link.note == "Paired." and link.status(None, None)["saved"] == [{"id": B, "name": ""}] and xl.names() == {})
link.change({"do": "mate"})
link.change({"do": "stop"})
check("canceled", wait(lambda: not link.mating) and Esp.mating == 0 and link.note == "")
link.change({"do": "mate"})
Esp.mating = 0
check("nobody came", wait(lambda: not link.mating) and "No new" in link.note)
check("nonsense", not any(link.change(d)["ok"] for d in ({}, {"do": "x"}, {"do": "remove", "id": "zz"}, {"do": "name", "id": "../x", "name": "a"})))
Esp.one = ""
check("firmware that keeps a list", "new firmware" in link.change({"do": "mate"}).get("error", "") and not link.mating and Esp.mating == 0 and link.change({"do": "look"})["ok"] and link.status(None, None)["old"])
Esp.one = ',"one":1'
Esp.pulled = True
check("cable pulled", "failed" in link.change({"do": "look"})["error"])
Esp.pulled, Esp.old = False, True
talk = link._talk
link._talk = lambda ser, text, seconds=0.3: talk(ser, text, 0.3)
check("older ESP32 firmware", "new firmware" in link.change({"do": "look"})["error"] and link.status(None, None)["looked"] and not link.status(None, None)["known"])
port[0] = None
check("unplugged", "not plugged" in link.change({"do": "look"})["error"] and not link.status(None, None)["looked"])

told = lambda fw: robot_base.parse_pad_line(b'PAD {"heard":1,"fw":%d,"on":"","battery":0,"saved":[]}' % fw)
silent = robot_base.parse_pad_line(b'PAD {"heard":0,"fw":0,"on":"","battery":0,"saved":[]}')
check("the ESP32's firmware, by way of the Mega", link.firmware({"fw": 16}, told(3)) == "The ESP32 runs firmware version 3.")
check("it has older firmware", "doesn't tell" in link.firmware({"fw": 16}, told(0)))
check("the Mega has older firmware", "Mega needs firmware 16" in link.firmware({"fw": 15}, pad))
check("the ESP32 is silent", "Nothing is heard" in link.firmware({"fw": 16}, silent) and "Nothing is heard" in link.firmware({"fw": 16}, None))
check("no Mega", "not connected" in link.firmware(None, None))
port[0], Esp.old, Esp.one = "/dev/ttyUSB0", False, ',"one":1,"fw":4'
check("over USB, without the Mega", link.change({"do": "look"})["ok"] and link.firmware(None, None) == "The ESP32 runs firmware version 4." and "version 4" in link.firmware({"fw": 15}, pad))
Esp.one = ',"one":1'
check("over USB, older firmware", link.change({"do": "look"})["ok"] and "doesn't tell" in link.firmware({"fw": 15}, pad))
port[0] = None
check("unplugged, it is not remembered", "unknown" in link.firmware(None, None))

found = []
usb_ports.devices = lambda: found
dev = lambda v, p: {"vendor": v, "name": v, "ports": [p]}
found[:] = [dev("2341", "/dev/ttyACM0"), dev("10c4", "/dev/ttyUSB0")]
check("found next to the Mega", xl.find_port() == "/dev/ttyUSB0")
found[:] = [dev("2341", "/dev/ttyACM0"), dev("1a86", "/dev/ttyUSB0")]
check("also with the other chip", xl.find_port() == "/dev/ttyUSB0")
found[:] = [dev("1a86", "/dev/ttyUSB0")]
check("alone that may be a Mega", xl.find_port() is None)
found[:] = [dev("10c4", "/dev/ttyUSB0"), dev("10c4", "/dev/ttyUSB1")]
check("two: not guessed", xl.find_port() is None)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
