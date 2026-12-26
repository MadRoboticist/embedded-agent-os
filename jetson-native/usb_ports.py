"""What is plugged into the TX1's USB, and making it look again. Linux sysfs, no root:
run.sh hands the switch of the USB controllers ("authorized") to the agent's user at every power on."""
import glob
import os
import threading
import time

ROOT, DISKS = "/sys/bus/usb/devices", "/sys/block"
ARDUINO = ("2341", "2a03")
MAYBE = ("1a86", "0403")            # serial chips on copies of the Mega; their ports are ttyUSB
_BUSY = threading.Lock()


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, IOError, UnicodeDecodeError):
        return ""


def devices():
    """[{vendor, name, ports}] without hubs."""
    out = []
    for d in sorted(glob.glob(ROOT + "/*-*")):
        vendor = _read(d + "/idVendor")
        if not vendor or _read(d + "/bDeviceClass") == "09":
            continue
        ports = glob.glob(d + "/*/tty/tty*") + glob.glob(d + "/*/ttyUSB*")
        out.append({"vendor": vendor, "name": _read(d + "/product") or "%s:%s" % (vendor, _read(d + "/idProduct")),
                    "ports": sorted("/dev/" + os.path.basename(p) for p in ports)})
    return out


def rescan():
    """Take everything on USB off and on again, as if it was all plugged in anew. False if that is not allowed."""
    switches = [s for s in glob.glob(ROOT + "/usb*/authorized") if os.access(s, os.W_OK)]
    if not switches or any("/usb" in os.path.realpath(d) for d in glob.glob(DISKS + "/*")):
        return False                # never pull a disk out from under him
    try:
        for s in switches:
            with open(s, "w") as f:
                f.write("0")
        time.sleep(1.0)
    finally:
        for s in switches:
            for _ in range(3):
                try:
                    with open(s, "w") as f:
                        f.write("1")
                    break
                except (OSError, IOError):
                    time.sleep(0.5)
    return True


def find_mega(connected, wait_s=10.0):
    """Look for the Mega until connected() is true. {"ok", "text"}: what was found, for people."""
    if not _BUSY.acquire(False):
        return {"ok": False, "error": "Already looking."}
    try:
        def seen():
            found = devices()
            return [d for d in found if d["vendor"] in ARDUINO] or [d for d in found if d["vendor"] in MAYBE]

        def wait(test, seconds):
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                if test():
                    return True
                time.sleep(0.2)
            return bool(test())

        if connected():
            return {"ok": True, "text": "The base is connected."}
        again = False
        if not seen():
            again = rescan()
            wait(seen, wait_s if again else 0)
        mega = seen()
        if mega and wait(connected, wait_s):
            return {"ok": True, "text": "The base is connected."}
        if not mega:
            others = ", ".join(d["name"] for d in devices()) or "nothing"
            return {"ok": False, "error": "The TX1 does not see the Mega on USB%s. It sees: %s. Check its cable and hub%s." % (
                ", also after looking again" if again else "", others, "" if again else ". Restart the TX1 once, then this button can make it look again")}
        if not mega[0]["ports"]:
            return {"ok": False, "error": "The TX1 sees the Mega (%s), but it has no serial port. Unplug it and plug it in again." % mega[0]["name"]}
        return {"ok": False, "seen": True, "port": mega[0]["ports"][0]}
    finally:
        _BUSY.release()
