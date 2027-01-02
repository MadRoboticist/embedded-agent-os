"""The front camera (the RealSense D435, color and depth) that drops out, or comes up on USB 2, and getting it back by itself.

It watches, in its own thread, whether the RealSense is on USB at all, how fast that link is (sysfs "speed": 480 is USB 2,
5000 USB 3), and when its depth and color pictures last came. Nothing here runs in the control loop or while a status is made:
those only read what this thread last found.

When it is gone or sends nothing for STALL_S:
  1. its streams are opened again (depth.py and the front camera in vision_detector.py look at generation())
  2. a USB port reset, the same as Intel's hardware_reset(): USBDEVFS_RESET on /dev/bus/usb/BBB/DDD. It comes back as a new device
  3. its port is switched off and on ("authorized"), or if that isn't allowed, unbound and bound again in the USB driver
  4. if uhubctl is there, the power of its hub port is cycled
with growing waits between tries, and at most MAX_TRIES tries in any 10 minutes.

When it is on USB 2, the reset is tried up to USB2_TRIES times to get USB 3. If it stays on USB 2 it runs in the best USB 2 mode
(depth.py picks that), and the page says so.

Python 3.6 compatible. Test: test_rs_reset.py
"""
import collections
import glob
import os
import threading
import time

SYS = "/sys/bus/usb/devices"
DEV = "/dev/bus/usb"
REALSENSE = "8086"
REAL_NAMES = {"0ad3": "D415", "0ad4": "D430", "0b07": "D435", "0b3a": "D435i", "0b5b": "D405", "0b5c": "D455", "0b64": "L515", "0b48": "SR305"}
STALL_S = 5.0               # no picture from any reader for so long: it stalled (was 2 s: a busy consumer took longer than that)
STALL_CHECKS = 2            # and on so many checks in a row
GONE_S = 3.0                # not on USB for so long, after it was: it is lost
CHECK_S = 0.5
REOPEN_WAIT_S = 4.0         # after opening again, so long to see pictures before the next step
RESET_WAIT_S = 10.0         # after a reset, so long for it to come back
USB2_TRIES = 2
USB2_SETTLE_S = 8.0         # after a reset for USB 2, so long for its streams to open and tell
MAX_TRIES = 6               # in any WINDOW_S
WINDOW_S = 600.0
BACKOFF_S = (0.0, 5.0, 15.0, 30.0, 60.0)
USBDEVFS_RESET = 0x5514
STALL_REOPENS = 2           # a stall while it is on USB: opened again so many times, then left alone until pictures come
STALL_AGAIN_S = 20.0        # between those

FRESH_S = 1.5               # a picture this new: it is giving pictures now
USB2_NOTE = "Front camera is on USB 2, so it runs slower. Try another port or cable."


def _read(path):
    try:
        with open(path) as f:
            return f.read().strip()
    except (OSError, IOError, UnicodeDecodeError):
        return ""


def find(sys_root=SYS):
    """The RealSense on USB: {"port", "speed", "usb2", "bus", "dev"}, or None. A hub is not one."""
    for d in sorted(glob.glob(os.path.join(sys_root, "*"))):
        if _read(os.path.join(d, "idVendor")) != REALSENSE or _read(os.path.join(d, "idProduct")) not in REAL_NAMES:
            continue
        speed = _read(os.path.join(d, "speed"))
        try:
            bus, dev = int(_read(os.path.join(d, "busnum")) or 0), int(_read(os.path.join(d, "devnum")) or 0)
        except ValueError:
            bus, dev = 0, 0
        return {"port": os.path.basename(d), "speed": speed, "usb2": speed in ("1.5", "12", "480"), "bus": bus, "dev": dev}
    return None


class Usb(object):
    """The ways to reset it, on the real TX1. Each returns (done, why not)."""

    def __init__(self, sys_root=SYS, dev_root=DEV):
        self.sys, self.dev = sys_root, dev_root

    def port_reset(self, cam):
        import fcntl
        path = os.path.join(self.dev, "%03d" % cam["bus"], "%03d" % cam["dev"])
        try:
            fd = os.open(path, os.O_WRONLY)
        except OSError as e:
            return False, "can't open %s: %s" % (path, e.strerror or e)
        try:
            fcntl.ioctl(fd, USBDEVFS_RESET, 0)
            return True, ""
        except OSError as e:
            return False, "USB reset refused: %s" % (e.strerror or e)
        finally:
            os.close(fd)

    @staticmethod
    def _write(path, text):
        try:
            with open(path, "w") as f:
                f.write(text)
            return True, ""
        except (OSError, IOError) as e:
            return False, "%s: %s" % (path, e.strerror or e)

    def replug(self, cam):
        """Off and on again: its "authorized" switch, else unbind and bind in the USB driver."""
        port = cam["port"]
        switch = os.path.join(self.sys, port, "authorized")
        if os.access(switch, os.W_OK):
            ok, why = self._write(switch, "0")
            if ok:
                time.sleep(1.0)
                for _ in range(3):
                    ok, why = self._write(switch, "1")
                    if ok:
                        return True, ""
                    time.sleep(0.5)
                return False, why
        driver = os.path.join(self.sys, "..", "drivers", "usb")
        if not os.access(os.path.join(driver, "unbind"), os.W_OK):
            return False, "no permission to switch its USB port off and on"
        ok, why = self._write(os.path.join(driver, "unbind"), port)
        time.sleep(1.0)
        ok2, why2 = self._write(os.path.join(driver, "bind"), port)
        return (ok and ok2), (why if not ok else why2)

    def power_cycle(self, cam):
        """With uhubctl, if it is installed and allowed to."""
        import shutil
        import subprocess
        if not shutil.which("uhubctl"):
            return False, "uhubctl is not installed"
        port = cam["port"]
        if "." not in port:
            return False, "it is plugged straight into the TX1, whose ports uhubctl can't switch"
        hub, at = port.rsplit(".", 1)
        try:
            p = subprocess.run(["uhubctl", "-l", hub, "-p", at, "-a", "cycle", "-d", "2"], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, timeout=15)
            return p.returncode == 0, "" if p.returncode == 0 else "uhubctl failed"
        except Exception as e:
            return False, "uhubctl: %s" % e


class Guard(object):
    """look() -> find(), pictures() -> {"depth": when or None, "color": when or None, "used": whether it is one of his cameras},
    asleep() -> bool. usb: port_reset, replug, power_cycle."""

    STEPS = ("reopen", "reset", "replug", "power")

    def __init__(self, look=find, pictures=None, asleep=None, usb=None, clock=time.monotonic, sleep=time.sleep, log=None, event=None):
        self.look, self.pictures, self.asleep = look, pictures or (lambda: {}), asleep or (lambda: False)
        self.usb, self.clock, self.sleep = usb or Usb(), clock, sleep
        self.log = log or (lambda text: print("[front camera] " + text))
        self.event = event or self._perf
        self.lock = threading.Lock()
        self.generation = 0
        self.dropouts = 0
        self.recovered = 0
        self.message, self.state, self.usb_link = "", "ok", ""
        self.tries = collections.deque()         # when each recovery try began
        self.usb2_tries = 0
        self.usb2_done = False                  # tried enough for this time on USB 2
        self._was_there = None                  # last time it was seen on USB
        self._seen_once = False
        self._down_since = None                 # when the present dropout began
        self._why = ""
        self._step = 0
        self._try = 0                           # tries in this dropout
        self._next = 0.0                        # nothing more before this
        self._acting = False
        self._usb2_since = None
        self._last_port = None
        self._usb2_said = False
        self._late_checks = 0
        self._stall_reopens = 0
        self._quit = threading.Event()
        self._thread = None

    @staticmethod
    def _perf(what, detail=""):
        try:
            import performance
            performance.event(what, waited=detail)
        except Exception:
            pass

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="front-camera", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._quit.set()

    def _run(self):
        while not self._quit.is_set():
            try:
                self.check()
            except Exception as e:
                self.log("watching it failed: %r" % e)
            self._quit.wait(CHECK_S)

    def _say(self, text, detail=""):
        self.log(text + (" | " + detail if detail else ""))
        self.event("front camera: " + text, detail)

    # ------------------------------------------------------------ what others ask

    def status(self):
        """For the page. Never waits on USB."""
        fresh = None
        try:
            pics = self.pictures() or {}
            now = self.clock()
            ts = [pics.get(k) for k in ("depth", "color") if pics.get(k) is not None]
            if ts:
                busy = pics.get("busy") or {}
                fresh = any(busy.values()) or now - max(ts) <= FRESH_S
        except Exception:
            fresh = None
        with self.lock:
            message = self.message
            if fresh and self.state in ("down", "resetting") and "USB 2" not in message:
                message = ""            # pictures are coming now: don't tell the page it dropped out
            return {"message": message, "state": self.state, "usb": self.usb_link, "dropouts": self.dropouts,
                    "recovered": self.recovered, "tries": self._try, "usb2_tries": self.usb2_tries, "fresh": fresh}

    def wants_reopen(self, seen):
        """A stream that opened at generation `seen` asks: should it close and open again?"""
        return self.generation != seen

    # ------------------------------------------------------------ watching

    def check(self):
        now = self.clock()
        cam = self.look()
        pics = self.pictures() or {}
        if self.asleep() or not pics.get("used", True):
            self._was_there = now if cam else self._was_there
            return
        with self.lock:
            self.usb_link = "" if cam is None else ("2" if cam["usb2"] else "3")
        if cam is not None:
            self._seen_once = True
            self._was_there = now
        why = ""
        if cam is None:
            self._late_checks = 0
            if self._seen_once and self._was_there is not None and now - self._was_there > GONE_S:
                why = "lost"
        else:
            since = self._late(now, pics)
            self._late_checks = self._late_checks + 1 if since else 0
            if since and self._down_since is None and self._late_checks >= STALL_CHECKS:
                why = "stalled"
            elif self._down_since is not None:
                why = self._why
        if cam is None and self._down_since is not None and self._why == "stalled" and self._seen_once and self._was_there is not None and now - self._was_there > GONE_S:
            self._why = "lost"           # it stalled, and then left USB: from now on the USB steps are allowed
            self._step = 1
        if self._down_since is None and why:
            self._begin(now, why, cam)
        if self._down_since is not None:
            if self._back(now, cam, pics):
                self._end(now, cam)
            else:
                self._recover(now, cam)
            return
        self._usb2(now, cam)

    @staticmethod
    def _late(now, pics):
        """Whether a stream of it gives no pictures. A closed color stream only counts if the depth gives none either:
        somebody may just have switched the front camera off."""
        busy = pics.get("busy") or {}
        late = dict((k, pics.get(k) is not None and now - pics[k] > STALL_S and not busy.get(k)) for k in ("depth", "color"))
        # A picture from any reader of it counts: one stream still giving pictures means the camera is not stalled,
        # whatever another reader of it does (paused, switched off, or busy).
        known = [k for k in ("depth", "color") if pics.get(k) is not None]
        return bool(known) and all(late[k] for k in known)

    def _begin(self, now, why, cam):
        self._down_since, self._why, self._step, self._try = now, why, 0, 0
        self._stall_reopens = 0
        self.dropouts += 1
        with self.lock:
            self.state = "down"
            self.message = ("Front camera dropped out (lost on USB), resetting it (try 1)" if why == "lost"
                            else "Front camera sends no pictures, opening it again")
        self._say("dropped out: %s" % ("it is not on USB any more" if why == "lost" else "no picture for %.0f s" % STALL_S),
                  "dropout %d" % self.dropouts)

    def _back(self, now, cam, pics):
        if cam is None:
            return False
        since = [t for t in (pics.get("depth"), pics.get("color")) if t is not None]
        if not since:
            return self._why == "lost" and now - self._down_since > RESET_WAIT_S      # nobody reads it: being there is enough
        fresh = [t for t in since if t > self._down_since and now - t <= STALL_S]
        return bool(fresh) and not self._late(now, pics)

    def _end(self, now, cam):
        took = now - self._down_since
        self.recovered += 1
        self._down_since = None
        with self.lock:
            self.state = "usb2" if cam["usb2"] else "ok"
            self.message = USB2_NOTE if cam["usb2"] else ""
        self._say("back after %.1f s, on USB %s" % (took, "2" if cam["usb2"] else "3"), "after %d tries" % self._try)
        self._usb2_since = None

    def _allowed(self, now):
        while self.tries and now - self.tries[0] > WINDOW_S:
            self.tries.popleft()
        return len(self.tries) < MAX_TRIES

    def _recover(self, now, cam):
        if now < self._next or self._acting:
            return
        if self._why == "stalled" and cam is not None:
            # There on USB, just no pictures: only open its streams again, never a USB reset, port switch or power cycle.
            if self._stall_reopens >= STALL_REOPENS:
                with self.lock:
                    self.state = "down"
                    self.message = "Front camera sends no pictures, though it is on USB. It is left alone until pictures come again."
                return
            self._stall_reopens += 1
            self._try += 1
            self.generation += 1
            with self.lock:
                self.state = "resetting"
                self.message = "Front camera sends no pictures, opening it again (%d of %d)" % (self._stall_reopens, STALL_REOPENS)
            self._say("no pictures: opening it again (%d of %d)" % (self._stall_reopens, STALL_REOPENS))
            self._next = self.clock() + STALL_AGAIN_S
            return
        if not self._allowed(now):
            with self.lock:
                self.message = "Front camera dropped out, and resetting it %d times in 10 minutes didn't help. Check its cable, hub port and power." % MAX_TRIES
            if self.state != "gave up":
                with self.lock:
                    self.state = "gave up"
                self._say("still down after %d tries in 10 minutes: waiting" % MAX_TRIES)
            self._next = self.tries[0] + WINDOW_S
            return
        step = self.STEPS[min(self._step, len(self.STEPS) - 1)]
        self._step += 1
        self._try += 1
        self.tries.append(now)
        with self.lock:
            self.state = "resetting"
            self.message = "Front camera dropped out, resetting it (try %d)" % self._try
        self._acting = True
        try:
            self._do(step, cam, now)
        finally:
            self._acting = False
        wait = BACKOFF_S[min(self._try, len(BACKOFF_S) - 1)]
        self._next = self.clock() + (RESET_WAIT_S if step != "reopen" else REOPEN_WAIT_S) + wait

    def _do(self, step, cam, now):
        if step == "reopen":
            self.generation += 1
            self._say("try %d: opening it again" % self._try)
            return
        if cam is None and step in ("reset", "power"):
            cam = self.look()
            if cam is None:
                self._say("try %d: %s skipped, it is not on USB" % (self._try, step))
                if step == "reset":
                    self._step = max(self._step, 2)
                return
        if step == "reset":
            ok, why = self.usb.port_reset(cam)
            self._say("try %d: USB reset%s" % (self._try, "" if ok else " not done: " + why))
        elif step == "replug":
            if cam is None:
                cam = self._last_port
            if cam is None:
                self._say("try %d: switching its port skipped, its port is unknown" % self._try)
                return
            ok, why = self.usb.replug(cam)
            self._say("try %d: switching its USB port off and on%s" % (self._try, "" if ok else " not done: " + why))
        elif step == "power":
            ok, why = self.usb.power_cycle(cam or self._last_port or {"port": ""})
            self._say("try %d: power-cycling its hub port%s" % (self._try, "" if ok else " not done: " + why))
            if not ok:
                self._step = 1                  # start over with a reset next time


    def _usb2(self, now, cam):
        if cam is not None:
            self._last_port = cam
        if cam is None or not cam["usb2"]:
            if cam is not None and self._usb2_since is not None and self.usb2_tries:
                self._say("now on USB 3 after %d resets" % self.usb2_tries)
            if cam is not None:
                self._usb2_since, self.usb2_tries, self.usb2_done, self._usb2_said = None, 0, False, False
                with self.lock:
                    if self.state == "usb2":
                        self.state, self.message = "ok", ""
            return
        if self._usb2_since is None:
            self._usb2_since = now
            self._say("came up on USB 2 (speed %s)" % cam["speed"])
            return
        if not self.usb2_done and self.usb2_tries < USB2_TRIES and now - self._usb2_since >= USB2_SETTLE_S and now >= self._next:
            self.usb2_tries += 1
            with self.lock:
                self.state = "usb2"
                self.message = "Front camera is on USB 2, resetting it to try for USB 3 (try %d)" % self.usb2_tries
            ok, why = self.usb.port_reset(cam)
            self._say("on USB 2: USB reset %d of %d%s" % (self.usb2_tries, USB2_TRIES, "" if ok else " not done: " + why))
            self.generation += 1
            self._usb2_since = now + RESET_WAIT_S
            self._next = now + RESET_WAIT_S + USB2_SETTLE_S
            return
        if not self.usb2_done and self.usb2_tries >= USB2_TRIES and now - self._usb2_since >= USB2_SETTLE_S:
            self.usb2_done = True
        if self.usb2_done and not self._usb2_said:
            self._usb2_said = True
            with self.lock:
                self.state, self.message = "usb2", USB2_NOTE
            self._say("stays on USB 2 after %d resets: it runs in the best USB 2 mode" % self.usb2_tries)
        elif not self.usb2_done:
            with self.lock:
                if not self.message:
                    self.state, self.message = "usb2", USB2_NOTE


GUARD = None
_LAST = {"depth": None, "color": None}       # when a picture last came
_OPENED = {"depth": None, "color": None}     # when its stream was opened, while it is open
_ENDED = {"depth": None, "color": None}      # when its stream last closed, if it was open
_BUSY = {"depth": None, "color": None}       # since when its reader works on a picture it has read, if it does
BUSY_MOST_S = 30.0          # a reader busy longer than this is stuck, and counts as giving nothing again


def enabled():
    return os.environ.get("FRONT_CAMERA_WATCH", "1").strip().lower() not in ("0", "off", "no", "false")


def saw_color(camera):
    """A color picture came from camera (its id, "usb:8086:0b07:..."). Counted if it is the RealSense."""
    if isinstance(camera, str) and camera.startswith("usb:" + REALSENSE + ":"):
        _LAST["color"] = time.monotonic()


def busy(which, on):
    """Its reader is working on a picture it has read (on), or is done and reads again (off)."""
    _BUSY[which] = time.monotonic() if on else None


def saw(which):
    """A picture came from its depth or its color stream."""
    _LAST[which] = time.monotonic()


def opened(which):
    """Its stream was opened: from now on, no picture for STALL_S is a stall. Returns the generation it opened at."""
    _OPENED[which] = time.monotonic()
    _ENDED[which] = None
    return GUARD.generation if GUARD is not None else 0


def closed(which):
    _BUSY[which] = None
    if _OPENED[which] is not None:
        _ENDED[which] = time.monotonic()
    _OPENED[which] = None


def wants_reopen(seen):
    return GUARD is not None and GUARD.wants_reopen(seen)


def _pictures():
    """For each stream: when it last gave a picture, or was opened or closed. A stream that closed and doesn't open again
    counts as giving nothing from when it closed. None: it was never opened, so nobody uses it."""
    out = {}
    for k in ("depth", "color"):
        ts = [t for t in (_LAST[k], _OPENED[k], _ENDED[k]) if t is not None]
        out[k] = max(ts) if ts else None
    out["used"] = any(out[k] is not None for k in ("depth", "color"))
    out["color_open"] = _OPENED["color"] is not None
    now = time.monotonic()
    out["busy"] = dict((k, _BUSY[k] is not None and now - _BUSY[k] <= BUSY_MOST_S) for k in ("depth", "color"))
    return out


def start():
    global GUARD
    if not enabled():
        print("[front camera] watching it is off (FRONT_CAMERA_WATCH=0)")
        return None
    if GUARD is None:
        import rest
        GUARD = Guard(pictures=_pictures, asleep=rest.asleep)
        GUARD.start()
    return GUARD


def status():
    return GUARD.status() if GUARD is not None else None
