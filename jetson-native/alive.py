"""What state he was in, noted once a minute on the SSD, so that somebody who could not reach him can see afterwards why.

A hard switch-off leaves no other trace: whether he had Wi-Fi, an address, a way to Robolink, memory, a picture. log() is that and the
end of agent.log in one file, for the page. Python 3.6 compatible. Test: test_alive.py
"""
import io
import os
import threading
import time
import zipfile

ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights")
PATH = os.path.join(ROOT, "alive.log")
EVERY_S = 60.0
MOST = 1 << 20              # bytes, some days; then the older half goes
TAIL = 2 << 20              # of agent.log


def _mem():
    try:
        with open("/proc/meminfo") as f:
            m = dict((l.split(":")[0], int(l.split()[1]) // 1024) for l in f if ":" in l)
        return "memory %d MB free, swap %d MB used" % (m.get("MemAvailable", 0), m.get("SwapTotal", 0) - m.get("SwapFree", 0))
    except (OSError, ValueError, IndexError):
        return "memory unknown"


class Alive(object):
    def __init__(self, parts=()):
        """parts: functions that each give some words about how he is."""
        self.parts, self._stop = parts, threading.Event()
        self.before = self.last()           # the last line of the time before this start

    @staticmethod
    def last():
        try:
            with open(PATH, "rb") as f:
                f.seek(max(0, os.path.getsize(PATH) - 4096))
                lines = [l for l in f.read().decode("utf-8", "replace").split("\n") if l.strip()]
            return lines[-1] if lines else ""
        except (OSError, IOError):
            return ""

    def line(self):
        out = []
        for p in self.parts:
            try:
                out.append(str(p()))
            except Exception as e:
                out.append("? %s" % str(e)[:60])
        try:
            out.append("load %.1f" % os.getloadavg()[0])
        except OSError:
            pass
        return time.strftime("%Y-%m-%d %H:%M:%S  ") + "; ".join(w.replace("\n", " ") for w in out + [_mem()] if w)

    def note(self, text=None):
        try:
            if os.path.exists(PATH) and os.path.getsize(PATH) > MOST:
                with open(PATH, "rb") as f:
                    f.seek(-MOST // 2, 2)
                    rest = f.read().split(b"\n", 1)[-1]
                with open(PATH + ".tmp", "wb") as f:
                    f.write(rest)
                os.replace(PATH + ".tmp", PATH)
            with open(PATH, "a", encoding="utf-8") as f:
                f.write((text or self.line()) + "\n")
                f.flush()
                os.fsync(f.fileno())        # the next thing may be that the power goes
        except (OSError, IOError) as e:
            print("[alive] %s" % e)

    def start(self):
        self.note(time.strftime("%Y-%m-%d %H:%M:%S  ") + "--- started")
        t = threading.Thread(target=self._run, name="alive")
        t.daemon = True
        t.start()
        return self

    def _run(self):
        while not self._stop.wait(EVERY_S):
            self.note()

    def stop(self):
        """Without this line before the next start, he was cut off."""
        if self._stop.is_set():
            return
        self._stop.set()
        self.note(time.strftime("%Y-%m-%d %H:%M:%S  ") + "--- ended in good order")


def log():
    """A zip for whoever looks for what went wrong."""
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("alive.log", "agent.log", "agent.log.old", "performance.log"):        # .old: the time before this start
            path = os.path.join(ROOT, name)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    f.seek(max(0, os.path.getsize(path) - TAIL))
                    z.writestr(name, f.read())
    return out.getvalue()


ALIVE = None


def start(parts=()):
    global ALIVE
    ALIVE = Alive(parts).start()
    return ALIVE


def stop():
    if ALIVE is not None:
        ALIVE.stop()


def state():
    b = ALIVE.before if ALIVE else ""
    return {"before": b, "cut": bool(b) and "--- ended" not in b}
