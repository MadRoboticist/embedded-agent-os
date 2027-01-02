"""How busy he is and how much memory he takes, noted once a minute on the SSD, so that what makes him slow or grows can be found later.

One line of JSON a minute in performance.log, which "Download his log" on the page gives, too. The words in it:
  mem       MB: "agent" is this program (without what it shares with others), "free" of the TX1, "swap" that is used
  cpu       percent of one core, by thread of this program. "other" are the threads of OpenCV and the like, and page requests that are over
  programs  the others that belong to him, each [percent of one core, MB]
  late      for what has to come regularly: [how often it came, longest gap in ms, how many gaps were longer than they may be]
  took      the longest that each part of one such round took, in ms. "wheels": [reading from the Mega, waiting for others, working it out, sending],
            "step" of awareness.py: [waiting, counting his moves, all that is around him], "walls": [waiting for his moves, looking, drawing and saving]
  python    ms that a thread waited too long for its turn: [the usual, one in a hundred, longest]
  tx1       GPU load in percent, warmest part in degrees, MHz of the processor, cores that are on
Nothing here changes what he does. Python 3.6 compatible, only the standard library. Test: test_performance.py
"""
import collections
import glob
import json
import os
import threading
import time

ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights")
PATH = os.path.join(ROOT, "performance.log")
EVERY_S = 60.0
LOOK_S = 0.1                # between two looks at how long a thread waits for its turn
GPU_SAMPLE_S = 0.25         # how often GPU load is sampled so short TensorRT bursts are caught
GPU_PATHS = ["/sys/devices/gpu.0/load", "/sys/devices/57000000.gpu/load"]
MOST = 4 << 20              # bytes, about a week; then the older half goes
PROGRAMS = ("llama-server", "tx1-detect", "tx1-lora-train", "tx1-img-embed", "hear", "piper", "cloudflared", "ffmpeg", "arecord", "aplay")
TICK = os.sysconf("SC_CLK_TCK")

_NAMES = {}                 # number of a thread in the system -> its name here
_TOOK = {}                  # what -> [longest of each part]
_BEATS = {}                 # what -> [when last, how often, longest gap, too long, last gap, most_s]
_GPU_RECENT = collections.deque(maxlen=40)   # (monotonic_ts, percent)
_CPU_PREV = [None]          # (idle, total) from /proc/stat
_LOCK = threading.Lock()


def name_threads():
    """From now on each new thread is known by its name, also in "top -H". Call it before they start."""
    begin = threading.Thread._bootstrap_inner
    if getattr(begin, "named", False):
        return

    def named(self):
        tid = None
        try:
            tid = int(os.readlink("/proc/thread-self").rsplit("/", 1)[1])
            _NAMES[tid] = self.name
            if not self.name.startswith("Thread-"):
                with open("/proc/self/task/%d/comm" % tid, "w") as f:
                    f.write(self.name[:15])
        except (OSError, ValueError, IndexError):
            pass
        try:
            begin(self)
        finally:
            _NAMES.pop(tid, None)
    named.named = True
    threading.Thread._bootstrap_inner = named


def beat(what, most_s):
    """Called each time by what has to come regularly, at least every most_s."""
    now = time.monotonic()
    with _LOCK:
        b = _BEATS.setdefault(what, [None, 0, 0.0, 0, 0.0, most_s])
        b[5] = most_s
        if b[0] is not None:
            gap = now - b[0]
            b[1] += 1
            b[2] = max(b[2], gap)
            b[3] += gap > most_s
            b[4] = gap
        b[0] = now


def late_gap_s(what):
    """Most recent observed beat gap (seconds) for `what`, or 0.0 if none."""
    with _LOCK:
        b = _BEATS.get(what)
        if not b:
            return 0.0
        return float(b[4])


def took(what, parts):
    """Seconds that each part of a round took."""
    with _LOCK:
        _TOOK[what] = [max(p) for p in zip(parts, _TOOK.get(what) or parts)]


def _longest():
    with _LOCK:
        out = dict((k, [int(s * 1000) for s in v]) for k, v in _TOOK.items())
        _TOOK.clear()
    return out


def pause(what):
    """It stops for a reason: the time until it goes on is no gap."""
    with _LOCK:
        if what in _BEATS:
            _BEATS[what][0] = None


def _late():
    with _LOCK:
        out = dict((k, [b[1], int(b[2] * 1000), b[3]]) for k, b in _BEATS.items() if b[1])
        for b in _BEATS.values():
            b[1:4] = [0, 0.0, 0]
    return out


def _text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _ticks(path):
    """Time on the processor, of a thread or a program."""
    try:
        s = _text(path).rsplit(")", 1)[1].split()
        return int(s[11]) + int(s[12])
    except (IndexError, ValueError):
        return None


def _own_mb(pid):
    kb = dict((l.split(":")[0], l.split()[1]) for l in _text("/proc/%s/status" % pid).splitlines() if l.startswith(("RssAnon", "RssShmem", "VmSwap")))
    return sum(int(v) for v in kb.values()) >> 10


def _threads():
    out = {}
    for tid in os.listdir("/proc/self/task"):
        t = _ticks("/proc/self/task/%s/stat" % tid)
        name = "main" if int(tid) == os.getpid() else _NAMES.get(int(tid))
        if t is not None and name and not name.startswith("Thread-"):
            out[int(tid)] = name, t
    return out


def _programs():
    out = {}
    for pid in os.listdir("/proc"):
        if pid.isdigit() and int(pid) != os.getpid():
            words = [w for w in _text("/proc/%s/cmdline" % pid).split("\0") if w]
            name = os.path.basename(words[0]) if words else ""
            if name.startswith("python") and any(w.startswith("import relief") for w in words):
                name = "relief"
            elif name.startswith("python") and any(w.startswith("import apart") for w in words):
                name = "follows his moves"
            elif name.startswith("python") and any(w.endswith("virtual.py") for w in words):
                name = "simulator"
            elif name not in PROGRAMS:
                continue
            t = _ticks("/proc/%s/stat" % pid)
            if t is not None:
                out[int(pid)] = name, t
    return out


def _number(paths, by=1.0):
    got = []
    for p in paths:
        try:
            got.append(float(_text(p)) / by)
        except ValueError:
            pass
    return max(got) if got else None


def sample_gpu(paths=None):
    """Read instantaneous TX1 GPU load in percent (0..100), or None if not available."""
    return _number(GPU_PATHS if paths is None else paths, 10.0)


def record_gpu_sample(val=None, now=None):
    """Record a GPU load sample into the rolling window for the scheduler and logger."""
    g = sample_gpu() if val is None else val
    if g is None:
        return None
    ts = time.monotonic() if now is None else float(now)
    with _LOCK:
        _GPU_RECENT.append((ts, float(g)))
    return float(g)


def gpu_load(window_s=5.0, now=None):
    """Recent average GPU load in percent (0..100) over window_s, or instant sample if no history."""
    ts = time.monotonic() if now is None else float(now)
    with _LOCK:
        vals = [v for t, v in _GPU_RECENT if ts - t <= window_s]
    if vals:
        return sum(vals) / float(len(vals))
    g = sample_gpu()
    return 0.0 if g is None else float(g)


def gpu_peak(window_s=5.0, now=None):
    """Recent peak GPU load in percent (0..100) over window_s."""
    ts = time.monotonic() if now is None else float(now)
    with _LOCK:
        vals = [v for t, v in _GPU_RECENT if ts - t <= window_s]
    if vals:
        return max(vals)
    g = sample_gpu()
    return 0.0 if g is None else float(g)


def cpu_load():
    """System-wide CPU load fraction (0.0..1.0) from /proc/stat deltas."""
    first = _text("/proc/stat").splitlines()
    if not first or not first[0].startswith("cpu "):
        return 0.0
    parts = [int(x) for x in first[0].split()[1:] if x.isdigit()]
    if len(parts) < 4:
        return 0.0
    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
    total = sum(parts)
    with _LOCK:
        prev = _CPU_PREV[0]
        _CPU_PREV[0] = (idle, total)
    if prev is None or total <= prev[1]:
        return 0.0
    dt = float(total - prev[1])
    di = float(idle - prev[0])
    return max(0.0, min(1.0, (dt - di) / dt))


def mem_info_mb():
    """Return dict with free (MemAvailable MB), total (MemTotal MB), and used_frac (0..1)."""
    m = dict((l.split(":")[0], int(l.split()[1]) >> 10) for l in _text("/proc/meminfo").splitlines() if ":" in l)
    total = float(m.get("MemTotal", 0))
    free = float(m.get("MemAvailable", m.get("MemFree", 0)))
    used_frac = max(0.0, min(1.0, (total - free) / total)) if total > 0 else 0.0
    return {"free": free, "total": total, "used_frac": used_frac}


def _tx1(gpu_samples=None):
    if gpu_samples:
        gpu_avg = sum(gpu_samples) / float(len(gpu_samples))
        gpu_max = max(gpu_samples)
    else:
        gpu_avg = sample_gpu()
        gpu_max = gpu_avg
    out = {"gpu": gpu_avg,
           "gpu_peak": gpu_max,
           "warmest": _number([p for p in glob.glob("/sys/class/thermal/thermal_zone*/temp") if "PMIC" not in _text(os.path.join(os.path.dirname(p), "type"))], 1000.0),
           "mhz": _number(glob.glob("/sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_cur_freq"), 1000.0),
           "cores": len(os.sched_getaffinity(0))}
    return dict((k, int(round(v))) for k, v in out.items() if v is not None)


class Performance(object):
    def __init__(self, more=()):
        """more: functions that each give a dict to add to the line."""
        self.more, self._stop, self._waits, self._gpu_samples = list(more), threading.Event(), [], []
        self._was = self._count()

    @staticmethod
    def _count():
        return time.monotonic(), _ticks("/proc/self/stat") or 0, _threads(), _programs()

    def line(self):
        (t0, all0, threads0, programs0), new = self._was, self._count()
        self._was, (t1, all1, threads1, programs1) = new, new
        k = 100.0 / TICK / max(t1 - t0, 0.001)
        cpu, known = {}, 0
        for tid, (name, t) in threads1.items():
            did = t - (threads0[tid][1] if tid in threads0 and threads0[tid][0] == name else 0)
            cpu[name], known = cpu.get(name, 0) + did, known + did
        cpu["other"] = max(0, all1 - all0 - known)
        programs = {}
        for pid, (name, t) in programs1.items():
            did = t - (programs0[pid][1] if pid in programs0 and programs0[pid][0] == name else t)
            was = programs.get(name, [0, 0])
            programs[name] = [was[0] + int(round(did * k)), was[1] + _own_mb(pid)]
        m = dict((l.split(":")[0], int(l.split()[1]) >> 10) for l in _text("/proc/meminfo").splitlines() if ":" in l)
        waits, self._waits = sorted(self._waits), []
        gpu_samples, self._gpu_samples = self._gpu_samples, []
        out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "s": int(round(t1 - t0)),
               "mem": {"agent": _own_mb("self"), "free": m.get("MemAvailable", 0), "swap": m.get("SwapTotal", 0) - m.get("SwapFree", 0)},
               "cpu": dict((n, int(round(t * k))) for n, t in sorted(cpu.items(), key=lambda c: -c[1]) if t * k >= 0.5), "programs": programs, "late": _late(), "took": _longest(),
               "python": [round(waits[int(p * (len(waits) - 1))], 1) for p in (0.5, 0.99, 1.0)] if waits else [], "tx1": _tx1(gpu_samples)}
        for get in self.more:
            try:
                out.update(get())
            except Exception as e:
                out["trouble"] = str(e)[:80]
        return out

    def note(self):
        text = json.dumps(self.line()) + "\n"
        try:
            if os.path.exists(PATH) and os.path.getsize(PATH) > MOST:
                with open(PATH, "rb") as f:
                    f.seek(-MOST // 2, 2)
                    rest = f.read().split(b"\n", 1)[-1]
                with open(PATH + ".tmp", "wb") as f:
                    f.write(rest)
                os.replace(PATH + ".tmp", PATH)
            with open(PATH, "a") as f:
                f.write(text)
        except OSError as e:
            print("[performance] %s" % e)

    def _run(self):
        now = time.monotonic()
        due = now + EVERY_S
        gpu_due = now
        while True:
            t = time.monotonic()
            if self._stop.wait(LOOK_S):
                return
            now = time.monotonic()
            self._waits.append(max(0.0, now - t - LOOK_S) * 1000)
            if now >= gpu_due:
                gpu_due = now + GPU_SAMPLE_S
                g = record_gpu_sample(now=now)
                if g is not None:
                    self._gpu_samples.append(g)
            if now >= due:
                due = now + EVERY_S
                try:
                    self.note()
                except Exception as e:              # nobody needs this enough for it to disturb him
                    print("[performance] %r" % e)

    def start(self):
        t = threading.Thread(target=self._run, name="performance")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._stop.set()


LOG = None


def start(more=()):
    global LOG
    LOG = Performance(more).start()


def stop():
    if LOG is not None:
        LOG.stop()


def event(what, waited=""):
    """One extra line in performance.log, for a stall the minute line would hide."""
    text = json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "event": what, "waited": waited}) + "\n"
    try:
        with open(PATH, "a") as f:
            f.write(text)
    except OSError as e:
        print("[performance] %s" % e)
