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
  scheduler_mode  "adaptive" or "fixed": which scheduling was in use. A change of the switch writes what there is so far under the mode before
  scheduler_control  what the scheduler gives each task, or the fixed defaults; and how late things were
Nothing here changes what he does. Python 3.6 compatible, only the standard library. Test: test_performance.py
"""
import collections
import math
import glob
import json
import os
import threading
import time

import scheduler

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
_LOG_LOCK = threading.RLock()
_VIEW_LOCK = threading.Lock()

RECENT_S = 5.0              # a small sample in memory, for the page; nothing of it is written to the SSD
WINDOW_S = 600.0
RECENT_MOST = 120           # about ten minutes
_TRACK = [False]
_R_LATE = {}
_R_TOOK = {}
OBSERVE = [None]            # gives sensor measurements and operating mode, also while the scheduler is off
FIXED_DETECT = [lambda: 2.0]

CPU_GROUPS = ("drive", "sensors", "planner", "detector", "language", "training", "recorder", "web", "other")
_GROUP_NAMES = {
    "drive": "robot-base base drive-to drive-look drive-map motion-priority brake-sound hand-push simulator",
    "sensors": "awareness awareness-lo awareness-look around camera second-camera third-camera depth depth-model eyes floor floor-look lenses lidar scans walls relief stitching comparing microphone speech stop-words voice voice-ahead voice-ear voice-maker faces people-track recognize naming relief ffmpeg arecord aplay piper hear follows-his-moves argus_thread nvarguscamerasr quick-build",
    "planner": "look-for-way deep-ride seek goals",
    "detector": "detect detector-errors detector-idle detector-keeper detector-start system1-percept system1-perception tx1-detect",
    "language": "llama-server",
    "training": "pc-skills pc-train skills idle-camera-lear idle-camera-learn tx1-lora-train tx1-img-embed",
    "recorder": "drive-recorder bag small-bag voice-log",
    "web": "robot-status robolink robolink-door robolink-missio viewport terminal map-sharing wifi wifi-change door-control door-gate door-job door-tunnel",
}
_GROUP = {}
for _g, _ns in _GROUP_NAMES.items():
    for _n in _ns.split():
        _GROUP[_n] = CPU_GROUPS.index(_g)


def cpu_group(name):
    g = _GROUP.get(name)
    if g is not None:
        return g
    n = name.lstrip("+").replace(" ", "-")
    g = _GROUP.get(n)
    if g is None:
        g = CPU_GROUPS.index("other")
        prefixes = (
            ("awareness", "sensors"), ("around", "sensors"), ("camera", "sensors"),
            ("detect", "detector"), ("drive-rec", "recorder"), ("drive", "drive"),
            ("robolink", "web"), ("speech", "sensors"), ("voice", "sensors"),
            ("idle-camera", "training"), ("lidar", "sensors"), ("depth", "sensors"),
        )
        for prefix, group in prefixes:
            if n.startswith(prefix):
                g = CPU_GROUPS.index(group)
                break
    if len(_GROUP) < 512:
        _GROUP[name] = g
    return g


def _cpu_counts():
    try:
        with open("/proc/stat") as f:
            parts = [int(x) for x in f.readline().split()[1:]]
        return parts[3] + (parts[4] if len(parts) > 4 else 0), sum(parts)
    except (OSError, ValueError, IndexError):
        return None


def _memory():
    free = fallback = total = None
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    free = int(line.split()[1]) >> 10
                elif line.startswith("MemTotal:"):
                    total = int(line.split()[1]) >> 10
                elif line.startswith("MemFree:"):
                    fallback = int(line.split()[1]) >> 10
                if free is not None and total is not None:
                    break
    except (OSError, ValueError, IndexError):
        pass
    return (free if free is not None else fallback), total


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
            if _TRACK[0]:
                old = _R_LATE.get(what)
                if old is None or gap > old:
                    _R_LATE[what] = gap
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
        if _TRACK[0] and what in ("step", "walls"):
            _R_TOOK[what] = [max(p) for p in zip(parts, _R_TOOK.get(what) or parts)]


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


def _stats(values):
    v = sorted(x for x in values if x is not None)
    n = len(v)
    if not n:
        return None
    median = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2.0
    p95 = v[max(0, int(math.ceil(0.95 * n)) - 1)]
    return [int(round(median, 1)) if float(round(median, 1)).is_integer() else round(median, 1),
            int(round(p95, 1)) if float(round(p95, 1)).is_integer() else round(p95, 1)]


METRICS = ("late", "step", "walls", "wheels", "cpu")
# Index of each metric in a recent sample
_INDEX = {"late": 4, "step": 5, "walls": 6, "wheels": 7, "cpu": 8}


def summarize(groups):
    out = {}
    for mode in ("fixed", "adaptive"):
        samples = list(groups.get(mode, ()))
        d = {"samples": len(samples)}
        for key in METRICS:
            i = _INDEX[key]
            d[key] = _stats([x[i] for x in samples])
        out[mode] = d
    return out


def _ms(seconds):
    return int(round(seconds * 1000))


class Performance(object):
    def __init__(self, more=()):
        """more: functions that each give a dict to add to the line."""
        self.more, self._stop, self._waits, self._gpu_samples = list(more), threading.Event(), [], []
        self._was = self._count()
        self._log_mode = self._recent_mode = scheduler.mode()
        self._log_mixed = False
        self._flushed = False
        self._origin = time.monotonic()
        self._session = os.urandom(4).hex()
        self._seq = 0
        self._recent = collections.deque(maxlen=RECENT_MOST * 2)
        self._groups = {"fixed": collections.deque(maxlen=RECENT_MOST), "adaptive": collections.deque(maxlen=RECENT_MOST)}
        self._summary = None
        self._r_at = self._origin
        self._r_cpu = _cpu_counts()
        self._r_tasks = self._task_counts()
        self._r_gpu = []
        self._last_cpu = None
        try:
            self._cores = max(1, len(os.sched_getaffinity(0)))
        except OSError:
            self._cores = 1

    @staticmethod
    def _task_counts():
        counts = {}
        for tid, (name, ticks) in _threads().items():
            counts[("t", tid, name)] = ticks
        for pid, (name, ticks) in _programs().items():
            counts[("p", pid, name)] = ticks
        return counts

    @staticmethod
    def _count():
        return time.monotonic(), _ticks("/proc/self/stat") or 0, _threads(), _programs()

    def line(self):
        with _LOG_LOCK:
            return self._line()

    def _line(self):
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
        mode = self._log_mode
        current = scheduler.mode()
        mixed = self._log_mixed or current != mode
        self._log_mode, self._log_mixed = current, False
        late, took_now = _late(), _longest()
        out = {"at": time.strftime("%Y-%m-%d %H:%M:%S"), "s": int(round(t1 - t0)), "scheduler_mode": mode,
               "mem": {"agent": _own_mb("self"), "free": m.get("MemAvailable", 0), "swap": m.get("SwapTotal", 0) - m.get("SwapFree", 0)},
               "cpu": dict((n, int(round(t * k))) for n, t in sorted(cpu.items(), key=lambda c: -c[1]) if t * k >= 0.5), "programs": programs, "late": late, "took": took_now,
               "python": [round(waits[int(p * (len(waits) - 1))], 1) for p in (0.5, 0.99, 1.0)] if waits else [], "tx1": _tx1(gpu_samples)}
        for get in self.more:
            try:
                out.update(get())
            except Exception as e:
                out["trouble"] = str(e)[:80]
        try:
            free, total = _memory()
            state, activity, weights, control = self._control(
                dict((k, v[1] / 1000.0) for k, v in late.items()),
                self._last_cpu, out["tx1"].get("gpu"), free, total)
            control.pop("_compact", None)
            out["scheduler_control"] = control
            cpu_groups = [0] * len(CPU_GROUPS)
            for name, value in out["cpu"].items():
                cpu_groups[cpu_group(name)] += value
            for name, value in out["programs"].items():
                cpu_groups[cpu_group(name)] += value[0]
            out["cpu_tasks"] = dict(zip(CPU_GROUPS, cpu_groups))
        except Exception as e:
            out["scheduler_control"] = {"policy": "adaptive" if mode == "adaptive" else "fixed defaults", "error": str(e)[:80]}
        out["scheduler_mode"] = mode
        if mixed:
            out["scheduler_mixed"] = True
        return out

    def _control(self, gaps, cpu, gpu, free, total):
        observed, activity = {}, None
        if OBSERVE[0] is not None:
            try:
                observed, activity = OBSERVE[0]()
            except Exception:
                observed, activity = {}, None
        c = scheduler.control(FIXED_DETECT[0]())
        if activity is None:
            activity = c.get("activity") or "idle"
        state = {
            "look_age": observed.get("look_age"),
            "wheel_late": gaps.get("wheels"),
            "drive_steps_s": observed.get("drive_steps_s"),
            "voice_lag": gaps.get("microphone"),
            "cpu_load": None if cpu is None else cpu / 100.0,
            "gpu_load": None if gpu is None else gpu / 100.0,
            "ram_used": (1.0 - float(free) / total) if free is not None and total else None,
        }
        ref = scheduler.X_REF.get(activity, scheduler.X_REF["idle"])
        measured, errors = [], []
        for i, key in enumerate(scheduler.STATE_KEYS):
            v = state.get(key)
            if v is None:
                measured.append(None)
                errors.append(None)
                continue
            v = float(v)
            # In the log: lateness in ms, driving in steps per second, loads in percent.
            measured.append(int(round(v * 1000)) if key in ("look_age", "wheel_late", "voice_lag") else
                            round(v, 1) if key == "drive_steps_s" else int(round(v * 100)))
            e = (ref[key] - v) if key == "drive_steps_s" else (v - ref[key])
            if key == "drive_steps_s" and activity != "driving":
                e = 0.0
            errors.append(round(max(0.0, min(4.0, e / scheduler.X_SCALE[i])), 2))
        control = {
            "policy": c["policy"],
            "activity": activity,
            "outputs": c["outputs"],
            "weights": dict(zip(scheduler.STATE_KEYS, c["weights"])) if c["weights"] is not None else None,
            "measured": dict(zip(scheduler.STATE_KEYS, measured)),
            "over_target": dict(zip(scheduler.STATE_KEYS, errors)),
        }
        if c.get("fallback"):
            control["fallback"] = True
        return state, activity, c["weights"], dict(control, _compact={
            "outputs": [c["outputs"].get(k) for k in scheduler.KNOB_KEYS],
            "weights": c["weights"],
            "measured": measured,
            "errors": errors,
        })

    def recent_sample(self):
        """Keep a compact sample in memory. Independent of the minute log."""
        with _LOG_LOCK:
            now = time.monotonic()
            began, self._r_at = self._r_at, now
            with _LOCK:
                gaps = dict(_R_LATE)
                took_now = dict(_R_TOOK)
                _R_LATE.clear()
                _R_TOOK.clear()
            cpu_now = _cpu_counts()
            cpu = None
            if cpu_now is not None and self._r_cpu is not None:
                dt = cpu_now[1] - self._r_cpu[1]
                if dt > 0:
                    cpu = round(max(0.0, min(100.0, 100.0 * (1.0 - float(cpu_now[0] - self._r_cpu[0]) / dt))), 1)
            self._r_cpu = cpu_now
            self._last_cpu = cpu
            free, total = _memory()
            tasks = self._task_counts()
            groups = [0.0] * len(CPU_GROUPS)
            scale = 100.0 / TICK / max(now - began, 0.001) / self._cores
            for key, ticks in tasks.items():
                before = self._r_tasks.get(key)
                if before is not None and ticks >= before:
                    groups[cpu_group(key[2])] += (ticks - before) * scale
            self._r_tasks = tasks
            gpu_samples, self._r_gpu = self._r_gpu, []
            gpu = round(sum(gpu_samples) / len(gpu_samples), 1) if gpu_samples else None
            gpu_peak = round(max(gpu_samples), 1) if gpu_samples else None
            _, _, weights, control = self._control(gaps, cpu, gpu, free, total)
            compact = control["_compact"]
            self._seq += 1
            mode = self._recent_mode
            self._recent_mode = scheduler.mode()
            row = [
                self._seq,
                round(began - self._origin, 2),
                round(now - self._origin, 2),
                1 if mode == "adaptive" else 0,
                _ms(max(gaps.values())) if gaps else None,
                _ms(sum(took_now["step"])) if "step" in took_now else None,
                _ms(sum(took_now["walls"])) if "walls" in took_now else None,
                _ms(gaps["wheels"]) if "wheels" in gaps else None,
                cpu,
                free,
                [round(v, 1) for v in groups],
                gpu,
                gpu_peak,
                compact["outputs"],
                compact["measured"],
                compact["errors"],
                compact["weights"],
            ]
            with _VIEW_LOCK:
                self._recent.append(row)
                while self._recent and self._recent[0][2] < row[2] - WINDOW_S:
                    self._recent.popleft()
                self._groups[mode].append(row)
                self._summary = None
            return row

    def view(self, after=None, session=None):
        with _VIEW_LOCK:
            reset = session != self._session or after is None or after > self._seq
            now = time.monotonic() - self._origin
            rows = [r for r in self._recent if r[2] >= now - WINDOW_S and (reset or r[0] > after)]
            out = {"ok": True, "session": self._session, "now": round(now, 2), "every": RECENT_S,
                   "window": WINDOW_S, "reset": reset, "seq": self._seq, "samples": rows}
            if self._summary is None:
                self._summary = summarize(self._groups)
            if reset or rows:
                out["summary"] = self._summary
        out["setting"] = scheduler.setting()
        return out

    def _split(self):
        """End what was gathered so far, under the mode it was gathered in."""
        with _LOG_LOCK:
            try:
                self.recent_sample()
                self.note()
                self._flushed = True
            finally:
                self._log_mode = self._recent_mode = scheduler.mode()
                self._log_mixed = False

    def note(self):
        with _LOG_LOCK:
            self._note()

    def _note(self):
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
        recent_due = now + RECENT_S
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
                    self._r_gpu.append(g)
            try:
                with _LOG_LOCK:
                    if scheduler.mode() != self._recent_mode:
                        # An error made the scheduler fall back, or it recovered.
                        self._split()
                    elif now >= recent_due:
                        recent_due = now + RECENT_S
                        self.recent_sample()
            except Exception as e:
                print("[performance] %r" % e)
            if self._flushed:
                self._flushed = False
                due = now + EVERY_S
            if now >= due:
                due = now + EVERY_S
                try:
                    self.note()
                except Exception as e:              # nobody needs this enough for it to disturb him
                    print("[performance] %r" % e)

    def start(self):
        _TRACK[0] = True
        self._log_mode = self._recent_mode = scheduler.mode()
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
    scheduler.SWITCH[0] = change


def change(apply):
    """Write and keep what was gathered before the switch under the old mode, then switch."""
    with _LOG_LOCK:
        log = LOG
        if log is not None:
            try:
                log.recent_sample()
                log.note()
                log._flushed = True
            except Exception as e:
                print("[performance] %r" % e)
        try:
            apply()
        finally:
            if log is not None:
                log._log_mode = log._recent_mode = scheduler.mode()
                log._log_mixed = False


def stop():
    if LOG is not None:
        LOG.stop()


def view(after=None, session=None):
    log = LOG
    if log is None:
        return {"ok": True, "session": "", "now": 0, "every": RECENT_S, "window": WINDOW_S,
                "reset": True, "seq": 0, "samples": [], "summary": summarize({}), "setting": scheduler.setting()}
    return log.view(after, session)


def event(what, waited=""):
    """One extra line in performance.log, for a stall the minute line would hide."""
    text = json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S"), "scheduler_mode": scheduler.mode(),
                       "event": what, "waited": waited}) + "\n"
    try:
        with open(PATH, "a") as f:
            f.write(text)
    except OSError as e:
        print("[performance] %s" % e)
