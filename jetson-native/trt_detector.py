#!/usr/bin/env python3
"""On-demand TensorRT YOLOv5n detector wrapper for the Jetson TX1.

Spins up the short-lived `tx1-detect` binary only when something asks where
objects are, parses its JSON, and lets it exit (freeing all GPU/RAM).
If the binary or the engine is missing, every call reports unavailable and
the agent keeps working with SmolVLM-500M alone.

Python 3.6 compatible.
"""
import json
import os
import re
import subprocess
import tempfile
import threading
import time

import motion_priority
import rest

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_NAME = "yolov5n"
SETUP_HINT = "run: bash jetson-native/setup_detector.sh"

COCO_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat",
    "traffic light", "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat",
    "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe", "backpack",
    "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball",
    "kite", "baseball bat", "baseball glove", "skateboard", "surfboard", "tennis racket",
    "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
    "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
]

# Query phrase -> COCO label(s). Longer phrases are checked first.
SYNONYMS = {
    "coffee mug": ["cup"],
    "mug": ["cup"],
    "coffee cup": ["cup"],
    "teacup": ["cup"],
    "phone": ["cell phone"],
    "smartphone": ["cell phone"],
    "iphone": ["cell phone"],
    "cellphone": ["cell phone"],
    "mobile": ["cell phone"],
    "mobile phone": ["cell phone"],
    "monitor": ["tv"],
    "screen": ["tv"],
    "display": ["tv"],
    "television": ["tv"],
    "computer": ["laptop"],
    "macbook": ["laptop"],
    "pc": ["laptop"],
    "notebook computer": ["laptop"],
    "couch": ["couch", "sofa"],
    "sofa": ["couch"],
    "water bottle": ["bottle"],
    "glasses": ["wine glass"],
    "wineglass": ["wine glass"],
    "human": ["person"],
    "man": ["person"],
    "woman": ["person"],
    "people": ["person"],
    "person": ["person"],
    "someone": ["person"],
    "puppy": ["dog"],
    "kitty": ["cat"],
    "kitten": ["cat"],
    "desk": ["dining table"],
    "table": ["dining table"],
    "seat": ["chair"],
    "stool": ["chair"],
    "bag": ["backpack", "handbag"],
    "purse": ["handbag"],
    "plant": ["potted plant"],
    "flower pot": ["potted plant"],
    "bike": ["bicycle"],
    "motorbike": ["motorcycle"],
    "motor bike": ["motorcycle"],
    "motor cycle": ["motorcycle"],
    "plane": ["airplane"],
    "aeroplane": ["airplane"],
    "remote control": ["remote"],
    "controller": ["remote"],
    "teddy": ["teddy bear"],
    "stuffed animal": ["teddy bear"],
    "ball": ["sports ball"],
    "fridge": ["refrigerator"],
    "doughnut": ["donut"],
    "hair dryer": ["hair drier"],
    "traffic signal": ["traffic light"],
    "hydrant": ["fire hydrant"],
    "telly": ["tv"],
}

_LOCK = threading.Lock()


def detector_dir():
    return os.path.expanduser(os.environ.get("AGENT_DETECTOR_DIR", "~/ssd-weights/detector"))


def find_binary():
    cands = []
    env = os.environ.get("AGENT_TRT_BIN")
    if env:
        cands.append(os.path.expanduser(env))
    cands.append("/usr/local/bin/tx1-detect")
    cands.append(os.path.join(HERE, "detector", "tx1-detect"))
    cands = [c for c in cands if c and os.path.isfile(c) and os.access(c, os.X_OK)]
    if env and cands and cands[0] == os.path.expanduser(env):
        return cands[0]
    return next((c for c in cands if _binary_supports_daemon(c)), cands[0] if cands else None)     # rebuild() may not replace an old one in /usr/local/bin


def find_engine():
    cands = []
    env = os.environ.get("AGENT_TRT_ENGINE")
    if env:
        cands.append(os.path.expanduser(env))
    cands.append(os.path.join(detector_dir(), "yolov5n.engine"))
    for c in cands:
        try:
            if c and os.path.isfile(c) and os.path.getsize(c) > 0:
                return c
        except OSError:
            pass
    return None


def status():
    binary = find_binary()
    engine = find_engine()
    return {
        "available": bool(binary and engine),
        "binary": binary,
        "engine": engine,
        "model": MODEL_NAME,
    }


def available():
    return bool(find_binary() and find_engine())


def _fail(msg, **extra):
    out = {"ok": False, "error": msg, "detections": []}
    out.update(extra)
    return out


def _clean_detection(d):
    if not isinstance(d, dict):
        return None
    box = d.get("box")
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        return None
    try:
        vals = [float(v) for v in box]
        conf = float(d.get("conf", d.get("confidence", 0.0)))
    except (TypeError, ValueError):
        return None
    x, y, w, h = vals
    x = max(0.0, min(100.0, x))
    y = max(0.0, min(100.0, y))
    w = max(0.0, min(100.0 - x, w))
    h = max(0.0, min(100.0 - y, h))
    label = str(d.get("label") or "object").strip().lower()
    try:
        cid = int(d.get("class_id", -1))
    except (TypeError, ValueError):
        cid = -1
    out = {"label": label, "class_id": cid, "conf": round(conf, 3),
           "box": [round(x, 1), round(y, 1), round(w, 1), round(h, 1)]}
    if d.get("custom_class"):
        out["custom_class"] = True
        try:
            out["custom_score"] = round(float(d.get("custom_score")), 4)
        except (TypeError, ValueError):
            pass
        if d.get("coco_label"):
            out["coco_label"] = str(d.get("coco_label")).strip().lower()
    return out


# ------------------------------------------------------------------ persistent daemon

_DAEMON_PROC = [None]
_DAEMON_BINARY = [""]
_DAEMON_ENGINE = [""]
_DAEMON_SUPPORTED = [True]   # Flipped to False if binary rejects --daemon
_DAEMON_HELP_CACHE = {}      # (binary path, time, size) -> bool
IDLE_S = 0.0                 # 0 = stay warm while idle (no cold-start kill); set > 0 to exit after idle seconds
MAX_RATE_HZ = 10.0
_LAST_USE = [0.0]
_DAEMON_PAUSED = [False]
_DAEMON_FRAMES = [0]
_DAEMON_LAST_MS = [None]
_RATE_HZ = [None]            # None = unconstrained, 0.0 = warm-paused (throttled), >0 = max Hz
_LAST_DETECT_TS = [0.0]


def daemon_enabled():
    val = str(os.environ.get("AGENT_TRT_DAEMON", "1")).strip().lower()
    return val not in ("0", "false", "no", "off")


def _stop_daemon_locked():
    proc = _DAEMON_PROC[0]
    _DAEMON_PROC[0] = None
    if proc is None:
        return
    try:
        if proc.poll() is None:
            try:
                if proc.stdin:
                    proc.stdin.write(b"QUIT\n")
                    proc.stdin.flush()
            except Exception:
                pass
            try:
                proc.wait(timeout=1.5)
            except Exception:
                try:
                    proc.terminate()
                    proc.wait(timeout=1.0)
                except Exception:
                    try:
                        proc.kill()
                    except Exception:
                        pass
    except Exception:
        pass
    for stream in (getattr(proc, "stdin", None), getattr(proc, "stdout", None)):
        if stream is not None:
            try:
                stream.close()
            except Exception:
                pass


def _read_line_timeout(proc, timeout):
    """Read one line from proc.stdout with a bounded timeout (Python 3.6 safe)."""
    import select
    fd = proc.stdout.fileno()
    deadline = time.time() + float(timeout)
    buf = b""
    while True:
        rem = deadline - time.time()
        if rem <= 0:
            return None, True
        r, _, _ = select.select([fd], [], [], min(0.25, rem))
        if not r:
            if proc.poll() is not None:
                return (buf if buf else None), False
            continue
        # All that is there at once: byte by byte each one had to wait for its turn among his other threads
        got = os.read(fd, 65536)
        if not got:
            return (buf if buf else None), False
        buf += got
        if b"\n" in got:
            return buf[:buf.index(b"\n") + 1], False       # it only speaks when it is asked, so nothing comes after that


def _empty_stderr(proc):
    """Reads what the detector complains about, or it would stand still once the pipe is full. The end of it stays in proc.said."""
    proc.said = b""

    def read():
        try:
            for got in iter(lambda: os.read(proc.stderr.fileno(), 4096), b""):
                proc.said = (proc.said + got)[-4096:]
        except (OSError, ValueError):
            pass
        proc.stderr.close()
    proc.reader = threading.Thread(target=read, name="detector-errors")
    proc.reader.daemon = True
    proc.reader.start()


def _binary_supports_daemon(binary):
    """Whether this build can stay running. Looked up in the file: its --help never said so, which made every build look too old,
    and to run it at all loads CUDA first."""
    try:
        st = os.stat(binary)
        key = binary, st.st_mtime, st.st_size
        if key not in _DAEMON_HELP_CACHE:
            with open(binary, "rb") as f:
                _DAEMON_HELP_CACHE[key] = b"--daemon" in f.read()
        return _DAEMON_HELP_CACHE[key]
    except (OSError, TypeError):
        return False


def _leave_when_idle(proc):
    """Watches the running detector: its memory, and whether free memory has been critically low long enough to let it go."""
    while proc.poll() is None:
        time.sleep(2.0)
        if _DAEMON_PROC[0] is not proc:
            return
        try:
            sample_memory(proc)
            check_low_ram(proc)
        except Exception as e:
            print("[detector] watch: %r" % e)


def _low_priority_prefix():
    """nice 19, and the idle I/O class (best effort, lowest, where idle isn't allowed): loading it reads CUDA and the engine from the disk."""
    pre = []
    nice = _which("nice")
    if nice:
        pre += [nice, "-n", "19"]
    return pre                      # the I/O priority is set on the process right after it starts, see lower_priority()


def _which(name):
    for d in ("/usr/bin", "/bin", "/usr/local/bin"):
        p = os.path.join(d, name)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def lower_priority(pid):
    """For a detector that is already running: nice 19 and idle I/O, as far as the system lets him."""
    try:
        os.setpriority(os.PRIO_PROCESS, int(pid), 19)
    except (OSError, AttributeError, ValueError):
        pass
    ionice = _which("ionice")
    if ionice:
        for cls in ("3", "2"):
            try:
                args = [ionice, "-c", cls] + (["-n", "7"] if cls == "2" else []) + ["-p", str(int(pid))]
                if subprocess.call(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=3) == 0:
                    break
            except Exception:
                pass


_STARTING = [False]             # a background start is under way
_START_FAILED_AT = [0.0]
START_RETRY_S = 60.0            # after a start that failed, before he tries again


def _ensure_daemon_locked(binary, engine, conf=0.25, iou=0.45, max_det=20, start_timeout=15.0):
    """Only the background start calls this. It waits for the detector to be ready, holding the lock meanwhile."""
    if not daemon_enabled() or not _DAEMON_SUPPORTED[0]:
        return None
    if not _binary_supports_daemon(binary):
        return None
    proc = _DAEMON_PROC[0]
    if proc is not None and proc.poll() is None and _DAEMON_BINARY[0] == binary and _DAEMON_ENGINE[0] == engine:
        return proc
    if person_driving():
        return None                     # loading it takes about 10 s and most of the free memory, while he is driven
    _stop_daemon_locked()
    cmd = _low_priority_prefix() + [binary, "--engine", engine, "--daemon",
           "--conf", "%.3f" % float(conf), "--iou", "%.3f" % float(iou),
           "--max-det", str(int(max_det))]
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError:
        return None
    lower_priority(proc.pid)
    _empty_stderr(proc)
    began = time.monotonic()
    line, timed_out = _read_line_timeout(proc, start_timeout)
    print("[detector] %s after %.1f s" % ("not ready, given up" if timed_out or not line else "ready", time.monotonic() - began))
    if timed_out or not line:
        err_tail = ""
        try:
            if not timed_out:
                proc.reader.join(1.0)
                err_tail = proc.said.decode("utf-8", "replace")
        except Exception:
            pass
        _DAEMON_PROC[0] = proc
        _stop_daemon_locked()
        low = (err_tail + " " + (line or b"").decode("utf-8", "replace")).lower()
        if "unknown argument" in low or "--daemon" in low or "missing value" in low:
            _DAEMON_SUPPORTED[0] = False
        return None
    text = line.decode("utf-8", "replace").strip()
    try:
        ready = json.loads(text)
    except ValueError:
        ready = None
    if isinstance(ready, dict) and ready.get("ready"):
        _DAEMON_PROC[0] = proc
        _DAEMON_BINARY[0] = binary
        _DAEMON_ENGINE[0] = engine
        _LAST_USE[0] = time.monotonic()
        _READY_AT[0] = time.monotonic()
        _START_FAILED_AT[0] = 0.0
        lower_priority(proc.pid)
        t = threading.Thread(target=_leave_when_idle, args=(proc,), name="detector-idle")
        t.daemon = True
        t.start()
        return proc
    low = text.lower()
    if "unknown argument" in low or "--daemon" in low or "missing value" in low:
        _DAEMON_SUPPORTED[0] = False
    _DAEMON_PROC[0] = proc
    _stop_daemon_locked()
    return None


def start_daemon(timeout=None):
    """Start the persistent tx1-detect daemon and wait for it. Only the background start and tests call this: it waits."""
    binary = find_binary()
    engine = find_engine()
    if not binary or not engine or not ram_ok_for_trt() or person_driving():
        return False
    with _LOCK:
        return _ensure_daemon_locked(binary, engine, start_timeout=timeout or START_S) is not None


def may_start(now=None):
    """Whether the background may start the detector now: installed, not running or starting, not while a person drives,
    enough free memory, and not right after a start that failed."""
    if running() or _STARTING[0] or not available() or not daemon_enabled():
        return False
    if person_driving() or rest.asleep():
        return False
    if not ram_ok_for_trt():
        return False
    now = time.monotonic() if now is None else now
    if _START_FAILED_AT[0] and now - _START_FAILED_AT[0] < START_RETRY_S:
        return False
    if _KILLED_LOW[0] and not ram_recovered():
        return False
    return True


def _background_start():
    try:
        _STARTING[0] = True
        began = time.monotonic()
        ok = start_daemon()
        if not ok and not person_driving():
            _START_FAILED_AT[0] = time.monotonic()
        if ok:
            _KILLED_LOW[0] = False
            print("[detector] started in the background at low priority, ready after %.1f s" % (time.monotonic() - began))
    except Exception as e:
        print("[detector] background start: %r" % e)
        _START_FAILED_AT[0] = time.monotonic()
    finally:
        _STARTING[0] = False


def begin():
    """Start it in the background, if it may run and doesn't yet. Nobody waits for it."""
    if not may_start():
        return False
    _STARTING[0] = True
    t = threading.Thread(target=_background_start, name="detector-start")
    t.daemon = True
    t.start()
    return True


_KEEPER = [None]
KEEP_EVERY_S = 3.0


def _keep():
    while True:
        try:
            if not running():
                begin()
        except Exception as e:
            print("[detector] keeper: %r" % e)
        time.sleep(KEEP_EVERY_S)


def keep_resident():
    """Once, at start: a thread that starts the detector in the background when it may, and starts it again later if it was let go."""
    if _KEEPER[0] is not None and _KEEPER[0].is_alive():
        return _KEEPER[0]
    t = threading.Thread(target=_keep, name="detector-keeper")
    t.daemon = True
    _KEEPER[0] = t
    t.start()
    return t


def stop_daemon():
    """Stop the persistent tx1-detect daemon and free all GPU/CUDA memory."""
    with _LOCK:
        _stop_daemon_locked()


def pause_daemon():
    """Pause the detector without stopping it: it gets no pictures, and keeps its memory, so it never has to load again.
    Only critically low free memory lets it go, see check_low_ram(). Not while needed()."""
    if needed():
        return
    _DAEMON_PAUSED[0] = True
    _RATE_HZ[0] = 0.0
    if not _TRT_PAUSE_REASON[0]:
        _TRT_PAUSE_REASON[0] = "paused"


def soft_pause_daemon(reason="throttled"):
    """Warm-pause the daemon: throttle rate to 0 Hz without killing the process (avoids 10-14 s cold starts)."""
    with _LOCK:
        if needed():
            return
        _DAEMON_PAUSED[0] = True
        _RATE_HZ[0] = 0.0
        _TRT_PAUSE_REASON[0] = str(reason or "throttled")


def stop_for_low_ram(reason="low_memory"):
    """Asked when free memory is low (the scheduler, below 320 MB). It only lets the detector go when free memory is
    critically low (below AGENT_DETECTOR_KILL_FREE_MB, 250) and has been for AGENT_DETECTOR_KILL_S seconds (8), and nobody uses it."""
    return check_low_ram(reason=reason)


def set_rate(hz):
    """Set target maximum detection rate in Hz. None = unconstrained, 0 = warm-paused (no kill), >0 = max Hz."""
    if hz is None:
        _RATE_HZ[0] = None
        return None
    val = max(0.0, min(MAX_RATE_HZ, float(hz)))
    _RATE_HZ[0] = val
    if val <= 0.0 and not needed():
        _DAEMON_PAUSED[0] = True
        if not _TRT_PAUSE_REASON[0]:
            _TRT_PAUSE_REASON[0] = "throttled"
    elif val > 0.0 and _DAEMON_PAUSED[0] and _TRT_PAUSE_REASON[0] in ("throttled", "motion", "training_idle", ""):
        _DAEMON_PAUSED[0] = False
        _TRT_PAUSE_REASON[0] = ""
    return val


def get_rate():
    """Return current target rate in Hz (None if unconstrained, 0.0 if warm-paused)."""
    return _RATE_HZ[0]


def clear_scheduler_rate():
    """Back to fixed scheduling: forget the rate the adaptive scheduler chose. Never waits for the detector."""
    if _DAEMON_PAUSED[0] and _TRT_PAUSE_REASON[0] != "throttled":
        return
    _RATE_HZ[0] = None
    if _DAEMON_PAUSED[0]:
        _DAEMON_PAUSED[0] = False
        _TRT_PAUSE_REASON[0] = ""


_NEEDED_UNTIL = [0.0]
START_S = 40.0                  # the first start after a while: CUDA and the engine come from the disk


FIRST_S = 20.0                  # its first answer after a start, for which it still has to get memory on the GPU


def need(seconds):
    """He looks for something while he moves: for so long nobody may pause the detector. 0 ends it."""
    _NEEDED_UNTIL[0] = time.monotonic() + seconds if seconds else 0.0


def needed():
    return time.monotonic() < _NEEDED_UNTIL[0]


def running():
    proc = _DAEMON_PROC[0]
    return proc is not None and proc.poll() is None


def too_old():
    """Whether the installed detector can only start anew for each picture, which takes seconds."""
    return available() and not (daemon_enabled() and _DAEMON_SUPPORTED[0] and _binary_supports_daemon(find_binary()))


SETUP = os.path.join(HERE, "setup_detector.sh")
_BUILD = [None]


def rebuild():
    """Build the detector again by himself, once, in the background. Returns how that stands, in words."""
    log = os.path.join(detector_dir(), "build.log")
    if _BUILD[0] is None:
        try:
            os.makedirs(detector_dir(), exist_ok=True)
            with open(log, "wb") as f:
                _BUILD[0] = subprocess.Popen(["nice", "-n", "10", "bash", SETUP], stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT,
                                             start_new_session=True)       # away from any terminal: sudo then gives up at once and the new one stays in detector/
        except OSError as e:
            return "my object detector is an old build, and building it again didn't work: %s" % e
        print("[detector] an old build. Building it again, see %s" % log)
    if _BUILD[0].poll() is None:
        return "my object detector is an old build, so I'm building it again. Ask me again in about 5 minutes"
    reset_daemon_support()
    if not too_old():
        return ""
    try:
        with open(log, "rb") as f:
            last = f.read().decode("utf-8", "replace").strip().splitlines()[-1][:160]
    except (OSError, IndexError):
        last = "no reason given"
    return "my object detector is an old build, and building it again didn't work: %s" % last


NOT_READY = "The detector is still starting"


def not_ready(why=None):
    why = why or NOT_READY
    return {"ok": False, "ready": False, "why": why, "error": why, "detections": [], "available": True, "daemon": running()}


def ready():
    return running()


def look_moving(jpeg, timeout=5.0):
    """(detections, "") or (None, why not), for a robot that waits for the answer before he moves on.
    Never waits for the detector to start: if it isn't up yet, it says so at once."""
    if not running():
        begin()
        if not available():
            return None, "it isn't installed"
        free = mem_available_mb()
        if not ram_ok_for_trt(free) and not person_driving():
            return None, "The detector is still starting: it needs %d MB of free memory to start, and only %d are free" % (trt_min_free_mb(), free)
        return None, NOT_READY
    need(timeout + 10)
    resume_daemon()                     # paused for motion, but here motion needs it
    res = detect_jpeg(jpeg, timeout=timeout, force=True)
    need(10)
    if res.get("ready") is False:
        return None, str(res.get("why") or NOT_READY)
    if not res.get("ok"):
        print("[detector] %s" % res.get("error"))
    return (res["detections"], "") if res.get("ok") else (None, str(res.get("error") or "it gave no answer"))


def daemon_paused():
    return _DAEMON_PAUSED[0]


def resume_daemon():
    """Allow the daemon to serve detections again (instant if already warm)."""
    if not _DAEMON_PAUSED[0]:
        if _RATE_HZ[0] == 0.0:
            _RATE_HZ[0] = None
        return                          # _LOCK is held for many seconds while it starts, and an answer may be waiting here
    with _LOCK:
        _DAEMON_PAUSED[0] = False
        if _RATE_HZ[0] == 0.0:
            _RATE_HZ[0] = None


def reset_daemon_support():
    """Reset cached --daemon capability flag (used by tests or after rebuild)."""
    with _LOCK:
        _DAEMON_SUPPORTED[0] = True
        _DAEMON_HELP_CACHE.clear()


_DAEMON_STATUS = [None]
DRIVING = [lambda: False]          # robot_service: a person is driving him, or the driving controls are open


def person_driving():
    try:
        return bool(DRIVING[0]())
    except Exception:
        return False


def daemon_status():
    """Never waits for the detector lock: starting the detector holds it for many seconds."""
    if not _LOCK.acquire(False):
        got = _DAEMON_STATUS[0]
        if got is not None:
            return dict(got)
        return {"running": False, "supported": False, "enabled": daemon_enabled(), "paused": bool(_DAEMON_PAUSED[0]),
                "mode": "starting", "frames": int(_DAEMON_FRAMES[0]), "last_ms": _DAEMON_LAST_MS[0],
                "rate_hz": _RATE_HZ[0], "warm": False}
    try:
        return _daemon_status_locked()
    finally:
        _LOCK.release()


def _daemon_status_locked():
        proc = _DAEMON_PROC[0]
        running = bool(proc is not None and proc.poll() is None)
        avail = bool(find_binary() and find_engine())
        if not avail:
            mode = "unavailable"
        elif _DAEMON_PAUSED[0]:
            mode = "paused"
        elif running:
            mode = "daemon"
        elif daemon_enabled() and _DAEMON_SUPPORTED[0]:
            mode = "daemon_idle"
        else:
            mode = "oneshot"
        got = {
            "running": running,
            "supported": bool(_DAEMON_SUPPORTED[0]),
            "enabled": daemon_enabled(),
            "paused": bool(_DAEMON_PAUSED[0]),
            "mode": mode,
            "frames": int(_DAEMON_FRAMES[0]),
            "last_ms": _DAEMON_LAST_MS[0],
            "rate_hz": _RATE_HZ[0],
            "warm": bool(running and _DAEMON_PAUSED[0]),
        }
        got.update(resident_status())
        _DAEMON_STATUS[0] = got
        return got


def _detect_via_daemon_locked(proc, tmp_path, conf, iou, max_det, timeout):
    req = json.dumps({
        "image": tmp_path,
        "conf": round(float(conf), 4),
        "iou": round(float(iou), 4),
        "max_det": int(max_det),
    }) + "\n"
    try:
        proc.stdin.write(req.encode("utf-8"))
        proc.stdin.flush()
    except Exception:
        _stop_daemon_locked()
        return None
    line, timed_out = _read_line_timeout(proc, timeout)
    if timed_out or not line:
        _stop_daemon_locked()
        return None
    try:
        data = json.loads(line.decode("utf-8", "replace").strip())
    except ValueError:
        _stop_daemon_locked()
        return None
    if not isinstance(data, dict):
        _stop_daemon_locked()
        return None
    return data


def detect_jpeg(jpeg_bytes, conf=0.25, iou=0.45, max_det=20, timeout=15.0, apply_custom=True, start_timeout=None, force=False):
    """Run tx1-detect on a JPEG (persistent daemon when available, else one-shot). Respects rate throttling when not force/needed."""
    if not jpeg_bytes:
        return _fail("no camera frame")
    binary = find_binary()
    engine = find_engine()
    if not binary or not os.path.isfile(binary):
        return _fail("tx1-detect is not built yet (%s)" % SETUP_HINT, available=False)
    if not engine or not os.path.isfile(engine):
        return _fail("yolov5n.engine is not built yet (%s)" % SETUP_HINT, available=False)
    if not force and not needed():
        rate = _RATE_HZ[0]
        if _DAEMON_PAUSED[0] or (rate is not None and rate <= 0.0):
            return {"ok": False, "throttled": True, "paused": True,
                    "error": "detector throttled (%s)" % (trt_pause_reason() or "rate=0"),
                    "detections": [], "available": True, "daemon": running()}
        if rate is not None and rate > 0.0:
            if time.monotonic() - _LAST_DETECT_TS[0] < (1.0 / rate):
                return {"ok": False, "throttled": True, "error": "rate limited",
                        "detections": [], "available": True, "daemon": running()}
    # The detector lock is only taken for talking to the running detector, never while it starts.
    tmp_path = None
    proc = None
    t0 = time.time()
    try:
        fd, tmp_path = tempfile.mkstemp(prefix="tx1_detect_", suffix=".jpg")
        with os.fdopen(fd, "wb") as f:
            f.write(jpeg_bytes)
        data = None
        used_daemon = False
        if daemon_enabled() and _DAEMON_SUPPORTED[0] and _binary_supports_daemon(binary):
            dproc = _DAEMON_PROC[0]
            if dproc is None or dproc.poll() is not None:
                begin()             # in the background; this call doesn't wait for it
                return not_ready()
            if not _LOCK.acquire(False):
                return not_ready("The detector is busy with another picture")
            try:
                data = _detect_via_daemon_locked(dproc, tmp_path, conf, iou, max_det, float(timeout))
            finally:
                _LOCK.release()
            if data is None:
                return _fail("it gave no answer within %d seconds" % float(timeout))
            used_daemon = True
        if data is None:
            # an old build that can only start anew for each picture: never while somebody waits on him
            return not_ready("My object detector is an old build that has to start for each picture")
        elif not data.get("ok"):
            return _fail(str(data.get("error") or "tx1-detect daemon error"))
        dets = []
        for d in data.get("detections") or []:
            c = _clean_detection(d)
            if c is not None:
                dets.append(c)
        if apply_custom and dets:
            dets = _apply_custom_classes(jpeg_bytes, dets)
        dets.sort(key=lambda d: d["conf"], reverse=True)
        elapsed = data.get("elapsed_ms")
        try:
            elapsed = float(elapsed)
        except (TypeError, ValueError):
            elapsed = round((time.time() - t0) * 1000.0, 1)
        _DAEMON_FRAMES[0] += 1
        _DAEMON_LAST_MS[0] = round(elapsed, 1)
        _LAST_DETECT_TS[0] = time.monotonic()
        return {"ok": True, "detections": dets, "elapsed_ms": elapsed,
                "width": data.get("width"), "height": data.get("height"),
                "available": True, "daemon": used_daemon}
    finally:
        _LAST_USE[0] = time.monotonic()
        if tmp_path:
            try:
                os.remove(tmp_path)
            except OSError:
                pass


CUSTOM_COLOR = "#f59e0b"


def _apply_custom_classes(jpeg_bytes, dets):
    """Relabel detections that match a learned custom class (no-op if none)."""
    try:
        import custom_classes
        if not custom_classes.has_classes():
            return dets
        return custom_classes.relabel_detections(jpeg_bytes, dets)
    except Exception:
        return dets


def _custom_labels():
    try:
        import custom_classes
        return custom_classes.class_labels()
    except Exception:
        return []


def query_custom_labels(query_text):
    """Learned custom class labels named in the query (multi-word aware)."""
    words = _norm_words(query_text).split()
    if not words:
        return []
    found = []
    for lab in sorted(_custom_labels(), key=len, reverse=True):
        lw = _norm_words(lab).split()
        if lw and _phrase_in(" ".join(lw), words) and lab not in found:
            found.append(lab)
    return found


def _norm_words(text):
    t = (text or "").lower().replace("\u2019", "'")
    t = re.sub(r"[^a-z0-9' ]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _singular(word):
    w = word
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and (w.endswith("ches") or w.endswith("shes") or w.endswith("xes") or w.endswith("sses")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def _phrase_in(phrase, words):
    pw = phrase.split()
    n = len(pw)
    if n == 0 or n > len(words):
        return False
    for i in range(len(words) - n + 1):
        ok = True
        for j in range(n):
            a = words[i + j]
            b = pw[j]
            if a != b and _singular(a) != b and a != _singular(b) and _singular(a) != _singular(b):
                ok = False
                break
        if ok:
            return True
    return False


def query_labels(query_text):
    """COCO labels the query refers to (exact names, plurals, synonyms)."""
    words = _norm_words(query_text).split()
    if not words:
        return []
    found = []
    # Synonyms first (longest phrase first) so "coffee mug" maps before "mug".
    for phrase in sorted(SYNONYMS.keys(), key=len, reverse=True):
        if _phrase_in(phrase, words):
            for lab in SYNONYMS[phrase]:
                if lab not in found:
                    found.append(lab)
    for lab in sorted(COCO_CLASSES, key=len, reverse=True):
        if _phrase_in(lab, words) and lab not in found:
            # "couch" is a synonym entry mapping to couch; plain labels too.
            found.append(lab)
    # "glasses" should not also match nothing else; fine.
    return found


def known_thing(name):
    """Whether the whole name is something the detector can tell: "motorcycles" yes, "red chair" no."""
    words = _norm_words(name).split()
    return bool(words) and any(len(p.split()) == len(words) and _phrase_in(p, words) for p in
                               list(COCO_CLASSES) + list(SYNONYMS) + [_norm_words(l) for l in _custom_labels()])


def match_detections(detections, query_text):
    """Detections whose COCO label or learned custom class matches the query.

    A relabeled detection also still matches when the user asks by its original
    COCO name (kept in "coco_label").
    """
    labels = query_labels(query_text)
    words = _norm_words(query_text).split()
    custom = []
    if words:
        for d in detections or []:
            if isinstance(d, dict) and d.get("custom_class"):
                lab = " ".join(_norm_words(str(d.get("label") or "")).split())
                if lab and lab not in custom:
                    custom.append(lab)
        for lab in query_custom_labels(query_text):
            if lab not in custom:
                custom.append(lab)
    if not labels and not custom:
        return []
    out = []
    for d in detections or []:
        if not isinstance(d, dict):
            continue
        lab = str(d.get("label") or "").lower()
        coco = str(d.get("coco_label") or "").lower()
        if lab in labels or (coco and coco in labels):
            out.append(d)
            continue
        labn = " ".join(_norm_words(lab).split())
        if labn and labn in custom and _phrase_in(labn, words):
            out.append(d)
    return out


def detections_to_overlays(detections, color="#22d3ee"):
    """[x_pct, y_pct, w_pct, h_pct] (0..100) -> overlay dicts in 0..1000."""
    out = []
    for d in detections or []:
        c = _clean_detection(d)
        if c is None:
            continue
        x, y, w, h = c["box"]
        pct = int(round(max(0.0, min(1.0, c["conf"])) * 100.0))
        item_color = color
        text = "%s %d%%" % (c["label"], pct)
        if c.get("custom_class"):
            item_color = CUSTOM_COLOR
            text = "%s %d%% \u2605" % (c["label"], pct)
        out.append({
            "type": "box",
            "x": round(x * 10.0, 1),
            "y": round(y * 10.0, 1),
            "w": round(max(w, 0.1) * 10.0, 1),
            "h": round(max(h, 0.1) * 10.0, 1),
            "label": text,
            "color": item_color,
        })
    return out


def format_detections_context(detections):
    dets = [d for d in (_clean_detection(x) for x in (detections or [])) if d is not None]
    if not dets:
        return "Detected objects (on-demand TensorRT): none."
    parts = []
    for d in dets[:20]:
        x, y, w, h = d["box"]
        parts.append("%s %d%% at (%d%%,%d%%,%d%%,%d%%)" % (
            d["label"], int(round(d["conf"] * 100.0)),
            int(round(x)), int(round(y)), int(round(w)), int(round(h))))
    return "Detected objects (on-demand TensorRT): " + "; ".join(parts) + "."


def detection_box_pct(det):
    """Detection -> {x, y, w, h} percentages for zoom_crop."""
    c = _clean_detection(det)
    if c is None:
        return None
    x, y, w, h = c["box"]
    if w <= 0.5 or h <= 0.5:
        return None
    return {"x": x, "y": y, "w": w, "h": h, "fallback": False, "label": c["label"]}


def pick_central_detection(detections):
    """Highest confidence, preferring objects near the center on ties."""
    best = None
    best_score = None
    for d in detections or []:
        c = _clean_detection(d)
        if c is None:
            continue
        x, y, w, h = c["box"]
        cx = x + w / 2.0
        cy = y + h / 2.0
        dist = ((cx - 50.0) ** 2 + (cy - 50.0) ** 2) ** 0.5 / 70.7
        score = c["conf"] - 0.15 * dist
        if best_score is None or score > best_score:
            best_score = score
            best = d
    return best


# ------------------------------------------------------------------ chat intent

_CLEAR_RE = re.compile(r"\b(?:clear|erase|remove)\b.*\boverlays?\b", re.I)

_OVERLAY_RE = re.compile(
    r"\b(?:draw|drawing)\b.*\b(?:overlay|overlays|box|boxes|circle|rectangle|outline)\b"
    r"|\boverlays?\b"
    r"|\b(?:put|place|add)\s+(?:a\s+|an\s+)?(?:box|boxes|circle|marker)\b"
    r"|\bbox(?:es)?\s+(?:around|on)\b"
    r"|\b(?:highlight|outline|locate|mark)\b"
    r"|\bpoint\s+(?:to|at|out)\b"
    r"|\bwhere(?:'s|\s+is|\s+are)\b"
    r"|\bshow\s+(?:me\s+)?where\b"
    r"|\bfind\s+(?:the|my|a|an)\b"
    r"|\bdetect(?:\s+(?:the|all|every|objects?|everything))?\b",
    re.I,
)

_ALL_RE = re.compile(
    r"\b(?:everything|every\s+object|all\s+(?:the\s+)?objects|all\s+objects|each\s+object|"
    r"detect\s+(?:objects|everything|all)|what\s+objects|which\s+objects|objects\s+(?:do\s+you|can\s+you|are)\b|"
    r"boxes\s+around\s+(?:everything|all|each)|around\s+(?:everything|all\s+objects|every\s+object))",
    re.I,
)

_SPATIAL_RE = re.compile(
    r"\bhow\s+many\b|\bwhere(?:'s|\s+is|\s+are)\b|\bwhat(?:'s|\s+is)\s+(?:on|in|next\s+to|beside|under|near)\b"
    r"|\bwhat\s+(?:objects|things)\b|\bcount\s+(?:the|how)\b|\bis\s+there\s+(?:a|an|any)\b|\bare\s+there\s+(?:any)?\b",
    re.I,
)


def is_clear_overlay(text):
    return bool(_CLEAR_RE.search(text or ""))


def wants_overlay(text):
    s = text or ""
    if not s.strip() or is_clear_overlay(s):
        return False
    return bool(_OVERLAY_RE.search(s)) or wants_all_objects(s)


def wants_all_objects(text):
    return bool(_ALL_RE.search(text or ""))


def wants_spatial(text):
    s = text or ""
    if not s.strip() or is_clear_overlay(s):
        return False
    return bool(_SPATIAL_RE.search(s))


def wants_detector(text):
    """True only for overlay / locate / count questions (never plain chat)."""
    return wants_overlay(text) or wants_spatial(text)


_GENERIC_OVERLAY_RE = re.compile(
    r"\b(?:video\s+)?overlays?\b|\bdetect\b|\beverything\b|\bobjects?\b",
    re.I,
)


def is_generic_overlay(text):
    """Overlay request that does not name a target, e.g. "draw a video overlay"."""
    s = text or ""
    if query_labels(s):
        return False
    if not _GENERIC_OVERLAY_RE.search(s):
        return False
    # "highlight the bracket" names a target the detector may not know: not generic.
    m = re.search(r"\b(?:highlight|outline|locate|mark|find|box|circle)\s+(?:around\s+)?(?:the|my|a|an|that|this)\s+([a-z][a-z\- ]*)", s, re.I)
    if m and not re.match(r"(?:objects?|things?|scene|view|video|frame|image)\b", m.group(1).strip(), re.I):
        return False
    return True


# ------------------------------------------------------------------ active vs idle responsiveness policy
# User input puts the agent in "active" mode for AGENT_ACTIVE_COOLDOWN_S seconds:
# TRT stays awake (unless free RAM drops under AGENT_TRT_MIN_FREE_MB) and training
# runs niced with fewer threads. Otherwise the agent is "idle": training pauses TRT
# and gets full CPU so self-improvement is as fast as possible.

_LAST_USER_ACTIVITY = [0.0]
_TRT_PAUSE_REASON = [""]
_POLICY_LOCK = threading.Lock()


def _env_num(name, default):
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return float(default)


def active_cooldown_s():
    return max(0.0, _env_num("AGENT_ACTIVE_COOLDOWN_S", 180))


def trt_min_free_mb():
    return max(0.0, _env_num("AGENT_TRT_MIN_FREE_MB", 450))


def note_user_activity(ts=None):
    """Record that the user just provided input (chat, detect, fix, feedback, ...)."""
    with _POLICY_LOCK:
        _LAST_USER_ACTIVITY[0] = time.time() if ts is None else float(ts)
    return _LAST_USER_ACTIVITY[0]


def last_user_activity_ts():
    return float(_LAST_USER_ACTIVITY[0])


def reset_user_activity():
    with _POLICY_LOCK:
        _LAST_USER_ACTIVITY[0] = 0.0


def is_user_active(now=None):
    last = float(_LAST_USER_ACTIVITY[0])
    if last <= 0:
        return False
    now = time.time() if now is None else float(now)
    return (now - last) < active_cooldown_s()


def responsiveness_mode(now=None):
    return "active" if is_user_active(now) else "idle"


def mem_available_mb(path="/proc/meminfo"):
    """MemAvailable in MB (fallback MemFree + Buffers + Cached). None if unknown."""
    vals = {}
    try:
        with open(path) as f:
            for line in f:
                parts = line.split(":")
                if len(parts) != 2:
                    continue
                num = parts[1].strip().split()
                if not num:
                    continue
                try:
                    vals[parts[0].strip()] = float(num[0]) / 1024.0
                except ValueError:
                    continue
    except (IOError, OSError):
        return None
    if "MemAvailable" in vals:
        return vals["MemAvailable"]
    if "MemFree" in vals:
        return vals.get("MemFree", 0.0) + vals.get("Buffers", 0.0) + vals.get("Cached", 0.0)
    return None


def ram_ok_for_trt(mem_mb=None):
    if mem_mb is None:
        mem_mb = mem_available_mb()
    if mem_mb is None:
        return True
    return float(mem_mb) >= trt_min_free_mb()


def trt_should_pause(training, now=None, mem_mb=None):
    """Decide whether TRT should be paused. Returns (pause, reason).

    - robot moving or asleep: always paused.
    - not training: never paused by this policy.
    - training + idle user: pause so the trainer gets the RAM and CPU.
    - training + active user: keep TRT awake unless free RAM < AGENT_TRT_MIN_FREE_MB.
    """
    if needed():
        return False, ""
    if rest.asleep():
        return True, "asleep"
    if motion_priority.held():
        return True, "motion"
    if not training:
        return False, ""
    if is_user_active(now):
        if ram_ok_for_trt(mem_mb):
            return False, ""
        return True, "low_memory"
    return True, "training_idle"


def apply_trt_policy(training, now=None, mem_mb=None, start=False):
    """Pause or resume the detector according to the active/idle policy. Pausing never stops it: it keeps its memory.
    Only check_low_ram() lets it go, when free memory is critically low for several seconds and nobody uses it."""
    pause, reason = trt_should_pause(training, now=now, mem_mb=mem_mb)
    if pause:
        soft_pause_daemon(reason)
        if reason == "low_memory" or (mem_mb is not None and not ram_ok_for_trt(mem_mb)):
            check_low_ram(reason="low_memory")
    else:
        was_paused = bool(_DAEMON_PAUSED[0])
        resume_daemon()
        _TRT_PAUSE_REASON[0] = ""
        if start and was_paused and not running():
            try:
                t = threading.Thread(target=start_daemon)
                t.daemon = True
                t.start()
            except Exception:
                pass
    return {"paused": pause, "reason": reason, "mode": responsiveness_mode(now), "warm": running(), "rate_hz": _RATE_HZ[0]}


def trt_pause_reason():
    if not _LOCK.acquire(False):
        return _TRT_PAUSE_REASON[0] or ""
    try:
        paused = bool(_DAEMON_PAUSED[0])
    finally:
        _LOCK.release()
    if not paused:
        return ""
    return _TRT_PAUSE_REASON[0] or "paused"


def policy_status(now=None):
    mem = mem_available_mb()
    return {
        "responsiveness_mode": responsiveness_mode(now),
        "user_active": is_user_active(now),
        "active_cooldown_s": active_cooldown_s(),
        "last_user_activity_ts": last_user_activity_ts() or None,
        "mem_available_mb": None if mem is None else round(mem, 1),
        "trt_min_free_mb": trt_min_free_mb(),
        "trt_paused_reason": trt_pause_reason(),
    }


def available_ram_mb():
    """Free RAM in MB (MemAvailable, fallback MemFree + Buffers + Cached)."""
    return mem_available_mb()


# ------------------------------------------------------------------ kept in memory: low memory, and how much it uses

_READY_AT = [0.0]
_KILLED_LOW = [False]
_LOW_SINCE = [0.0]
_LAST_USED_AT = [0.0]
_MEM = {"samples": 0, "sum": 0.0, "max": None, "last": None, "logged": 0.0}


def kill_free_mb():
    return max(0.0, _env_num("AGENT_DETECTOR_KILL_FREE_MB", 250))


def kill_after_s():
    return max(0.0, _env_num("AGENT_DETECTOR_KILL_S", 8))


def ram_recovered():
    """After it was let go for low memory, it starts again only once free memory is comfortably back."""
    free = mem_available_mb()
    return free is None or free >= max(trt_min_free_mb(), kill_free_mb() + 200.0)


def in_use():
    """Somebody is using the detector: looking while moving, or a picture within the last few seconds."""
    return needed() or (time.monotonic() - _LAST_DETECT_TS[0] < 5.0 and _LAST_DETECT_TS[0] > 0)


def check_low_ram(proc=None, reason="low_memory", now=None):
    """Let the detector go only if free memory has been below the critical level for several seconds, and nobody uses it.
    Returns whether it was stopped."""
    now = time.monotonic() if now is None else now
    free = mem_available_mb()
    if free is None or free >= kill_free_mb():
        _LOW_SINCE[0] = 0.0
        return False
    if not _LOW_SINCE[0]:
        _LOW_SINCE[0] = now
        return False
    if now - _LOW_SINCE[0] < kill_after_s():
        return False
    if not running() or in_use():
        return False
    if not _LOCK.acquire(False):
        return False
    try:
        if not running() or in_use():
            return False
        _stop_daemon_locked()
    finally:
        _LOCK.release()
    _KILLED_LOW[0] = True
    _LOW_SINCE[0] = 0.0
    print("[detector] let go: only %d MB free for %.0f s, and nothing was using it" % (free, kill_after_s()))
    return True


def _proc_status_kb(pid, key):
    try:
        with open("/proc/%d/status" % int(pid)) as f:
            for line in f:
                if line.startswith(key + ":"):
                    return float(line.split()[1])
    except (OSError, ValueError, IndexError):
        return None
    return None


def _nvmap_mb(pid):
    """GPU memory the kernel gave this process, from the nvmap debug listing. None if it can't be read."""
    for path in ("/sys/kernel/debug/nvmap/iovmm/clients", "/sys/kernel/debug/nvmap/iovmm/allocations"):
        try:
            with open(path) as f:
                text = f.read()
        except (OSError, IOError):
            continue
        total, found = 0.0, False
        for line in text.splitlines():
            parts = line.split()
            if len(parts) >= 4 and parts[-2] == str(int(pid)):
                size = parts[-1]
                try:
                    mult = 1.0 / 1024.0 if size.upper().endswith("K") else 1.0 if size.upper().endswith("M") else 1.0 / (1024.0 * 1024.0)
                    total += float(size.rstrip("KkMm")) * mult
                    found = True
                except ValueError:
                    pass
        if found:
            return round(total, 1), path
    return None, None


def memory_now(pid):
    """What the detector holds: its own RAM (RssAnon + RssShmem + swap, as performance.log counts it), and GPU memory if nvmap tells."""
    vals = {}
    for key in ("RssAnon", "RssShmem", "VmSwap", "VmRSS"):
        vals[key] = _proc_status_kb(pid, key)
    if vals["RssAnon"] is None and vals["VmRSS"] is None:
        return None
    own = sum(v for k, v in vals.items() if k != "VmRSS" and v is not None) / 1024.0
    if not own and vals["VmRSS"] is not None:
        own = vals["VmRSS"] / 1024.0
    gpu, src = _nvmap_mb(pid)
    out = {"ram_mb": round(own, 1), "rss_mb": None if vals["VmRSS"] is None else round(vals["VmRSS"] / 1024.0, 1),
           "swap_mb": None if vals["VmSwap"] is None else round(vals["VmSwap"] / 1024.0, 1),
           "gpu_mb": gpu, "gpu_from": src}
    # On the TX1 GPU memory is system memory. If nvmap lists it and it isn't already in the process RAM, add it.
    out["total_mb"] = round(own + gpu, 1) if gpu is not None and gpu > 0 and (vals["RssShmem"] or 0) == 0 else round(own, 1)
    return out


def sample_memory(proc=None):
    proc = proc or _DAEMON_PROC[0]
    if proc is None or proc.poll() is not None:
        return None
    if time.monotonic() - _READY_AT[0] < 5.0:
        return None                     # still settling right after it came up
    got = memory_now(proc.pid)
    if not got:
        return None
    m = _MEM
    m["samples"] += 1
    m["sum"] += got["total_mb"]
    m["max"] = got["total_mb"] if m["max"] is None else max(m["max"], got["total_mb"])
    m["last"] = got
    if time.monotonic() - m["logged"] > 300.0:
        m["logged"] = time.monotonic()
        print("[detector] memory: %.0f MB now, average %.0f MB, max %.0f MB over %d samples%s" % (
            got["total_mb"], m["sum"] / m["samples"], m["max"], m["samples"],
            "" if got["gpu_mb"] is None else " (RAM %.0f MB, GPU %.0f MB)" % (got["ram_mb"], got["gpu_mb"])))
    return got


def memory_status():
    m = _MEM
    last = m["last"] or {}
    return {
        "samples": m["samples"],
        "avg_mb": round(m["sum"] / m["samples"], 1) if m["samples"] else None,
        "max_mb": m["max"],
        "now_mb": last.get("total_mb"),
        "ram_mb": last.get("ram_mb"),
        "gpu_mb": last.get("gpu_mb"),
        "gpu_from": last.get("gpu_from"),
        "swap_mb": last.get("swap_mb"),
    }


def resident_status():
    return {
        "ready": running(),
        "starting": bool(_STARTING[0]),
        "let_go_for_low_memory": bool(_KILLED_LOW[0]),
        "kill_below_free_mb": kill_free_mb(),
        "kill_after_s": kill_after_s(),
        "memory": memory_status(),
    }
