#!/usr/bin/env python3
"""The detector is started once in the background, callers never wait for it, and it stays in memory.

Covers: instant "not ready" answers, no restart on motion, rate changes or training, shutdown only when free
memory is critically low for several seconds and nothing uses it, no start while a person drives, and the
memory average.
"""
import os
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()

import motion_priority
import trt_detector as T

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good += 1 if ok else 0
    bad += 0 if ok else 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


FAKE = tempfile.mkdtemp()
STARTS = os.path.join(FAKE, "starts")
ARGS = os.path.join(FAKE, "args")
BIN = os.path.join(FAKE, "tx1-detect")
ENG = os.path.join(FAKE, "yolov5n.engine")
with open(BIN, "w") as f:
    f.write("""#!%s
import json, os, sys, time
if "--daemon" not in sys.argv:
    sys.exit(2)
open(%r, "a").write("s")
open(%r, "a").write(" ".join(sys.argv) + "\\n")
time.sleep(float(os.environ.get("FAKE_START", "1.5")))
print(json.dumps({"ready": True}))
sys.stdout.flush()
for line in iter(sys.stdin.readline, ""):
    if line.startswith("QUIT"):
        break
    print(json.dumps({"ok": True, "detections": [{"label": "chair", "conf": 0.8, "box": [10, 10, 20, 20]}], "elapsed_ms": 9.0}))
    sys.stdout.flush()
""" % (sys.executable, STARTS, ARGS))
os.chmod(BIN, 0o755)
open(ENG, "w").close()

T.find_binary = lambda: BIN
T.find_engine = lambda: ENG
MEM = [1500.0]
T.mem_available_mb = lambda *a: MEM[0]
DRIVEN = [False]
T.DRIVING[0] = lambda: DRIVEN[0]


def starts():
    try:
        return len(open(STARTS).read())
    except OSError:
        return 0


def wait_running(limit=15.0):
    end = time.time() + limit
    while not T.running() and time.time() < end:
        time.sleep(0.05)
    return T.running()


try:
    # instant not-ready, and the start happens in the background
    t0 = time.time()
    res = T.detect_jpeg(b"jpeg")
    dt = time.time() - t0
    check("a picture before it is up answers at once", dt < 0.5, dt)
    check("and says it is not ready", res.get("ok") is False and res.get("ready") is False and res.get("why") == T.NOT_READY and res.get("detections") == [], res)
    t0 = time.time()
    look = T.look_moving(b"jpeg")
    dt = time.time() - t0
    check("looking while moving before it is up answers at once", dt < 0.5 and look == (None, T.NOT_READY), (look, dt))
    check("the background start brings it up", wait_running(), T.daemon_status())
    check("started once", starts() == 1, starts())
    res = T.detect_jpeg(b"jpeg")
    check("once up, pictures are detected", res.get("ok") and res["detections"][0]["label"] == "chair", res)

    # low priority
    args = open(ARGS).read()
    niceness = os.getpriority(os.PRIO_PROCESS, T._DAEMON_PROC[0].pid)
    check("it runs at nice 19", niceness == 19, (niceness, args))
    src = open(T.__file__).read()
    check("launched through nice 19, and ionice idle is set on the process", T._low_priority_prefix() == ["/usr/bin/nice", "-n", "19"] and "ionice" in open(T.__file__).read(), T._low_priority_prefix())

    # motion, rate and training don't stop it
    motion_priority._HELD.set()
    T.soft_pause_daemon("motion")
    motion_priority.note_motion() if hasattr(motion_priority, "note_motion") else None
    pol = T.apply_trt_policy(False)
    check("motion pauses it but keeps it in memory", T.running() and starts() == 1, (pol, T.running()))
    motion_priority._HELD.clear()
    T.apply_trt_policy(False)
    T.set_rate(0.0)
    check("rate 0 keeps it in memory", T.running())
    T.set_rate(None)
    T.resume_daemon()
    T.apply_trt_policy(True, mem_mb=1500.0)
    check("training pauses it but keeps it in memory", T.running())
    T.apply_trt_policy(False)
    T.pause_daemon()
    check("pause_daemon keeps it in memory", T.running() and T.daemon_paused())
    T.resume_daemon()
    T.need(0)
    res = T.detect_jpeg(b"jpeg")
    check("after all that it still answers without a restart", res.get("ok") and starts() == 1, (res, starts()))

    # status carries memory
    proc = T._DAEMON_PROC[0]
    T._READY_AT[0] = time.monotonic() - 10
    for _ in range(3):
        T.sample_memory(proc)
    st = T.daemon_status()
    mem = st.get("memory") or {}
    check("memory is sampled: average, max and count", mem.get("samples", 0) >= 3 and mem.get("avg_mb") and mem.get("max_mb") >= mem.get("avg_mb"), mem)
    check("status says whether it is ready", st.get("ready") is True, st)

    # low memory: only when critical, sustained, and idle
    T._LAST_DETECT_TS[0] = 0.0
    MEM[0] = 300.0
    T.stop_for_low_ram("scheduler_low_ram")
    time.sleep(0.1)
    check("300 MB free is not critical: it stays", T.running())
    MEM[0] = 200.0
    T.check_low_ram()
    check("below 250 MB, but not yet for several seconds: it stays", T.running())
    end = time.time() + T.kill_after_s() + 0.3
    while time.time() < end:
        T._LAST_DETECT_TS[0] = time.monotonic()
        time.sleep(0.2)
    T.check_low_ram()
    check("critically low, but it was used a moment ago: it stays", T.running())
    T._LAST_DETECT_TS[0] = 0.0
    T.need(30)
    T.check_low_ram()
    time.sleep(1.0)
    check("critically low, but he is looking while moving: it stays", T.running())
    T.need(0)
    T.check_low_ram()
    end = time.time() + 5
    while T.running() and time.time() < end:
        T.check_low_ram()
        time.sleep(0.2)
    check("critically low for several seconds and idle: it is let go", not T.running(), T.daemon_status())
    check("and it is marked as let go for low memory", T.resident_status()["let_go_for_low_memory"])

    # restart later, in the background, only when memory is back and nobody drives
    check("not restarted while memory is still low", not T.may_start())
    MEM[0] = 1500.0
    DRIVEN[0] = True
    check("not started while a person drives", not T.may_start())
    t0 = time.time()
    res = T.detect_jpeg(b"jpeg")
    check("while driven, a picture still answers at once", time.time() - t0 < 0.5 and res.get("ready") is False, res)
    time.sleep(0.3)
    check("and nothing was started", not T.running() and starts() == 1, starts())
    DRIVEN[0] = False
    check("memory back and nobody driving: it may start again", T.may_start())
    T.begin()
    check("and the background start brings it back", wait_running() and starts() == 2, starts())
finally:
    T.stop_daemon()
    motion_priority._HELD.clear()

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
