#!/usr/bin/env python3
"""Focused tests for warm TensorRT detector: no-kill on held/training/idle, rate throttling, and low-RAM shutdown."""
import json
import os
import sys
import tempfile
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()

import motion_priority
import trt_detector

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good += 1 if ok else 0
    bad += 0 if ok else 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


FAKE = tempfile.mkdtemp()
STARTS = os.path.join(FAKE, "starts")
BIN = os.path.join(FAKE, "tx1-detect")
ENG = os.path.join(FAKE, "yolov5n.engine")
with open(BIN, "w") as f:
    f.write("""#!%s
import json, sys
if "--daemon" not in sys.argv:
    sys.exit(2)
open(%r, "a").write("s")
print(json.dumps({"ready": True}))
sys.stdout.flush()
for line in iter(sys.stdin.readline, ""):
    if line.startswith("QUIT"):
        break
    print(json.dumps({"ok": True, "detections": [{"label": "person", "conf": 0.85, "box": [10, 10, 20, 20]}], "elapsed_ms": 12.0}))
    sys.stdout.flush()
""" % (sys.executable, STARTS))
os.chmod(BIN, 0o755)
open(ENG, "w").close()

T = trt_detector
orig_bin, orig_eng, orig_mem = T.find_binary, T.find_engine, T.mem_available_mb
T.find_binary = lambda: BIN
T.find_engine = lambda: ENG
T.mem_available_mb = lambda *a: 1200.0
T.stop_daemon()
T.reset_daemon_support()
T.set_rate(None)
T.resume_daemon()

try:
    check("default IDLE_S disables idle kill", T.IDLE_S == 0.0, T.IDLE_S)
    T.start_daemon()                    # on the robot the background start does this; a picture never starts it
    res = T.detect_jpeg(b"fakejpeg")
    check("initial detect starts daemon once", res.get("ok") and res.get("daemon") and T.running(), res)
    starts_1 = len(open(STARTS).read())
    check("daemon started exactly once", starts_1 == 1, starts_1)

    # Motion hold warm-pauses WITHOUT killing daemon
    motion_priority._HELD.set()
    pol = T.apply_trt_policy(False, mem_mb=1200.0)
    check("motion hold soft-pauses without killing daemon", pol["paused"] and T.running() and T.daemon_status()["warm"], (pol, T.daemon_status()))
    r_throt = T.detect_jpeg(b"fakejpeg")
    check("detect_jpeg throttled while warm-paused", not r_throt.get("ok") and r_throt.get("throttled"), r_throt)
    motion_priority._HELD.clear()

    # Idle training warm-pauses WITHOUT killing daemon when RAM is OK
    T.reset_user_activity()
    pol = T.apply_trt_policy(True, mem_mb=1200.0)
    check("training_idle soft-pauses without killing daemon when RAM ok", pol["paused"] and pol["reason"] == "training_idle" and T.running(), pol)

    # Resume is instant with ZERO cold restart
    pol = T.apply_trt_policy(False, mem_mb=1200.0)
    res2 = T.detect_jpeg(b"fakejpeg")
    starts_2 = len(open(STARTS).read())
    check("resume serves immediately without cold restart", res2.get("ok") and starts_2 == 1, (res2, starts_2))

    # Rate throttling enforces Hz cap
    T.set_rate(2.0)  # 500 ms interval
    r_fast = T.detect_jpeg(b"fakejpeg")
    check("rate limit throttles immediate back-to-back call", not r_fast.get("ok") and r_fast.get("throttled"), r_fast)
    time.sleep(0.55)
    r_after = T.detect_jpeg(b"fakejpeg")
    check("rate limit allows call after interval", r_after.get("ok") and len(open(STARTS).read()) == 1, r_after)

    # Rate=0 warm-pauses without killing
    T.set_rate(0.0)
    r_zero = T.detect_jpeg(b"fakejpeg")
    check("rate=0 throttles without killing daemon", not r_zero.get("ok") and r_zero.get("throttled") and T.running(), r_zero)
    T.set_rate(None)
    T.resume_daemon()

    # Low RAM triggers REAL shutdown path
    T.note_user_activity()
    pol_low = T.apply_trt_policy(True, mem_mb=200.0)
    check("low RAM pauses it but keeps it in memory", pol_low["paused"] and T.running(), (pol_low, T.daemon_status()))
    T.mem_available_mb = lambda *a: 200.0
    T.need(0)
    T._LAST_DETECT_TS[0] = 0.0
    first = T.check_low_ram()
    check("critically low RAM doesn't let it go at once", not first and T.running())
    time.sleep(T.kill_after_s() + 0.2)
    T.check_low_ram()
    check("critically low RAM for several seconds, and nobody using it: it is let go", not T.running(), T.daemon_status())
    T.mem_available_mb = lambda *a: 1200.0
finally:
    T.stop_daemon()
    T.set_rate(None)
    T.resume_daemon()
    motion_priority._HELD.clear()
    T.find_binary, T.find_engine, T.mem_available_mb = orig_bin, orig_eng, orig_mem

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
