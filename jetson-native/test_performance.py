#!/usr/bin/env python3
"""performance.py: the line that is noted once a minute."""
import json
import os
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import alive
import performance as p

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))


p.name_threads()
p.name_threads()
over = threading.Event()


def busy():
    while not over.is_set():
        sum(range(1000))


log = p.Performance([lambda: {"photos": 7}, lambda: 1 / 0])
t = threading.Thread(target=busy, name="a busy one with a long name")
t.start()
for _ in range(5):
    p.beat("wheels", 0.03)
    time.sleep(0.02)
time.sleep(0.05)
p.beat("wheels", 0.03)
p.pause("wheels")
time.sleep(0.4)
p.beat("wheels", 0.03)
tid = [k for k, n in p._NAMES.items() if n == t.name][0]
check("the system knows the thread by its name", p._text("/proc/self/task/%d/comm" % tid).strip() == "a busy one with")
got = log.line()
over.set()
t.join()
check("the busy thread is found", got["cpu"].get(t.name, 0) > 30, got)
check("memory", got["mem"]["agent"] > 3 and got["mem"]["free"] > 10, got["mem"])
check("a gap counts, a pause doesn't", got["late"]["wheels"][0] == 5 and 45 <= got["late"]["wheels"][1] < 300 and got["late"]["wheels"][2] >= 1, got["late"])
check("what others add, and one that fails", got["photos"] == 7 and "division" in got["trouble"], got)
check("a thread that is over is forgotten", tid not in p._NAMES)
check("each line starts from zero", "wheels" not in log.line()["late"])
p.EVERY_S, p.LOOK_S = 0.3, 0.02
log.start()
time.sleep(0.8)
log.stop()
time.sleep(0.1)
lines = [json.loads(l) for l in open(p.PATH)]
check("noted by itself", len(lines) >= 2 and len(lines[-1]["python"]) == 3, lines)
with open(p.PATH, "ab") as f:
    f.write((b"x" * 99 + b"\n") * (p.MOST // 100 + 9))
log.note()
check("it doesn't grow for ever", os.path.getsize(p.PATH) < p.MOST and json.loads(open(p.PATH).read().splitlines()[-1])["photos"] == 7)
import io
import zipfile
check("it is in his log for the page", "performance.log" in zipfile.ZipFile(io.BytesIO(alive.log())).namelist())
# GPU rolling sampling catches bursts between minute boundaries
gpu_file = os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "gpu_load")
open(gpu_file, "w").write("0\n")
orig_gpu_paths, orig_gpu_s = p.GPU_PATHS, p.GPU_SAMPLE_S
p.EVERY_S, p.GPU_PATHS, p.GPU_SAMPLE_S = 60.0, [gpu_file], 0.05
p._GPU_RECENT.clear()
glog = p.Performance()
glog.start()
time.sleep(0.08)
open(gpu_file, "w").write("650\n")   # 65.0% GPU load burst
time.sleep(0.15)
open(gpu_file, "w").write("0\n")
time.sleep(0.08)
glog.stop()
gline = glog.line()
check("gpu burst sampled across window (not lost as 0)", gline["tx1"].get("gpu", 0) > 0 and gline["tx1"].get("gpu_peak", 0) >= 60, gline["tx1"])
check("rolling gpu_load and gpu_peak feed scheduler", p.gpu_load(5.0) > 0 and p.gpu_peak(5.0) >= 60, (p.gpu_load(5.0), p.gpu_peak(5.0)))
p.GPU_PATHS, p.GPU_SAMPLE_S = orig_gpu_paths, orig_gpu_s
print("RESULT", "failed" if bad else "all passed")
sys.exit(1 if bad else 0)
