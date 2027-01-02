#!/usr/bin/env python3
"""Switching adaptive scheduling at runtime, saving it, falling back, and the performance view's data."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ.pop("AGENT_ADAPTIVE_SCHEDULER", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_server
import performance as p
import scheduler
import trt_detector

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("PASS" if ok else "FAIL", name, "" if ok else info)


healthy = {"look_age": 0.1, "wheel_late": 0.01, "drive_steps_s": 9.0, "voice_lag": 0.05,
           "cpu_load": 0.2, "gpu_load": 0.2, "ram_used": 0.4}
broken = [False]


def sampler():
    if broken[0]:
        raise RuntimeError("test sensor failure")
    return dict(healthy), "driving", 1500.0


s = scheduler.SCHEDULER
clock = [100.0]
s._clock = lambda: clock[0]
s._since = clock[0]
s._sampler = sampler

# With nothing saved, the environment gives the initial value.
os.environ[scheduler.ENV_VAR] = "1"
check("environment is the initial default", scheduler.load_setting()["adaptive"] and scheduler.setting()["source"] == "environment")
os.environ.pop(scheduler.ENV_VAR)
check("off without environment or saved setting", not scheduler.load_setting()["adaptive"])

p._TRACK[0] = True
p.OBSERVE[0] = lambda: ({"look_age": 1.5, "drive_steps_s": 8.0}, "driving")
log = p.Performance()
p.LOG = log
scheduler.SWITCH[0] = p.change

server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
th = threading.Thread(target=server.serve_forever)
th.daemon = True
th.start()
base = "http://127.0.0.1:%d" % server.server_address[1]


def request(path, data=None, ctype="application/json"):
    body = None if data is None else json.dumps(data).encode("utf-8")
    req = urllib.request.Request(base + path, body, {"Content-Type": ctype} if body is not None else {})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def lines():
    if not os.path.exists(p.PATH):
        return []
    with open(p.PATH) as f:
        return [json.loads(l) for l in f if l.strip()]


def measure(step=0.1):
    p.took("step", (step, step, step))
    p.took("walls", (0.01, 0.02, 0.03))
    p.beat("wheels", 0.2)
    p.beat("microphone", 0.3)


try:
    code, d = request("/api/scheduler")
    check("settings API starts off", code == 200 and d["adaptive"] is False, d)
    code, d = request("/api/performance")
    check("performance API starts empty", code == 200 and d["reset"] and d["samples"] == [] and d["summary"]["fixed"]["samples"] == 0, d)

    measure(0.1)
    log._r_gpu.extend([10.0, 30.0])
    fixed = log.recent_sample()
    check("fixed sample is tagged", fixed[3] == 0 and fixed[5] == 300 and fixed[6] == 60, fixed)
    check("GPU samples give average and peak", fixed[11] == 20.0 and fixed[12] == 30.0, fixed)
    log.note()
    off = lines()[-1]
    check("fixed log names fixed defaults", off["scheduler_mode"] == "fixed" and
          off["scheduler_control"]["policy"] == "fixed defaults" and
          off["scheduler_control"]["outputs"]["detect_hz"] == 2.0 and
          off["scheduler_control"]["outputs"]["faces_hz"] == 1.0 and
          off["scheduler_control"]["over_target"]["look_age"] == 1.0, off)

    first = request("/api/performance")[1]
    clock[0] += 10
    measure(0.2)
    code, d = request("/api/scheduler", {"adaptive": True})
    check("switch turns on at once", code == 200 and d["ok"] and scheduler.enabled(), d)
    check("switch is saved", json.load(open(scheduler.SETTINGS)) == {"adaptive": True})
    check("interval before switch stays fixed", log._recent[-1][3] == 0 and lines()[-1]["scheduler_mode"] == "fixed", lines()[-1])
    s.tick()
    check("adaptive values served", scheduler.knob("detect_hz") is not None)
    agent_server.perception_hz()
    check("adaptive rate reaches detector", trt_detector.get_rate() == scheduler.knob("detect_hz"))

    clock[0] += 20
    measure(0.4)
    on = log.recent_sample()
    log.note()
    online = lines()[-1]
    check("adaptive sample and log are tagged", on[3] == 1 and online["scheduler_mode"] == "adaptive", online)
    check("adaptive log has controller outputs and weights", online["scheduler_control"]["policy"] == "adaptive" and
          online["scheduler_control"]["outputs"] == s.status()["knobs"] and
          set(online["scheduler_control"]["weights"]) == set(scheduler.STATE_KEYS) and
          "_compact" not in online["scheduler_control"], online)
    check("CPU grouped by task", set(online["cpu_tasks"]) == set(p.CPU_GROUPS) and
          p.cpu_group("robot-base") == p.CPU_GROUPS.index("drive") and
          p.cpu_group("llama-server") == p.CPU_GROUPS.index("language") and
          p.cpu_group("tx1-detect") == p.CPU_GROUPS.index("detector") and
          p.cpu_group("drive-recorder") == p.CPU_GROUPS.index("recorder"), online["cpu_tasks"])

    code, d = request("/api/performance?after=%d&session=%s" % (first["seq"], first["session"]))
    check("data API sends only newer samples", code == 200 and not d["reset"] and
          [r[0] for r in d["samples"]] == list(range(first["seq"] + 1, log._seq + 1)), d)
    check("data API separates modes", d["summary"]["fixed"]["samples"] == 2 and d["summary"]["adaptive"]["samples"] == 1, d["summary"])
    check("time in each mode", d["setting"]["seconds"] == {"fixed": 10.0, "adaptive": 20.0}, d["setting"])
    code, same = request("/api/performance?after=%d&session=%s" % (d["seq"], d["session"]))
    check("unchanged poll is small", same["samples"] == [] and "summary" not in same and len(json.dumps(same)) < 600, same)
    code, reset = request("/api/performance?after=1&session=old")
    check("new server session sends all samples", reset["reset"] and len(reset["samples"]) == len(log._recent), reset)
    check("bad sample number refused", request("/api/performance?after=nope")[0] == 400)

    broken[0] = True
    s.tick()
    check("error falls back to fixed values", scheduler.enabled() and scheduler.mode() == "fixed" and
          all(scheduler.knob(k) is None for k in scheduler.KNOB_KEYS))
    agent_server.perception_hz()
    check("error restores detector's fixed rate", trt_detector.get_rate() is None, trt_detector.get_rate())
    log._split()
    fallback = log.recent_sample()
    log.note()
    check("fallback is logged as fixed defaults", fallback[3] == 0 and lines()[-1]["scheduler_mode"] == "fixed" and
          lines()[-1]["scheduler_control"].get("fallback") is True, lines()[-1])
    broken[0] = False
    s.tick()
    check("scheduler recovers after an error", scheduler.mode() == "adaptive" and scheduler.knob("draw_duty") is not None)
    log._split()
    agent_server.perception_hz()

    code, d = request("/api/scheduler", {"adaptive": "yes"})
    check("invalid setting refused", not d["ok"] and scheduler.enabled(), d)
    code, d = request("/api/scheduler", {"adaptive": False}, "text/plain")
    check("non-JSON change refused", code == 415 and scheduler.enabled(), d)

    scheduler.set_enabled(False)
    os.environ[scheduler.ENV_VAR] = "0"
    check("saved choice survives restart and wins over initial environment", scheduler.load_setting()["adaptive"] is True)
    log._split()

    code, d = request("/api/scheduler", {"adaptive": False})
    check("switch turns off at once", code == 200 and d["ok"] and not scheduler.enabled() and scheduler.knob("draw_duty") is None, d)
    check("turning off restores detector", trt_detector.get_rate() is None, trt_detector.get_rate())
    check("previous adaptive interval stays adaptive", lines()[-1]["scheduler_mode"] == "adaptive")
    os.environ[scheduler.ENV_VAR] = "1"
    check("saved off survives restart", scheduler.load_setting()["adaptive"] is False)

    old_settings = scheduler.SETTINGS
    scheduler.SETTINGS = os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "missing", "x")
    with open(os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "blocker"), "w") as f:
        f.write("x")
    scheduler.SETTINGS = os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "blocker", "scheduler.json")
    d = scheduler.configure({"adaptive": True})
    check("failed save leaves mode unchanged", not d["ok"] and not scheduler.enabled(), d)
    scheduler.SETTINGS = old_settings
    with open(scheduler.SETTINGS, "w") as f:
        f.write("broken json")
    check("unreadable setting uses fixed order", not scheduler.load_setting()["adaptive"])

    def row(v):
        return [0, 0, 5, 0, v, v, v, v, v]
    summary = p.summarize({"fixed": [row(i) for i in range(1, 21)],
                           "adaptive": [row(10), row(30), row(None)]})
    check("median and 95th percentile", summary["fixed"]["step"] == [10.5, 19] and
          summary["fixed"]["walls"] == [10.5, 19] and summary["fixed"]["samples"] == 20, summary)
    check("missing values ignored and modes separate", summary["adaptive"]["late"] == [20, 30] and
          summary["adaptive"]["wheels"] == [20, 30] and summary["adaptive"]["cpu"] == [20, 30], summary)
    check("empty summary", p.summarize({})["fixed"]["late"] is None)

    # Bound memory without doing a full process scan for every sample.
    saved_counts = log._task_counts
    log._task_counts = lambda: {}
    for _ in range(250):
        log.recent_sample()
    log._task_counts = saved_counts
    check("ring buffers stay bounded", len(log._recent) <= p.RECENT_MOST * 2 and
          all(len(g) <= p.RECENT_MOST for g in log._groups.values()))
    p.event("test stall")
    check("extra log events are tagged too", lines()[-1]["scheduler_mode"] == scheduler.mode())

    with open(os.path.join(os.path.dirname(__file__), "web_ui.html"), encoding="utf-8") as f:
        page = f.read()
    check("page explains the switch", "Shares the TX1 between driving, sensors and background work by how late each is running. Off uses the fixed order." in page)
finally:
    server.shutdown()
    server.server_close()
    p.LOG = None
    scheduler.SWITCH[0] = None

print("RESULT", "failed" if bad else "all passed")
sys.exit(1 if bad else 0)
