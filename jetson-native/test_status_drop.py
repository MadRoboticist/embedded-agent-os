"""The page's robot status must come back at once, even while gathering it waits."""
import threading
import time

import agent_server
import performance
import trt_detector

passed = 0


def check(name, ok, detail=""):
    global passed
    print(("PASS " if ok else "FAIL ") + name + ("" if ok else " " + str(detail)))
    if ok:
        passed += 1
    else:
        raise SystemExit(1)


blocked = threading.Event()
release = threading.Event()


def slow():
    blocked.set()
    release.wait(8.0)
    return {"ok": True, "link": "slow", "fresh": True, "stat": {}}, {"robot": 8.0}


agent_server.build_robot_status = slow
agent_server.start_robot_status_keeper()
check("the keeper starts gathering", blocked.wait(2.0))
t0 = time.monotonic()
out = agent_server.robot_status_snapshot()
dt = time.monotonic() - t0
check("a status request does not wait for the slow gathering", dt < 0.2, dt)
check("and answers something the page can read", isinstance(out, dict) and "link" in out, out)
release.set()
time.sleep(0.6)
out = agent_server.robot_status_snapshot()
check("later it gives the gathered status", out.get("link") == "slow", out)

held = trt_detector._LOCK.acquire()
t0 = time.monotonic()
st = trt_detector.daemon_status()
dt = time.monotonic() - t0
reason = trt_detector.trt_pause_reason()
if held:
    trt_detector._LOCK.release()
check("detector status does not wait while the detector is starting", dt < 0.2, dt)
check("and says something", isinstance(st, dict) and isinstance(reason, str), (st, reason))

import robot_service
robot_service.note_stick_line()
check("open driving controls count as a person driving", robot_service.stick_line_open())
# XboxLink background cache: slow port scan must never block status()
import xbox_link
def _slow_port():
    time.sleep(1.5)
    return None
xl_cached = xbox_link.XboxLink(port=_slow_port, cache=True)
t0 = time.monotonic()
xs = xl_cached.status(None, None)
dt_x = time.monotonic() - t0
xl_cached.stop_cache()
check("xbox_link cached status does not wait on slow USB scan", dt_x < 0.1 and isinstance(xs, dict), dt_x)

# Per-part status timeout: one stuck part reuses its last value instead of freezing the keeper
orig_timeout = agent_server.STATUS_PART_TIMEOUT_S
agent_server.STATUS_PART_TIMEOUT_S = 0.15
try:
    v1, e1 = agent_server._gather_part("test_slow_part", lambda: {"v": 42}, {"v": 0}, timeout_s=0.15)
    check("fast status part returns fresh value", v1 == {"v": 42} and e1 < 0.15, (v1, e1))
    gate = threading.Event()
    def _hang():
        gate.wait(2.0)
        return {"v": 99}
    v2, e2 = agent_server._gather_part("test_slow_part", _hang, {"v": 0}, timeout_s=0.15)
    gate.set()
    check("slow status part times out quickly and reuses last value", v2 == {"v": 42} and e2 < 0.35, (v2, e2))
finally:
    agent_server.STATUS_PART_TIMEOUT_S = orig_timeout

# status_age is exposed and web_ui.html checks it instead of treating stale copies as fresh
snap_now = agent_server.robot_status_snapshot()
check("robot_status_snapshot exposes status_age", isinstance(snap_now.get("status_age"), float), snap_now)
with open(agent_server.os.path.join(agent_server.os.path.dirname(agent_server.__file__), "web_ui.html"), encoding="utf-8") as _f:
    _ui = _f.read()
check("web_ui.html handles status_age so stale status is not treated as fresh", "s.status_age" in _ui and "Status is " in _ui)

print("RESULT %d passed, 0 failed" % passed)
