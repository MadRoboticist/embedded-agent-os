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
print("RESULT %d passed, 0 failed" % passed)
