#!/usr/bin/env python3
"""The training queue that the operator can reorder and edit. No hardware, no model."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="train-queue-")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_server
import camera_set
import lora_trainer as lt

PASS = FAIL = 0
ran, go, active = [], threading.Event(), [False]
lt.background_jobs_deferred = lambda now=None: active[0]


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


def wait(test, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end and not test():
        time.sleep(0.02)
    return test()


def add(name, kind, source=None, **fields):
    def run(job):
        ran.append(name)
        go.wait(20)
        go.clear()
    ids[name] = lt.submit_job(fields.pop("index", name), kind, run, source=source, fields=fields)[0]["job_id"]


ids = {}
names = lambda: [n for q in lt.scheduler_snapshot()[1] for n, i in ids.items() if i == q["job_id"]]
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()


def post(**data):
    req = urllib.request.Request("http://127.0.0.1:%d/api/train/queue" % server.server_address[1], data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10) as r:
        return json.loads(r.read().decode())


add("first", "fix_model")
wait(lambda: ran == ["first"])
add("photos", "camera_set", index="vision_scene")
add("drive1", "drive_learn", package=["a"], index="driving")
add("drive2", "drive_learn", package=["b"], index="driving")
add("idle", "web_learn", "idle_camera", index="vision_scene")
add("fix", "fix_model")
add("topic", "web_learn", "directed")
check("all kinds are in the list, none dropped as a duplicate", names() == ["fix", "topic", "photos", "drive1", "drive2", "idle"], names())
check("moved to the front", post(action="move", job=ids["drive2"], before=ids["fix"])["ok"] and names() == ["drive2", "fix", "topic", "photos", "drive1", "idle"], names())
check("and to the end", post(action="move", job=ids["topic"], before=None)["ok"] and names()[-1] == "topic", names())
add("fix2", "fix_model")
check("a new fix goes behind the other fixes", names()[:3] == ["drive2", "fix", "fix2"], names())
check("the running one can't be moved or removed", not post(action="move", job=ids["first"], before=ids["fix"])["ok"] and not post(action="remove", job=ids["first"])["ok"] and lt.running_job()["state"] == "running")
check("removed", post(action="remove", job=ids["idle"])["ok"] and "idle" not in names() and lt.job_status(ids["idle"])["state"] == "canceled")
check("nonsense is refused", not post(action="x", job=ids["fix"])["ok"] and not post(action="move", job="x")["ok"] and not post(action="move", job=ids["fix"], before="x")["ok"])
want = names()
saved = [j["job_id"] for j in sorted((j for j in lt.load_persisted_specs() if j.get("place", -1) >= 0), key=lambda j: j["place"])]
check("saved in this order", saved == [ids[n] for n in want if n != "fix2"], saved)
active[0] = True
for n in range(len(want)):
    go.set()
    wait(lambda: len(ran) == n + 2)
check("they run in the order of the list, also while he is used", ran == ["first"] + want, (ran, want))
add("later", "camera_set")
go.set()
time.sleep(1.5)
check("background training that wasn't moved still waits for that", ran[-1] != "later" and names() == ["later"])

# ---- after a restart
add("other", "drive_learn", package=["c"])
post(action="move", job=ids["other"], before=ids["later"])
for q in (lt._HIGH_Q, lt._MED_Q, lt._LOW_Q):
    del q[:]
res = lt.restore_persisted_queue()
back = lt.scheduler_snapshot()[1]
check("order, photos and drives survive a restart", [j["kind"] for j in back] == ["drive_learn", "camera_set"] and back[0]["package"] == ["c"] and res["held"], (res, back))
for j in back:
    lt.remove_job(j["job_id"])
check("an empty queue holds nothing back", not lt.queue_held())

# ---- what he trains by himself uses idle time only
active[0] = False
wait(lambda: not lt.training_busy() or bool(go.set()))
go.clear()
n = len(ran)
add("router", "router_train", source="router", index="router")
wait(lambda: ran[n:] == ["router"])
lt._kill_training_procs, was_kill = (lambda: go.set()), lt._kill_training_procs
add("drive9", "drive_learn", package=["z"], index="driving")
check("a queued drive interrupts his own training", wait(lambda: ran[n:] == ["router", "drive9"]), ran[n:])
check("which waits, and keeps no error", names() == ["router"] and lt.scheduler_snapshot()[1][0]["error"] is None)
lt._kill_training_procs = lambda: None
add("photos9", "camera_set", index="vision_scene")
add("object", "web_learn", source="idle_camera", index="vision_scene")
add("fix9", "fix_model")
check("the operator's come first, whatever kind", names() == ["fix9", "photos9", "router", "object"], names())
for want in (["fix9"], ["photos9"], ["router"], ["object"]):
    k = len(ran)
    go.set()
    wait(lambda: len(ran) > k)
    check("then " + want[0], ran[k:] == want, ran[k:])
lt._kill_training_procs = was_kill
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
