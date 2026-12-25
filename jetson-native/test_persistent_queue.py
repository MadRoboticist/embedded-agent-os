#!/usr/bin/env python3
"""Tests for the persistent training queue across restarts and idle auto-resume.

Python 3.6 compatible. Stdlib only.
"""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="tx1_persist_test_")
CFG = tempfile.mkdtemp(prefix="tx1_persist_cfg_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ.pop("AGENT_TRAINING_QUEUE_PATH", None)

import weight_index
import lora_trainer
import web_trainer
import agent_server

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


QP = os.path.join(TMP, "training_queue.json")


def read_file():
    if not os.path.isfile(QP):
        return None
    with open(QP) as f:
        return json.load(f)


def file_jobs():
    d = read_file()
    return (d or {}).get("jobs") or []


EVENTS = []
GATES = {}


def make_runner(name, seconds=0.3):
    def run(job):
        EVENTS.append(("start", name, job.get("kind"), job.get("index")))
        end = time.time() + seconds
        while time.time() < end:
            if lora_trainer.job_canceled(job) or lora_trainer.shutdown_requested():
                EVENTS.append(("stopped", name))
                return
            if job.get("pause_requested"):
                EVENTS.append(("paused", name))
                return
            time.sleep(0.02)
        EVENTS.append(("done", name))
        lora_trainer.update_job(job, state="done", finished=lora_trainer._now())
    return run


def wait_idle(timeout=15):
    end = time.time() + timeout
    while time.time() < end:
        a, q = lora_trainer.scheduler_snapshot()
        if a is None and not q:
            return True
        time.sleep(0.03)
    return False


def wait_running(timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        a, q = lora_trainer.scheduler_snapshot()
        if a is not None:
            return a
        time.sleep(0.02)
    return None


def simulate_restart():
    """Drop all in-memory scheduler state, like a fresh process."""
    with lora_trainer.TRAIN_LOCK:
        del lora_trainer._HIGH_Q[:]
        del lora_trainer._MED_Q[:]
        del lora_trainer._LOW_Q[:]
        lora_trainer._JOBS.clear()
        lora_trainer._RUNNERS.clear()
        lora_trainer._RUNNING_JOB[0] = None
        lora_trainer._ACTIVE_JOB[0] = None
        lora_trainer._QUEUE_HOLD[0] = False
    lora_trainer._SHUTDOWN_EVENT.clear()
    lora_trainer._PERSIST_FROZEN[0] = False
    agent_server.SHUTTING_DOWN.clear()


def REBUILT_STARTED():
    return [e for e in EVENTS if e[0] == "start" and ":" in e[1]]


def reset_all():
    wait_idle(10)
    simulate_restart()
    try:
        os.remove(QP)
    except OSError:
        pass
    EVENTS[:] = []


# Rebuild restored jobs with short fake runners that record what they were rebuilt from.
REBUILT = []


def fake_rebuilder(spec):
    REBUILT.append(dict(spec))
    name = "%s:%s" % (spec.get("kind"), spec.get("topic") or spec.get("index"))
    return make_runner(name, 0.3)


for k in ("fix_model", "web_learn", "auto_incremental"):
    lora_trainer.register_job_rebuilder(k, fake_rebuilder)


def main():
    check("queue path follows AGENT_WEIGHTS_ROOT", lora_trainer.queue_path() == QP, lora_trainer.queue_path())
    os.environ["AGENT_TRAINING_QUEUE_PATH"] = os.path.join(CFG, "custom_queue.json")
    check("AGENT_TRAINING_QUEUE_PATH overrides path",
          lora_trainer.queue_path() == os.path.join(CFG, "custom_queue.json"))
    os.environ.pop("AGENT_TRAINING_QUEUE_PATH", None)

    # ---------- save / reload across a restart, priority + FIFO
    reset_all()
    block, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("blocker", 3.0))
    wait_running()
    d1, _, _ = lora_trainer.submit_job("scale", "web_learn", make_runner("idle1", 0.2), source="idle_camera")
    with lora_trainer.TRAIN_LOCK:
        d1["topic"] = "digital kitchen scale"
        d1["query"] = "digital kitchen scale"
        d1["zoom_retry"] = True
        d1["crop_box"] = [10, 20, 30, 40]
    m1, _, _ = lora_trainer.submit_job("mugs", "web_learn", make_runner("directed", 0.2), source="directed")
    with lora_trainer.TRAIN_LOCK:
        m1["topic"] = "coffee mugs"
        m1["query"] = "coffee mug types"
    f2, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix2", 0.2), source="review_queue")
    with lora_trainer.TRAIN_LOCK:
        f2["fix_batch_hint"] = {"new_count": 2, "focus_pairs": [{"prompt": "p1", "reply": "r1"}]}
        f2["provider"] = "grok"
    a1, _, _ = lora_trainer.submit_job("general", "auto_incremental", make_runner("auto", 0.2))
    lora_trainer.save_queue()
    saved = file_jobs()
    kinds = [(s.get("kind"), s.get("source")) for s in saved]
    check("file holds running + queued jobs", len(saved) == 5, kinds)
    check("saved in priority then FIFO order",
          [s.get("kind") for s in saved] == ["fix_model", "fix_model", "web_learn", "web_learn", "auto_incremental"],
          kinds)
    idle_spec = [s for s in saved if s.get("source") == "idle_camera"]
    check("idle camera spec keeps topic/zoom/crop",
          idle_spec and idle_spec[0].get("topic") == "digital kitchen scale"
          and idle_spec[0].get("zoom_retry") is True and idle_spec[0].get("crop_box") == [10, 20, 30, 40],
          idle_spec)
    fix_spec = [s for s in saved if s.get("source") == "review_queue"]
    check("fix spec keeps fix_batch_hint and provider",
          fix_spec and fix_spec[0].get("provider") == "grok"
          and (fix_spec[0].get("fix_batch_hint") or {}).get("new_count") == 2, fix_spec)
    check("specs carry priority, queued_at, resumes",
          all("priority_level" in s and "queued_at" in s and "resumes" in s for s in saved), saved)
    check("running job marked was_running", saved[0].get("was_running") is True, saved[0])
    check("no temp files left behind", not [n for n in os.listdir(TMP) if ".tmp." in n], os.listdir(TMP))

    # Simulate a crash/restart without shutdown: file stays as last saved.
    lora_trainer.cancel_active_training(cancel_queued=True)
    wait_idle()
    # cancel removed them; rewrite the saved snapshot to emulate the crash state
    with open(QP, "w") as f:
        json.dump({"version": 1, "jobs": saved}, f)
    simulate_restart()
    REBUILT[:] = []
    res = lora_trainer.restore_persisted_queue()
    check("restore loads 5 jobs", res.get("count") == 5, res)
    check("restored queue is held", lora_trainer.queue_held() and res.get("held"))
    a, q = lora_trainer.scheduler_snapshot()
    time.sleep(0.4)
    a2, q2 = lora_trainer.scheduler_snapshot()
    check("restored jobs do not start while held", a2 is None and len(q2) == 5 and not REBUILT_STARTED(), (a2, len(q2), EVENTS))
    EVENTS[:] = []
    order = [(j.get("kind"), j.get("source")) for j in q]
    check("restored order priority + FIFO",
          [j.get("kind") for j in q] == ["fix_model", "fix_model", "web_learn", "web_learn", "auto_incremental"], order)
    check("restored jobs flagged restored", all(j.get("restored") for j in q), q)
    check("snapshot includes medium directed job", any(j.get("source") == "directed" for j in q), order)
    check("restored idle job keeps topic", any(j.get("topic") == "digital kitchen scale" and j.get("zoom_retry") for j in q))
    check("training_busy while restored jobs wait", lora_trainer.training_busy())
    st = agent_server.status()["training"]
    check("status reports pending_restored", st.get("pending_restored") == 5 and st.get("queue_held") is True, st)

    # ---------- idle auto-resume gating
    agent_server.CHAT_INFLIGHT[0] = 0
    agent_server.LAST_ACTIVITY_TS[0] = time.time()
    r = agent_server.maybe_resume_restored_queue(llama_ok=lambda: True)
    check("held while not idle long enough", r == "active" and lora_trainer.queue_held(), r)
    old = time.time() - 60
    agent_server.CHAT_INFLIGHT[0] = 1
    agent_server.LAST_ACTIVITY_TS[0] = old
    r = agent_server.maybe_resume_restored_queue(llama_ok=lambda: True)
    agent_server.CHAT_INFLIGHT[0] = 0
    check("held while chat in flight", r == "chat_busy" and lora_trainer.queue_held(), r)
    r3 = agent_server.maybe_resume_restored_queue(llama_ok=lambda: False)
    check("held while llama-server unhealthy", r3 == "llama_down" and lora_trainer.queue_held(), r3)
    check("nothing ran while held", not EVENTS, EVENTS)

    # idle camera must not add a new topic while restored jobs wait
    agent_server.LAST_ACTIVITY_TS[0] = time.time() - 1000
    tick = agent_server.idle_learn_tick(grab_frame=lambda: b"jpg", describe=lambda jpg: "a red mug",
                                        llama_ok=lambda: True)
    check("idle camera skips while restored jobs wait", tick == "training", tick)

    agent_server.LAST_ACTIVITY_TS[0] = time.time() - 60
    r = agent_server.maybe_resume_restored_queue(llama_ok=lambda: True)
    check("resumes once idle and healthy", r == "resumed" and not lora_trainer.queue_held(), r)
    check("restored queue drains", wait_idle())
    starts = [e[1] for e in EVENTS if e[0] == "start"]
    check("drained in priority order",
          starts == ["fix_model:general", "fix_model:general", "web_learn:coffee mugs",
                     "web_learn:digital kitchen scale", "auto_incremental:general"], starts)
    check("completed jobs removed from file", file_jobs() == [], file_jobs())

    # ---------- completion removes finished job, keeps the rest
    reset_all()
    b, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("b", 0.8))
    wait_running()
    lora_trainer.submit_job("later", "web_learn", make_runner("later", 5.0), source="directed")
    lora_trainer.save_queue()
    check("two jobs persisted", len(file_jobs()) == 2, file_jobs())
    end = time.time() + 5
    while time.time() < end and len(file_jobs()) != 1:
        time.sleep(0.05)
    fj = file_jobs()
    check("finished job removed, queued job kept", len(fj) == 1 and fj[0].get("index") == "later", fj)
    lora_trainer.cancel_active_training(cancel_queued=True)
    wait_idle()

    # ---------- clean shutdown preserves running + paused + queued
    reset_all()
    w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 10.0), source="idle_camera")
    with lora_trainer.TRAIN_LOCK:
        w["topic"] = "fox"
    wait_running()
    fx, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix", 10.0))
    # fix preempts web: web paused and re-queued
    end = time.time() + 5
    while time.time() < end:
        a, q = lora_trainer.scheduler_snapshot()
        if a and a.get("kind") == "fix_model" and any(j.get("kind") == "web_learn" for j in q):
            break
        time.sleep(0.03)
    dq, _, _ = lora_trainer.submit_job("owls", "web_learn", make_runner("owl", 1.0), source="directed")
    time.sleep(0.2)
    a, q = lora_trainer.scheduler_snapshot()
    before = (a.get("kind") if a else None, sorted(j.get("kind") for j in q))
    summary = lora_trainer.cancel_all_processes(stop_llama=False)
    fj = file_jobs()
    check("shutdown keeps running fix + paused web + queued directed",
          sorted(s.get("kind") for s in fj) == ["fix_model", "web_learn", "web_learn"], (before, fj))
    check("shutdown marks interrupted running job", any(s.get("kind") == "fix_model" and s.get("was_running") for s in fj), fj)
    check("in-memory jobs still canceled on shutdown", lora_trainer.job_status(fx["job_id"])["state"] == "canceled")
    check("not busy after shutdown", not lora_trainer.training_busy())
    lora_trainer.save_queue()
    check("later saves cannot wipe shutdown snapshot", len(file_jobs()) == 3, file_jobs())

    simulate_restart()
    res = lora_trainer.restore_persisted_queue()
    a, q = lora_trainer.scheduler_snapshot()
    check("after restart shutdown jobs restored and held", res.get("count") == 3 and a is None and len(q) == 3,
          (res, [j.get("kind") for j in q]))
    check("restored fix first after restart", q and q[0].get("kind") == "fix_model", [j.get("kind") for j in q])

    # ---------- new manual job while restored jobs wait releases the queue in priority order
    EVENTS[:] = []
    nf, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("newfix", 0.2))
    check("manual submit releases held restored jobs", not lora_trainer.queue_held())
    check("queue drains after manual submit", wait_idle())
    starts = [e[1] for e in EVENTS if e[0] == "start"]
    check("manual fix runs before restored lower priority", starts and starts[0] in ("newfix", "fix_model:general")
          and starts.index("web_learn:owls") > 0, starts)

    # ---------- explicit cancel removes canceled job from file
    reset_all()
    w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 10.0), source="directed")
    wait_running()
    lora_trainer.submit_job("keep", "auto_incremental", make_runner("keep", 0.2))
    lora_trainer.save_queue()
    check("running + queued persisted before cancel", len(file_jobs()) == 2, file_jobs())
    lora_trainer.cancel_active_training()
    end = time.time() + 5
    while time.time() < end and any(s.get("index") == "fox" for s in file_jobs()):
        time.sleep(0.05)
    check("canceled running job removed from file", not any(s.get("index") == "fox" for s in file_jobs()), file_jobs())
    wait_idle()

    # cancel via HTTP with clear_queue
    reset_all()
    w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 10.0), source="directed")
    wait_running()
    lora_trainer.submit_job("q1", "fix_model", make_runner("q1", 0.2))
    from http.server import HTTPServer
    srv = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()

    def post(path, body):
        rq = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(rq, timeout=10)
        return r.getcode(), json.loads(r.read().decode())

    code, c = post("/api/train/cancel", {"clear_queue": True})
    wait_idle()
    check("HTTP cancel clear_queue empties file", code == 200 and file_jobs() == [], (c, file_jobs()))

    # cancel while restored jobs are held clears them
    reset_all()
    with open(QP, "w") as f:
        json.dump({"jobs": [{"kind": "web_learn", "index": "fox", "topic": "fox", "source": "directed",
                             "priority_level": 1}]}, f)
    lora_trainer.restore_persisted_queue()
    check("held restored job present", lora_trainer.queue_held() and lora_trainer.restored_pending_count() == 1)
    code, c = post("/api/train/cancel", {})
    a, q = lora_trainer.scheduler_snapshot()
    check("cancel with nothing running clears waiting restored jobs", not q and not lora_trainer.queue_held(), (c, q))
    check("cleared restored jobs removed from file", file_jobs() == [], file_jobs())
    simulate_restart()
    res = lora_trainer.restore_persisted_queue()
    check("canceled restored job does not come back", res.get("count") == 0, res)
    srv.shutdown()

    # ---------- corrupted / missing file
    reset_all()
    with open(QP, "w") as f:
        f.write("{not json!!")
    try:
        res = lora_trainer.restore_persisted_queue()
        ok = res.get("count") == 0
    except Exception as e:
        ok = False
        res = str(e)
    check("corrupt queue ignored without crash", ok, res)
    os.remove(QP)
    res = lora_trainer.restore_persisted_queue()
    check("missing queue restores nothing", res.get("count") == 0 and not lora_trainer.queue_held(), res)
    with open(QP, "w") as f:
        json.dump({"jobs": "nope"}, f)
    res = lora_trainer.restore_persisted_queue()
    check("malformed queue ignored", res.get("count") == 0, res)

    # ---------- bounds + dedupe
    reset_all()
    os.environ["AGENT_TRAINING_QUEUE_MAX"] = "3"
    jobs = []
    for i in range(6):
        jobs.append({"kind": "web_learn", "index": "t%d" % i, "topic": "t%d" % i, "source": "directed",
                     "priority_level": 1, "fifo_seq": i})
    jobs.append({"kind": "web_learn", "index": "t0", "topic": "t0", "source": "directed", "priority_level": 1})
    with open(QP, "w") as f:
        json.dump({"jobs": jobs}, f)
    res = lora_trainer.restore_persisted_queue()
    check("restore capped at AGENT_TRAINING_QUEUE_MAX and deduped", res.get("count") == 3, res)
    os.environ.pop("AGENT_TRAINING_QUEUE_MAX", None)
    lora_trainer.cancel_active_training(cancel_queued=True)

    # ---------- default rebuilders produce runners
    for spec in ({"kind": "web_learn", "topic": "owls", "index": "owls"},
                 {"kind": "auto_incremental", "index": "general"},
                 {"kind": "fix_model", "index": "general", "provider": "grok", "prompt": "p"}):
        saved_reg = lora_trainer._JOB_REBUILDERS.pop(spec["kind"], None)
        fn = lora_trainer.rebuild_persisted_job(spec)
        if saved_reg is not None:
            lora_trainer._JOB_REBUILDERS[spec["kind"]] = saved_reg
        check("default rebuilder for %s" % spec["kind"], callable(fn))
    check("web job without topic cannot be rebuilt",
          lora_trainer._rebuild_web({"kind": "web_learn"}) is None)

    html = agent_server.HTML
    check("UI shows resumes when idle", "resumes when idle" in html)

    print("RESULT pass=%d fail=%d" % (PASS, FAIL))
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
