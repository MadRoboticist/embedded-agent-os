#!/usr/bin/env python3
"""Tests for strict drawing grammar, repeat_penalty, training cancel, and the
priority training queue (Fix model preempts/pauses web_learn, FIFO fix_model)."""
import ast
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
TMP = tempfile.mkdtemp(prefix="tx1_queue_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ.pop("AGENT_AUTO_TRAIN_EVERY", None)

import weight_index
import lora_trainer
import web_trainer
import agent_router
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


# ---------------- grammar + repeat penalty
g = agent_router.DRAWING_GBNF
root = [l for l in g.splitlines() if l.startswith("root")][0]
check("grammar root starts with calls", root.split("::" + "=")[1].strip() in ("ws? calls ws?", "calls"), root)
check("grammar has no prose sentence rule", "sentence" not in g, g)
check("grammar bounds coords to 0..1000", '"1000"' in g and "[0-9]+" not in g)
check("grammar label rule is linear (no optional chain)", "schar?" not in g and "[^" + chr(34) + "" in g and "{1,16}" in g, g)
check("grammar limits to 4 calls", "(sep call){0,3}" in g and "schar?" not in g)
check("grammar lists all draw calls", all(x in g for x in ("draw_box(", "draw_circle(", "draw_line(", "draw_arrow(", "draw_label(", "clear_overlay(")))

captured = []
orig_post = agent_router._post_json


def fake_post(url, payload, headers=None, timeout=120):
    captured.append(payload)
    return {"choices": [{"message": {"content": 'draw_box(1, 2, 3, 4, "fireplace", "red")'}}]}


agent_router._post_json = fake_post
rep = agent_router.llama_chat([{"role": "user", "content": "draw"}], grammar=g)
agent_router._post_json = orig_post
check("llama_chat sends repeat_penalty 1.15", captured and abs(captured[0].get("repeat_penalty", 0) - 1.15) < 1e-9, captured)
check("llama_chat sends grammar", captured and captured[0].get("grammar") == g)
check("default auto train off", lora_trainer.auto_train_every() == 0, lora_trainer.auto_train_every())

clean, ovs, _ = agent_router.parse_overlays_ex('draw_box(1, 2, 3, 4, "fireplace", "red")')
check("draw call parses to overlay and crisp reply", len(ovs) == 1 and clean == "Highlighted on the video.", (clean, ovs))

# ---------------- scheduler with fake runners
events = []
gates = {}


def make_runner(name, seconds=0.3, honor_pause=True):
    def run(job):
        events.append(("start", name, job["job_id"]))
        end = time.time() + seconds
        while time.time() < end:
            if lora_trainer.job_canceled(job):
                events.append(("canceled", name, job["job_id"]))
                return
            if honor_pause and job.get("pause_requested"):
                events.append(("paused", name, job["job_id"]))
                return
            time.sleep(0.02)
        events.append(("done", name, job["job_id"]))
        lora_trainer.update_job(job, state="done", finished=lora_trainer._now())
    return run


def wait_idle(timeout=20):
    end = time.time() + timeout
    while time.time() < end:
        a, q = lora_trainer.scheduler_snapshot()
        if a is None and not q:
            return True
        time.sleep(0.03)
    return False


def wait_running(kind, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        a, q = lora_trainer.scheduler_snapshot()
        if a and a.get("kind") == kind:
            return a
        time.sleep(0.02)
    return None


# (a) two consecutive fix_model jobs run FIFO without rejection
events[:] = []
j1, q1, p1 = lora_trainer.submit_job("general", "fix_model", make_runner("fix1", 0.6))
time.sleep(0.1)
j2, q2, p2 = lora_trainer.submit_job("general", "fix_model", make_runner("fix2", 0.3))
j3, q3, p3 = lora_trainer.submit_job("general", "fix_model", make_runner("fix3", 0.3))
check("first fix starts immediately", q1 is False, (q1, p1))
check("second fix queued not rejected", q2 is True and p2 == 1, (q2, p2))
check("third fix queued at position 2", q3 is True and p3 == 2, (q3, p3))
st = lora_trainer.job_status()
check("status reports queue_len 2", st.get("queue_len") == 2 and st.get("active", {}).get("job_id") == j1["job_id"], json.dumps({"q": st.get("queue_len"), "a": (st.get("active") or {}).get("job_id")}))
check("queue drained", wait_idle())
order = [e[1] for e in events if e[0] == "start"]
check("fix jobs ran FIFO", order == ["fix1", "fix2", "fix3"], events)
check("all fix jobs done", all(lora_trainer.job_status(j["job_id"])["state"] == "done" for j in (j1, j2, j3)))

# (b) fix_model preempts running web_learn, runs first, web_learn resumes
events[:] = []
w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 1.2))
check("web_learn running", wait_running("web_learn") is not None)
time.sleep(0.2)
f, fq, fp = lora_trainer.submit_job("general", "fix_model", make_runner("fixA", 0.4))
check("web_learn resumes after fix", wait_idle())
kinds = [(e[0], e[1]) for e in events]
check("web_learn paused by fix_model", ("paused", "web") in kinds, events)
starts = [e[1] for e in events if e[0] == "start"]
check("order web -> fix -> web resume", starts == ["web", "fixA", "web"], events)
check("resumed web_learn finished", lora_trainer.job_status(w["job_id"])["state"] == "done", lora_trainer.job_status(w["job_id"]))
check("resumed job counted", lora_trainer.job_status(w["job_id"]).get("resumes") == 1, lora_trainer.job_status(w["job_id"]).get("resumes"))

# fix queued behind fix while web paused: web resumes only after all fixes
events[:] = []
w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 1.0))
wait_running("web_learn")
time.sleep(0.1)
lora_trainer.submit_job("general", "fix_model", make_runner("fixA", 0.3))
lora_trainer.submit_job("general", "fix_model", make_runner("fixB", 0.3))
wait_idle()
starts = [e[1] for e in events if e[0] == "start"]
check("web resumes only after both fixes", starts == ["web", "fixA", "fixB", "web"], events)

# auto_incremental preempted is canceled, not resumed
events[:] = []
a, _, _ = lora_trainer.submit_job("general", "auto_incremental", make_runner("auto", 1.0))
wait_running("auto_incremental")
time.sleep(0.1)
lora_trainer.submit_job("general", "fix_model", make_runner("fixA", 0.3))
wait_idle()
check("auto_incremental canceled by fix", lora_trainer.job_status(a["job_id"])["state"] == "canceled", lora_trainer.job_status(a["job_id"]))
check("auto_incremental not resumed", [e[1] for e in events if e[0] == "start"] == ["auto", "fixA"], events)

# (c) explicit cancel does not resume
events[:] = []
w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 2.0))
wait_running("web_learn")
time.sleep(0.1)
res = lora_trainer.cancel_active_training(reason="Training canceled from the UI")
time.sleep(0.5)
check("cancel marks web_learn canceled", lora_trainer.job_status(w["job_id"])["state"] == "canceled", lora_trainer.job_status(w["job_id"]))
check("canceled web_learn not resumed", [e[1] for e in events if e[0] == "start"] == ["web"], events)
check("cancel does not set shutdown", not lora_trainer.shutdown_requested())

# cancel active fix, queued fix continues; all=true clears queue
events[:] = []
f1, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix1", 2.0))
wait_running("fix_model")
f2, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix2", 0.2))
time.sleep(0.1)
lora_trainer.cancel_active_training()
wait_idle()
check("cancel active leaves queued job to run", lora_trainer.job_status(f2["job_id"])["state"] == "done", events)
f3, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix3", 2.0))
wait_running("fix_model")
f4, _, _ = lora_trainer.submit_job("general", "fix_model", make_runner("fix4", 0.2))
time.sleep(0.1)
lora_trainer.cancel_active_training(cancel_queued=True)
time.sleep(0.4)
check("cancel all clears queued jobs", lora_trainer.job_status(f4["job_id"])["state"] == "canceled" and wait_idle(2), lora_trainer.job_status(f4["job_id"]))

# ---------------- HTTP endpoints
from http.server import HTTPServer
srv = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
port = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()


def req(path, body=None):
    if body is None:
        r = urllib.request.urlopen("http://127.0.0.1:%d%s" % (port, path), timeout=10)
    else:
        rq = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(),
                                    headers={"Content-Type": "application/json"})
        r = urllib.request.urlopen(rq, timeout=10)
    return r.getcode(), json.loads(r.read().decode())


events[:] = []
w, _, _ = lora_trainer.submit_job("fox", "web_learn", make_runner("web", 3.0))
wait_running("web_learn")
code, st = req("/api/train/status")
check("GET status has active/queued/queue_len", code == 200 and "active" in st and "queued" in st and "queue_len" in st, st)
check("GET status active is web_learn", (st.get("active") or {}).get("kind") == "web_learn", st.get("active"))
code, c = req("/api/train/cancel", {})
check("POST cancel ok", code == 200 and c.get("ok"), c)
time.sleep(0.3)
check("POST cancel canceled running job", lora_trainer.job_status(w["job_id"])["state"] == "canceled")
code, s = req("/api/status")
check("api/status carries training", "training" in s and "queue_len" in s["training"], list(s.keys()))

html = agent_server.HTML
check("UI banner present", 'id="trainStrip"' in html and "Cancel training" in html and "/api/train/cancel" in html)
check("UI shows queued count", "queued" in html and "updateTrainStrip" in html)
check("UI shows queued fix message", "will run after current training finishes" in html)
check("UI Training Monitor in right column under desktop tabs", 'id="trainMonitor"' in html and html.index('<div class="right">') < html.index('id="deskTabs"') < html.index('id="trainMonitor"') < html.index('id="talkHead"'))
check("UI monitor has sparkline and metrics", 'id="tmSpark"' in html and "Pass avg loss" in html and "Grad norm" in html and "renderTrainingMonitor" in html)

# progress fallback for old trainer binaries
job = lora_trainer.new_job("general", "fix_model")
for stp in range(1, 8):
    lora_trainer.record_progress(job, {"step": stp, "steps": 12, "loss": 2.0 - stp * 0.1, "loss_start": 1.9}, {"lr": 3e-4, "rank": 8, "alpha": 8}, 3, stp)
check("fallback computes pass metrics", job["pass_num"] == 3 and job["sample_idx"] == 1 and len(job["loss_history"]) == 7 and job["pass1_avg"] is not None, job)
lora_trainer.update_job(job, state="done", finished=lora_trainer._now())
ld = lora_trainer.job_status().get("last_done")
check("status includes last_done", ld and ld.get("job_id") == job["job_id"] and len(ld.get("loss_history") or []) == 7, ld)
job2 = lora_trainer.new_job("general", "web_learn")
lora_trainer.record_progress(job2, {"step": 2, "steps": 8, "loss": 1.5, "loss_start": 2.0, "sample_idx": 2, "num_samples": 6, "pass": 1, "pass_avg": 1.7, "pass1_avg": -1, "grad_norm": 0.8, "lr": 0.0002, "rank": 8, "alpha": 8.0}, {}, 6, 2)
check("new trainer progress fields copied", job2["grad_norm"] == 0.8 and job2["pass_avg"] == 1.7 and job2["sample_idx"] == 2 and job2["rank"] == 8, job2)

for fn in ("agent_server.py", "agent_router.py", "lora_trainer.py", "web_trainer.py"):
    src = open(os.path.join(HERE, fn)).read()
    ast.parse(src, feature_version=(3, 6))
    check("py36 " + fn, "from __future__ import annotations" not in src and ":" + "=" not in src)

srv.shutdown()
print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
