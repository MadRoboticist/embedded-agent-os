#!/usr/bin/env python3
"""
Tests for the clean Exit button and POST /api/shutdown.

Python 3.6 compatible. Stdlib only. Run with AGENT_TEST_NO_EXIT=1 (set below)
so the shutdown endpoint never kills the test runner.
"""
import ast
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP_ROOT = tempfile.mkdtemp(prefix="tx1_shutdown_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP_ROOT
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"

import weight_index
import lora_trainer
import vision_detector
import agent_server

PASSED = 0
FAILED = 0
CHILDREN = []


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print("PASS %s" % name)
    else:
        FAILED += 1
        print("FAIL %s %s" % (name, detail))


def spawn_named(name):
    """Start a long-running process whose executable basename is name."""
    path = os.path.join(TMP_ROOT, name)
    if not os.path.exists(path):
        shutil.copy("/bin/sleep", path)
        os.chmod(path, 0o755)
    proc = subprocess.Popen([path, "60"])
    CHILDREN.append(proc)
    time.sleep(0.2)
    return proc


def alive(proc):
    return proc.poll() is None


def reset_shutdown():
    lora_trainer._SHUTDOWN_EVENT.clear()
    agent_server.SHUTTING_DOWN.clear()


class FakeCap(object):
    def __init__(self):
        self.released = 0

    def release(self):
        self.released += 1


def main():
    weight_index.ensure_index()

    # ---- cancel_all_processes stops tracked + stray trainer/embed processes and llama-server
    reset_shutdown()
    job_run = lora_trainer.new_job("general", "fix_model")
    lora_trainer.update_job(job_run, state="running")
    job_q = lora_trainer.new_job("general", "auto_incremental")
    job_done = lora_trainer.new_job("general", "fix_model")
    lora_trainer.update_job(job_done, state="done")

    tracked_trainer = spawn_named("tx1-lora-train")
    lora_trainer.track_process(tracked_trainer, "trainer")
    stray_trainer = spawn_named("tx1-lora-train")
    stray_embed = spawn_named("tx1-img-embed")
    tracked_embed = spawn_named("tx1-img-embed")
    lora_trainer.track_process(tracked_embed, "embed")

    llama = subprocess.Popen(["sleep", "60"])
    CHILDREN.append(llama)
    with open(lora_trainer.SERVER_PID_FILE, "w") as f:
        f.write(str(llama.pid))

    t0 = time.time()
    summary = lora_trainer.cancel_all_processes(stop_llama=True)
    elapsed = time.time() - t0
    time.sleep(0.3)

    check("shutdown flag set", lora_trainer.shutdown_requested())
    check("running job canceled", job_run.get("state") == "canceled", job_run)
    check("queued job canceled", job_q.get("state") == "canceled", job_q)
    check("finished job left alone", job_done.get("state") == "done", job_done)
    lora_trainer.update_job(job_run, state="error", message="Training failed: x")
    check("canceled job not overwritten later", job_run.get("state") == "canceled", job_run)
    check("tracked trainer stopped", not alive(tracked_trainer))
    check("stray trainer stopped via /proc", not alive(stray_trainer))
    check("tracked embed stopped", not alive(tracked_embed))
    check("stray embed stopped via /proc", not alive(stray_embed))
    check("llama-server stopped", not alive(llama))
    check("summary lists trainer pids", tracked_trainer.pid in summary["trainer_pids"] and stray_trainer.pid in summary["trainer_pids"], summary)
    check("summary lists embed pids", tracked_embed.pid in summary["embed_pids"] and stray_embed.pid in summary["embed_pids"], summary)
    check("summary lists llama pids", llama.pid in summary["llama_pids"], summary)
    check("summary lists canceled jobs", job_run["job_id"] in summary["canceled_jobs"], summary)
    check("pid file removed", not os.path.exists(lora_trainer.SERVER_PID_FILE))
    check("cancel returns promptly for well-behaved processes", elapsed < 4.0, elapsed)
    check("training not busy after cancel", not lora_trainer.training_busy())

    # ---- SIGKILL fallback for a process that ignores SIGTERM
    reset_shutdown()
    ign = subprocess.Popen([sys.executable, "-c",
                            "import signal,time\nsignal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)"])
    CHILDREN.append(ign)
    time.sleep(0.3)
    lora_trainer.track_process(ign, "trainer")
    t0 = time.time()
    summary2 = lora_trainer.cancel_all_processes(stop_llama=False)
    time.sleep(0.3)
    check("SIGTERM-ignoring trainer killed", not alive(ign), ign.poll())
    check("stubborn kill waited about 1.5s", 1.3 <= time.time() - t0 < 4.0, time.time() - t0)
    check("stop_llama=False leaves llama list empty", summary2["llama_pids"] == [], summary2)
    lora_trainer.untrack_process(ign, "trainer")

    # ---- run_training aborts when shutdown was requested
    reset_shutdown()
    lora_trainer._SHUTDOWN_EVENT.set()
    res = lora_trainer.run_training("general", pairs=[{"prompt": "a", "reply": "b"}])
    check("run_training returns canceled after shutdown", res.get("canceled") is True and not res.get("ok"), res)
    rr = lora_trainer.restart_llama_server(timeout=1)
    check("restart_llama_server skipped after shutdown", rr.get("restarted") is False and "shutting down" in rr.get("detail", ""), rr)
    check("auto train not started after shutdown", lora_trainer.maybe_auto_train("general") is None)
    reset_shutdown()

    # ---- camera release
    vs = vision_detector.VisionSystem()
    cap = FakeCap()
    vs._cap = cap
    vs.running = True
    vs.stop()
    check("VisionSystem.stop releases camera", cap.released == 1, cap.released)
    check("VisionSystem.stop clears running", vs.running is False)
    vs._release_cap(cap)
    check("camera not double released", cap.released == 1, cap.released)

    vs2 = vision_detector.VisionSystem()
    vs2._open_camera = lambda: (None, None, None)
    vs2.start()
    time.sleep(0.3)
    t0 = time.time()
    vs2.stop()
    check("stop wakes capture loop retry wait", time.time() - t0 < 1.5, time.time() - t0)
    check("capture thread exited", not any(t.is_alive() for t in vs2._threads))

    # ---- POST /api/shutdown
    calls = {"exit": 0}
    fake_vs = vision_detector.VisionSystem()
    fake_cap = FakeCap()
    fake_vs._cap = fake_cap
    agent_server.VISION = fake_vs
    orig_sched = agent_server.schedule_exit

    def fake_schedule(server, delay=0.35):
        calls["exit"] += 1
        return orig_sched(server, delay)

    agent_server.schedule_exit = fake_schedule
    reset_shutdown()
    job_http = lora_trainer.new_job("general", "web_learn")
    lora_trainer.update_job(job_http, state="running")
    http_trainer = spawn_named("tx1-lora-train")
    http_llama = subprocess.Popen(["sleep", "60"])
    CHILDREN.append(http_llama)
    with open(lora_trainer.SERVER_PID_FILE, "w") as f:
        f.write(str(http_llama.pid))

    server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
    agent_server.SERVER = server
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever)
    th.daemon = True
    th.start()
    import urllib.request
    try:
        req = urllib.request.Request("http://127.0.0.1:%d/api/shutdown" % port, data=b"{}",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            code = resp.getcode()
            body = json.loads(resp.read().decode("utf-8"))
        time.sleep(0.6)
        check("shutdown returns 200", code == 200, code)
        check("shutdown ok true", body.get("ok") is True, body)
        check("shutdown message", body.get("message") == "Agent, llama-server, and background training stopped.", body)
        stopped = body.get("stopped") or {}
        check("shutdown stopped trainer", http_trainer.pid in stopped.get("trainer_pids", []) and not alive(http_trainer), stopped)
        check("shutdown stopped llama", http_llama.pid in stopped.get("llama_pids", []) and not alive(http_llama), stopped)
        check("shutdown released camera", fake_cap.released == 1 and stopped.get("camera_released") is True, (fake_cap.released, stopped))
        check("shutdown canceled running job", job_http.get("state") == "canceled", job_http)
        check("shutdown scheduled exit", calls["exit"] == 1, calls)
        check("server still serving in test mode", th.is_alive())
        with urllib.request.urlopen("http://127.0.0.1:%d/api/train/status" % port, timeout=5) as resp:
            check("server responds after test-mode shutdown", resp.getcode() == 200)
    finally:
        server.shutdown()
        server.server_close()
        agent_server.schedule_exit = orig_sched

    check("schedule_exit no-op under AGENT_TEST_NO_EXIT", orig_sched(None) is False)

    # ---- UI
    html = agent_server.HTML
    head = html.split('<header id="topBar">', 1)[1].split("</header>", 1)[0] if '<header id="topBar">' in html else ""
    check("UI Exit button in persistent top bar", 'id="exitBtn"' in head and ">Exit<" in head
          and html.count('id="exitBtn"') == 1, head)
    check("UI Exit styled as danger", "button.exit" in html)
    check("UI Exit asks confirmation", "window.confirm('Stop the agent, llama-server, and any running training?')" in html)
    check("UI Exit posts /api/shutdown", "'/api/shutdown'" in html and "method: 'POST'" in html)
    check("UI stopped banner", "Agent stopped — safe to close this tab." in html)
    check("UI stops status polling", "clearInterval(refreshTimer)" in html)
    check("UI disables controls", "controls[i].disabled = true" in html)
    check("UI stops camera stream", "cam.removeAttribute('src')" in html)

    # ---- Shut down TX1: a real agent process with a stand-in sudo
    fake = os.path.join(TMP_ROOT, "bin")
    os.makedirs(fake)
    with open(os.path.join(fake, "sudo"), "w") as f:
        f.write("#!/bin/bash\n[ -e %s/nosudo ] && exit 1\nprintf '%%s ' \"$@\" >> %s/sudo.log\n" % (TMP_ROOT, TMP_ROOT))
    os.chmod(os.path.join(fake, "sudo"), 0o755)
    open(os.path.join(TMP_ROOT, "nosudo"), "w").close()
    env = dict(os.environ, PATH=fake + ":" + os.environ["PATH"], AGENT_WEIGHTS_ROOT=os.path.join(TMP_ROOT, "power"))
    env.pop("AGENT_TEST_NO_EXIT")
    code = ("import agent_server as a; s = a.ThreadingHTTPServer(('127.0.0.1', 0), a.Handler); a.SERVER = s\n"
            "print(s.server_address[1], flush=True); s.serve_forever(); import time; time.sleep(9)")
    def begin():
        child = subprocess.Popen([sys.executable, "-c", code], cwd=HERE, env=env, stdout=subprocess.PIPE)
        CHILDREN.append(child)
        return child, "http://127.0.0.1:%d/api/" % int(child.stdout.readline())

    def power(what="poweroff", kind="application/json"):
        req = urllib.request.Request(url + what, data=b"{}", headers={"Content-Type": kind})
        try:
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            return json.loads(e.read().decode("utf-8"))

    child, url = begin()
    res = power()
    check("poweroff without passwordless sudo says what to do", not res["ok"] and "sudo poweroff" in res["error"] and child.poll() is None, res)
    os.remove(os.path.join(TMP_ROOT, "nosudo"))
    check("a form from another site can't do it", not power(kind="text/plain")["ok"] and not power("reboot", "text/plain")["ok"] and child.poll() is None)
    res = power("restart")
    check("Restart robot needs run.sh, which starts him again", not res["ok"] and "run.sh" in res["error"] and child.poll() is None, res)
    check("poweroff accepted", power()["ok"])
    try:
        rc = child.wait(15)
    except subprocess.TimeoutExpired:
        rc = None
    with open(os.path.join(TMP_ROOT, "sudo.log")) as f:
        said = f.read()
    check("the agent ends cleanly, then the TX1 is switched off", rc == 0 and said.count("-n systemctl poweroff") == 1, (rc, said))
    child, url = begin()
    res = power("reboot")
    check("reboot accepted, and it says whether he starts by himself", res["ok"] and res["autostart"] in (True, False), res)
    try:
        rc = child.wait(15)
    except subprocess.TimeoutExpired:
        rc = None
    with open(os.path.join(TMP_ROOT, "sudo.log")) as f:
        said = f.read()
    check("the agent ends cleanly, then the TX1 restarts", rc == 0 and said.count("-n systemctl reboot") == 1 and said.count("poweroff") == 1, (rc, said))

    # as the service: it leaves word instead of using sudo
    code = "import update; update.service_can_power = lambda: True; update.can_sudo = lambda: False; " + code
    child, url = begin()
    ok = power("poweroff")["ok"]
    try:
        rc = child.wait(15)
    except subprocess.TimeoutExpired:
        rc = None
    word = os.path.join(TMP_ROOT, "power", "power")
    with open(os.path.join(TMP_ROOT, "sudo.log")) as f:
        same = f.read() == said
    check("the service gets the word, without sudo", ok and rc == 0 and open(word).read() == "poweroff" and same)

    # ---- syntax
    for fn in ("agent_server.py", "lora_trainer.py", "vision_detector.py", "web_trainer.py",
               "test_shutdown.py"):
        try:
            ast.parse(open(os.path.join(HERE, fn)).read(), filename=fn, feature_version=(3, 6))
            ok = True
            err = ""
        except SyntaxError as e:
            ok = False
            err = str(e)
        check("Python 3.6 syntax %s" % fn, ok, err)
    for fn in ("start_agent.sh", "run.sh"):
        rc = subprocess.call(["bash", "-n", os.path.join(HERE, fn)])
        check("bash -n %s" % fn, rc == 0, rc)
    start = open(os.path.join(HERE, "start_agent.sh")).read()
    check("start_agent propagates agent exit code", 'exit "$AGENT_STATUS"' in start)
    check("start_agent cleans trainer leftovers", "pkill -TERM -x tx1-lora-train" in start)

    for proc in CHILDREN:
        if proc.poll() is None:
            try:
                proc.kill()
            except OSError:
                pass
    shutil.rmtree(TMP_ROOT, ignore_errors=True)
    print("%d passed, %d failed" % (PASSED, FAILED))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
