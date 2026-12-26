#!/usr/bin/env python3
"""drive_recorder.py: what is recorded, the lessons made from it, and the training queue. No hardware."""
import json
import os
import shutil
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="drive-rec-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import agent_router
import drive_recorder as dr
import lora_trainer
import robot_language
import robot_service
import web_trainer
import weight_index

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


def wait(test, timeout=5.0):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


# ---- who is driving
svc = robot_service.RobotService(base_factory=None, find_port=lambda: None)
svc._base = object()


def stat(**kw):
    svc._stat = dict({"fw": 4, "autonomy": 1, "connected": 1, "source": "usb", "x": 0, "y": 0, "dial": 7}, **kw)
    svc._stat_at = time.monotonic()
    return svc.human_control()


check("nobody driving", stat() is None)
c = stat(source="xbox", x=80, y=-5, rh=0, rv=0)
check("Xbox driving and arms", (c["by"], c["x"], c["y"], c["dial"], c["left"], c["right"]) == ("xbox", 80, -5, 7, -1.01, 1.01), c)
check("joystick", stat(source="joy", x=0, y=50, rh=0)["left"] == 0.0)
check("E-stop is not driving", stat(source="xbox", x=80, estop=1) is None)
stat()
svc.run_plan([{"say": "a", "seconds": 5, "speed": None, "forward": 1.0, "turn": 0.0, "left": None, "right": None}])
check("the agent's own plan is not recorded", stat(x=100) is None and svc.agent_moving())
svc.move(0.5, 0, 1)
c = stat(x=100)
check("web takeover is recorded as such", (c["by"], c["x"], c["took_over"]) == ("web", 50, True), c)

# ---- words
row = lambda **k: dict({"x": 0, "y": 0, "dial": 14, "left": 0, "right": 0}, **k)
for r, want in ((row(x=100), "drive forward at 100%"), (row(x=-60, y=20, dial=7), "drive backward at 25%"),
                (row(x=20, y=-90), "turn left at 100%"), (row(left=-0.5), "move left arm up at 50%"),
                (row(right=1.01), "move right arm up at 100%"), (row(x=5), "wait"), (row(x=100, dial=0), "drive forward at 25%")):
    w = dr.move_words(r)
    check("words: %s" % want, w == want, w)
    check("Twisty can run it: %s" % want, robot_language._plan(w + " for 1 seconds") is not None)
many = [("f%d" % i, "a") for i in range(100)] + [("g%d" % i, "b") for i in range(3)] + [("h%d" % i, "c") for i in range(20)]
got = dr.pick_lessons(many, 24)
n = [sum(1 for _, r in got if r == k) for k in "abc"]
check("lessons are balanced", len(got) == 24 and n[1] == 3 and n[2] >= 10 and len(set(got)) == 24, n)

# ---- recording
now = {"c": None, "jpg": b"\xff\xd8frame"}
dr.TAIL_S = 0.5
trained, encoded = [], []
lora_trainer.trainer_binary = lora_trainer.img_embed_binary = lambda: "/bin/true"
outcome = {"res": {"ok": True, "loss_start": 1, "loss_end": 0.5}}


def fake_encode(path, out_path=None, timeout=120, job=None):
    encoded.append(path)
    with open(out_path, "wb") as f:
        f.write(b"\0" * 16)
    return {"ok": True, "out": out_path}


def fake_train(index_id, pairs=None, hparams=None, job=None, reason=""):
    trained.append((index_id, list(pairs)))
    if "hook" in outcome:
        outcome.pop("hook")(job)
    return dict(outcome["res"])


# The real encoder call first, with a program that closes its output before it exits: Python 3.6
# cannot ask such a program for its output twice.
slow = os.path.join(TMP, "encoder")
with open(slow, "w") as f:
    f.write("#!%s\nimport os, sys, time\nopen(sys.argv[sys.argv.index('--out') + 1], 'w').write('x')\n"
            "print('{\"n_tokens\": 64}')\nsys.stdout.flush()\nif 'bad' in sys.argv[sys.argv.index('--image') + 1]:\n"
            "    os.write(2, b'no such model')\n    os._exit(3)\nos.close(1)\nos.close(2)\ntime.sleep(0.8)\n" % sys.executable)
os.chmod(slow, 0o755)
real = (lora_trainer.img_embed_binary, lora_trainer.base_model_path, lora_trainer.mmproj_path)
lora_trainer.img_embed_binary = lora_trainer.base_model_path = lora_trainer.mmproj_path = lambda: slow
for name in ("good.jpg", "bad.jpg"):
    open(os.path.join(TMP, name), "w").close()
res = web_trainer.encode_image_embedding(os.path.join(TMP, "good.jpg"))
check("an encoder that exits slowly is no failure", res["ok"] and res.get("n_tokens") == 64, res)
res = web_trainer.encode_image_embedding(os.path.join(TMP, "bad.jpg"))
check("a real encoder failure says why", not res["ok"] and "no such model" in res["error"], res)
res = web_trainer.encode_image_embedding(os.path.join(TMP, "good.jpg"), timeout=0.1)
check("an encoder that hangs is stopped", not res["ok"] and "timed out" in res["error"], res)
_, lora_trainer.base_model_path, lora_trainer.mmproj_path = real
web_trainer.encode_image_embedding = fake_encode
lora_trainer.run_training = fake_train
lora_trainer.background_jobs_deferred = lambda now=None: False
rec = dr.start(lambda: now["c"], lambda: now["jpg"])


def drive(seconds, **k):
    now["c"] = dict({"by": "xbox", "x": 0, "y": 0, "dial": 14, "left": 0.0, "right": 0.0, "took_over": False}, **k)
    time.sleep(seconds)


def queue_new():
    """The operator queues every new drive."""
    wait(lambda: not rec.status()["recording"], 3)
    return rec.act("queue", [d["id"] for d in rec.list() if d["state"] == "new"])


state = lambda: [d["state"] for d in reversed(rec.list())]      # oldest first
jobs = lambda: [j for j in lora_trainer._JOBS.values() if j.get("kind") == dr.KIND]
drive(0.6)
check("a resting stick starts nothing", not rec.status()["recording"] and not os.listdir(dr.SESSIONS))
drive(1.3, x=100)
check("driving records", rec.status()["recording"])
drive(1.3, y=-100)
now["c"] = None
check("recording ends after the drive", wait(lambda: not rec.status()["recording"], 1.5))
path = os.path.join(dr.SESSIONS, os.listdir(dr.SESSIONS)[0])
rows = dr.read_log(path)
check("about 5 rows a second, each with a frame", 12 <= len(rows) <= 18 and all(os.path.isfile(os.path.join(path, r["frame"])) for r in rows), len(rows))
check("log holds the commands", rows[1]["x"] == 100 and rows[1]["by"] == "xbox" and rows[-1]["x"] == 0, rows[1])
time.sleep(2.5)
check("nothing trains until the operator says so", not jobs() and state() == ["new"] and rec.status()["new"] == 1)
d = rec.list()[0]
check("the operator sees what is in it", d["by"] == "xbox" and d["seconds"] in (2, 3) and len(d["frames"]) == len(rows)
      and sorted(m.rsplit(" ", 2)[0] for m in d["moves"]) == ["drive forward", "turn left"], d)
check("and can look at it", rec.frame(d["id"], d["frames"][0]) == now["jpg"] and rec.frame(d["id"], "log.jsonl") is None
      and rec.frame("..", "settings.json") is None and rec.frame("../lessons", "x.jpg") is None)
check("unknown drives are refused", not rec.act("delete", [".."])["ok"] and not rec.act("queue", "x")["ok"] and os.path.isdir(dr.LESSONS))
missing, lora_trainer.trainer_binary = lora_trainer.trainer_binary, lambda: None
check("no trainer: says so and does not queue", "setup_lora_trainer" in rec.act("queue", [d["id"]])["error"] and state() == ["new"])
lora_trainer.trainer_binary = missing
rec.act("queue", [d["id"]])
check("the drive is queued and trained on", wait(lambda: jobs() and jobs()[0]["state"] == "done", 8), jobs())
idx, pairs = trained[0]
replies = [p["reply"] for p in pairs]
check("lessons match the drive", idx == "driving" and "drive forward at 100% for 1 seconds" in replies and "turn left at 100% for 1 seconds" in replies, replies)
check("lessons have their camera view", all(os.path.isfile(p["image_emb"]) and p["image_emb"].startswith(dr.LESSONS) for p in pairs))
check("the drive is marked done and kept", state() == ["trained"] and rec.status()["queued"] == 0)
check("lessons are remembered", len(lora_trainer.training_pairs("driving")) == len(pairs))

drive(0.25, x=100)
now["c"] = None
time.sleep(1.2)
check("a bump is thrown away", rec.status()["drives"] == 1 and len(os.listdir(dr.SESSIONS)) == 1)


def fix_interrupts(job):
    job.update(state="canceled", cancel_requested=True, message=dr.INTERRUPTED)


outcome["hook"] = fix_interrupts
outcome["res"] = {"ok": False, "canceled": True}
drive(1.5, x=-100)
now["c"] = None
queue_new()
wait(lambda: len(trained) == 2, 8)
n_enc = len(encoded)
outcome["res"] = {"ok": True}
check("an interrupted job is queued again", wait(lambda: len(trained) == 3 and not rec.queued(), 8), (len(trained), rec.queued()))
check("frames are not encoded twice", len(encoded) == n_enc)
check("earlier lessons are repeated", any(p["reply"].startswith("turn left") for p in trained[2][1])
      and any(p["reply"].startswith("drive backward") for p in trained[2][1]))


def user_cancels(job):
    job.update(state="canceled", cancel_requested=True, message="Training canceled")


outcome["hook"] = user_cancels
outcome["res"] = {"ok": False, "canceled": True}
drive(1.0, left=1.0)
now["c"] = None
queue_new()
wait(lambda: len(trained) == 4, 8)
time.sleep(3)
check("a job you cancel stays canceled", len(trained) == 4 and state() == ["trained", "trained", "new"], state())
outcome["res"] = {"ok": True}
drive(1.0, right=1.0)
now["c"] = None
queue_new()
check("its drive can be queued again, with others", wait(lambda: len(trained) == 5 and not rec.queued(), 8)
      and any("left arm down" in p["reply"] for p in trained[4][1]))

outcome["hook"] = lambda job: busy.append(rec.act("delete", [rec.list()[0]["id"]]))
busy = []
outcome["res"] = {"ok": False, "error": "out of memory"}
drive(1.0, y=100)
now["c"] = None
queue_new()
check("a failed job gives the drive back, with the reason", wait(lambda: "out of memory" in rec.status()["note"], 8) and state()[-1] == "new")
check("a drive can't be deleted while it trains", busy and not busy[0]["ok"], busy)
outcome["res"] = {"ok": True}
hold, lora_trainer.queue_held = lora_trainer.queue_held, lambda: True
queue_new()
check("taken out of the queue", state()[-1] == "queued" and rec.act("unqueue", [rec.list()[0]["id"]])["ok"] and state()[-1] == "new")
lora_trainer.queue_held = hold
time.sleep(2.5)
check("and not trained on", len(trained) == 6, len(trained))
first = rec.list()[-1]["id"]
n = len(lora_trainer.training_pairs("driving"))
check("deleting removes the drive and its lessons", rec.act("delete", [first])["ok"] and first not in os.listdir(dr.SESSIONS)
      and not [f for f in os.listdir(dr.LESSONS) if f.startswith(first + "_")] and len(lora_trainer.training_pairs("driving")) < n)

spec = lora_trainer.job_to_spec(jobs()[-1])
check("a queued job survives a restart", lora_trainer.rebuild_persisted_job(spec) is not None)
check("turning it off stops recording", rec.set_on(False)["ok"] and (drive(0.8, x=100) or not rec.status()["recording"]))
check("the setting is remembered", not dr.DriveRecorder(None, None).on)
rec.set_on(True)
now["jpg"] = None
drive(1.0, x=100)
now["c"] = None
check("no camera is reported", wait(lambda: "no camera frames" in rec.status()["note"], 3), rec.status())
now["jpg"] = b"x" * 300000
dr.MAX_MB = 1
before = sorted(os.listdir(dr.SESSIONS))
drive(1.4, x=100)
now["c"] = None
wait(lambda: not rec.status()["recording"], 2)
time.sleep(0.3)
check("oldest drives go first when full", before[0] not in os.listdir(dr.SESSIONS) and rec.status()["mb"] <= 1, os.listdir(dr.SESSIONS))

# ---- routing
check("chat is never routed to driving", "driving" not in agent_router._catalog_text()
      and agent_router._parse_route_json('{"index": "driving"}') is None)
check("the driving index is protected", weight_index.is_protected_index("driving"))
dr.stop()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
