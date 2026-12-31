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
svc.run_plan([{"say": "a", "seconds": 5, "dial": None, "forward": 1.0, "turn": 0.0, "left": None, "right": None}])
check("the agent's own plan is not recorded", stat(x=100) is None and svc.agent_moving())
svc.move(0.5, 0, 1)
c = stat(x=100)
check("web takeover is recorded as such", (c["by"], c["x"], c["took_over"]) == ("web", 50, True), c)

check("driving from the page makes training wait", svc.driven_by_page())
svc.halt()
svc.move(0.5, 0, 1, by="the page's direct line")
check("over the direct line as well", svc.driven_by_page())
svc.halt()
stat(source="xbox", x=80)
check("the Xbox doesn't", not svc.driven_by_page() and svc.others_moving() == "xbox")
stat(source="joy", y=50)
check("nor the joystick", not svc.driven_by_page() and svc.others_moving() == "joy")

# ---- words
row = lambda **k: dict({"x": 0, "y": 0, "dial": 14, "left": 0, "right": 0}, **k)
for r, want in ((row(x=100), "drive forward with 100% stick"), (row(x=-60, y=20, dial=7), "drive backward bearing right with 50% stick"),
                (row(x=20, y=-90), "turn left with 100% stick"), (row(left=-0.5), "move left arm up at 50%"), (row(x=80, y=-30, dial=3), "drive forward bearing left with 75% stick"),
                (row(x=90, y=12), "drive forward with 100% stick"), (row(right=1.01), "move right arm up at 100%"), (row(x=5), "wait"),
                (row(x=100, dial=1), "drive forward with 100% stick"), (row(x=80, y=20, pull=-0.25), "drive forward with 75% stick")):
    w = dr.move_words(r)
    check("words: %s" % want, w == want, w)
    check("Twisty can run it: %s" % want, robot_language._plan(w + " for 1 seconds") is not None)
for w in dr.WAYS:
    p = robot_language._plan(w + " with 50% stick for 1 seconds")
    check("the same way back: " + w, p and len(p) == 1 and dr.kind(dr.stick_words(p[0]["forward"], p[0]["turn"])) == w and p[0]["dial"] is None and max(abs(p[0]["forward"]), abs(p[0]["turn"])) == 0.5, p)
check("next to each other around the stick", dr.near("drive forward", "drive forward bearing left") and dr.near("wait", "wait") and not dr.near("drive forward", "turn left")
      and not dr.near("wait", "drive forward") and not dr.near("drive forward", "drive backward") and not dr.near(None, "wait"))
second = lambda *xy: [dict(row(x=x, y=y), t=i * 0.2) for i, (x, y) in enumerate(xy)]
check("a second of small corrections is one curve", dr.main_move(second((90, 0), (90, 40), (80, 50), (90, 30), (90, 20)), 0) == "drive forward bearing right with 100% stick")
check("forward, then back is not something in between", dr.kind(dr.main_move(second((90, 0), (90, 0), (90, 0), (-90, 0), (-90, 0)), 0)) in ("drive forward", "drive backward"))
check("mostly let go: wait", dr.main_move(second((90, 0), (0, 0), (0, 0), (0, 0)), 0) == "wait")
many = [("f%d" % i, "a") for i in range(100)] + [("g%d" % i, "b") for i in range(3)] + [("h%d" % i, "c") for i in range(20)]
got = dr.pick_lessons(many, 24)
n = [sum(1 for _, r in got if r == k) for k in "abc"]
check("lessons are balanced", len(got) == 24 and n[1] == 3 and n[2] >= 10 and len(set(got)) == 24, n)

# ---- recording
now = {"c": None, "jpg": b"\xff\xd8frame"}
import math


class Place(object):
    """Where he gets to, if the wheels do what the stick says."""
    x = y = h = 0.0

    def __call__(self):
        c = now["c"] or {}
        self.h += .0008 * c.get("y", 0)
        self.x, self.y = self.x + .001 * c.get("x", 0) * math.sin(self.h), self.y + .001 * c.get("x", 0) * math.cos(self.h)
        return {"odo": [self.x, self.y, self.h], "saw": "wt"}


dr.TAIL_S = 0.5
dr.TEST_EVERY = 1000        # the held-out drives have their own part below
trained, encoded = [], []
lora_trainer.trainer_binary = lora_trainer.img_embed_binary = lambda: "/bin/true"
outcome = {"res": {"ok": True, "loss_start": 1, "loss_end": 0.5}}


def fake_encode(path, out_path=None, timeout=120, job=None):
    encoded.append(path)
    with open(out_path, "wb") as f:
        f.write(b"\1" * (4 * lora_trainer.EMB_WIDTH))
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
check("and may be tried again", res.get("later"))
with open(slow, "w") as f:
    f.write("#!%s\nimport os\nos.write(2, b\"print_info: EOG token = 2 '<|im_end|>'\\n\")\nos.kill(os.getpid(), 9)\n" % sys.executable)
res = web_trainer.encode_image_embedding(os.path.join(TMP, "good.jpg"))
check("an encoder that was killed: said in words, and may be tried again", res.get("later") and "signal 9" in res["error"] and "free RAM" in res["error"] and "EOG" not in res["error"], res)
with open(slow, "w") as f:
    f.write("#!%s\nimport os\nos.write(2, b'tx1-img-embed error: invalid n_embd from base model')\nos._exit(1)\n" % sys.executable)
res = web_trainer.encode_image_embedding(os.path.join(TMP, "good.jpg"))
check("the old encoder: he says what to do", not res["ok"] and "rebuild" in res["error"], res)
with open(slow, "w") as f:
    f.write("#!%s\nimport os, time\nopen('%s/runs', 'a').write('%%d\\n' %% os.nice(0))\n\n" % (sys.executable, TMP))
web_trainer.encode_image_embedding(os.path.join(TMP, "good.jpg"))
check("the encoder is last in line for the processor", open(TMP + "/runs").read().split() == ["19"])
here, calls = lora_trainer.HERE, []
lora_trainer.HERE = os.path.join(TMP, "code")
os.makedirs(os.path.join(lora_trainer.HERE, "lora"))
for name in ("tx1_lora_train.cpp", "tx1_img_embed.cpp"):
    open(os.path.join(lora_trainer.HERE, "lora", name), "w").close()
with open(os.path.join(lora_trainer.HERE, "setup_lora_trainer.sh"), "w") as f:
    f.write("echo x >> %s/builds; cat $(dirname $0)/lora/*_train.cpp $(dirname $0)/lora/*_embed.cpp | sha256sum | cut -d' ' -f1 > $(dirname $0)/lora/.built\n" % TMP)
builds = lambda: len(open(TMP + "/builds").readlines()) if os.path.isfile(TMP + "/builds") else 0
kept_bin, lora_trainer.img_embed_binary = lora_trainer.img_embed_binary, lambda: os.path.join(lora_trainer.HERE, "lora", "tx1-img-embed")
seen = []
for step in range(4):
    if step == 3:
        with open(os.path.join(lora_trainer.HERE, "lora", "tx1_img_embed.cpp"), "w") as f:
            f.write("new")
    lora_trainer._REBUILT[0] = step == 1        # step 1: still the same start
    lora_trainer.rebuild_if_changed({"id": "x"})
    seen.append(builds())
check("a changed trainer is built by itself, and only then", seen == [1, 1, 1, 2], seen)
lora_trainer.HERE, lora_trainer.img_embed_binary, lora_trainer._REBUILT[0] = here, kept_bin, True
_, lora_trainer.base_model_path, lora_trainer.mmproj_path = real
web_trainer.encode_image_embedding = fake_encode
lora_trainer.run_training = fake_train
lora_trainer.background_jobs_deferred = lambda now=None: False
rec = dr.start(lambda: now["c"], lambda: now["jpg"])
rec.sensors = Place()
rec.cameras = {"front": lambda: b"\xff\xd8ahead", "back": lambda: None}


def drive(seconds, **k):
    now["c"] = dict({"by": "xbox", "x": 0, "y": 0, "dial": 14, "left": 0.0, "right": 0.0, "took_over": False}, **k)
    time.sleep(seconds)


def queue_new():
    """The operator queues every new drive."""
    wait(lambda: not rec.status()["recording"], 3)
    return rec.act("queue", [d["id"] for d in rec.list() if d["state"] == "new"])


state = lambda: [d["state"] for d in reversed(rec.list())]      # oldest first
jobs = lambda: [j for j in lora_trainer._JOBS.values() if j.get("kind") == dr.KIND]
drive(1.4)
check("a resting stick starts nothing", not rec.status()["recording"] and not os.listdir(dr.SESSIONS))
drive(2.6, x=100)
check("driving records", rec.status()["recording"])
drive(2.6, y=-100)
now["c"] = None
check("recording ends after the drive", wait(lambda: not rec.status()["recording"], 1.5))
path = os.path.join(dr.SESSIONS, os.listdir(dr.SESSIONS)[0])
rows = dr.read_log(path)
check("about 5 rows a second, each with a frame", 24 <= len(rows) <= 37 and all(os.path.isfile(os.path.join(path, r["frame"])) for r in rows), len(rows))
check("the second before he set off is there too", rows[0]["x"] == 0 and rows[0]["t"] == 0 and 0.8 <= next(r["t"] for r in rows if r["x"]) <= 1.4, rows[:8])
check("log holds the commands", rows[8]["x"] == 100 and rows[8]["by"] == "xbox" and rows[-1]["x"] == 0, rows[1])
time.sleep(2.5)
check("nothing trains until the operator says so", not jobs() and state() == ["new"] and rec.status()["new"] == 1)
d = rec.list()[0]
check("the operator sees what is in it", d["by"] == "xbox" and d["seconds"] in (5, 6, 7) and len(d["frames"]) == len(rows)
      and sorted(m.rsplit(" ", 2)[0] for m in d["moves"]) == ["drive forward", "turn left"], d)
check("the front camera is in each other row, and what isn't there is left out", len(rows) * .4 < sum("front" in r for r in rows) < len(rows) * .6 and not any("back" in r or "pics" in r for r in rows)
      and open(os.path.join(path, [r for r in rows if "front" in r][0]["front"]), "rb").read() == b"\xff\xd8ahead" and d["has"] == ["front camera", "floor camera"] and d["moments"] > 2, d)
said = rec.rows(d["id"])
check("and what each sensor said at every picture", len(said) == len(rows) and {"front", "floor", "odo"} <= set(said[d["frames"][9]]) and rec.rows("..") is None, said.get(d["frames"][9]))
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
check("lessons match the drive", idx == "driving" and "drive forward with 100% stick for 1 seconds" in replies and "turn left with 100% stick for 1 seconds" in replies, replies)
check("lessons show the front and the floor, and say where to", all([f.endswith("-front.emb.bin") for f in p["image_embs"]] in ([True, False], [False]) and "The place to be in" in p["prompt"]
      and all(os.path.isfile(f) and f.startswith(dr.LESSONS) for f in p["image_embs"]) for p in pairs))
at = dict((r["frame"], r["t"]) for r in rows)
gaps = [[at[a] - at[b] for a, b in zip(v[1:], v)] for v in (dr.views(rows, r["t"]) for r in rows if r["t"] >= 1.2) if v]
check("at the start the first view stands in", dr.views(rows, 0.0) == [rows[0]["frame"]] * 3)
check("the views are half a second apart", gaps and all(0.2 <= g <= 0.8 for v in gaps for g in v), gaps)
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
drive(2.6, x=-100)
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
drive(2.4, y=80, left=1.0)
now["c"] = None
queue_new()
wait(lambda: len(trained) == 4, 8)
time.sleep(3)
check("a job you cancel stays canceled", len(trained) == 4 and state() == ["trained", "trained", "new"], state())
outcome["res"] = {"ok": True}
drive(2.4, y=-80, right=1.0)
now["c"] = None
queue_new()
check("its drive can be queued again, with others", wait(lambda: len(trained) == 5 and not rec.queued(), 8)
      and not any("arm" in p["reply"] for p in trained[4][1]))

outcome["hook"] = lambda job: busy.append(rec.act("delete", [rec.list()[0]["id"]]))
busy = []
outcome["res"] = {"ok": False, "error": "out of memory"}
drive(2.4, y=100)
now["c"] = None
queue_new()
check("a failed job gives the drive back, with the reason", wait(lambda: "out of memory" in rec.status()["note"], 8) and state()[-1] == "new")
h = lora_trainer.history()
check("every job leaves its result", h[0]["outcome"] == "failed" and "out of memory" in h[0]["text"] and h[0]["package"] and "trained" in [x["outcome"] for x in h], h[:2])
check("a drive can't be deleted while it trains", busy and not busy[0]["ok"], busy)
kept, dr.MEMORY_WAIT_S, tries = web_trainer.encode_image_embedding, 0, []
web_trainer.encode_image_embedding = lambda *a, **k: tries.append(1) or {"ok": False, "later": True, "error": "memory ran out"}
drive(2.6, x=-100)
now["c"] = None
queue_new()
check("no memory: the drive stays queued, and he waits before he tries again", wait(lambda: "stay in the queue" in rec.status()["note"], 8) and state()[-1] == "queued"
      and rec._want and rec._later > time.monotonic() + 300 and len(tries) == 2, (rec.status()["note"], state(), len(tries)))
for n in range(2):
    rec._later = 0
    wait(lambda: len(tries) == 4 + 2 * n, 8)
check("but not for ever", wait(lambda: "no longer queued" in rec.status()["note"], 8) and state()[-1] == "new" and len(tries) == 6, (rec.status()["note"], state(), len(tries)))
tries[:] = []
web_trainer.encode_image_embedding = lambda *a, **k: tries.append(1) or {"ok": False, "error": "broken"}
rec._later = 0
rec.act("queue", [rec.list()[0]["id"]])
check("an encoder that fails on every picture: found out soon, and the drive stays queued", wait(lambda: "encoder does not work: broken" in rec.status()["note"], 8) and len(tries) == 3 and state()[-1] == "queued", (rec.status()["note"], len(tries)))
rec.act("unqueue", [rec.list()[0]["id"]])
rec._result(rec._paths()[-1], "Not trained: could not encode any camera frame: tx1-img-embed error: invalid n_embd from base model")
rec._settings.pop("encoder_fixed", None)
rec._queue_again()
check("drives dropped by that fault are queued again, once", state()[-1] == "queued")
rec.act("unqueue", [rec.list()[0]["id"]])
rec._queue_again()
check("and only once", state()[-1] == "new")
web_trainer.encode_image_embedding = kept
rec._later = 0
rec.act("delete", [rec.list()[0]["id"]])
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

# ---- the recording comes before training
import motion_priority
fast, grabs = dr.DriveRecorder(lambda: {"by": "xbox", "x": 90, "y": 0, "dial": 7, "left": 0.0, "right": 0.0}, None), [0]
had, fast.on, trains, lower = fast._paths(), True, [True], []
was = lora_trainer.trains_now, lora_trainer.yield_running_trainer_to_user
lora_trainer.trains_now, lora_trainer.yield_running_trainer_to_user = lambda: trains[0], lambda: lower.append(1)


def drives(rows, every, pictures):
    """So many rows of a new drive, that many seconds apart, with a new picture at each n-th."""
    fast._close()
    motion_priority.use_over()
    t = time.monotonic()
    for i in range(rows):
        fast._grab = lambda: b"\xff\xd8%d" % (i // pictures)
        fast._tick(t + i * every)
    return motion_priority.in_use()


check("pictures come in time: he trains on while the Xbox drives him", not drives(60, 0.2, 1))
check("but the trainer gets only what is left of the processor", len(lower) >= 3, lower)
check("rows come late: training waits", drives(40, 0.4, 1))
check("the camera is late: training waits", drives(40, 0.2, 3))
trains[0] = False
check("nothing trains: nothing to wait for", not drives(40, 0.4, 1))
fast._close()
motion_priority.use_over()
lora_trainer.trains_now, lora_trainer.yield_running_trainer_to_user = was
for p in [p for p in fast._paths() if p not in had]:
    shutil.rmtree(p)
rec.set_on(True)
now["jpg"], ahead = None, rec.cameras
rec.cameras = {}
had = os.listdir(dr.SESSIONS)
rec._why_dark = lambda: "The USB camera is not connected"
drive(1.0, x=100)
check("no picture from the camera: said while he is driven, with the reason", rec.status()["blind"] and "The USB camera is not connected" in rec.status()["note"], rec.status())
check("and no drive is saved that nothing can be learned from", os.listdir(dr.SESSIONS) == had and not rec.status()["recording"])
now["jpg"] = b"x" * 300000
check("the camera comes back during the drive: it is recorded from there", wait(lambda: rec.status()["recording"], 2) and not rec.status()["blind"] and rec.status()["note"] == "", rec.status())
drive(1.0, x=100)
now["c"] = None
check("with pictures", wait(lambda: not rec.status()["recording"], 4) and rec.list()[0]["frames"])
dr.MAX_MB = 1
rec.cameras = {}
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

# ---- tested on whole drives he never trained on
rec.stop()
for f in (dr.SESSIONS, dr.LESSONS):
    shutil.rmtree(f)
    os.makedirs(f)
dr.MAX_MB = 4000
dr.TEST_EVERY = 4
MOVES = [dict(x=100), dict(y=-100), dict(y=100), dict(x=-100)]


def made(name):
    """A drive in which the picture tells the move."""
    p = os.path.join(dr.SESSIONS, name)
    os.makedirs(p)
    with open(os.path.join(p, "log.jsonl"), "w") as f:
        odo = [0.0, 0.0, 0.0]
        for i in range(60):
            m = MOVES[i // 15]
            with open(os.path.join(p, "%05d.jpg" % i), "w") as g:
                g.write(dr.kind(dr.move_words(row(**m))))
            f.write(json.dumps(dict(row(**m), t=i * 0.2, frame="%05d.jpg" % i, by="xbox", odo=list(odo), saw="wt")) + "\n")
            odo[2] += .002 * m.get("y", 0)
            odo[0], odo[1] = odo[0] + .001 * m.get("x", 0) * math.sin(odo[2]), odo[1] + .001 * m.get("x", 0) * math.cos(odo[2])
    return p


rec = dr.DriveRecorder(lambda: None, lambda: None)
drives = [made("d%d" % i) for i in range(8)]
learn, tests = rec._split(drives[:3])
check("too few drives to test on", len(learn) == 3 and not tests)
learn, tests = rec._split(drives)
held = [p for p in drives if p not in learn]
check("two whole drives of eight are kept for tests", len(held) == 2 and 12 < len(tests) <= 24 and all(os.path.dirname(f) in held for fs, _, _ in tests for f in fs))
check("and stay so", rec._split(drives) == (learn, tests))
check("they can't be queued", not rec.act("queue", [os.path.basename(held[0])])["ok"])
knows, asked = [False], []
import judge
MOVE4 = [dr.kind(dr.move_words(row(**m))) for m in MOVES]


def model(messages, lora=None, **k):
    content = messages[1]["content"]
    asked.append([c["type"] for c in content])
    last = __import__("base64").b64decode(content[-2]["image_url"]["url"].split(",")[1]).decode()
    return (last if knows[0] else "drive forward") + " at 50% for 1 seconds"


def odds_of(tests, sure):
    return [dict((m, sure if m == t["right"] else (1 - sure) / (len(t["choices"]) - 1)) for m in t["choices"]) for t in tests]


agent_router.llama_chat = model
rebuild, lora_trainer.rebuild_if_changed = lora_trainer.rebuild_if_changed, lambda job: None
real_odds, HOW = judge.odds, {None: .25, "old": .4}
judge.plan = lambda index, tests: {"tests": tests}
judge.odds = lambda p, adapter, job=None: None if HOW[adapter] is None else odds_of(p["tests"], HOW[adapter]) if not callable(HOW[adapter]) else HOW[adapter](p["tests"])
import experts
experts.HOURS = 0
undone = []
lora_trainer.set_aside_lora = lambda i: undone.append("aside")
lora_trainer.rollback_lora = lambda i: undone.append("back")
real_current, lora_trainer.current_lora = lora_trainer.current_lora, lambda i: None
starts = []


def training(new=.9, index=None):
    def run(index_id, pairs=None, job=None, reason="", check=None, fresh=False):
        starts.append(fresh)
        trained.append((index_id, list(pairs)))
        HOW["new"] = new
        why = check("new") if check else ""
        return {"ok": False, "rejected": True, "error": "new LoRA rejected: %s" % why, "undecided": isinstance(why, judge.Undecided)} if why else {"ok": True}
    return run


lora_trainer.run_training = training()
job = lora_trainer.new_job(dr.INDEX, dr.KIND)
res = rec._train(job, drives[:6])
check("tested before and after, and kept", res["ok"] and res["kept"] and "a chance of 90%, 25% before (guessing blind: 25%)" in res["text"] and "hardly chance" in res["text"] and "in use" in res["text"], res)
check("the page can show the test beside the loss", job["exam"]["before"] == 0.25 and job["exam"]["after"] == 0.9 and job["exam"]["blind"] == 0.25, job.get("exam"))
check("nothing of the test drives is trained on", not [f for p in trained[-1][1] for f in p["image_embs"] if any(os.path.basename(h) + "_" in f for h in held)])
first = [p["image_embs"] for p in trained[-1][1]]
lora_trainer.current_lora = lambda i: "old"
had = len(weight_index.load_examples(dr.INDEX))
lora_trainer.run_training = training(.39)
res = rec._train(lora_trainer.new_job(dr.INDEX, dr.KIND), drives[:4])
now = len(weight_index.load_examples(dr.INDEX))
check("a little less: maybe worse, never used", not res["kept"] and res["outcome"] == ("rejected" if "got worse" in res["text"] else "unclear"), res)
half = lambda tests: [odds_of([t], .6 if t["block"] % 2 else .2)[0] for t in tests]


def forget():
    weight_index.rewrite_examples(dr.INDEX, [])


lora_trainer.run_training = training(half)
forget()
had = 0
res = rec._train(lora_trainer.new_job(dr.INDEX, dr.KIND), drives[:6])
check("can't tell: the old weights stay, and the lessons too", res["ok"] and not res["kept"] and res["outcome"] == "unclear" and "The difference can be chance" in res["text"] and len(weight_index.load_examples(dr.INDEX)) > had, res)
onward = lambda tests: [dict((m, .85 if m == ("drive forward" if t["right"] == "drive backward" else t["right"]) else .05) for m in t["choices"]) for t in tests]
lora_trainer.run_training = training(onward)
forget()
res = rec._train(lora_trainer.new_job(dr.INDEX, dr.KIND), drives[:6])
check("driving on where the person backed up: not used, even if the rest is better", not res["kept"] and "drive on more often where you stopped" in res["text"], res)
had = 0
lora_trainer.run_training = training(.1)
forget()
res = rec._train(lora_trainer.new_job(dr.INDEX, dr.KIND), drives[:6])
check("clearly worse: not used, and its moments are not called learned", "got worse" in res["text"] and not res["kept"] and len(weight_index.load_examples(dr.INDEX)) == had and not undone, (res, undone))
check("a test showed that he knows more than guessing", experts._of(dr.INDEX).get("proven") and not experts.still_learning(dr.INDEX))
experts._change(dr.INDEX, proven=None)
HOW["old"] = lambda tests: odds_of(tests, .25)
exam_ = rec._exam(lora_trainer.new_job(dr.INDEX, dr.KIND), rec._split([])[1], [])
check("no better than guessing: nothing is thrown out, whatever the hours", exam_ and experts.unproven(dr.INDEX) and experts.still_learning(dr.INDEX) and not experts.in_its_hours(dr.INDEX))
experts._change(dr.INDEX, proven=None)
HOW["old"] = .05
lora_trainer.run_training = training(.5)
forget()
res2 = rec._train(lora_trainer.new_job(dr.INDEX, dr.KIND), drives[:6])
check("old weights that are worse than none: he starts again from nothing", starts[-1] and not any(starts[:-1]) and "started again from nothing" in res2["text"] and res2["kept"], res2)
HOW["old"], HOW["new"] = .4, None
j = lora_trainer.new_job(dr.INDEX, dr.KIND)


def stop(job, *a, **k):
    job["pause_requested"] = True
    raise dr.Stopped()


exam, rec._exam = rec._exam, stop
rec._mark(drives[0], "TRAINED", False)
j["package"] = [os.path.basename(drives[0])]
rec._mark(drives[0], "QUEUED", True)
rec.train(j)
check("stopped while he is tested: it stays queued", rec._state(drives[0]) == "queued" and not j.get("outcome"), (rec._state(drives[0]), j))
rec._exam = exam

# ---- before he has had his hours
experts.HOURS = 10
HOW["old"] = .05
forget()
n = len(starts)
res3 = rec._train(lora_trainer.new_job(dr.INDEX, dr.KIND), drives[:6])
check("old weights are not thrown out early either", not starts[-1] and len(starts) == n + 1, res3)
check("no contest yet", not rec.contest_due())
experts.HOURS = 0
HOW["old"] = .4
back = [p for p in drives if p not in held][0]
rec._settings.pop("given_back", None)
rec._result(back, "Trained, but it made him worse, so it was not kept.")
was = [os.path.exists(os.path.join(back, m)) for m in ("QUEUED", "TRAINED")]
for m in ("QUEUED", "TRAINED"):
    rec._mark(back, m, False)
rec._give_back()
check("drives that an older version threw out are queued again", rec._state(back) == "queued" and not rec._result_of(back))
rec._mark(back, "QUEUED", False)
rec._settings.pop("mended", None)
rec._result(back, "Not trained: LoRA trainer failed (exit 2): tx1-lora-train: base /models/x.gguf")
rec._mended()
check("nor is a drive lost because of a damaged picture", rec._state(back) == "queued" and not rec._result_of(back))
rec._mark(back, "QUEUED", False)
rec._result(back, "it made him worse")
rec._give_back()
check("only once", rec._state(back) == "new")
for m, on in zip(("QUEUED", "TRAINED"), was):
    rec._mark(back, m, on)
rec._result(back, "")

# ---- new weights from nothing compete with the ones he has
bin0, lora_trainer.trainer_binary = lora_trainer.trainer_binary, lambda: "x"
for p in rec._paths():
    rec._mark(p, "QUEUED", False)
every, dr.CONTEST_EVERY = dr.CONTEST_EVERY, 5
check("not while drives wait to be trained on", not rec.contest_due())
for x in rec._jobs("queued", "running"):
    x["state"] = "done"
check("due once he has many new lessons", rec.contest_due(), len(rec._contest_lessons()))
lora_trainer.run_training = training(.8)
r = rec.contest(lora_trainer.new_job(dr.INDEX, dr.CONTEST))
check("the better ones are used", starts[-1] and r["outcome"] == "trained" and "The new ones are in use" in r["text"] and "80%, 40% before" in r["text"], r)
rec._settings["contest_wait"] = 0
check("not again before he has more", not rec.contest_due())
rec._settings["contest"] = 0
lora_trainer.run_training = training(.2)
r = rec.contest(lora_trainer.new_job(dr.INDEX, dr.CONTEST))
check("or the old ones stay", r["outcome"] == "tested" and "He keeps the old ones" in r["text"], r)
dr.CONTEST_EVERY, lora_trainer.trainer_binary = every, bin0
res = dict(res, outcome="rejected")
for p in drives[:2]:
    rec._mark(p, "TRAINED", False)
    rec._mark(p, "TEST", False)
    rec._mark(p, "QUEUED", True)
real_train, rec._train = rec._train, lambda job, s: dict(res)
job = lora_trainer.new_job(dr.INDEX, dr.KIND)
job["package"] = [os.path.basename(p) for p in drives[:2]]
rec.train(job)
check("its drives are new again, with the reason", [rec._state(p) for p in drives[:2]] == ["new", "new"] and "got worse" in rec._result_of(drives[0]) and job["outcome"] == "rejected", job)
rec._train = real_train
lora_trainer.run_training = training(.1)
rec._train(job, drives)
new = [p["image_embs"] for p in trained[-1][1]][-10:]
check("training again takes other moments", not [e for e in new if e in first])

# ---- labels
lab = made("e0")
check("a normal drive teaches moves", len(dr.session_lessons(lab)) > 5 and not dr.label_lessons(lab))
emb = rec._emb(os.path.join(lab, "00020.jpg"))
for f in (emb, emb[:-len(".emb.bin")] + ".jpg"):
    open(f, "w").close()
rec._mark(lab, "TRAINED", True)
r = rec.label("e0", "the base showed connected but the wheels didn\u2019t move")
check("your example marks the wheels as stuck", r["ok"] and r["stuck"] and dr.read_labels(lab)["stuck"], r)
check("then it teaches no moves, and earlier lessons are gone", not dr.session_lessons(lab) and not os.path.exists(emb) and rec._state(lab) == "new")
told = dr.label_lessons(lab)
check("but it teaches what happened", len(told) == 3 and all(len(f) == 3 and "connected" in t for f, t in told), told)
r = rec.label("e0", "He bumps into the chair", "00030.jpg")
told = dr.label_lessons(lab)
check("a label can be for one moment", len(told) == 4 and told[-1][0][-1].endswith("00030.jpg") and told[-1][0][0].endswith("00025.jpg"), told[-1])
info = [d for d in rec.list() if d["id"] == "e0"][0]
check("the list shows them", info["stuck"] and [l["t"] for l in info["labels"]] == [None, 6.0] and info["dial"] == 14, info["labels"])
check("wrong input is refused", not rec.label("nope", "hello")["ok"] and not rec.label("e0", "x")["ok"] and not rec.label("e0", "hello", "../x.jpg")["ok"] and not rec.label("e0", remove=9)["ok"])
lora_trainer.run_training = training()
res = rec._train(job, [lab])
got = trained[-1][1][-4:]
check("labels are trained on as answers", res["ok"] and all(p["prompt"] == dr.WHAT for p in got) and got[-1]["reply"] == "He bumps into the chair", got)
check("only once", "no new movement or labels" in rec._train(job, [lab]).get("error", ""))
rec.label("e0", remove=1)
rec.label("e0", remove=0)
check("without labels there is nothing to queue", "didn't move" in rec.act("queue", ["e0"])["error"])
rec.label("e0", stuck=False)
check("and it can be undone", len(dr.session_lessons(lab)) > 5)
for text, want in (("the chair did not move at all", True), ("he didn't hit the wall", False), ("he moved to the door", False), ("wheels never turned", True)):
    rec.label("e0", stuck=False)
    check("stuck or not: %s" % text, rec.label("e0", text).get("stuck") is want)
try:
    import cv2
    import numpy as np
except ImportError:
    print("SKIP noticing that the view doesn't change (no OpenCV)")
else:
    def view(shift, noise):
        big = np.kron(np.random.RandomState(3).randint(0, 255, (12, 40), np.uint8), np.ones((20, 20), np.uint8))
        img = big[:, shift:shift + 320].astype(int) + np.random.randint(-noise, noise + 1, (240, 320))
        return cv2.imencode(".jpg", np.clip(img, 0, 255).astype(np.uint8))[1].tobytes()

    for name, step, want in (("s0", 0, True), ("s1", 4, False)):
        p = made(name)
        for i in range(60):
            with open(os.path.join(p, "%05d.jpg" % i), "wb") as g:
                g.write(view(i * step, 12))
        check("wheels told to move, view %s" % ("stays" if want else "changes"), dr.looks_still(p) is want)
        rec._recent.clear()
        for i in range(16):
            rec._recent.append((dict(row(x=80), at=i * 0.2), view(i * step, 12)))
        rec._watch_view(3.0)
        check("noticed while driving", rec.still is want)
    rec._recent.clear()

# ---- sessions: one package for each time he is driven
for f in (dr.SESSIONS, dr.LESSONS):
    shutil.rmtree(f)
    os.makedirs(f)
for name in ("20261227-140000", "20261227-140100", "20261227-140600", "20261227-141200", "20261227-150000"):      # each lasts 12 s
    made(name)
rec = dr.DriveRecorder(lambda: None, lambda: None)
base = lambda ps: [[os.path.basename(p)[9:13] for p in g] for g in ps]
check("a long pause begins a new session", base(rec._sessions()) == [["1400", "1401", "1406"], ["1412"], ["1500"]], base(rec._sessions()))
rec._recount()
check("sessions are counted, not their parts", rec.status()["new"] == 3 and rec.status()["drives"] == 3, rec.status())
with open(os.path.join(dr.SESSIONS, "20261227-150000", "log.jsonl"), "a") as f:
    f.write('{"t": 99')
check("a log cut short by a power loss", dr.DriveRecorder(None, None)._span(os.path.join(dr.SESSIONS, "20261227-150000"))[1] % 3600 < 13)
packs = lambda l: sorted(set(d["session"] for d in rec.list() if d["list"] == l))
S = sorted(os.listdir(dr.SESSIONS))
lora_trainer._QUEUE_HOLD[0] = False
hold, lora_trainer.motion_priority.held = lora_trainer.motion_priority.held, lambda: True      # nothing starts
v0 = rec.version(rec.list())
rec.act("queue", S[:3])
rec.act("queue", S[4:])
check("new drives and the queue are separate lists", packs("new") == [S[3]] and packs("queue") == [S[0], S[4]] and rec.version(rec.list()) != v0)
rec._submit()
rec._submit()
waits = lambda: [j["package"] for j in lora_trainer.scheduler_snapshot()[1] if j["kind"] == dr.KIND]
check("one job for each session", waits() == [S[:3], S[4:]], waits())
check("they are saved with their drives", [j.get("package") for j in lora_trainer.load_persisted_specs() if j["kind"] == dr.KIND] == waits())
rec.act("unqueue", [S[2]])
check("a part can leave", waits() == [S[:2], S[4:]])
rec.act("queue", [S[2]])
rec._submit()
check("and come back to the same job", waits() == [S[:3], S[4:]], waits())
rec.act("unqueue", S[4:])
check("a session taken out has no job", waits() == [S[:3]] and packs("new") == [S[3], S[4]])
job = [j for j in lora_trainer.scheduler_snapshot()[1] if j["kind"] == dr.KIND][0]
lora_trainer.remove_job(job["job_id"])
[rec._canceled(j) for j in rec._jobs("canceled")]
check("removing the job gives the session back", not waits() and packs("queue") == [] and packs("new") == [S[0], S[3], S[4]], packs("new"))
r = rec.label_all(S[:3], "He drives around the table")
check("a label for the whole session", r["ok"] and sum(len(d["labels"]) for d in rec.list()) == 1 and [l["whole"] for d in rec.list() for l in d["labels"]] == [True], r)
rec.label_all(S[:3], stuck=True)
check("wheels didn't move, for all of it", [d["stuck"] for d in rec.list()] == [False, False, True, True, True])
rec.label_all(S[:3], stuck=False)
rec.label(S[1], stuck=True)
rec.act("queue", S[:3])
check("one bad part doesn't split a session", packs("queue") == [S[0]] and packs("new") == [S[3], S[4]])
rec.act("unqueue", S[:3])
rec._mark(os.path.join(dr.SESSIONS, S[0]), "TRAINED", True)
rec._mark(os.path.join(dr.SESSIONS, S[1]), "TRAINED", True)
rec._mark(os.path.join(dr.SESSIONS, S[2]), "TEST", True)
check("test parts stay with their session", packs("done") == [S[0]] and len([d for d in rec.list() if d["list"] == "done"]) == 3)
rec._mark(os.path.join(dr.SESSIONS, S[2]), "TEST", False)
lone = lora_trainer.new_job(dr.INDEX, dr.KIND)
learn, tests = rec._split([os.path.join(dr.SESSIONS, S[4])])
check("a single drive can be the one that is kept", len(learn) == 1 and not tests)
rec._mark(os.path.join(dr.SESSIONS, S[3]), "TRAINED", True)
res = rec._train(lone, [os.path.join(dr.SESSIONS, S[4])])
check("and that is no failure", res["ok"] and "kept to test" in res["text"], res)
lora_trainer.motion_priority.held = hold
rec = dr.DriveRecorder(lambda: None, lambda: None)

# ---- the rest of the trained drives, when there is nothing else to do
for f in (dr.SESSIONS, dr.LESSONS):
    shutil.rmtree(f)
    os.makedirs(f)
dr.TEST_EVERY, dr.MAX_LESSONS, kept_nr = 100, 2, (dr.TEST_EVERY, dr.MAX_LESSONS)
for n in ["20261227-100000", "20261227-120000", "20261227-130000"]:
    made(n)
weight_index.rewrite_examples(dr.INDEX, [])
rec = dr.DriveRecorder(lambda: None, lambda: None)
bins, lora_trainer.trainer_binary, lora_trainer.img_embed_binary = (lora_trainer.trainer_binary, lora_trainer.img_embed_binary), lambda: "x", lambda: "x"
lora_trainer.run_training = training()
rec._later, D = 0, rec._paths()
check("new drives wait for a person", not rec.more() and not rec.queued())


def run(paths):
    j = lora_trainer.new_job(dr.INDEX, dr.KIND)
    j["package"] = [os.path.basename(p) for p in paths]
    rec.train(j)
    return j


rec.act("queue", [os.path.basename(D[0])])
total = len(dr.session_lessons(D[0]))
run(D[:1])
left = total - len(weight_index.load_examples(dr.INDEX))
check("the result says how much is left", 0 < left < total and "%d moments of these drives are left" % left in rec._result_of(D[0]), (rec._result_of(D[0]), left, total))
rec._more_at, rounds = 0, 0
while rec.more() and rounds < 20:
    rounds += 1
    check("only that drive, round %d" % rounds, rec.queued() == D[:1])
    run(D[:1])
    rec._more_at = 0
ex = [tuple(r["image_embs"]) for r in weight_index.load_examples(dr.INDEX)]
check("he works through all of it, each moment once, and stops", rounds >= 2 and len(ex) == len(set(ex)) >= total - dr.MORE_LEAST - 6 and rec._state(D[0]) == "trained", (rounds, len(ex), total))
check("earlier moments come along, of more than one move", len(set(p["reply"] for p in trained[-1][1][:4])) > 1)
recs = weight_index.load_examples(dr.INDEX)
weight_index.rewrite_examples(dr.INDEX, [dict(r, excluded=True) for r in recs])
rec._more_at = 0
check("what a person took out does not come back", not rec.more())
weight_index.rewrite_examples(dr.INDEX, recs)
rec.act("queue", [os.path.basename(D[1])])
run(D[1:2])
real_train, rec._train = rec._train, lambda job, s: {"ok": True, "lessons": 5, "kept": False, "text": "worse"}
rec._more_at = 0
ok = rec.more() and rec.queued() == D[1:2]
run(D[1:2])
rec._more_at = 0
check("more of it made him worse: it stays trained, and he leaves it for a day", ok and rec._state(D[1]) == "trained" and not rec.more())
rec._settings["more_rest"] = {}
rec._more_at = 0
ok = rec.more()
rec.act("unqueue", [os.path.basename(D[1])])
rec._more_at = 0
check("taken out of the queue by a person: he does not put it back", ok and not rec.more() and rec._state(D[1]) == "trained")
rec._train = real_train
dr.TEST_EVERY, dr.MAX_LESSONS = kept_nr
lora_trainer.trainer_binary, lora_trainer.img_embed_binary = bins
rec = dr.DriveRecorder(lambda: None, lambda: None)

# ---- what he would do
rec._path, now0 = "x", time.monotonic()
knows[0] = True
for i in range(20):
    rec._recent.append((dict(row(y=-100), at=now0 - 3.4 + i * 0.2, odo=[0, 0, -.1 * i], saw="wt", pics={"front": b"ahead"} if i % 2 else {}), b"turn left"))
got = rec._suggest_once()
check("asked with the front and the floor and the question", asked[-1] == ["image_url"] * 2 + ["text"], asked[-1])
check("his move next to yours", got and got["his"] == got["yours"] == "turn left", got)
rec._path = None
check("nothing when nobody drives", rec._suggest_once() is None)
lora_trainer.current_lora = lambda i: None
check("no suggestions before he learned anything", not rec.set_suggest(True)["ok"])

# ---- exactly what the live server sees
import re
pieces = lambda t, *a, **k: [sum(map(ord, w)) + 7 for w in re.findall(r"<[^>]*>|\w+|\s|[^\w\s]", t)]
lora_trainer.tokenize = pieces
embs = []
for i in range(3):
    embs.append(os.path.join(TMP, "v%d.emb.bin" % i))
    with open(embs[-1], "wb") as f:
        f.write(b"\1" * (64 * 960 * 4))
s = lora_trainer.build_samples(dr.INDEX, [{"prompt": dr.GETS_THERE, "reply": "turn left at 50% for 1 seconds", "image_embs": embs}], max_tokens=lora_trainer.train_max_tokens(dr.INDEX))[0]
P = [-1] * 64
a, b = "<fake_token_around_image><global-img>", "<fake_token_around_image>\n"
want = pieces("<|im_start|>" + dr.SYSTEM + "\n\nUser: " + a) + P + pieces(b + a) + P + pieces(b + a) + P + pieces(b + dr.GETS_THERE + "<end_of_utterance>\nAssistant:")
check("a lesson looks like the live question", s["tokens"][:s["loss_from"]] == want and s["image_emb"].split("\n") == embs, (len(want), s["loss_from"]))
check("and holds the whole answer", s["tokens"][s["loss_from"]:] == pieces(" turn left at 50% for 1 seconds<end_of_utterance>"))
s = lora_trainer.build_samples(dr.INDEX, [{"prompt": "Hi", "reply": "Yes", "image_emb": embs[0]}])[0]
check("one picture goes where the server puts it", s["image_pos"] == len(pieces("<|im_start|>" + dr.SYSTEM + "\n\nUser: " + a)) and -1 not in s["tokens"])
dr.stop()
shutil.rmtree(TMP, ignore_errors=True)
# ---- lessons that could not be answered are no longer used, and he starts over when a person says so
D = made("20260101-120000")
E = lambda d, n: [os.path.join(dr.LESSONS, "%s_%05d.emb.bin" % (d, k)) for k in (1, 1, n)]
OLD, NEW = "These are the views. What is the next move?", "The place to be in 3 seconds: 20 cm ahead. " + dr.GETS_THERE
os.makedirs(weight_index.DATASETS_DIR, exist_ok=True)
rows = [{"prompt": OLD, "image_embs": E("a", 3), "ideal_reply": "turn left", "excluded": True}, {"prompt": OLD, "image_embs": E("20260101-120000", 7), "ideal_reply": "turn left"},
        {"prompt": dr.WHAT, "image_embs": E("a", 7), "ideal_reply": "he turns"}, {"prompt": NEW, "image_embs": E("a", 9), "ideal_reply": "turn right"}]
weight_index.rewrite_examples(dr.INDEX, rows)
aside, real = [], lora_trainer.set_aside_lora
lora_trainer.set_aside_lora = lambda i: aside.append(i)
rec = dr.DriveRecorder(lambda: None, lambda: None)
rec._mark(D, "TRAINED", True)
rec._settings["format"] = 3
rec._upgrade()
got = [(r["ideal_reply"], r.get("excluded")) for r in weight_index.load_examples(dr.INDEX, excluded=True)]
off = lambda: [f for f in os.listdir(weight_index.DATASETS_DIR) if f.endswith(".off")]
check("only what can be answered stays in use, and the rest is kept in a file", got == [("turn left", True), ("he turns", None), ("turn right", None)] and len(off()) == 1, (got, off()))
check("his weights and his drives are left alone", not aside and rec._learned(D) and rec._settings["format"] == dr.FORMAT)
check("the drive can teach the new way", len(rec._unused(D, rec._used())) > 5)
import goals
import study_log
experts._change(dr.INDEX, hours=50, proven=1, strikes=3)
study_log.ran(dr.INDEX, [{"prompt": NEW, "reply": "wait"}], 7200)
os.makedirs(goals.DIR, exist_ok=True)
open(goals.RESULT, "w").write("{}")
weight_index.rewrite_examples(dr.INDEX, rows)
rec._settings.update(test=1, more_rest={"a": 1})
now1 = lora_trainer.new_job(dr.INDEX, dr.KIND)
now1["state"] = "running"
act, lora_trainer.active_jobs = lora_trainer.active_jobs, lambda: [now1]
check("not while he trains on a drive", not rec.reset()["ok"] and not aside)
lora_trainer.active_jobs = act
lora_trainer._JOBS.clear()
check("a person starts his driving over", rec.reset()["ok"] and aside == [dr.INDEX] and rec._state(D) == "new" and [r["ideal_reply"] for r in weight_index.load_examples(dr.INDEX, excluded=True)] == ["turn left"])
check("nothing of before counts, but the hours that a person set", not experts._of(dr.INDEX).get("proven") and experts._of(dr.INDEX).get("hours") == 50 and experts.hours(dr.INDEX)[0] == 0 and not rec.status()["test"] and not goals.kept(), experts._of(dr.INDEX))
check("nor is anything deleted", os.path.isdir(D) and any(f.startswith("result.json") for f in os.listdir(goals.DIR)))
lora_trainer.set_aside_lora = real
class Feel(object):
    way, turn, gaps = 0.0, 0.0, [0, 0]
    pull = staticmethod(lambda x: 0.1 if x > 0 else 0.0)
rec.sensors = lambda: {"scan": dr.around([(0.0, 1.0), (0.02, 0.8), (2.0, 0.0), (0.0, -3.0)]), "spin": 4.0}
a = row()
rec._feel(a)
check("a drive keeps what the laser scanner and the motion sensor say", a["spin"] == 4.0 and len(a["scan"]) == 36 and [a["scan"][k] for k in (0, 1, 9, 18)] == [80, 0, 200, 300], a)
rec.sensors = lambda: 1 / 0
a = row()
rec._feel(a)
check("and is kept when they fail", "scan" not in a and "x" in a, a)
rec.sensors = None
rec.steering, a, b = Feel(), row(x=50), row(x=50)
rec._feel(a)
Feel.way, Feel.turn = 0.12, -0.02
rec._feel(b)
check("the log says how he pulls and what became of it", a["pull"] == 0.1 and "went" not in a and b["went"] == [0.12, -0.02], (a, b))

# While nobody drives, pictures are kept as they come and made smaller only when a drive begins
import numpy as np
try:
    import cv2
except ImportError:
    cv2 = None
if cv2 is not None:
    import vision_detector
    rec, made_, real_jpeg, hand = dr.DriveRecorder(lambda: hand[0], lambda: b"later"), [], vision_detector.small_jpeg, [None]
    vision_detector.small_jpeg = lambda *a: made_.append(1) or real_jpeg(*a)
    raw = lambda v: lambda: np.full((480, 640, 3), v, np.uint8)
    rec.on, rec.cameras, rec.raw = True, {"front": lambda: b"front later", "back": lambda: None}, {"": raw(40), "front": raw(90), "back": lambda: None}
    still, t0 = {"by": "xbox", "x": 0, "y": 0, "dial": 5, "left": 0.0, "right": 0.0}, time.monotonic()
    for i in range(30):
        hand[0] = dict(still)
        rec._tick(t0 + i * 0.2)
    check("standing still makes no JPEG, and keeps a second", not made_ and 5 <= len(rec._recent) <= 8, (len(made_), len(rec._recent)))
    n = len(rec._recent)
    hand[0] = dict(still, y=80)
    rec._tick(t0 + 6.0)
    files = sorted(os.listdir(rec._path))
    fronts = [f for f in files if f.endswith("-front.jpg")]
    first = cv2.imread(os.path.join(rec._path, "00001.jpg"))
    check("the second before the drive is in it, with all cameras", len(fronts) >= 2 and len([f for f in files if f.endswith(".jpg")]) - len(fronts) >= 6 and first.shape == (384, 512, 3)
          and abs(int(first.mean()) - 40) < 3 and abs(int(cv2.imread(os.path.join(rec._path, fronts[0])).mean()) - 90) < 3, files)
    rec._tick(t0 + 6.2)
    n = len(made_)
    rec._tick(t0 + 6.4)
    check("then he takes them as before", len(made_) == n and rec._recent[-1][1] == b"later" and any(r[0].get("pics") == {"front": b"front later"} for r in list(rec._recent)[-2:]), rec._recent[-1])
    rec._log.close()
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
