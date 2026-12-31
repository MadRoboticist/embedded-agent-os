#!/usr/bin/env python3
"""The drives he makes by himself: recorded apart from those of people, graded, and what each grade does. Trainer, encoder and wheels are made up."""
import json
import math
import os
import re
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="own-drives-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
import drive_recorder as dr
import drive_to
import lora_trainer
import own_drives
import weight_index
import web_trainer

HERE = os.path.dirname(os.path.abspath(__file__))
good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def wait(test, seconds):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.05)
    return bool(test())


now = {"person": None, "himself": None, "ended": {}, "at": [0.0, 0.0, 0.0]}
trained = []
outcome = {"ok": True, "loss_start": 1, "loss_end": 0.5}


def sensors():
    c, at = now["himself"] or now["person"] or {}, now["at"]
    at[2] += .0008 * c.get("y", 0)
    at[0], at[1] = at[0] + .001 * c.get("x", 0) * math.sin(at[2]), at[1] + .001 * c.get("x", 0) * math.cos(at[2])
    return {"odo": list(at), "saw": "wt", "main": "front"}


def encode(path, out_path=None, timeout=120, job=None):
    with open(out_path, "wb") as f:
        f.write(b"\1" * (4 * lora_trainer.EMB_WIDTH))
    return {"ok": True, "out": out_path}


def train(index_id, pairs=None, hparams=None, job=None, reason="", **more):
    trained.append(list(pairs))
    return dict(outcome)


web_trainer.encode_image_embedding = encode
lora_trainer.run_training = train
lora_trainer.trainer_binary = lora_trainer.img_embed_binary = lambda: "/bin/true"
lora_trainer.rebuild_if_changed = lambda job: None
lora_trainer.background_jobs_deferred = lambda now=None: False
dr.TAIL_S, dr.TEST_EVERY, dr.PAUSE_S = 0.5, 2, 300.0
rec = dr.start(lambda: now["person"], lambda: b"\xff\xd8picture")
rec.sensors, rec.himself, rec.how_it_went = sensors, lambda: now["himself"], lambda: now["ended"]
number = [0]


def himself(seconds, x=40, y=0, outcome="done", then=None):
    number[0] += 1
    now["himself"] = {"drive": "d%d" % number[0], "to": "the couch", "x": x, "y": y, "dial": 0}
    time.sleep(seconds)
    now["ended"], now["himself"] = {"outcome": outcome, "note": "Done: he is at the couch."}, None
    now["person"] = then
    wait(lambda: rec._own is None and not rec.status()["recording"] or then, 3)


def person(seconds, **k):
    now["person"] = dict({"by": "xbox", "x": 60, "y": 0, "dial": 3, "left": 0.0, "right": 0.0}, **k)
    time.sleep(seconds)
    now["person"] = None
    wait(lambda: not rec.status()["recording"], 3)


names = lambda folder: sorted(os.listdir(folder))
of_people = lambda: [d["id"] for d in rec.list()]

# ---- recording
person(2.0)
himself(4.0)
own = rec.own.list()
check("his drive is kept apart from those of people", len(own) == 1 and names(dr.OWN) == [own[0]["id"]] and len(names(dr.SESSIONS)) == 1 and own[0]["id"] not in of_people(), (own, names(dr.SESSIONS)))
first = own[0]["id"]
rows = dr.read_log(os.path.join(dr.OWN, first))
check("with the stick that he used, five times a second", len(rows) >= 18 and rows[10]["by"] == "twisty" and rows[10]["x"] == 40 and "drive" not in rows[10] and "to" not in rows[10], (len(rows), rows[10:11]))
n = sum("frame" in r for r in rows)
check("and a picture at each other row", 0.35 * len(rows) < n < 0.65 * len(rows), (n, len(rows)))
check("where he went to and how it ended is known", (own[0]["to"], own[0]["outcome"], own[0]["grade"], own[0]["why"]) == ("the couch", "done", "", []), own[0])
check("there is something to learn from", own[0]["moments"] > 1, own[0]["moments"])
check("the page can play it", rec.frame(first, own[0]["frames"][0]) and len(rec.rows(first)) == len(own[0]["frames"]) and rec.frame("..", "settings.json") is None)
check("the Map tab asks about it", (rec.own.ask() or {}).get("id") == first)
himself(3.0, then={"by": "xbox", "x": -60, "y": 0, "dial": 3, "left": 0.0, "right": 0.0}, outcome="stopped")
time.sleep(1.5)
now["person"] = None
wait(lambda: not rec.status()["recording"], 3)
second = rec.own.list()[0]
check("a person takes over: two drives, each where it belongs", len(names(dr.OWN)) == 2 and len(names(dr.SESSIONS)) == 2 and second["outcome"] == "stopped"
      and set(r["by"] for r in dr.read_log(os.path.join(dr.OWN, second["id"])) if r["x"]) == {"twisty"}
      and set(r["by"] for r in dr.read_log(os.path.join(dr.SESSIONS, names(dr.SESSIONS)[-1])) if r["x"]) == {"xbox"}, second)
himself(1.0, x=0)
check("one in which he never moved isn't kept", len(names(dr.OWN)) == 2 and rec.own.ask()["id"] == second["id"])
time.sleep(2.5)
check("without a grade nothing is trained", not trained and rec.status()["queued"] == 0 and rec.status()["new"] == 1, rec.status())

# ---- grades
check("only good and bad, and only known reasons", not rec.own.grade(first, "great")["ok"] and not rec.own.grade(first, "bad", ["x"])["ok"] and not rec.own.grade(first, "bad", "slow")["ok"]
      and not rec.own.grade("..", "good")["ok"] and rec.own.list()[1]["grade"] == "")
before = own_drives.Own.version(rec.own.list())
check("Bad: stays where nothing learns from it", rec.own.grade(second["id"], "bad")["ok"] and rec.own.grade(second["id"], "bad", ["slow", "close"])["ok"] and second["id"] in names(dr.OWN))
d = rec.own.list()[0]
check("with what was wrong", (d["grade"], d["why"]) == ("bad", ["close", "slow"]) and own_drives.Own.version(rec.own.list()) != before, d)
res = rec.own.grade(first, "good")
check("Good: queued, and moved to where he learns from", res["ok"] and "queue" in res["note"] and first in names(dr.SESSIONS) and first not in names(dr.OWN), res)
check("he trains on it", wait(lambda: rec._state(os.path.join(dr.SESSIONS, first)) == "trained", 10) and len(trained) == 1 and any(p["reply"].startswith("drive forward") for p in trained[0]), (rec.note, trained))
check("a drive of his is never a test", not os.path.exists(os.path.join(dr.SESSIONS, first, "TEST")))
check("it stays on his list, not on those of people", [x["state"] for x in rec.own.list()] == ["new", "trained"] and first not in of_people())
check("and never in one package with drives of people, nor does it part theirs", all(len(g) == 1 for g in rec._sessions() if any(own_drives.his(p) for p in g)) and [len(g) for g in rec._sessions()] == [2, 1], rec._sessions())
check("the words for the page", rec.own.words() == "Graded so far: 1 good, 1 bad. What was wrong: too close to something (1), too slow (1).", rec.own.words())
check("the stick of people is learned from people", drive_to.hand_push(answers={}) is None and all(not own_drives.his(p) or first in p for p in rec._paths()))
lessons = lambda: [r for r in weight_index.load_examples("driving", excluded=True) if any(first in f for f in r.get("image_embs") or ())]
had = len(lessons())
res = rec.own.grade(first, "bad", ["bumped"])
check("Good that turns out Bad: its lessons go", had and res["ok"] and "lessons are gone" in res["note"] and not lessons() and first in names(dr.OWN) and not any(f.startswith(first) for f in os.listdir(dr.LESSONS)), (had, res))
check("and it isn't queued or trained any more", rec.own.list()[1]["state"] == "new" and rec.own.list()[1]["grade"] == "bad")
outcome.clear()
outcome.update(ok=False, error="out of memory")
n = len(trained)
rec.own.grade(first, "good")
check("Good again: he learns from all of it again", wait(lambda: len(trained) > n, 10) and wait(lambda: not rec.queued(), 5))
d = next(x for x in rec.own.list() if x["id"] == first)
check("training that failed says so, and doesn't make it a new drive of a person", "out of memory" in d["result"] and d["state"] == "new" and first not in of_people() and rec.status()["new"] == 1, (d["result"], of_people(), rec.status()))
lora_trainer.trainer_binary = lambda: None
check("no trainer: the grade is saved, and it says why he doesn't train", "not installed" in rec.own.grade(first, "good")["note"] and rec.own.list()[1]["grade"] == "good")
check("a drive can be deleted, graded or not", rec.act("delete", [second["id"]])["ok"] and rec.act("delete", [first])["ok"] and not rec.own.list() and rec.own.ask() is None)

himself(2.5)
himself(2.5)
own_drives.MAX_MB = 0.0001
rec._tidy()
check("over the limit the oldest go, and drives of people stay", not names(dr.OWN) and len(names(dr.SESSIONS)) == 2, names(dr.SESSIONS))
rec.set_on(False)
himself(1.5)
check("recording off: his aren't recorded either", not names(dr.OWN))

page = open(os.path.join(HERE, "web_ui.html"), encoding="utf-8").read()
why = json.loads(re.search(r"var OWN_WHY = (\[.*\]);", page).group(1).replace("'", '"'))
check("the page has the same reasons", [tuple(w) for w in why] == list(own_drives.WHY), why)
rec.stop()
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
