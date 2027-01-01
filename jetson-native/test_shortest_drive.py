#!/usr/bin/env python3
"""The shortest drive that is kept and trained on: a setting. No hardware, and the trainer is made up."""
import json
import os
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="shortest-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
import bag
import drive_recorder as dr
import lora_trainer

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


lora_trainer.trainer_binary = lora_trainer.img_embed_binary = lambda: "/bin/true"
dr.DriveRecorder._submit = lambda self: False       # what is queued stays queued
dr.TAIL_S, dr.PAUSE_S = 0.5, 20.0
now = {"c": None}


def saved(name, moving, stands=1.0, *marks, **own):
    path = os.path.join(dr.SESSIONS, name)
    os.makedirs(path)
    with open(os.path.join(path, "log.jsonl"), "w") as f:
        for i in range(int(round((stands + moving) / 0.2)) + 1):
            x = 60 if stands - 0.01 <= i * 0.2 < stands + moving - 0.01 else 0
            f.write(json.dumps({"t": round(i * 0.2, 1), "x": x, "y": 0, "dial": 3, "left": 0, "right": 0, "by": "xbox", "frame": "00001.jpg"}) + "\n")
    with open(os.path.join(path, "00001.jpg"), "wb") as f:
        f.write(b"\xff\xd8x")
    for m in marks:
        open(os.path.join(path, m), "w").close()
    for name, what in own.items():
        with open(os.path.join(path, name + ".json"), "w") as f:
            json.dump(what, f)


os.makedirs(dr.SESSIONS)
saved("20270101-080000", 2.0, 30.0)
saved("20270101-090000", 8.0)
saved("20270101-100000", 2.0, 1.0, "TRAINED")
saved("20270101-110000", 2.0, 1.0, "TEST")
saved("20270101-120000", 2.0, 1.0, labels={"stuck": False, "labels": [{"frame": None, "text": "He hit the door"}]})
saved("20270101-130000", 2.0, 1.0, own={"grade": "good"})
saved("20270101-140000", 5.0, 1.0, "QUEUED")
rec = dr.DriveRecorder(lambda: now["c"], lambda: b"\xff\xd8x")
rec._settings = {"format": dr.FORMAT, "encoder_fixed": True, "mended": True, "given_back": True}
rec._check_trained = lambda: None
rec._learn_goals = lambda: None
rec.start()
names = lambda: sorted(os.listdir(dr.SESSIONS))
short = ["20270101-080000", "20270101-100000"]


def drive(seconds):
    had = set(names())
    now["c"] = {"by": "xbox", "x": 60, "y": 0, "dial": 3, "left": 0.0, "right": 0.0}
    time.sleep(seconds)
    now["c"] = dict(now["c"], x=0)
    time.sleep(1.2)
    now["c"] = None
    time.sleep(0.3)
    return set(names()) - had


check("3 seconds at first", rec.shortest() == 3.0)
check("old ones stay, and the short ones are known, however long he stood in them", len(names()) == 7 and rec.short_ones() == short, rec.short_ones())
check("the page marks them", [d["id"] for d in reversed(rec.list()) if d["short"]] == short)
res = rec.act("queue", short[:1])
check("a short one can't be queued, and it says why", not res["ok"] and "3 s" in res["error"], res)
check("of several the short ones are left out", rec.act("queue", ["20270101-080000", "20270101-090000"]) == {"ok": True, "count": 1} and rec._state(os.path.join(dr.SESSIONS, short[0])) == "new")
check("one with a label can, and so can a graded one", rec.act("queue", ["20270101-120000", "20270101-130000"])["count"] == 2)
check("a new drive that is too short isn't kept, and he says so", not drive(1.6) and "Not kept" in rec.note and "3 s" in rec.note, rec.note)
check("a longer one is", len(drive(3.8)) == 1 and not rec.note, rec.note)
check("only sensible values", not any(rec.set_shortest(v)["ok"] for v in (-1, 500, "5", None, True, float("nan"))) and rec.shortest() == 3.0)
check("longer: what waits for training and is too short now leaves the queue", rec.set_shortest(6)["ok"] and sorted(os.path.basename(p) for p in rec.queued()) == ["20270101-090000", "20270101-120000", "20270101-130000"], rec.queued())
check("and the setting is kept", dr.DriveRecorder(lambda: None, lambda: None).shortest() == 6.0)
n = len(names())
check("nothing is deleted by that", n == 8 and len(rec.short_ones()) == 4, rec.short_ones())
at = lambda name: os.path.join(dr.SESSIONS, name)
real = dr.session_lessons, dr.TEST_EVERY, rec._measure
dr.session_lessons, dr.TEST_EVERY, rec._measure = lambda path: [((os.path.join(path, "00001.jpg"),), "drive forward with 50% stick for 1 seconds", "?")], 1, lambda job, sessions: None
rec.set_shortest(3)
check("whoever asks for lessons gets none of a short one", not rec._unused(at(short[0]), set()) and len(rec._unused(at("20270101-090000"), set())) == 1)
learn, tests = rec._split([at(short[0])])
check("nor is one learned from or made a test", not learn and rec._state(at(short[0])) == "new", learn)
check("a drive that tests him goes on doing that", any("20270101-110000" in f for t in tests for f in t[0]), tests)
res = rec._train({}, [at(short[0])])
check("and training says why", not res["ok"] and "less than 3 s" in res["error"], res)
dr.session_lessons, dr.TEST_EVERY, rec._measure = real
rec.set_shortest(0)
brief = drive(1.2)
check("0: every drive counts", not rec.short_ones() and rec.act("queue", short[:1])["ok"] and len(brief) == 1)
new = max(brief)
rec.set_shortest(3)
check("only what the page showed is deleted, and only if it is short", rec.delete_short(short + ["20270101-090000", "20270101-110000", "20270101-120000", "20270101-130000", ".."])["count"] == 2
      and len(names()) == 7 and not set(short) & set(names()) and rec.short_ones() == [new], names())
check("and there is nothing more to delete", not rec.delete_short(short)["ok"] and not rec.delete_short(None)["ok"])
gone = []
bag.forget = lambda ids, *a: gone.extend(ids)
rec.delete_short([new])
check("the recordings of bag.py stay", new not in names() and not gone)
rec.stop()
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
