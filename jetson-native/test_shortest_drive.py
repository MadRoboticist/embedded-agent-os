#!/usr/bin/env python3
"""The shortest drive that is kept and trained on, with all its parts together: a setting. No hardware, and the trainer is made up."""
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
dr.TAIL_S, dr.PAUSE_S, dr.SETTLE_S = 0.5, 300.0, 0.3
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
saved("20270101-090000", 2.0)               # one drive in five parts: 10 seconds in all
for n in range(1, 5):
    saved("20270101-09%02d00" % n, 2.0)
saved("20270101-100000", 2.0, 1.0, "TRAINED")
saved("20270101-110000", 2.0, 1.0, "TEST")
saved("20270101-120000", 1.0, 1.0, labels={"stuck": False, "labels": [{"frame": None, "text": "He hit the door"}]})
saved("20270101-120020", 1.0)
saved("20270101-130000", 2.0, 1.0, own={"grade": "good"})
saved("20270101-140000", 5.0, 1.0, "QUEUED")
rec = dr.DriveRecorder(lambda: now["c"], lambda: b"\xff\xd8x")
rec._settings = {"format": dr.FORMAT, "encoder_fixed": True, "mended": True, "given_back": True}
rec._check_trained = lambda: None
rec._learn_goals = lambda: None
rec.start()
names = lambda: sorted(os.listdir(dr.SESSIONS))
at = lambda name: os.path.join(dr.SESSIONS, name)
queued = lambda: sorted(os.path.basename(p)[9:] for p in rec.queued())
short, many = [["20270101-080000"], ["20270101-100000"]], ["20270101-09%02d00" % n for n in range(5)]


def drive(*parts):
    """With a stop of a second and a half between the parts."""
    had = set(names())
    for seconds in parts:
        now["c"] = {"by": "xbox", "x": 60, "y": 0, "dial": 3, "left": 0.0, "right": 0.0}
        time.sleep(seconds)
        now["c"] = dict(now["c"], x=0)
        time.sleep(1.2)
        now["c"] = None
        time.sleep(0.3)
    return set(names()) - had


check("3 seconds at first", rec.shortest() == 3.0)
check("old ones stay, and the short ones are known, however long he stood in them. The parts of one drive count together", len(names()) == 12 and rec.short_ones() == short, rec.short_ones())
rows = dict((d["id"], d) for d in rec.list())
check("the page marks them, and has the time of the whole drive", sorted(k for k in rows if rows[k]["short"]) == [g[0] for g in short] and abs(rows[many[2]]["whole"] - 10.0) < 0.1, rows[many[2]]["whole"])
res = rec.act("queue", short[0])
check("a short one can't be queued, and it says why", not res["ok"] and "3 s in the whole drive" in res["error"], res)
check("every part of a long enough one is queued, the short drive is left out", rec.act("queue", short[0] + many) == {"ok": True, "count": 5} and rec._state(at(short[0][0])) == "new")
check("one with a label can be, with all its parts, and so can a graded one", rec.act("queue", ["20270101-120000", "20270101-120020", "20270101-130000"])["count"] == 3)
check("only sensible values", not any(rec.set_shortest(v)["ok"] for v in (-1, 500, "5", None, True, float("nan"))) and rec.shortest() == 3.0)

real = dr.session_lessons, dr.TEST_EVERY, rec._measure
dr.session_lessons, rec._measure = lambda path: [((os.path.join(path, "00001.jpg"),), "drive forward with 50% stick for 1 seconds", "?")], lambda job, sessions: None
check("whoever asks for lessons gets none of a short one, and all of a part of a long one", not rec._unused(at(short[0][0]), set()) and all(len(rec._unused(at(n), set())) == 1 for n in many))
dr.TEST_EVERY = 1000
learn, tests = rec._split([at(n) for n in many])
check("he learns from every part", len(learn) == 5, learn)
check("a drive that tests him goes on doing that", any("20270101-110000" in f for t in tests for f in t[0]), tests)
dr.TEST_EVERY = 1
check("a short one is neither learned from nor made a test", not rec._split([at(short[0][0])])[0] and rec._state(at(short[0][0])) == "new")
res = rec._train({}, [at(short[0][0])])
check("and training says why", not res["ok"] and "less than 3 s" in res["error"], res)
dr.session_lessons, dr.TEST_EVERY, rec._measure = real

# ---- changed, as Dave did it: 30, 20, 0
before = queued()
rec.set_shortest(30)
check("longer: whole drives leave the queue, but not those with a label or a grade", queued() == ["120000", "120020", "130000"], queued())
check("the setting is kept", dr.DriveRecorder(lambda: None, lambda: None).shortest() == 30.0)
rec.set_shortest(8)
check("shorter: those that are long enough again come back, all parts of them", queued() == [n[9:] for n in many] + ["120000", "120020", "130000"], queued())
rec.set_shortest(0)
check("0: all of them are back, and nothing that wasn't queued", queued() == before and not rec.short_ones(), (before, queued()))
rec.set_shortest(30)
rec.act("unqueue", many)
rec.set_shortest(0)
check("what a person took out meanwhile stays out", not set(n[9:] for n in many) & set(queued()), queued())
check("nothing was deleted by all that", len(names()) == 12)

# ---- new drives
rec.set_shortest(3)
got = drive(1.3, 1.3, 1.3)
time.sleep(0.8)
check("parts aren't thrown away while the drive may go on", len(got) == 3 and got <= set(names()) and not [g for g in rec.short_ones() if set(g) & got], got)
rec._spans = dict((k, (a - 1000, b - 1000) if k in got else (a, b)) for k, (a, b) in rec._spans.items())       # as if it was long ago
time.sleep(2.8)
check("together they are long enough, so all of them stay", got <= set(names()) and not any(os.path.exists(os.path.join(at(n), "FRESH")) for n in got), names())
brief = drive(1.0, 1.0)
time.sleep(2.8)
check("a short one is still there right after it", len(brief) == 2 and brief <= set(names()))
with rec._lock:
    rec._spans = dict((k, (a - 500, b - 500) if k in brief else (a, b)) for k, (a, b) in rec._spans.items())
time.sleep(2.8)
check("it goes once it is over, and he says so", not brief & set(names()) and "Not kept" in rec.note and "3 s" in rec.note and got <= set(names()), (names(), rec.note))

# ---- old ones
gone = []
bag.forget = lambda ids, *a: gone.extend(ids)
check("only what the page showed is deleted, and only if it is short", rec.delete_short(short[0] + short[1] + many + ["20270101-110000", "20270101-120000", "20270101-120020", "20270101-130000", ".."])["count"] == 2
      and not {short[0][0], short[1][0]} & set(names()) and set(many) <= set(names()) and "20270101-120020" in names(), names())
check("and there is nothing more to delete", not rec.delete_short(short[0])["ok"] and not rec.delete_short(None)["ok"])
check("the recordings of bag.py stay", not gone)
rec.stop()
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
