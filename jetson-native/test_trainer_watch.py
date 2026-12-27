#!/usr/bin/env python3
"""tx1-lora-train on a tiny made-up model: remembering the frozen layers, lessons set aside, growing, exact answers. Needs g++."""
import json
import os
import random
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
T = tempfile.mkdtemp(prefix="trainer_watch_")
good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


src = open(os.path.join(HERE, "test_trainer_stop.py")).read()      # its made-up model
exec("import struct\n" + src[src.index("def write_model"):src.index("# Not named tx1-lora-train")])
BIN, MODEL = T + "/trainer-under-test", T + "/m.gguf"
subprocess.check_call(["g++", "-O3", "-ffast-math", "-std=c++11", "-fopenmp", "-pthread", "-o", BIN, HERE + "/lora/tx1_lora_train.cpp"])
write_model(MODEL)
rnd = random.Random(5)
say = lambda: [rnd.randrange(512) for _ in range(24)]


def samples(name, rows):
    with open(T + "/" + name, "w") as f:
        json.dump({"samples": [{"tokens": t, "loss_from": 16} for t in rows]}, f)
    return T + "/" + name


learn = [say() for _ in range(8)]
A = samples("a.json", learn)


def run(out, *extra, **k):
    p = subprocess.Popen([BIN, "--model", MODEL, "--samples", k.get("samples", A), "--threads", "1", "--accum", "4", "--lora-layers", "2", "--lr", str(k.get("lr", 0.003)), "--steps", str(k.get("steps", 12))]
                         + (["--out", T + "/" + out] if out else []) + [str(e) for e in extra], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    o, e = p.communicate()
    return json.loads(o.decode().strip().splitlines()[-1]) if o.strip() else {}, e.decode()


read = lambda n: open(T + "/" + n, "rb").read()
r0, _ = run("plain")
r1, e1 = run("cached", "--cache", T + "/frozen")
check("remembering changes nothing at all", read("plain") == read("cached") and r0["loss_end"] == r1["loss_end"], (r0, r1))
check("the lower layers are computed once for each lesson", "computed 8 times, remembered 40 times" in e1, e1[-200:])
_, e2 = run("again", "--cache", T + "/frozen", "--cache-mb", "0")
check("from the disk the next time, the same again", read("again") == read("plain") and "computed 0 times" in e2, e2[-200:])
for n, f in enumerate(sorted(os.listdir(T + "/frozen"))):
    with open(T + "/frozen/" + f, "r+b") as h:
        h.truncate(100) if n % 2 else (h.seek(50), h.write(b"xxxx"))
_, e3 = run("broken", "--cache", T + "/frozen")
check("broken files are noticed", read("broken") == read("plain") and "computed 8 times" in e3, e3[-200:])
_, e4 = run("other", "--cache", T + "/frozen", "--lora-layers", "3")
run("other0", "--lora-layers", "3")
check("another lowest layer is something else", "computed 8 times" in e4 and read("other") == read("other0"))
run("full0", "--lora-layers", "0")
_, e5 = run("full", "--lora-layers", "0", "--cache", T + "/frozen")
check("an adapter on all layers: nothing to remember", read("full") == read("full0") and "computed 0 times, remembered 0" in e5)

# ---- growing
ev = lambda init, *x: run(None, "--eval-only", "--init", T + "/" + init, *x)[0]
g, e = run("grown", "--init", T + "/plain", "--grow", "16", lr=1e-12, steps=1)
check("twice the room, the same answers", g["rank"] == 16 and all(abs(a - b) < 2e-3 for a, b in zip(ev("plain")["losses"], ev("grown")["losses"])), (g, ev("plain")["losses"], ev("grown")["losses"]))
g2, _ = run("grown2", "--init", T + "/grown", steps=30)
check("and it learns on", g2["rank"] == 16 and g2["loss_end"] < g["loss_end"] * 0.8, g2)
small, _ = run("grown3", "--init", T + "/grown", "--grow", "8", lr=1e-12, steps=1)
check("it never shrinks", small["rank"] == 16)

# ---- exact answers
run("knows", steps=150, lr=0.01)
k, u = ev("knows"), run(None, "--eval-only")[0]
check("knows them word for word, or not", k["exact"] == [1] * 8 and u["exact"] == [0] * 8, (k, u))

# ---- lessons set aside: the same questions with other answers, which get less likely the better it learns its own
aside = samples("aside.json", [t[:16] + say()[:8] for t in learn])
r, e = run("watched", "--aside", aside, "--watch", 2, lr=0.01, steps=80)
left = run(None, "--eval-only", "--init", T + "/watched", samples=aside)[0]["loss"] if r["good_step"] else r["aside_start"]
check("it stops when they get worse, and keeps the weights from before", r["ended"] == "aside" and r["steps"] < 80 and abs(left - r["aside_end"]) < 1e-3 and left <= r["aside_start"] * 1.03 + 0.011, (r, left))
near = samples("near.json", [t[:12] + say()[:4] + t[16:] for t in learn])
r, e = run("near", "--aside", near, "--watch", 2, steps=40)
check("it goes on while they get better", r["ended"] == "" and r["good_step"] == 40 and r["aside_end"] < r["aside_start"], r)
run("expert", samples=aside, steps=150, lr=0.01)
knew = run(None, "--eval-only", "--init", T + "/expert", samples=aside)[0]
r, e = run("astray", "--aside", aside, "--watch", 4, "--init", T + "/expert", lr=0.02, steps=60)
check("an expert that would forget what it knew: stopped at once, no weights at all", sum(knew["exact"]) == 8 and r["good_step"] == 0 and not os.path.exists(T + "/astray") and r["steps"] == 8, r)
r, _ = run("enough", "--enough", "3", steps=400, lr=0.01)
check("it stops when it knows them", r["ended"] == "enough" and r["steps"] < 200 and r["loss_end"] < 3.5 and r["steps"] % 2 == 0, r)

# ---- interrupted, with lessons aside
extra = ["--aside", near, "--watch", 3, "--cache", T + "/frozen"]
whole, _ = run("whole", *extra, steps=60)
n = 0
for n in range(200):
    p = subprocess.Popen([BIN, "--model", MODEL, "--samples", A, "--threads", "1", "--accum", "4", "--lora-layers", "2", "--lr", "0.003", "--steps", "60", "--out", T + "/parts", "--state", T + "/state"] + [str(x) for x in extra],
                         stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    time.sleep(0.02 + 0.03 * (n % 7))
    p.send_signal(signal.SIGTERM)
    o = p.communicate()[0]
    if p.returncode == 0:
        break
parts = json.loads(o.decode().splitlines()[-1])
near_enough = max(abs(a - b) for a, b in zip(ev("whole")["losses"], ev("parts")["losses"]))
check("stopped for motion %d times, the same result" % n, n > 1 and parts["good_step"] == 60 and near_enough < 1e-3 and abs(parts["aside_start"] - whole["aside_start"]) < 1e-4, (n, parts, whole))
shutil.rmtree(T, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
