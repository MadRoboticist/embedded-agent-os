#!/usr/bin/env python3
"""experts.py with the real run_training() and a made-up trainer that learns, forgets and overfits as it is told."""
import json
import os
import shutil
import sys
import tempfile

W = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"], os.environ["HOME"], os.environ["T"] = W, W, W
os.environ["AGENT_TRAINING_QUEUE_PATH"] = os.path.join(W, "queue.json")
import agent_router
import experts
import lora_trainer
import practice
import study_log
import training_sets
import weight_index

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else str(detail)[:700])


BIN = os.path.join(W, "trainer")
with open(BIN, "w") as f:
    f.write("""#!%s
import json, os, sys
a = sys.argv
if "--help" in a:
    print("--lora-layers --shuffle --state --eval-only --cache --aside --enough --grow"); sys.exit(1)
get = lambda k, d=None: a[a.index(k) + 1] if k in a else d
qs = [s["q"] for s in json.load(open(get("--samples")))["samples"]]
T = os.environ["T"]
mode = json.load(open(T + "/mode"))
knows = json.loads(open(get("--init"), "rb").read()[4:].decode()) if get("--init") else mode.get("born", [])
open(T + "/runs", "a").write(json.dumps({"eval": "--eval-only" in a, "q": qs, "a": a[1:], "aside": [s["q"] for s in json.load(open(get("--aside")))["samples"]] if get("--aside") else []}) + "\\n")
if "--eval-only" in a:
    print(json.dumps({"losses": [0.05 if q in knows else 2.0 for q in qs], "exact": [int(q in knows) for q in qs]})); sys.exit(0)
good_step = mode.get("good_step", 6)
if good_step:
    now = [q for q in knows if q not in mode.get("forget", [])] + qs[:mode.get("learns", 99)] + mode.get("also", [])
    open(get("--out"), "wb").write(b"GGUF" + json.dumps(now).encode())
print(json.dumps({"loss_start": mode.get("start", 2.0), "loss_end": 0.2, "steps": 6, "aside": 4 if get("--aside") else 0, "aside_start": 1.0, "aside_end": 0.9, "good_step": good_step, "ended": mode.get("ended", "")}))
""" % sys.executable)
os.chmod(BIN, 0o755)


def mode(**k):
    with open(W + "/mode", "w") as f:
        json.dump(k, f)


def runs():
    try:
        with open(W + "/runs") as f:
            out = [json.loads(x) for x in f]
        os.remove(W + "/runs")
        return out
    except (OSError, IOError):
        return []


arg = lambda r, k: r["a"][r["a"].index(k) + 1] if k in r["a"] else None
lora_trainer.trainer_binary = lambda: BIN
lora_trainer.base_model_path = lambda: "/model"
lora_trainer.rebuild_if_changed = lambda job: None
lora_trainer.build_samples = lambda i, pairs, **k: [{"q": p["prompt"]} for p in pairs]
lora_trainer.training_data_info = lambda s: {}
lora_trainer.ensure_lora_loaded = lambda d: {"ok": True}
lora_trainer._loaded_paths = lambda: []
weight_index.ensure_index()
training_sets.install()
job = {"job_id": "x", "state": "running"}
mode()

# ---- lessons set aside
A = "about_twisty"
everything = lora_trainer.training_pairs(A, limit=100000)
aside = [p for p in everything if experts.is_aside(p)]
check("about one in eight is set aside, always the same", 0.05 < len(aside) / float(len(everything)) < 0.22 and [experts.is_aside(p) for p in everything] == [experts.is_aside(p) for p in everything], (len(aside), len(everything)))
check("never what he was taught", not any(experts.is_aside({"prompt": "q%d" % i, "reply": "a", "source": s, "kind": k}) for i in range(100) for s, k in (("person", "correction"), ("grok", "fix_model_example"), ("api", "api_answer"), ("camera_set", ""))))
pic = lambda q, n: {"prompt": q, "reply": "a", "image_path": "/x/%d.jpg" % n, "topic": "cup"}
check("a picture is set aside with all its questions", all(experts.is_aside(pic("a", n)) == experts.is_aside(pic("b", n)) for n in range(60)) and any(experts.is_aside(pic("a", n)) for n in range(60)))
check("practice leaves them alone", not any(experts.is_aside(p) for p in practice.lessons(A)) and len(practice.lessons(A)) == len(everything) - len(aside))
check("an index with few lessons spares none", experts.aside("general") == [] and experts.without_aside("general", aside) == aside)

# ---- first learn, then judge
G = "general"
some = [{"prompt": "g%d" % i, "reply": "x", "source": "person"} for i in range(8)]
check("100 hours for a skill, 1 for the router", experts.hours(G) == (0, 100.0) and experts.hours("router")[1] == 1.0 and experts.still_learning(G))
no = lambda adapter: "he got worse at the tests"
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=no)
check("early training is kept, whatever the test says", res["ok"] and res["learning"]["why"] == "he got worse at the tests" and lora_trainer.current_lora(G) and "but it is kept" in experts.said_learning(res), res)
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=no)
check("and the next one builds on it", res["ok"] and "--init" in runs()[-1]["a"], res)
check("no harm is noted", experts.pace(G) == 1.0 and not experts._of(G).get("strikes"))
lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
check("nothing in the trainer can refuse it either", "--aside" not in runs()[-1]["a"])
import judge
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=lambda a: judge.Broken("no usable answers"))
check("broken weights are never used", res.get("rejected"), res)
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=lambda a: "stopped")
check("nor a test that was stopped", not res["ok"], res)
study_log._append({"id": "long", "at": 1, "index": G, "seconds": 99.9 * 3600, "parts": [["a", "b", 1.0]]})
check("hours that were thrown out don't count", experts.hours(G)[0] < 0.1)
study_log._append({"kept": "long"})
check("those in his weights do", 99.8 < experts.hours(G)[0] < 100 and experts.still_learning(G))
check("the hours can be set", experts.set_hours({"id": G, "hours": "99.5"})["ok"] and not experts.still_learning(G))
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=no)
check("from then on the test decides", res.get("rejected"), res)
experts.tested(G, {"knows": False})
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=no)
check("but not while he never did better than guessing: there is nothing to protect", res["ok"] and "never done better than guessing" in experts.said_learning(res) and experts.unproven(G) and not experts.in_its_hours(G), res)
experts.tested(G, {"knows": True})
experts.tested(G, {"knows": False})
res = lora_trainer.run_training(G, pairs=some, job=job, reason="x", check=no)
check("once he has, that stays, and the test decides", res.get("rejected") and not experts.unproven(G), res)
# A picture that was cut off when the power went
good_one, cut, lost = [os.path.join(W, n + ".emb.bin") for n in ("p1", "p2", "p3")]
row = 4 * lora_trainer.EMB_WIDTH
for f, data in ((good_one, b"\1" * row * 2), (cut, b"\1" * (row + 100)), (lost, b"\1" * row + b"\0" * row), (cut[:-len(".emb.bin")] + ".jpg", b"photo")):
    with open(f, "wb") as h:
        h.write(data)
check("he sees which pictures are whole", [lora_trainer.whole_picture(f) for f in (good_one, cut, lost, W + "/none")] == [True, False, False, False])
import web_trainer
asked, real_encode = [], web_trainer.encode_image_embedding


def encode(photo, out_path=None, job=None, **k):
    asked.append(photo)
    shutil.copyfile(good_one, out_path)
    return {"ok": True}


web_trainer.encode_image_embedding = encode
L = lambda *e: {"prompt": "q", "reply": "a", "image_embs": list(e)}
words = {"prompt": "q", "reply": "a"}
got = lora_trainer.mend_pictures([L(good_one, cut), L(cut), L(good_one, lost), words], job)
check("a damaged one is made anew once, and only lessons that can't be mended are left out", got == [L(good_one, cut), L(cut), words] and len(asked) == 1 and lora_trainer.whole_picture(cut), (got, asked))
web_trainer.encode_image_embedding = real_encode
experts.set_hours({"id": G, "hours": 99.5})
check("only sensible ones", not any(experts.set_hours(d)["ok"] for d in ({"id": G, "hours": -1}, {"id": G, "hours": "x"}, {"id": G, "hours": "nan"}, {"id": G, "hours": 9999}, {"id": "nope", "hours": 1}, {})))
os.remove(lora_trainer.current_lora(A))
os.remove(experts._path())
os.remove(study_log.path())
experts.HOURS = experts.ROUTER_HOURS = 0       # the rest is about what comes after
runs()

# ---- a training
res = lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
r = runs()[0]
check("he trains on the others and is watched on those", res["ok"] and not set(r["q"]) & set(p["prompt"] for p in aside) and 4 <= len(r["aside"]) <= 8 and set(r["aside"]) <= set(p["prompt"] for p in aside), r)
check("the layers without an adapter are remembered on the SSD, and it stops when he knows it", arg(r, "--cache").endswith("frozen") and arg(r, "--enough") == "0.08", r["a"])
usual = float(arg(r, "--lr"))
check("fine: usual pace and room", experts.pace(A) == 1.0 and experts.room(A) == 8)
before = open(lora_trainer.current_lora(A), "rb").read()

mode(good_step=0, ended="aside")
res = lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
check("he would get worse: refused, the old weights stay", not res["ok"] and res["rejected"] and "worse at lessons" in res["error"] and open(lora_trainer.current_lora(A), "rb").read() == before, res)
check("smaller steps next time", experts.pace(A) == 0.5 and not study_log.runs()[-1]["kept"])
runs()
lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
r = runs()[0]
check("they are smaller", abs(float(arg(r, "--lr")) - usual / 2) < 1e-9 and arg(r, "--grow") == "8")
check("still harm, and there is more to learn: twice the room", experts.room(A) == 16 and experts.pace(A) == 1.0)
runs(), mode()
lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
check("it goes on from what he knows", arg(runs()[0], "--grow") == "16" and experts.results()["rows"])
mode(good_step=0, start=0.1)
for _ in range(2):
    lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
check("harm, and nothing left that he doesn't know: no more room, he rests", experts.room(A) == 16 and experts.resting(A))
row = [x for x in experts.results()["rows"] if x["id"] == A][0]
check("the page says so", row["state"] == "full" and row["runs"] == 6 and row["kept"] == 2, row)
check("practice skips it", practice.start() is None or True and not any(j.get("index") == A for j in lora_trainer.active_jobs()))
lora_trainer.cancel_active_training(cancel_queued=True)         # small talk has lessons to practice
for i in range(experts.NEW_LESSONS):
    weight_index.record_example(A, {"type": "correction", "prompt": "new question %d" % i, "response": "x", "correction": "y"})
check("new lessons: he goes on, in smaller steps", not experts.resting(A) and experts.pace(A) == 0.5)
mode()
lora_trainer.run_training(A, pairs=everything[:40], job=job, reason="x")
check("it went well: the steps grow again", experts.pace(A) == 0.75)
study_log.taken_back(A)
check("taken back after its own test counts as harm too", experts.pace(A) == 0.25 and experts._of(A)["runs"][-1]["kept"] is False, experts._of(A))

# ---- the router
job["seed"] = 7
weight_index.record_example("router", {"type": "router_example", "prompt": "x y z", "norm": "x y z", "target_index": "general", "ideal_reply": json.dumps({"index": "general"}), "source": "correction", "corrected": True})
pool = agent_router.build_router_training_pairs(max_pairs=100000)
tests = [p["prompt"] for p in experts.router_tests(pool)]
every = [p["prompt"] for p in pool if not experts.is_aside(p)]
look = lambda: [p["prompt"] for p in experts._router_pool(pool, tests, job)[0]]        # the next ones he looks at
learn = look()
check("what he was told comes first, and of every skill some", learn[0] == "x y z" and len(learn) == experts.POOL < len(every) and len(set(p["target_index"] for p in pool if p["prompt"] in learn)) >= 5, learn)
check("he is tested with every skill, first with what the word rules are not sure of", len(tests) == experts.TESTS and len(set(p["target_index"] for p in pool if p["prompt"] in tests)) >= 5 and sum(not agent_router.certain(q) for q in tests) >= 8, tests)
check("it has questions of its own that he never trains on", tests and not set(tests) & set(every), (len(tests), len(every)))
knows = [q for q in every if q not in learn[:6]] + tests
runs(), mode(born=knows, forget=[])
res = experts.train_router(job, "router")
r = runs()
trained = [x for x in r if not x["eval"]][0]
check("he learns what he gets wrong, with some that he knows", set(learn[:6]) <= set(trained["q"]) and len(trained["q"]) <= experts.WRONG + experts.RIGHT and not set(tests) & set(trained["q"]), trained["q"])
check("graded before and after", res["ok"] and res["steps"] and "%d still to do" % (len(every) - len(learn)) in res["text"], res)
g = experts.results()["rows"][0]
check("by skill", g["id"] == "router" and g["state"] == "expert" and sum(b[1] for b in g["grade"]["by"]) == sum(b[2] for b in g["grade"]["by"]), g)
runs()
looked, more = set(learn), look()
check("the next time he looks at others, and at some of every skill that he had right", len(set(more) - looked) == experts.POOL - experts.RIGHT and len(looked & set(more)) == experts.RIGHT
      and len(set(p["target_index"] for p in pool if p["prompt"] in looked & set(more))) >= 4, sorted(looked & set(more)))
for _ in range(20):
    res = experts.train_router(job, "router")
    looked.update(more)
    more = look()
    if not experts.router_left():
        break
check("so he gets through all of them", looked == set(every) and experts.router_left() == 0, (len(looked), len(every), experts.router_left()))
check("all right: nothing is trained", res["ok"] and "nothing was trained" in res["text"] and all(x["eval"] for x in runs()), res)
check("graded against the word rules where they are not sure", experts._of("router")["grade"]["rules"][0] == experts._of("router")["grade"]["rules"][2] >= 8 and agent_router.router_proven(), experts._of("router")["grade"])
experts._change("router", grade=dict(experts._of("router")["grade"], rules=[3, 5, 9]))
check("worse than the word rules there: the word rules choose", not agent_router.router_proven())
learn = more
old = open(lora_trainer.current_lora("router"), "rb").read()
with open(lora_trainer.current_lora("router"), "wb") as f:
    f.write(b"GGUF" + json.dumps([q for q in every if q not in learn[:4]] + tests).encode())
old = open(lora_trainer.current_lora("router"), "rb").read()
mode(forget=tests[:2])
res = experts.train_router(job, "router")
check("worse on the questions he doesn't train on: not kept", res.get("kept") is False and "chose worse" in res["text"] and open(lora_trainer.current_lora("router"), "rb").read() == old, res)
check("there is something left to do", experts.router_left() > 0)
mode(learns=0)
res = experts.train_router(job, "router")
check("no better: not kept", res.get("kept") is False and "did not choose better" in res["text"], res)
check("twice harm: more room for the router", experts.room("router") == 16, experts._of("router").get("strikes"))
j = agent_router.start_idle_router_training() if mode() is None else None
lora_trainer.wait_for_job(j["job_id"], 30)
h = lora_trainer.history()[0]
check("as a job in the results", h["kind"] == "router_train" and h["outcome"] == "trained" and "right now" in h["text"], h)

# ---- the list on the page: every index, whatever is wrong with one of them
import threading
import time
import study_log
weight_index.create_index("welding", description="Welding", auto_created=True)
weight_index.log_example("welding", {"type": "good", "prompt": "What is MIG?", "response": "A way of welding", "ideal_reply": "A way of welding"})
rows = dict((x["id"], x) for x in experts.results()["rows"])
check("all of them are there, also those without lessons", set(e["id"] for e in weight_index.list_indices()) <= set(rows) and "router" in rows, sorted(rows))
check("whether it has weights of its own", rows["router"]["weights"]["at"] > 0 and rows["welding"]["weights"] is None and rows["welding"]["lessons"] == 1, rows["welding"])
real_hours = experts.hours
experts.hours = lambda i, *a: 1 / 0 if i == "welding" else real_hours(i, *a)
rows = experts.results()["rows"]
check("trouble with one doesn't hide the rest", [x["id"] for x in rows if x.get("error")] == ["welding"] and len(rows) > 3, rows)
experts.hours = real_hours
first = experts.shown()
end = time.time() + 20
while experts.shown().get("busy") and time.time() < end:
    time.sleep(.05)
check("the page gets an answer at once, and the list when it is ready", first.get("busy") and len(experts.shown()["rows"]) > 3, first)

# ---- a person starts one over, or deletes it
exec_, seen_ = lora_trainer.current_lora, []
path = lora_trainer.lora_path_for("welding")
os.makedirs(os.path.dirname(path), exist_ok=True)
for f in (path, path + ".bak"):
    open(f, "wb").write(b"GGUFx")
study_log.kept(study_log.ran("welding", [{"prompt": "a", "reply": "b"}], 3600))
experts._change("welding", hours=7, strikes=2, proven=1)
check("its hours count", experts.hours("welding")[0] == 1.0, experts.hours("welding"))
r = experts.start_over("welding")
check("reset: no weights, no hours, the same lessons", r["ok"] and not lora_trainer.current_lora("welding") and not os.path.exists(path + ".bak") and experts.hours("welding")[0] == 0 and experts._of("welding") == {"hours": 7}
      and len(weight_index.load_examples("welding")) == 1, (r, experts._of("welding")))
check("the old weights are still on the SSD", any("welding" in f and "off" in f for _, _, fs in os.walk(W) for f in fs))
r = experts.start_over("welding", True)
check("deleted: gone, and its lessons are not used", r["ok"] and weight_index.get_index("welding") is None and not weight_index.load_examples("welding"), r)
r = experts.start_over("general", True)
check("one that he needs stays, but empty", r["ok"] and weight_index.get_index("general") is not None and not weight_index.load_examples("general"), r)
check("driving and the router can't be deleted, nor what isn't there", not experts.start_over("driving", True)["ok"] and not experts.start_over("router", True)["ok"] and not experts.start_over("nonsense")["ok"])
check("the router can be reset", experts.start_over("router")["ok"] and not lora_trainer.current_lora("router"))

# ---- a person makes one
new = {"name": "Bee keeping", "about": "Questions about bees and their hives", "sayings": ["When do I harvest honey?", "How do I move forward with a swarm?", "", "when do i harvest honey"]}
r = experts.add(new)
check("a new index", r == {"ok": True, "id": "bee_keeping", "name": "Bee keeping"} and not weight_index.get_index("bee_keeping")["auto_created"], r)
check("not twice, not under a name he needs, not without a name or what it is for", not any(experts.add(dict(new, **k))["ok"] for k in ({}, {"name": "bee-keeping"}, {"name": "Router"}, {"name": "what he sees"}, {"name": "!!"},
      {"name": "x", "about": " "}, {"name": "y", "about": "z" * 161}, {"name": "w" * 41})) and len([e for e in weight_index.list_indices() if e.get("by_hand")]) == 1)
go = lambda text, index="general": agent_router.apply_auto_index(text, {"index": index, "use_vision": False, "method": "model"})
check("what belongs to it goes there, also if it sounds like driving", go("How do I move forward with a swarm")["index"] == "bee_keeping" and go("When do I harvest honey?")["method"] == "taught")
check("and what is like it", go("Is the honey in the hives ripe?")["index"] == "bee_keeping", go("Is the honey in the hives ripe?"))
check("what the model chose stays when the words agree a little", go("Do hives need insulation against frost during winter storms?", "bee_keeping")["index"] == "bee_keeping")
check("other things don't", go("what do you see")["index"] == "vision_scene" and go("move forward", "robot_control")["index"] == "robot_control" and go("tell me a joke")["index"] == "small_talk")
check("choosing learns from the examples", len([p for p in agent_router.router_training_pairs(500) if "bee_keeping" in p["reply"]]) == 2)
r = experts.teach({"id": "bee_keeping", "question": "Which smoke is best?", "answer": "Pine."})
r = experts.teach({"id": "bee_keeping", "question": "which smoke is  best?", "answer": "Cool, white smoke."})
got = lora_trainer.training_pairs("bee_keeping")
check("a lesson, and the same one again puts it right", r["ok"] and r["lessons"] == 1 and [p["reply"] for p in got] == ["Cool, white smoke."], (r, got))
check("it is never set aside, he practices it, and answers like it before he has weights", not experts.is_aside(got[0]) and practice.due("bee_keeping", time.time()) and
      any("Cool" in m["content"] for m in weight_index.few_shot_messages("bee_keeping", text="Which smoke is best?")))
check("not half a lesson, nor for driving or the choosing", not any(experts.teach(dict({"id": "bee_keeping", "question": "a", "answer": "b"}, **k))["ok"] for k in ({"answer": " "}, {"question": ""}, {"id": "router"}, {"id": "driving"}, {"id": "nope"})))
experts.add({"name": "Weld seams", "about": "Judging weld seams", "camera": True})
r = experts.teach({"id": "weld_seams", "question": "Is this seam good?", "answer": "No, it has pores."})
check("one about what he sees needs a picture", not r["ok"] and "picture" in r["error"] and not experts.look(None)["ok"], r)
p = experts.look(b"\xff\xd8picture")
r = experts.teach({"id": "weld_seams", "question": "Is this seam good?", "answer": "No, it has pores.", "look": p["look"]})
got = lora_trainer.training_pairs("weld_seams")
check("and gets the one that was shown", r["ok"] and open(got[0]["image_path"], "rb").read() == b"\xff\xd8picture" and p["picture"].startswith("data:image/jpeg"), (r, got))
row = dict((x["id"], x) for x in experts.results()["rows"])
check("the page can teach it", row["bee_keeping"]["teach"] and row["bee_keeping"]["about"] and row["weld_seams"]["camera"] and not row["driving"]["teach"] if "driving" in row else row["bee_keeping"]["teach"])
weight_index.idle_maintenance(force=True, now=time.time() + 90 * 86400)
check("tidying up leaves it alone", weight_index.get_index("bee_keeping") is not None and weight_index.get_index("weld_seams") is not None)
experts.start_over("bee_keeping", True)
check("deleted, nothing goes there any more", go("When do I harvest honey?")["index"] != "bee_keeping" and not [p for p in agent_router.router_training_pairs(500) if "bee_keeping" in p["reply"]],
      (go("When do I harvest honey?"), agent_router.router_training_pairs(500)[-3:]))

# ---- he runs for months
for i in range(100):
    lora_trainer.new_job("general", "x").update(state="done", finished_ts=time.time() - 7200 + i)
check("finished jobs don't pile up in memory", len(lora_trainer._JOBS) <= lora_trainer.KEEP_JOBS + 3, len(lora_trainer._JOBS))

# ---- what is remembered on the SSD
F = os.path.join(lora_trainer.TRAIN_DIR, "frozen")
for i in range(5):
    with open(F + "/%d.act" % i, "wb") as f:
        f.write(b"0" * 1048576)
    os.utime(F + "/%d.act" % i, (i + 1, i + 1))
open(F + "/other", "w").close()
lora_trainer.frozen_tidy(2)
check("the oldest go when it gets too much, nothing else", sorted(os.listdir(F)) == ["3.act", "4.act", "other"], os.listdir(F))
shutil.rmtree(W, ignore_errors=True)
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
