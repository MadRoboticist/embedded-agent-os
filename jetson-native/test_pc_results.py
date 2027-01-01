#!/usr/bin/env python3
"""Training results: friendly names and dispositions for this robot and his PCs, also for results saved earlier."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

TMP = tempfile.mkdtemp(prefix="pc-results-")
HERE = os.path.dirname(os.path.abspath(__file__))
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_CONFIG_DIR=os.path.join(TMP, "config"), HOME=TMP,
                  AGENT_TRAINING_QUEUE_PATH=os.path.join(TMP, "queue.json"))
sys.path.insert(0, HERE)
import pc_train
import lora_trainer as T
import weight_index

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def read(path):
    with open(path, "rb") as f:
        return f.read()


def save(rows):
    with open(T._history_path(), "w", encoding="utf-8") as f:
        json.dump(rows, f)


def record(state="done", kind="pc_test", index="general", kept=None, message="", pc=None, result=None, **more):
    if result is None:
        result = {"ok": state == "done"}
        if kept is not None:
            result["kept"] = kept
    job = dict({"kind": kind, "index": index, "state": state, "result": result, "message": message, "started_ts": time.time() - 270}, **more)
    if pc:
        job["pc_name"] = pc
    T._remember_job(job)
    return T.history()[0]


weight_index.ensure_index()
os.makedirs(T.TRAIN_DIR, exist_ok=True)
T.clear_history()

USED = "Weights from your PC: In use. On 11 lessons that were not sent his error fell from 2.12 to 1.22."
UNUSED = ("Weights from your PC: Not used, because he would pick the right skill less often (18 of 47 test questions, 41 now; "
          "worse for general talk, driving plans, small_talk, what he sees). His old weights stay.")

h = record(kept=True, message=USED, pc="LAPTOP-E332EKGJ")
shown = T.history_for_page()[0]
check("used weights are trained, by skill and PC", h["outcome"] == "trained" and h.get("pc_name") == "LAPTOP-E332EKGJ"
      and shown["result_title"] == "General talk on your Razer", shown)
h = record(index="router", kept=False, message=UNUSED, pc="KS_Robots", result={"ok": True, "kept": False, "steps": 3})
check("unused weights are not kept, even with steps", h["outcome"] == "rejected"
      and T.history_for_page()[0]["result_title"] == "Choosing the right skill on your KS_Robots", T.history_for_page()[0])
h = record(index="router", kept=True, message="Weights from your PC: Kept, but the word rules go on choosing until he is surer. ")
check("a kept skill chooser is trained", h["outcome"] == "trained" and T.history_for_page()[0]["result_title"] == "Choosing the right skill on your PC", h)
h = record(state="error", message="Test of the weights from your PC: The test failed.", pc="KS_Robots")
check("a failed test is not trained", h["outcome"] == "failed", h)
h = record(state="canceled", message="Training canceled", pc="LAPTOP-E332EKGJ", result={"ok": True, "kept": True})
check("a canceled one is canceled", h["outcome"] == "canceled", h)
h = record(message="His lessons are ready for your PC.")
check("packing lessons is not training", h["outcome"] == "prepared" and "pc_name" not in h, h)
h = record(message="Testing the weights from your PC: how good he is without them...")
check("an interrupted test is not yet", h["outcome"] == "later", h)

# The PC's name is taken from the run when the robot tests its weights.
pc_train._write({"runs": [{"id": "abc", "index": "general", "state": "testing", "began": 0, "pc_name": "LAPTOP-E332EKGJ"}], "past": []})
job = {"kind": "pc_test", "index": "general", "state": "running", "message": "Queued"}
pc_train.test(job)
check("missing weights from a PC are a failure", job.get("pc_name") == "LAPTOP-E332EKGJ" and job.get("outcome") == "failed", job)
job["state"] = "done"
T._remember_job(job)
check("and the results say so", T.history()[0]["outcome"] == "failed" and "are gone" in T.history()[0]["text"], T.history()[0])

# Saved before this change.
now = time.time()
legacy = [
    {"kind": "pc_test", "index": "general", "outcome": "nothing", "text": USED},
    {"kind": "pc_test", "index": "router", "outcome": "nothing", "text": UNUSED},
    {"kind": "pc_test", "index": "router", "outcome": "trained", "text": UNUSED},
    {"kind": "pc_test", "index": "general", "outcome": "failed", "text": "Training failed: boom"},
    {"kind": "pc_test", "index": "general", "outcome": "canceled", "text": "Training canceled"},
    {"kind": "pc_test", "index": "driving", "text": "In use."},
    {"kind": "pc_test", "index": "driving", "kept": False},
    {"kind": "pc_test", "text": USED},
    {"kind": "cloud_test", "index": "small_talk", "outcome": "nothing", "text": "Weights from Kaggle: Not used, because it was worse."},
]
for i, row in enumerate(legacy):
    row.update(at=now - 1000 * (i + 1), seconds=270)
save(legacy)
pc_train._write({"runs": [], "past": [{"id": "old", "index": "router", "ended": legacy[1]["at"] - 0.01,
                                       "said": UNUSED[len("Weights from your PC: "):], "pc_name": "LAPTOP-E332EKGJ"}]})
before = read(T._history_path())
shown = T.history_for_page()
check("saved results get their dispositions", [h["outcome"] for h in shown] ==
      ["trained", "rejected", "rejected", "failed", "canceled", "trained", "rejected", "trained", "rejected"], shown)
check("unknown PC is not guessed", shown[0]["result_title"] == "General talk on your PC", shown[0])
check("a saved result finds its PC among the last runs", shown[1]["result_title"] == "Choosing the right skill on your Razer", shown[1])
check("unknown skill has a friendly title", shown[7]["result_title"] == "Training on your PC", shown[7])
check("earlier cloud training has a friendly title", shown[8]["result_title"] == "Small talk on Kaggle", shown[8])
check("reading the results does not rewrite them", read(T._history_path()) == before)

with open(weight_index.INDEX_FILE, encoding="utf-8") as f:
    index = json.load(f)
index["adapters"].append({"id": "garage_doors", "name": "Opening garage doors"})
with open(weight_index.INDEX_FILE, "w", encoding="utf-8") as f:
    json.dump(index, f)

skills = [("driving", "Your driving"), ("router", "Choosing the right skill"), ("general", "General talk"), ("small_talk", "Small talk"),
          ("vision_scene", "What he sees"), ("vision_overlay", "Pointing things out"), ("robot_control", "Driving plans"),
          ("about_twisty", "Questions about himself"), ("garage_doors", "Opening garage doors")]
save([{"kind": "pc_test", "index": i, "outcome": "trained", "text": USED, "pc_name": "PC", "at": now, "seconds": 1} for i, _ in skills])
shown = T.history_for_page()
check("every skill has its friendly name", [h["result_title"] for h in shown] == [n + " on your PC" for _, n in skills], shown)

# Other jobs on the robot itself.
T.clear_history()
local = [
    ("fix_model", "Done. New reply from the updated weights is ready.", None, "trained"),
    ("fix_model", "Restored Fix model training done for index 'general'.", None, "trained"),
    ("web_learn", "Learned 'chairs' into index 'chairs' (4 pairs, 0 visual). LoRA active.", None, "trained"),
    ("camera_set", "Test pictures: 3.0 out of 10 before, 8.0 after. The new training is in use.", "new", "trained"),
    ("camera_set", "Test pictures: 8.0 out of 10 before, 3.0 after. That is no better, so the new training was not kept.", "before", "rejected"),
    ("router_train", "Choosing the right skill: not kept, because he did not do better.", False, "rejected"),
    ("lesson", "Trained, but the new weights were not kept: worse. His old weights stay.", False, "rejected"),
    ("router_train", "Choosing the right skill: all 5 questions right already, so nothing was trained.", None, "no_change"),
    ("exam", "He answered 8 of 10.", None, "tested"),
    ("method_trial", "Compared two methods.", None, "tested"),
    ("future_job_id", "", None, "no_change"),
]
for kind, message, kept, want in local:
    h = record(kind=kind, message=message, kept=kept)
    check("local %s: %s" % (kind, want), T.history_for_page()[0]["outcome"] == want, h)
h = record(kind="auto_incremental", message="Done", result={"ok": True, "steps": 4})
check("local training stays trained", h["outcome"] == "trained" and "pc_name" not in h, h)

save([{"kind": "drive_learn", "index": "driving", "outcome": "trained", "text": "Trained and in use."}] + legacy + [
    {"kind": "pc_test", "index": "general", "outcome": "failed", "text": "Training failed.", "at": now, "seconds": 5, "pc_name": "KS_Robots"},
    {"kind": "pc_test", "index": "driving", "outcome": "canceled", "text": "Training canceled.", "at": now, "seconds": 5},
] + [{"kind": k, "outcome": "nothing", "text": "", "at": now, "seconds": 1} for k in
     ("future_job_id", "job123_4", "fix_model", "web_learn", "auto_incremental", "lesson", "drive_contest", "camera_set", "router_train", "exam", "method_trial")]
  + [{"outcome": "nothing", "text": "", "at": now, "seconds": 1}])
shown = T.history_for_page()

node = shutil.which("node")
if node:
    with open(os.path.join(HERE, "web_ui.html"), encoding="utf-8") as f:
        html = f.read()
    kind_fn = html[html.index("function tmKind(j)"):html.index("function tmNum(")]
    load_fn = html[html.index("function resultsLoad()"):html.index("setInterval(resultsLoad, 5000);")]
    time_fn = next(l for l in html.splitlines() if l.startswith("function driveTime("))
    script = """
var jobs = %s, agentStopped = false, resultSig = '', summary = '';
function El() { this.children = []; this.innerText = ''; this.style = {}; }
El.prototype.appendChild = function(c) { this.children.push(c); };
function words(e) { return e.children.length ? e.children.map(words).join('') : e.innerText; }
var elements = {tmResults: new El(), resultsClear: new El()};
var document = {getElementById: function(id) { return elements[id]; }, createElement: function() { return new El(); },
                createTextNode: function(t) { var e = new El(); e.innerText = t; return e; }};
function trainingShown() { return true; }
function providerLabel(p) { return p; }
function listCut() {}
function sum(id, text) { summary = text; }
""" % json.dumps(shown) + kind_fn + time_fn + load_fn + """
function fetch() {
  var chain = {n: 0, then: function(f) { chain.n++; if (chain.n === 2) f({ok: true, jobs: jobs}); return chain; },
               catch: function(f) { return chain; }};
  return chain;
};
resultsLoad();
console.log(JSON.stringify({summary: summary, rows: elements.tmResults.children.map(function(r) {
  return {head: words(r.children[0]), color: r.children[0].children[0].style.color};
}), raw: jobs.map(function(j) { return tmKind(j); })}));
"""
    out = subprocess.check_output([node, "-e", script]).decode("utf-8")
    page = json.loads(out)
    rows = page["rows"]
    check("the page shows the same colors for PC and local training", len(rows) == len(shown)
          and rows[0] == {"head": "Trained · Your driving", "color": "#3ddc84"}
          and rows[1] == {"head": "Trained · General talk on your PC", "color": "#3ddc84"}
          and rows[2] == {"head": "Not kept · Choosing the right skill on your Razer", "color": "#ffd23f"}, rows)
    check("failures and cancellations are shown on the page", rows[4]["head"].startswith("Not trained · ") and rows[4]["color"] == "#ff8a80"
          and rows[5]["head"].startswith("Canceled · ") and rows[5]["color"] == "#9aa7b4", rows)
    check("no raw job id reaches the page", not any("_" in r["head"].replace("KS_Robots", "") or "job123" in r["head"] or "Finished" in r["head"] for r in rows)
          and not any("_" in k or "job123" in k for k in page["raw"]), page)
    for r in rows[:8]:
        print("  ", r["head"])
else:
    print("SKIP page rendering: node is not installed")

print("%d passed, %d failed" % (good, bad))
shutil.rmtree(TMP, ignore_errors=True)
sys.exit(1 if bad else 0)
