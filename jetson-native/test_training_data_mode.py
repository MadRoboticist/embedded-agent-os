#!/usr/bin/env python3
"""Training data type (text / images / mixed) and average seconds per step.

Python 3.6 compatible. Stdlib only. Does not run the trainer binary.
"""
import ast
import os
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="tx1_datamode_")
os.environ["HOME"] = os.path.join(TMP, "home")
os.makedirs(os.environ["HOME"])
os.environ["AGENT_WEIGHTS_ROOT"] = os.path.join(TMP, "weights")
os.makedirs(os.environ["AGENT_WEIGHTS_ROOT"])

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lora_trainer  # noqa: E402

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


for fn in ("lora_trainer.py", "test_training_data_mode.py"):
    src = open(os.path.join(HERE, fn)).read()
    tree = ast.parse(src)
    bad = []
    if hasattr(ast, "NamedExpr") and any(isinstance(n, ast.NamedExpr) for n in ast.walk(tree)):
        bad.append("walrus")
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names):
            bad.append("future annotations")
        if isinstance(n, ast.Attribute) and n.attr in ("removeprefix", "removesuffix"):
            bad.append(n.attr)
    check("py3.6 compat %s" % fn, not bad, bad)

info = lora_trainer.training_data_info
text = info([{"tokens": [1]}, {"tokens": [2]}, {"tokens": [3], "image_emb": ""}])
check("text-only batch -> text", text == {"visual_samples": 0, "total_samples": 3, "data_mode": "text"}, text)
imgs = info([{"image_emb": "/a.emb"}, {"image_emb": "/b.emb"}])
check("images-only batch -> images", imgs == {"visual_samples": 2, "total_samples": 2, "data_mode": "images"}, imgs)
mixed = info([{"image_emb": "/a.emb"}, {"tokens": [2]}, {"image_emb": "/c.emb"}, {"tokens": [4]}])
check("mixed batch -> mixed", mixed == {"visual_samples": 2, "total_samples": 4, "data_mode": "mixed"}, mixed)
empty = info([])
check("empty batch -> text with 0 samples", empty == {"visual_samples": 0, "total_samples": 0, "data_mode": "text"}, empty)

avg = lora_trainer.average_step_seconds
check("avg_step_s None at step 0", avg(12.0, 0) is None)
check("avg_step_s None when step missing", avg(12.0, None) is None)
check("avg_step_s step 1", avg(107.04, 1) == 107.0, avg(107.04, 1))
check("avg_step_s step 4", avg(430.0, 4) == 107.5, avg(430.0, 4))
check("avg_step_s negative elapsed clamped", avg(-3, 2) == 0.0)

# Job gets data info as soon as samples are built, and progress updates avg.
src = open(os.path.join(HERE, "lora_trainer.py")).read()
build_pos = src.find("samples = build_samples(index_id, pairs, ")
info_pos = src.find("data_info = training_data_info(samples)")
launch_pos = src.find("proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=log)")
check("data info computed right after samples are built", build_pos < info_pos < launch_pos)
check("data info stored on job before training starts", "update_job(job, avg_step_s=None, **data_info)" in src)
check("avg step uses trainer clock", "train_started_ts = t_start" in src and "_train_elapsed_for_avg(pr, train_started_ts)" in src)
check("final result includes data info and avg", "result.update(data_info)" in src and 'result["avg_step_s"]' in src)
check("last-run summary exposes new fields", '"visual_samples", "total_samples", "data_mode", "avg_step_s"' in src)

ui = open(os.path.join(HERE, "web_ui.html"), encoding="utf-8").read()
check("UI has Data cell", "tmCell('Data', tmDataLabel(j))" in ui)
check("UI has Avg / step cell", "tmCell('Avg / step', tmAvgStep(j))" in ui)
for label in ("Text only", "Images only", "Images + text ("):
    check("UI label %s" % label, label in ui)
check("UI avg fallback from elapsed/step", "Number(j.elapsed_s) / step" in ui)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
