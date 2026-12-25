#!/usr/bin/env python3
"""Step + LR scaling for --accum 4, passes math, Training Monitor accum label, FPS pill removal."""
import ast
import io
import json
import os
import sys
import tempfile

TMP = tempfile.mkdtemp(prefix="tx1_steps_")
HOME = os.path.join(TMP, "home")
ROOT = os.path.join(TMP, "weights")
os.makedirs(os.path.join(HOME, ".config", "agent"))
os.makedirs(ROOT)
os.environ["HOME"] = HOME
os.environ["AGENT_WEIGHTS_ROOT"] = ROOT
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ.pop("AGENT_TRAIN_ACCUM", None)
os.environ.pop("AGENT_TRAIN_MAX_STEPS", None)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import weight_index  # noqa: E402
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


for fn in ("lora_trainer.py", "agent_server.py", "test_step_scaling.py"):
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
        if isinstance(n, ast.keyword) and n.arg == "capture_output":
            bad.append("capture_output")
    check("py3.6 compat %s" % fn, not bad, bad)

srv = open(os.path.join(HERE, "web_ui.html"), encoding="utf-8").read()  # UI lives in web_ui.html
check("FPS pill removed from UI", "fpsPill" not in srv)
check("FPS ticker text removed", "cam ' + (s.camera_fps" not in srv)
check("Training Monitor shows samples/step", "samples/step" in srv)


def passes_of(opt, accum, n):
    return lora_trainer.training_passes(opt, accum, n)


# Live SmolVLM-500M sweep (default sample-step budget 24, base lr 0.0003):
# scaled optimizer steps + LR scaled by accum learned fully and kept general knowledge.
# name, n, raw budget, requested accum, expected steps, expected accum, expected lr
cases = [
    ("3-sample review", 3, 24, 4, 6, 3, 0.0009),
    ("6-sample batch", 6, 24, 4, 6, 4, 0.0012),
    ("8-sample fix", 8, 24, 4, 6, 4, 0.0012),
    ("16-sample web/idle", 16, 24, 4, 8, 4, 0.0012),
]
for name, n, raw, accum, want_steps, want_accum, want_lr in cases:
    eff = min(accum, n)
    opt = lora_trainer.scale_optimizer_steps(raw, n, eff)
    lr = lora_trainer.scale_lr_for_accum(0.0003, eff)
    p = passes_of(opt, eff, n)
    print("MATH %s: raw=%d n=%d accum=%d -> opt_steps=%d evals=%d passes=%.2f lr=%.4g" % (
        name, raw, n, eff, opt, opt * eff, p, lr))
    check("%s accum %d" % (name, want_accum), eff == want_accum, eff)
    check("%s uses %d optimizer steps" % (name, want_steps), opt == want_steps, opt)
    check("%s lr scaled to %.4g" % (name, want_lr), abs(lr - want_lr) < 1e-9, lr)
    # Larger batches stay at 2-4 passes; tiny 3-sample batches need the 6-step floor (6 passes).
    hi = 6.0 if n <= 3 else 4.0
    check("%s stays within 2-%.0f passes" % (name, hi), 2.0 - 1e-6 <= p <= hi + 1e-6, (opt, eff, p))
    check("%s far fewer sample evals than unscaled 24 x accum" % name, opt * eff < 24 * eff, opt * eff)

# Unscaled 24 optimizer steps * 4 / 16 = 6 passes: the bug David saw.
check("unscaled 24 steps on 16 samples would be 6 passes",
      abs((24 * 4) / 16.0 - 6.0) < 1e-9)

# fix_model_steps still returns the sample budget (at least 2 passes worth).
check("fix_model_steps 8-sample budget is at least 16",
      lora_trainer.fix_model_steps(8, 12) >= 16, lora_trainer.fix_model_steps(8, 12))
# Fix model with a 16-sample budget on 8 samples still gets the 6-step floor.
check("8-sample fix budget 16 still 6 optimizer steps",
      lora_trainer.scale_optimizer_steps(lora_trainer.fix_model_steps(8, 12), 8, 4) == 6,
      lora_trainer.scale_optimizer_steps(lora_trainer.fix_model_steps(8, 12), 8, 4))

# accum=1 keeps sample steps and the base learning rate.
opt1 = lora_trainer.scale_optimizer_steps(24, 16, 1)
check("accum=1 16-sample default is 2 passes", passes_of(opt1, 1, 16) == 2.0, (opt1, passes_of(opt1, 1, 16)))
check("accum=1 leaves lr unchanged", lora_trainer.scale_lr_for_accum(0.0003, 1) == 0.0003,
      lora_trainer.scale_lr_for_accum(0.0003, 1))
check("accum=2 scales lr to 0.0006", abs(lora_trainer.scale_lr_for_accum(0.0003, 2) - 0.0006) < 1e-12,
      lora_trainer.scale_lr_for_accum(0.0003, 2))
check("scaled lr capped at 0.0012", abs(lora_trainer.scale_lr_for_accum(0.0005, 4) - 0.0012) < 1e-12,
      lora_trainer.scale_lr_for_accum(0.0005, 4))
os.environ["AGENT_TRAIN_MAX_LR"] = "0.0008"
check("AGENT_TRAIN_MAX_LR overrides the cap", abs(lora_trainer.scale_lr_for_accum(0.0003, 4) - 0.0008) < 1e-12,
      lora_trainer.scale_lr_for_accum(0.0003, 4))
os.environ.pop("AGENT_TRAIN_MAX_LR", None)

# Small 3-sample batch with a large budget: capped at 5 passes, then floored to 6 steps.
opt_small = lora_trainer.scale_optimizer_steps(40, 3, 3)
check("small batch gets the 6-step floor", opt_small == 6, opt_small)
# Batches under 3 samples are not floored.
check("2-sample batch not floored", lora_trainer.scale_optimizer_steps(24, 2, 2) < 6,
      lora_trainer.scale_optimizer_steps(24, 2, 2))


# run_training integration with a fake trainer: capture --steps and --accum.
weight_index.ensure_index()
captured = {}


class FakeProc(object):
    def __init__(self, cmd):
        self.pid = 999999
        self.returncode = 0

        self.stdout = io.BytesIO(b'{"ok": true, "steps": 1, "samples": 1}\n')
        out = cmd[cmd.index("--out") + 1]
        with open(out, "wb") as f:
            f.write(b"GGUF" + bytes(16))
        sp = cmd[cmd.index("--samples") + 1]
        captured["samples"] = json.load(open(sp))["samples"]
        captured["steps"] = int(cmd[cmd.index("--steps") + 1])
        captured["accum"] = int(cmd[cmd.index("--accum") + 1]) if "--accum" in cmd else 1
        captured["lr"] = float(cmd[cmd.index("--lr") + 1])

    def poll(self):
        return 0


orig = {
    "bin": lora_trainer.trainer_binary,
    "model": lora_trainer.base_model_path,
    "build": lora_trainer.build_samples,
    "popen": lora_trainer.subprocess.Popen,
    "install": lora_trainer.install_lora,
    "ensure": lora_trainer.ensure_lora_loaded,
    "loaded": lora_trainer._loaded_paths,
}
fake_model = os.path.join(TMP, "fake.gguf")
open(fake_model, "wb").write(b"GGUF")
lora_trainer.trainer_binary = lambda: "/bin/true"
lora_trainer.base_model_path = lambda: fake_model
lora_trainer.build_samples = lambda index_id, pairs, base_url=None, max_tokens=256: [
    {"tokens": [1, 2, 3, 4], "loss_from": 2, "prompt": p["prompt"]} for p in pairs]
lora_trainer.subprocess.Popen = lambda cmd, stdout=None, stderr=None: FakeProc(cmd)
lora_trainer.install_lora = lambda index_id, tmp: (tmp, None)
lora_trainer.ensure_lora_loaded = lambda path, weights_changed=None: {"ok": True, "restarted": False}
lora_trainer._loaded_paths = lambda: []


def run_case(reason, pairs, hparams, focus=None):
    captured.clear()
    if focus is not None:
        lora_trainer.set_fix_batch_hint(focus_pairs=focus, new_count=len(focus))
    job = lora_trainer.new_job("general", "fix_model" if "fix model" in reason else "web_learn")
    res = lora_trainer.run_training("general", pairs=pairs, hparams=hparams, job=job, reason=reason)
    n = len(captured.get("samples") or [])
    accum = captured.get("accum", 1)
    steps = captured.get("steps", 0)
    p = (steps * accum) / float(max(1, n))
    return res, job, n, accum, steps, p


try:
    review = [{"prompt": "review q%d" % i, "reply": "review a%d" % i} for i in range(3)]
    res, job, n, accum, steps, p = run_case("fix model (review queue)", review, None, focus=review)
    print("RUN review: n=%d accum=%d steps=%d passes=%.2f msg=%s" % (n, accum, steps, p, job.get("message")))
    check("review keeps accum grouping", accum == min(4, max(1, n)), accum)
    check("review uses 6 optimizer steps (floor)", steps == 6, steps)
    check("review 2-6 passes", 2.0 - 1e-6 <= p <= 6.0 + 1e-6, (n, accum, steps, p))
    check("review lr scaled by accum 3 (0.0009)", abs(captured.get("lr", 0) - 0.0009) < 1e-9, captured.get("lr"))
    check("review result passes matches", abs(float(res.get("passes") or 0) - round(p, 2)) < 0.02, res.get("passes"))
    check("review job stores accum", job.get("accum") == accum, job.get("accum"))

    fix = [{"prompt": "fix q%d" % i, "reply": "fix a%d" % i} for i in range(8)]
    res, job, n, accum, steps, p = run_case("grok fix model", fix, {"steps": 12}, focus=fix)
    print("RUN fix: n=%d accum=%d steps=%d passes=%.2f batch=%s" % (n, accum, steps, p, res.get("batch")))
    check("fix keeps --accum 4 when batch >= 4", accum == 4, accum)
    check("fix 2-3 passes", 2.0 - 1e-6 <= p <= 4.0 + 1e-6, (n, accum, steps, p))
    check("fix steps 6", steps == 6, steps)
    check("fix lr scaled to 0.0012", abs(captured.get("lr", 0) - 0.0012) < 1e-9, captured.get("lr"))
    check("fix result reports scaled lr", abs(float(res.get("lr") or 0) - 0.0012) < 1e-9, res.get("lr"))
    batch = res.get("batch") or {}
    check("fix batch passes uses optimizer steps * accum",
          abs(float(batch.get("passes") or 0) - round(p, 2)) < 0.02, batch)

    web = [{"prompt": "web q%d" % i, "reply": "web a%d" % i} for i in range(16)]
    res, job, n, accum, steps, p = run_case("web_learn", web, {"steps": 24})
    print("RUN web: n=%d accum=%d steps=%d passes=%.2f" % (n, accum, steps, p))
    check("web keeps --accum 4", accum == 4, accum)
    check("web 2-3 passes", 2.0 - 1e-6 <= p <= 4.0 + 1e-6, (n, accum, steps, p))
    check("web optimizer steps far below unscaled 24", steps < 24, steps)
    check("web result reports accum", res.get("accum") == 4, res.get("accum"))
    check("web steps 8", steps == 8, steps)
    check("web lr scaled to 0.0012", abs(captured.get("lr", 0) - 0.0012) < 1e-9, captured.get("lr"))
    check("web job lr is the scaled lr", abs(float(job.get("lr") or 0) - 0.0012) < 1e-9, job.get("lr"))

    manual = [{"prompt": "man q%d" % i, "reply": "man a%d" % i} for i in range(16)]
    res, job, n, accum, steps, p = run_case("manual train", manual, {"steps": 40})
    print("RUN manual: n=%d accum=%d steps=%d passes=%.2f" % (n, accum, steps, p))
    check("manual custom steps still 2-4 passes", 2.0 - 1e-6 <= p <= 4.0 + 1e-6, (n, accum, steps, p))
finally:
    lora_trainer.trainer_binary = orig["bin"]
    lora_trainer.base_model_path = orig["model"]
    lora_trainer.build_samples = orig["build"]
    lora_trainer.subprocess.Popen = orig["popen"]
    lora_trainer.install_lora = orig["install"]
    lora_trainer.ensure_lora_loaded = orig["ensure"]
    lora_trainer._loaded_paths = orig["loaded"]

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
