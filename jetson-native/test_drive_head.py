#!/usr/bin/env python3
"""Tests for continuous driving & arm training (drive_head.py, 20 Hz recording, PC trainer, suggestions)."""
import json
import math
import os
import shutil
import sys
import tempfile
import time

import numpy as np

TMP = tempfile.mkdtemp(prefix="drive-head-test-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["ROBOT_RECORD"] = "1"

import drive_head
import drive_recorder as dr
import lora_trainer
import pc_train

passed = failed = 0


def check(name, cond, detail=""):
    global passed, failed
    if cond:
        passed += 1
        print("PASS %s" % name)
    else:
        failed += 1
        print("FAIL %s%s" % (name, (": %r" % (detail,)) if detail != "" else ""))


try:
    # 1. Safety: drive_head never imports motion/motor modules
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "drive_head.py"), encoding="utf-8") as f:
        dh_src = f.read()
    check("drive_head never touches motion or motor modules",
          all(("import " + m) not in dh_src for m in ("motion", "robolink", "robot_service", "drive_to")))

    # 2. Control vector & pull correction matches drive_recorder.stick()
    row = {"x": 80, "y": -20, "pull": 0.15, "dial": 7, "left": 0.6, "right": -0.3}
    cv = drive_head.control_vector(row)
    sx, sy = dr.stick(row)
    check("control_vector forward/turn matches pull-corrected stick()",
          abs(cv[0] - sx) < 1e-6 and abs(cv[1] - sy) < 1e-6, (cv, (sx, sy)))
    check("control_vector normalizes dial 0..14 and preserves arms",
          abs(cv[2] - 0.5) < 1e-6 and abs(cv[3] - 0.6) < 1e-6 and abs(cv[4] + 0.3) < 1e-6, cv)

    # 3. Resampling at 20 Hz vs 5 Hz (old recording compatibility)
    ctrl_20hz = [{"t": k * 0.05, "x": int(round(50 + 30 * math.sin(k * 0.1))), "y": int(round(20 * math.cos(k * 0.1))), "dial": 8, "left": 0.0, "right": 0.0} for k in range(60)]
    ctrl_5hz = ctrl_20hz[::4]
    t20 = drive_head.resample_controls(ctrl_20hz, 0.5)
    t5 = drive_head.resample_controls(ctrl_5hz, 0.5)
    check("resample_controls returns 10 x 5 trajectory on 20 Hz data",
          t20 is not None and len(t20) == 10 and all(len(s) == 5 for s in t20))
    check("resample_controls works on old 5 Hz data too",
          t5 is not None and len(t5) == 10 and max(abs(a[0] - b[0]) for a, b in zip(t20, t5)) < 0.08)

    # Segment classification
    arm_only = [[0.0, 0.0, 0.3, 0.7, 0.0]] * 10
    wait_only = [[0.0, 0.0, 0.3, 0.0, 0.0]] * 10
    both_seg = [[0.5, 0.1, 0.6, 0.0, -0.5]] * 10
    check("segment_kind classifies drive, arm, drive_arm, wait",
          [drive_head.segment_kind(x) for x in (t20, arm_only, both_seg, wait_only)] == ["drive", "arm", "drive_arm", "wait"])

    # 4. Old recording fallback (no controls.jsonl -> falls back to log.jsonl)
    old_dir = os.path.join(TMP, "old_session")
    os.makedirs(old_dir)
    with open(os.path.join(old_dir, "log.jsonl"), "w") as f:
        for r in ctrl_5hz:
            f.write(json.dumps(r) + "\n")
    got_old = drive_head.read_controls(old_dir)
    check("read_controls falls back to 5 Hz log.jsonl on old sessions", len(got_old) == len(ctrl_5hz))

    # 5. Live ~20 Hz recording alongside 5 Hz pictures
    state = {"c": {"by": "xbox", "x": 60, "y": -15, "dial": 9, "left": 0.0, "right": 0.0}}
    fake_jpg = b"\xff\xd8\xff\xd9"
    rec = dr.DriveRecorder(lambda: state["c"], lambda: fake_jpg)
    rec.start()
    time.sleep(1.3)
    state["c"] = {"by": "xbox", "x": 0, "y": 0, "dial": 9, "left": 0.0, "right": 0.0}
    time.sleep(2.3)
    rec.stop()
    sess_dirs = [os.path.join(dr.SESSIONS, n) for n in os.listdir(dr.SESSIONS)]
    check("20 Hz recording creates a session with controls.jsonl and log.jsonl",
          len(sess_dirs) == 1 and os.path.isfile(os.path.join(sess_dirs[0], "controls.jsonl")) and os.path.isfile(os.path.join(sess_dirs[0], "log.jsonl")))
    if sess_dirs:
        c_rows = drive_head.read_controls(sess_dirs[0])
        l_rows = dr.read_log(sess_dirs[0])
        check("controls.jsonl has significantly higher rate (~20 Hz) than 5 Hz log.jsonl",
              len(c_rows) >= len(l_rows) * 2.5, (len(c_rows), len(l_rows)))

    # 6. Context vector shape & bounds
    ctx = drive_head.context_vector({"dial": 7, "spin": 15.0, "rolls": 0.2, "scan": [100] * 36}, ("front", "floor"), (0.3, 1.2, 0.2), 3.0)
    check("context_vector has CTX_DIM=16 finite floats",
          len(ctx) == drive_head.CTX_DIM and all(math.isfinite(v) for v in ctx), ctx)

    # 7. Pure-numpy training, save/load, inference speed, and metrics
    rng = np.random.RandomState(42)
    emb_dim = 32
    n_train, n_test = 60, 20

    def make_dataset(n):
        embs = rng.randn(n, emb_dim).astype(np.float32) * 0.5
        ctxs = np.zeros((n, drive_head.CTX_DIM), dtype=np.float32)
        targets = np.zeros((n, drive_head.STEPS, drive_head.CHANNELS), dtype=np.float32)
        kinds = []
        for i in range(n):
            mode = i % 4
            if mode == 0:   # drive forward right
                embs[i, 0] += 2.0
                ctxs[i, 0], ctxs[i, 1], ctxs[i, 2], ctxs[i, 6] = 1.0, 0.3, 0.5, 0.6
                for k in range(drive_head.STEPS):
                    targets[i, k] = [0.7, 0.3, 0.6, 0.0, 0.0]
                kinds.append("drive")
            elif mode == 1: # drive forward left, slower dial
                embs[i, 1] += 2.0
                ctxs[i, 0], ctxs[i, 1], ctxs[i, 2], ctxs[i, 6] = 1.0, -0.3, 0.4, 0.3
                for k in range(drive_head.STEPS):
                    targets[i, k] = [0.5, -0.4, 0.3, 0.0, 0.0]
                kinds.append("drive")
            elif mode == 2: # arm up segment
                embs[i, 2] += 2.0
                ctxs[i, 0], ctxs[i, 6] = 0.0, 0.5
                for k in range(drive_head.STEPS):
                    targets[i, k] = [0.0, 0.0, 0.5, 0.8, 0.0]
                kinds.append("arm")
            else:           # wait segment
                embs[i, 3] += 2.0
                ctxs[i, 0], ctxs[i, 6] = 1.0, 0.4
                for k in range(drive_head.STEPS):
                    targets[i, k] = [0.0, 0.0, 0.4, 0.0, 0.0]
                kinds.append("wait")
        return embs, ctxs, targets, kinds

    tr_e, tr_c, tr_t, tr_k = make_dataset(n_train)
    te_e, te_c, te_t, te_k = make_dataset(n_test)

    head, info = drive_head.train_numpy(tr_e, tr_c, tr_t, tr_k, watch=(te_e[:8], te_c[:8], te_t[:8], te_k[:8]), epochs=120, lr=5e-3, seed=7)
    check("train_numpy converges and reduces loss", info["ok"] and info["loss_end"] < info["loss_start"] * 0.4, info)

    hp = os.path.join(TMP, "head_test.npz")
    head.save(hp)
    loaded = drive_head.DriveHead.load(hp)
    check("DriveHead saves and loads cleanly without pickle", loaded is not None and loaded.ok and loaded.emb_dim == emb_dim)

    t0 = time.monotonic()
    pred_one = loaded.predict_one(te_e[0], te_c[0])
    dt_ms = (time.monotonic() - t0) * 1000.0
    check("single inference is fast (<50 ms) and has shape (10, 5)", pred_one.shape == (10, 5) and dt_ms < 50.0, dt_ms)
    check("inference handles emb=None gracefully", loaded.predict_one(None, te_c[0]).shape == (10, 5))

    # 8. Judging & human-readable metrics
    test_samples = [{"emb": te_e[i], "ctx": te_c[i], "target": te_t[i], "kind": te_k[i]} for i in range(n_test)]
    why, metrics, summary = drive_head.judge_head(loaded, None, test_samples)
    check("judge_head accepts good trained head", why == "" and metrics["stick_mae"] < 0.15 and metrics["dial_within_1"] > 0.75, (why, metrics))
    check("format_metrics produces readable label", "Stick error" in summary and "dial within 1 step" in summary and "arm error" in summary, summary)

    # Worse head is refused against good old head
    bad_weights = dict((k, np.zeros_like(v) if k != "x_std" else np.ones_like(v)) for k, v in loaded.weights.items())
    bad_head = drive_head.DriveHead(weights=bad_weights, meta=loaded.meta)
    why_bad, _m_bad, _s_bad = drive_head.judge_head(bad_head, loaded, test_samples)
    check("judge_head refuses a worse head against existing good head", bool(why_bad), why_bad)

    # 9. Suggestions use numeric head when present and never act on motion
    rec2 = dr.DriveRecorder(lambda: None, lambda: None)
    check("set_suggest refused before anything learned", not rec2.set_suggest(True)["ok"])
    rec2.head = loaded
    check("set_suggest allowed when drive_head is loaded", rec2.set_suggest(True)["ok"])
    sug = drive_head.summarize_prediction(loaded.predict_one(te_e[0], te_c[0]))
    check("summarize_prediction returns aim, dial, arms, his, trajectory",
          len(sug["aim"]) == 2 and 0 <= sug["dial"] <= 14 and len(sug["arms"]) == 2 and len(sug["trajectory"]) == 10 and isinstance(sug["his"], str), sug)

    # 10. PC PyTorch trainer parity (if torch is installed in this env)
    try:
        import torch
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "pc"))
        import lora_train as pc_lt
        pc_dir = os.path.join(TMP, "pc_job")
        os.makedirs(os.path.join(pc_dir, "pictures"))
        spec_samples, spec_watch = [], []
        for i in range(n_train):
            np.repeat(tr_e[i:i + 1], 4, axis=0).astype("<f4").tofile(os.path.join(pc_dir, "pictures", "%d.emb" % i))
            spec_samples.append({"pictures": [i], "ctx": tr_c[i].tolist(), "target": tr_t[i].tolist(), "kind": tr_k[i]})
        for j in range(8):
            idx = n_train + j
            np.repeat(te_e[j:j + 1], 4, axis=0).astype("<f4").tofile(os.path.join(pc_dir, "pictures", "%d.emb" % idx))
            spec_watch.append({"pictures": [idx], "ctx": te_c[j].tolist(), "target": te_t[j].tolist(), "kind": te_k[j]})
        pc_res = pc_lt.train_drive_head("cpu", {"emb_dim": emb_dim, "samples": spec_samples, "watch": spec_watch}, pc_dir)
        pc_loaded = drive_head.DriveHead.load(os.path.join(pc_dir, "drive_head.npz"))
        pc_why, pc_m, pc_sum = drive_head.judge_head(pc_loaded, None, test_samples)
        check("PC PyTorch train_drive_head produces valid .npz loadable on TX1",
              pc_res.get("ok") and pc_loaded is not None and pc_why == "" and pc_m["stick_mae"] < 0.15, (pc_res, pc_why, pc_m))
    except ImportError:
        print("SKIP PC PyTorch train_drive_head test (torch not installed)")

    # 11. pc_train drive_head_file helper exists and version() works
    check("pc_train.drive_head_file and version() work",
          pc_train.drive_head_file("abc").endswith("pc_head_abc.npz") and len(pc_train.version()) == 12)

finally:
    shutil.rmtree(TMP, ignore_errors=True)

print("\n%d passed, %d failed" % (passed, failed))
sys.exit(1 if failed else 0)
