#!/usr/bin/env python3
"""
Continuous driving and arm action head for Twisty.

Predicts the next 1.0 s of analog controls (STEPS=10 steps x 5 channels:
forward, turn (pull-corrected), speed dial 0..1, left arm, right arm) from
pooled picture embeddings (.emb.bin) plus a compact 16-dim goal & sensor
context vector.

Trained on Dave's PCs (PyTorch in pc/lora_train.py) or locally via numpy
fallback, saved as a single self-contained .npz file (no pickle), and run on
the TX1 in pure numpy (<1 ms per inference). Never sends motor or arm commands.

Python 3.6 compatible.
"""
import bisect
import json
import math
import os
import time

import numpy as np

VERSION = 1
HORIZON_S = 1.0
STEPS = 10
CHANNELS = 5            # forward, turn, dial, left_arm, right_arm
CTX_DIM = 16
HIDDEN1 = 128
HIDDEN2 = 64
DIAL_MAX = 14.0
STICK_THRESH = 0.10
ARM_THRESH = 0.15
SMOOTH_BETA = 0.10
SMOOTH_WEIGHT = 0.25
JERK_WEIGHT = 0.02
MIN_TEST_SAMPLES = 4


def model_path(root=None):
    """Where the active drive head weights (.npz) live."""
    if root is None:
        import drive_recorder
        root = drive_recorder.ROOT
    return os.path.join(root, "drive_head.npz")


def read_controls(path):
    """Read ~20 Hz controls.jsonl if present, falling back to 5 Hz log.jsonl."""
    ctrl_file = os.path.join(path, "controls.jsonl")
    rows = []
    if os.path.isfile(ctrl_file):
        try:
            with open(ctrl_file, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except ValueError:
                        continue
                    if isinstance(r, dict) and "t" in r:
                        rows.append(r)
        except (OSError, IOError):
            rows = []
    if rows:
        rows.sort(key=lambda r: r["t"])
        return rows
    import drive_recorder
    fallback = drive_recorder.read_log(path)
    fallback.sort(key=lambda r: r.get("t", 0.0))
    return fallback


def control_vector(row):
    """One control row -> [forward, turn, dial, left_arm, right_arm].

    forward, turn, left_arm, right_arm are in [-1, 1]; dial is in [0, 1].
    turn is pull-corrected identically to drive_recorder.stick(row).
    """
    x = max(-1.0, min(1.0, float(row.get("x") or 0.0) / 100.0))
    y = float(row.get("y") or 0.0) / 100.0
    pull = float(row.get("pull") or 0.0)
    turn = max(-1.0, min(1.0, y + pull * x))
    dial = max(0.0, min(1.0, float(row.get("dial") or 0.0) / DIAL_MAX))
    left = max(-1.0, min(1.0, float(row.get("left") or 0.0)))
    right = max(-1.0, min(1.0, float(row.get("right") or 0.0)))
    return [x, turn, dial, left, right]


def resample_controls(ctrl_rows, t, horizon=HORIZON_S, steps=STEPS):
    """Resample the next horizon seconds of controls starting at t into steps x 5.

    Works on both 20 Hz controls.jsonl and 5 Hz log.jsonl (old recordings).
    Returns a list of steps lists of 5 floats, or None if coverage is missing.
    """
    if not ctrl_rows:
        return None
    ts = [float(r["t"]) for r in ctrl_rows]
    if ts[-1] < t - 0.25 or ts[0] > t + horizon + 0.25:
        return None
    vecs = [control_vector(r) for r in ctrl_rows]
    dt = float(horizon) / float(steps)
    out = []
    for k in range(steps):
        tk = t + (k + 0.5) * dt
        i = bisect.bisect_left(ts, tk)
        if i == 0:
            if ts[0] - tk > 0.45:
                return None
            v = list(vecs[0])
        elif i >= len(ts):
            if tk - ts[-1] > 0.45:
                return None
            v = list(vecs[-1])
        else:
            t0, t1 = ts[i - 1], ts[i]
            gap = t1 - t0
            if gap > 0.65:
                if tk - t0 <= 0.35:
                    v = list(vecs[i - 1])
                elif t1 - tk <= 0.35:
                    v = list(vecs[i])
                else:
                    return None
            elif gap < 1e-6:
                v = list(vecs[i])
            else:
                a = (tk - t0) / gap
                v = [vecs[i - 1][c] + a * (vecs[i][c] - vecs[i - 1][c]) for c in range(CHANNELS)]
        out.append([round(val, 4) for val in v])
    return out


def segment_kind(target):
    """Classify a (steps, 5) target trajectory as drive, arm, drive_arm, or wait."""
    has_drive = any(max(abs(s[0]), abs(s[1])) >= STICK_THRESH for s in target)
    has_arm = any(max(abs(s[3]), abs(s[4])) >= ARM_THRESH for s in target)
    if has_drive and has_arm:
        return "drive_arm"
    if has_arm:
        return "arm"
    if has_drive:
        return "drive"
    return "wait"


def context_vector(row, cameras=(), there=None, secs=1.0):
    """Build the fixed CTX_DIM=16 goal + sensor context vector."""
    has_goal = 1.0 if there is not None else 0.0
    right, forward, turn = there if there is not None else (0.0, 0.0, 0.0)
    goal_r = max(-3.0, min(3.0, float(right))) / 3.0
    goal_f = max(-3.0, min(3.0, float(forward))) / 3.0
    goal_sin = math.sin(float(turn))
    goal_cos = math.cos(float(turn)) - 1.0
    goal_s = min(10.0, max(0.0, float(secs))) / 10.0

    dial_now = max(0.0, min(1.0, float(row.get("dial") or 0.0) / DIAL_MAX))
    spin = max(-2.0, min(2.0, float(row.get("spin") or 0.0) / 90.0))
    rolls = max(-2.0, min(2.0, float(row.get("rolls") or 0.0)))

    some = [g for g in (row.get("scan"), row.get("deep")) if g and len(g) == 36]
    sectors = []
    for mid in (0, 9, 18, 27):
        far = [g[(mid + k) % 36] for g in some for k in range(-4, 5) if g[(mid + k) % 36]]
        sectors.append(1.0 / (1.0 + min(far) / 100.0) if far else 0.0)

    cams = set(cameras or ())
    cam_flags = [1.0 if "front" in cams else 0.0, 1.0 if "floor" in cams else 0.0, 1.0 if "back" in cams else 0.0]
    vec = [has_goal, goal_r, goal_f, goal_sin, goal_cos, goal_s, dial_now, spin, rolls] + sectors + cam_flags
    return [round(float(v), 5) for v in vec]


def pool_embedding(emb_paths, emb_width=None):
    """Mean-pool one or more .emb.bin files into a single 1D float32 vector."""
    if emb_width is None:
        import lora_trainer
        emb_width = lora_trainer.EMB_WIDTH
    pooled = []
    for p in emb_paths:
        if not p or not os.path.isfile(p):
            continue
        try:
            arr = np.fromfile(p, dtype="<f4")
        except (OSError, IOError, ValueError):
            continue
        if arr.size == 0 or arr.size % emb_width != 0:
            continue
        mat = arr.reshape(-1, emb_width)
        if not np.isfinite(mat).all():
            continue
        pooled.append(mat.mean(axis=0))
    if not pooled:
        return None
    return np.mean(pooled, axis=0).astype(np.float32)


def session_control_lessons(path):
    """Extract continuous (10 x 5) control lessons from a recorded drive folder.

    Works on both new ~20 Hz (controls.jsonl) and old 5 Hz (log.jsonl) sessions.
    Includes driving, wait, and arm-command segments.
    """
    import drive_recorder
    import goals
    if drive_recorder.read_labels(path)["stuck"]:
        return []
    rows = drive_recorder.read_log(path)
    if not rows:
        return []
    ctrl = read_controls(path)
    if not ctrl:
        return []
    moves = goals.went(path, rows, measure=False)
    out, last = [], None
    for i, row in enumerate(rows):
        if last is not None and row["t"] - last < drive_recorder.LOOKAHEAD_S:
            continue
        target = resample_controls(ctrl, row["t"])
        if target is None:
            continue
        kind = segment_kind(target)
        now = rows[i:i + 12]
        words = drive_recorder.main_move(now, row["t"]) or "wait"
        if kind == "arm":
            there, secs = None, HORIZON_S
            cam_order = ("front", "floor")
            prompt = drive_recorder.question(row, list(cam_order), (0.0, 0.0, 0.0), secs)
        else:
            if not moves:
                continue
            s = drive_recorder.main_stick(now, row["t"])
            order = goals.AHEAD_S if len(out) % 2 else goals.AHEAD_S[::-1]
            to = next(((th, sc) for th, sc in ((goals.ahead(rows, moves, i, sc), sc) for sc in order) if th and goals.tells(th, s)), None)
            if to is None:
                continue
            there, secs = to
            cam_order = ("front", "floor") if there[1] > -0.05 else ("front", "floor", "back")
            prompt = None
        seen = [(k, os.path.join(path, f)) for k, f in ((k, drive_recorder.shot(rows, i, k)) for k in cam_order) if f]
        if not seen or not all(os.path.isfile(f) for _, f in seen):
            continue
        cams = [k for k, _ in seen]
        if prompt is None:
            prompt = drive_recorder.question(row, cams, there, secs)
        last = row["t"]
        out.append({
            "frames": tuple(f for _, f in seen),
            "cameras": cams,
            "ctx": context_vector(row, cams, there, secs),
            "target": target,
            "kind": kind,
            "reply": "%s for 1 seconds" % words,
            "prompt": prompt,
            "t": row["t"],
            "drive": os.path.basename(path),
        })
    return out


def _sigmoid(x):
    x = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x))


def _smooth_l1(diff, beta=SMOOTH_BETA):
    abs_d = np.abs(diff)
    return np.where(abs_d < beta, 0.5 * (diff ** 2) / beta, abs_d - 0.5 * beta)


def _smooth_l1_grad(diff, beta=SMOOTH_BETA):
    abs_d = np.abs(diff)
    return np.where(abs_d < beta, diff / beta, np.sign(diff))


def _channel_weights(kinds):
    """Per-sample, per-channel weights handling drive, arm, and wait segments.

    Shape: (N, 1, CHANNELS).
    - Stick (0, 1): always 1.0
    - Dial (2): 0.5 on drive/drive_arm, 0.0 on wait/arm (dial irrelevant when stationary)
    - Arms (3, 4): 1.0 on arm/drive_arm, 0.5 on drive/wait (keeps arms quiet when driving)
    """
    n = len(kinds)
    w = np.zeros((n, 1, CHANNELS), dtype=np.float32)
    w[:, :, 0] = 1.0
    w[:, :, 1] = 1.0
    for i, k in enumerate(kinds):
        if k in ("drive", "drive_arm"):
            w[i, 0, 2] = 0.5
        if k in ("arm", "drive_arm"):
            w[i, 0, 3] = 1.0
            w[i, 0, 4] = 1.0
        else:
            w[i, 0, 3] = 0.5
            w[i, 0, 4] = 0.5
    return w


def _sample_weights(kinds):
    """Inverse-frequency segment balancing (capped at 4x) so arm/wait aren't drowned out."""
    counts = {}
    for k in kinds:
        counts[k] = counts.get(k, 0) + 1
    if not counts:
        return np.ones((0,), dtype=np.float32)
    mean_c = float(len(kinds)) / float(len(counts))
    w = np.array([min(4.0, mean_c / float(counts[k])) for k in kinds], dtype=np.float32)
    return w / max(float(w.mean()), 1e-6)


def compute_metrics(pred, target, kinds):
    """Compute scalar loss and human-readable numeric evaluation metrics."""
    pred = np.asarray(pred, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    n = pred.shape[0]
    if n == 0:
        return {"n": 0, "loss": float("inf")}

    cw = _channel_weights(kinds)
    sw = _sample_weights(kinds).reshape(n, 1, 1)
    main_loss = float(np.mean(sw * cw * _smooth_l1(pred - target)))

    diff_p = pred[:, 1:, :] - pred[:, :-1, :]
    diff_t = target[:, 1:, :] - target[:, :-1, :]
    smooth_loss = float(np.mean(sw * cw * _smooth_l1(diff_p - diff_t)))

    if pred.shape[1] >= 3:
        jerk_p = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
        jerk_loss = float(np.mean(jerk_p ** 2))
    else:
        jerk_loss = 0.0

    total_loss = main_loss + SMOOTH_WEIGHT * smooth_loss + JERK_WEIGHT * jerk_loss

    stick_mae = float(np.mean(np.abs(pred[:, :, :2] - target[:, :, :2])))
    arm_mae = float(np.mean(np.abs(pred[:, :, 3:5] - target[:, :, 3:5])))

    drive_idx = [i for i, k in enumerate(kinds) if k in ("drive", "drive_arm")]
    if drive_idx:
        d_err = np.abs(pred[drive_idx, :, 2] - target[drive_idx, :, 2]) * DIAL_MAX
        dial_mae_steps = float(np.mean(d_err))
        dial_within_1 = float(np.mean(d_err <= 1.0))
    else:
        dial_mae_steps = None
        dial_within_1 = None

    arm_idx = [i for i, k in enumerate(kinds) if k in ("arm", "drive_arm")]
    arm_active_mae = float(np.mean(np.abs(pred[arm_idx, :, 3:5] - target[arm_idx, :, 3:5]))) if arm_idx else None

    human_rough = float(np.mean(np.abs(diff_t[:, :, :2])))
    model_rough = float(np.mean(np.abs(diff_p[:, :, :2])))
    smooth_ratio = model_rough / max(human_rough, 0.005) if human_rough >= 0.002 else None

    return {
        "n": int(n),
        "loss": round(total_loss, 5),
        "stick_mae": round(stick_mae, 4),
        "dial_mae_steps": None if dial_mae_steps is None else round(dial_mae_steps, 3),
        "dial_within_1": None if dial_within_1 is None else round(dial_within_1, 4),
        "arm_mae": round(arm_mae, 4),
        "arm_active_mae": None if arm_active_mae is None else round(arm_active_mae, 4),
        "human_roughness": round(human_rough, 4),
        "model_roughness": round(model_rough, 4),
        "smoothness_ratio": None if smooth_ratio is None else round(smooth_ratio, 3),
        "drive_n": len(drive_idx),
        "arm_n": len(arm_idx),
    }


def format_metrics(m):
    """Readable summary string in Twisty's training results style."""
    if not m or not m.get("n"):
        return "No test samples"
    parts = ["Stick error %d%%" % int(round(100.0 * m["stick_mae"]))]
    if m.get("dial_within_1") is not None:
        parts.append("dial within 1 step %d%%" % int(round(100.0 * m["dial_within_1"])))
    arm_val = m["arm_active_mae"] if m.get("arm_active_mae") is not None else m.get("arm_mae")
    if arm_val is not None:
        parts.append("arm error %d%%" % int(round(100.0 * arm_val)))
    if m.get("smoothness_ratio") is not None:
        parts.append("smoothness %.2fx human" % m["smoothness_ratio"])
    return ", ".join(parts)


class DriveHead(object):
    """Compact MLP action head: (pooled_emb + ctx) -> (STEPS, CHANNELS) controls."""

    def __init__(self, weights=None, meta=None):
        self.weights = weights or {}
        self.meta = dict(meta or {})
        self.ok = bool(self.weights and all(k in self.weights for k in ("x_mean", "x_std", "w1", "b1", "w2", "b2", "w3", "b3")))

    @property
    def emb_dim(self):
        return int(self.meta.get("emb_dim") or 0)

    @property
    def ctx_dim(self):
        return int(self.meta.get("ctx_dim") or CTX_DIM)

    @property
    def steps(self):
        return int(self.meta.get("steps") or STEPS)

    def predict_batch(self, embs, ctxs):
        """Run numpy forward pass. embs: (N, D) or None, ctxs: (N, CTX_DIM). Returns (N, STEPS, CHANNELS)."""
        if not self.ok:
            raise RuntimeError("DriveHead is not loaded")
        ctxs = np.asarray(ctxs, dtype=np.float32)
        n = ctxs.shape[0]
        if embs is None:
            embs = np.zeros((n, self.emb_dim), dtype=np.float32)
        else:
            embs = np.asarray(embs, dtype=np.float32)
            if embs.ndim == 1:
                embs = embs.reshape(1, -1)
        x = np.concatenate([embs, ctxs], axis=1)
        w = self.weights
        x = (x - w["x_mean"]) / w["x_std"]
        h1 = np.maximum(0.0, np.dot(x, w["w1"]) + w["b1"])
        h2 = np.maximum(0.0, np.dot(h1, w["w2"]) + w["b2"])
        raw = (np.dot(h2, w["w3"]) + w["b3"]).reshape(n, self.steps, CHANNELS)
        out = np.empty_like(raw)
        out[:, :, 0] = np.tanh(raw[:, :, 0])
        out[:, :, 1] = np.tanh(raw[:, :, 1])
        out[:, :, 2] = _sigmoid(raw[:, :, 2])
        out[:, :, 3] = np.tanh(raw[:, :, 3])
        out[:, :, 4] = np.tanh(raw[:, :, 4])
        return out

    def predict_one(self, emb, ctx):
        """Predict (STEPS, CHANNELS) for a single moment. emb may be None."""
        c = np.asarray(ctx, dtype=np.float32).reshape(1, -1)
        e = None if emb is None else np.asarray(emb, dtype=np.float32).reshape(1, -1)
        return self.predict_batch(e, c)[0]

    def save(self, path):
        """Atomically save weights + meta to .npz (no pickle)."""
        folder = os.path.dirname(os.path.abspath(path))
        if folder and not os.path.isdir(folder):
            os.makedirs(folder)
        payload = dict((k, np.asarray(v, dtype=np.float32)) for k, v in self.weights.items())
        payload["meta"] = np.array(json.dumps(self.meta, sort_keys=True))
        tmp = path + ".tmp"
        with open(tmp, "wb") as f:
            np.savez(f, **payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)

    @classmethod
    def load(cls, path):
        """Load DriveHead from .npz, or return None if missing/invalid."""
        if not path or not os.path.isfile(path):
            return None
        try:
            with np.load(path, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
                keys = ("x_mean", "x_std", "w1", "b1", "w2", "b2", "w3", "b3")
                weights = dict((k, np.array(z[k], dtype=np.float32)) for k in keys)
                for v in weights.values():
                    if not np.isfinite(v).all():
                        return None
                return cls(weights=weights, meta=meta)
        except Exception:
            return None


def summarize_prediction(pred):
    """Turn a (STEPS, CHANNELS) prediction into suggestion dict fields.

    Returns {"aim": [fwd, turn], "dial": int, "arms": [left, right],
             "his": str, "trajectory": [[...], ...]}.
    """
    import drive_recorder
    pred = np.asarray(pred, dtype=np.float32)
    # Use the mean of the first half (next 0.5 s) for immediate stick/arm feel,
    # and full 1.0 s for dial stability.
    near = pred[:max(1, pred.shape[0] // 2)]
    fwd = float(np.mean(near[:, 0]))
    turn = float(np.mean(near[:, 1]))
    dial = int(round(float(np.mean(pred[:, 2])) * DIAL_MAX))
    dial = max(0, min(int(DIAL_MAX), dial))
    left = float(np.mean(near[:, 3]))
    right = float(np.mean(near[:, 4]))

    row_like = {"x": fwd * 100.0, "y": turn * 100.0, "dial": dial, "left": left, "right": right}
    words = drive_recorder.move_words(row_like)
    his = drive_recorder.kind(words) or words
    return {
        "aim": [round(fwd, 2), round(turn, 2)],
        "dial": dial,
        "arms": [round(left, 2), round(right, 2)],
        "his": his,
        "words": words,
        "trajectory": [[round(float(v), 3) for v in step] for step in pred],
    }


def train_numpy(embs, ctxs, targets, kinds, watch=None, epochs=120, lr=3e-3, seed=7, emb_dropout=0.10):
    """Pure-numpy Adam trainer matching the PyTorch PC trainer architecture & loss.

    Used on TX1 local training fallback and in unit tests. Returns (DriveHead, info).
    """
    embs = np.asarray(embs, dtype=np.float32)
    ctxs = np.asarray(ctxs, dtype=np.float32)
    targets = np.asarray(targets, dtype=np.float32)
    n, emb_dim = embs.shape
    ctx_dim = ctxs.shape[1]
    in_dim = emb_dim + ctx_dim
    out_dim = STEPS * CHANNELS

    x_raw = np.concatenate([embs, ctxs], axis=1)
    x_mean = x_raw.mean(axis=0).astype(np.float32)
    x_std = np.maximum(x_raw.std(axis=0), 1e-3).astype(np.float32)
    x_train = (x_raw - x_mean) / x_std

    rng = np.random.RandomState(seed)
    w1 = (rng.randn(in_dim, HIDDEN1) * math.sqrt(2.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(HIDDEN1, dtype=np.float32)
    w2 = (rng.randn(HIDDEN1, HIDDEN2) * math.sqrt(2.0 / HIDDEN1)).astype(np.float32)
    b2 = np.zeros(HIDDEN2, dtype=np.float32)
    w3 = (rng.randn(HIDDEN2, out_dim) * math.sqrt(1.0 / HIDDEN2)).astype(np.float32)
    b3 = np.zeros(out_dim, dtype=np.float32)

    params = [w1, b1, w2, b2, w3, b3]
    m_opt = [np.zeros_like(p) for p in params]
    v_opt = [np.zeros_like(p) for p in params]

    cw = _channel_weights(kinds)
    sw = _sample_weights(kinds).reshape(n, 1, 1)
    scale = (sw * cw) / float(n * STEPS * CHANNELS)
    scale_diff = (sw * cw) * (SMOOTH_WEIGHT / float(n * max(1, STEPS - 1) * CHANNELS))

    w_watch = None
    if watch and len(watch[0]) > 0:
        we, wc, wt, wk = watch
        w_watch = (np.asarray(we, dtype=np.float32), np.asarray(wc, dtype=np.float32), np.asarray(wt, dtype=np.float32), list(wk))

    best_loss = float("inf")
    best_params = None
    loss_start = None
    loss_end = None
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for ep in range(1, epochs + 1):
        x_in = x_train
        if emb_dropout > 0.0 and emb_dim > 0 and n >= 4:
            drop_mask = (rng.rand(n) < emb_dropout)
            if drop_mask.any():
                x_in = x_train.copy()
                x_in[drop_mask, :emb_dim] = 0.0

        z1 = np.dot(x_in, w1) + b1
        h1 = np.maximum(0.0, z1)
        z2 = np.dot(h1, w2) + b2
        h2 = np.maximum(0.0, z2)
        raw = (np.dot(h2, w3) + b3).reshape(n, STEPS, CHANNELS)

        pred = np.empty_like(raw)
        pred[:, :, 0] = np.tanh(raw[:, :, 0])
        pred[:, :, 1] = np.tanh(raw[:, :, 1])
        pred[:, :, 2] = _sigmoid(raw[:, :, 2])
        pred[:, :, 3] = np.tanh(raw[:, :, 3])
        pred[:, :, 4] = np.tanh(raw[:, :, 4])

        # Loss & gradient wrt pred
        diff = pred - targets
        d_pred = scale * _smooth_l1_grad(diff)

        dp = pred[:, 1:, :] - pred[:, :-1, :]
        dt = targets[:, 1:, :] - targets[:, :-1, :]
        g_diff = scale_diff * _smooth_l1_grad(dp - dt)
        d_pred[:, 1:, :] += g_diff
        d_pred[:, :-1, :] -= g_diff

        if STEPS >= 3 and JERK_WEIGHT > 0.0:
            jp = pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]
            g_j = (2.0 * JERK_WEIGHT / float(n * (STEPS - 2) * CHANNELS)) * jp
            d_pred[:, 2:, :] += g_j
            d_pred[:, 1:-1, :] -= 2.0 * g_j
            d_pred[:, :-2, :] += g_j

        # Chain rule through output activations
        d_raw = np.empty_like(d_pred)
        for c in (0, 1, 3, 4):
            d_raw[:, :, c] = d_pred[:, :, c] * (1.0 - pred[:, :, c] ** 2)
        d_raw[:, :, 2] = d_pred[:, :, 2] * pred[:, :, 2] * (1.0 - pred[:, :, 2])
        d_raw = d_raw.reshape(n, out_dim)

        gw3 = np.dot(h2.T, d_raw) + 1e-4 * w3
        gb3 = d_raw.sum(axis=0)
        dh2 = np.dot(d_raw, w3.T) * (z2 > 0.0)
        gw2 = np.dot(h1.T, dh2) + 1e-4 * w2
        gb2 = dh2.sum(axis=0)
        dh1 = np.dot(dh2, w2.T) * (z1 > 0.0)
        gw1 = np.dot(x_in.T, dh1) + 1e-4 * w1
        gb1 = dh1.sum(axis=0)

        grads = [gw1, gb1, gw2, gb2, gw3, gb3]
        for idx, (p, g) in enumerate(zip(params, grads)):
            m_opt[idx] = beta1 * m_opt[idx] + (1.0 - beta1) * g
            v_opt[idx] = beta2 * v_opt[idx] + (1.0 - beta2) * (g * g)
            m_hat = m_opt[idx] / (1.0 - beta1 ** ep)
            v_hat = v_opt[idx] / (1.0 - beta2 ** ep)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

        if ep == 1 or ep == epochs or ep % 10 == 0:
            tr_m = compute_metrics(pred, targets, kinds)
            if loss_start is None:
                loss_start = tr_m["loss"]
            loss_end = tr_m["loss"]
            score_loss = tr_m["loss"]
            if w_watch is not None:
                tmp_head = DriveHead(
                    weights={"x_mean": x_mean, "x_std": x_std, "w1": w1, "b1": b1, "w2": w2, "b2": b2, "w3": w3, "b3": b3},
                    meta={"emb_dim": emb_dim, "ctx_dim": ctx_dim, "steps": STEPS},
                )
                wp = tmp_head.predict_batch(w_watch[0], w_watch[1])
                score_loss = compute_metrics(wp, w_watch[2], w_watch[3])["loss"]
            if score_loss < best_loss:
                best_loss = score_loss
                best_params = [p.copy() for p in params]

    chosen = best_params if best_params is not None else params
    weights = {
        "x_mean": x_mean, "x_std": x_std,
        "w1": chosen[0], "b1": chosen[1],
        "w2": chosen[2], "b2": chosen[3],
        "w3": chosen[4], "b3": chosen[5],
    }
    meta = {
        "version": VERSION,
        "emb_dim": int(emb_dim),
        "ctx_dim": int(ctx_dim),
        "steps": int(STEPS),
        "channels": int(CHANNELS),
        "trained_at": time.time(),
        "source": "tx1-numpy",
        "lessons": int(n),
    }
    head = DriveHead(weights=weights, meta=meta)
    return head, {"ok": True, "loss_start": loss_start, "loss_end": loss_end, "watch_loss": round(best_loss, 5), "lessons": int(n)}


def evaluate_head(head, test_samples):
    """Evaluate a DriveHead on a list of test sample dicts with emb, ctx, target, kind."""
    if not head or not head.ok or not test_samples:
        return None
    embs = np.stack([s["emb"] for s in test_samples], axis=0)
    ctxs = np.stack([np.asarray(s["ctx"], dtype=np.float32) for s in test_samples], axis=0)
    targets = np.stack([np.asarray(s["target"], dtype=np.float32) for s in test_samples], axis=0)
    kinds = [s["kind"] for s in test_samples]
    pred = head.predict_batch(embs, ctxs)
    return compute_metrics(pred, targets, kinds)


def judge_head(candidate, old_head, test_samples):
    """Judge candidate DriveHead on held-out test drives.

    Returns (why, metrics, summary_text). why == "" means keep candidate.
    Never discards any lessons.
    """
    if not candidate or not candidate.ok:
        return "the drive head weights are missing or invalid", {}, ""
    if len(test_samples) < MIN_TEST_SAMPLES:
        return "", {"n": len(test_samples), "note": "still learning"}, "Still learning (%d test moments so far)" % len(test_samples)
    new_m = evaluate_head(candidate, test_samples)
    if not new_m or not math.isfinite(new_m["loss"]):
        return "the drive head gave unusable numbers", {}, ""
    summary = format_metrics(new_m)
    if old_head and old_head.ok and old_head.emb_dim == candidate.emb_dim:
        old_m = evaluate_head(old_head, test_samples)
        if old_m and math.isfinite(old_m["loss"]) and new_m["loss"] > old_m["loss"] * 1.05 + 0.005:
            why = "the new drive head was worse on test drives (%s; loss %.3f vs %.3f before)" % (summary, new_m["loss"], old_m["loss"])
            return why, new_m, summary
    else:
        # Compare against a trivial zero-stick / mid-dial baseline
        targets = np.stack([np.asarray(s["target"], dtype=np.float32) for s in test_samples], axis=0)
        kinds = [s["kind"] for s in test_samples]
        zero_pred = np.zeros_like(targets)
        zero_pred[:, :, 2] = 0.5
        base_m = compute_metrics(zero_pred, targets, kinds)
        if new_m["loss"] > base_m["loss"] * 1.25 + 0.05:
            why = "the new drive head did worse than standing still (%s)" % summary
            return why, new_m, summary
    return "", new_m, summary
