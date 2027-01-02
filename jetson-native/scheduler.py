"""Adaptive LQR-style task scheduler for Twisty (TX1, Python 3.6 compatible).

Defaults OFF (AGENT_ADAPTIVE_SCHEDULER=0). A saved choice from Settings (scheduler.json) wins over that initial value. When disabled or on any error, every
hook returns None so callers fall back to their existing fixed yield/throttle
behavior.

State vector x (7 metrics):
  0: look_age      (s)   age of latest sensor around/look snapshot
  1: wheel_late    (s)   recent wheel command loop gap
  2: drive_steps_s (Hz)  drive steering loop rate (active only while driving)
  3: voice_lag     (s)   recent microphone/voice loop gap
  4: cpu_load      (0-1) system CPU utilization fraction
  5: gpu_load      (0-1) TX1 GPU utilization fraction (from 4 Hz sampler)
  6: ram_used      (0-1) system RAM utilization fraction (plus free_ram_mb supervisor)

Control inputs u (6 knobs):
  0: detect_hz     [0.0, 5.0]  TensorRT detector target rate (Hz)
  1: faces_hz      [0.0, 2.0]  face recognition rate (Hz)
  2: weld_duty     [0.0, 1.0]  welder background duty cycle
  3: stitch_duty   [0.0, 1.0]  background stitching/compare duty cycle
  4: goals_duty    [0.0, 1.0]  goals/lesson background duty cycle
  5: draw_duty     [0.0, 1.0]  walls/map drawing duty cycle

Safety loops (wheels, steering, sensors, stop words) have hard floors that are
never throttled by this scheduler.

Python 3.6 compatible, standard library only. Test: test_scheduler.py
"""
import json
import math
import os
import threading
import time

ENV_VAR = "AGENT_ADAPTIVE_SCHEDULER"
SETTINGS = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "scheduler.json")
STEP_S = 0.5

MODES = ("idle", "driving", "planning", "listening")
STATE_KEYS = ("look_age", "wheel_late", "drive_steps_s", "voice_lag", "cpu_load", "gpu_load", "ram_used")
KNOB_KEYS = ("detect_hz", "faces_hz", "weld_duty", "stitch_duty", "goals_duty", "draw_duty")

# Hard minimums for safety-critical loops: never reduced by the scheduler.
SAFETY_FLOORS = {
    "wheels_hz": 20.0,
    "steering_hz": 10.0,
    "sensors_hz": 5.0,
    "stop_words_enabled": True,
}

# Hard bounds for scheduler knobs
KNOB_BOUNDS = {
    "detect_hz": (0.0, 5.0),
    "faces_hz": (0.0, 2.0),
    "weld_duty": (0.0, 1.0),
    "stitch_duty": (0.0, 1.0),
    "goals_duty": (0.0, 1.0),
    "draw_duty": (0.0, 1.0),
}

# Feedforward operating points u_ff by mode
U_FF = {
    "idle":      {"detect_hz": 2.0, "faces_hz": 0.8, "weld_duty": 0.50, "stitch_duty": 0.60, "goals_duty": 0.40, "draw_duty": 0.50},
    "driving":   {"detect_hz": 1.0, "faces_hz": 0.0, "weld_duty": 0.00, "stitch_duty": 0.10, "goals_duty": 0.00, "draw_duty": 0.15},
    "planning":  {"detect_hz": 0.5, "faces_hz": 0.0, "weld_duty": 0.00, "stitch_duty": 0.10, "goals_duty": 0.00, "draw_duty": 0.10},
    "listening": {"detect_hz": 1.0, "faces_hz": 0.5, "weld_duty": 0.10, "stitch_duty": 0.20, "goals_duty": 0.10, "draw_duty": 0.20},
}

# Mode-specific upper caps so background work stays polite in critical modes
MODE_CAPS = {
    "idle":      {"detect_hz": 5.0, "faces_hz": 2.0, "weld_duty": 1.0, "stitch_duty": 1.0, "goals_duty": 1.0, "draw_duty": 1.0},
    "driving":   {"detect_hz": 2.5, "faces_hz": 0.2, "weld_duty": 0.1, "stitch_duty": 0.25, "goals_duty": 0.1, "draw_duty": 0.30},
    "planning":  {"detect_hz": 1.5, "faces_hz": 0.2, "weld_duty": 0.1, "stitch_duty": 0.25, "goals_duty": 0.1, "draw_duty": 0.25},
    "listening": {"detect_hz": 2.5, "faces_hz": 1.0, "weld_duty": 0.3, "stitch_duty": 0.40, "goals_duty": 0.3, "draw_duty": 0.40},
}

# Reference targets x_ref by mode
X_REF = {
    "idle":      {"look_age": 1.0, "wheel_late": 0.06, "drive_steps_s": 0.0, "voice_lag": 0.50, "cpu_load": 0.80, "gpu_load": 0.75, "ram_used": 0.78},
    "driving":   {"look_age": 0.5, "wheel_late": 0.03, "drive_steps_s": 8.0, "voice_lag": 0.40, "cpu_load": 0.70, "gpu_load": 0.75, "ram_used": 0.78},
    "planning":  {"look_age": 0.5, "wheel_late": 0.04, "drive_steps_s": 0.0, "voice_lag": 0.40, "cpu_load": 0.70, "gpu_load": 0.75, "ram_used": 0.78},
    "listening": {"look_age": 1.0, "wheel_late": 0.05, "drive_steps_s": 0.0, "voice_lag": 0.25, "cpu_load": 0.75, "gpu_load": 0.75, "ram_used": 0.78},
}

# Error normalization scales
X_SCALE = (1.0, 0.05, 4.0, 0.5, 0.25, 0.25, 0.15)

# Nominal quadratic state weights Q0, bounds [Q_MIN, Q_MAX], and input weights R
Q0 = (4.0, 5.0, 3.0, 3.0, 2.0, 2.0, 4.0)
Q_MIN = (1.0, 2.0, 1.0, 1.0, 0.5, 0.5, 2.0)
Q_MAX = (16.0, 20.0, 12.0, 12.0, 8.0, 8.0, 16.0)
R_WEIGHTS = (0.3, 0.4, 0.2, 0.2, 0.2, 0.2)

# Base feedback gain matrix K[knob][state]: how much each state error throttles each knob.
# Rows: detect_hz, faces_hz, weld_duty, stitch_duty, goals_duty, draw_duty
# Cols: look_age, wheel_late, drive_steps_s, voice_lag, cpu_load, gpu_load, ram_used
K_BASE = (
    (0.60, 0.40, 0.40, 0.30, 0.45, 1.20, 0.80),   # detect_hz (GPU-heavy, modest CPU)
    (0.35, 0.30, 0.30, 0.25, 0.60, 0.10, 0.40),   # faces_hz (CPU-heavy)
    (0.45, 0.45, 0.45, 0.35, 0.55, 0.00, 0.45),   # weld_duty (CPU-heavy)
    (0.45, 0.40, 0.40, 0.30, 0.50, 0.00, 0.40),   # stitch_duty (CPU-heavy)
    (0.35, 0.35, 0.35, 0.25, 0.45, 0.00, 0.40),   # goals_duty (CPU-heavy)
    (0.35, 0.30, 0.30, 0.25, 0.45, 0.00, 0.35),   # draw_duty (CPU-heavy)
)

RAM_FLOOR_MB = 450.0
RAM_CRITICAL_MB = 320.0


def _finite(v, default=0.0):
    try:
        f = float(v)
        if math.isnan(f) or math.isinf(f):
            return float(default)
        return f
    except (TypeError, ValueError):
        return float(default)


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def env_enabled():
    val = str(os.environ.get(ENV_VAR, "0")).strip().lower()
    return val in ("1", "true", "yes", "on")


class AdaptiveScheduler(object):
    """LQR-style adaptive scheduler with feedforward by mode, RAM supervisor, and safe online weight adaptation."""

    def __init__(self, enabled=None, sampler=None, low_ram_cb=None, clock=time.monotonic):
        self._lock = threading.RLock()
        self._enabled = env_enabled() if enabled is None else bool(enabled)
        self._sampler = sampler
        self._low_ram_cb = low_ram_cb
        self._clock = clock
        self._q = list(Q0)
        self._ema_e2 = [0.0] * len(STATE_KEYS)
        self._mode = "idle"
        self._knobs = dict(U_FF["idle"])
        self._last_state = dict((k, 0.0) for k in STATE_KEYS)
        self._last_cost = 0.0
        self._last_at = 0.0
        self._ram_emergency = False
        self._errors = 0
        self._stop = threading.Event()
        self._thread = None
        self._failed = False
        self._generation = 0
        self._spent = {"fixed": 0.0, "adaptive": 0.0}
        self._since = clock()
        self._wake = threading.Event()

    def mode(self):
        """What is in use now: "adaptive", or "fixed" when off or after an error."""
        return "adaptive" if self._enabled and not self._failed else "fixed"

    def _account(self):
        now = self._clock()
        self._spent[self.mode()] += max(0.0, now - self._since)
        self._since = now

    def spent(self):
        with self._lock:
            self._account()
            return dict((k, round(v, 1)) for k, v in self._spent.items())

    def is_enabled(self):
        return bool(self._enabled)

    def set_enabled(self, flag):
        with self._lock:
            flag = bool(flag)
            self._account()
            if flag != self._enabled:
                self._generation += 1
                self._failed = False
                if flag:
                    # Start fresh rather than with what was left from the last time it was on.
                    self._knobs = dict(U_FF["idle"])
                    self._mode = "idle"
                    self._wake.set()
            self._enabled = flag
            if not self._enabled:
                self._ram_emergency = False

    def safety_floors(self):
        return dict(SAFETY_FLOORS)

    def _error_vector(self, state, mode):
        ref = X_REF.get(mode, X_REF["idle"])
        errs = []
        for i, key in enumerate(STATE_KEYS):
            val = _finite(state.get(key, 0.0), 0.0)
            target = ref[key]
            scale = X_SCALE[i]
            if key == "drive_steps_s":
                if mode == "driving" and target > 0.0:
                    e = max(0.0, (target - val) / scale)
                else:
                    e = 0.0
            else:
                e = max(0.0, (val - target) / scale)
            errs.append(min(4.0, e))
        return errs

    def _adapt_weights(self, errs):
        beta = 0.2
        lr = 0.15
        decay = 0.05
        for i, e in enumerate(errs):
            e2 = min(4.0, e * e)
            self._ema_e2[i] = (1.0 - beta) * self._ema_e2[i] + beta * e2
            if self._ema_e2[i] > 0.15:
                q_next = self._q[i] + lr * (self._ema_e2[i] - 0.15)
            else:
                q_next = self._q[i] + decay * (Q0[i] - self._q[i])
            self._q[i] = _clamp(_finite(q_next, Q0[i]), Q_MIN[i], Q_MAX[i])

    def step(self, state, mode="idle", free_ram_mb=None):
        """Compute one control update given state dict and mode. Returns new knobs dict."""
        if mode not in U_FF:
            mode = "idle"
        with self._lock:
            ff = U_FF[mode]
            caps = MODE_CAPS[mode]
            errs = self._error_vector(state, mode)
            self._adapt_weights(errs)

            raw_u = {}
            ram_low = free_ram_mb is not None and _finite(free_ram_mb, 9999.0) < RAM_FLOOR_MB
            ram_crit = free_ram_mb is not None and _finite(free_ram_mb, 9999.0) < RAM_CRITICAL_MB
            self._ram_emergency = bool(ram_low)

            if ram_low:
                for key in KNOB_KEYS:
                    raw_u[key] = 0.0
                if ram_crit and self._low_ram_cb is not None:
                    try:
                        self._low_ram_cb("scheduler_low_ram")
                    except Exception:
                        pass
            else:
                alpha = 0.5
                for j, key in enumerate(KNOB_KEYS):
                    delta = 0.0
                    row = K_BASE[j]
                    for i, e in enumerate(errs):
                        if e > 0.0 and row[i] > 0.0:
                            gain_scale = math.sqrt(self._q[i] / Q0[i])
                            delta += row[i] * gain_scale * e
                    lo, hi = KNOB_BOUNDS[key]
                    hi = min(hi, caps[key])
                    target_u = _clamp(ff[key] - delta, lo, hi)
                    prev_u = self._knobs.get(key, ff[key])
                    # Smooth transitions unless mode changed sharply downward
                    if mode != self._mode and target_u < prev_u:
                        u_val = target_u
                    else:
                        u_val = _clamp(prev_u + alpha * (target_u - prev_u), lo, hi)
                    raw_u[key] = round(_finite(u_val, lo), 3)

            # Quadratic cost J = e^T Q e + du^T R du
            cost = 0.0
            for i, e in enumerate(errs):
                cost += self._q[i] * e * e
            for j, key in enumerate(KNOB_KEYS):
                du = raw_u[key] - ff[key]
                cost += R_WEIGHTS[j] * du * du

            self._mode = mode
            self._knobs = raw_u
            self._last_state = dict((k, round(_finite(state.get(k, 0.0), 0.0), 4)) for k in STATE_KEYS)
            self._last_cost = round(_finite(cost, 0.0), 4)
            self._last_at = self._clock()
            return dict(self._knobs)

    def knob(self, name):
        """Return the current value of knob `name`, or None if scheduler is disabled or errored."""
        if not self._enabled:
            return None
        try:
            with self._lock:
                if not self._enabled or self._failed:
                    return None
                if name not in self._knobs:
                    return None
                lo, hi = KNOB_BOUNDS[name]
                val = _finite(self._knobs[name], None)
                if val is None:
                    return None
                return _clamp(val, lo, hi)
        except Exception:
            self._errors += 1
            return None

    def status(self):
        with self._lock:
            return {
                "enabled": bool(self._enabled),
                "mode": self._mode,
                "knobs": dict(self._knobs),
                "state": dict(self._last_state),
                "cost": self._last_cost,
                "q": [round(v, 3) for v in self._q],
                "ram_emergency": bool(self._ram_emergency),
                "safety_floors": dict(SAFETY_FLOORS),
                "errors": int(self._errors),
            }

    def tick(self):
        """Sample and compute once. On an error everything uses the fixed behavior until a later try succeeds."""
        if not self._enabled or self._sampler is None:
            return
        generation = self._generation
        try:
            state, mode, free_ram_mb = self._sampler()
            with self._lock:
                if not self._enabled or generation != self._generation:
                    return
                self.step(state, mode=mode, free_ram_mb=free_ram_mb)
                if self._failed:
                    self._account()
                    self._failed = False
        except Exception as e:
            with self._lock:
                self._errors += 1
                if generation == self._generation:
                    first = not self._failed
                    self._account()
                    self._failed = True
                else:
                    first = False
            if first:
                print("[scheduler] fallback due to error: %r" % e)

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(STEP_S)
            self._wake.clear()
            if self._stop.is_set():
                break
            self.tick()

    def start(self):
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return self
            self._stop.clear()
            t = threading.Thread(target=self._run, name="scheduler")
            t.daemon = True
            self._thread = t
            t.start()
            return self

    def stop(self, wait_s=1.0):
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(wait_s)
        self._thread = None


# ------------------------------------------------------------------ module-level singleton

SCHEDULER = AdaptiveScheduler()


def enabled():
    return SCHEDULER.is_enabled()


def set_enabled(flag):
    SCHEDULER.set_enabled(flag)


def knob(name):
    """Safe hook for subsystems. Returns None when disabled or on any error -> caller uses fixed fallback."""
    try:
        return SCHEDULER.knob(name)
    except Exception:
        return None


def status():
    return SCHEDULER.status()


def start(sampler, low_ram_cb=None, restore=False):
    if restore:
        load_setting()
    SCHEDULER._sampler = sampler
    SCHEDULER._low_ram_cb = low_ram_cb
    return SCHEDULER.start()


def stop(wait_s=1.0):
    SCHEDULER.stop(wait_s=wait_s)


# ------------------------------------------------------------------ saved setting

_SETTING_LOCK = threading.RLock()
_SOURCE = ["environment" if ENV_VAR in os.environ else "default"]
SWITCH = [None]             # keeps the performance samples of before and after a switch apart


def mode():
    try:
        return SCHEDULER.mode()
    except Exception:
        return "fixed"


def setting():
    try:
        return {"ok": True, "adaptive": bool(SCHEDULER.is_enabled()), "mode": mode(),
                "source": _SOURCE[0], "seconds": SCHEDULER.spent()}
    except Exception as e:
        return {"ok": False, "adaptive": False, "mode": "fixed", "error": str(e),
                "seconds": {"fixed": 0.0, "adaptive": 0.0}}


def load_setting():
    """A saved choice wins; until there is one, AGENT_ADAPTIVE_SCHEDULER gives the initial value."""
    with _SETTING_LOCK:
        value = env_enabled()
        source = "environment" if ENV_VAR in os.environ else "default"
        try:
            with open(SETTINGS, encoding="utf-8") as f:
                cfg = json.load(f)
            if not isinstance(cfg, dict) or not isinstance(cfg.get("adaptive"), bool):
                raise ValueError("no adaptive on/off value")
            value, source = cfg["adaptive"], "saved"
        except FileNotFoundError:
            pass
        except (OSError, IOError, ValueError) as e:
            print("[scheduler] %s can't be read, using fixed behavior: %s" % (SETTINGS, e))
            value, source = False, "error"
        SCHEDULER.set_enabled(value)
        _SOURCE[0] = source
    return setting()


def configure(data):
    """From the page: {"adaptive": true|false}. Saved first, then in use at once."""
    if not isinstance(data, dict) or not isinstance(data.get("adaptive"), bool):
        return dict(setting(), ok=False, error="adaptive must be true or false")
    with _SETTING_LOCK:
        value = data["adaptive"]
        try:
            folder = os.path.dirname(SETTINGS)
            if folder:
                os.makedirs(folder, exist_ok=True)
            with open(SETTINGS + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"adaptive": value}, f)
            os.replace(SETTINGS + ".tmp", SETTINGS)
        except (OSError, IOError) as e:
            return dict(setting(), ok=False, error="Could not save the setting: %s" % e)
        _SOURCE[0] = "saved"
        if value != SCHEDULER.is_enabled():
            def apply():
                SCHEDULER.set_enabled(value)
            if SWITCH[0] is not None:
                SWITCH[0](apply)
            else:
                apply()
        return setting()


def control(fixed_detect=2.0):
    """What each task gets now. Fixed duties have no matching number: the fixed order decides those."""
    try:
        s = SCHEDULER
        with s._lock:
            if s.mode() == "adaptive":
                return {"policy": "adaptive", "outputs": dict(s._knobs),
                        "weights": [round(v, 2) for v in s._q], "activity": s._mode}
            fallback = bool(s._enabled and s._failed)
    except Exception:
        fallback = True
    return {"policy": "fixed defaults", "fallback": fallback, "weights": None, "activity": None,
            "outputs": {"detect_hz": round(float(fixed_detect), 2), "faces_hz": 1.0,
                        "weld_duty": None, "stitch_duty": None, "goals_duty": None, "draw_duty": None}}
