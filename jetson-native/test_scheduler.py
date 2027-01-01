#!/usr/bin/env python3
"""Focused tests for adaptive LQR scheduler: default OFF, mode feedforward, bounds, safety floors, adaptation, RAM supervisor, and fallback on error."""
import os
import sys
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
os.environ.pop("AGENT_ADAPTIVE_SCHEDULER", None)

import scheduler

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good += 1 if ok else 0
    bad += 0 if ok else 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


# 1. Defaults OFF and returns None for every knob
check("scheduler defaults OFF", scheduler.enabled() is False)
check("disabled scheduler returns None for all knobs", all(scheduler.knob(k) is None for k in scheduler.KNOB_KEYS))

# 2. Mode feedforward + bounds
s = scheduler.AdaptiveScheduler(enabled=True)
healthy = {"look_age": 0.1, "wheel_late": 0.01, "drive_steps_s": 9.0, "voice_lag": 0.05, "cpu_load": 0.2, "gpu_load": 0.2, "ram_used": 0.4}

u_idle = s.step(healthy, mode="idle", free_ram_mb=1500.0)
u_drive = s.step(healthy, mode="driving", free_ram_mb=1500.0)
u_plan = s.step(healthy, mode="planning", free_ram_mb=1500.0)
u_listen = s.step(healthy, mode="listening", free_ram_mb=1500.0)

check("idle feedforward allows background work", u_idle["detect_hz"] >= 1.5 and u_idle["weld_duty"] >= 0.4, u_idle)
check("driving feedforward keeps warm detector running while cutting heavy background", u_drive["detect_hz"] > 0.0 and u_drive["weld_duty"] == 0.0 and u_drive["faces_hz"] == 0.0, u_drive)
check("planning feedforward throttles background", u_plan["weld_duty"] == 0.0 and u_plan["detect_hz"] <= 1.5, u_plan)
check("listening feedforward keeps modest faces/detect", u_listen["faces_hz"] > 0.0 and u_listen["detect_hz"] > 0.0, u_listen)

# 3. Safety floors never violated, even under extreme / NaN / Inf state
bad_state = {"look_age": float("nan"), "wheel_late": float("inf"), "drive_steps_s": -50.0, "voice_lag": 999.0, "cpu_load": 10.0, "gpu_load": 10.0, "ram_used": 2.0}
u_bad = s.step(bad_state, mode="driving", free_ram_mb=1500.0)
floors = s.safety_floors()
check("safety floors untouched under extreme/NaN inputs",
      floors["wheels_hz"] == 20.0 and floors["steering_hz"] == 10.0 and floors["sensors_hz"] == 5.0 and floors["stop_words_enabled"] is True,
      floors)
bounds_ok = all(scheduler.KNOB_BOUNDS[k][0] <= u_bad[k] <= scheduler.KNOB_BOUNDS[k][1] for k in scheduler.KNOB_KEYS)
check("all knobs remain finite and within hard bounds", bounds_ok, u_bad)

# 4. Feedback throttling on overload + GPU vs CPU selectivity
s2 = scheduler.AdaptiveScheduler(enabled=True)
u_norm = s2.step(healthy, mode="idle", free_ram_mb=1500.0)
gpu_hot = dict(healthy, gpu_load=0.98)
u_gpu = s2.step(gpu_hot, mode="idle", free_ram_mb=1500.0)
check("high GPU load throttles detect_hz without zeroing weld_duty", u_gpu["detect_hz"] < u_norm["detect_hz"] and u_gpu["weld_duty"] == u_norm["weld_duty"], (u_norm, u_gpu))

cpu_hot = dict(healthy, cpu_load=0.99, look_age=2.2)
for _ in range(4):
    u_cpu = s2.step(cpu_hot, mode="idle", free_ram_mb=1500.0)
check("high CPU + stale look throttles background duties and increases cost", u_cpu["weld_duty"] < u_norm["weld_duty"] and u_cpu["stitch_duty"] < u_norm["stitch_duty"] and s2.status()["cost"] > 0.0, (u_cpu, s2.status()["cost"]))

# 5. Safe online weight adaptation (increases on sustained lateness, decays back when healthy, always bounded)
s3 = scheduler.AdaptiveScheduler(enabled=True)
q0_look = s3.status()["q"][0]
late_state = dict(healthy, look_age=2.5)
for _ in range(25):
    s3.step(late_state, mode="driving", free_ram_mb=1500.0)
q_high = s3.status()["q"][0]
check("sustained look_age error adapts Q upward within Q_MAX", q0_look < q_high <= scheduler.Q_MAX[0], (q0_look, q_high))

for _ in range(60):
    s3.step(healthy, mode="driving", free_ram_mb=1500.0)
q_decayed = s3.status()["q"][0]
check("healthy operation decays Q back toward Q0 within Q_MIN", scheduler.Q_MIN[0] <= q_decayed < q_high, (q_decayed, q_high))

# 6. Low-RAM supervisor cuts background work and triggers shutdown callback below critical threshold
ram_calls = []
s4 = scheduler.AdaptiveScheduler(enabled=True, low_ram_cb=lambda reason: ram_calls.append(reason))
u_low = s4.step(healthy, mode="idle", free_ram_mb=400.0)
check("free RAM < 450 MB zeroes all background knobs without critical shutdown", all(u_low[k] == 0.0 for k in scheduler.KNOB_KEYS) and not ram_calls and s4.status()["ram_emergency"], (u_low, ram_calls))
u_crit = s4.step(healthy, mode="idle", free_ram_mb=280.0)
check("free RAM < 320 MB triggers low_ram_cb shutdown", all(u_crit[k] == 0.0 for k in scheduler.KNOB_KEYS) and ram_calls == ["scheduler_low_ram"], (u_crit, ram_calls))

# 7. Fallback when throwing or disabled
orig_sched = scheduler.SCHEDULER
class BrokenScheduler(object):
    def knob(self, name):
        raise RuntimeError("broken scheduler")
scheduler.SCHEDULER = BrokenScheduler()
check("throwing scheduler falls back to None", scheduler.knob("detect_hz") is None and scheduler.knob("weld_duty") is None)
scheduler.SCHEDULER = orig_sched

# Module toggle enables and disables cleanly
scheduler.set_enabled(True)
scheduler.SCHEDULER.step(healthy, mode="idle", free_ram_mb=1500.0)
check("enabling singleton serves bounded knobs", scheduler.enabled() and scheduler.knob("detect_hz") is not None)
scheduler.set_enabled(False)
check("disabling singleton restores None fallback", not scheduler.enabled() and scheduler.knob("detect_hz") is None)

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
