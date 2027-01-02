#!/usr/bin/env python3
"""Tests for sensor_topics.py and lock-free snapshot integration in awareness.py / drive_to.py."""
import os
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()

import awareness
import drive_to
import numpy as np
import sensor_topics
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good += 1 if ok else 0
    bad += 0 if ok else 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


# 1. Snapshot immutability, latest-value drop, sequence numbers, ages
t_now = [100.0]
bus = sensor_topics.TopicBus(clock=lambda: t_now[0])
check("unpublished topic has None age and is stale", bus.age("pose") is None and bus.stale("pose", 3.0))

s1 = bus.publish("pose", {"x": 1.0})
t_now[0] = 100.5
s2 = bus.publish("pose", {"x": 2.0})
check("latest-value drops older snapshot and increments seq", bus.latest("pose") is s2 and s1.seq == 1 and s2.seq == 2, (s1.seq, s2.seq))

immut_ok = False
try:
    s2.value = {"x": 3.0}
except AttributeError:
    immut_ok = True
check("snapshot is immutable", immut_ok)

t_now[0] = 104.0
check("snapshot age and OLD_S staleness", abs(bus.age("pose") - 3.5) < 1e-6 and bus.stale("pose", drive_to.OLD_S) and not bus.stale("pose", 4.0), bus.age("pose"))
ages = bus.ages()
check("TopicBus.ages exposes all topics", abs(ages["pose"] - 3.5) < 1e-6 and ages["look"] is None, ages)

# Subscriber notification + isolation from bad subscriber
seen_subs = []
bus.subscribe("look", lambda snap: (_ for _ in ()).throw(RuntimeError("boom")))
bus.subscribe("look", lambda snap: seen_subs.append(snap.seq))
bus.publish("look", {"spots": 3})
check("subscriber error does not break publisher or other subscribers", seen_subs == [1], seen_subs)

# 2. Awareness publishes pose, look, depth, laser, around snapshots
aw = awareness.Awareness(
    laser=lambda: [(0.2, 1.5), (-0.1, 1.8)],
    places=lambda: [([(0.1, 1.2, 0.2, 0.0)], simulator.mount())],
)
aw.depth = lambda: (np.array([[0.2, 1.3, 0.3]], float), np.array([[0.0, 0.8]], float), (0.1, 0.3, 0.0), False, 0.05)
aw.tick()
check("awareness.tick publishes pose and around", aw.topics.latest("pose") is not None and aw.topics.latest("around") is not None)
check("awareness.tick publishes look, depth, and laser", aw.topics.latest("look") is not None and aw.topics.latest("depth") is not None and aw.topics.latest("laser") is not None)
aw_ages = aw.topic_ages()
check("awareness.topic_ages reports fresh ages", aw_ages["pose"] is not None and aw_ages["pose"] < 1.0 and aw_ages["around"] < 1.0, aw_ages)

# 3. Collision and footprint checks read what is close to him live, as before the snapshots: the laser is asked at that moment,
# and what is close to him may be cleared or added outside tick(). The snapshots stay for telemetry and the drive's staleness check.
dt = drive_to.DriveTo(lambda: None, lambda: aw)


def old_close_now():
    """What _close_now() gave before the snapshots."""
    with aw.whole():
        with aw._lock:
            here = aw._pose()
        return aw.near.spots(), [p for p in aw.near.things(aw.laser()) if p[2] is None], here, tuple(aw.odo)


def same(a, b):
    return [list(map(tuple, a[0])), list(map(tuple, a[1])), tuple(a[2]), tuple(a[3])] == [list(map(tuple, b[0])), list(map(tuple, b[1])), tuple(b[2]), tuple(b[3])]


aw.tick()
check("after a tick, _close_now sees what the locked read sees", same(dt._close_now(), old_close_now()), (dt._close_now(), old_close_now()))
was_laser = aw.laser
aw.laser = lambda: [(0.0, 0.8), (0.3, 0.6)]          # another laser, put there after the last tick, as test_drive_to does
got = dt._close_now()
check("a laser put there after the last tick is seen by _close_now", same(got, old_close_now()) and len(got[1]) > 0, (got[1], old_close_now()[1]))
aw.laser = was_laser
aw.near.clear()                                         # cleared outside tick()
check("what is close to him, cleared outside tick(), is seen cleared", same(dt._close_now(), old_close_now()), (dt._close_now(), old_close_now()))
aw.tick()
with aw._lock:
    live = aw._pose()
aw.m["pose"].update(x=live[0] + 0.3)                     # put right without _tell_now()
check("_here reads his place live, not the pose snapshot", abs(dt._here()[0] - (live[0] + 0.3)) < 1e-9, (dt._here(), live, aw.topics.value("pose")))
aw.m["pose"].update(x=live[0])

locked = threading.Event()
release = threading.Event()


def hold_telling():
    with aw._telling:
        locked.set()
        release.wait(5.0)


holder = threading.Thread(target=hold_telling)
holder.daemon = True
holder.start()
locked.wait(2.0)
t0 = time.monotonic()
snap_res = aw.topics.latest("around"), aw.topics.latest("pose"), dt._here()
elapsed = time.monotonic() - t0
release.set()
holder.join(2.0)
check("snapshot reads and _here do not block on _telling", elapsed < 0.2 and snap_res[0] is not None and len(snap_res[2]) == 3, (elapsed,))

# 4. Staleness safety check driven by snapshot age (OLD_S)
stale_at = time.monotonic() - (drive_to.OLD_S + 0.5)
aw.topics.publish("around", {"at": stale_at, "spots": (), "beam": (), "pose": (0.0, 0.0, 0.0), "odo": (0.0, 0.0, 0.0)}, at=stale_at)
around_snap = aw.topics.latest("around")
check("stale around snapshot detected against OLD_S", around_snap.stale(drive_to.OLD_S), around_snap.age())

# 5. TimedLock telemetry (>50 ms hold/wait logs topic and call site)
lock_events = []
tl = sensor_topics.TimedLock(threading.RLock(), "test_topic", threshold_ms=50.0, report=lambda what, waited="": lock_events.append((what, waited)))
with tl:
    time.sleep(0.07)
check("TimedLock logs holds over 50 ms with topic and call site",
      any("test_topic" in w and "hold" in w and "test_sensor_topics.py" in s for w, s in lock_events), lock_events)

wait_events = []
tl2 = sensor_topics.TimedLock(threading.Lock(), "wait_topic", threshold_ms=50.0, report=lambda what, waited="": wait_events.append((what, waited)))
held_ev = threading.Event()
rel_ev = threading.Event()
def _hold_tl2():
    with tl2:
        held_ev.set()
        rel_ev.wait(1.0)
th_w = threading.Thread(target=_hold_tl2, daemon=True)
th_w.start()
held_ev.wait(1.0)
def _release_soon():
    time.sleep(0.07)
    rel_ev.set()
threading.Thread(target=_release_soon, daemon=True).start()
with tl2:
    pass
th_w.join(1.0)
check("TimedLock logs waits over 50 ms with topic and call site",
      any("wait_topic" in w and "wait" in w and "test_sensor_topics.py" in s for w, s in wait_events), wait_events)

# 6. Bounded wait timeout and non-blocking async subscriber
t_wait0 = time.monotonic()
w_res = bus.wait("never_published", last_seq=0, timeout=0.05)
t_wait_dt = time.monotonic() - t_wait0
check("TopicBus.wait respects finite timeout", w_res is None and 0.03 <= t_wait_dt < 0.3, t_wait_dt)

async_got = []
async_done = threading.Event()
def _slow_sub(snap):
    time.sleep(0.15)
    async_got.append(snap.seq)
    async_done.set()
bus.subscribe("async_test", _slow_sub, async_cb=True)
t_pub0 = time.monotonic()
bus.publish("async_test", {"v": 1})
t_pub_dt = time.monotonic() - t_pub0
check("async subscriber never blocks publisher", t_pub_dt < 0.05, t_pub_dt)
check("async subscriber still receives latest snapshot", async_done.wait(1.0) and async_got == [1], async_got)

# 7. Simulated driving load: lock-hold bound and HTTP/status responsiveness (<200 ms)
aw_sim = awareness.Awareness(
    laser=lambda: [(0.2 + 0.01 * (i % 30), 1.2 + 0.02 * (i % 20)) for i in range(180)],
    places=lambda: [([(0.1 * (i % 8 - 4), 1.4, 0.25, 0.02) for i in range(40)], simulator.mount())],
)
aw_sim.tick()
dt_sim = drive_to.DriveTo(lambda: None, lambda: aw_sim)
dt_sim.free = True
stop_sim = threading.Event()
http_ms = []
def _sim_tick():
    while not stop_sim.is_set():
        aw_sim.tick()
        time.sleep(0.02)
def _sim_drive_look():
    while not stop_sim.is_set():
        now = dt_sim._close_now()
        dt_sim._now_with([], now, 4.0)
        time.sleep(0.02)
def _sim_http():
    while not stop_sim.is_set():
        t0 = time.monotonic()
        _ = aw_sim.topics.latest("pose")
        _ = aw_sim.topics.latest("around")
        with aw_sim._lock:
            _ = aw_sim._pose()
        http_ms.append((time.monotonic() - t0) * 1000.0)
        time.sleep(0.01)
sim_threads = [threading.Thread(target=f, daemon=True) for f in (_sim_tick, _sim_drive_look, _sim_http)]
for t in sim_threads:
    t.start()
time.sleep(1.0)
stop_sim.set()
for t in sim_threads:
    t.join(2.0)
aw_lock_max = max([s["max_hold_ms"] for s in aw_sim._lock.stats().values()] or [0.0])
http_max = max(http_ms) if http_ms else 999.0
check("simulated driving: awareness._lock max hold stays under 50 ms", aw_lock_max < 50.0, aw_lock_max)
check("simulated driving: status/HTTP pose reads stay under 200 ms", http_max < 200.0 and len(http_ms) > 20, (http_max, len(http_ms)))

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
