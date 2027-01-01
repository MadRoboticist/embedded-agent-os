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

# 3. DriveTo._close_now() and _here() do NOT block when _telling is held by another thread
dt = drive_to.DriveTo(lambda: None, lambda: aw)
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
close_res = dt._close_now()
here_res = dt._here()
elapsed = time.monotonic() - t0
release.set()
holder.join(2.0)

check("drive_to._close_now and _here do not block on _telling", elapsed < 0.2 and len(close_res) == 4 and len(here_res) == 3, (elapsed, len(close_res)))

# 4. Staleness safety check driven by snapshot age (OLD_S)
stale_at = time.monotonic() - (drive_to.OLD_S + 0.5)
aw.topics.publish("around", {"at": stale_at, "spots": (), "beam": (), "pose": (0.0, 0.0, 0.0), "odo": (0.0, 0.0, 0.0)}, at=stale_at)
around_snap = aw.topics.latest("around")
check("stale around snapshot detected against OLD_S", around_snap.stale(drive_to.OLD_S), around_snap.age())

print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
