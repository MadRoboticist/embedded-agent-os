"""Latest-value in-process publish-subscribe topics for sensor snapshots.

Each topic holds a single immutable Snapshot (value, timestamp, sequence number)
and drops older values. Publishing swaps the reference atomically so readers
never block on a lock and never build up a backlog of stale frames.

TimedLock wraps topic and sensor locks so any hold or wait above LOCK_WARN_MS
(50 ms) is recorded in performance.log with the topic name and call site.

Python 3.6 compatible, standard library only. Test: test_sensor_topics.py
"""
import collections
import os
import sys
import threading
import time

DEFAULT_TOPICS = ("pose", "look", "depth", "laser", "around")
LOCK_WARN_MS = 50.0
LOCK_REPORT_GAP_S = 2.0
DEFAULT_WAIT_TIMEOUT_S = 1.0


def _perf_event(what, waited=""):
    try:
        import performance
        performance.event(what, waited=waited)
    except Exception:
        pass


def _caller_site(depth=2):
    try:
        f = sys._getframe(depth)
        return "%s:%d:%s" % (os.path.basename(f.f_code.co_filename), f.f_lineno, f.f_code.co_name)
    except Exception:
        return "unknown"


class TimedLock(object):
    """Wrapper around Lock/RLock that logs waits or holds above threshold_ms to performance.log."""

    def __init__(self, lock, topic, threshold_ms=LOCK_WARN_MS, report=None, clock=time.monotonic):
        self._lock = lock
        self.topic = str(topic)
        self.threshold_ms = float(threshold_ms)
        self._report = report or _perf_event
        self._clock = clock
        self._local = threading.local()
        self._stats_lock = threading.Lock()
        self._stats = {}
        self._reported = {}

    def _record(self, kind, site, ms):
        now = self._clock()
        should_report = False
        with self._stats_lock:
            s = self._stats.get(site)
            if s is None:
                s = {"count": 0, "max_wait_ms": 0.0, "max_hold_ms": 0.0, "slow_waits": 0, "slow_holds": 0}
                self._stats[site] = s
            if kind == "wait":
                if ms > s["max_wait_ms"]:
                    s["max_wait_ms"] = ms
                if ms > self.threshold_ms:
                    s["slow_waits"] += 1
                    key = (kind, site)
                    if now - self._reported.get(key, -999.0) >= LOCK_REPORT_GAP_S:
                        self._reported[key] = now
                        should_report = True
            else:
                s["count"] += 1
                if ms > s["max_hold_ms"]:
                    s["max_hold_ms"] = ms
                if ms > self.threshold_ms:
                    s["slow_holds"] += 1
                    key = (kind, site)
                    if now - self._reported.get(key, -999.0) >= LOCK_REPORT_GAP_S:
                        self._reported[key] = now
                        should_report = True
        if should_report:
            try:
                self._report("topic lock %s %s %.0f ms" % (self.topic, kind, ms), waited=site)
            except Exception:
                pass

    def acquire(self, blocking=True, timeout=-1, _site=None):
        site = _site or _caller_site(2)
        t0 = self._clock()
        ok = self._lock.acquire(blocking) if timeout == -1 else self._lock.acquire(blocking, timeout)
        t1 = self._clock()
        wait_ms = (t1 - t0) * 1000.0
        if wait_ms > self.threshold_ms:
            self._record("wait", site, wait_ms)
        if ok:
            stack = getattr(self._local, "stack", None)
            if stack is None:
                stack = []
                self._local.stack = stack
            stack.append((t1, site, wait_ms))
        return ok

    def release(self):
        t2 = self._clock()
        stack = getattr(self._local, "stack", None)
        entry = stack.pop() if stack else None
        self._lock.release()
        if entry is not None:
            t1, site, wait_ms = entry
            hold_ms = (t2 - t1) * 1000.0
            if wait_ms <= self.threshold_ms:
                # ensure max_wait_ms is tracked even below threshold
                with self._stats_lock:
                    s = self._stats.get(site)
                    if s is None:
                        s = {"count": 0, "max_wait_ms": wait_ms, "max_hold_ms": 0.0, "slow_waits": 0, "slow_holds": 0}
                        self._stats[site] = s
                    elif wait_ms > s["max_wait_ms"]:
                        s["max_wait_ms"] = wait_ms
            self._record("hold", site, hold_ms)

    def __enter__(self):
        self.acquire(_site=_caller_site(2))
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release()
        return False

    def stats(self):
        with self._stats_lock:
            return dict((k, dict(v)) for k, v in self._stats.items())

    def reset_stats(self):
        with self._stats_lock:
            self._stats.clear()
            self._reported.clear()


class Snapshot(object):
    """Immutable latest-value payload with monotonic timestamp and sequence number."""
    __slots__ = ("topic", "value", "at", "seq")

    def __init__(self, topic, value, at, seq):
        object.__setattr__(self, "topic", topic)
        object.__setattr__(self, "value", value)
        object.__setattr__(self, "at", float(at))
        object.__setattr__(self, "seq", int(seq))

    def __setattr__(self, name, value):
        raise AttributeError("Snapshot is immutable")

    def __delattr__(self, name):
        raise AttributeError("Snapshot is immutable")

    def age(self, now=None, clock=time.monotonic):
        t = clock() if now is None else float(now)
        return max(0.0, t - self.at)

    def stale(self, max_age_s, now=None, clock=time.monotonic):
        return self.age(now=now, clock=clock) > float(max_age_s)


class LatestTopic(object):
    """Single-slot latest-value topic. Reads are lock-free atomic reference reads."""

    def __init__(self, name, clock=time.monotonic, threshold_ms=LOCK_WARN_MS, report=None):
        self.name = str(name)
        self._clock = clock
        self._latest = None
        self._seq = 0
        self._raw_lock = threading.Lock()
        self._pub_lock = TimedLock(self._raw_lock, "topic:" + self.name, threshold_ms=threshold_ms, report=report, clock=clock)
        self._cond = threading.Condition(self._raw_lock)
        self._subs = ()
        self._async_subs = ()
        self._async_pending = None
        self._async_wake = threading.Event()
        self._async_thread = None
        self._threshold_ms = float(threshold_ms)
        self._report = report or _perf_event
        self._cb_reported = {}

    def _start_async_worker(self):
        if self._async_thread is not None:
            return
        t = threading.Thread(target=self._async_loop, name="topic-" + self.name, daemon=True)
        self._async_thread = t
        t.start()

    def _async_loop(self):
        while True:
            self._async_wake.wait(1.0)
            self._async_wake.clear()
            snap = self._async_pending
            if snap is None:
                continue
            self._async_pending = None
            for fn in self._async_subs:
                try:
                    fn(snap)
                except Exception:
                    pass

    def publish(self, value, at=None):
        """Atomically publish a new snapshot and notify any subscribers."""
        ts = self._clock() if at is None else float(at)
        with self._pub_lock:
            self._seq += 1
            snap = Snapshot(self.name, value, ts, self._seq)
            self._latest = snap
            subs = self._subs
            async_subs = self._async_subs
            self._cond.notify_all()
        if async_subs:
            self._async_pending = snap
            self._async_wake.set()
        for fn in subs:
            t0 = self._clock()
            try:
                fn(snap)
            except Exception:
                pass
            ms = (self._clock() - t0) * 1000.0
            if ms > self._threshold_ms:
                now = self._clock()
                key = getattr(fn, "__name__", repr(fn))
                if now - self._cb_reported.get(key, -999.0) >= LOCK_REPORT_GAP_S:
                    self._cb_reported[key] = now
                    try:
                        self._report("topic subscriber %s slow %.0f ms" % (self.name, ms), waited=key)
                    except Exception:
                        pass
        return snap

    def wait(self, last_seq=0, timeout=DEFAULT_WAIT_TIMEOUT_S):
        """Wait up to a bounded finite timeout for a snapshot newer than last_seq."""
        limit = DEFAULT_WAIT_TIMEOUT_S if timeout is None else max(0.001, float(timeout))
        snap = self._latest
        if snap is not None and snap.seq > last_seq:
            return snap
        end = time.monotonic() + limit
        with self._cond:
            while True:
                snap = self._latest
                if snap is not None and snap.seq > last_seq:
                    return snap
                rem = end - time.monotonic()
                if rem <= 0.0:
                    return snap
                self._cond.wait(rem)

    def latest(self):
        """Return the latest Snapshot or None without taking any lock."""
        return self._latest

    def value(self, default=None):
        snap = self._latest
        return default if snap is None else snap.value

    def age(self, now=None):
        """Seconds since the latest snapshot was published, or None if never published."""
        snap = self._latest
        if snap is None:
            return None
        return snap.age(now=now, clock=self._clock)

    def seq(self):
        snap = self._latest
        return 0 if snap is None else snap.seq

    def stale(self, max_age_s, now=None):
        snap = self._latest
        if snap is None:
            return True
        return snap.stale(max_age_s, now=now, clock=self._clock)

    def clear(self):
        self._latest = None

    def subscribe(self, fn, async_cb=False):
        with self._pub_lock:
            if async_cb:
                if fn not in self._async_subs:
                    self._async_subs = self._async_subs + (fn,)
                self._start_async_worker()
            else:
                if fn not in self._subs:
                    self._subs = self._subs + (fn,)

    def unsubscribe(self, fn):
        with self._pub_lock:
            if fn in self._subs:
                self._subs = tuple(s for s in self._subs if s is not fn)
            if fn in self._async_subs:
                self._async_subs = tuple(s for s in self._async_subs if s is not fn)

    def lock_stats(self):
        return self._pub_lock.stats()


class TopicBus(object):
    """Named collection of LatestTopic channels."""

    def __init__(self, clock=time.monotonic, names=DEFAULT_TOPICS, threshold_ms=LOCK_WARN_MS, report=None):
        self._clock = clock
        self._threshold_ms = float(threshold_ms)
        self._report = report
        self._lock = TimedLock(threading.Lock(), "topic_bus", threshold_ms=threshold_ms, report=report, clock=clock)
        self._topics = {}
        for name in names:
            self._topics[str(name)] = LatestTopic(name, clock=clock, threshold_ms=threshold_ms, report=report)

    def topic(self, name):
        t = self._topics.get(name)
        if t is not None:
            return t
        with self._lock:
            t = self._topics.get(name)
            if t is None:
                t = LatestTopic(name, clock=self._clock, threshold_ms=self._threshold_ms, report=self._report)
                self._topics[name] = t
            return t

    def publish(self, name, value, at=None):
        return self.topic(name).publish(value, at=at)

    def latest(self, name):
        t = self._topics.get(name)
        return None if t is None else t.latest()

    def value(self, name, default=None):
        snap = self.latest(name)
        return default if snap is None else snap.value

    def age(self, name, now=None):
        t = self._topics.get(name)
        return None if t is None else t.age(now=now)

    def ages(self, now=None):
        t = self._clock() if now is None else float(now)
        return dict((name, top.age(now=t)) for name, top in list(self._topics.items()))

    def seq(self, name):
        t = self._topics.get(name)
        return 0 if t is None else t.seq()

    def stale(self, name, max_age_s, now=None):
        t = self._topics.get(name)
        return True if t is None else t.stale(max_age_s, now=now)

    def wait(self, name, last_seq=0, timeout=DEFAULT_WAIT_TIMEOUT_S):
        return self.topic(name).wait(last_seq=last_seq, timeout=timeout)

    def subscribe(self, name, fn, async_cb=False):
        self.topic(name).subscribe(fn, async_cb=async_cb)

    def unsubscribe(self, name, fn):
        t = self._topics.get(name)
        if t is not None:
            t.unsubscribe(fn)

    def lock_stats(self):
        out = {"bus": self._lock.stats()}
        for name, top in list(self._topics.items()):
            out[name] = top.lock_stats()
        return out
