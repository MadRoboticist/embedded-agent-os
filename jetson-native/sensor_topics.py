"""Latest-value in-process publish-subscribe topics for sensor snapshots.

Each topic holds a single immutable Snapshot (value, timestamp, sequence number)
and drops older values. Publishing swaps the reference atomically so readers
never block on a lock and never build up a backlog of stale frames.

Python 3.6 compatible, standard library only. Test: test_sensor_topics.py
"""
import threading
import time

DEFAULT_TOPICS = ("pose", "look", "depth", "laser", "around")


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

    def __init__(self, name, clock=time.monotonic):
        self.name = str(name)
        self._clock = clock
        self._latest = None
        self._seq = 0
        self._pub_lock = threading.Lock()
        self._subs = ()

    def publish(self, value, at=None):
        """Atomically publish a new snapshot and notify any subscribers."""
        ts = self._clock() if at is None else float(at)
        with self._pub_lock:
            self._seq += 1
            snap = Snapshot(self.name, value, ts, self._seq)
            self._latest = snap
            subs = self._subs
        for fn in subs:
            try:
                fn(snap)
            except Exception:
                pass
        return snap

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

    def subscribe(self, fn):
        with self._pub_lock:
            if fn not in self._subs:
                self._subs = self._subs + (fn,)

    def unsubscribe(self, fn):
        with self._pub_lock:
            if fn in self._subs:
                self._subs = tuple(s for s in self._subs if s is not fn)


class TopicBus(object):
    """Named collection of LatestTopic channels."""

    def __init__(self, clock=time.monotonic, names=DEFAULT_TOPICS):
        self._clock = clock
        self._lock = threading.Lock()
        self._topics = {}
        for name in names:
            self._topics[str(name)] = LatestTopic(name, clock=clock)

    def topic(self, name):
        t = self._topics.get(name)
        if t is not None:
            return t
        with self._lock:
            t = self._topics.get(name)
            if t is None:
                t = LatestTopic(name, clock=self._clock)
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

    def subscribe(self, name, fn):
        self.topic(name).subscribe(fn)

    def unsubscribe(self, name, fn):
        t = self._topics.get(name)
        if t is not None:
            t.unsubscribe(fn)
