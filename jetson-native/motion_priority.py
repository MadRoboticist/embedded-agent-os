#!/usr/bin/env python3
"""
Gives the TX1 to motion while the agent moves the robot by itself.

People driving with the Xbox, the built-in joystick or the web controls do not trigger this.

From the moment a motion is asked for until HOLD_S after the last movement:
  - running trainer processes save their progress and exit, which frees their CPU, GPU and
    RAM. The training thread starts them again afterwards and they continue where they were.
  - no new training job starts, and a finished one waits before reloading llama-server.
  - the object detector and idle camera learning are paused.
llama-server keeps running because it plans motion. The camera stream keeps running.

While somebody talks with him in chat mode, or he follows somebody with his eyes (people_track.py), training stands back in the same way, so that he answers quickly. The object
detector goes on then: he may be asked what he sees.

ROBOT_TRAIN_HOLD sets HOLD_S (seconds, default 15).

Python 3.6 compatible.
"""
import os
import threading
import time

try:
    HOLD_S = max(1.0, float(os.environ.get("ROBOT_TRAIN_HOLD", 15)))
except ValueError:
    HOLD_S = 15.0

MESSAGE = "Stopped while he moves by himself, follows somebody or talks in chat mode. Continues from its last step afterwards"

_LOCK = threading.Lock()
_HELD = threading.Event()
_WAKE = threading.Event()
_QUIT = threading.Event()
_LAST = [0.0]
TALKS = [lambda: False]           # whether chat mode is on, or he follows somebody. agent_server.py puts it here
_THREAD = [None]


def held():
    return _HELD.is_set()


def moving():
    """Held because of a motion, not only for a conversation."""
    return _HELD.is_set() and time.monotonic() - _LAST[0] <= HOLD_S


def note_motion():
    """A motion was requested or is under way. Cheap: the work happens in the watcher thread."""
    if _THREAD[0] is None:
        return
    with _LOCK:
        _LAST[0] = time.monotonic()
        new = not _HELD.is_set()
        _HELD.set()
    if new:                 # the watcher itself says this 10 times a second while he moves: woken by that, it would never pause
        _WAKE.set()


def end_hold():
    """A person took over: let training continue now."""
    with _LOCK:
        _LAST[0] = -HOLD_S - 1.0
    _WAKE.set()


def wait_until_clear(stop):
    """Block a training thread while held. stop() ends the wait early. Returns seconds waited."""
    t0 = time.time()
    while _HELD.is_set() and not stop():
        time.sleep(0.1)
    return time.time() - t0


def _watch(is_moving):
    import lora_trainer
    import trt_detector
    applied = False
    while not _QUIT.is_set():
        try:
            if is_moving():
                note_motion()
            talks = TALKS[0]()
            with _LOCK:
                motion = time.monotonic() - _LAST[0] <= HOLD_S
                if talks:
                    _HELD.set()
                elif _HELD.is_set() and not motion:
                    _HELD.clear()
                hold = _HELD.is_set()
            if hold:
                # Repeated, because a trainer may have been starting when the hold began.
                if lora_trainer.stop_for_motion():
                    print("[motion] training stopped")
                if motion and not applied:
                    applied = True
                    trt_detector.pause_daemon()
            if applied and not motion:
                applied = False
                trt_detector.apply_trt_policy(lora_trainer.training_busy())
                print("[motion] training may continue")
        except Exception as e:
            print("[motion] %s" % e)
        _WAKE.wait(0.1)
        _WAKE.clear()
    _HELD.clear()


def start(is_moving):
    """is_moving() is polled 10 times a second."""
    if _THREAD[0] is None:
        _QUIT.clear()
        t = threading.Thread(target=_watch, args=(is_moving,), name="motion-priority")
        t.daemon = True
        _THREAD[0] = t
        t.start()


def stop(wait_s=1.0):
    t, _THREAD[0] = _THREAD[0], None
    if t is not None:
        _QUIT.set()
        _WAKE.set()
        t.join(wait_s)
