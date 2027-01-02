#!/usr/bin/env python3
"""Relief runs only for new wall pictures while he is idle and has plenty of memory. Run: python3 test_relief_gate.py"""
import contextlib
import io
import os
import subprocess
import sys
import threading
import time
import types
from unittest import mock

import test_eyes as room                 # sets a folder of its own for the data
import motion_priority
import relief

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, detail if not ok else "")


def wait(test, most=5.0):
    end = time.monotonic() + most
    while time.monotonic() < end:
        if test():
            return True
        time.sleep(0.02)
    return bool(test())


def ns(**kw):
    return types.SimpleNamespace(**kw)


class World(object):
    def __init__(self):
        self.now = 1000.0
        self.free = 1500.0
        self.driver = None
        self.controls = False
        self.svc = ns(planning=False, _plan=[], _plan_step=None, _trip=None, _person_drove_at=None,
                      driven_by_person=lambda: self.driver is not None)
        self.seek = ns(busy=lambda: self.seeking)
        self.seeking = False
        self.drive = ns(state="")
        self.train = types.ModuleType("lora_trainer")
        self.train._RUNNING_JOB = [None]
        self.train._TRAINER_PROCS = []
        self.train._JOBS = {}
        self.measured = 240.0
        self.calls = []


def main():
    w = World()
    mods = {
        "robot_service": ns(SERVICE=w.svc, stick_line_open=lambda: w.controls),
        "seek": ns(SEEK=w.seek),
        "drive_to": ns(DRIVE=w.drive),
        "lora_trainer": w.train,
        "awareness": ns(MAP=None),
    }
    real_import = __import__("trt_detector")
    stack = contextlib.ExitStack()
    out = io.StringIO()
    gate = relief.Gate()
    gate.clock = lambda: w.now
    apart = relief.Apart()
    try:
        stack.enter_context(mock.patch.dict(sys.modules, mods))
        stack.enter_context(mock.patch.object(relief, "GATE", gate))
        stack.enter_context(mock.patch.object(relief, "APART", apart))
        stack.enter_context(mock.patch.object(relief, "_free_mb", lambda: w.free))
        stack.enter_context(mock.patch.object(real_import, "memory_now", lambda pid: {
            "total_mb": w.measured, "ram_mb": w.measured}))
        stack.enter_context(mock.patch.object(motion_priority, "ON_DRIVE", [None]))
        stack.enter_context(contextlib.redirect_stdout(out))
        gate.enable(watch=False)

        def quiet():
            w.driver = None
            w.controls = False
            w.seeking = False
            w.drive.state = ""
            w.svc.planning = False
            w.svc._trip = None
            w.train._RUNNING_JOB[0] = None
            w.train._TRAINER_PROCS = []
            w.train._JOBS = {}
            w.now += 61
            w.free = 1500

        quiet()
        check("idle with plenty of memory allows relief", gate.blocked() == "", gate.blocked())
        check("default size is 260 MB, so 910 MB must be free", gate.size() == 260 and gate.status()["start_free_mb"] == 910)

        for name, on in (
            ("the page", lambda: setattr(w, "driver", "web")),
            ("the joystick", lambda: setattr(w, "driver", "joy")),
            ("the Xbox", lambda: setattr(w, "driver", "xbox")),
            ("open driving controls", lambda: setattr(w, "controls", True)),
            ("drive_to", lambda: setattr(w.drive, "state", "going")),
            ("seek", lambda: setattr(w, "seeking", True)),
        ):
            quiet()
            on()
            check("no start during " + name, bool(gate.blocked()))
            w.driver, w.controls, w.seeking, w.drive.state = None, False, False, ""
            w.now += 59.9
            check("no start 59.9 s after " + name, bool(gate.blocked()))
            w.now += 0.2
            check("starts again 60 s after " + name, gate.blocked() == "", gate.blocked())

        quiet()
        w.drive.state = "ready"
        check("a planned way that is not being driven does not hold it back", gate.blocked() == "")

        quiet()
        w.train._JOBS = {"q": {"state": "queued"}}
        check("queued training does not hold it back", gate.blocked() == "")
        w.train._RUNNING_JOB[0] = {"state": "running"}
        check("no start while the TX1 trains", "training" in gate.blocked())
        w.train._RUNNING_JOB[0] = None
        w.train._TRAINER_PROCS = [ns(poll=lambda: None)]
        check("no start while a trainer process runs", "training" in gate.blocked())

        quiet()
        for free, allowed in ((399, False), (650, False), (909.9, False), (910, True), (1200, True)):
            w.free = free
            check("free memory %.1f MB: %s" % (free, "start" if allowed else "wait"), (gate.blocked() == "") == allowed, gate.blocked())

        # A real worker, started at the lowest priorities.
        quiet()
        bad_job = ("build", None)
        apart.call(bad_job)
        check("the worker starts", apart.running(), out.getvalue())
        pid = apart.proc.pid
        check("the worker runs at nice 19", os.getpriority(os.PRIO_PROCESS, pid) == 19, os.getpriority(os.PRIO_PROCESS, pid))
        io_class = subprocess.check_output(["ionice", "-p", str(pid)]).decode().strip()
        check("the worker runs with idle I/O", io_class == "idle", io_class)
        st = gate.status()
        check("status says it is running and how much memory it measured", st["running"] and st["state"] == "running" and
              st["memory"]["samples"] == 1 and st["memory"]["avg_mb"] == 240, st)
        w.measured = 280.0
        apart.call(bad_job)
        check("memory is a running average", gate.status()["memory"]["avg_mb"] == 260 and gate.status()["memory"]["samples"] == 2, gate.status())
        w.free = 650
        check("a running worker goes on at 650 MB", gate.blocked(True) == "")
        w.free = 400
        check("a running worker goes on at 400 MB", gate.blocked(True) == "")
        w.free = 399
        proc = apart.proc
        gate.tick()
        check("low memory stops the worker", wait(lambda: proc.poll() is not None) and not apart.running())
        check("the low-memory stop is logged", "stopped: free memory is low" in out.getvalue(), out.getvalue())
        w.free = 909
        check("the measured average sets the next start", bool(gate.blocked()))
        gate.sum, gate.samples = 300.0, 1
        w.free = 949
        check("a larger measured worker needs more free memory", bool(gate.blocked()))
        w.free = 950
        check("and starts when that much is free", gate.blocked() == "", gate.blocked())
        apart.finish("test")

        # Driving stops a job that is under way, from the watch thread, even while the job does not answer.
        slow = [sys.executable, "-c", "import time; time.sleep(60)"]
        for name, on, reason in (
            ("driving", lambda: setattr(w, "driver", "xbox"), "a person is driving him"),
            ("opening the controls", lambda: setattr(w, "controls", True), "the driving controls are open"),
            ("a drive_to", lambda: setattr(w.drive, "state", "going"), "he is driving to a place"),
        ):
            quiet()
            result = []
            with mock.patch.object(relief, "_command", lambda: list(slow)):
                t = threading.Thread(target=lambda: result.append(apart.call(bad_job)))
                t.daemon = True
                t.start()
                started = wait(lambda: apart.running())
                proc = apart.proc
                on()
                gate.tick()
                t.join(5)
            check(name + " stops a worker in the middle of its work", started and not t.is_alive() and proc is not None and
                  proc.poll() is not None and result == [None], (started, result, out.getvalue()))
            check(name + " is logged as the reason", "[relief] stopped: " + reason in out.getvalue(), out.getvalue())
            with mock.patch.object(relief, "_command", lambda: list(slow)):
                check("and it does not start again while " + name + " lasts", apart.call(bad_job) is None and not apart.running())

        # Short events between two looks are remembered.
        quiet()
        motion_priority.ON_DRIVE[0] = gate.note
        motion_priority.drive_event("a person is driving him")
        check("a short drive between looks still starts the quiet time", bool(gate.blocked()))
        motion_priority.ON_DRIVE[0] = None

        # Laziness: the background step.
        quiet()
        gate.sum, gate.samples = 0.0, 0
        views = []

        class Map(object):
            def __init__(self):
                self.key, self.views, self.version, self.folder = object(), views, 1, "/nonexistent-relief-test"
                self._walls = ()

            def unplaced(self):
                return set()

            def _lens(self, v):
                return ns(key=0)

            def set_depth(self, v, deep):
                v.deep = deep

            def set_seen(self, tones, wrong):
                pass

            def redraw(self):
                pass

            def _picture(self, v):
                return v

        m = Map()

        class FakeNet(object):
            note = ""

            def ready(self):
                return True

            def near(self, v):
                w.calls.append(("near", v.n))
                if w.during is not None:
                    f, w.during = w.during, None
                    f()
                if gate.interrupted():
                    return None
                return "depth"

            def rest(self):
                pass

        w.during = None

        def build(st, stop, only=None, beside=(), known=None):
            w.calls.append(("build", tuple(v.n for v in st.views)))
            if w.during is not None:
                f, w.during = w.during, None
                f()
            if stop():
                return None
            return {"mesh": b"", "tones": {}, "wrong": {}}

        r = relief.Relief()
        finished = []
        with mock.patch.object(relief, "RELIEF", r), mock.patch.object(relief, "NET", FakeNet()),                 mock.patch.object(relief, "apart", build),                 mock.patch.object(apart, "finish", lambda why: finished.append(why)):
            r.state(m)
            check("no worker starts without new wall pictures", not r.step(m, lambda: False) and not w.calls and gate.status()["state"] == "idle")
            views.append(ns(n=1, deep=None, jpeg=b"1", pose=(0.0, 0.0, 0.0)))
            views.append(ns(n=2, deep=None, jpeg=b"2", pose=(0.0, 0.0, 0.0)))
            w.driver = "web"
            check("new pictures wait while he is driven", not r.step(m, lambda: False) and not w.calls and gate.status()["state"] == "waiting", gate.status())
            quiet()
            with mock.patch.object(relief, "_free_mb", lambda: 700):
                check("new pictures wait when memory is short", not r.step(m, lambda: False) and not w.calls)

            w.during = lambda: setattr(w, "driver", "joy")
            r.step(m, lambda: False)
            check("an interrupted picture stays for later", all(v.deep is None for v in views) and r.retry_at == 0, w.calls)
            quiet()
            for _ in range(10):
                r.state(m)
                r.at = 0
                r.step(m, lambda: False)
            check("when idle, new pictures are worked out and put on the walls",
                  all(v.deep == "depth" for v in views) and w.calls[-1] == ("build", (1, 2)) and r.inside == set([1, 2]), w.calls)
            check("the worker is ended when the pictures are done", finished and finished[-1] == "no new wall pictures waiting" and gate.pending == 0, finished)
            before = len(w.calls)
            views[0].pose = (1.0, 0.0, 0.0)
            m.version += 1
            for _ in range(3):
                r.state(m)
                r.at = 0
                r.step(m, lambda: False)
            check("changes without new pictures do not start it again", len(w.calls) == before, w.calls[before:])

            views.append(ns(n=3, deep="depth", jpeg=b"3", pose=(0.0, 0.0, 0.0)))
            w.during = lambda: setattr(w, "controls", True)
            r.at = 0
            r.step(m, lambda: False)
            check("an interrupted wall drawing keeps the picture for later", 3 not in r.inside and r.retry_at == 0, (r.inside, r.retry_at))
            quiet()
            r.at = 0
            r.state(m)
            r.step(m, lambda: False)
            check("the picture is drawn after he is idle again", 3 in r.inside, r.inside)

        log = out.getvalue()
        check("starts are logged with a reason", "[relief] started: he is idle and has new wall pictures" in log, log)
    finally:
        apart._kill("test over")
        stack.close()
    print("RESULT %d passed, %d failed" % (good, bad))
    sys.stdout.flush()
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
