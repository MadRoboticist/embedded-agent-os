#!/usr/bin/env python3
"""The front camera (RealSense) getting back by itself: dropouts, the steps it tries, the waits, USB 2, and never blocking."""
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rs_reset

failed = []


def check(name, ok, info=""):
    print(("ok   " if ok else "FAIL ") + name + ("" if ok else "  %r" % (info,)))
    if not ok:
        failed.append(name)


class Clock(object):
    t = 1000.0

    def __call__(self):
        return self.t


class FakeUsb(object):
    def __init__(self, world, slow=0.0):
        self.world, self.slow, self.did = world, slow, []

    def _do(self, what):
        self.did.append(what)
        if self.slow:
            time.sleep(self.slow)
        self.world.act(what)
        ok = self.world.allow.get(what, True)
        return ok, "" if ok else "no permission"

    def port_reset(self, cam):
        return self._do("reset")

    def replug(self, cam):
        return self._do("replug")

    def power_cycle(self, cam):
        return self._do("power")


class World(object):
    """A fake RealSense: there or not, USB 3 or 2, giving pictures or not."""

    def __init__(self):
        self.clock = None
        self.there, self.usb2, self.gives = True, False, True
        self.fixes = {}
        self.allow = {}

    def look(self):
        return {"port": "1-2.3", "speed": "480" if self.usb2 else "5000", "usb2": self.usb2, "bus": 1, "dev": 4} if self.there else None

    def pictures(self):
        t = self.clock() if self.gives else self.clock() - 10.0
        return {"depth": t, "color": t, "used": True, "color_open": True}

    def act(self, what):
        if self.fixes.get(what):
            self.gives, self.there = True, True
            if self.fixes[what] == "usb3":
                self.usb2 = False


def make(slow=0.0):
    clock = Clock()
    world = World()
    world.clock = clock
    usb = FakeUsb(world, slow)
    said = []
    g = rs_reset.Guard(look=world.look, pictures=world.pictures, usb=usb, clock=clock, log=said.append,
                       event=lambda *a: said.append("event " + a[0]))
    return g, world, usb, clock, said


def run(g, clock, seconds, step=0.5):
    end = clock() + seconds
    while clock() < end:
        g.check()
        clock.t += step


# ---- a stall while it is on USB: opened again, never a USB reset
g, w, usb, clock, said = make()
run(g, clock, 3)
check("while it gives pictures nothing is done", not usb.did and g.status()["dropouts"] == 0 and g.status()["message"] == "", (usb.did, g.status()))
w.gives = False
run(g, clock, 1.0)
check("a stall is counted once", g.status()["dropouts"] == 1 and g.status()["state"] in ("down", "resetting"), g.status())
check("the page says it sends no pictures", g.status()["message"].startswith("Front camera sends no pictures"), g.status())
run(g, clock, 1)
check("it is opened again", g.generation == 1 and not usb.did, (g.generation, usb.did))
w.fixes["reopen"] = True
run(g, clock, 3)
w.gives = True
run(g, clock, 2)
check("and it says it is back", g.status()["recovered"] == 1 and g.status()["message"] == "", g.status())
check("each event is logged and noted for performance.log", any("dropped out" in s for s in said) and any(s.startswith("event front camera") for s in said) and any("back after" in s for s in said), said)

# ---- a stall that stays, while it is on USB: opened again a few times, never a USB-level reset
g, w, usb, clock, said = make()
run(g, clock, 2)
w.gives = False
run(g, clock, 300)
check("a frame stall never triggers a USB-level reset", not usb.did, usb.did)
check("it is opened again at most %d times" % rs_reset.STALL_REOPENS, g.generation == rs_reset.STALL_REOPENS, g.generation)
check("then it says it is left alone until pictures come", "left alone" in g.status()["message"], g.status())
w.gives = True
run(g, clock, 2)
check("pictures again: it is back", g.status()["recovered"] == 1 and g.status()["message"] == "", g.status())

# ---- one late check is not a stall, and less than STALL_S is not either
g, w, usb, clock, said = make()
run(g, clock, 2)
w.gives = False
g.check()
check("late on one check only: no dropout yet", g.status()["dropouts"] == 0, g.status())
w.gives = True
clock.t += 0.5
g.check()
w.gives = False
clock.t += 0.5
g.check()
check("late, fine, late: still no dropout", g.status()["dropouts"] == 0, g.status())
check("the stall threshold is about 5 s", rs_reset.STALL_S >= 5.0, rs_reset.STALL_S)
g, w, usb, clock, said = make()
w.pictures = lambda: {"depth": clock() - 4.0, "color": clock() - 4.0, "used": True, "color_open": True}
run(g, clock, 5)
check("4 s without a picture is not a stall", g.status()["dropouts"] == 0, g.status())

# ---- a busy consumer isn't a stall
rs_reset._LAST.update(depth=None, color=None)
rs_reset._OPENED.update(depth=None, color=None)
rs_reset._ENDED.update(depth=None, color=None)
rs_reset.opened("depth")
rs_reset.saw("depth")
rs_reset._OPENED["depth"] -= 8.0
rs_reset.busy("depth", True)
rs_reset._LAST["depth"] -= 8.0
pics = rs_reset._pictures()
check("a consumer busy with a picture it read is not late", pics["busy"]["depth"] and not rs_reset.Guard._late(time.monotonic(), pics), pics)
rs_reset.busy("depth", False)
pics = rs_reset._pictures()
check("once it reads again, 8 s without a picture is late", rs_reset.Guard._late(time.monotonic(), pics), pics)
rs_reset.closed("depth")

# ---- fresh color frames from any reader keep it alive
rs_reset._LAST.update(depth=None, color=None)
rs_reset._OPENED.update(depth=None, color=None)
rs_reset._ENDED.update(depth=None, color=None)
rs_reset.opened("depth")
rs_reset.opened("color")
rs_reset._OPENED["depth"] -= 8.0
rs_reset._OPENED["color"] -= 8.0
rs_reset._LAST["depth"] = time.monotonic() - 8.0
rs_reset._LAST["color"] = time.monotonic() - 8.0
rs_reset.saw_color("usb:046d:0825:abc")
check("another camera's picture doesn't count", rs_reset.Guard._late(time.monotonic(), rs_reset._pictures()))
rs_reset.saw_color("usb:8086:0b07:012345678901")
check("fresh RealSense color frames from the main view keep it alive", not rs_reset.Guard._late(time.monotonic(), rs_reset._pictures()))
rs_reset._LAST["color"] = time.monotonic() - 8.0
rs_reset.saw("depth")
check("fresh depth frames keep it alive while the color reader idles", not rs_reset.Guard._late(time.monotonic(), rs_reset._pictures()))
g = rs_reset.Guard(look=lambda: {"port": "1-2", "speed": "5000", "usb2": False, "bus": 1, "dev": 4}, pictures=rs_reset._pictures, clock=time.monotonic, log=lambda t: None, event=lambda *a: None)
check("the page is told pictures are fresh", g.status()["fresh"] is True, g.status())
rs_reset._LAST["depth"] = time.monotonic() - 8.0
g.state, g.message = "resetting", "Front camera sends no pictures, opening it again (1 of 2)"
check("with no fresh picture the page shows the note", g.status()["message"] != "" and g.status()["fresh"] is False, g.status())
rs_reset.saw("depth")
check("with a fresh picture the page doesn't claim a dropout", g.status()["message"] == "", g.status())
rs_reset.closed("depth")
rs_reset.closed("color")

# ---- the switch
os.environ["FRONT_CAMERA_WATCH"] = "0"
check("FRONT_CAMERA_WATCH=0 turns the watcher off", not rs_reset.enabled() and rs_reset.start() is None and rs_reset.GUARD is None)
os.environ.pop("FRONT_CAMERA_WATCH")
check("by default it is on", rs_reset.enabled())

# ---- lost on USB and nothing helps: the steps go on in order, with waits, and stop at the cap
g, w, usb, clock, said = make()
run(g, clock, 2)
w.there, w.gives = False, False
t0 = clock()
at = []
last = None
while clock() < t0 + 590:
    g.check()
    key = (len(usb.did), g.generation)
    if key != last:
        if last is not None:
            at.append((round(clock() - t0, 1), list(usb.did), g.generation))
        last = key
    clock.t += 0.5
check("lost on USB: opened again, then its port switched off and on (a reset needs it on USB)", [a[1] for a in at][:2] == [[], ["replug"]] and at[0][2] == 1, at[:6])
check("and no USB reset or power cycle while it is not on USB", "reset" not in usb.did and "power" not in usb.did, usb.did)
tries = len(usb.did) + g.generation
check("at most %d tries in 10 minutes" % rs_reset.MAX_TRIES, tries <= rs_reset.MAX_TRIES, (tries, at))
gaps = [b[0] - a[0] for a, b in zip(at, at[1:])]
check("with waits between tries", len(gaps) >= 1 and min(gaps) >= 4.0, gaps)
check("and it says when it gives up for now", "didn't help" in g.status()["message"], g.status())
run(g, clock, 120)
check("after 10 minutes it tries again", any(x.startswith("try 7") for x in said), [x for x in said if x.startswith("try")])

# ---- lost on USB
g, w, usb, clock, said = make()
run(g, clock, 2)
w.there, w.gives = False, False
run(g, clock, 4)
check("gone from USB is a dropout", g.status()["dropouts"] == 1 and any("not on USB" in x for x in said), (g.status(), said))
w.fixes["replug"] = True
run(g, clock, 60)
check("it comes back after its port is switched", w.there and g.status()["recovered"] == 1, (usb.did, g.status()))

# ---- USB 2: reset up to twice
g, w, usb, clock, said = make()
w.usb2 = True
w.fixes["reset"] = "usb3"
run(g, clock, 40)
check("on USB 2 it is reset, and comes back on USB 3", usb.did == ["reset"] and g.status()["usb"] == "3" and g.status()["message"] == "", (usb.did, g.status()))
check("USB 2 is not counted as a dropout", g.status()["dropouts"] == 0, g.status())

g, w, usb, clock, said = make()
w.usb2 = True
run(g, clock, 150)
check("if it stays on USB 2 it is reset twice only", usb.did == ["reset", "reset"], usb.did)
check("then it says it runs slower on USB 2", g.status()["message"] == rs_reset.USB2_NOTE and g.status()["state"] == "usb2", g.status())

# ---- never blocking: a reset that takes long happens in its own thread
g, w, usb, clock, said = make(slow=1.5)
g.clock = time.monotonic
w.clock = time.monotonic
g.start()
try:
    w.usb2 = True
    time.sleep(12.0)
    worst = 0.0
    for _ in range(40):
        t = time.monotonic()
        g.status()
        worst = max(worst, time.monotonic() - t)
        time.sleep(0.05)
    check("status never waits on a reset", worst < 0.05, worst)
    check("while the reset runs in the background", len(usb.did) >= 1, usb.did)
finally:
    g.stop()

# ---- sysfs: speed 480 is USB 2, 5000 is USB 3
root = tempfile.mkdtemp()
for name, vendor, product, speed in (("1-2", "8086", "0b07", "480"), ("1-3", "046d", "0825", "480")):
    os.makedirs(os.path.join(root, name))
    for k, v in (("idVendor", vendor), ("idProduct", product), ("speed", speed), ("busnum", "1"), ("devnum", "7")):
        with open(os.path.join(root, name, k), "w") as f:
            f.write(v + "\n")
got = rs_reset.find(root)
check("sysfs: the RealSense is found, on USB 2 at 480", got and got["port"] == "1-2" and got["usb2"] and got["dev"] == 7, got)
with open(os.path.join(root, "1-2", "speed"), "w") as f:
    f.write("5000\n")
check("sysfs: 5000 is USB 3", not rs_reset.find(root)["usb2"])

# ---- permission: without access it says so and goes on
usb = rs_reset.Usb(sys_root=root, dev_root=os.path.join(root, "none"))
ok, why = usb.port_reset({"bus": 9, "dev": 9, "port": "1-2"})
check("a reset it can't do is reported, not raised", not ok and why, why)
ok, why = usb.replug({"bus": 1, "dev": 7, "port": "1-2"})
check("switching its port without permission is reported", not ok and "permission" in why, why)

# ---- safety: a stale depth picture is not handed on, and obstacles it saw stay remembered
import depth as D
import numpy as np


class Clock2(object):
    t = 100.0

    def __call__(self):
        return self.t


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
clock2 = Clock2()
deep = D.Depth(lambda: None, lambda which: None, clock=clock2)
deep._at = 100.0
with deep._lock:
    deep._new = (np.zeros((1, 3)), np.zeros((1, 2)), (0, 0, 0), False)
clock2.t = 100.0 + D.STALE_S + 0.1
check("a depth picture older than %.1f s is not given on" % D.STALE_S, deep.take() is None)
deep._off()
check("once its stream stops, nothing of it is handed on", deep.take() is None and not deep.live)
import near
check("what it saw stand stays remembered for minutes, not cleared when it drops", near.STANDS_S >= 60.0, near.STANDS_S)

print("%d failed" % len(failed))
sys.exit(1 if failed else 0)
