#!/usr/bin/env python3
"""His page asks where he is several times a second. It gets that at once, however long it takes to draw the floor of 500 photos, and what the depth camera
tells counts, however long the TX1 works on a picture."""
import os
import sys
import tempfile
import time

HOME = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = HOME
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import awareness
import deep_ride
import stitch
import test_stitch as ts

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


m = awareness.Awareness(None, lambda: None, None, None)
st = m.stitch
for n, at in enumerate(((0.0, 0.0, 0.0), (0.3, 0.4, 0.3), (0.0, 0.9, 0.9))):
    img = ts.seen(*at)
    st.keep(st.look(img, False), at, img)
draw, slow = st.picture, [3.0]


def slowly():
    time.sleep(slow[0])
    return draw()


st.picture = slowly
m.shots = lambda: []
m._still_since = -99.0
m.start()
time.sleep(0.8)
t = time.time()
got = m.state()
took = time.time() - t
check("he says where he is although the floor is still being drawn", took < 0.5 and got["ok"] and got["stitch"]["floor"] is None, took)
end = time.time() + 12
while time.time() < end and not m.state()["stitch"]["floor"]:
    time.sleep(0.1)
first = m.state()["stitch"]["floor"]
check("and it comes when it is done", bool(first))
with st.lock:                                   # everything lies elsewhere now
    st._canvas, st.version = None, st.version + 1
time.sleep(0.6)
t = time.time()
got = m.state()
check("while it is drawn anew he shows the old one", time.time() - t < 0.5 and got["stitch"]["floor"] == first)
end = time.time() + 15
while time.time() < end and m.state()["stitch"]["floor"]["v"] == first["v"]:
    time.sleep(0.1)
check("and then the new one", m.state()["stitch"]["floor"]["v"] != first["v"])
slow[0] = 0.0
end = time.time() + 15
while time.time() < end and not os.path.exists(os.path.join(st.folder, "floor.npz")):
    time.sleep(0.1)
m.stop()
again = stitch.Stitch(folder=st.folder)
check("after a restart it is there at once", again.drawn() is not None and again.drawn()[1] == st.drawn()[1])
again.clear()
check("but not on a map that was emptied", again.drawn() is None and not os.path.exists(os.path.join(st.folder, "floor.npz")))


class NoLaser(object):
    at = -99.0
    take = told = lambda self, *a: None
    live = waiting = behind = contradicts = judge = lambda self, *a: False


def drive(ms, late):
    """30 seconds at 0.2 m/s. ms: seconds that he works on a picture. late: how old it is when he begins. Returns how far he went, and what the map was told."""
    now = [100.0]
    d = deep_ride.DeepRider(lambda: None, clock=lambda: now[0])
    d._key, d.ms = 1, 1000.0 * ms
    seen, waits = awareness.by_all(NoLaser(), [], None, lambda: now[0], d, lambda: (30, 0, 0))
    d._note(100.0, (0, 0, 0), True)
    told, shot, way = 0.0, None, 0.0
    while now[0] < 130.0:
        now[0] += 0.1
        if shot is None:
            shot, d._look = (now[0] - late, now[0] + ms), now[0]
        elif now[0] >= shot[1]:
            way = 0.2 * (shot[0] - 100.0)
            d._note(shot[0], (0, way, 0), True)
            d.path = [way, 0.0]
            shot = d._look = None
        if not waits():
            got = seen()
            told += got[1] if got and got[3] else 0.0
            if not seen.trust.sees("depth"):        # until it has shown that it sees him move, the wheels carry him
                told = way
    return way, told


for ms, late in ((0.03, 0.05), (0.2, 0.4), (0.5, 0.2), (1.1, 0.4)):
    way, told = drive(ms, late)
    check("the depth camera counts when a picture takes %.2f s" % ms, abs(way - told) < 0.25, (way, told))
print("RESULT %d passed, %d failed" % (good, bad))
sys.stdout.flush()
os._exit(1 if bad else 0)
