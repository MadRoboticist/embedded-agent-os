#!/usr/bin/env python3
"""Tests for depth.py and the ids of USB cameras (vision_detector.py): no camera needed. The driver of Linux is played by Driver below."""
import ctypes
import math
import os
import struct
import sys
import tempfile
import threading
import time
import zlib

T = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import apart
import depth as D
import maps
import near
import simulator
import solid
import stitch
import vision_detector as vd

failed = done = 0


def check(name, ok, info=""):
    global failed, done
    done += 1
    if not ok:
        failed += 1
        print("FAIL %s %s" % (name, info))


def close(a, b, by):
    return all(abs(x - y) <= by for x, y in zip(a, b))


# ---- which cameras there are
def usb(port, vid, pid, serial=None, speed="480"):
    d = T + "/usb/" + port
    os.makedirs(d)
    for k, v in (("idVendor", vid), ("idProduct", pid), ("serial", serial), ("speed", speed)):
        if v is not None:
            open(d + "/" + k, "w").write(v + "\n")
    return d


def video(sys_, n, port, part, name, index=0):
    d = "%s/%s:1.%d" % (port, os.path.basename(port), part)
    if not os.path.isdir(d):
        os.makedirs(d)
        open(d + "/bInterfaceNumber", "w").write("%02d\n" % part)
    v = "%s/video4linux/%s/video%d" % (d, os.path.basename(sys_), n)
    os.makedirs(v)
    os.symlink(v, "%s/video%d" % (sys_, n))
    open(v + "/index", "w").write("%d\n" % index)
    open(v + "/name", "w").write(name + "\n")
    os.symlink(d, v + "/device")


def cameras(what, sys_=[0]):
    sys_[0] += 1
    vd.SYS_VIDEO = "%s/v%d" % (T, sys_[0])
    os.makedirs(vd.SYS_VIDEO)
    for n, w in enumerate(what):
        video(vd.SYS_VIDEO, w[4] if len(w) > 4 else n, *w[:4])
    return vd.usb_cameras()


a, b = usb("1-1", "046d", "0825", "A1B2C3"), usb("1-2", "046d", "0825", "D4E5F6")
real = usb("2-1", "8086", "0b07", "012345678901", "5000")
c1 = cameras([(a, 0, "Webcam", 0), (b, 0, "Webcam", 0)])
check("a camera goes by its serial number", [c["id"] for c in c1] == ["usb:046d:0825:A1B2C3", "usb:046d:0825:D4E5F6"], c1)
check("they are told apart by name too", len(set(c["name"] for c in c1)) == 2)
a2, b2 = usb("1-4", "046d", "0825", "D4E5F6"), usb("1-3", "046d", "0825", "A1B2C3")
c2 = cameras([(a2, 0, "Webcam", 0), (b2, 0, "Webcam", 0)])
check("on other ports and in another order they keep their ids", set(c["id"] for c in c2) == set(c["id"] for c in c1))
check("what was chosen before is still found", vd.same_camera("usb:046d:0825#2", c1) == "usb:046d:0825:D4E5F6" and vd.same_camera("csi", c1) == "csi" and vd.same_camera("usb:x:y", c1) == "usb:x:y")
n1, n2 = usb("1-5", "1111", "2222"), usb("1-6", "1111", "2222")
c3 = cameras([(n1, 0, "Cheap", 0), (n2, 0, "Cheap", 0)])
check("without numbers of their own only the ports are left", [c["id"] for c in c3] == ["usb:1111:2222", "usb:1111:2222#2"], c3)
c4 = cameras([(real, 0, "RealSense: depth", 0), (real, 0, "RealSense: depth", 1), (real, 3, "RealSense: rgb", 0), (a, 0, "Webcam", 0)])
check("a RealSense is one camera, by its color picture", len(c4) == 2 and c4[0]["device"] == 2 and c4[0]["name"] == "RealSense D435" and c4[0]["id"] == "usb:8086:0b07:012345678901", c4)
check("and knows its other streams", c4[0]["nodes"] == [0, 1, 2] and not c4[0]["usb2"] and c4[0]["model"] in D.MODELS)


class Main(object):
    choice, camera_source, csi_seen, camera_ok, running = "usb:046d:0825", "usb:046d:0825:A1B2C3", False, True, True
    second = third = None


vd.has_csi = lambda: False
m = Main()
m.second, m.third = vd.SecondCamera(m), vd.ThirdCamera(m)
check("nobody makes it the back camera unasked", m.second._wanted() is None, m.second._wanted())
m.second.set["camera"] = "usb:8086:0b07"
check("but it can be chosen", m.second._wanted() == "usb:8086:0b07:012345678901")


v = vd.VisionSystem.__new__(vd.VisionSystem)
v.choice = v.last = None
v.choice_name, v.csi_seen, v.camera_error = "", False, ""
v._try_camera = lambda which, label, device=None: (object(), which, None) if which != "csi" else (None, None, None)
web = usb("1-7", "046d", "0825", "A1B2C3")
two = [(real, 0, "RealSense: depth", 0, 0), (real, 3, "RealSense: rgb", 0, 1), (web, 0, "Webcam", 0, 5)]
cameras(two)
check("nobody chose: not the RealSense, though it has the lowest number", v._open_camera()[1] == "usb:046d:0825:A1B2C3")
third = usb("1-8", "046d", "0825", "ZZ999")
cameras(two[:2] + [(third, 0, "Webcam", 0, 3), (web, 0, "Webcam", 0, 6)])
check("the one of last time stays in front, whatever its number", v._open_camera()[1] == "usb:046d:0825:A1B2C3" and "A1B2C3" in open(vd.LAST_PATH).read())
cameras(two[:2])
check("when it is gone, the RealSense doesn't take its place", v._open_camera()[1] is None and "not connected" in v.camera_error, v.camera_error)
v.last = None
check("alone it may be the front camera", v._open_camera()[1] == "usb:8086:0b07:012345678901")


# ---- three cameras at once, as he has them now: the old one at the floor, the RealSense ahead, the built-in one behind
class Three(object):
    choice, camera_source, csi_seen, camera_ok, running = None, "usb:046d:0825:A1B2C3", True, True, True
    second = third = None

    def cameras(self):
        return {"cameras": [{"id": c["id"], "name": c["name"]} for c in vd.usb_cameras()] + [{"id": "csi", "name": "Built-in camera"}], "camera": self.camera_source}


for f in (vd.THIRD_PATH, vd.SECOND_PATH):
    if os.path.exists(f):
        os.remove(f)
cameras(two)
t = Three()
t.second, t.third = vd.SecondCamera(t), vd.ThirdCamera(t)
check("the RealSense looks ahead without being asked", t.third._wanted() == "usb:8086:0b07:012345678901" and t.second._wanted() == "csi", (t.third._wanted(), t.second._wanted()))
check("and that is kept", vd.ThirdCamera(t).set["camera"] == "usb:8086:0b07:012345678901")
t.third.change({"camera": "off"})
check("taken off him, it stays off", vd.ThirdCamera(t)._wanted() is None)
vd._VISION, was = t, vd._VISION
check("then he says that one is not used", [c["name"] for c in vd.unused()] == ["RealSense D435"], vd.unused())
vd._VISION = was


# ---- talking to it
def answer(lens=(420.0, 421.0, 425.0, 238.0)):
    body = bytearray(496)
    struct.pack_into("<4f", body, 240 + 16 * D.ORDER.index((848, 480)), *lens)
    head = struct.pack("<HHIII", 1, D.TABLE, len(body), 0, zlib.crc32(bytes(body)) & 0xffffffff)
    out = bytearray(1024)
    struct.pack_into("<I", out, 0, D.GETINTCAL)
    out[4:4 + 512] = head + bytes(body)
    struct.pack_into("<I", out, 1020, 512)
    return bytes(out)


class Driver(object):
    """What uvcvideo answers."""

    def __init__(self, sizes=((1280, 720), (848, 480), (480, 270)), xu=True):
        self.sizes, self.xu, self.set, self.sent, self.queue, self.on, self.file = sizes, xu, {}, [], [], False, tempfile.TemporaryFile()

    def ioctl(self, fd, what, b, mutate=True):
        i = struct.unpack_from("<I", b)[0]
        if what == D.ENUM_SIZES:
            if i >= len(self.sizes) or struct.unpack_from("<I", b, 4)[0] != D.Z16:
                raise OSError(22, "end")
            struct.pack_into("<III", b, 8, 1, *self.sizes[i])
        elif what == D.ENUM_RATES:
            if i >= 4:
                raise OSError(22, "end")
            struct.pack_into("<III", b, 16, 1, 1, (30, 15, 6, 90)[i])
        elif what == D.S_FMT:
            self.w, self.h = struct.unpack_from("<II", b, 8)
            struct.pack_into("<I", b, 24, 2 * self.w)
        elif what == D.S_PARM:
            self.rate = struct.unpack_from("<II", b, 12)[1]
        elif what == D.REQBUFS:
            self.size = (2 * self.w * self.h + 4095) // 4096 * 4096
            self.file.truncate(self.size * i)
            os.ftruncate(self.fd, self.size * i)
        elif what == D.QUERYBUF:
            struct.pack_into("<I", b, 64, i * self.size)
            struct.pack_into("<I", b, 72, self.size)
        elif what == D.QBUF:
            self.queue.append(i)
        elif what == D.DQBUF:
            if not self.sent:
                raise BlockingIOError(11, "none")
            data, flags = self.sent.pop(0)
            n = self.queue.pop(0)
            os.pwrite(self.fd, data, n * self.size)
            struct.pack_into("<IIII", b, 0, n, 1, len(data), flags)
        elif what == D.STREAMON:
            self.on = True
        elif what == D.STREAMOFF:
            self.on = False
        elif what == D.UVC_QUERY:
            unit, ctrl, ask, size, at = struct.unpack("<BBBxHxxQ", bytes(b))
            if not self.xu or unit != 3:
                raise OSError(2, "no such control")
            have = {D.EMITTER: 1, D.HWMON: 1024}[ctrl]
            if ask == D.GET_LEN:
                ctypes.memmove(at, struct.pack("<H", have), 2)
            elif size != have:
                raise OSError(105, "size")
            elif ask == D.SET_CUR:
                self.set[ctrl] = ctypes.string_at(at, size)
            else:
                ctypes.memmove(at, answer(), size)
        return 0


class Ctl(object):
    def __init__(self, d):
        self.ioctl = d.ioctl


def opened(d, usb2=False):
    d.path = tempfile.mktemp(dir=T)
    open(d.path, "w").close()
    d.fd = os.open(d.path, os.O_RDWR)
    D.fcntl = Ctl(d)
    return D.Stream(d.path, usb2)


keep, ready = D.fcntl, D.select
d = Driver()
s = opened(d)
check("the size he wants, 15 a second", (s.w, s.h, d.rate) == (848, 480, 15) and d.on, (s.w, s.h, d.rate))
check("its projector is on", d.set[D.EMITTER] == b"\x01" and s.projector)
check("the table is asked for as its firmware wants it", d.set[D.HWMON][:12] == struct.pack("<HHII", 20, 0xcdab, 0x15, 25) and len(d.set[D.HWMON]) == 1024)
check("its own lens", s.known and close(s.lens, (420, 421, 425, 238), 0.01), s.lens)


class Sel(object):
    @staticmethod
    def select(*a):
        return ([1], [], []) if d.sent else ([], [], [])


D.select = Sel
one, two = [np.full((480, 848), k, np.uint16) for k in (1000, 2000)]
two[7, 9] = 1234
d.sent = [(one.tobytes(), 0), (two.tobytes(), 0)]
got = s.read()
check("the newest picture", got is not None and got.shape == (480, 848) and got[0, 0] == 2000 and got[7, 9] == 1234)
check("the buffers go back", len(d.queue) == 4)
d.sent = [(one.tobytes()[:5000], 0)]
check("half a picture is none", s.read() is None)
d.sent = [(one.tobytes(), 0x40)]
check("nor a broken one", s.read() is None and len(d.queue) == 4)
try:
    s.read(wait=0)
    check("silence is an error", False)
except OSError as e:
    check("silence is an error", "no depth" in str(e))
s.close()
s.close()
check("closed", not d.on and s.fd is None)
d = Driver(xu=False)
s = opened(d, True)
check("slow USB: a small picture", (s.w, s.h) == (480, 270), (s.w, s.h))
check("without its table the usual lens, and he says so", not s.known and not s.projector and s.lens == D.usual_lens(480, 270))
s.close()
try:
    opened(Driver(sizes=((1, 1),)))
    check("no known size", False)
except OSError as e:
    check("no known size", "no depth picture" in str(e))
D.fcntl, D.select = keep, ready


def color(fx=1.4469, size=(1920, 1080)):
    body = bytearray(240)
    struct.pack_into("<f", body, 0, fx)
    struct.pack_into("<HH", body, 128, *size)
    out = bytearray(1024)
    struct.pack_into("<I", out, 0, D.GETINTCAL)
    out[4:260] = struct.pack("<HHIII", 1, D.COLOR_TABLE, 240, 0, zlib.crc32(bytes(body)) & 0xffffffff) + bytes(body)
    struct.pack_into("<I", out, 1020, 256)
    return bytes(out)


import sensors  # noqa: E402
got = D.color_of(color())
check("the color picture has a table of its own", got and abs(got[0] - 2 / 1.4469) < 1e-4 and got[1] == 0.5625, got)
check("at 16:9 that is 69.3 degrees, at 4:3 the middle of it", abs(sensors.color_fov(60.0, "RealSense D435", (1080, 1920), got) - 69.3) < 0.2 and abs(sensors.color_fov(60.0, "RealSense D435", (480, 640), got) - 54.8) < 0.3,
      sensors.color_fov(60.0, "RealSense D435", (480, 640), got))
check("the wrong table or a damaged one is not believed", D.color_of(answer()) is None and D.lens_of(color(), 848, 480) is None and D.color_of(color(99.0)) is None and D.color_of(b"\0" * 1024) is None)
bad = bytearray(answer())
bad[300] ^= 1
check("a damaged table is not believed", D.lens_of(answer(), 848, 480) and D.lens_of(bytes(bad), 848, 480) is None and D.lens_of(answer((9.0, 9.0, 1.0, 1.0)), 848, 480) is None)

# ---- what it shows
simulator_size = simulator.size
W, H = 424, 240
LENS = D.usual_lens(W, H)


def scene(mount, boxes=(), wall=None, floor=True, noise=0.004, dip=None, seed=3):
    """boxes: (right, forward, width, length, height) from his axle. wall: how far ahead."""
    rnd = np.random.RandomState(seed)
    v, u = np.mgrid[0:H, 0:W]
    cam = np.stack([(u - LENS[2]) / LENS[0], (v - LENS[3]) / LENS[1], np.ones(u.shape)], -1).reshape(-1, 3)
    ray, e = cam.dot(D.axes(mount)), np.array(D.eye(mount))
    z = np.full(len(ray), np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        if floor:
            z = np.where(ray[:, 2] < 0, -e[2] / ray[:, 2], z)
        if wall:
            k = (wall - e[1]) / ray[:, 1]
            z = np.where(k > 0, np.minimum(z, k), z)
        for r, f, w, l, h in boxes:
            lo, hi = np.array((r - w / 2, f - l / 2, 0.0)), np.array((r + w / 2, f + l / 2, h))
            p, q = (lo - e) / ray, (hi - e) / ray
            n, x = np.minimum(p, q).max(1), np.maximum(p, q).min(1)
            z = np.where((n < x) & (n > 0), np.minimum(z, n), z)
    z = z + rnd.normal(0, 1, len(z)) * noise * np.minimum(z, 9) ** 2
    return np.where((z > 0.28) & (z < 9), z * 1000, 0).astype(np.uint16).reshape(H, W)


def mount(tilt=5.0, lean=0.0, camera=1.15, back=False, yaw=0.0, side=0.0):
    return {"camera": camera, "tilt": tilt, "lean": lean, "yaw": yaw, "ahead": 0.1, "side": side, "fov": 87.0, "back": back, "bend": 0.0}


m0 = mount(20, 8, back=True, yaw=12, side=0.1)
l = stitch.Lens(dict(m0, fov=2 * math.degrees(math.atan(W / 2.0 / LENS[0]))), W, H)
ray = l.rays(np.array([[100.0, 50.0]]))[0]
mine = np.array([(100 - LENS[2]) / LENS[0], (50 - LENS[3]) / LENS[1], 1.0]).dot(D.axes(m0))
check("it is reckoned as his other cameras are", close((-ray[0], -ray[1], ray[2]), mine, 1e-6), (ray, mine))
for tilt, lean, typed in ((5, 0, 5), (0, 6, -10), (18, -9, 5), (2, 3, 0)):
    true = mount(tilt, lean)
    f = D.floor(D.points(scene(true), LENS), mount(typed, 0, 1.05))
    check("the floor tells how it sits: %s" % ((tilt, lean, typed),), f and abs(f[0] - 1.15) < 0.04 and abs(f[1] - tilt) < 1.0 and abs(f[2] - lean) < 1.0, f)
true = mount(3)
f = D.floor(D.points(scene(true, [(0.0, 3.0, 1.2, 1.0, 0.75)]), LENS), mount(0))
check("a table isn't the floor", f is None or abs(f[0] - 1.15) < 0.05, f)
check("without a floor nothing", D.floor(D.points(scene(true, wall=1.5, floor=False), LENS), mount(0)) is None)

stand, free = D.sort(D.points(scene(true, [(0.3, 2.5, 0.4, 0.4, 0.5)], wall=3.6), LENS), true, 1.6)
near_box = np.hypot(stand[:, 0] - 0.3, stand[:, 1] - 2.4) < 0.35
check("a box stands where it is", near_box.sum() >= 4 and abs(stand[near_box, 2].max() - 0.5) < 0.08, stand[near_box])
other = ~near_box & (stand[:, 1] < 3.3)
check("and nothing else", other.sum() == 0, stand[other])
check("the floor before it is free", len(free) > 30 and not (np.hypot(free[:, 0] - 0.3, free[:, 1] - 2.5) < 0.15).any(), len(free))
check("the wall behind", (stand[:, 1] > 3.4).sum() > 10)


# ---- all of it
class Clock(object):
    t = 100.0

    def __call__(self):
        return self.t


clock, at = Clock(), {"m": mount(0)}
deep = D.Depth(lambda: None, lambda which: at["m"], clock=clock)
raw = scene(mount(4, 5), [(0.0, 2.6, 0.5, 0.5, 0.6)])
for k in range(4):
    deep.take_in(raw, LENS, at["m"])
check("he doesn't believe the first pictures", deep.take() is None and "floor" in deep.note, deep.note)
for k in range(3):
    deep.take_in(raw, LENS, at["m"], 100.0)
got = deep.take()
check("then he goes by it", got is not None and deep.live and abs(deep.state()["tilt"] - 4) < 1 and abs(deep.state()["lean"] - 5) < 1, deep.state())
check("each only once", deep.take() is None)
check("and the box is there", got is not None and (np.hypot(got[0][:, 0], got[0][:, 1] - 2.4) < 0.3).any())
deep.take_in(raw, LENS, at["m"], 98.0)
check("an old one is no use", deep.take() is None)
again = D.Depth(lambda: None, lambda which: at["m"], clock=clock)
again.take_in(raw, LENS, at["m"], 100.0)
check("after a restart he still knows how it sits", again.take() is not None)
at["m"] = mount(10)
again.take_in(raw, LENS, at["m"], 100.0)
check("somebody typed other numbers: he looks anew", again.take() is None and not again.live)

# ---- what a photo keeps of it, to put the shape of his surroundings together later
whole = deep.shape()
rel = (0.3, -0.2, 0.7)
png, sat = D.keep(*whole.taken + (rel,))
q, ok = D.kept(png, sat)
p = stitch.where3(rel, whole())
off = np.array([(q[ok] - k)[np.linalg.norm(q[ok] - k, axis=1).argmin()] for k in p[::23]])       # its points lie a few centimetres apart, so what counts is no shift
check("the picture is kept with its place", ok.mean() > 0.2 and np.abs(np.median(off, 0)).max() < 0.01 and np.median(np.linalg.norm(off, axis=1)) < 0.05, (ok.mean(), np.median(off, 0), np.median(np.linalg.norm(off, axis=1))))
check("and needs little room", len(png) < 40000, len(png))

# ---- beside busy threads: it took 2 s, and was thrown away because it was too old
busy = [True]
quick = D.Depth(lambda: None, lambda which: mount(4, 5))
quick.apart = apart.Apart()
quick.floor, quick._typed = deep.floor, None
for _ in range(3):
    threading.Thread(target=lambda: [None for _ in iter(lambda: busy[0], False)], daemon=True).start()
took, t0 = [], time.time()
while len(took) < 12 and time.time() - t0 < 40:
    t = time.monotonic()
    quick.take_in(raw, LENS, mount(4, 5), t)
    took += [time.monotonic() - t] if quick.take() else []
    time.sleep(0.02)
busy[0] = False
quick.apart.close()
check("busy threads beside it don't make it too old", len(took) == 12 and np.median(took) < 0.4, np.round(took, 2))

given = []


class Fake(object):
    w, h, rate, known, projector, lens = W, H, 6, True, True, LENS

    def __init__(self, device, usb2):
        given.append(device)

    def read(self, use=True, wait=2.0):
        time.sleep(0.02)
        return raw if use else None

    def close(self):
        given.append("closed")


run = D.Depth(lambda: ("usb:x", "RealSense D435", "/dev/video1", False), lambda which: mount(4) if which == "usb:x" else None, make=Fake)
run.start()
end = time.time() + 20
while not run.live and time.time() < end:
    time.sleep(0.05)
check("it runs by itself", run.live and given == ["/dev/video1"], (run.note, given))
run.stop()
check("and closes the camera", given[-1] == "closed" and not run.live)
lone = D.Depth(lambda: ("usb:x", "RealSense D435", "/dev/video1", False), lambda which: None, make=Fake)
lone._watch()
check("without a place on him it is not used", "none of his cameras" in lone.note and len(given) == 2, lone.note)
broken = D.Depth(lambda: ("usb:x", "R", "/dev/video1", False), lambda which: mount(), make=lambda *a: (_ for _ in ()).throw(OSError("busy")))
broken.start()
time.sleep(0.3)
check("a fault is told, not fatal", "busy" in broken.note and broken._thread.is_alive(), broken.note)
broken.stop()

# ---- what he makes of it
n = near.Near(clock)
eye = (0.1, 1.15, 0.0)
cells = [(x / 10.0 + 0.05, 2.05, z, 0.0) for x in range(-2, 3) for z in (0.25, 0.55, 0.85, 1.2)]
for _ in range(3):
    n.add(cells, eye, through=True)
check("it stands close to him", any(abs(f - 2.1) < 0.2 for _, f, _ in n.things()), n.things())
clock.t += 1
for _ in range(14):
    clock.t += 0.2
    n.add([(x / 10.0 + 0.05, 3.05, z, 0.0) for x in range(-3, 4) for z in (0.1, 0.3, 0.6, 0.9, 1.2)] + [(x / 10.0 + 0.05, 2.05, 0.0, 0.0) for x in range(-3, 4)], eye, through=True)
low = near.Near(clock)
for _ in range(5):
    clock.t += 0.2
    low.add([(0.0, 1.5, 0.5, 0.0), (0.05, 1.52, 0.2, 0.0), (0.05, 1.52, 1.1, 0.0)], eye, through=True)       # a compressor, and a hose that hangs down to it
for _ in range(20):
    clock.t += 0.2
    low.add([(0.0, 3.0, z, 0.0) for z in (0.5, 0.7, 0.9)], eye, through=True)
check("he has looked over a low thing: it still stands there", any(f < 1.8 for _, f, _ in low.things()), low.things())
check("what stands behind it is seen: it is gone", not any(f < 2.6 for _, f, _ in n.things()) and any(f > 2.8 for _, f, _ in n.things()), n.things())

own, front = D.Own(), simulator.shape()[0]
arm = np.array([[0.0, front + 0.35, 0.5]])
for k in range(10):
    left = own.without(np.concatenate([arm, [[0.4, 3.0 - k * 0.2, 1.0]]]), (0.0, k * 0.4, k * 0.3))
check("what goes along with him through turns is his own", len(left) == 1 or left[0][1] != arm[0][1], left)
own, half = D.Own(), simulator.shape()[2]
for k in range(12):
    left = own.without(np.array([[half + 0.3, front + 0.2, 1.0]]), (0.0, k * 0.4, 0.0))
check("a wall that he drives along is not", len(left) == 1)
check("nothing is nothing", len(own.without(np.zeros((0, 3)), (0.0, 9.0, 0.0))) == 0)

q = D.pack(np.array([[0.5, 2.0, 0.7]]), np.array([[0.1, 1.0]]))
check("packed, the nearest first", q.tolist() == [[10, 100, 0], [50, 200, 70]] and D.good(q) and not D.good(q.astype(float)), q)
pose, cam = (1.0, 2.0, 0.6), (1.3, 1.8, 0.2)
r = D.seen_from(q, stitch.sub(cam, pose))
check("from another place it is the same", np.abs(stitch.where(cam, r[:, :2] / 100.0) - stitch.where(pose, q[:, :2] / 100.0)).max() < 0.02)


def view(n, pose, stood):
    v = stitch.View()
    v.n, v.pose, v.back, v.size, v.jpeg = n, pose, False, (640, 480), None
    v.cloud, v.stood = np.zeros((0, 6), np.float32), stood
    return v


box = np.array([[x / 10.0 + 0.05, 2.05, 0.6] for x in range(-3, 3)])
bare = np.array([[x / 10.0 + 0.05, y / 10.0 + 0.05] for x in range(-3, 3) for y in range(18, 24)])
so = solid.Solid(lambda: {"right": 0, "ahead": 0, "height": 0.4, "turn": 0, "tilt": 0, "lean": 0, "flip": False})
so._make([view(1, (0.0, 0.0, 0.0), D.pack(box, np.zeros((0, 2))))])
check("one photo's distances are enough for his map", len(so.cells) == 6 and abs(so.cells[:, 2].max() - 0.6) < 0.01, so.cells)
so._make([view(1, (0.0, 0.0, 0.0), D.pack(box, np.zeros((0, 2)))), view(2, (0.0, 0.0, 0.0), D.pack(np.zeros((0, 3)), bare)), view(3, (0.0, 0.0, 0.0), D.pack(np.zeros((0, 3)), bare))])
check("seen bare later, it is gone", len(so.cells) == 0, so.cells)
check("and that floor is known to be free", so.free([(0.05, 2.05)], 0.05, 0.5).all())
v = view(1, (0.0, 0.0, 0.0), q)
v.at = v.what = v.spot = v.sure = v.hidden = np.zeros(1)
check("it is kept with the photo", stitch.Stitch._arrays(v)["stood"] is q if hasattr(stitch, "Stitch") else True)

print("done: %d, failed: %d" % (done, failed))
sys.exit(1 if failed else 0)
