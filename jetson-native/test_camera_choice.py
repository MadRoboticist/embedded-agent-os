#!/usr/bin/env python3
"""Choosing between the CSI camera and USB cameras. No camera needed; Python 3.6 compatible."""
import json
import os
import sys
import tempfile
import time
import types

T = tempfile.mkdtemp(prefix="cam-")
os.environ["AGENT_WEIGHTS_ROOT"] = T
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_detector as v

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def wait(test, timeout=5):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


def put(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def plug(number, port, vendor, product, name, index=0):
    """The sysfs entries the kernel makes for a camera on a USB port, or for the CSI sensor."""
    if port:
        dev = "%s/devices/usb1/%s" % (T, port)
        put(dev + "/idVendor", vendor + "\n")
        put(dev + "/idProduct", product + "\n")
        face = dev + "/%s:1.0" % port
    else:
        face = T + "/devices/54080000.vi"
    node = "%s/video4linux/video%d" % (face, number)
    put(node + "/name", name + "\n")
    put(node + "/index", "%d\n" % index)
    if not os.path.islink(node + "/device"):
        os.symlink(face, node + "/device")
    os.symlink(node, "%s/class/video%d" % (T, number))


def unplug(number):
    os.remove("%s/class/video%d" % (T, number))


os.makedirs(T + "/class")
v.SYS_VIDEO = T + "/class"
OPEN, SET, MOST = [], [], [0]


class Frame(object):
    def __init__(self, camera):
        self.camera = camera


class Cap(object):
    """/dev/videoN works while it is plugged in; CSI while its node is there."""
    def __init__(self, what, api=None):
        self.what = "csi" if isinstance(what, str) else what - 200
        OPEN.append(self)
        MOST[0] = max(MOST[0], len(OPEN))

    def _there(self):
        return os.path.exists("%s/class/video%d" % (T, 0 if self.what == "csi" else self.what))

    def isOpened(self):
        return self._there()

    def set(self, k, val):
        SET.append((k, val))

    def read(self):
        time.sleep(0.01)
        return (True, Frame(self.what)) if self._there() and self in OPEN else (False, None)

    def release(self):
        if self in OPEN:
            OPEN.remove(self)


class Jpg(object):
    def __init__(self, camera):
        self.camera = camera

    def tobytes(self):
        return str(self.camera).encode()


sys.modules["cv2"] = types.SimpleNamespace(
    VideoCapture=Cap, CAP_GSTREAMER=1800, CAP_V4L2=200, CAP_PROP_FOURCC="fourcc", CAP_PROP_FRAME_WIDTH="w", CAP_PROP_FRAME_HEIGHT="h",
    CAP_PROP_FPS="fps", IMWRITE_JPEG_QUALITY=1, VideoWriter_fourcc=lambda *a: "".join(a), imencode=lambda e, f, o=None: (True, Jpg(f.camera)))
v.VisionSystem._draw = lambda self, frame, dets: frame

plug(0, None, "", "", "vi-output, ov5693 6-0036")
s = v.VisionSystem()
s.start()
seen = lambda want: wait(lambda: s.get_latest_jpeg() == want)
ids = lambda: [c["id"] for c in s.cameras()["cameras"]]
check("CSI alone works as before", seen(b"csi") and s.cameras() == {"cameras": [{"id": "csi", "name": "Built-in camera"}], "camera": "csi"}, s.cameras())
plug(1, "1-2", "046d", "0825", "UVC Camera (046d:0825)")
plug(2, "1-2", "046d", "0825", "UVC Camera (046d:0825)", index=1)
cam = "usb:046d:0825"
check("a USB camera is listed once", ids() == ["csi", cam], s.cameras())
check("plugging it in changes nothing", s.camera_source == "csi")
MOST[0] = 0
check("switch to USB", s.choose(cam)["ok"] and seen(b"1") and s.camera_source == cam and s.cameras()["camera"] == cam)
check("the first camera is let go before the second opens", MOST[0] == 1, MOST)
check("compressed picture", SET[0] == ("fourcc", "MJPG") and ("w", 640) in SET, SET)
unplug(1), unplug(2)
check("unplugged: no old picture, and it says so", wait(lambda: s.get_latest_jpeg() is None and "not connected" in s.camera_error)
      and s.get_latest_raw_jpeg() is None and not s.camera_ok and s.cameras()["cameras"][-1]["name"].endswith("(not connected)"), (s.camera_error, s.cameras()))
time.sleep(0.3)
check("it does not turn to the other camera by itself", s.get_latest_jpeg() is None)
plug(3, "1-4", "046d", "0825", "UVC Camera")
check("plugged into another port, with another number: comes back", seen(b"3") and s.camera_ok and s.camera_error == "")
check("unknown cameras are refused", not s.choose("usb:1:2")["ok"] and not s.choose(None)["ok"] and s.choice == cam)
s.stop()
check("stop lets go", OPEN == [] and not any(t.is_alive() for t in s._threads))

s = v.VisionSystem()
s.start()
check("the choice survives a restart", seen(b"3"))
v_has, v.has_csi = v.has_csi, lambda: False
check("the built-in camera stays in the list if its driver does not show it", ids() == ["csi", cam], s.cameras())
v.has_csi = v_has
unplug(3)
wait(lambda: s.get_latest_jpeg() is None)
t = time.time()
check("back to the built-in camera at once, also while waiting", s.choose("csi")["ok"] and seen(b"csi") and time.time() - t < 1)
s.stop()
put(v.CHOICE_PATH, "[broken")
unplug(0)
plug(4, "1-1", "1111", "2222", "Cam A")
plug(5, "1-3", "1111", "2222", "Cam A")
s = v.VisionSystem()
s.start()
check("no choice and no CSI: the USB camera is used", seen(b"4"))
check("two of the same kind", ids() == ["usb:1111:2222", "usb:1111:2222#2"] and s.choose("usb:1111:2222#2")["ok"] and seen(b"5"), s.cameras())
s.stop()

# the second camera
unplug(4), unplug(5)
os.remove(v.CHOICE_PATH)
plug(0, None, "", "", "vi-output, ov5693 6-0036")
plug(6, "1-2", "046d", "0825", "UVC Camera")
garbled, v.garbled = v.garbled, lambda f: False
shape = lambda c: None if c is None else c.camera
got = lambda: shape((two.frame() or (0, None))[1])
s = v.VisionSystem()
s.choose(cam)
two = s.second = v.SecondCamera(s)
s.start()
two.start()
check("the built-in camera runs beside the USB camera", seen(b"6") and wait(lambda: got() == "csi") and two.state()["live"], two.state())
check("it looks backward unless told otherwise, then it is only a picture", two.behind() is not None and two.change({"points": ""}) is None and two.behind() is None and two.frame() and two.change({"points": "back"}) is None)
MOST[0] = 0
check("the main view can take it", s.choose("csi")["ok"] and seen(b"csi") and MOST[0] <= 2, MOST)
check("then the other one is the second", wait(lambda: got() == 6, 8), two.state())
check("and back", s.choose(cam)["ok"] and seen(b"6") and wait(lambda: got() == "csi", 8), two.state())
check("no camera is open twice", len(OPEN) == 2 and set(c.what for c in OPEN) == {"csi", 6}, [c.what for c in OPEN])
check("off", two.change({"camera": "off"}) is None and wait(lambda: got() is None) and len(OPEN) == 1)
check("nonsense is refused", two.change({"camera": "usb:9:9"}) and two.change({"points": "up"}))
check("the settings survive a restart", v.SecondCamera(s).set == {"camera": "off", "points": "back", "flip": False})
two.change({"camera": "auto"})
wait(lambda: got() == "csi")
unplug(0)
check("gone: no old picture", wait(lambda: two.frame() is None))
two.stop()
s.stop()
check("both let go", wait(lambda: OPEN == []))

# the third one, that looks up at faces
Cap.grab = lambda self: True
plug(0, None, "", "", "vi-output, ov5693 6-0036")
plug(7, "1-3", "1234", "0001", "Face Cam")
face = "usb:1234:0001"
s = v.VisionSystem()
s.choose(cam)
two, three = v.SecondCamera(s), v.ThirdCamera(s)
s.second, s.third = two, three
up = lambda: shape((three.frame() or (0, None))[1])
for c in (s, two, three):
    c.start()
check("nobody added it: it stays closed", seen(b"6") and wait(lambda: got() == "csi") and up() is None and len(OPEN) == 2)
check("three at once", three.change({"camera": face}) is None and wait(lambda: up() == 7) and got() == "csi" and len(OPEN) == 3, [c.what for c in OPEN])
check("it tells where it looks, and is never taken for the one behind", three.face_frame()[2] == "up" and three.behind() is None and three.change({"points": "back"}))
unplug(0)
time.sleep(0.5)
check("the back camera is gone: this one does not take its place", wait(lambda: got() is None) and up() == 7 and two._wanted() is None)
check("the main view can take it", s.choose(face)["ok"] and seen(b"7") and wait(lambda: up() is None) and len([c for c in OPEN if c.what == 7]) == 1, [c.what for c in OPEN])
check("the choice survives a restart", v.ThirdCamera(s).set["camera"] == face)
for c in (three, two, s):
    c.stop()
check("all let go", wait(lambda: OPEN == []))
unplug(7)
os.remove(v.THIRD_PATH)
unplug(6)
put(v.CHOICE_PATH, '{"id": "usb:1111:2222"}')
plug(4, "1-1", "1111", "2222", "Cam A")
v.garbled = garbled

# a camera that starts with scrambled colors
import numpy as np
yy, xx = np.mgrid[0:480, 0:640]
smooth = np.dstack([xx * 255 // 640, yy * 255 // 480, (xx + yy) * 255 // 1120]).astype("uint8")
colors = np.array([[0, 255, 0], [255, 0, 255], [0, 80, 255], [255, 170, 0]], "uint8")
scrambled = colors[(yy // 4 + xx // 9 * 3) % 4]
vivid = colors[(yy // 60 + xx // 80) % 4]
check("scrambled colors are recognized", v.garbled(scrambled) and not v.garbled(smooth) and not v.garbled(vivid) and not v.garbled(np.zeros((480, 640, 3), "uint8")))
noise = np.random.RandomState(1).normal(0, 25, smooth.shape)
check("a noisy picture is not", not v.garbled(np.clip(smooth + noise, 0, 255).astype("uint8")))


class Real(np.ndarray):
    camera = "good"


STARTS = [0]


class Bad(Cap):
    def __init__(self, what, api=None):
        Cap.__init__(self, what, api)
        STARTS[0] += 1
        self.bad = STARTS[0] < 3

    def read(self):
        time.sleep(0.01)
        return True, (scrambled if self.bad else smooth).view(Real)


sys.modules["cv2"].VideoCapture = Bad
v.GARBLED_CLOSED_S = 0.2
s = v.VisionSystem()
shown = []
draw = v.VisionSystem._draw
v.VisionSystem._draw = lambda self, frame, dets: shown.append(v.garbled(frame)) or frame
s.start()
check("the page says why there is no picture", wait(lambda: "garbled" in s.camera_error) and s.get_latest_jpeg() is None and not s.camera_ok)
check("it restarts the camera until the picture is good", seen(b"good") and s.camera_ok and s.camera_error == "" and STARTS[0] == 3, (STARTS, s.camera_error))
check("no scrambled picture was ever used", shown and not any(shown))
s.stop()
v.VisionSystem._draw = draw


class Odd(Cap):
    """Stalls, and then fails in a way nobody thought of."""
    mode = ""

    def read(self):
        while Odd.mode == "stall" and s.running:
            time.sleep(0.02)
        if Odd.mode == "crash":
            Odd.mode = ""
            raise RuntimeError("out of memory")
        time.sleep(0.01)
        return True, smooth.view(Real)


sys.modules["cv2"].VideoCapture = Odd
v.FRESH_S = 0.3
s = v.VisionSystem()
s.start()
check("a picture", seen(b"good") and s.fresh_frame() and s.get_latest_raw_jpeg(None))
Odd.mode = "stall"
check("the camera stalls: the last picture is not taken for a live one", wait(lambda: s.get_latest_jpeg() is None) and s.fresh_frame() is None and s.get_latest_raw_jpeg() is None)
Odd.mode = "crash"
check("an unexpected error: said, and the camera is started again", wait(lambda: "out of memory" in s.camera_error) and seen(b"good") and s.camera_ok)
s.stop()
check("and nothing keeps running", not any(t.is_alive() for t in s._threads))

print("RESULT %d passed, %d failed" % (sum(results), len(results) - sum(results)))
sys.exit(0 if all(results) else 1)
