#!/usr/bin/env python3
"""
Everything that he measures and everything that the Mega is told, on one clock: one recording for each time that somebody or he himself drives.

It begins 3 seconds before the first move and ends 5 seconds after the last. Files are in $AGENT_WEIGHTS_ROOT/driving/bags/<time>/:
  bag.jsonl    one line for each reading: [when, what, its value]. when is time.monotonic() at the moment it was measured, or the command was sent
  bag.bin      what is no text: pictures, turns of the laser scanner, pictures of distances. The line says at which byte ("at") and how many ("n")
  about.json   how he was built and set then: how his cameras and scanner sit, the motion sensor's zero, the version, the map; "wall" and "clock" are the
               same moment on the clock of the day and on the one of the recording; "drives": the recordings of drive_recorder.py from that time

What there is ("what" in a line):
  cmd     what was sent to the Mega: {"x", "y", "dial", "l_arm", "r_arm", "estop", ...}, about 20 a second; {"arm_down"} for that setting
  stat    each status of the Mega, with what the wheels are really told, whoever drives, and the wheelbase's answer
  imu     each line of the motion sensor, as the Mega sent it, with its own clock ("ms")
  laser   each turn of the laser scanner. when is its end, "began" its begin. float32: degrees, metres, degrees, metres ...
  depth   twice a second a picture of distances: "w" x "h" uint16, millimetres
  pic     a picture of the camera "cam" ("main", "back" or "front"), JPEG. While a person drives, drive_recorder.py keeps them, and "file" says where
  pose    where he believed to be: "pose" on the map, "odo" by his moves alone, "by" what told it. Ten times a second

He must not drive or see worse for this. So the threads that measure and drive only put a reading in a line (put()), which costs them microseconds. One thread
writes, it alone turns things into text, and it may take PICTURES of a core for pictures. If the SSD is too slow, the oldest that waits is dropped and
counted ("lost" in about.json).

Look at one on any PC, and let the laser scanner and the motion sensor find his way anew from it: python3 bag.py <its folder>
Environment: ROBOT_BAG=0 turns it off, ROBOT_BAG_MAX_MB (default 4000) is how much is kept: the oldest go first.
Python 3.6 compatible. Test: test_bag.py
"""
import array
import bisect
import collections
import itertools
import json
import os
import re
import shutil
import sys
import tarfile
import threading
import time
import zipfile
import zlib

ROOT = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT", "~/ssd-weights")), "driving")
BAGS = os.path.join(ROOT, "bags")
BEFORE_S, TAIL_S, LONGEST_S = 3.0, 5.0, 600.0
WAITS = 4000                    # readings that may wait for the SSD: about 40 seconds
DEPTH_S = 0.5
PIC_S = 0.2                     # the same camera no more often
PICTURES = 0.04                 # share of one core
MOVES = 6                       # percent of the stick, as elsewhere: less is a stick that rests off center
MIN_FREE_MB = 1000
try:
    MAX_MB = max(50, int(os.environ.get("ROBOT_BAG_MAX_MB", "4000")))
except ValueError:
    MAX_MB = 4000

BAG = None                      # the Recorder, once it runs


def put(what, at, value, blob=None):
    """A reading, from any thread. It must not change any more afterwards."""
    b = BAG
    if b is not None:
        b.put(what, at, value, blob)


def wants_depth(at):
    """Whether a picture of distances from now is to be kept. They are large."""
    b = BAG
    if b is None or at - b.depth_at < DEPTH_S:
        return False
    b.depth_at = at
    return True


def boot():
    """The clock of a recording begins anew with each start of the computer."""
    try:
        with open("/proc/sys/kernel/random/boot_id") as f:
            return f.read().strip()
    except (OSError, IOError):
        return ""


def moves(what, value):
    """Whether that says that his wheels or arms are told to move."""
    if what == "cmd":
        return max(abs(value.get("x") or 0), abs(value.get("y") or 0)) > MOVES or any(value.get(k, 128) != 128 for k in ("l_arm", "r_arm"))
    if what == "stat" and value:
        return max(abs(value.get("x") or 0), abs(value.get("y") or 0)) > MOVES or value.get("source") == "xbox" and any(abs(value.get(k, 128) - 128) > 12 for k in ("rh", "rv"))
    return False


class Recorder(object):
    def __init__(self, folder=BAGS, on=lambda: True, about=dict, pose=lambda: None, cameras=None, clock=time.monotonic):
        """about() -> what is written once. pose() -> {"at", "pose", "odo", "by"} or None. cameras: {name: () -> vision_detector.Shot or None}"""
        self.folder, self.on, self.about, self.pose, self.cameras, self._clock = folder, on, about, pose, cameras or {}, clock
        self._new = collections.deque()
        self._ring = collections.deque()        # the last seconds, while he stands
        self.depth_at, self.lost = -99.0, 0
        self.name = None                        # of the recording that is being made
        self.note = ""
        self._text = self._bin = None
        self._began = self._moved = -1e9
        self._count, self._drives, self._size = {}, [], 0
        self._pics, self._next_pic, self._kept_at, self._posed = {}, 0.0, -1e9, None
        self._quit, self._thread = threading.Event(), None

    def put(self, what, at, value, blob=None):
        if len(self._new) >= WAITS:
            try:
                self._new.popleft()
            except IndexError:
                pass
            self.lost += 1
        self._new.append((at, what, value, blob))

    def start(self):
        self._thread = threading.Thread(target=self._run, name="bag", daemon=True)
        self._thread.start()
        return self

    def stop(self):
        self._quit.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(3.0)

    def _run(self):
        while not self._quit.wait(0.1 if self._text else 0.25):
            try:
                self.step()
            except Exception as e:
                print("[bag] %r" % e)
                self.note = "Not recorded: %s" % str(e)[:120]
                self._shut()
                self._quit.wait(5.0)
        try:
            self.step()
        finally:
            self._shut()

    def step(self):
        """What has come since the last time."""
        now = self._clock()
        if not self.on():
            self._new.clear()
            self._ring.clear()
            self._shut()
            return
        p = self.pose()
        if p and p.get("at") != self._posed:
            self._posed = p["at"]
            self._new.append((p["at"], "pose", dict((k, p[k]) for k in ("pose", "odo", "by", "lost") if k in p), None))
        for _ in range(len(self._new)):
            try:
                one = self._new.popleft()
            except IndexError:                  # put() has dropped it
                break
            if moves(one[1], one[2]):
                self._moved = max(self._moved, one[0])
            if self._text is not None:
                self._write(*one)
            else:
                self._ring.append(one)
        if self._text is None:
            while self._ring and self._ring[0][0] < now - BEFORE_S:
                self._ring.popleft()
            if now - self._moved < 1.0 and self._open(now):
                while self._ring:
                    self._write(*self._ring.popleft())
        if self._text is not None:
            self._look()
            self._text.flush()
            self._bin.flush()
            if now - self._moved > TAIL_S or now - self._began > LONGEST_S:
                self._shut()

    def _open(self, now):
        if not os.path.isdir(self.folder):
            os.makedirs(self.folder)
        st = os.statvfs(self.folder)
        if st.f_bavail * st.f_frsize < MIN_FREE_MB * 1048576:
            self.note = "Not recorded: less than %d MB free on the disk." % MIN_FREE_MB
            return False
        self._make_room()
        name, n = time.strftime("%Y%m%d-%H%M%S"), 1
        while os.path.exists(os.path.join(self.folder, name)):
            n += 1
            name = time.strftime("%Y%m%d-%H%M%S") + "-%d" % n
        path = os.path.join(self.folder, name)
        os.makedirs(path)
        try:
            more = self.about()
        except Exception as e:                  # the readings are worth having without it, too
            more = {"trouble": repr(e)}
        self._about = dict(more, format=1, boot=boot(), clock=self._clock(), wall=time.time())
        self._count, self._drives, self.lost, self._size, self.note = {}, [], 0, 0, ""
        self.name, self._began = name, now
        self._bin = open(os.path.join(path, "bag.bin"), "wb")
        self._tell()
        self._text = open(os.path.join(path, "bag.jsonl"), "w", encoding="utf-8")
        return True

    def _tell(self, **more):
        path = os.path.join(self.folder, self.name, "about.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump(dict(self._about, drives=self._drives, count=self._count, lost=self.lost, **more), f, default=_plain)
        os.replace(path + ".tmp", path)

    def _write(self, at, what, value, blob):
        if what == "laser":
            blob = array.array("f", itertools.chain.from_iterable(value.pop("turn"))) if "turn" in value else blob
        if what == "pic" and value.get("file"):
            self._kept_at = self._clock()
            drive = value["file"].split("/")[0]
            if drive not in self._drives:
                self._drives.append(drive)
                self._tell()
        if blob is not None:
            blob = blob.tobytes() if hasattr(blob, "tobytes") else blob
            value = dict(value, at=self._size, n=len(blob))
            self._bin.write(blob)
            self._size += len(blob)
        self._text.write(json.dumps([round(at, 4), what, value], default=_plain, separators=(",", ":")) + "\n")
        self._count[what] = self._count.get(what, 0) + 1

    def _look(self):
        """Pictures, if drive_recorder.py doesn't make them anyway: the camera whose last one is oldest first, and only so many that they cost little."""
        now = self._clock()
        if now < self._next_pic or now - self._kept_at < 1.0:
            return
        import vision_detector
        for cam in sorted(self.cameras, key=lambda c: self._pics.get(c, (0, -1e9))[1]):
            number, last = self._pics.get(cam, (None, -1e9))
            got = self.cameras[cam]() if now - last >= PIC_S else None
            if got is None or got[0] == number:
                continue
            begun = time.monotonic()
            jpg = vision_detector.small_jpeg(got[1], 640, 80)
            self._pics[cam] = got[0], now
            self._next_pic = now + min(1.0, (time.monotonic() - begun) / PICTURES)        # one that had to wait for the processor is no reason to see nothing for long
            if jpg:
                self._write(vision_detector.taken(got), "pic", {"cam": cam, "off": getattr(got, "off", None)}, jpg)
            return

    def _shut(self):
        if self._text is None:
            return
        text, self._text = self._text, None
        try:
            text.close()
            self._bin.close()
            self._tell(seconds=round(self._clock() - self._began, 1))
        except (OSError, IOError, ValueError) as e:
            print("[bag] %s" % e)
        self.name = None

    def _make_room(self):
        have = [(n, _size(os.path.join(self.folder, n))) for n in names(self.folder)]
        total = sum(s for _, s in have)
        for n, s in have:
            if total <= MAX_MB * 1048576:
                break
            shutil.rmtree(os.path.join(self.folder, n), ignore_errors=True)
            total -= s


def _plain(v):
    """What JSON doesn't know: numbers of numpy, and anything odd as text."""
    try:
        return v.tolist()
    except AttributeError:
        return list(v) if isinstance(v, (set, tuple)) else str(v)


def _size(path):
    return sum(os.path.getsize(os.path.join(path, f)) for f in os.listdir(path))


NAME = re.compile(r"\d{8}-\d{6}(-\d+)?$")


def names(folder=BAGS):
    """All recordings, oldest first."""
    return sorted(n for n in os.listdir(folder) if NAME.match(n)) if os.path.isdir(folder) else []


def listed(folder=BAGS, most=30):
    """For the page, newest first."""
    out, now = [], BAG.name if BAG is not None else None
    for n in names(folder)[::-1][:most]:
        about = _about(os.path.join(folder, n))
        out.append({"id": n, "mb": round(_size(os.path.join(folder, n)) / 1048576.0, 1), "seconds": about.get("seconds"), "count": about.get("count") or {}, "lost": about.get("lost") or 0, "now": n == now})
    return out


def _about(path):
    try:
        with open(os.path.join(path, "about.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, IOError, ValueError):
        return {}


def forget(drives, folder=BAGS):
    """A person deleted these drives: what was recorded beside them goes, too."""
    for n in names(folder):
        if (BAG is None or n != BAG.name) and set(_about(os.path.join(folder, n)).get("drives") or ()) & set(drives):
            shutil.rmtree(os.path.join(folder, n), ignore_errors=True)


def send(name, out, folder=BAGS, sessions=os.path.join(ROOT, "sessions")):
    """One recording as a .tar into a file or a connection, with the pictures that drive_recorder.py kept."""
    path = os.path.join(folder, name)
    with tarfile.open(fileobj=out, mode="w|") as t:
        for f in sorted(os.listdir(path)):
            t.add(os.path.join(path, f), arcname="%s/%s" % (name, f))
        for d in _about(path).get("drives") or ():
            if NAME.match(d) and os.path.isdir(os.path.join(sessions, d)):
                t.add(os.path.join(sessions, d), arcname="%s/%s" % (name, d))


# ------------------------------------------------------------- a small copy, for sending it from a phone

SMALL = os.path.join(ROOT, "small")
PART_MB = 8                     # files of this size have been sent from a phone before
OTHERS_S = 2.0                  # so often a picture of the cameras that don't look ahead


def packed(what, value, raw):
    """(line, bytes) of a laser turn or a picture of distances in about a tenth of the room. See Bag.blob()."""
    import numpy as np
    if what == "laser":                         # the scanner itself counts in 1/64 degree
        q = np.frombuffer(raw, np.float32).reshape(-1, 2) * np.array([64.0, 1000.0], np.float32)
        q = np.where(np.isfinite(q), q, 0).round().clip(0, 65535).astype(np.uint16).T
        return dict(value, pack="laser"), zlib.compress(_steps(q).tobytes(), 6)
    p = np.frombuffer(raw, np.uint16).reshape(value["h"], value["w"])[::2, ::2]
    value = dict(value, pack="depth", w=p.shape[1], h=p.shape[0])
    if value.get("lens"):
        value["lens"] = [v / 2.0 for v in value["lens"]]        # the pixels that stay are the even ones, so its middle halves, too
    return value, zlib.compress(_steps(p).tobytes(), 6)


def _steps(a):
    """What each is more than the one before it in its row: small numbers pack better."""
    out = a.copy()
    out[:, 1:] -= a[:, :-1]
    return out


def unpacked(value, raw):
    import numpy as np
    rows = 2 if value["pack"] == "laser" else value["h"]
    a = np.cumsum(np.frombuffer(zlib.decompress(raw), np.uint16).reshape(rows, -1), axis=1, dtype=np.uint16)
    return (a.T / np.array([64.0, 1000.0])).astype(np.float32).tobytes() if value["pack"] == "laser" else a.tobytes()


class Shrink(object):
    """Makes a small copy of a recording: all numbers, all pictures of distances, and for each of those the
    picture of the camera ahead that is nearest in time. In .zip files that can each be opened alone and sent from a phone.
    The recording stays as it is. It takes half of a core at most, and waits while he drives."""

    def __init__(self, name, folder=BAGS, out=SMALL, part_mb=PART_MB):
        self.name, self.path, self.out, self.most = name, os.path.join(folder, name), out, part_mb * 1048576
        self.share, self.parts, self.error, self.busy = 0.0, [], "", True
        self._zips, self._n = [], 0

    def start(self):
        threading.Thread(target=self.run, name="small bag", daemon=True).start()
        return self

    def run(self):
        try:
            self._run()
        except Exception as e:
            print("[bag] small copy: %r" % e)
            self.error = "It didn't work: %s" % str(e)[:150]
        finally:
            self.busy = False

    def state(self):
        return {"id": self.name, "busy": self.busy, "share": round(self.share, 2), "parts": self.parts, "error": self.error}

    def _run(self):
        if os.path.isdir(self.out):
            shutil.rmtree(self.out)             # the copy before this one
        os.makedirs(self.out)
        st = os.statvfs(self.out)
        if st.f_bavail * st.f_frsize < MIN_FREE_MB * 1048576:
            raise OSError("less than %d MB free on the disk" % MIN_FREE_MB)
        self._about, bag, last = _about(self.path), Bag(self.path, ()), {}
        keep = self._wanted()
        total, read = max(1, os.path.getsize(os.path.join(self.path, "bag.jsonl"))), 0
        self._begin()
        with open(os.path.join(self.path, "bag.jsonl"), encoding="utf-8") as f:
            for number, line in enumerate(f):
                begun, read = time.monotonic(), read + len(line)
                try:
                    at, what, value = json.loads(line)
                except ValueError:
                    continue
                if what in ("laser", "depth", "pic"):
                    k = value.get("cam")
                    if what == "pic" and number not in keep and (k == self._ahead or at - last.get(k, -1e9) < OTHERS_S - 0.1):
                        continue
                    raw = bag.blob(value)
                    if not raw:
                        continue
                    last[k] = at
                    value = dict((a, b) for a, b in value.items() if a not in ("file", "at", "n"))
                    value, raw = (value, self._less(raw)) if what == "pic" else packed(what, value, raw)
                    value.update(at=self._bin.tell(), n=len(raw))
                    self._bin.write(raw)
                    line = json.dumps([at, what, value], separators=(",", ":")) + "\n"
                    self.share = min(0.99, read / float(total))
                    while BAG is not None and BAG.name:
                        time.sleep(1.0)         # he drives
                    time.sleep(min(0.5, time.monotonic() - begun))
                self._text.write(line)
                if self._bin.tell() + self._text.tell() / 6 > self.most:
                    self._end()
                    self._begin()
        self._end()
        for n, z in enumerate(self._zips):
            name = "twisty-small-%s-%dof%d.zip" % (self.name, n + 1, len(self._zips))
            os.rename(z, os.path.join(self.out, name))
            self.parts.append({"file": name, "mb": round(os.path.getsize(os.path.join(self.out, name)) / 1048576.0, 1)})
        self.share = 1.0

    def _wanted(self):
        """The numbers of the lines with the pictures of the camera ahead that are to be kept. It and the depth camera are mostly the same device."""
        pics, deep = {}, []
        with open(os.path.join(self.path, "bag.jsonl"), encoding="utf-8") as f:
            for number, line in enumerate(f):
                if ',"pic",' in line[:40] or ',"depth",' in line[:40]:
                    try:
                        at, what, value = json.loads(line)
                    except ValueError:
                        continue
                    if what == "depth":
                        deep.append(at)
                    else:
                        pics.setdefault(value.get("cam"), []).append((at, number))
        self._ahead = "front" if "front" in pics else "main"
        some = sorted(pics.get(self._ahead, []))
        if not deep:                            # no depth camera: one a second
            deep = [some[0][0] + i for i in range(int(some[-1][0] - some[0][0]) + 1)] if some else []
        times, out = [q[0] for q in some], set()
        for at in deep:
            i = bisect.bisect_left(times, at)
            near = [j for j in (i - 1, i) if 0 <= j < len(some)]
            if near:
                out.add(some[min(near, key=lambda j: abs(times[j] - at))][1])
        return out

    def _less(self, jpg):
        import cv2
        import numpy as np

        import vision_detector
        if len(jpg) < 70000:
            return jpg
        img = cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR)
        return (vision_detector.small_jpeg(img, 640, 80) if img is not None else None) or jpg

    def _begin(self):
        self._n += 1
        self._bin = open(os.path.join(self.out, "bag.bin"), "wb")
        self._text = open(os.path.join(self.out, "bag.jsonl"), "w", encoding="utf-8")

    def _end(self):
        self._bin.close()
        self._text.close()
        z = os.path.join(self.out, "part%03d" % self._n)
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as f:
            inside = "%s/part%03d/" % (self.name, self._n)
            f.writestr(inside + "about.json", json.dumps(dict(self._about, small=True)))
            f.write(self._text.name, inside + "bag.jsonl")
            f.write(self._bin.name, inside + "bag.bin", zipfile.ZIP_STORED)
        os.remove(self._text.name)
        os.remove(self._bin.name)
        self._zips.append(z)


SHRINK = None


def shrink(name):
    """Begin with a small copy. Returns what is wrong, or None."""
    global SHRINK
    if name not in names() or BAG is not None and name == BAG.name:
        return "There is no such recording."
    if SHRINK is not None and SHRINK.busy:
        return None if SHRINK.name == name else "He is making another one. Wait until that is done."
    if SHRINK is None or SHRINK.name != name or not SHRINK.parts or not all(os.path.exists(os.path.join(SMALL, p["file"])) for p in SHRINK.parts):
        SHRINK = Shrink(name).start()
    return None


def part(name):
    """The path of a part of the small copy, or None."""
    return os.path.join(SMALL, name) if SHRINK is not None and not SHRINK.busy and name in [p["file"] for p in SHRINK.parts] else None


# ------------------------------------------------------------- reading one

class Bag(object):
    """One recording. rows: [(when, what, value)] in the order in which things happened, not in which they came."""

    def __init__(self, path, only=None):
        """only: these kinds, or all. path may hold the parts of a small copy, unpacked."""
        parts = [path] if os.path.exists(os.path.join(path, "bag.jsonl")) else [os.path.join(path, d) for d in sorted(os.listdir(path)) if d.startswith("part")]
        self.path, self.about, self.rows = path, _about(parts[0] if parts else path), []
        marks = [',"%s",' % k for k in only] if only is not None else None
        for p in parts if marks != [] else []:
            with open(os.path.join(p, "bag.jsonl"), encoding="utf-8") as f:
                for line in f:
                    if marks and not any(m in line[:40] for m in marks):
                        continue
                    try:
                        at, what, value = json.loads(line)
                    except ValueError:
                        continue                    # cut short by a power loss
                    if p != path and isinstance(value, dict) and "n" in value:
                        value["part"] = os.path.basename(p)
                    self.rows.append((at, what, value))
        self.rows.sort(key=lambda r: r[0])
        self._by = {}

    def of(self, what):
        """([when], [value]) of one kind."""
        if what not in self._by:
            some = [r for r in self.rows if r[1] == what]
            self._by[what] = [r[0] for r in some], [r[2] for r in some]
        return self._by[what]

    def blob(self, value):
        """The bytes that belong to a line."""
        if value.get("file"):
            for root in (self.path, os.path.join(ROOT, "sessions")):
                if os.path.exists(os.path.join(root, value["file"])):
                    with open(os.path.join(root, value["file"]), "rb") as f:
                        return f.read()
            return None
        with open(os.path.join(self.path, value.get("part") or "", "bag.bin"), "rb") as f:
            f.seek(value["at"])
            raw = f.read(value["n"])
        return unpacked(value, raw) if value.get("pack") else raw

    def turn(self, value):
        """[(degrees, metres)] of a "laser"."""
        a = array.array("f")
        a.frombytes(self.blob(value))
        return list(zip(a[0::2], a[1::2]))

    def depth(self, value):
        import numpy as np
        return np.frombuffer(self.blob(value), np.uint16).reshape(value["h"], value["w"])


def find(began, ended, boot_id, folder=BAGS):
    """The paths of the recordings from that time: by the clock of the same start of the computer."""
    out = []
    for n in names(folder):
        a = _about(os.path.join(folder, n))
        if boot_id and a.get("boot") == boot_id and a["clock"] - BEFORE_S - 1.0 < ended and a["clock"] + (a.get("seconds") or LONGEST_S) + 1.0 > began:
            out.append(os.path.join(folder, n))
    return out


# ------------------------------------------------------------- a drive once more

def again(bag):
    """The laser scanner and the motion sensor find his way anew, from what was measured, with the program as it is now. Returns
    [(when, (right, forward, turn) by the scanner now, or None while it has lost him)]."""
    import tempfile

    import gyro
    import scans
    now, turn, told, out, n = [0.0], [None], [None], [], 0
    g = gyro.Gyro(os.path.join(tempfile.mkdtemp(), "gyro.json"), clock=lambda: now[0])
    was = bag.about.get("gyro") or {}
    g.zero, g.up = was.get("zero"), was.get("up")
    g.scale, g.lessons = was.get("scale") or 1.0, was.get("lessons") or 0
    sits = dict(bag.about.get("lidar") or {})
    r = scans.Rider(lambda: turn[0], lambda: sits, lambda: told[0], clock=lambda: now[0], changed=lambda new, text: sits.update(new), gyro=g)
    for at, what, value in bag.rows:
        now[0] = max(now[0], at)
        if what == "stat":
            told[0] = (value.get("x") or 0, value.get("y") or 0, value.get("dial") or 0) if value and value.get("connected") else None
        elif what == "imu":
            g.feed(value, at, not told[0] or bool(told[0][0] or told[0][1]))
        elif what == "laser":
            n += 1
            turn[0] = value.get("number", n), at, bag.turn(value)
            r.step()
            out.append((at, tuple(float(v) for v in r.pose) if r.live() else None))
    return out


def words(bag):
    """What is in it, how evenly it came, and how much he turned by each."""
    import math
    if not bag.rows:
        return "It is empty."
    begin, end = bag.rows[0][0], bag.rows[-1][0]
    out = ["%.1f seconds, %d readings were lost" % (end - begin, bag.about.get("lost") or 0)]
    for k in sorted(set(r[1] for r in bag.rows)):
        t = bag.of(k)[0]
        out.append("%-6s %6d, %5.1f a second, longest gap %.2f s" % (k, len(t), len(t) / max(0.1, end - begin), max([b - a for a, b in zip(t, t[1:])] or [0.0])))
    poses = bag.of("pose")[1]
    if len(poses) > 1:
        out.append("then:  he counted a turn of %.1f degrees" % math.degrees(poses[-1]["odo"][2] - poses[0]["odo"][2]))
    if bag.of("laser")[0]:
        way = [p for _, p in again(bag) if p]
        if len(way) > 1:
            out.append("again: the laser scanner counts %.1f degrees, and had him in %d of %d turns" % (math.degrees(way[-1][2] - way[0][2]), len(way), len(bag.of("laser")[0])))
    return "\n".join(out)


def start(**how):
    global BAG
    if os.environ.get("ROBOT_BAG", "1").strip().lower() not in ("0", "false", "no", "off"):
        BAG = Recorder(**how).start()
    return BAG


def stop():
    if BAG is not None:
        BAG.stop()


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("python3 bag.py <folder of a recording>")
    print(words(Bag(sys.argv[1])))
