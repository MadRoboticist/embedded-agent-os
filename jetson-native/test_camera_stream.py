#!/usr/bin/env python3
"""The camera streams of his page: each picture encoded once and shared, sent only when new, never queued for a slow page.

Plain script: python test_camera_stream.py
"""
import os
import socket
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import camera_stream

fails = []


def check(what, ok, detail=""):
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else "  " + str(detail)))
    if not ok:
        fails.append(what)


class Shot(tuple):
    def __new__(cls, n, at):
        s = tuple.__new__(cls, (n, b"frame"))
        s.at = at
        return s


class Other(object):
    def __init__(self):
        self.seq, self.live, self.encodes = 1, True, 0
        self.faces = (0.0, [])

    def frame(self):
        return Shot(self.seq, time.monotonic()) if self.live else None

    def jpeg(self, max_width=512, quality=80, names=False):
        self.encodes += 1
        return b"\xff\xd8other%d\xff\xd9" % self.seq


class Vision(object):
    def __init__(self):
        self.seq, self.live, self.encodes, self.places = 1, True, 0, 0
        self.faces = (0.0, [])
        self.second, self.third = Other(), None

    def fresh_frame(self):
        return Shot(self.seq, time.monotonic() - 0.05) if self.live else None

    def get_latest_jpeg(self):
        self.encodes += 1
        return b"\xff\xd8main%d\xff\xd9" % self.seq

    def placeholder_jpeg(self):
        self.places += 1
        return b"\xff\xd8placeholder\xff\xd9"


class Handler(object):
    def __init__(self, sock):
        self.connection = sock
        self.wfile = sock.makefile("wb")
        self.headers = []

    def send_response(self, code):
        self.headers.append(code)

    def send_header(self, k, v):
        self.headers.append((k, v))

    def end_headers(self):
        pass


def parts_in(data):
    out = []
    for chunk in data.split(b"--frame\r\n")[1:]:
        head, _, rest = chunk.partition(b"\r\n\r\n")
        h = dict(line.split(b": ", 1) for line in head.split(b"\r\n") if b": " in line)
        n = int(h[b"Content-Length"])
        out.append((h, rest[:n]))
    return out


def run_stream(vision, query, streams, seconds, read=True, driving=lambda: False, rcvbuf=None):
    a, b = socket.socketpair()
    if rcvbuf:
        b.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, rcvbuf)
    h = Handler(a)
    stop = threading.Event()
    got = bytearray()

    def reader():
        b.settimeout(0.2)
        while not stop.is_set() or True:
            try:
                d = b.recv(65536)
            except socket.timeout:
                if stop.is_set():
                    return
                continue
            except OSError:
                return
            if not d:
                return
            got.extend(d)
    t = None
    if read:
        t = threading.Thread(target=reader)
        t.daemon = True
        t.start()
    s = threading.Thread(target=camera_stream.serve, args=(h, vision, query, stop), kwargs={"streams": streams, "driving": driving})
    s.daemon = True
    s.start()
    return a, b, s, stop, got, t, h


def finish(a, b, s, stop, t):
    stop.set()
    try:
        b.close()
    except OSError:
        pass
    s.join(3)
    if t:
        t.join(1)
    try:
        a.close()
    except OSError:
        pass
    return not s.is_alive()


# 1. encoded once per new picture, shared by all who look
v, st = Vision(), camera_stream.Streams()
pics = [st.latest(v, "main") for _ in range(5)]
check("main: five looks at one picture encode it once", v.encodes == 1, v.encodes)
check("main: all looks get the same bytes", len(set(p.jpeg for p in pics)) == 1)
v.seq = 2
st.latest(v, "main")
check("main: a new picture is encoded once more", v.encodes == 2, v.encodes)
for _ in range(5):
    st.latest(v, "second")
check("back camera: five looks encode it once", v.second.encodes == 1, v.second.encodes)
v.second.seq = 2
threads = [threading.Thread(target=st.latest, args=(v, "second")) for _ in range(8)]
[t.start() for t in threads]
[t.join() for t in threads]
check("back camera: eight threads at once encode a new picture once", v.second.encodes == 2, v.second.encodes)
check("front camera that isn't there gives nothing", st.latest(v, "third") is None)

# 2. placeholder, and the other camera gone
v.live = False
p = st.latest(v, "main")
check("main without a picture: the placeholder", p is not None and p.placeholder and b"placeholder" in p.jpeg)
st.latest(v, "main")
check("placeholder is made at most once a second", v.places == 1, v.places)
v.live = True
v.seq = 3
p = st.latest(v, "main")
check("main back: the live picture again", not p.placeholder and p.seq == 3)
v.second.live = False
check("back camera gone: nothing, so the stream ends", st.latest(v, "second") is None)

# 3. a stream sends each picture once, with its number and age
v, st = Vision(), camera_stream.Streams()
a, b, s, stop, got, t, hh = run_stream(v, "main=1", st, 1)
a_headers = hh.headers
time.sleep(0.5)
v.seq = 2
time.sleep(0.3)
v.seq = 3
time.sleep(0.3)
ended = finish(a, b, s, stop, t)
data = bytes(got)
check("stream ends when the page leaves", ended)
check("stream starts as MJPEG", ("Content-Type", "multipart/x-mixed-replace; boundary=frame") in a_headers, a_headers)
ps = [p for p in parts_in(data) if b"main" in p[1]]
seqs = [int(p[0][b"X-Frame-Seq"]) for p in ps]
check("each picture sent once, in order", seqs == [1, 2, 3], seqs)
check("parts say which camera", all(p[0].get(b"X-Camera") == b"main" for p in ps))
ages = [float(p[0][b"X-Frame-Age"]) for p in ps]
check("parts say how old the picture is", ages and all(0.0 <= x < 1.0 for x in ages), ages)
check("three pictures, three encodings, even with repeats", v.encodes == 3, v.encodes)

# 4. two pages share the encodings
v, st = Vision(), camera_stream.Streams()
r1 = run_stream(v, "second=1", st, 1)
r2 = run_stream(v, "second=1", st, 1)
time.sleep(0.3)
for n in (2, 3, 4):
    v.second.seq = n
    time.sleep(0.15)
finish(*r1[:3], r1[3], r1[5])
finish(*r2[:3], r2[3], r2[5])
check("two pages, four pictures of the back camera: four encodings", v.second.encodes == 4, v.second.encodes)
s1 = [int(p[0][b"X-Frame-Seq"]) for p in parts_in(bytes(r1[4]))]
s2 = [int(p[0][b"X-Frame-Seq"]) for p in parts_in(bytes(r2[4]))]
check("both pages got the pictures", s1[:1] == [1] and s2[:1] == [1] and 4 in s1 and 4 in s2, (s1, s2))

# 5. the other camera gone ends its stream
v, st = Vision(), camera_stream.Streams()
a, b, s, stop, got, t, _h = run_stream(v, "second=1", st, 1)
time.sleep(0.3)
v.second.live = False
s.join(2)
check("back camera gone: its stream ends by itself", not s.is_alive())
finish(a, b, s, stop, t)

# 6. a slow page: nothing piles up, and it gets the newest picture next
v, st = Vision(), camera_stream.Streams()
a, b, s, stop, got, t, _h = run_stream(v, "main=1", st, 1, read=False, rcvbuf=4096)
time.sleep(0.2)
for n in range(2, 80):
    v.seq = n
    time.sleep(0.03)
time.sleep(0.3)
queued = camera_stream.unsent(a)
b.settimeout(2)
data = b""
b.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 1 << 20)
end = time.monotonic() + 1.5
while time.monotonic() < end:
    try:
        d = b.recv(1 << 16)
    except socket.timeout:
        break
    if not d:
        break
    data += d
    if len(data) > 400000:
        break
ps = parts_in(data)
seqs = [int(p[0][b"X-Frame-Seq"]) for p in ps]
check("slow page: the TX1 holds little for it", queued < 200000, queued)
check("slow page: it gets the newest picture after catching up", seqs and seqs[-1] >= 70, seqs[-5:])
check("slow page: it skipped pictures instead of falling behind", len(seqs) < 60, len(seqs))
finish(a, b, s, stop, t)
print("slow page: %d parts, last seq %s, %d bytes were waiting" % (len(seqs), seqs[-1] if seqs else None, queued))

# 7. while a person drives, a side tile is slower; the one he steers by is not
v, st = Vision(), camera_stream.Streams()
r = run_stream(v, "second=1&side=1", st, 1, driving=lambda: True)
stop_at = time.monotonic() + 1.2
n = 1
while time.monotonic() < stop_at:
    n += 1
    v.second.seq = n
    time.sleep(0.04)
finish(*r[:3], r[3], r[5])
side = len(parts_in(bytes(r[4])))
v2 = Vision()
r = run_stream(v2, "main=1", st, 1, driving=lambda: True)
stop_at = time.monotonic() + 1.2
n = 1
while time.monotonic() < stop_at:
    n += 1
    v2.seq = n
    time.sleep(0.04)
finish(*r[:3], r[3], r[5])
main = len(parts_in(bytes(r[4])))
check("driving: a side tile gets about 4 a second", 3 <= side <= 7, side)
check("driving: the camera he steers by keeps every picture", main >= 20, main)

pace = camera_stream.Pace()
t0 = time.monotonic()
for _ in range(4):
    pace.wait("page", driving=lambda: True)
took = time.monotonic() - t0
check("driving: the pair beside each other is paced", took >= 0.55, took)
t0 = time.monotonic()
for _ in range(4):
    pace.wait("page", driving=lambda: False)
check("not driving: no pacing", time.monotonic() - t0 < 0.1)

check("query: which camera", (camera_stream.which_camera("second=1"), camera_stream.which_camera("third=1"), camera_stream.which_camera("main=1"), camera_stream.which_camera("")) == ("second", "third", "main", "main"))

print("%d failed" % len(fails))
sys.exit(1 if fails else 0)
