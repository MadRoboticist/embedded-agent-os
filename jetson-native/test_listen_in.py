#!/usr/bin/env python3
"""Listening in through his microphone: the sound arrives whole and in order, costs nothing when nobody listens, and leaves his hearing alone.

Python 3.6 compatible. No microphone, no Vosk."""
import http.client
import io
import json
import os
import socket
import sys
import tempfile
import threading
import time

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np

import listen_in
import robolink_door
import speech

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


def back(mu):
    """mu-law to samples, as the page does it."""
    v = ~np.frombuffer(mu, np.uint8) & 255
    x = (((v & 15).astype(np.int32) << 3) + 132 << (v >> 4 & 7)) - 132
    return np.where(v & 128, -x, x)


every = np.arange(-32768, 32768).astype("<i2")
got = back(listen_in._table()[every.view(np.uint16)].tobytes())
off = np.abs(got - every.astype(np.int32))
check("each sample comes back within what mu-law can do", (off <= np.maximum(8, np.abs(every.astype(np.int32)) * 0.05)).all(), off.max())

ears = listen_in.EARS
bits = [(np.sin(np.arange(1600) * 0.1 + n) * 1000 * (n + 1)).astype("<i2").tobytes() for n in range(12)]
check("nobody listens: nothing is hooked in", not speech.TAPS)


def feed(some, wait=0.0):
    for b in some:
        time.sleep(wait)
        for tap in speech.TAPS[:]:
            tap(b, time.monotonic())


none, n = ears.get(-1, 0.05)
check("the first question begins to listen", none == b"" and len(speech.TAPS) == 1)
t = threading.Thread(target=feed, args=(bits[:4], 0.05))
t.start()
began = time.monotonic()
one, n1 = ears.get(n, 5.0)
t.join()
check("the answer comes as soon as four bits are there", len(one) == 6400 and n1 == n + 4 and time.monotonic() - began < 2, len(one))
feed(bits[4:12])
two, n2 = ears.get(n1, 1.0)
heard, was = back(one + two), np.frombuffer(b"".join(bits), "<i2").astype(np.int32)
check("nothing is missing or twice", len(heard) == len(was) and np.abs(heard - was).max() < 600, len(heard))
check("a second one gets the same", ears.get(n1, 1.0)[0] == two)
none, n3 = ears.get(999999, 0.05)
check("after a restart of his the page begins anew", none == b"" and n3 == n2)
feed(bits * 6)
check("a page that was away gets the newest 5 s", len(ears.get(n2, 1.0)[0]) == 80000)
ears._asked -= listen_in.GONE_S + 1
feed(bits[:1])
check("10 s after the last question it lets go", not speech.TAPS and not ears._bits)

# his hearing
seen = []


def broken(data, at):
    raise ValueError("x")


speech.TAPS.append(broken)
tape = speech.Tape(io.BytesIO(b"".join(bits)), lambda d, at: seen.append(d))
kept = [tape.next(2.0)[0] for _ in bits]
end = time.time() + 2
while len(seen) < len(bits) and time.time() < end:
    time.sleep(0.01)
check("his hearing gets every bit, even if a listener fails", kept == bits and seen == bits)
del speech.TAPS[:]

# The recognizer for "stop" is slow on a busy TX1: the sound must not wait for it
came, slow = [], []
r, w = os.pipe()
speech.TAPS.append(lambda d, at: came.append(time.monotonic()))
tape = speech.Tape(os.fdopen(r, "rb"), lambda d, at: (time.sleep(0.15), slow.append(d)))
late = []
for b in bits:
    os.write(w, b)
    t0 = time.monotonic()
    tape.next(2.0)
    late.append(time.monotonic() - t0)
check("a slow recognizer for stop words holds up neither his hearing nor who listens in", max(late) < 0.1 and len(came) == len(bits) and len(slow) < 6, late)
os.close(w)
end = time.time() + 5
while len(slow) < len(bits) and time.time() < end:
    time.sleep(0.05)
check("and it still gets all that it can keep up with", len(slow) == len(bits), len(slow))
del speech.TAPS[:]


class Lis(object):
    on, state, looked, mic, note = False, "", True, None, ""


speech.LISTENER = Lis
check("says that his microphone is off", "is off" in listen_in.why())
Lis.on = True
check("says that there is none", "no microphone" in listen_in.why())
Lis.mic, Lis.state = "P10S", "loading"
check("says that it is loading", "loading" in listen_in.why())

# The page and the way through Robolink
import agent_server

server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler) if hasattr(agent_server, "ThreadingHTTPServer") else None
if server is None:
    import socketserver
    import http.server

    class Server(socketserver.ThreadingMixIn, http.server.HTTPServer):
        daemon_threads = True
    server = Server(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
gate = robolink_door.Gate(server.server_address[1])
door = gate.start()


def ask(port, path, cookie=""):
    con = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    con.request("GET", path, headers={"Cookie": cookie})
    r = con.getresponse()
    out = r.status, r.getheader("Content-Type"), r.getheader("X-Next"), r.read()
    con.close()
    return out


Lis.on = False
got = ask(server.server_address[1], "/api/ears?after=")
check("no sound: the page is told why", got[0] == 200 and "is off" in json.loads(got[3].decode("utf-8"))["error"], got)
check("without a visit nobody listens through the door", ask(door, "/api/ears?after=")[0] == 401)
visit = "twisty_visit=" + gate.enter(gate.ticket())
threading.Thread(target=feed, args=(bits, 0.05), daemon=True).start()
got = ask(door, "/api/ears?after=", visit)
check("whoever is signed in hears him through the door", got[0] == 200 and "octet-stream" in got[1] and got[2].isdigit() and len(got[3]) >= 6400, got[:3])
gate.stop()

# The line of its own at home
def line(origin):
    c = socket.create_connection(server.server_address, 5)
    c.sendall(("GET /api/ears/line HTTP/1.1\r\nHost: robot:8888\r\nOrigin: %s\r\nConnection: Upgrade\r\nUpgrade: websocket\r\nSec-WebSocket-Version: 13\r\n"
               "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n" % origin).encode("ascii"))
    f = c.makefile("rb")
    first = f.readline()
    while f.readline() not in (b"\r\n", b""):
        pass
    return c, f, first


def piece(f):
    head = bytearray(f.read(2))
    size = head[1] if head[1] < 126 else int.from_bytes(f.read(2), "big")
    return head[0] & 15, f.read(size)


check("another web page gets no line", b"403" in line("http://elsewhere")[2])
Lis.on, Lis.state = True, "listening"
c, f, first = line("http://robot:8888")
check("his own page gets one", b"101" in first, first)
threading.Thread(target=feed, args=(bits, 0.05), daemon=True).start()
began, got = time.monotonic(), []
while sum(len(g) for g in got) < 1600 * 10 and time.monotonic() - began < 5:
    kind, data = piece(f)
    if kind == 2:
        got.append(data)
check("the sound comes at once, bit by bit", len(got) >= 8 and time.monotonic() - began < 2, [len(g) for g in got])
time.sleep(0.5)
Lis.on = False
kind = 2
while kind == 2:
    kind, data = piece(f)
check("the line says why there is no sound", "is off" in json.loads(data.decode("utf-8"))["error"])
c.close()
f.close()

print("%d passed, %d failed" % (good, bad))
os._exit(1 if bad else 0)
