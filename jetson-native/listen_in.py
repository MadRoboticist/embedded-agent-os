#!/usr/bin/env python3
"""
Somebody listens through his microphone, live, on the page: the button Listen on the picture, on a phone or a PC.

It passes on what the microphone of his hearing picks up anyway (speech.TAPS), so no second one is opened, and his hearing goes on as before. So there is
only sound while Listen is on under Settings, Voice. Nothing is saved: the last KEEP_S are in memory, and only while a page asks.

At home the page opens a line of its own for it (a WebSocket, /api/ears/line, see line()) and gets each bit at once. A browser keeps only about six
connections to one address: the pictures of his cameras hold some of them all the time, and the sound had to wait behind the page's other requests.
What can't be sent in time is left out, so that it stays live: no old sound piles up on the way.

Through Robolink there is no such line. There, and if the line fails, the page asks GET /api/ears?after=N again and again, and gets what came since bit N as soon as it is worth sending: 16 kHz, one byte for each sample
(mu-law, as on the telephone), 16 kB a second. Short answers instead of one endless one, because the way through Robolink may hold back an endless one, and
a page that lost its connection simply asks again. X-Next is the N to ask with next. If there is no sound, the answer is JSON and says why.

Test: test_listen_in.py. Python 3.6 compatible.
"""
import collections
import json
import socket
import threading
import time

import numpy as np

import speech
import stick_line

KEEP_S = 5.0                    # of sound, for a page whose connection falters
BITS = 4                        # of 0.1 s in one answer, if the page is up to date
WAIT_S = 2.0
GONE_S = 10.0                   # nobody asked for so long: nobody listens
BEHIND = 5                      # bits that may wait for a slow connection. Then only the newest is sent
ON_WAY = 8192                   # bytes that the system may hold for it, about a second with what it adds. Else it keeps many seconds of old sound


def _table():
    """What each of the 65536 values of a sample is in mu-law (G.711). Looking it up costs next to nothing."""
    x = np.arange(65536, dtype=np.uint16).view(np.int16).astype(np.int32)
    size = np.minimum(np.abs(x), 32635) + 132
    step = np.floor(np.log2(size)).astype(np.int32) - 7
    return (~(((x < 0) << 7) | (step << 4) | ((size >> (step + 3)) & 15)) & 255).astype(np.uint8)


class Ears(object):
    def __init__(self):
        self._new = threading.Condition()
        self._bits = collections.deque(maxlen=int(KEEP_S * 10))
        self._count = 0                 # of bits so far
        self._asked, self._on = 0.0, False
        self._mu = None

    def sound(self, data, at):
        """In the thread of the microphone."""
        with self._new:
            if at - self._asked > GONE_S:
                self._stop()
                return
            self._bits.append(self._mu[np.frombuffer(data, np.uint16)].tobytes())
            self._count += 1
            self._new.notify_all()

    def _stop(self):
        self._on = False
        self._bits.clear()
        if self.sound in speech.TAPS:
            speech.TAPS.remove(self.sound)

    def get(self, after=-1, wait_s=WAIT_S, least=BITS):
        """(sound since that bit, the next N), sound is b"" if none came. A page that is new here begins with what comes now."""
        with self._new:
            self._asked = time.monotonic()
            if self._mu is None:
                self._mu = _table()
            if not self._on:
                self._on = True
                speech.TAPS.append(self.sound)
            if not 0 <= after <= self._count:       # new, or he was restarted since
                after = self._count
            end = self._asked + wait_s
            while self._count - after < least and time.monotonic() < end:
                self._new.wait(max(0.0, end - time.monotonic()))
            n = min(self._count - after, len(self._bits))
            return b"".join(list(self._bits)[len(self._bits) - n:]), self._count


def why():
    """Why there is no sound, for people."""
    lis = speech.LISTENER
    if lis is None or not lis.on:
        return "His microphone is off. Turn on Listen under Settings, Voice."
    if lis.state == "loading" or not lis.looked:
        return "His hearing is still loading. The sound comes by itself."
    if not lis.mic:
        return "He has no microphone. Is it plugged in?"
    return lis.note or "No sound comes from his microphone."


EARS = Ears()


def line(handler):
    """Sends the sound to one page as it comes, until the page is gone. A text says why there is none."""
    handler.close_connection = True
    sock = handler.connection
    try:
        if not stick_line.opened(handler):
            return
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, ON_WAY)
        sock.settimeout(GONE_S)
        new = -1
        while True:
            sound, now = EARS.get(new, 1.0, 1)
            if len(sound) > BEHIND * speech.CHUNK // 2:
                sound = sound[-speech.CHUNK // 2:]
            new = now
            handler.wfile.write(stick_line.frame(sound, 2) if sound else stick_line.frame(json.dumps({"error": why()}).encode("utf-8")))
    except (OSError, ValueError):       # the page is gone, or nothing got through for GONE_S
        pass
