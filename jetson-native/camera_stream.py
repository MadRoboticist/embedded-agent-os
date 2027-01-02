"""The camera pictures for his page, made once for each new picture and shared by everyone who looks.

Before, every /video_feed loop woke every 80 ms and sent a picture, whether or not the camera had a new one, and for the
other cameras (back, front) it made the JPEG again each time, for each page that looked. Two pages with three tiles each
meant about six encodings 12 times a second, many of them of a picture that had already been sent.

Now each camera has one latest-value topic (sensor_topics.LatestTopic). The first request that finds a new picture encodes
it, once, under that camera's lock; every other request gets the same bytes. A stream sends a picture only when its number
changes, and never keeps a line of old pictures for a slow page: before each send it waits until what it sent before has
left the TX1 (or gives up on a page that takes nothing for a while), then takes the newest picture there is.

Python 3.6 compatible. Test: test_camera_stream.py
"""
import fcntl
import select
import socket
import struct
import threading
import time

from sensor_topics import LatestTopic

CAMERAS = ("main", "second", "third")
PLACEHOLDER_AGAIN_S = 1.0        # a placeholder is sent again this often, so that a page sees the camera come back
KEEPALIVE_S = 2.0               # nothing new for so long: the same picture again, which shows a page that left
SIDE_GAP_S = 0.25               # while a person drives: a tile he is not steering by gets at most 4 pictures a second
SIDE_PAIR_GAP_S = 0.2           # the same for the two pictures beside each other
STUCK_S = 10.0                  # a page that took nothing for so long is given up
SEND_BUF = 16384                # asked for; Linux doubles it. About one picture, so little can wait in line
POLL_S = 0.02
SIOCOUTQ = 0x5411               # Linux: bytes written but not yet acknowledged by the other side


class Picture(object):
    """jpeg, the camera's picture number, when it was taken (time.monotonic()), and whether it is the placeholder."""
    __slots__ = ("jpeg", "seq", "at", "placeholder")

    def __init__(self, jpeg, seq, at, placeholder=False):
        self.jpeg, self.seq, self.at, self.placeholder = jpeg, int(seq), float(at), bool(placeholder)


class _Camera(object):
    def __init__(self, name):
        self.topic = LatestTopic("camera/" + name)
        self.lock = threading.Lock()
        self.key = None
        self.missing_since = None


class Streams(object):
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self._cams = dict((n, _Camera(n)) for n in CAMERAS)
        self._place = (None, 0.0, None)          # (vision, made at, jpeg)
        self._place_lock = threading.Lock()
        self.encodes = dict((n, 0) for n in CAMERAS)

    def _cam(self, name):
        return self._cams.get(name or "main") or self._cams["main"]

    def latest(self, vision, name=None):
        """The newest picture of a camera ("main", "second", "third"), encoded. None: another camera that gives nothing.
        The main camera gives its placeholder instead."""
        name = name or "main"
        cam = self._cam(name)
        now = self.clock()
        if vision is None:
            return None
        if name == "main":
            got = vision.fresh_frame()
            if got is None:
                return self._placeholder(vision, cam, now)
            key = ("frame", got[0], vision.faces[0], id(vision))
            make = vision.get_latest_jpeg
        else:
            other = getattr(vision, name, None)
            got = other.frame() if other is not None else None
            if not got:
                return None                 # as before: the stream ends and the page goes back to the main camera
            key = ("frame", got[0], other.faces[0] if other.faces[1] else 0.0, id(other))
            make = lambda: other.jpeg(640, 70, names=True)
        snap = cam.topic.latest()
        if snap is not None and cam.key == key:
            return snap.value
        with cam.lock:
            snap = cam.topic.latest()
            if snap is not None and cam.key == key:
                return snap.value
            jpg = make()
            if not jpg:
                return snap.value if snap is not None else (self._placeholder(vision, cam, now) if name == "main" else None)
            self.encodes[name] = self.encodes.get(name, 0) + 1
            at = getattr(got, "at", None)
            pic = Picture(bytes(jpg), got[0], now if at is None else at)
            cam.key = key
            cam.missing_since = None
            cam.topic.publish(pic, at=now)
            return pic

    def _placeholder(self, vision, cam, now):
        with self._place_lock:
            had, made, jpg = self._place
            if had is not vision or jpg is None or now - made >= PLACEHOLDER_AGAIN_S:
                jpg = vision.placeholder_jpeg()
                self._place = (vision, now, jpg)
        if not jpg:
            return None
        with cam.lock:
            snap = cam.topic.latest()
            if cam.key == ("placeholder",) and snap is not None and snap.value.jpeg == jpg:
                return snap.value
            pic = Picture(bytes(jpg), -1, now, placeholder=True)
            cam.key = ("placeholder",)
            cam.topic.publish(pic, at=now)
            return pic

    def forget(self):
        for cam in self._cams.values():
            with cam.lock:
                cam.key, cam.missing_since = None, None
                cam.topic.clear()


STREAMS = Streams()


def driven_by_person():
    """Whether a person drives him now, from the page, the joystick or the Xbox."""
    try:
        import robot_service
        service = robot_service.SERVICE
        return bool(service is not None and service.driven_by_person())
    except Exception:
        return False


def prepare(sock):
    """A small send buffer and no Nagle delay: a slow page can't collect a line of old pictures."""
    try:
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    except (OSError, AttributeError):
        pass
    try:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, SEND_BUF)
    except (OSError, AttributeError):
        pass


def unsent(sock):
    """Bytes written to this socket that the other side has not acknowledged yet, or 0 if that can't be told."""
    try:
        return struct.unpack("I", fcntl.ioctl(sock.fileno(), SIOCOUTQ, struct.pack("I", 0)))[0]
    except Exception:
        return 0


def wait_sent(sock, stop=None, limit=STUCK_S):
    """Waits until everything written before has reached the other side. False: it took nothing for a while, or stopped."""
    end = time.monotonic() + limit
    while unsent(sock) > 0:
        if stop is not None and stop.is_set():
            return False
        left = end - time.monotonic()
        if left <= 0:
            return False
        try:
            # Linux says a socket can be written as soon as its buffer has room, not only when it is empty: look again shortly.
            _, _, bad = select.select([], [sock], [sock], min(0.05, left))
        except (OSError, ValueError):
            return False
        if bad:
            return False
        if unsent(sock) > 0:
            time.sleep(min(0.005, max(0.0, end - time.monotonic())))
    return True


def part(pic, now, camera):
    """One part of the MJPEG stream. The extra headers tell the page which picture it is and how old."""
    age = max(0.0, now - pic.at)
    head = ("--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n"
            "X-Frame-Seq: %d\r\nX-Frame-Age: %.3f\r\nX-Camera: %s\r\n\r\n") % (len(pic.jpeg), pic.seq, age, camera)
    return head.encode("ascii") + pic.jpeg + b"\r\n"


def which_camera(query):
    return "second" if "second" in query else "third" if "third" in query else "main"


def wants_side(query):
    """The page says this stream is a tile beside the one it steers by."""
    return "side=1" in query


def serve(handler, vision, query="", stop=None, driving=driven_by_person, streams=None, clock=time.monotonic):
    """The /video_feed stream of one page, until the page leaves or the camera it shows is gone."""
    streams = STREAMS if streams is None else streams
    name = which_camera(query)
    side = wants_side(query)
    sock = handler.connection
    prepare(sock)
    handler.send_response(200)
    handler.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
    handler.send_header("Cache-Control", "no-store")
    handler.send_header("Connection", "close")
    handler.end_headers()
    last_seq, last_sent, last_pic = None, 0.0, None
    try:
        while stop is None or not stop.is_set():
            pic = streams.latest(vision, name)
            if pic is None:
                if name != "main":
                    return                  # the page goes back to the main one
                time.sleep(0.1)
                continue
            now = clock()
            changed = pic.seq != last_seq or (pic.placeholder and now - last_sent >= PLACEHOLDER_AGAIN_S)
            if not changed:
                if now - last_sent >= KEEPALIVE_S and last_pic is not None:
                    if not wait_sent(sock, stop):
                        return
                    handler.wfile.write(part(last_pic, clock(), name))
                    handler.wfile.flush()
                    last_sent = clock()
                time.sleep(POLL_S)
                continue
            if side and last_seq is not None and now - last_sent < SIDE_GAP_S and driving():
                time.sleep(POLL_S)
                continue
            # Nothing old may be waiting in line: let the picture before reach the page, then take the newest one.
            if not wait_sent(sock, stop):
                return
            fresh = streams.latest(vision, name)
            if fresh is not None:
                pic = fresh
            handler.wfile.write(part(pic, clock(), name))
            handler.wfile.flush()
            last_seq, last_pic, last_sent = pic.seq, pic, clock()
    except (OSError, ValueError):           # the page left: broken pipe, reset, or a closed socket
        return


class Pace(object):
    """For answers that come one request at a time, like the two pictures beside each other: while a person drives, no more
    than one each gap for each page."""

    def __init__(self):
        self.lock = threading.Lock()
        self.last = {}

    def wait(self, who, driving=driven_by_person, clock=time.monotonic, gap=SIDE_PAIR_GAP_S):
        if not driving():
            return 0.0
        with self.lock:
            now = clock()
            before = self.last.get(who)
            due = now if before is None else max(now, before + gap)
            self.last[who] = due
            if len(self.last) > 32:
                self.last = dict((k, v) for k, v in self.last.items() if v > now - 5.0)
                self.last[who] = due
        if due > now:
            time.sleep(due - now)
        return due - now


PAIRS = Pace()
