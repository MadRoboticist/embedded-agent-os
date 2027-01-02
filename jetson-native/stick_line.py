#!/usr/bin/env python3
"""
The direct line for the controls that a person holds on his page: a WebSocket at /api/robot/stick.

A browser keeps about six connections to one address. The video holds one of them all the time, and his map, pictures and states come over the
others. A command of the stick that was a request of its own had to wait until one was free, and after half a second without one he stops. This
line is beside those six, stays open, and carries nothing else, in the order in which it was sent.

The page sends {"do": "move" | "arms" | "halt" | "estop", ...the same as the requests of that name}. Every message gets the answer of that request, so the
page knows at once when he can't move, or when the line is dead. When the line breaks while something is held, he stops at once.

Python 3.6 compatible, no other packages needed. Test: test_stick_line.py
"""
import base64
import hashlib
import json
import motion_priority
import socket
import struct
from urllib.parse import urlparse

MAGIC = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11"
SILENT_S = 30.0             # the page says something every 5 s
LARGEST = 4096
DOES = ("move", "arms", "halt", "estop")


def wanted(handler):
    return "websocket" in (handler.headers.get("Upgrade") or "").lower()


def _own_page(headers):
    """Other web pages may open such a line too, a browser doesn't stop them. It tells who asks."""
    origin = headers.get("Origin")
    return bool(origin) and urlparse(origin).netloc.lower() == (headers.get("Host") or "").lower()


def read(f):
    """The next message as (kind, bytes): 1 text, 8 the end, 9 ping, 10 pong. None when the line is gone or talks nonsense."""
    head = f.read(2)
    if len(head) < 2:
        return None
    kind, size = head[0] & 15, head[1] & 127
    if not head[0] & 128 or not head[1] & 128 or size == 127:       # in pieces, not masked, or huge: his page sends none of that
        return None
    if size == 126:
        more = f.read(2)
        if len(more) < 2:
            return None
        size = struct.unpack(">H", more)[0]
    if size > LARGEST:
        return None
    mask, data = f.read(4), f.read(size)
    if len(mask) < 4 or len(data) < size:
        return None
    return kind, bytes(b ^ mask[i % 4] for i, b in enumerate(data))


def frame(data, kind=1):
    return bytes(bytearray([128 | kind])) + (bytes(bytearray([len(data)])) if len(data) < 126 else b"\x7e" + struct.pack(">H", len(data))) + data


def opened(handler):
    """Opens the line if his own page asks for it. Also for the sound of his microphone, see listen_in.py."""
    handler.close_connection = True
    key = handler.headers.get("Sec-WebSocket-Key")
    if not key or not _own_page(handler.headers):
        handler._json({"ok": False, "error": "This line is for his own page."}, 403)
        return False
    accept = base64.b64encode(hashlib.sha1((key + MAGIC).encode("ascii", "replace")).digest()).decode("ascii")
    handler.wfile.write(("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: %s\r\n\r\n" % accept).encode("ascii"))
    handler.connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return True


def serve(handler, do):
    """Keeps the line until it ends. do(what, message) carries out one command and returns its answer."""
    sock, held = handler.connection, set()
    try:
        if not opened(handler):
            return
        sock.settimeout(SILENT_S)
        while True:
            got = read(handler.rfile)
            if got is None or got[0] == 8:
                break
            if got[0] == 9:
                handler.wfile.write(frame(got[1][:125], 10))
            if got[0] != 1:
                continue
            motion_priority.note_use()       # the driving controls are open: training stands back
            try:
                import robot_service
                robot_service.note_stick_line()
            except Exception:
                pass
            handler.wfile.write(frame(json.dumps(_one(got[1], do, held)).encode("utf-8")))
    except (OSError, ValueError):       # OSError: also a line that is silent for too long
        pass
    finally:
        if held:
            do("halt", {})


def _one(data, do, held):
    try:
        said = json.loads(data.decode("utf-8"))
    except ValueError:
        said = None
    if not isinstance(said, dict):
        return {"ok": False, "error": "Not a command."}
    what = said.pop("do", None)
    if what is None:
        return {"ok": True}             # only to say that the page is there
    if what not in DOES:
        return {"ok": False, "error": "This line doesn't know that."}
    res = do(what, said)
    if what in ("halt", "estop"):
        held.clear()
    elif res.get("ok"):
        for part in ("forward", "turn") if what == "move" else ("left", "right"):
            if said.get(part):
                held.add(part)
            elif part in said:
                held.discard(part)
    return res
