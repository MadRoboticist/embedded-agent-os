"""
Chat messages that are being answered right now, so that a person can take one back.

Canceling closes the connection to llama-server, which then stops generating, and ends the turn with
Canceled: no reply, no plan, nothing saved. What already happened (a movement that runs) is not
undone; that is what "stop" is for.

Python 3.6 compatible.
"""
import http.client
import re
import socket
import threading
import time
import urllib.parse

_LOCK = threading.Lock()
_LOCAL = threading.local()
_TURNS = []

_CANCEL = re.compile(r"^(?:please )?(?:cancel(?: (?:that|it|this))?|never ?mind(?: that)?|forget (?:it|that|about it))(?: please)?$")
_INSTEAD = re.compile(r"^(?:(?:cancel(?: that)?|never ?mind|forget (?:it|that)|no|wait|sorry|actually)[,.]? )*"
                      r"(?:(?:i|what i) (?:meant|mean|said)(?: to say)?(?: is| was)?|i actually meant|actually)[,:]? (?P<rest>.+)$")


class Canceled(BaseException):
    """Not an Exception: the many "except Exception" fallbacks on the way must not swallow it."""


class Turn(object):
    def __init__(self, tid, text, heard, conversation_id):
        self.id, self.text, self.heard, self.conversation_id = tid, text, heard, conversation_id
        self.at = time.monotonic()
        self.canceled = self.done = False
        self._sock = None

    def check(self):
        if self.canceled:
            raise Canceled()

    def commit(self):
        """The answer is ready. From here on it cannot be canceled."""
        with _LOCK:
            self.check()
            self.done = True

    def cancel(self):
        with _LOCK:
            if self.done or self.canceled:
                return False
            self.canceled, sock = True, self._sock
        if sock is not None:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except (OSError, ValueError):
                pass
        return True

    def _use(self, sock):
        with _LOCK:
            if sock is not None:
                self.check()
            self._sock = sock

    def post(self, url, body, headers, timeout):
        """(status, body) of a POST to a plain http URL. Ends with Canceled as soon as it is canceled."""
        u = urllib.parse.urlsplit(url)
        conn = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=timeout)
        try:
            conn.connect()
            self._use(conn.sock)
            conn.request("POST", u.path + ("?" + u.query if u.query else ""), body=body, headers=headers)
            resp = conn.getresponse()
            out = resp.status, resp.read()
            self.check()
            return out
        except (OSError, http.client.HTTPException):
            self.check()
            raise
        finally:
            self._use(None)
            conn.close()


def begin(text, heard=None, conversation_id=None, tid=None):
    turn = Turn(str(tid or "t%.6f" % time.time())[:40], str(text or "")[:500], str(heard)[:500] if heard else None, conversation_id)
    with _LOCK:
        _TURNS.append(turn)
    _LOCAL.turn = turn
    return turn


def end(turn):
    _LOCAL.turn = None
    with _LOCK:
        if turn in _TURNS:
            _TURNS.remove(turn)


def current():
    """The turn this thread is answering, or None."""
    return getattr(_LOCAL, "turn", None)


def waiting():
    now = time.monotonic()
    with _LOCK:
        return [{"id": t.id, "text": t.text, "heard": t.heard, "spoken": bool(t.heard), "conversation_id": t.conversation_id,
                 "seconds": int(now - t.at)} for t in _TURNS if not (t.canceled or t.done)]


def cancel(tid=None):
    """Cancel one turn, or all. Returns how many."""
    with _LOCK:
        turns = [t for t in _TURNS if tid is None or t.id == tid]
    return sum(1 for t in turns if t.cancel())


def correction(text):
    """"never mind" -> "", "no, I meant turn left" -> "turn left", anything else -> None."""
    t = " ".join(str(text or "").lower().split()).rstrip(".! ")
    t = re.sub(r"^(?:hey )?twisty,? ", "", t)
    if _CANCEL.match(t):
        return ""
    m = _INSTEAD.match(t)
    return m.group("rest") if m else None
