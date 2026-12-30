#!/usr/bin/env python3
"""A terminal on his page, for when nothing else helps.

It is what an SSH login is: `su` asks for the password of the TX1 itself, and nobody gets further without it. The password goes straight into that
program and is neither kept nor logged here. Only from the network at home: whatever comes through Robolink is turned away (agent_server.py, robolink.py).
Plain text only (TERM=dumb): nano, top and the like need SSH.
Python 3.6 compatible. Test: test_terminal.py
"""
import codecs
import fcntl
import os
import pwd
import secrets
import select
import signal
import struct
import subprocess
import termios
import threading
import time

KEEP = 200000                   # characters that are kept
IDLE_S = 1800                   # nobody looks any more: it ends
WAIT_S = 15.0                   # a page that asks waits so long for something new
TRIES, WITHIN_S = 5, 600        # wrong passwords, and in which time
IN_S = 10.0                     # whoever is still there so long after the password is logged in: su throws others out after two seconds
MOST_IN = 8000


def command():
    """(what to start, "") or (None, why not)."""
    if os.geteuid() == 0:
        return None, "He runs as root here, so no password would be asked. That is too open for a terminal on a page."
    return ["setsid", "-c", "su", "-l", pwd.getpwuid(os.geteuid()).pw_name], ""


class Shell(object):
    def __init__(self, cmd, cols):
        self.id, self.text, self.begin, self.tried = secrets.token_urlsafe(24), "", 0, None        # when the password came
        self.used, self.over, self._more = time.monotonic(), False, threading.Condition()
        self._closing = threading.Lock()
        self.fd, end = os.openpty()
        try:
            fcntl.ioctl(end, termios.TIOCSWINSZ, struct.pack("HHHH", 40, max(30, min(200, cols)), 0, 0))
            env = {"TERM": "dumb", "PATH": "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin", "LANG": os.environ["LANG"] if "UTF" in os.environ.get("LANG", "").upper() else "C.UTF-8"}      # none of his keys
            self.run = subprocess.Popen(cmd, stdin=end, stdout=end, stderr=end, env=env, close_fds=True, cwd="/")
        except Exception:
            os.close(self.fd)
            raise
        finally:
            os.close(end)
        t = threading.Thread(target=self._read, name="terminal")
        t.daemon = True
        t.start()

    def _read(self):
        # A letter may arrive in two halves
        words = codecs.getincrementaldecoder("utf-8")("replace")
        while not self.over:
            try:
                ready = select.select([self.fd], [], [], 0.3)[0]
                got = os.read(self.fd, 65536) if ready else None
            except (OSError, ValueError):
                break
            if got is None:
                if self.run.poll() is not None or time.monotonic() - self.used > IDLE_S:
                    break
                continue
            if not got:
                break
            with self._more:
                self.text += words.decode(got)
                if len(self.text) > KEEP:
                    cut = len(self.text) - KEEP
                    self.text, self.begin = self.text[cut:], self.begin + cut
                self._more.notify_all()
        self.close()
        with self._closing:                     # only here, so that nobody ever writes into another file that got the same number
            fd, self.fd = self.fd, -1
            os.close(fd)

    def hidden(self):
        """Whether what is typed now isn't shown, so a password."""
        try:
            how = termios.tcgetattr(self.fd)[3]             # bash shows what is typed itself: it takes single keys then, not lines
            return not how & termios.ECHO and bool(how & termios.ICANON)
        except (termios.error, OSError, ValueError):
            return False

    def read(self, since, wait=0.0):
        self.used = time.monotonic()
        with self._more:
            if since >= self.begin + len(self.text) and not self.over:
                self._more.wait(wait)
            since = min(max(since, self.begin), self.begin + len(self.text))
            return {"ok": True, "id": self.id, "text": self.text[since - self.begin:], "at": self.begin + len(self.text), "over": self.over, "hidden": not self.over and self.hidden()}

    def write(self, what):
        self.used = time.monotonic()
        if self.over:
            return "This terminal has ended. Open it again."
        data = what.encode("utf-8")
        while data:
            with self._closing:
                if self.fd < 0:
                    return "This terminal has ended. Open it again."
                if not select.select([], [self.fd], [], 2.0)[1]:
                    return "It doesn't take any input just now."
                data = data[os.write(self.fd, data[:1000]):]
        return ""

    def close(self):
        with self._closing:
            if self.over:
                return
            self.over = True
            for sig in (signal.SIGHUP, signal.SIGKILL):
                try:
                    os.killpg(self.run.pid, sig)            # setsid made it the first of its own group
                except (OSError, ProcessLookupError):
                    pass                                    # su runs as root: that one ends as its terminal goes away
                try:
                    self.run.wait(0.5)
                    break
                except subprocess.TimeoutExpired:
                    pass
        with self._more:
            self._more.notify_all()


class Terminal(object):
    def __init__(self, cmd=command, clock=time.monotonic):
        self._cmd, self._clock, self._lock, self.shell, self._wrong = cmd, clock, threading.Lock(), None, []

    def _judge(self):
        """Every password counts as a wrong one from when it is typed until it has proven right. So opening it again quickly doesn't help."""
        s = self.shell
        if s is not None and s.tried in self._wrong and not s.over and s.run.poll() is None and self._clock() - s.tried > IN_S:
            self._wrong.remove(s.tried)
        self._wrong = [t for t in self._wrong if self._clock() - t < WITHIN_S]

    def act(self, data):
        do = data.get("do")
        if do == "open":
            with self._lock:
                self._judge()
                if len(self._wrong) >= TRIES:
                    return {"ok": False, "error": "Too many wrong passwords. It opens again in %d minutes." % max(1, round((WITHIN_S - (self._clock() - self._wrong[0])) / 60.0))}
                if self.shell is not None and not self.shell.over:
                    self.shell.close()                      # there is one at a time. An old page only sees that it ended
                cmd, why = self._cmd()
                if cmd is None:
                    return {"ok": False, "error": why}
                try:
                    self.shell = Shell(cmd, data.get("cols") if isinstance(data.get("cols"), int) else 80)
                except (OSError, subprocess.SubprocessError) as e:
                    return {"ok": False, "error": "It could not be opened: %s" % str(e)[:120]}
                return self.shell.read(0)
        s = self.shell
        if s is None or not isinstance(data.get("id"), str) or not secrets.compare_digest(data["id"].encode("utf-8"), s.id.encode("ascii")):
            return {"ok": False, "gone": True, "error": "This terminal has ended. Open it again."}
        if do == "read":
            with self._lock:
                self._judge()
            return s.read(data["since"] if isinstance(data.get("since"), int) else 0, WAIT_S)
        if do == "write":
            what = data.get("text")
            if not isinstance(what, str) or len(what) > MOST_IN:
                return {"ok": False, "error": "That is too long."}
            with self._lock:
                if s.tried is None and what:
                    s.tried = self._clock()
                    self._wrong.append(s.tried)
            try:
                why = s.write(what)
            except (OSError, ValueError):
                why = "This terminal has ended. Open it again."
            return {"ok": False, "error": why} if why else {"ok": True}
        if do == "close":
            s.close()
            return {"ok": True}
        return {"ok": False, "error": "What?"}

    def stop(self):
        if self.shell is not None:
            self.shell.close()


TERMINAL = Terminal()
