#!/usr/bin/env python3
"""
The sound of YouTube videos, as an extra that is off until somebody switches it on, on the Music tab.

YouTube's rules don't allow this (see music_find.py). It is there because the owner of the robot asked for it knowing that, for listening at home.
So nothing is written to the SSD: the song that plays is in memory, and gone when the next one begins. There is no sign-in and no way around a
refusal. If YouTube says no, he says so.

yt-dlp does the work. It needs a newer Python than the TX1 has, so it is the build that brings its own, in a folder of its own beside the voices:
nothing of the system is touched. YouTube changes often, and then only a newer yt-dlp helps, so install() always gets the newest one and checks it
against the checksums of that release. QuickJS runs the little programs that YouTube's pages want run.
Both were tried on Ubuntu 18.04 for ARM: yt-dlp needs glibc 2.17, 18.04 has 2.27, QuickJS brings all it needs.

Python 3.6 compatible. Test: test_youtube.py
"""
import json
import os
import platform
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.request
import zipfile

import voice
import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "models", "youtube")
RELEASE = "https://github.com/yt-dlp/yt-dlp/releases/latest/download/"
_QJS = "https://github.com/quickjs-ng/quickjs/releases/download/v0.19.0/"
PROGRAM = {     # the program in the release, QuickJS and its checksum
    "aarch64": ("yt-dlp_linux_aarch64", _QJS + "qjs-linux-aarch64", "c2169b136a273bd2663285eced4f6a192ed2d1786bc29e3e24b723dbd4ddbf12"),
    "x86_64": ("yt-dlp_linux", _QJS + "qjs-linux-x86_64", "a3ccc5e977de30b9441a9100fa07479f2e307330d9df6cd62dec0ea7e14393cb"),
}
LONGEST_S = 3600        # of a song: about 60 MB of memory
MOST_BYTES = 90 << 20
SEARCH_S = 60           # the TX1 takes a while to start it
FIRST_S = 90            # until the first of the sound is there
MOST = 10
_ID = re.compile(r"^[\w-]{11}$")
_LINK = re.compile(r"^(?:https?://)?(?:(?:www|m|music)\.)?(?:youtube\.com/(?:watch\?(?:\S*&)?v=|shorts/|live/|embed/)|youtu\.be/)([\w-]{11})(?![\w-])")


class Problem(Exception):
    """Said to the user as it is."""


def link_id(text):
    """The video that a link leads to, or ""."""
    m = _LINK.match(str(text or "").strip())
    return m.group(1) if m else ""


def _file(name):
    return os.path.join(DIR, name)


def ready():
    return os.path.isfile(_file("app/run")) and os.path.isfile(_file("qjs"))


def version():
    try:
        with open(_file("app/version"), encoding="utf-8") as f:
            return f.read().strip()
    except (OSError, IOError):
        return ""


def _command(app=None):
    app = app or _file("app")
    with open(os.path.join(app, "run"), encoding="utf-8") as f:
        name = f.read().strip()
    return [os.path.join(app, name), "--ignore-config", "--no-js-runtimes", "--js-runtimes", "quickjs:" + _file("qjs"), "--cache-dir", _file("cache"),
            "--ffmpeg-location", os.path.join(weight_index.INDEX_ROOT, "models", "ffmpeg"), "--no-playlist", "--no-progress", "--no-warnings", "--socket-timeout", "15", "--retries", "3"]


def _start(cmd):
    # Driving and seeing come first.
    return subprocess.Popen(["nice", "-n", "10"] + cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def _why(err):
    """What yt-dlp complains about, in words for people."""
    lines = [l for l in err.decode("utf-8", "replace").splitlines() if l.strip()]
    text = next((l for l in reversed(lines) if l.startswith("ERROR:")), lines[-1] if lines else "it gave no reason")
    text = re.sub(r"^ERROR:\s*(?:\[[^\]]*\]\s*)?(?:[\w-]{11}:\s*)?", "", text)
    if re.search(r"not a bot", text, re.I):
        return "YouTube takes him for a bot now and refuses. It may work again later"
    if re.search(r"sign in|log ?in|cookies", text, re.I):
        return "YouTube wants somebody to sign in for that, so he can't play it"
    if re.search(r"resolve|timed out|unreachable|connection|tunnel|proxy", text, re.I):
        return "YouTube doesn't answer. Is he on the internet?"
    return "YouTube refused: %s. If that happens with every song, update YouTube on the Music tab" % re.split(r"(?<=\w)[.;] ", text)[0][:120].rstrip(". ")


def install(told=lambda text: None):
    """Get the newest yt-dlp, or do nothing if that is what he has. Returns its version. The old one stays if the new one doesn't run."""
    machine = platform.machine()
    if machine not in PROGRAM:
        raise Problem("There is no YouTube program for this kind of computer (%s)." % machine)
    name, qjs, qjs_sha = PROGRAM[machine]
    if not os.path.isdir(DIR):
        os.makedirs(DIR)
    tmp = tempfile.mkdtemp(prefix=".new-", dir=DIR)
    try:
        told("Looking for the newest one")
        try:
            with urllib.request.urlopen(RELEASE + "SHA2-256SUMS", timeout=30) as r:
                sums = dict(reversed(l.split()) for l in r.read(65536).decode("ascii", "replace").splitlines() if len(l.split()) == 2)
        except (OSError, IOError, ValueError) as e:
            raise Problem("The download failed. Is he on the internet? (%s)" % str(e)[:80])
        sha = sums.get(name + ".zip")
        if not sha:
            raise Problem("The newest yt-dlp has no program for the TX1.")
        try:
            with open(_file("app/sha"), encoding="ascii") as f:
                same = f.read().strip() == sha
        except (OSError, IOError):
            same = False
        if same and ready():
            return version()
        if shutil.disk_usage(DIR).free < 500 << 20:
            raise Problem("The SSD is nearly full.")
        try:
            if not os.path.isfile(_file("qjs")):
                voice.fetch(qjs, qjs_sha, os.path.join(tmp, "qjs"), lambda n: None)
                os.chmod(os.path.join(tmp, "qjs"), 0o755)
                os.rename(os.path.join(tmp, "qjs"), _file("qjs"))
            voice.fetch(RELEASE + name + ".zip", sha, os.path.join(tmp, "zip"), lambda n: told("%d of 40 MB" % (n >> 20)))
        except voice.Problem as e:
            raise Problem(str(e))
        told("Unpacking")
        app = os.path.join(tmp, "app")
        with zipfile.ZipFile(os.path.join(tmp, "zip")) as z:
            z.extractall(app)
        os.chmod(os.path.join(app, name), 0o755)
        for what, text in (("run", name), ("sha", sha)):
            with open(os.path.join(app, what), "w", encoding="ascii") as f:
                f.write(text)
        told("Trying it")
        got = subprocess.run(_command(app) + ["--version"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=120)
        is_ = got.stdout.decode("ascii", "replace").strip()
        if got.returncode or not re.match(r"^\d{4}\.\d", is_):
            raise Problem("The newest yt-dlp doesn't run on this computer (%s)." % (got.stderr.decode("utf-8", "replace").strip().splitlines() or ["no reason given"])[-1][:120])
        with open(os.path.join(app, "version"), "w", encoding="ascii") as f:
            f.write(is_)
        if os.path.isdir(_file("app")):
            os.rename(_file("app"), os.path.join(tmp, "old"))
        os.rename(app, _file("app"))
        return is_
    except (OSError, IOError, zipfile.BadZipFile, subprocess.SubprocessError) as e:
        raise Problem("It could not be installed (%s)." % str(e)[:120])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def search(q):
    """[{"src": "youtube", "yt": id, "name", "seconds", "more"}] for words, or for a link to one video."""
    if not ready():
        raise Problem("YouTube is not installed. Switch it on on the Music tab.")
    vid = link_id(q)
    p = _start(_command() + ["--flat-playlist", "--dump-single-json", "--", "https://www.youtube.com/watch?v=" + vid if vid else "ytsearch%d:%s" % (MOST, q)])
    try:
        out, err = p.communicate(timeout=SEARCH_S)
    except subprocess.TimeoutExpired:
        p.kill()
        p.communicate()
        raise Problem("YouTube takes too long to answer.")
    try:
        got = json.loads(out.decode("utf-8", "replace"))
        found = got["entries"] if "entries" in got else [got]
    except (ValueError, KeyError, TypeError):
        raise Problem(_why(err) + ".")
    out = []
    for v in found:
        seconds = v.get("duration") if v else None
        if not v or not _ID.match(str(v.get("id"))) or not seconds or v.get("live_status") in ("is_live", "is_upcoming"):
            continue                    # a channel, a playlist, or something without an end
        if seconds <= LONGEST_S:
            out.append({"src": "youtube", "yt": v["id"], "name": " ".join(str(v.get("title") or "").split())[:120], "seconds": int(seconds), "more": " ".join(str(v.get("channel") or v.get("uploader") or "").split())[:60]})
    if vid and not out:
        raise Problem("He can't play that one: it is live, or longer than an hour.")
    return out


class _Song(object):
    """The sound of one video, as it comes in. In memory, so that he can go on at once after he spoke."""

    def __init__(self, vid):
        self.id, self.data, self.over, self.why = vid, bytearray(), False, ""
        self.changed = threading.Condition()
        self.proc = _start(_command() + ["-q", "-f", "bestaudio[abr<=160]/bestaudio/worst[acodec!=none]", "-o", "-", "--", "https://www.youtube.com/watch?v=" + vid])
        self._err = b""
        self._listen = threading.Thread(target=self._errors, name="youtube-err")
        for t in (self._listen, threading.Thread(target=self._read, name="youtube")):
            t.daemon = True
            t.start()

    def _errors(self):
        while True:
            part = self.proc.stderr.read(4096)
            if not part:
                return
            self._err = (self._err + part)[-8000:]

    def _read(self):
        why = ""
        while True:
            part = self.proc.stdout.read1(1 << 16)
            if not part:
                break
            with self.changed:
                self.data += part
                self.changed.notify_all()
            if len(self.data) > MOST_BYTES:
                why = "It is too long"
                self.proc.kill()
                break
        code = self.proc.wait()
        self._listen.join(2)
        with self.changed:
            self.over, self.why = True, why or (_why(self._err) if code or not self.data else "")
            self.changed.notify_all()

    def close(self):
        try:
            self.proc.kill()
        except OSError:
            pass


class _Reader(object):
    """What ffmpeg gets: from the beginning, waiting where it isn't there yet."""

    def __init__(self, song):
        self._song, self._at, self._closed = song, 0, False

    def read(self, n):
        s = self._song
        with s.changed:
            while len(s.data) <= self._at and not s.over and not self._closed:
                s.changed.wait(1)
            part = b"" if self._closed else bytes(s.data[self._at:self._at + n])
        self._at += len(part)
        return part

    def close(self):
        self._closed = True


_now = [None]
_lock = threading.Lock()


def drop():
    """The song that is in memory isn't needed any more."""
    with _lock:
        song, _now[0] = _now[0], None
    if song is not None:
        song.close()


def open_sound(vid, wanted=lambda: True):
    """A stream of the sound, once it begins. None if it is not wanted() any more: what has come by then is kept for the next time. Raises Problem."""
    if not _ID.match(str(vid)):
        raise Problem("That is no video.")
    if not ready():
        raise Problem("YouTube is not installed. Switch it on on the Music tab.")
    with _lock:
        song, old = _now[0], None
        if song is None or song.id != vid or song.why:
            old = song
            song = _now[0] = _Song(vid)
    if old is not None:
        old.close()
    end = time.monotonic() + FIRST_S
    while not song.data and not song.over:
        if not wanted():
            return None
        if time.monotonic() > end:
            drop()
            raise Problem("YouTube takes too long to answer")
        with song.changed:
            song.changed.wait(0.2)
    if not song.data:
        drop()
        raise Problem(song.why)
    return _Reader(song)
