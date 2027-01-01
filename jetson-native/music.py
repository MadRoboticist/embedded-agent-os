#!/usr/bin/env python3
"""
Music through his speaker: songs on the SSD, radio links and what music_find.py finds on the internet, a queue, playlists, and one song that is his intro.

The speaker can only be opened by one program at a time. So the music lets go of it while he speaks, and goes on from there.
While it plays, everything the microphone hears counts as the music itself, except a stop and his name (speech.py). When his
name is heard the music pauses until he has answered.

ffmpeg turns every kind of file into plain sound. Downloaded once, with the first song, and checked against its checksum. It only
ever gets files and pipes: what comes from a link is fetched here.

Python 3.6 compatible. Test: test_music.py
"""
import collections
import http.client
import json
import os
import platform
import queue
import random
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.parse
import urllib.request
import zipfile

import numpy as np

import chat_turns
import music_find
import rest
import voice
import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "music")
FFMPEG = os.path.join(weight_index.INDEX_ROOT, "models", "ffmpeg")
_PYPI = "https://files.pythonhosted.org/packages/"
PROGRAM = {
    "aarch64": (_PYPI + "33/e7/1925bfbc563c39c1d2e82501d8372734a5c725e53ac3b31b4c2d081e895b/imageio_ffmpeg-0.6.0-py3-none-manylinux2014_aarch64.whl",
                "1d47bebd83d2c5fc770720d211855f208af8a596c82d17730aa51e815cdee6dc"),
    "x86_64": (_PYPI + "a0/2d/43c8522a2038e9d0e7dbdf3a61195ecc31ca576fb1527a528c877e87d973/imageio_ffmpeg-0.6.0-py3-none-manylinux2014_x86_64.whl",
               "c7e46fcec401dd990405049d2e2f475e2b397779df2519b544b8aab515195282"),
}
MOST_MB = 300           # of one file
FREE_MB = 2000          # that stay free on the SSD
QUIET_S = 5.0           # so long after his name the music waits for the rest of the sentence
DRIVING = 0.35          # of the volume, while he drives by himself: he has to hear a stop
PIECE_S = 0.1
TRY_S = 7               # for each station or song that is tried when he is asked for something
TRY_ALL_S = 35
TRY_BYTES = 24000       # enough to tell that it is music
TAIL_S = 0.7            # the last of it is still in the room
_CLOSED = re.compile(r"(?:^|\.)(?:youtube\.com|youtu\.be|spotify\.com|music\.apple\.com|deezer\.com|tidal\.com|pandora\.com|soundcloud\.com|music\.amazon\.[a-z.]+)$")


class Problem(Exception):
    """Said to the user as it is."""


def _clean(name):
    return " ".join(re.sub(r"[\x00-\x1f<>]", " ", str(name or "")).split())[:120]


def title(filename):
    """What a song is called, by its file: "03 - Some_Song.mp3" is "Some Song"."""
    name = re.sub(r"\.[A-Za-z0-9]{2,4}$", "", os.path.basename(str(filename).replace("\\", "/"))).replace("_", " ")
    return _clean(re.sub(r"^\d{1,3}(?:\s*[-.)]\s*|\s+(?=\D))", "", name.strip()) or name) or "A song without a name"


def check_link(url):
    """Raises Problem if it can't be one that he can play."""
    p = urllib.parse.urlsplit(str(url).strip())
    if p.scheme not in ("http", "https") or not p.hostname:
        raise Problem("That is not a link. It begins with http:// or https://")
    if _CLOSED.search(p.hostname.lower()):
        raise Problem("That service doesn't let other programs play its music. Look for the song under Find music, or use a link that leads straight to the sound, like an MP3 file.")
    return p.geturl()


class _Follow(urllib.request.HTTPRedirectHandler):
    """Remembers where a link led to last."""
    at = ""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        self.at = newurl
        return urllib.request.HTTPRedirectHandler.redirect_request(self, req, fp, code, msg, headers, newurl)


def open_link(url, depth=0, timeout=15):
    """The open stream behind a link. Radio stations often give a small list (.pls, .m3u) that names the real one."""
    req = urllib.request.Request(check_link(url), headers={"User-Agent": "Mozilla/5.0 (music player)"})
    follow = _Follow()
    try:
        r = urllib.request.build_opener(follow).open(req, timeout=timeout)
    except (OSError, IOError, ValueError, http.client.HTTPException) as e:
        at = follow.at or url
        print("[music] %s: %s" % (at, e))
        if "WRONG_VERSION_NUMBER" in str(e) and at.lower().startswith("https:") and depth <= 2:
            return open_link("http:" + at[6:], depth + 1, timeout)      # it answers, but without encryption, whatever its link says
        raise Problem("It doesn't play: " + music_find.plain(e))
    kind = (r.headers.get("Content-Type") or "").lower()
    if "html" in kind:
        r.close()
        raise Problem("That is a web page, not the sound itself.")
    if re.search(r"mpegurl|scpls|\bm3u", kind) or re.search(r"\.(?:m3u8?|pls)(?:$|\?)", r.geturl().lower()):
        text = r.read(65536).decode("utf-8", "replace")
        r.close()
        if "#EXT-X-" in text:
            raise Problem("This kind of stream (HLS) he can't play. Many stations have an MP3 link too.")
        m = re.search(r"^(?:File\d+=)?(https?://\S+)", text, re.M | re.I)
        if not m or depth > 2:
            raise Problem("There is no station behind that link.")
        return open_link(m.group(1), depth + 1, timeout)
    return r


class Music(object):
    def __init__(self, his=lambda: voice.VOICE, moving=lambda: False, player=voice.play, ffmpeg=None):
        """his() is his voice, which knows the speaker. moving(): whether he drives by himself."""
        self._his, self._moving, self._player = his, moving, player
        self._ffmpeg = ffmpeg
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._quit = False
        self.songs, self.lists = collections.OrderedDict(), []
        self.queue, self.now, self.playing = [], None, False
        self.intro, self.volume = "", 60
        self.at, self.note, self.getting = 0.0, "", ""
        self._stops = 0                         # goes up when somebody wants quiet
        self._turn = 0                          # goes up when something else shall play
        self._hold = 0                          # he speaks, and needs the speaker
        self._quiet_to = -99.0                  # somebody said his name
        self._out = self._dec = None            # aplay and ffmpeg
        self._sounds = False                    # whether it can be heard now
        self._heard = collections.deque(maxlen=60)      # [(from, to)] when it could be heard
        self._since = 0.0
        self._free = threading.Event()          # the speaker is let go
        self._waited_at = -99.0                 # when he last waited for it, because something else had it
        self._free.set()
        self._load()
        self._thread = threading.Thread(target=self._run, name="music")
        self._thread.daemon = True
        self._thread.start()

    # ------------------------------------------------------------- what he has

    def _load(self):
        try:
            with open(os.path.join(DIR, "music.json"), encoding="utf-8") as f:
                got = json.load(f)
            for s in got["songs"]:
                if s.get("url") or os.path.isfile(self._path(s)):
                    self.songs[s["id"]] = s
            self.lists = [dict(id=str(l["id"]), name=_clean(l["name"]), songs=[i for i in l["songs"] if i in self.songs]) for l in got["lists"]]
            self.queue = [i for i in got.get("queue", []) if i in self.songs]
            self.intro = got.get("intro") if got.get("intro") in self.songs else ""
            self.volume = max(1, min(100, int(got.get("volume", 60))))
        except (OSError, IOError):
            pass
        except (ValueError, KeyError, TypeError, AttributeError) as e:
            print("[music] the list can't be read: %s" % e)
            try:                                # kept, not written over
                os.rename(os.path.join(DIR, "music.json"), os.path.join(DIR, "music.json.%d.bad" % time.time()))
            except OSError:
                pass

    def _save(self):
        # What was only played from the internet, and is nowhere in use any more, is forgotten.
        used = set(self.queue) | {self.now, self.intro} | set(i for l in self.lists for i in l["songs"])
        for i in [i for i, s in self.songs.items() if s.get("temp") and i not in used]:
            del self.songs[i]
        try:
            if not os.path.isdir(DIR):
                os.makedirs(DIR)
            path = os.path.join(DIR, "music.json")
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump({"songs": list(self.songs.values()), "lists": self.lists, "queue": ([self.now] if self.now else []) + self.queue,
                           "intro": self.intro, "volume": self.volume}, f)
            os.replace(path + ".tmp", path)
        except (OSError, IOError) as e:
            raise Problem("Could not save it: %s" % e)

    @staticmethod
    def _path(song):
        return os.path.join(DIR, "%s%s" % (song["id"], song.get("ext") or ""))

    def _program(self):
        if self._ffmpeg:
            return self._ffmpeg
        if not os.path.isfile(FFMPEG):
            machine = platform.machine()
            if machine not in PROGRAM:
                raise Problem("There is no music player for this kind of computer (%s)." % machine)
            parent = os.path.dirname(FFMPEG)
            if not os.path.isdir(parent):
                os.makedirs(parent)
            tmp = tempfile.mkdtemp(prefix=".ffmpeg-", dir=parent)
            try:
                got = os.path.join(tmp, "a")

                def told(n):
                    self.getting = "Getting the player, once: %d of 25 MB" % (n >> 20)
                try:
                    voice.fetch(PROGRAM[machine][0], PROGRAM[machine][1], got, told)
                except voice.Problem as e:
                    raise Problem(str(e))
                with zipfile.ZipFile(got) as z:
                    name = next(n for n in z.namelist() if "/binaries/ffmpeg" in n)
                    with z.open(name) as src, open(os.path.join(tmp, "f"), "wb") as dst:
                        shutil.copyfileobj(src, dst)
                os.chmod(os.path.join(tmp, "f"), 0o755)
                os.rename(os.path.join(tmp, "f"), FFMPEG)
            finally:
                self.getting = ""
                shutil.rmtree(tmp, ignore_errors=True)
        return FFMPEG

    def _look_at(self, path):
        """(seconds, title from the file or "") of a file. Raises Problem if there is no sound in it."""
        p = subprocess.Popen([self._program(), "-hide_banner", "-nostdin", "-protocol_whitelist", "file", "-i", path], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        try:
            text = p.communicate(timeout=30)[1].decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            p.kill()
            p.communicate()
            text = ""
        if not re.search(r"Stream #.*Audio:", text):
            raise Problem("There is no music in that file.")
        m = re.search(r"Duration: (\d+):(\d+):([\d.]+)", text)
        tags = dict((k.lower(), _clean(v)) for k, v in reversed(re.findall(r"^ +(title|artist) *: (.+)$", text, re.M | re.I)))
        name = tags.get("title", "")
        if name and tags.get("artist"):
            name = tags["artist"] + " - " + name
        return int(int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))) if m else 0, name

    def add_file(self, name, stream, size):
        """A song from the page. stream: where its size bytes come from."""
        if not 0 < size <= MOST_MB << 20:
            raise Problem("A song can have up to %d MB." % MOST_MB)
        if not os.path.isdir(DIR):
            os.makedirs(DIR)
        if shutil.disk_usage(DIR).free < size + (FREE_MB << 20):
            raise Problem("The SSD is nearly full.")
        song = {"id": self._new_id(), "ext": (re.findall(r"\.[A-Za-z0-9]{2,4}$", str(name)) or [""])[0].lower()}
        path = self._path(song)
        try:
            with open(path + ".part", "wb") as f:
                left = size
                while left:
                    part = stream.read(min(left, 1 << 16))
                    if not part:
                        raise Problem("The connection broke off before the song was there.")
                    f.write(part)
                    left -= len(part)
            song["seconds"], tag = self._look_at(path + ".part")
            song["name"], song["mb"] = tag or title(name), round(size / 1048576.0, 1)
            with self._lock:
                twin = next((s for s in self.songs.values() if s["name"] == song["name"] and s.get("seconds") == song["seconds"] and s.get("mb") == song["mb"]), None)
                if twin:
                    return twin
                os.rename(path + ".part", path)
                self.songs[song["id"]] = song
                self._save()
            return song
        finally:
            if os.path.exists(path + ".part"):
                os.remove(path + ".part")

    @staticmethod
    def _new_id():
        return "%x%04x" % (int(time.time() * 1000), random.randrange(1 << 16))

    # ------------------------------------------------------------- from the page

    def state(self):
        with self._lock:
            now = self.songs.get(self.now)
            speaker = getattr(self._his(), "speaker", None)
            return {"songs": sorted(self.songs.values(), key=lambda s: s["name"].lower()), "lists": self.lists, "queue": list(self.queue), "now": now, "at": int(self.at),
                    "playing": self.playing, "waits": self.playing and self._must_wait(), "intro": self.intro, "volume": self.volume,
                    "note": self.note, "getting": self.getting, "speaker": speaker[1] if speaker else None}

    def act(self, data):
        """{"do": ...} from the page. Returns the new state, with "error" if it did not work."""
        why = ""
        try:
            if data.get("do") == "found":
                self.add_found(data.get("item"), data.get("how"))
                self._wake.set()
                return dict(self.state(), ok=True, error="")
            with self._lock:
                self._act(str(data.get("do") or ""), data)
                self._save()
        except Problem as e:
            why = str(e)
        self._wake.set()
        return dict(self.state(), ok=not why, error=why)

    def _song(self, data):
        if data.get("id") not in self.songs:
            raise Problem("That song isn't there any more.")
        return data["id"]

    def _list(self, data):
        got = next((l for l in self.lists if l["id"] == data.get("list")), None)
        if got is None:
            raise Problem("That playlist isn't there any more.")
        return got

    def _act(self, do, data):
        if do == "play":
            self._start(self._song(data))
        elif do == "resume":
            if self.now is None and not self.queue:
                raise Problem("Nothing is in the queue.")
            self._can_play()
            self.playing, self.note, self._quiet_to = True, "", -99.0
        elif do == "pause":
            self._stops += 1
            self.playing = False
        elif do == "next":
            self._next()
        elif do == "again":
            self._turn += 1
            self.at = 0.0
        elif do == "queue":
            self.queue.append(self._song(data))
        elif do == "unqueue":
            n = data.get("place")
            if type(n) is not int or not 0 <= n < len(self.queue) or self.queue[n] != data.get("id"):
                raise Problem("The queue has changed since then.")
            del self.queue[n]
        elif do == "clear":
            self.queue = []
        elif do == "shuffle":
            random.shuffle(self.queue)
        elif do == "volume":
            if type(data.get("to")) is not int or not 1 <= data["to"] <= 100:
                raise Problem("The volume goes from 1 to 100.")
            self.volume = data["to"]
        elif do == "intro":
            self.intro = "" if data.get("id") == "" else self._song(data)
        elif do == "rename":
            what, name = self._list(data) if data.get("list") else self.songs[self._song(data)], _clean(data.get("name"))
            if not name:
                raise Problem("It needs a name.")
            what["name"] = name
        elif do == "delete":
            song = self.songs.pop(self._song(data))
            for l in self.lists:
                l["songs"] = [i for i in l["songs"] if i != song["id"]]
            self.queue = [i for i in self.queue if i != song["id"]]
            self.intro = "" if self.intro == song["id"] else self.intro
            if self.now == song["id"]:
                self._next()
            if not song.get("url") and os.path.isfile(self._path(song)):
                os.remove(self._path(song))
        elif do == "link":
            url = check_link(data.get("url"))
            song = {"id": self._new_id(), "url": url, "name": _clean(data.get("name")) or urllib.parse.urlsplit(url).hostname, "seconds": 0}
            self.songs[song["id"]] = song
        elif do == "newlist":
            name = _clean(data.get("name"))
            if not name:
                raise Problem("The playlist needs a name.")
            self.lists.append({"id": self._new_id(), "name": name, "songs": [self._song(data)] if data.get("id") else []})
        elif do == "tolist":
            got, song = self._list(data), self._song(data)
            if song not in got["songs"]:
                got["songs"].append(song)
        elif do == "fromlist":
            got = self._list(data)
            got["songs"] = [i for i in got["songs"] if i != data.get("id")]
        elif do == "dellist":
            self.lists.remove(self._list(data))
        elif do in ("playlist", "queuelist"):
            got = list(self._list(data)["songs"])
            if not got:
                raise Problem("There is no song in this playlist yet.")
            if do == "queuelist":
                self.queue += got
            else:
                self.queue = got[1:]
                self._start(got[0])
        else:
            raise Problem("He doesn't know \"%s\"." % do[:30])

    def add_found(self, item, how):
        """Something that music_find.search() found. how: "play", "queue", or "keep" (among his songs, a whole recording as a playlist). Returns what it is called."""
        if not isinstance(item, dict) or how not in ("play", "queue", "keep") or item.get("src") not in music_find.SOURCES:
            raise Problem("He doesn't know that.")
        if how == "play":
            self._can_play()
        try:
            songs = music_find.album(item["album"]) if item.get("album") else [item]        # not within the lock: it can take seconds
        except music_find.Problem as e:
            raise Problem(str(e))
        with self._lock:
            ids = []
            for s in songs:
                url = check_link(s.get("url"))
                old = next((x for x in self.songs.values() if x.get("url") == url), None)
                if old is None:
                    old = {"id": self._new_id(), "url": url, "name": _clean(s.get("name")) or urllib.parse.urlsplit(url).hostname, "seconds": music_find.seconds(s.get("seconds")), "src": item["src"], "temp": True}
                    self.songs[old["id"]] = old
                if how == "keep" and not item.get("album"):
                    old.pop("temp", None)
                if old["id"] not in ids:
                    ids.append(old["id"])
            name = _clean(item.get("name")) or self.songs[ids[0]]["name"]
            if how == "play":
                if item.get("album"):
                    self.queue = ids[1:]
                self._start(ids[0])
            elif how == "queue":
                self.queue += ids
            elif item.get("album"):
                self.lists.append({"id": self._new_id(), "name": name, "songs": ids})
            self._save()
            return name

    def _can_play(self):
        if os.environ.get("AGENT_SIM_FROM"):
            raise Problem("In Sim he has no speaker.")
        if getattr(self._his(), "speaker", None) is None:
            raise Problem("There is no speaker. Plug a USB speaker in.")
        if rest.asleep():
            raise Problem("He sleeps. Wake him first.")

    def _start(self, song):
        self._can_play()
        self.now, self.at, self.playing, self.note, self._quiet_to = song, 0.0, True, "", -99.0
        self._turn += 1

    def _next(self):
        self.now, self.at = self.queue.pop(0) if self.queue else None, 0.0
        self.playing = self.playing and self.now is not None
        self._turn += 1

    def play_intro(self):
        """The answer to "play your intro song"."""
        try:
            with self._lock:
                if not self.intro:
                    return "I have no intro song yet. Choose one on the Music tab."
                self._start(self.intro)
                self._quiet_to = time.monotonic() + 1.5         # he announces it first
        except Problem as e:
            return str(e)
        self._wake.set()
        return "Here it comes."

    def command(self, cmd):
        """What robot_language.parse() made of a sentence about music. Returns his answer."""
        try:
            return self._command(cmd)
        except Problem as e:
            return str(e)
        finally:
            self._wake.set()

    def _command(self, cmd):
        what = cmd.get("what")
        if what == "intro":
            return self.play_intro()
        if what == "find":
            return self._ask_for(cmd["q"], cmd.get("in"))
        with self._lock:
            now = self.songs.get(self.now)
            if what == "tell":
                return "This is %s." % now["name"] if now and self.playing else "Nothing is playing."
            if what == "pause":
                self._stops += 1
                if not self.playing:
                    return "The music is off."
                self.playing = False
                return "I paused the music."
            if what == "next":
                if not now and not self.queue:
                    return "Nothing is in the queue."
                self._can_play()
                self._next()
                self.playing, self._quiet_to = self.now is not None, time.monotonic() + 1.5
                self._save()
                return "Next is %s." % self.songs[self.now]["name"] if self.now else "That was the last one."
            if what == "volume":
                self.volume = max(5, min(100, cmd["to"] if "to" in cmd else self.volume + cmd["by"]))
                self._save()
                return "The music is at %d percent." % self.volume
            if what == "list":
                got = self._named(self.lists, cmd["q"])
                if got is None:
                    return "I have no playlist called %s." % cmd["q"]
                return self._play_all(got["songs"], "Playing the playlist %s." % got["name"])
            # any music
            self._can_play()
            if now or self.queue:
                self.playing, self.note, self._quiet_to = True, "", time.monotonic() + 1.5
                return "The music goes on."
            mine = [i for i, s in self.songs.items() if s.get("seconds") and not s.get("temp")]
            if not mine:
                return "I have no songs yet. Add some on the Music tab, or ask me for a kind of music, like play some jazz."
            random.shuffle(mine)
            return self._play_all(mine, "Playing your songs.")

    def _play_all(self, ids, answer):
        if not ids:
            return "There is no song in it yet."
        self._can_play()
        self.queue = list(ids[1:])
        self._start(ids[0])
        self._quiet_to = time.monotonic() + 1.5         # he answers first
        self._save()
        return answer

    @staticmethod
    def _named(things, q):
        """The one that is called so, or the shortest name that has all the words."""
        want = music_find.words(q)
        got = [t for t in things if want and set(want) - {"by", "the"} <= set(music_find.words(t["name"]))]
        return min(got, key=lambda t: (music_find.words(t["name"]) != want, len(t["name"]))) if got else None

    def _ask_for(self, q, where):
        """"play ...": his own playlists and songs first, then the free music on the internet."""
        self._can_play()
        with self._lock:
            if where is None:
                exact = next((l for l in self.lists if music_find.words(l["name"]) == music_find.words(q)), None)
                if exact:
                    return self._play_all(exact["songs"], "Playing the playlist %s." % exact["name"])
            own = self._named([s for s in self.songs.values() if where in (None, s.get("src")) or where == "radio" and s.get("url") and not s.get("seconds")], q)
            stops, end, tried = self._stops, time.monotonic() + TRY_ALL_S, []
        if own and (not own.get("url") or self._answers(own, tried)):
            with self._lock:
                if stops != self._stops:
                    return "OK, no music."
                if own["id"] in self.songs:
                    self._start(own["id"])
                    self._quiet_to = time.monotonic() + 1.5
                    self._save()
                    return "Playing %s." % own["name"]
        order = [where] if where in music_find.SOURCES else ["radio", "audius", "archive"] if where == "kind" else ["audius", "radio", "archive"]
        later, why = [], ""
        for src in order + [None]:              # at last, those that only have half of the words
            if src is None:
                found = later
            else:
                try:
                    whole, half, others = music_find.ranked(music_find.search(src, q), q)
                except music_find.Problem as e:
                    why = why or str(e)
                    continue
                found = whole
                if src == "radio" and where in ("kind", "radio"):
                    found = whole + half + others       # a kind of music need not be in the name of a station that plays it
                elif src == order[0]:
                    later += half
            for item in found[:4]:
                if chat_turns.current() is not None:
                    chat_turns.current().check()        # "never mind"
                if stops != self._stops:
                    return "OK, no music."
                if time.monotonic() > end:
                    break
                if item.get("url") in tried or not self._answers(item, tried):
                    continue
                with self._lock:
                    if stops != self._stops:
                        return "OK, no music."
                try:
                    name = self.add_found(item, "play")
                except Problem as e:
                    print("[music] %s: %s" % (item["name"], e))
                    continue
                self._quiet_to = time.monotonic() + 1.5
                return "Playing %s, from %s." % (name, music_find.SOURCES[item["src"]])
        if tried:
            return "I found %s for %s, but %s right now." % ("something" if len(tried) == 1 else "%d stations or songs" % len(tried), q, "it doesn't play" if len(tried) == 1 else "none of them plays")
        return why or "I found nothing called %s that I may play." % q

    def _answers(self, item, tried):
        """Whether music really comes from a link, before he says that he plays it. tried: the links so far."""
        tried.append(item.get("url") or item.get("album"))
        r = p = None
        try:
            url = item.get("url") or music_find.album(item["album"])[0]["url"]
            r, data, end, want = open_link(url, timeout=TRY_S), b"", time.monotonic() + TRY_S, TRY_BYTES
            while len(data) < want and time.monotonic() < end:
                part = r.read(4096)
                if not part:
                    break
                data += part
                if want == TRY_BYTES and data[:3] == b"ID3" and len(data) >= 10:       # an MP3 file can begin with a picture
                    want += min(4 << 20, data[6] << 21 | data[7] << 14 | data[8] << 7 | data[9])
            p = subprocess.Popen([self._program(), "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "pipe", "-i", "pipe:0", "-vn", "-f", "s16le", "-ac", "2", "-ar", "8000", "pipe:1"],
                                 stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
            if p.communicate(data, timeout=TRY_S)[0]:
                return True
            print("[music] %s: no music in it" % item["name"])
        except (Problem, music_find.Problem, OSError, IOError, ValueError, http.client.HTTPException, subprocess.TimeoutExpired) as e:
            print("[music] %s: %s" % (item["name"], e))
            if p is not None and p.poll() is None:
                p.kill()
                p.communicate()
        finally:
            if r is not None:
                r.close()
        return False

    # ------------------------------------------------------------- for his voice and his ears

    def stop(self):
        """Quiet now, at once. Returns whether there was music."""
        was, self.playing = self.playing, False
        self._stops += 1
        self._turn_off()
        self._wake.set()
        return was

    def name_heard(self):
        """Somebody talks to him: the music waits for the rest, and for his answer."""
        self._quiet_to = time.monotonic() + QUIET_S
        self._turn_off()

    def hold(self, on, wait_s=1.0):
        """He wants to speak, or is done. Returns when the speaker is free."""
        with self._lock:
            self._hold = max(0, self._hold + (1 if on else -1))
        if on:
            self._turn_off()
            self._free.wait(wait_s)
        self._wake.set()

    def heard_at(self, at, tail=True):
        """Whether the music could be heard at that time (time.monotonic())."""
        return self._sounds and at >= self._since or any(a <= at < b + (TAIL_S if tail else 0.0) for a, b in list(self._heard))

    def close(self):
        self._quit = True
        self.playing = False
        self._turn_off()
        self._wake.set()

    # ------------------------------------------------------------- playing

    def _turn_off(self):
        out = self._out
        if out is not None:
            try:
                out.kill()
            except OSError:
                pass

    def _must_wait(self):
        now = time.monotonic()
        if self._hold or now < self._quiet_to:
            return True
        if self._quiet_to > 0 and (chat_turns.waiting() or getattr(self._his(), "_todo", None) is not None and not self._his()._todo.empty()) and now < self._quiet_to + 60:
            return True                         # he still thinks about what was asked
        return False

    def _run(self):
        while not self._quit:
            if rest.asleep() and self.playing:
                self.playing = False
            if not self.playing or self._must_wait():
                self._wake.wait(0.2)
                self._wake.clear()
                continue
            with self._lock:
                if self.now is None:
                    if not self.queue:
                        self.playing = False
                        continue
                    self.now, self.at = self.queue.pop(0), 0.0
                turn, song = self._turn, self.songs.get(self.now)
            try:
                over = self._play(turn, song) if song else True
            except Problem as e:
                self.note, over = "%s: %s" % (song["name"], e), True
                print("[music] %s" % self.note)
            except Exception as e:
                self.note, over = "The music stopped: %s" % str(e)[:120], True
                print("[music] %s" % self.note)
            if over:
                with self._lock:
                    if turn == self._turn:
                        self._next()
                        try:
                            self._save()
                        except Problem as e:
                            self.note = str(e)

    def _decode(self, song, rate):
        """ffmpeg, and what has to be closed with it."""
        cmd = [self._program(), "-hide_banner", "-loglevel", "error", "-nostdin" if not song.get("url") else "-hide_banner"]
        if song.get("url"):
            cmd += ["-protocol_whitelist", "pipe", "-i", "pipe:0"]
            if song.get("seconds") and self.at:         # a song, not a station: it goes on where it was
                cmd += ["-ss", "%.1f" % self.at]
            src = open_link(song["url"])
        else:
            cmd += ["-protocol_whitelist", "file", "-ss", "%.1f" % self.at, "-i", self._path(song)]
            src = None
        cmd += ["-vn", "-f", "s16le", "-ac", "2", "-ar", str(rate), "pipe:1"]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE if src else subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if src is not None:
            def pump():
                try:
                    while proc.poll() is None:
                        part = src.read(8192)
                        if not part:
                            break
                        proc.stdin.write(part)
                except (OSError, IOError, ValueError):
                    pass                        # stopped, or the station is gone
                for f in (proc.stdin, src):
                    try:
                        f.close()
                    except (OSError, IOError, ValueError):
                        pass
            t = threading.Thread(target=pump, name="music-link")
            t.daemon = True
            t.start()
        return proc

    def _play(self, turn, song):
        """Until it is over (True), or until something else shall happen (False)."""
        his = self._his()
        speaker = getattr(his, "speaker", None)
        if speaker is None:
            self.playing = False
            raise Problem("There is no speaker any more")
        device = speaker[0]
        who = voice.holder(device)
        if who is not None and not self._get_speaker(turn, device, who):
            self.playing, self.note = False, voice.busy_words(who)
            return False
        if turn != self._turn or not self.playing or self._must_wait():
            return False
        rate = voice.mic_rate(device) or 48000          # some speakerphones have one clock for both
        dec, whole, why, begun = self._decode(song, rate), False, b"", self.at
        bits = queue.Queue(20)                          # the decoder goes ahead by 2 seconds

        def read():
            size = int(rate * PIECE_S) * 4
            while True:
                try:
                    part = dec.stdout.read(size)
                except (OSError, IOError, ValueError):
                    part = b""
                bits.put(part)
                if not part:
                    return
        reader = threading.Thread(target=read, name="music-read")
        reader.daemon = True
        reader.start()
        gain, got = None, 0
        with self._lock:
            out = None
            if not self._hold and turn == self._turn:   # else he began to speak while this was loading
                self._free.clear()
                try:
                    out = self._out = self._player(device, rate, 2)
                except OSError as e:
                    self._free.set()
                    self.playing, self.note = False, "The speaker can't be used: %s" % e
        if out is None:
            self._end(dec, bits)
            return False
        try:
            while turn == self._turn and self.playing and not self._must_wait():
                try:
                    part = bits.get(timeout=20)
                except queue.Empty:
                    raise Problem("nothing comes from it any more")
                if not part:
                    whole = True
                    break
                want = (self.volume / 100.0) ** 2 * (DRIVING if self._moving() else 1.0)
                gain = want if gain is None else gain
                x = np.frombuffer(part[:len(part) // 4 * 4], "<i2").astype(np.float32)
                x *= np.repeat(np.linspace(gain, want, len(x) // 2, dtype=np.float32), 2)       # no click when it changes
                gain = want
                try:
                    out.stdin.write(x.astype("<i2").tobytes())
                    out.stdin.flush()
                except (OSError, IOError, ValueError):
                    if turn == self._turn and self.playing and not self._must_wait():
                        why = out.stderr.read() or b"it stopped"
                    break
                if not self._sounds:
                    self._since, self._sounds = time.monotonic(), True
                got += len(part)
                self.at = begun + max(0.0, got / 4.0 / rate - 0.3)
            if whole:
                if not got:
                    raise Problem("he can't play it (%s)" % ((dec.stderr.read() or b"it is empty").decode("utf-8", "replace").strip().splitlines() or ["it is empty"])[-1][-100:])
                out.stdin.close()
                end = time.monotonic() + 3.0            # what is still in the sound card
                while out.poll() is None and time.monotonic() < end and turn == self._turn and self.playing and not self._must_wait():
                    time.sleep(0.05)
        finally:
            self._turn_off()
            try:
                out.wait(5)
            except subprocess.TimeoutExpired:           # the sound card hangs. His voice must not wait for it, too
                out.kill()
                print("[music] aplay can't be ended, the sound card hangs")
            self._out = None
            if self._sounds:
                self._sounds = False
                self._heard.append((self._since, time.monotonic()))
            self._free.set()
            for f in (out.stdin, out.stderr):
                try:
                    f.close()
                except (OSError, IOError, ValueError):
                    pass
            self._end(dec, bits)
        if why:
            why = why.decode("utf-8", "replace").strip()
            who = voice.holder(device)
            if "busy" in why and self._get_speaker(turn, device, who):
                return False                            # and begins again
            self.playing = False
            self.note = voice.busy_words(who) if "busy" in why else "The speaker stopped: %s" % why.splitlines()[-1][-100:]
            return False
        return whole and turn == self._turn

    def _get_speaker(self, turn, device, who):
        """Something else has the speaker: waits some seconds until it is free, and asks the desktop to let go. Returns whether to try again."""
        now = time.monotonic()
        if now - self._waited_at < 3 * voice.BUSY_S:    # it was taken again at once: then the page says who has it
            return False
        self._waited_at, ended = now, False
        if who is not None and who[1].startswith("pulseaudio"):
            print("[music] PulseAudio (%d, %s) has the speaker. Told it: %s" % (who[0], voice.whose(who[0]), voice.free_desktop()))
        while time.monotonic() - now < voice.BUSY_S:
            if turn != self._turn or not self.playing or self._must_wait():
                return True
            still = voice.holder(device)
            if not ended and still is not None and still[1].startswith("pulseaudio") and time.monotonic() - now > 2.0:
                ended = True
                print("[music] PulseAudio: %s" % voice.end_desktop_sound(still))
            if still is None:
                voice.open_up(device)                   # who had it may have left it muted
                print("[music] the speaker was taken for %.1f s by %s" % (time.monotonic() - now, who))
                return True
            time.sleep(0.2)
        return False

    @staticmethod
    def _end(dec, bits):
        dec.kill()
        while True:                                     # so that its reader gets to the end
            try:
                if not bits.get(timeout=1.0):
                    break
            except queue.Empty:
                break
        dec.wait()
        for f in (dec.stdout, dec.stderr):
            f.close()


MUSIC = None


def start(moving=lambda: False):
    global MUSIC
    if MUSIC is None:
        MUSIC = Music(moving=moving)
    return MUSIC


def stop():
    if MUSIC is not None:
        MUSIC.close()
