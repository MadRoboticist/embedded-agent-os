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

import music_find
import rest
import voice
import weight_index
import youtube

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
    if youtube.link_id(url):
        raise Problem("For a YouTube video switch YouTube on under Find music, and paste the link there.")
    if _CLOSED.search(p.hostname.lower()):
        raise Problem("That service doesn't let other programs play its music. Look for the song under Find music, or use a link that leads straight to the sound, like an MP3 file.")
    return p.geturl()


def open_link(url, depth=0):
    """The open stream behind a link. Radio stations often give a small list (.pls, .m3u) that names the real one."""
    req = urllib.request.Request(check_link(url), headers={"User-Agent": "Mozilla/5.0 (music player)"})
    try:
        r = urllib.request.urlopen(req, timeout=15)
    except (OSError, IOError, ValueError) as e:
        raise Problem("The link doesn't answer (%s)." % str(e)[:80])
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
        return open_link(m.group(1), depth + 1)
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
        self.youtube = False                    # an extra that somebody has to switch on, see youtube.py
        self.yt_getting, self.yt_note = "", ""
        self.at, self.note, self.getting = 0.0, "", ""
        self._turn = 0                          # goes up when something else shall play
        self._hold = 0                          # he speaks, and needs the speaker
        self._quiet_to = -99.0                  # somebody said his name
        self._out = self._dec = None            # aplay and ffmpeg
        self._sounds = False                    # whether it can be heard now
        self._heard = collections.deque(maxlen=60)      # [(from, to)] when it could be heard
        self._since = 0.0
        self._free = threading.Event()          # the speaker is let go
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
            self.youtube = got.get("youtube") is True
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
                           "intro": self.intro, "volume": self.volume, "youtube": self.youtube}, f)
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
                    "note": self.note, "getting": self.getting, "speaker": speaker[1] if speaker else None,
                    "youtube": {"on": self.youtube, "ready": youtube.ready(), "version": youtube.version(), "getting": self.yt_getting, "note": self.yt_note}}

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
        elif do == "youtube":
            self._youtube(data.get("to"))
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

    def _youtube(self, to):
        """to: "on" (which installs it, the first time), "off" or "update"."""
        if to == "off":
            self.youtube, self.yt_note = False, ""
            if self.now and self.songs[self.now].get("yt"):
                self._next()
            youtube.drop()
            return
        if to not in ("on", "update"):
            raise Problem("It can be on or off.")
        if to == "on" and youtube.ready():
            self.youtube, self.yt_note = True, ""
            return
        if self.yt_getting:
            raise Problem("He is already downloading it.")
        self.yt_getting, self.yt_note = "Starting", ""

        def told(text):
            self.yt_getting = text

        def work():
            try:
                had, is_ = youtube.version(), youtube.install(told)
                with self._lock:
                    if to == "on":
                        self.youtube = True
                        self._save()
                    self.yt_note = "" if to == "on" else "It is the newest already." if had == is_ else "Updated."
            except (Problem, youtube.Problem) as e:
                self.yt_note = str(e)
                print("[music] youtube: %s" % e)
            except Exception as e:
                self.yt_note = "It could not be installed: %s" % str(e)[:120]
                print("[music] youtube: %s" % e)
            finally:
                self.yt_getting = ""
        t = threading.Thread(target=work, name="youtube-install")
        t.daemon = True
        t.start()

    def search(self, src, q):
        """What the page looks for."""
        if src != "youtube":
            return music_find.search(src, q)
        if not self.youtube:
            raise Problem("YouTube is off. Switch it on on the Music tab.")
        q = " ".join(str(q or "").split())[:200]
        if not q:
            raise Problem("Type what he shall look for.")
        try:
            return youtube.search(q)
        except youtube.Problem as e:
            raise Problem(str(e))

    def add_found(self, item, how):
        """Something that music_find.search() found. how: "play", "queue", or "keep" (among his songs, a whole recording as a playlist). Returns what it is called."""
        if not isinstance(item, dict) or how not in ("play", "queue", "keep") or item.get("src") not in list(music_find.SOURCES) + ["youtube"]:
            raise Problem("He doesn't know that.")
        if item["src"] == "youtube" and not self.youtube:
            raise Problem("YouTube is off. Switch it on on the Music tab.")
        if how == "play":
            self._can_play()
        try:
            songs = music_find.album(item["album"]) if item.get("album") else [item]        # not within the lock: it can take seconds
        except music_find.Problem as e:
            raise Problem(str(e))
        with self._lock:
            ids = []
            for s in songs:
                vid = youtube.link_id("https://youtu.be/%s" % s.get("yt")) if item["src"] == "youtube" else ""
                if item["src"] == "youtube" and not vid:
                    raise Problem("That is no video.")
                url = "https://www.youtube.com/watch?v=" + vid if vid else check_link(s.get("url"))
                old = next((x for x in self.songs.values() if x.get("url") == url), None)
                if old is None:
                    old = {"id": self._new_id(), "url": url, "name": _clean(s.get("name")) or urllib.parse.urlsplit(url).hostname, "seconds": music_find.seconds(s.get("seconds")), "src": item["src"], "temp": True}
                    if vid:
                        old["yt"] = vid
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
            if own:
                self._start(own["id"])
                self._quiet_to = time.monotonic() + 1.5
                self._save()
                return "Playing %s." % own["name"]
        if where == "youtube" or self.youtube and where is None:
            return self._ask_youtube(q, where)
        why = ""
        for src in [where] if where in music_find.SOURCES else ["radio", "audius"] if where == "kind" else ["audius", "radio"]:
            try:
                found = music_find.search(src, q)
            except music_find.Problem as e:
                why = why or str(e)
                continue
            # A kind of music need not be in the name of a station that plays it.
            got = music_find.best(found, q) or (found[0] if found and src == "radio" and where in ("kind", "radio") else None)
            if got:
                name = self.add_found(got, "play")
                self._quiet_to = time.monotonic() + 1.5
                return "Playing %s, from %s." % (name, music_find.SOURCES[src])
        return why or "I found nothing called %s that I may play." % q

    def _ask_youtube(self, q, where):
        """With YouTube on, a song from the free sources has to have all the words in its name. Else YouTube is more likely to have what is meant."""
        got, src = None, "youtube"
        if where is None:
            for src in ("audius", "radio"):
                try:
                    got = music_find.best(music_find.search(src, q), q, True)
                except music_find.Problem:
                    got = None
                if got:
                    break
        if not got:
            src, found = "youtube", self.search("youtube", q)
            got = found[0] if found else None
        if not got:
            return "I found nothing called %s." % q
        name = self.add_found(got, "play")
        self._quiet_to = time.monotonic() + 1.5
        return "Playing %s, from %s." % (name, music_find.SOURCES.get(src, "YouTube"))

    # ------------------------------------------------------------- for his voice and his ears

    def stop(self):
        """Quiet now, at once. Returns whether there was music."""
        was, self.playing = self.playing, False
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
        youtube.drop()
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
        import chat_turns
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
            if self.now is None and not self.playing:
                youtube.drop()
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

    def _decode(self, song, rate, sound=None):
        """ffmpeg, and what has to be closed with it. sound: a stream that is open already."""
        cmd = [self._program(), "-hide_banner", "-loglevel", "error", "-nostdin" if not song.get("url") else "-hide_banner"]
        if song.get("url"):
            cmd += ["-protocol_whitelist", "pipe", "-i", "pipe:0"]
            if song.get("seconds") and self.at:         # a song, not a station: it goes on where it was
                cmd += ["-ss", "%.1f" % self.at]
            src = sound or open_link(song["url"])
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
        rate = voice.mic_rate(device) or 48000          # some speakerphones have one clock for both
        sound = None
        if song.get("yt"):
            if not self.youtube:
                raise Problem("YouTube is off")
            self.getting = "Getting it from YouTube"
            try:
                sound = youtube.open_sound(song["yt"], lambda: turn == self._turn and self.playing and not self._must_wait())
            except youtube.Problem as e:
                raise Problem(str(e))
            finally:
                self.getting = ""
            if sound is None:
                return False
        dec, whole, why, begun = self._decode(song, rate, sound), False, b"", self.at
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
            out.wait()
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
            self.playing = False
            why = why.decode("utf-8", "replace").strip()
            who = voice.holder(device)
            self.note = voice.busy_words(who) if "busy" in why else "The speaker stopped: %s" % why.splitlines()[-1][-100:]
            return False
        return whole and turn == self._turn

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
