#!/usr/bin/env python3
"""Music: the library, the queue, playlists, letting go of the speaker while he speaks, and that he doesn't take a song for somebody talking.
A small program stands in for ffmpeg and for the speaker."""
import http.server
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ.pop("AGENT_SIM_FROM", None)
import music
import robot_language
import speech
import voice

PASS = FAIL = 0


def check(what, ok, more=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    if not ok:
        print("FAIL %s %r" % (what, more))


def wait(f, seconds=4.0):
    end = time.monotonic() + seconds
    while not f() and time.monotonic() < end:
        time.sleep(0.02)
    return f()


# "SONG 3" is a file of 3 seconds. The stand-in tells that, or makes the sound: 48000 * 4 bytes a second.
FF = os.path.join(TMP, "ff")
with open(FF, "w") as f:
    f.write("""#!%s
import sys
a = sys.argv
src = a[a.index("-i") + 1]
text = (sys.stdin.buffer.read(6) if src == "pipe:0" else open(src, "rb").read(6)).decode("latin1")
if not text.startswith("SONG "):
    sys.stderr.write("Invalid data found\\n"); sys.exit(1)
if "pipe:1" not in a:
    sys.stderr.write("  Metadata:\\n    title           : Tune\\n    artist          : Band\\n  Duration: 00:01:0%%s.50, start: 0\\n    Stream #0:0: Audio: mp3\\n" %% text[5]); sys.exit(1)
rate = int(a[a.index("-ar") + 1])
left = float(text[5]) - (float(a[a.index("-ss") + 1]) if "-ss" in a else 0)
try:
    sys.stdout.buffer.write(b"\\x00\\x40" * int(left * rate * 2))
except OSError:
    pass
""" % sys.executable)
os.chmod(FF, os.stat(FF).st_mode | stat.S_IXUSR)

# A speaker that takes 5 times as long a sound in the same time.
SPEAKER = "import sys,time\nn=0\nwhile True:\n b=sys.stdin.buffer.read(9600)\n if not b: break\n n+=len(b)\n sys.stderr.flush()\n time.sleep(len(b)/192000.0/5)\n"
played = []


def player(device, rate, channels=1):
    p = subprocess.Popen([sys.executable, "-c", SPEAKER], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    played.append((device, rate, channels, p))
    return p


class His(object):
    speaker = ("plughw:2,0", "Box")


his, moving = His(), [False]
new = lambda: music.Music(his=lambda: his, moving=lambda: moving[0], player=player, ffmpeg=FF)
m = new()
add = lambda name, text: m.add_file(name, io.BytesIO(text), len(text))

# ---- the library
check("a title from the file name", [music.title(n) for n in ("03 - Some_Song.mp3", "C:\\Music\\99 Luftballons.flac", "x/Tune.m4a", "7.mp3")] == ["Some Song", "Luftballons", "Tune", "7"], [music.title(n) for n in ("03 - Some_Song.mp3", "C:\\Music\\99 Luftballons.flac", "x/Tune.m4a", "7.mp3")])
a = add("a.mp3", b"SONG 3")
check("a song comes with its own title and length", a["name"] == "Band - Tune" and a["seconds"] == 63 and os.path.isfile(m._path(a)), a)
check("the same one again is not kept twice", add("other.mp3", b"SONG 3")["id"] == a["id"] and len(os.listdir(music.DIR)) == 2, os.listdir(music.DIR))
for text, size, why in ((b"text!!", 6, "no music"), (b"SONG 3", 60, "broke off"), (b"", 0, "MB")):
    try:
        m.add_file("b.mp3", io.BytesIO(text), size)
        check(why, False)
    except music.Problem as e:
        check("refused: %s" % why, why in str(e) and len(os.listdir(music.DIR)) == 2, (str(e), os.listdir(music.DIR)))
b, c = add("b.mp3", b"SONG 4"), add("c.ogg", b"SONG 5")
check("renamed", m.act({"do": "rename", "id": b["id"], "name": " B  <side> "})["ok"] and m.songs[b["id"]]["name"] == "B side", m.songs[b["id"]])
for url, word in (("https://www.youtube.com/watch?v=x", "doesn't let"), ("https://open.spotify.com/track/1", "doesn't let"), ("file:///etc/passwd", "not a link"), ("ftp://x/y.mp3", "not a link")):
    got = m.act({"do": "link", "url": url, "name": "x"})
    check("no link: %s" % url, not got["ok"] and word in got["error"] and len(got["songs"]) == 3, got["error"])

# ---- playlists and the queue
s = m.act({"do": "newlist", "name": "Party", "id": a["id"]})
party = s["lists"][0]["id"]
m.act({"do": "tolist", "list": party, "id": b["id"]})
m.act({"do": "tolist", "list": party, "id": b["id"]})
check("a playlist has each song once", m.lists[0]["songs"] == [a["id"], b["id"]])
m.act({"do": "queue", "id": c["id"]})
m.act({"do": "queuelist", "list": party})
check("queued in order", m.queue == [c["id"], a["id"], b["id"]])
check("taken out only if it is still there", not m.act({"do": "unqueue", "place": 0, "id": a["id"]})["ok"] and m.act({"do": "unqueue", "place": 1, "id": a["id"]})["ok"] and m.queue == [c["id"], b["id"]])
m.act({"do": "intro", "id": a["id"]})
m.act({"do": "volume", "to": 80})
check("nonsense is refused", not m.act({"do": "volume", "to": "loud"})["ok"] and not m.act({"do": "play", "id": "?"})["ok"] and not m.act({})["ok"])
again = new()
check("all of it is there after a restart, and nothing plays", (list(again.songs), again.lists, again.queue, again.intro, again.volume, again.playing) == (list(m.songs), m.lists, m.queue, a["id"], 80, False))
again.close()

# ---- what the YouTube extra of a test branch left behind
os.makedirs(os.path.join(music.TRIED, "app"))
with open(os.path.join(music.DIR, "music.json"), encoding="utf-8") as f:
    kept = f.read()
left = json.loads(kept)
left["songs"].append({"id": "yt", "url": "https://www.youtube.com/watch?v=queenqueen1", "yt": "queenqueen1", "src": "youtube", "name": "Gone", "seconds": 9})
left["lists"][0]["songs"].append("yt")
left["youtube"] = True
with open(os.path.join(music.DIR, "music.json"), "w", encoding="utf-8") as f:
    json.dump(left, f)
again = new()
check("it is taken off, the rest stays", not os.path.exists(music.TRIED) and os.path.isdir(os.path.dirname(music.TRIED)) and list(again.songs) == list(m.songs) and again.lists == m.lists)
again.close()
with open(os.path.join(music.DIR, "music.json"), "w", encoding="utf-8") as f:
    f.write(kept)

# ---- playing
m.act({"do": "clear"})
check("nothing to play", "queue" in m.act({"do": "resume"})["error"])
m.act({"do": "queue", "id": b["id"]})
t0 = time.monotonic()
s = m.act({"do": "play", "id": a["id"]})
check("it plays", s["ok"] and s["playing"] and wait(lambda: m._sounds) and played[-1][:3] == ("plughw:2,0", 48000, 2), s)
check("then the next in the queue, to its end", wait(lambda: m.now == b["id"]) and wait(lambda: not m.playing) and m.now is None and 1.2 < time.monotonic() - t0 < 4 and m.note == "", (time.monotonic() - t0, m.note, m.now))
check("it is known when it could be heard", m.heard_at(t0 + 0.6) and not m.heard_at(t0 - 1) and not m.heard_at(time.monotonic() + 2))
m.act({"do": "play", "id": c["id"]})
wait(lambda: m.at > 0.8)
m.act({"do": "pause"})
check("pause lets go of the speaker", wait(m._free.is_set, 1) and played[-1][3].poll() is not None and not m._sounds)
at, n = m.at, len(played)
m.act({"do": "resume"})
check("and it goes on from there", wait(lambda: len(played) == n + 1 and m._sounds) and at - 0.1 <= m.at < at + 1.5 and m.now == c["id"], (at, m.at))

# ---- he speaks, somebody speaks
m.hold(True)
check("the speaker is free as soon as he wants to speak", m._free.is_set() and played[-1][3].poll() is not None and m.playing)
time.sleep(0.3)
check("and stays free while he speaks", len(played) == n + 1)
m.hold(False)
check("then the music goes on", wait(lambda: m._sounds, 1.5) and len(played) == n + 2)
music.QUIET_S = 0.5
m.name_heard()
check("it is quiet when somebody says his name", wait(lambda: not m._sounds, 0.5) and m.state()["waits"])
check("and goes on if nothing follows", wait(lambda: m._sounds, 2))
check("a stop ends it", m.stop() and wait(m._free.is_set, 1) and not m.playing and not m.stop())
moving[0] = True
m.act({"do": "play", "id": a["id"]})
wait(lambda: m._sounds)
moving[0] = False
m.act({"do": "delete", "id": a["id"]})
check("deleted while it plays", wait(lambda: not m._sounds) and a["id"] not in m.songs and not os.path.exists(m._path(a)) and m.intro == "" and m.lists[0]["songs"] == [b["id"]])
his.speaker = None
check("no speaker, no music", "speaker" in m.act({"do": "play", "id": b["id"]})["error"])
his.speaker = ("plughw:2,0", "Box")
os.environ["AGENT_SIM_FROM"] = "1"
check("the robot in Sim stays silent", "Sim" in m.act({"do": "play", "id": b["id"]})["error"])
del os.environ["AGENT_SIM_FROM"]


class Busy(object):
    returncode = 1
    def __init__(self):
        self.stdin, self.stderr = self, io.BytesIO(b"aplay: main:830: audio open error: Device or resource busy")
    def write(self, b):
        raise BrokenPipeError()
    flush = close = kill = lambda self: None
    def poll(self):
        return 1
    wait = poll


m._player = lambda *a: Busy()
m.act({"do": "play", "id": b["id"]})
check("a taken speaker is told, and he doesn't go through the whole queue", wait(lambda: "taken" in m.note) and not m.playing and m.now == b["id"], (m.note, m.playing))
m._player = player


# ---- a link
class Station(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass
    def do_GET(self):
        body, kind = {"/list.pls": (b"[playlist]\nFile1=http://127.0.0.1:%d/live\n" % PORT, "audio/x-scpls"), "/live": (b"SONG 2" + b"x" * 5000, "audio/mpeg"), "/page": (b"<html>", "text/html"),
                      "/loop.m3u": (b"http://127.0.0.1:%d/loop.m3u\n" % PORT, "audio/x-mpegurl")}[self.path]
        self.send_response(200)
        self.send_header("Content-Type", kind)
        self.end_headers()
        self.wfile.write(body)


srv = http.server.HTTPServer(("127.0.0.1", 0), Station)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
m.act({"do": "clear"})
m.act({"do": "link", "url": "http://127.0.0.1:%d/list.pls" % PORT, "name": "Radio"})
radio = next(i for i, s in m.songs.items() if s["name"] == "Radio")
m.act({"do": "play", "id": radio})
check("a station behind a list plays", wait(lambda: m._sounds, 5), m.note)
m.stop()
for path, word in (("page", "web page"), ("loop.m3u", "no station")):
    m.act({"do": "link", "url": "http://127.0.0.1:%d/%s" % (PORT, path), "name": path})
    m.act({"do": "play", "id": next(i for i, s in m.songs.items() if s["name"] == path)})
    check("told: %s" % word, wait(lambda: word in m.note, 5) and not m.playing, m.note)
srv.shutdown()

# ---- the command
check("no intro song yet", "Music tab" in m.play_intro())
m.act({"do": "intro", "id": b["id"]})
n = len(played)
check("his intro song, after he announced it", m.play_intro() == "Here it comes." and m.playing and len(played) == n and wait(lambda: m._sounds, 3), m.note)
m.stop()
what = lambda t: (robot_language.parse(t) or {}).get("what") if (robot_language.parse(t) or {}).get("cmd") == "music" else None
check("only those words", [what(t) for t in ("play your intro song", "Twisty, please play your intro", "play the intro music", "play your guitar", "what do you play", "play a game", "play with the dog", "play dead")]
      == ["intro"] * 3 + [None] * 5)
check("also in chat mode without his name", not speech.needs_name("play your intro song") and speech._is_command("play your intro song") and not speech.needs_name("next song"))
check("but not to play something: the TV says that, too", speech.needs_name("play some jazz"))


# ---- his ears while it plays
class Bot(object):
    calls = []
    agent_moving = others_moving = lambda self: False
    def estop(self):
        self.calls.append("estop")
    def stop_all(self):
        self.calls.append("halt")


class Mouth(object):
    words, _end, hushed = "twisty is my name", -99.0, 0
    speaking = busy = expects = lambda self: False
    warm = lambda self: None
    def hush(self, why=""):
        self.hushed += 1


class Song(object):
    on, stopped, named, playing = True, 0, 0, True
    def heard_at(self, at, tail=True):
        return self.on
    def stop(self):
        self.stopped += 1
        self.on = False
    def name_heard(self):
        self.named += 1
        self.on = False


class Ears(object):
    ear, deaf = True, False
    def reset(self):
        pass
    def stop_words(self, data, begin=False):
        return ""
    def feed(self, data):
        return self.next


def scene():
    lis, ears = speech.Listener(lambda t, h: None, Bot()), Ears()
    lis.voice, lis.music, Bot.calls = Mouth(), Song(), []
    lis.chat_mode(True)
    def hear(*got):
        ears.next = got
        lis._chunk(b"\x01\x10" * 1600, ears, time.monotonic())
        return [q.get()[0] for q in (lis._now, lis._out) if not q.empty()]
    return lis, ears, hear


lis, ears, hear = scene()
check("a song is nobody talking, also in chat mode", hear("partial", "turn left") == [] and hear("final", "baby turn left tonight", "turn left", "") == [] and ears.deaf and Bot.calls == [])
hear("partial", "tonight twisty")
check("his name makes it quiet", lis.music.named == 1 and lis.voice.hushed == 1)
got = hear("final", "tonight christie what do you see", "twisty what", "what do you see")
check("and what follows is for him", got == ["what do you see"] and not ears.deaf, (got, lis.result))
lis, ears, hear = scene()
hear("partial", "twisty stop")
check("twisty stop ends the music when he stands still", lis.music.stopped and Bot.calls == [])
lis, ears, hear = scene()
Bot.agent_moving = lambda self: True
for t in ("pause the music", "music off", "turn off the music"):
    hear("partial", "twisty " + t)
    check("%s: only the music, he drives on" % t, hear("final", "twisty " + t, "twisty " + t, t) == [t] and Bot.calls == [] and robot_language.parse(t) == {"cmd": "music", "what": "pause"})
hear("partial", "twisty stop the music")
check("stop right after his name stops all of him, whatever follows", Bot.calls == ["halt"])
Bot.agent_moving = lambda self: False
lis, ears, hear = scene()
hear("partial", "emergency stop")
check("emergency stop does, and sets the E-stop", lis.music.stopped and Bot.calls == ["estop"])

m.close()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
