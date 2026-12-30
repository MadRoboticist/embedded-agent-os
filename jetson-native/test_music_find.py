#!/usr/bin/env python3
"""Free music from the internet: what is taken from the answers of the three services, playing, queueing and keeping it, and asking for it in words.
A small server stands in for the services, and small programs for ffmpeg and the speaker. With "real" behind it, it asks the real services."""
import http.server
import json
import os
import re
import shutil
import socket
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

TMP = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ.pop("AGENT_SIM_FROM", None)
import chat_turns
import music
import music_find
import robot_language

PASS = FAIL = 0


def check(what, ok, more=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    if not ok:
        print("FAIL %s %r" % (what, more))


def wait(f, seconds=5.0):
    end = time.monotonic() + seconds
    while not f() and time.monotonic() < end:
        time.sleep(0.02)
    return f()


if "real" in sys.argv:
    for src, q in (("radio", "jazz"), ("audius", "jazz"), ("archive", "grateful dead")):
        found = music_find.search(src, q)
        check("%s finds something" % src, found)
        for f in found[:3]:
            print("%-8s %s" % (src, json.dumps(f)))
        song = music_find.album(found[0]["album"])[0] if found[0].get("album") else found[0]
        try:
            r = music.open_link(song["url"])
        except music.Problem as e:
            check("%s sends sound" % src, False, (song["url"], str(e)))
            continue
        data = r.read(65536)
        print("         %s: %s, %d bytes" % (song["name"], r.headers.get("Content-Type"), len(data)))
        r.close()
        check("%s sends sound" % src, len(data) > 10000)
        ff = shutil.which("ffmpeg")
        if ff:
            p = subprocess.run([ff, "-hide_banner", "-i", "pipe:0", "-t", "1", "-f", "s16le", "pipe:1"], input=data, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            check("%s: ffmpeg can read it" % src, len(p.stdout) > 40000, p.stderr[-300:])
    print("RESULT %d passed, %d failed" % (PASS, FAIL))
    sys.exit(1 if FAIL else 0)

FF, LOG = os.path.join(TMP, "ff"), os.path.join(TMP, "ff.log")
with open(FF, "w") as f:
    f.write("""#!%s
import sys
a = sys.argv
open(%r, "a").write(" ".join(a) + "\\n")
if sys.stdin.buffer.read(6) == b"NOTHIN":
    sys.exit(1)
rate, at = int(a[a.index("-ar") + 1]), float(a[a.index("-ss") + 1]) if "-ss" in a else 0
try:
    sys.stdout.buffer.write(b"\\x00\\x40" * int((4 - at) * rate * 2))
except OSError:
    pass
""" % (sys.executable, LOG))
os.chmod(FF, os.stat(FF).st_mode | stat.S_IXUSR)
SPEAKER = "import sys,time\nwhile True:\n b=sys.stdin.buffer.read(9600)\n if not b: break\n time.sleep(len(b)/192000.0/2)\n"
player = lambda device, rate, channels=1: subprocess.Popen([sys.executable, "-c", SPEAKER], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)

asked = []
FLOYD = [("Pink Floyd", "/gone"), ("Pink Floyd Silent", "/sound/silent"), ("Only Pink Floyd", "/sound/floyd")]


class Web(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        path, _, args = self.path.partition("?")
        q = urllib.parse.parse_qs(args)
        asked.append((path, q, self.headers.get("User-Agent")))
        me = "http://127.0.0.1:%d" % PORT
        name = (q.get("name") or q.get("tag") or [""])[0].lower()
        if path == "/json/stations/search" and "floyd" in name:
            got = [] if "tag" in q else [{"name": n, "url_resolved": me + u, "clickcount": 9 - i} for i, (n, u) in enumerate(FLOYD)]
        elif path == "/json/stations/search":
            got = [{"name": "Jazz  <One>", "url_resolved": me + "/sound/a", "clickcount": 5, "bitrate": 128, "countrycode": "US"}, {"name": "HLS Jazz", "url_resolved": me + "/x.m3u8", "hls": 1, "clickcount": 99},
                   {"name": "Smooth", "url_resolved": me + "/sound/b", "clickcount": 9}, {"name": "Twin", "url_resolved": me + "/sound/a", "clickcount": 1}] if "jazz" in (q.get("tag") or q["name"])[0].lower() else []
        elif path == "/v1/tracks/search":
            word = q["query"][0]
            got = {"data": [{"id": "g", "title": word, "user": {"name": "Gated"}, "duration": 60, "is_stream_gated": True}, {"id": "n", "title": "Something else", "user": {"name": "No"}, "duration": 5},
                            {"id": "k1", "title": "Blue Danube", "user": {"name": "Strauss"}, "duration": 200, "access": {"stream": True}}]}
        elif path == "/advancedsearch.php":
            got = {"response": {"docs": [{"identifier": "gd77", "title": "Grateful Dead Live 1977", "creator": ["Grateful Dead"], "date": "1977-05-08T00:00:00Z"}]}}
        elif path == "/metadata/gd77":
            got = {"metadata": {"creator": "Grateful Dead"}, "files": [{"name": "02 b_vbr.mp3", "title": "Two", "length": "4:05"}, {"name": "01 a.mp3", "title": "One", "length": "245.3"}, {"name": "01 a_64kb.mp3", "title": "small"},
                                                                       {"name": "01 a.flac"}, {"name": "x.mp3", "private": "true"}]}
        elif path == "/moved":
            self.send_response(302)
            self.send_header("Location", "https" + me[4:] + "/sound/a")
            self.end_headers()
            return
        elif path.startswith(("/sound/", "/v1/tracks/", "/download/")):
            self.send_response(200)
            self.send_header("Content-Type", "audio/mpeg")
            self.end_headers()
            self.wfile.write(b"NOTHING" if path.endswith("silent") else b"x" * 100)
            return
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.end_headers()
        self.wfile.write(json.dumps(got).encode())


srv = type("Server", (socketserver.ThreadingMixIn, http.server.HTTPServer), {"daemon_threads": True})(("127.0.0.1", 0), Web)
PORT = srv.server_address[1]
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = "http://127.0.0.1:%d" % PORT
music_find.RADIO, music_find.AUDIUS, music_find.ARCHIVE = ("http://127.0.0.1:1", base), base + "/v1", base

# ---- what comes back
r = music_find.search("radio", "jazz")
check("stations: the most heard first, each once, none he can't play, also when the first server is away", [x["name"] for x in r] == ["Smooth", "Jazz One"] and r[1]["more"] == "US, 128 kbit/s", r)
s = music_find.search("audius", "blue danube")
check("songs: not those behind a gate", [x["name"] for x in s] == ["No - Something else", "Strauss - Blue Danube"] and "/tracks/k1/stream" in s[1]["url"] and s[1]["seconds"] == 200, s)
a = music_find.search("archive", 'grateful "dead) OR (x')
check("recordings", a == [{"src": "archive", "album": "gd77", "name": "Grateful Dead Live 1977", "more": "1977"}], a)
check("what somebody types can't change the question", '"' not in asked[-1][1]["q"][0] and "title:(grateful AND dead AND OR AND x)" in asked[-1][1]["q"][0], asked[-1])
t = music_find.album("gd77")
check("its songs: in order, each once, in the better size", [(x["name"], x["seconds"]) for x in t] == [("Grateful Dead - One", 245), ("Grateful Dead - Two", 245)] and t[0]["url"].endswith("/download/gd77/01%20a.mp3"), t)
check("he says that he is a program, and nothing about whose", set(x[2] for x in asked) == {music_find.AGENT})
for f, word in ((lambda: music_find.search("tape", "x"), "source"), (lambda: music_find.search("radio", " "), "Type"), (lambda: music_find.album("../x"), "no recording"), (lambda: music_find.album("gone"), "answer")):
    try:
        f()
        check(word, False)
    except music_find.Problem as e:
        check("told: %s" % word, word in str(e), str(e))

# ---- play, queue, keep
his = type("His", (), {"speaker": ("plughw:2,0", "Box")})()
m = music.Music(his=lambda: his, player=player, ffmpeg=FF)
found = lambda item, how: m.act({"do": "found", "item": item, "how": how})
g = found(s[1], "play")
check("a found song plays", g["ok"] and wait(lambda: m._sounds) and m.songs[m.now]["src"] == "audius", (g, m.note))
wait(lambda: m.at > 0.6)
m.hold(True)
at = m.at
m.hold(False)
check("after he spoke it goes on where it was", wait(lambda: m._sounds) and "-ss" in open(LOG).read().splitlines()[-1] and at > 0.3 and m.at >= at - 0.1, (at, m.at, open(LOG).read()))
m.act({"do": "next"})
check("and is not kept", wait(lambda: not m._sounds) and not m.songs, m.songs)
found(r[0], "keep")
found(r[0], "keep")
check("kept, once", [(x["name"], x.get("temp")) for x in m.songs.values()] == [("Smooth", None)], m.songs)
found(a[0], "keep")
check("a recording is a playlist", [(l["name"], len(l["songs"])) for l in m.lists] == [("Grateful Dead Live 1977", 2)] and all(x.get("temp") for x in list(m.songs.values())[1:]))
again = music.Music(his=lambda: his, player=player, ffmpeg=FF)
check("still there after a restart", list(again.songs) == list(m.songs) and len(again.lists[0]["songs"]) == 2)
again.close()
m.act({"do": "dellist", "list": m.lists[0]["id"]})
check("its songs go with the playlist", len(m.songs) == 1)
found(a[0], "queue")
check("queued as a whole", len(m.queue) == 2 and not m.playing)
m.act({"do": "clear"})
check("only what music_find gives", not any(found(x, h)["ok"] for x, h in (({"src": "x", "url": base}, "keep"), (None, "play"), ({"src": "radio", "url": "file:///etc/passwd"}, "keep"), ({"src": "audius", "url": "https://youtu.be/x"}, "keep"), (r[0], "eat"))) and len(m.songs) == 1)

# ---- in words
say = lambda t: m.command(robot_language.parse(t))
check("a song", say("Twisty, play blue danube") == "Playing Strauss - Blue Danube, from Audius." and m.playing, m.note)
check("what it is", say("what song is this?") == "This is Strauss - Blue Danube.")
check("a kind of music comes from the radio", say("play some jazz").endswith("from internet radio.") and m.songs[m.now]["src"] == "radio")
check("a whole concert", say("play grateful dead from the internet archive") == "Playing Grateful Dead Live 1977, from the Internet Archive." and len(m.queue) == 1)
check("next", say("next song") == "Next is Grateful Dead - Two.")
check("pause and go on", say("pause the music") == "I paused the music." and not m.playing and say("resume the music") == "The music goes on." and m.playing)
m.act({"do": "volume", "to": 60})
check("louder, quieter, set", [say(t)[-11:-1] for t in ("turn the music up", "music quieter", "set the music volume to 40%")] == ["75 percent", "60 percent", "40 percent"], m.volume)
check("his own come first", say("play smooth") == "Playing Smooth.")
m.act({"do": "newlist", "name": "Party", "id": next(iter(m.songs))})
check("a playlist, by its name", say("play the playlist party") == say("play my party playlist") == say("play party") == "Playing the playlist Party.")
check("one he doesn't have", "no playlist" in say("play the playlist opera"))
check("nothing found, and nothing else played for it", "found nothing" in say("play zzz qqq vvv") and m.songs[m.now]["name"] == "Smooth", m.note)

# ---- stations that don't answer
check("the next station, and he says which", say("play some pink floyd") == "Playing Only Pink Floyd, from internet radio." and m.songs[m.now]["url"].endswith("/sound/floyd"), m.now)
check("a song's name doesn't end at a dead station either", say("play pink floyd radio") == "Playing Only Pink Floyd, from internet radio.")
m.stop()
FLOYD[2:] = []
got = say("play some pink floyd")
check("none works: he says so, and plays nothing", got == "I found 2 stations or songs for pink floyd, but none of them plays right now." and not m.playing, got)
FLOYD[1:] = []
got = say("play some pink floyd")
check("one that doesn't", got == "I found something for pink floyd, but it doesn't play right now." and not m.playing, got)
m.act({"do": "found", "how": "play", "item": {"src": "radio", "name": "Pink Floyd", "url": base + "/gone", "seconds": 0}})
check("on the page: in plain words", wait(lambda: m.note == "Pink Floyd: It doesn't play: it isn't there any more"), m.note)
for url in ("https" + base[4:] + "/sound/a", base + "/moved"):
    r_ = music.open_link(url)
    check("a link that says https for a server without it, or leads to one", r_.read(1) == b"x", url)
    r_.close()
plain = [music_find.plain(e) for e in (OSError("[SSL: CERTIFICATE_VERIFY_FAILED] (_ssl.c:852)"), socket.timeout("timed out"), OSError("[Errno -2] Name or service not known"), ConnectionResetError(104, "reset"))]
check("no codes in what he says", len(set(plain)) == 4 and not any(re.search(r"[\[<_]|\d", t) for t in plain), plain)
real = m._answers
m._answers = lambda item, tried: m.stop() or real(item, tried)
FLOYD[:] = [("Only Pink Floyd", "/sound/floyd")]
check("a stop while he looks counts", say("play some pink floyd") == "OK, no music." and not m.playing)
m._answers = real
turn = chat_turns.begin("play some pink floyd")
turn.cancel()
try:
    say("play some pink floyd")
    check("never mind", False)
except chat_turns.Canceled:
    check("never mind", not m.playing)
chat_turns.end(turn)
his.speaker = None
check("no speaker", "speaker" in say("play some jazz"))
m.close()
srv.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
