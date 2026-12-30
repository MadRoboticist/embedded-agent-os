#!/usr/bin/env python3
"""YouTube as an extra: off until it is switched on, installed with a check, searched, played from memory, asked for in words, and what he says when YouTube refuses.
Small programs stand in for yt-dlp, ffmpeg and the speaker. With "real" behind it, it gets the real yt-dlp and asks YouTube."""
import hashlib
import http.server
import io
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import zipfile

TMP = tempfile.mkdtemp()
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ.pop("AGENT_SIM_FROM", None)
import music
import music_find
import robot_language
import youtube

PASS = FAIL = 0


def check(what, ok, more=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(ok), FAIL + (not ok)
    if not ok:
        print("FAIL %s %r" % (what, more))


def wait(f, seconds=8.0):
    end = time.monotonic() + seconds
    while not f() and time.monotonic() < end:
        time.sleep(0.02)
    return f()


def problem(f):
    try:
        f()
    except youtube.Problem as e:
        return str(e)
    return ""


if "real" in sys.argv:
    try:
        t = time.monotonic()
        print("installed %s in %.0f s" % (youtube.install(lambda text: None), time.monotonic() - t))
        t = time.monotonic()
        found = youtube.search("blue danube waltz")
        print("search: %.1f s\n%s" % (time.monotonic() - t, "\n".join(json.dumps(f) for f in found[:3])))
        check("it finds something", found)
        t = time.monotonic()
        sound = youtube.open_sound(found[0]["yt"])
        print("sound begins after %.1f s" % (time.monotonic() - t))
        data = b""
        while len(data) < 200000:
            part = sound.read(65536)
            if not part:
                break
            data += part
        check("it sends sound", len(data) > 100000, len(data))
    except youtube.Problem as e:
        check("YouTube", False, str(e))
    youtube.drop()
    shutil.rmtree(TMP, ignore_errors=True)
    print("RESULT %d passed, %d failed" % (PASS, FAIL))
    sys.exit(1 if FAIL else 0)

# ---- a release with a stand-in for yt-dlp
CALLS = os.path.join(TMP, "calls")
FAKE = """#!%s
import json, sys, time
a = sys.argv[1:]
open(%r, "a").write(json.dumps(a) + "\\n")
if a[-1] == "--version":
    print("VERSION"); sys.exit(0)
what = a[a.index("--") + 1]
v = lambda i, t, d, **k: dict(k, id=i, title=t, duration=d, channel="Band")
if "--dump-single-json" in a:
    if "refuse" in what:
        sys.stderr.write("ERROR: [youtube] aaaaaaaaaaa: Sign in to confirm you're not a bot. Use --cookies-from-browser or --cookies\\n"); sys.exit(1)
    if "ytsearch" in what:
        print(json.dumps({"entries": [v("UCchannel", "A channel", None), v("livelivelive"[:11], "Live", None, live_status="is_live"), v("mixmixmixmi", "Ten hours", 36000), v("queenqueen1", "Bohemian  Rhapsody", 354), v("second_sec-", "Cover", 200)]} if "nothing" not in what else {"entries": []}))
    else:
        print(json.dumps(v(what[-11:], "From a link", 100)))
elif "gonegonegon" in what:
    sys.stderr.write("ERROR: [youtube] gonegonegon: Video unavailable. This video is private\\n"); sys.exit(1)
else:
    for i in range(4):
        sys.stdout.buffer.write((b"%%d" %% i) * 30000); sys.stdout.flush(); time.sleep(0.1)
""" % (sys.executable, CALLS)


def release(version, script=FAKE):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("fake", script.replace("VERSION", version))
        z.writestr("_internal/x", "x")
    FILES["/fake.zip"] = b.getvalue()
    FILES["/SHA2-256SUMS"] = ("%s  fake.zip\n%s  other\n" % (hashlib.sha256(b.getvalue()).hexdigest(), "0" * 64)).encode()


FILES = {"/qjs": b"#!/bin/sh\n"}


class Web(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        self.send_response(200 if self.path in FILES else 404)
        self.end_headers()
        self.wfile.write(FILES.get(self.path, b""))


srv = http.server.HTTPServer(("127.0.0.1", 0), Web)
threading.Thread(target=srv.serve_forever, daemon=True).start()
base = "http://127.0.0.1:%d/" % srv.server_address[1]
youtube.RELEASE = base
youtube.PROGRAM = {platform.machine(): ("fake", base + "qjs", hashlib.sha256(FILES["/qjs"]).hexdigest())}
release("2026.01.01")

FF, LOG = os.path.join(TMP, "ff"), os.path.join(TMP, "ff.log")
with open(FF, "w") as f:
    f.write("""#!%s
import sys
a = sys.argv
got = len(sys.stdin.buffer.read())
open(%r, "a").write("%%d %%s\\n" %% (got, " ".join(a)))
at = float(a[a.index("-ss") + 1]) if "-ss" in a else 0
try:
    sys.stdout.buffer.write(b"\\x00\\x40" * int((4 - at) * int(a[a.index("-ar") + 1]) * 2))
except OSError:
    pass
""" % (sys.executable, LOG))
os.chmod(FF, os.stat(FF).st_mode | stat.S_IXUSR)
SPEAKER = "import sys,time\nwhile True:\n b=sys.stdin.buffer.read(9600)\n if not b: break\n time.sleep(len(b)/192000.0/2)\n"
player = lambda device, rate, channels=1: subprocess.Popen([sys.executable, "-c", SPEAKER], stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
his = type("His", (), {"speaker": ("plughw:2,0", "Box")})()
new = lambda: music.Music(his=lambda: his, player=player, ffmpeg=FF)
calls = lambda: [json.loads(l) for l in open(CALLS)] if os.path.exists(CALLS) else []
free = []
music_find.search = lambda src, q: [x for x in free if x["src"] == src]

m = new()
say = lambda t: m.command(robot_language.parse(t))


def refused(f):
    try:
        f()
    except music.Problem as e:
        return str(e)
    return ""


# ---- off until somebody wants it
item = {"src": "youtube", "yt": "queenqueen1", "name": "x", "seconds": 354}
check("off at first, and nothing is there", m.state()["youtube"] == {"on": False, "ready": False, "version": "", "getting": "", "note": ""} and not os.path.exists(youtube.DIR), m.state()["youtube"])
check("off: no search, no song, no words", "off" in refused(lambda: m.search("youtube", "x")) and "off" in m.act({"do": "found", "how": "play", "item": item})["error"] and "off" in say("play bohemian rhapsody from youtube"))
check("off: he doesn't look there by himself", "found nothing" in say("play bohemian rhapsody") and not calls())
check("a link says where it goes", "Find music" in m.act({"do": "link", "url": "https://youtu.be/queenqueen1"})["error"])

# ---- installing
check("switched on: installed, then on", m.act({"do": "youtube", "to": "on"})["ok"] and wait(lambda: m.youtube) and m.state()["youtube"]["version"] == "2026.01.01", (m.yt_note, m.state()["youtube"]))
wait(lambda: not m.yt_getting)
m.act({"do": "youtube", "to": "update"})
check("the newest already", wait(lambda: "already" in m.yt_note), m.yt_note)
release("2026.02.02")
wait(lambda: not m.yt_getting)
m.act({"do": "youtube", "to": "update"})
check("updated", wait(lambda: m.yt_note == "Updated.") and youtube.version() == "2026.02.02", m.yt_note)
release("x", "#!/bin/sh\necho no such thing >&2\nexit 1\n")
check("a new one that doesn't run is not taken", "doesn't run" in problem(youtube.install) and youtube.version() == "2026.02.02" and youtube.ready())
FILES["/fake.zip"] += b"x"
check("nor one that was changed on the way", "damaged" in problem(youtube.install) and youtube.version() == "2026.02.02")
check("nothing is left lying around", sorted(os.listdir(youtube.DIR)) == ["app", "qjs"], os.listdir(youtube.DIR))
again = new()
check("still on after a restart", again.youtube)
again.close()

# ---- searching
r = m.search("youtube", "bohemian rhapsody; --exec x")
check("only what has an end within an hour", [(x["yt"], x["name"], x["seconds"], x["more"]) for x in r] == [("queenqueen1", "Bohemian Rhapsody", 354, "Band"), ("second_sec-", "Cover", 200, "Band")], r)
c = calls()[-1]
check("what is typed is only ever a search", c[-2] == "--" and c[-1].startswith("ytsearch10:bohemian") and "--ignore-config" in c and not any("cookies" in x for x in c), c)
check("a link finds that one", [x["yt"] for x in m.search("youtube", "https://www.youtube.com/watch?list=abc&v=dQw4w9WgXcQ&t=3")] == ["dQw4w9WgXcQ"])
check("links", [youtube.link_id(t) for t in ("youtu.be/queenqueen1?si=x", "https://music.youtube.com/watch?v=queenqueen1", "https://evil.com/youtu.be/queenqueen1", "https://youtube.com/watch?v=short", "queenqueen1")] == ["queenqueen1", "queenqueen1", "", "", ""])
check("a wish for a sign-in is told", "sign in" in youtube._why(b"ERROR: [youtube] aaaaaaaaaaa: Sign in to confirm your age. Use --cookies"))
check("a refusal is told in his words", "for a bot" in refused(lambda: m.search("youtube", "refuse")) and "cookies" not in refused(lambda: m.search("youtube", "refuse")))

# ---- playing
plays = lambda: sum("-o" in x for x in calls())
g = m.act({"do": "found", "how": "play", "item": r[0]})
check("it plays, all of it reaches ffmpeg", g["ok"] and wait(lambda: m._sounds) and open(LOG).read().startswith("120000 "), (g["error"], m.note))
wait(lambda: m.at > 0.6)
m.hold(True)
at = m.at
m.hold(False)
check("after he spoke it goes on from memory, without asking YouTube again", wait(lambda: m._sounds) and plays() == 1 and "-ss" in open(LOG).read().splitlines()[-1] and m.at >= at - 0.1 > 0.2, (plays(), at, m.at))
m.act({"do": "next"})
check("then it is gone from memory", wait(lambda: youtube._now[0] is None) and not m.songs)
m.act({"do": "found", "how": "play", "item": {"src": "youtube", "yt": "gonegonegon", "name": "Gone", "seconds": 5}})
check("a refusal is told, and he goes on to the next", wait(lambda: "refused: Video unavailable" in m.note) and wait(lambda: not m.playing), m.note)
check("no other addresses", all(not m.act({"do": "found", "how": "keep", "item": {"src": "youtube", "yt": y, "name": "x"}})["ok"] for y in ("../../etc/x", None, "https://x.y")))
m.act({"do": "found", "how": "keep", "item": r[0]})
check("kept is only the link", [(x["yt"], x.get("mb")) for x in m.songs.values()] == [("queenqueen1", None)] and sorted(os.listdir(music.DIR)) == ["music.json"], os.listdir(music.DIR))

# ---- in words
check("his own first", say("play bohemian rhapsody") == "Playing Bohemian Rhapsody.")
m.act({"do": "delete", "id": next(iter(m.songs))})
free[:] = [{"src": "audius", "name": "DJ - Bohemian Nights", "url": base + "a", "seconds": 9}]
check("half a match of the free ones is not enough", say("play bohemian rhapsody") == "Playing Bohemian Rhapsody, from YouTube.")
free[:] = [{"src": "audius", "name": "DJ - Bohemian Rhapsody Remix", "url": base + "a", "seconds": 9}]
m.act({"do": "next"})
check("a whole one is", say("play bohemian rhapsody") == "Playing DJ - Bohemian Rhapsody Remix, from Audius.")
check("unless he shall take YouTube", say("play bohemian rhapsody from you tube") == "Playing Bohemian Rhapsody, from YouTube.")
check("nothing there", "found nothing" in say("play nothing from youtube"))
wait(lambda: m._sounds)
check("switched off while it plays", m.act({"do": "youtube", "to": "off"})["ok"] and wait(lambda: not m._sounds) and not m.youtube and youtube._now[0] is None)
check("on again without a download", m.act({"do": "youtube", "to": "on"})["youtube"]["on"])
m.close()
srv.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
