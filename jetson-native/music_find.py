#!/usr/bin/env python3
"""
Music from the internet that other programs may play: free, without an account and without a key.

  radio     internet radio, from the public list of radio-browser.info
  audius    songs that musicians put on audius.co
  archive   concerts, net labels and old recordings on archive.org

YouTube and Spotify are not here. YouTube's rules forbid taking the sound out of a video and playing from a player that nobody sees
(developers.google.com/youtube/terms/developer-policies, III.E.1, III.I.7 to 9), Spotify has no way without its own player and a paid account.

What is found are plain dicts: {"src", "name", "url", "seconds"} is one song or station, {"src", "name", "album", "songs"} a whole
recording of the Internet Archive, whose songs are only looked up when it is played (album()).

Python 3.6 compatible. Test: test_music_find.py
"""
import http.client
import json
import re
import urllib.parse
import urllib.request

AGENT = "robot-music-player/1.0"
RADIO = ("https://all.api.radio-browser.info", "https://de1.api.radio-browser.info")
AUDIUS = "https://api.audius.co/v1"
ARCHIVE = "https://archive.org"
SOURCES = {"radio": "internet radio", "audius": "Audius", "archive": "the Internet Archive"}
MOST = 25               # results
ALBUM = 60              # songs of one recording
TIMEOUT_S = 10
MOST_BYTES = 8 << 20


class Problem(Exception):
    """Said to the user as it is."""


def _get(url, **args):
    if args:
        url += "?" + urllib.parse.urlencode(args, doseq=True)
    req = urllib.request.Request(url, headers={"User-Agent": AGENT, "Accept": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
        return json.loads(r.read(MOST_BYTES).decode("utf-8", "replace"))


def _name(*parts):
    return " - ".join(p for p in (" ".join(re.sub(r"[\x00-\x1f<>]", " ", str(p or "")).split()).strip(" -") for p in parts) if p)[:120]


def seconds(value):
    """"245.3" or "4:05" as seconds, 0 if it is neither."""
    try:
        t = 0.0
        for part in str(value or 0).split(":"):
            t = t * 60 + float(part)
        return int(t) if 0 <= t < 1e6 else 0
    except ValueError:
        return 0


def _radio(q):
    # A station is found by its name, or by what it plays.
    out, seen, why = [], set(), None
    for server in RADIO:
        try:
            got = []
            for by in ("name", "tag"):
                got += _get(server + "/json/stations/search", hidebroken="true", order="clickcount", reverse="true", limit=MOST, **{by: q.lower() if by == "tag" else q})
            break
        except (OSError, IOError, ValueError, http.client.HTTPException) as e:
            why = e
    else:
        raise why
    got.sort(key=lambda s: -int(s.get("clickcount") or 0))
    for s in got:
        url = s.get("url_resolved") or s.get("url") or ""
        if s.get("hls") or ".m3u8" in url or not url.startswith("http") or url in seen or not _name(s.get("name")):
            continue
        seen.add(url)
        out.append({"src": "radio", "name": _name(s["name"]), "url": url, "seconds": 0,
                    "more": ", ".join(t for t in (s.get("countrycode"), "%s kbit/s" % s["bitrate"] if s.get("bitrate") else "") if t)})
    return out


def _audius(q):
    out = []
    for t in _get(AUDIUS + "/tracks/search", query=q, app_name=AGENT.split("/")[0]).get("data") or []:
        if not t.get("id") or t.get("is_streamable") is False or t.get("is_stream_gated") or (t.get("access") or {}).get("stream") is False:
            continue                    # only for people who paid or follow
        out.append({"src": "audius", "name": _name((t.get("user") or {}).get("name"), t.get("title")), "seconds": seconds(t.get("duration")),
                    "url": "%s/tracks/%s/stream?app_name=%s" % (AUDIUS, urllib.parse.quote(str(t["id"]), safe=""), AGENT.split("/")[0])})
    return out


def _archive(q):
    words = " AND ".join(re.findall(r"\w+", q))
    if not words:
        return []
    got = _get(ARCHIVE + "/advancedsearch.php", q="(title:(%s) OR creator:(%s) OR subject:(%s)) AND mediatype:(audio OR etree) AND collection:(etree OR netlabels OR audio_music)"
               " AND NOT access-restricted-item:true" % (words, words, words), rows=MOST, output="json", **{"fl[]": ["identifier", "title", "creator", "date"], "sort[]": "downloads desc"})
    out = []
    for d in (got.get("response") or {}).get("docs") or []:
        who = d.get("creator")
        who = who[0] if isinstance(who, list) and who else who
        what = str(d.get("title") or d.get("identifier") or "")
        if d.get("identifier"):
            out.append({"src": "archive", "album": str(d["identifier"]), "name": _name("" if who and str(who).lower() in what.lower() else who, what), "more": str(d.get("date") or "")[:4]})
    return out


def album(identifier):
    """The songs of a recording on the Internet Archive."""
    if not re.match(r"^[\w.-]+$", str(identifier)):
        raise Problem("That is no recording of the Internet Archive.")
    try:
        got = _get("%s/metadata/%s" % (ARCHIVE, identifier))
    except (OSError, IOError, ValueError, http.client.HTTPException) as e:
        print("[music] archive: %s" % e)
        raise Problem("The Internet Archive doesn't answer.")
    best = {}
    for f in got.get("files") or []:
        name = str(f.get("name") or "")
        if not name.lower().endswith(".mp3") or f.get("private") in (True, "true"):
            continue
        key = re.sub(r"(?:_vbr|_64kb)?\.mp3$", "", name, flags=re.I)       # the same song in a smaller size
        if key not in best or best[key]["name"].lower().endswith("_64kb.mp3"):
            best[key] = f
    who = (got.get("metadata") or {}).get("creator")
    who = who[0] if isinstance(who, list) and who else who
    out = [{"src": "archive", "name": _name(who, f.get("title") or re.sub(r"[_ ]+", " ", key.split("/")[-1])), "seconds": seconds(f.get("length")),
            "url": "%s/download/%s/%s" % (ARCHIVE, identifier, urllib.parse.quote(f["name"]))} for key, f in sorted(best.items())]
    if not out:
        raise Problem("There is nothing in this recording that he can play.")
    return out[:ALBUM]


_LOOK = {"radio": _radio, "audius": _audius, "archive": _archive}


def search(src, q):
    """What there is for these words. Raises Problem."""
    q = " ".join(str(q or "").split())[:100]
    if src not in SOURCES:
        raise Problem("He doesn't know that source.")
    if not q:
        raise Problem("Type what he shall look for.")
    try:
        return _LOOK[src](q)[:MOST]
    except (OSError, IOError, ValueError, http.client.HTTPException, AttributeError, TypeError, KeyError) as e:
        print("[music] %s: %s" % (src, e))
        raise Problem("%s doesn't answer: %s" % (SOURCES[src][:1].upper() + SOURCES[src][1:], plain(e)))


def words(text):
    """For comparing names: "Don't Stop (Live)" has dont, stop and live."""
    return re.findall(r"\w+", str(text).lower().replace("'", "").replace(u"\u2019", ""))


def ranked(found, q):
    """(those that have all the words in their name, those with at least half of them, the others)"""
    want = set(words(q)) - {"the", "a", "by", "and", "of"} or set(words(q))
    out = ([], [], [])
    for f in found:
        n = len(want & set(words(f["name"])))
        out[0 if n == len(want) else 1 if n and n >= (len(want) + 1) // 2 else 2].append(f)
    return out


def plain(e):
    """What went wrong with a connection, in words for people."""
    text = "%s %s" % (type(e).__name__, e)
    code = getattr(e, "code", None)
    if code in (401, 403, 451):
        return "it doesn't let him listen"
    if code in (404, 410):
        return "it isn't there any more"
    if code:
        return "it has a problem of its own (%s)" % code
    if re.search(r"timed? ?out", text, re.I):
        return "it takes too long to answer"
    if re.search(r"ssl|certificate", text, re.I):
        return "no secure connection to it is possible"
    if re.search(r"getaddrinfo|resolution|Name or service|unreachable", text, re.I):
        return "it can't be found. Is he on the internet?"
    return "the connection doesn't work"
