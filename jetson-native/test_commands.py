#!/usr/bin/env python3
"""The list of commands behind the "?" of the chat (robot_language.HELP): every phrase in it does what it says, and nothing that is hardwired is left out.
Python 3.6 compatible. Starts no server and moves nothing."""
import os
import re
import sys
import tempfile
import types

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import awareness
import chat_turns
import faces
import local_agent
import lookups
import people_track
import planner
import robot_language as rl
import simulator
import speech
import trt_detector

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


M = awareness.Awareness(None, lambda: None, None, None)
SENSORS = re.compile(re.search(r'^SENSORS = re\.compile\(r"(.*)", re\.I\)$', open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_server.py"), encoding="utf-8").read(), re.M).group(1), re.I)


def fill():
    M.m["things"] = []
    for name, side in (("couch", 0.5), ("table", -0.5), ("chair", 0.0)):
        M.correct({"action": "add", "name": name, "distance": 2.0, "bearing": side})


class People(object):
    """What faces.py answers, in short: which of its questions it takes this for."""
    def __new__(cls, text):
        p = object.__new__(faces.People)
        import threading
        one = types.SimpleNamespace(state="known", cam="front")
        p.set, p.lock, p.clock, p.asking, p.nets, p.note = {"on": True}, threading.RLock(), lambda: 0.0, None, object(), ""
        p.here, p._name, p.words = lambda: [one], lambda o: "Anna", lambda cam=None: "Anna" if cam else "Anna and Ben"
        p._told = lambda name, open_: "told " + name
        return p.chat(text)


def meaning(title, say):
    """What he takes these words for, in the order of agent_server.py. The same for two phrases that do the same."""
    if title == "While he talks":
        return "quiet" if speech._QUIET.match(say) else None
    if title == "While he is thinking or asking":
        t = chat_turns.correction(say)
        return ("instead", t) if t else ("no",) if t == "" or rl.answer(say) is False else ("yes",) if rl.answer(say) else None
    p = agent_router.slash_provider(say)
    if p:
        return "api"
    c = rl.parse(say)
    if c and c["cmd"] == "plan":
        return "plan", [tuple(s[k] for k in ("forward", "turn", "left", "right", "seconds", "dial", "creep")) for s in c["steps"]]
    if c and c["cmd"] == "until":
        return c["cmd"], c["do"], c["see"]
    if c and c["cmd"] not in ("ask", "refuse"):
        return c
    if planner.destination(say):
        return "go to", planner.destination(say)
    if c:
        return None
    f = people_track.Follow(None, None, None, None, lambda name: None)
    f.on = say != "follow me" and not say.endswith(" follow me")
    if re.search("8 feet (behind me|away)|closer|farther", say):              # said while he drives after somebody
        f.track = people_track.Track(people_track.Look([0, 0, 1, 1], (0.0, 2.0)), (0.0, 2.0), 0.0)
        f.driver = types.SimpleNamespace(keep=2.0, drives=lambda: True, stop=lambda: None)
    got = f.chat(say)
    if got:
        return "follow", got, f.on
    got = People(say)
    if got:
        return "people", got
    fill()
    got = M.chat(say)
    if got:
        return "map", got
    if SENSORS.match(say):
        return "sensors"
    asks = re.match(r"(?:set|start|remind)", say)
    lookups._SET[0] = {"web": True, "home": None, "timers": [] if asks else [{"at": 4e9, "long": 60, "what": ""}]}
    got, how = lookups.chat(say)
    if got:
        return how, re.sub(r"[\d,]+ (?:hour|minute|second)s?", "", got) if how == "his timers" and not asks else got
    got = local_agent.detect_direct_command(say)
    if got:
        return got["tool"], got["args"].get("topic", got["args"].get("query")), got["args"].get("include_images")
    if trt_detector.is_clear_overlay(say):
        return "clear"
    if local_agent.wants_zoom_inspect(say):
        return "zoom"
    if trt_detector.wants_all_objects(say):
        return "all"
    if re.search(r"\bhow many\b|\bcount the\b", say):
        return "count" if trt_detector.wants_spatial(say) else None
    return "overlay" if trt_detector.wants_overlay(say) else None


def web(url, **query):
    """What the internet would say, in short."""
    if "geocoding" in url:
        return {"results": [{"name": "Wichita", "admin1": "Kansas", "country_code": "US", "latitude": 37.7, "longitude": -97.3}]}
    return {"query": {"pages": {"1": {"index": 1, "title": "Nikola Tesla", "extract": "Nikola Tesla was an engineer. He was born in 1856."}}}}


lookups._get = web
rows = [(g["title"], r) for g in rl.HELP for r in g["rows"]]
phrase = lambda s: rl.TAKE[0] if s == "TAKE" else s
known = dict((phrase(r[0]), meaning(t, phrase(r[0]))) for t, r in rows)
check("he understands every command in the list", all(known.values()), [k for k, v in known.items() if not v])
wrong = [(r[0], o, known[phrase(r[0])], meaning(t, o)) for t, r in rows for o in (r[2] if len(r) > 2 else []) if meaning(t, o) != known[phrase(r[0])]]
check("and every other way to say it does the same", not wrong, wrong)
all_ = [phrase(s) for t, r in rows for s in [r[0]] + (r[2] if len(r) > 2 else [])]
check("none is in it twice", len(set(all_)) == len(all_), sorted(s for s in set(all_) if all_.count(s) > 1))
check("each has a line on what it does, or tells it by itself", all(len(r) in (2, 3) and isinstance(r[1], str) for _, r in rows))
music_ = [phrase(s) for t, r in rows for s in [r[0]] + (r[2] if len(r) > 2 else []) if t == "Music"] + ["what is this song", "who sings this song", "what song was that", "who is playing now", "what is the name of this song"]
taken = [s for s in music_ if lookups.chat(s)[0]]
check("looking things up takes no question about his music", not taken, taken)
facts_ = [s for t, r in rows for s in [r[0]] + (r[2] if len(r) > 2 else []) if t == "Looking things up"] + ["who was Johann Strauss", "what is jazz", "look up the Grateful Dead", "what is the weather in Denver", "remind me in 5 minutes to turn off the music"]
taken = [s for s in facts_ if rl.parse(s)]
check("and his music takes nothing that he looks up", not taken, taken)
check("no category twice", len(set(g["title"] for g in rl.HELP)) == len(rl.HELP))

# Nothing left out: every kind of command that parse() can return, and every switch of the others
src = open(rl.__file__, encoding="utf-8").read()
kinds = set(re.findall(r'"cmd": "(\w+)"', src[src.index("\ndef parse("):])) | set(re.findall(r'"cmd": "(\w+)"', src[:src.index("\nHELP = [")]))
have = [rl.parse(phrase(r[0])) or {} for _, r in rows]
check("every kind of command for the base is in it", kinds - {"ask", "refuse"} == set(c["cmd"] for c in have if c) - {"ask", "refuse"}, (kinds, set(c.get("cmd") for c in have)))
check("every way to sleep, wake and switch off", set(w for w, _ in rl._POWER) == set(c["what"] for c in have if c.get("cmd") == "power"))
slashes = set(re.findall(r'\^(?:\(\?:)?(/\w+)', open(local_agent.__file__, encoding="utf-8").read())) | set(agent_router.SLASH_COMMANDS) | {"/zoom"}
check("every slash command", slashes == set(s.split(" ")[0] for s in all_ if s.startswith("/")), slashes)
check("typed only: the ones with a slash", all(bool(g.get("typed")) == g["rows"][0][0].startswith("/") for g in rl.HELP))
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
