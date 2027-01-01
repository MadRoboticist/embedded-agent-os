#!/usr/bin/env python3
"""voice_log.py: what he heard, what he made of it and what came of it. With a fake robot, voice and server, no microphone."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request

TMP = tempfile.mkdtemp(prefix="voicelog-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_TEST_NO_EXIT"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rest
import speech
import voice_log

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


def wait(test, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end and not test():
        time.sleep(0.02)
    return test()


# ---- the log itself
path = os.path.join(TMP, "a.jsonl")
log = voice_log.Log(path)
one = log.add("sent", "whiskey turn left", "turn left")
log.change(one, reply="Turning left.", took=0.4)
two = log.add("ignored", "nice weather", "nice weather")
check("newest first, and what he understood only if it differs", [r["id"] for r in log.rows()] == [two, one] and "said" not in log.rows()[0] and log.rows()[1]["said"] == "turn left")
check("nothing is written by the one who adds: it may be a stop", not os.path.exists(path))
log.flush()
log.change(one, result="canceled")
log.flush()
check("a restart keeps it, with the last change", voice_log.Log(path).rows() == log.rows() and log.rows()[1]["result"] == "canceled", log.rows())
with open(path, "a") as f:
    f.write('{"id": 9, "ti')
check("half a line after a hard switch-off does no harm", voice_log.Log(path).rows() == log.rows())
check("as text", "\"whiskey turn left\"  understood: \"turn left\"  -> canceled  he said: \"Turning left.\"" in log.text(), log.text())
for i in range(3000):
    log.add("ignored", "tv %d" % i)
    if i % 100 == 0:
        log.flush()
log.flush()
rows = log.rows()
check("a TV does not push out what was for him", len(rows) == voice_log.IGNORED + 1 and rows[-1]["id"] == one, len(rows))
for i in range(5000):
    log.change(log.add("sent", "x" * 5000), reply="y" * 5000)
    if i % 100 == 0:
        log.flush()
log.flush()
size = os.path.getsize(path)
check("it stays small however much is said", len(log.rows()) == voice_log.FOR_HIM + voice_log.IGNORED and size < 2500000, (len(log.rows()), size))
log.change(one, reply="late")
check("an answer to an entry that is gone does nothing", len(log.rows()) == voice_log.FOR_HIM + voice_log.IGNORED)
check("clear empties the file, too", log.clear()["ok"] and log.rows() == [] and os.path.getsize(path) == 0)
check("and the ids go on", log.add("name", "twisty") > 5000)
bad = voice_log.Log(os.path.join(TMP, "none", "x.jsonl"))
bad.add("sent", "hello")
check("a full or missing disk is told and nothing is lost", bad.flush() is False and "could not be saved" in bad.error and len(bad.rows()) == 1)
os.mkdir(os.path.join(TMP, "none"))
check("and it is written once that works again", bad.flush() and bad.error == "" and len(voice_log.Log(bad.path).rows()) == 1)


# ---- what the ear puts into it
class Robot(object):
    moving = False

    def others_moving(self):
        return None

    def agent_moving(self):
        return self.moving

    def stop_all(self):
        pass

    estop = stop_all


class Him(object):
    on, words = False, ""

    def speaking(self):
        return self.on

    busy = speaking

    def expects(self):
        return False

    def hush(self, why):
        pass

    warm = say = lambda self, *a: None


answers = {"turn left": {"reply": "Turning left for 2 seconds."}, "tell me a joke": {"canceled": True, "reply": ""}}


def send(text, heard, unnamed=False):
    if text == "what do you see":
        raise RuntimeError("the model is not loaded")
    return answers.get(text)


bot = Robot()
lis = speech.Listener(send, bot)
lis.voice = Him()
top = lambda: dict((k, v) for k, v in (lis.record.rows() or [{}])[0].items() if k not in ("id", "time", "took"))
for lane in (lis._out, lis._now):
    threading.Thread(target=lis._sender, args=(lane,), daemon=True).start()
lis.final("whiskey turn left")
check("heard, understood, answered", wait(lambda: "reply" in top()) and top() == {"result": "sent", "heard": "whiskey turn left", "said": "turn left", "reply": "Turning left for 2 seconds."}, top())
lis.final("twisty what do you see")
check("no answer, and why", wait(lambda: top()["result"] == "failed") and top()["error"] == "the model is not loaded" and lis.status()["result"] == "failed", top())
lis.final("twisty tell me a joke")
check("taken back", wait(lambda: top()["result"] == "canceled"), top())
lis.final("nice weather today")
check("ignored without his name", top() == {"result": "ignored", "heard": "nice weather today"}, top())
n = len(lis.record.rows())
lis.final("the")
lis.final("[unk]")
check("a door or a cough is not logged", len(lis.record.rows()) == n)
lis.final("twisty")
check("only his name", top()["result"] == "name")
lis._attention = 0
bot.moving = True
lis.partial("twisty stop")
lis.final("twisty stop")
check("a stop, once", top()["result"] == "stopped" and lis.record.rows()[1]["result"] == "name", lis.record.rows()[:2])
bot.moving = False
lis.chat = True
lis.final("drive forward")
check("chat mode: needs his name", top()["result"] == "needs name")
lis.chat = False
lis.voice.on, lis.voice.words = True, "once upon a time"
n = len(lis.record.rows())
lis._over_him(("final", "once upon a time", "", ""))
check("his own voice is not logged", len(lis.record.rows()) == n)
lis.voice.on, lis.voice._end, lis._waited = False, time.monotonic() - 3.5, (0.5, 0.0)
lis.final("upon a time")
check("how long after his own words", top()["result"] == "ignored" and 2.9 <= top()["since"] <= 3.3 and " s after he spoke]" in lis.record.text(), top())
lis.voice._end -= 60
lis.final("nice weather again")
check("not when that was long ago", "since" not in top(), top())
lis.voice.on = True
lis._over_him(("final", "whiskey drive forward", "", ""))
check("said over his voice, his name unclear", top() == {"result": "unsure", "heard": "whiskey drive forward"}, top())
lis._over_him(("partial", "once upon twisty stop"))
lis._over_him(("final", "once upon twisty stop", "", ""))
check("why he went quiet, once", top()["result"] == "quiet" and lis.record.rows()[1]["result"] == "unsure", lis.record.rows()[:2])
lis.voice.on = False
lis.auto = False
lis.final("twisty turn left")
item = lis.status()["item"]
check("checked first: it waits", top()["result"] == "check" and "entry" not in item, item)
lis.review({"what": "bad", "id": item["id"]})
check("and was thrown away", top()["result"] == "bad")
lis.final("twisty turn left")
lis.review({"what": "sent", "id": lis.status()["item"]["id"], "text": "turn right"})
check("or sent, corrected", top()["result"] == "sent by hand" and top()["said"] == "turn right", top())
lis.auto = True
asleep, rest.asleep = rest.asleep, lambda: True
n = len(lis.record.rows())
lis.final("we talk about private things")
check("asleep nothing is kept", len(lis.record.rows()) == n)
rest.asleep = asleep
for lane in (lis._out, lis._now):       # nobody answers now
    lis._quit.set()
time.sleep(0.7)
for i in range(5):
    lis.final("twisty tell me something new")
check("too much at once: the last one was not taken", top()["result"] == "busy" and lis.record.rows()[1]["result"] == "sent")
lis.final("twisty never mind")
check("never mind: those that waited are canceled", [r["result"] for r in lis.record.rows()[:6]] == ["canceled", "busy"] + ["canceled"] * 4, [r["result"] for r in lis.record.rows()[:6]])

# ---- on the page
import agent_server
speech.LISTENER = lis
srv = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=srv.serve_forever, daemon=True).start()
url = "http://127.0.0.1:%d/api/speech" % srv.server_address[1]
get = lambda: json.loads(urllib.request.urlopen(url + "/log").read().decode())
got = get()
check("the page gets it", got["ok"] and got["rows"] == lis.record.rows() and got["error"] == "")
check("with words for every result", all(r["result"] in got["words"] for r in got["rows"]))
r = urllib.request.urlopen(url + "/log?text")
check("and a text to download", "attachment" in r.headers["Content-Disposition"] and "Turning left for 2 seconds." in r.read().decode())
r = urllib.request.urlopen(urllib.request.Request(url, data=b'{"what": "clear log"}', headers={"Content-Type": "application/json"}))
check("clear", json.loads(r.read().decode())["ok"] and get()["rows"] == [])
speech.LISTENER = None
check("without speech it says so", get()["ok"] is False and get()["error"])

print("RESULT %d passed, %d failed" % (PASS, FAIL))
os._exit(1 if FAIL else 0)
