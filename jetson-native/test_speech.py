#!/usr/bin/env python3
"""speech.py with a fake microphone and recognizer. With the Vosk model installed it also
transcribes synthetic speech (needs espeak-ng and sox)."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="speech-")
MODEL = os.environ.pop("AGENT_STT_MODEL", None)
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ.pop("AGENT_MIC", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import robot_language
import speech

REAL = speech.Recognizer

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


def wait(test, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.02)
    return False


# ---- finding the microphone
proc = os.path.join(TMP, "asound")


def card(num, name, usb=True, capture=True):
    d = os.path.join(proc, "card%d" % num)
    pcm = os.path.join(d, "pcm0c" if capture else "pcm0p")
    os.makedirs(pcm)
    open(os.path.join(pcm, "info"), "w").write("card: %d\ndevice: 0\nname: %s\n" % (num, name))
    open(os.path.join(d, "id"), "w").write("X\n")
    if usb:
        open(os.path.join(d, "usbid"), "w").write("0d8c:0014\n")


os.makedirs(proc)
check("no sound cards", speech.find_mic(proc) is None)
card(0, "tegra-dlink-0", usb=False)
card(1, "USB Speaker", capture=False)
check("built-in audio and speakers are not microphones", speech.find_mic(proc) is None)
card(2, "HD Webcam C270")
check("a camera microphone will do", speech.find_mic(proc) == ("plughw:2,0", "HD Webcam C270"))
card(3, "USB Audio")
check("a sound card is preferred", speech.find_mic(proc) == ("plughw:3,0", "USB Audio"))


# ---- who is being talked to
class Robot(object):
    def __init__(self):
        self.moving, self.others, self.calls = False, None, []

    def others_moving(self):
        return self.others

    def agent_moving(self):
        return self.moving

    def stop_all(self):
        self.calls.append("halt")

    def estop(self):
        self.calls.append("estop")


bot, waiting = Robot(), [False]
new = lambda send=lambda t, heard: None: speech.Listener(send, bot, lambda: waiting[0])
lis = new()
check("acts at once by default", lis.auto)


def say(*text):
    got = lis.final(*text)
    while not lis._out.empty():
        lis._out.get()
    while not lis._now.empty():
        lis._now.get()
    return got


for t, want in (("twisty drive forward for two seconds", "drive forward for 2 seconds"),
                ("hey twisty what do you see", "what do you see"), ("drive forward", None), ("the", None), ("", None),
                ("stop", None), ("go", None), ("twisted sister", None)):
    check("heard: %r" % t, say(t) == want)

def last():
    s = lis.status()
    return s["result"], s["heard"]


say("nice weather today")
check("the page can tell that a sentence was ignored", last() == ("ignored", "nice weather today") and lis.status()["ago"] < 5)
say("twisty")
check("and that he waits for the rest", last()[0] == "name")
say("turn left")
check("and that it was sent", last() == ("sent", "turn left"))
for t, want in (("whiskey lower your left arm", "lower your left arm"), ("twisted what do you see", "what do you see"),
                ("whiskey reverse", "reverse"), ("whiskey bottle", None), ("misty turn left", "turn left"),
                ("twenty turn left", None), ("this is the best pizza", None), ("first turn left", None),
                ("here twisty drive forward for four seconds", "drive forward for 4 seconds"),
                ("i was thinking that twisty should tell me a joke", "should tell me a joke"),
                ("so i said hey twisty turn left", "turn left"), ("we drank a lot of whiskey in the old bar", None),
                ("here twisty", None), ("here we drive forward", None),
                ("don't let twisty drive forward", "don't let twisty drive forward"),
                ("why did twisty turn left", "why did twisty turn left")):
    lis._attention = 0
    check("name in: %r" % t, say(t) == want, lis.status())
    lis._attention = 0
check("questions and don'ts about him are no commands", not any(
    robot_language.parse(t) and robot_language.parse(t)["cmd"] == "plan" for t in ("don't let twisty drive forward", "why did twisty turn left")))
check("in mid sentence a sound-alike needs the second pass",
      say("we want whiskey to tell a joke", "[unk] twisty [unk]", "to tell a joke") == "to tell a joke")
for wake, near, far in (("jarvis", "service turn left", "just turn left"), ("rosie", "rosy turn left", "really turn left"),
                        ("computer", "commuter turn left", "come turn left"), ("hey robot", "hey robert turn left", "hey there turn left")):
    lis._use_wake(wake)
    check("other wake word: %s" % wake, say(near) == "turn left" and say(far) is None and say("ok %s turn left" % wake) == "turn left")
lis._use_wake("twisty")
say("bamboo lower your left arm")
check("unknown name is ignored", last()[0] == "ignored")
check("teaching it saves it and acts on the sentence", lis.teach_name()["ok"] and last() == ("sent", "lower your left arm")
      and not lis._now.empty() and say("bamboo what do you see") == "what do you see" and say("bagel what do you see") is None)
check("it is remembered", new().names == {"twisty": ["bamboo"]} and new()._find("bamboo turn left")[1] == "turn left")
say("the first thing we do")
check("too common is refused", "too common" in lis.teach_name()["error"] and lis.names["twisty"] == ["bamboo"])
lis.names = {}
bot.moving = True
say("whiskey stop")
check("whiskey, stop: stops too", bot.calls == ["halt"], bot.calls)
bot.moving, bot.calls = False, []
for t, want in (("hi twisty", "hi"), ("hello twisty", "hello"), ("good morning twisty", "good morning"), ("good afternoon twisty", "good afternoon"),
                ("good evening twisty", "good evening"), ("good night twisty", "good night"), ("hey there twisty", "hey there"), ("oh hi twisty", "hi"),
                ("high twisty", "hi"), ("hello good morning twisty", "hello good morning"), ("hi twisty how are you", "how are you"),
                ("how are you twisty", "how are you"), ("thank you twisty", "thank you"), ("bye twisty", "bye"),
                ("hi twisty turn left", "turn left"), ("hey twisty", None), ("she said hi twisty", None), ("i love twisty", None),
                ("hi", None), ("good morning", None), ("hi whiskey", None), ("good morning misty", None), ("hi there", None)):
    lis._attention = 0
    check("greeting: %r" % t, say(t) == want, lis.status())
for text, com, want in (("hi whiskey", "[unk] twisty", "hi"), ("good morning was he", "[unk] twisty", "good morning"), ("hi was he", "[unk] twisty", "hi"),
                        ("we like was he", "[unk] twisty", None), ("good morning everybody", "[unk]", None)):
    lis._attention = 0
    check("greeting, his name by the second pass: %r" % text, say(text, com) == want, lis.status())
lis._attention = 0
check("what he is to do may follow the greeting", say("hi twisty") == "hi" and say("turn left") == "turn left" and say("turn left") is None)
bot.moving = True
say("hi twisty")
check("a greeting doesn't stop him", bot.calls == [], bot.calls)
say("hi twisty stop")
check("hi twisty, stop: stops", bot.calls == ["halt"], bot.calls)
bot.moving, bot.calls = False, []
check("name first, then the command", say("twisty") is None and say("turn left") == "turn left" and say("turn left") is None)
say("twisty")
lis._attention = time.monotonic() - 1
check("attention runs out", say("turn left") is None)
waiting[0] = True
check("go answers a waiting plan, other talk does not", say("go") == "go" and say("nice weather") is None)
waiting[0] = False
bot.moving = True
lis.partial("oh no stop")
say("stop")
say("please stop that twisty")
check("stop without the wake word before it does nothing", bot.calls == [], bot.calls)
lis.partial("twisty sto")
check("half a word does nothing", bot.calls == [])
lis.partial("no twisty stop")
lis.partial("no twisty stop now")
check("Twisty stop acts in mid sentence, once", bot.calls == ["halt"] and say("no twisty stop now") is None and bot.calls == ["halt"])
say("twisty stop")
check("the next one works too", bot.calls == ["halt", "halt"])
say("which the stop", "twisty stop", "stop")
check("also when only the command pass heard the name", bot.calls == ["halt"] * 3)
say("twisty")
say("stop")
check("Twisty, pause, stop", bot.calls == ["halt"] * 4)
bot.moving, bot.others, bot.calls = False, "joy", []
new_ = new()
new_.partial("twisty stop")
check("Twisty stop also acts when the joystick is what moves him", bot.calls == ["halt"], bot.calls)
new_ = new()
new_.partial("stop")
check("but not without his name", bot.calls == ["halt"], bot.calls)
bot.moving, bot.others, bot.calls = True, None, ["halt"] * 4
lis._attention = 0
bot.moving, bot.calls = False, []
say("they should stop that")
check("stop in conversation does nothing at rest", bot.calls == [])
say("emergency stop")
check("emergency stop needs no name", bot.calls == ["estop"])
say("twisty clear the emergency stop")
check("those words never clear one", bot.calls == ["estop"] * 2)
check("all clear", say("twisty all clear") == "all clear" and say("all clear") is None and bot.calls == ["estop"] * 2)
for t in ("drive forward at fifty percent for one and a half seconds", "turn left for two seconds", "back up slowly",
          "set your speed to eight", "raise your left arm", "test your wheels", "drive forward at half speed"):
    check("a command once spoken: %s" % t, (robot_language.parse(speech.tidy(t)) or {}).get("cmd") in ("plan", "speed"))


# ---- two passes
for a, want in ((("which the drive for were", "twisty drive forward for two seconds", "drive for were"), "drive forward for 2 seconds"),
                (("which the what do you see", "twisty [unk] you", "what do you see"), "what do you see"),
                (("twisty what do you see", "twisty [unk]", "what do you see"), "what do you see"),
                (("twisty tell me a joke", "twisty turn left", "tell me a joke"), "turn left"),
                (("nice weather today", "[unk]", ""), None), (("we drive forward", "drive forward", ""), None)):
    check("two passes: %s" % (a,), say(*a) == want)

# ---- the text box
lis.auto = False
sent = []
check("waits in the text box", say("twisty turn lift") == "turn lift" and lis.status()["item"]["text"] == "turn lift")
item = lis.status()["item"]["id"]
check("a stale page is refused", not lis.review({"what": "sent", "id": item - 1})["ok"])
check("a correction is remembered", lis.review({"what": "fix", "id": item, "text": "turn left"})["ok"]
      and lis.status()["item"] is None and say("twisty turn lift") == "turn left" and new().fixes == {"turn lift": "turn left"})
check("the page can show what he really heard", lis.status()["item"]["heard"] == "turn lift")
item = lis.status()["item"]["id"]
check("a changed mind is not a correction", lis.review({"what": "sent", "id": item, "text": "back up"})["ok"]
      and say("twisty turn lift") == "turn left")
check("wrong clears it", lis.review({"what": "bad", "id": lis.status()["item"]["id"]})["ok"] and lis.status()["item"] is None)
log = [json.loads(l) for l in open(speech.LOG)][-3:]
check("all of it is logged", [r["what"] for r in log] == ["fix", "sent", "bad"] and log[0]["heard"] == "turn lift", log)
check("wake word can change", lis.configure({"wake": " Rosie! "})["ok"] and say("rosie turn left") == "turn left"
      and say("twisty turn left") is None and new().wake == "rosie")
check("bad wake words are refused", not lis.configure({"wake": "a"})["ok"] and not lis.configure({"wake": "1 2"})["ok"] and lis.wake == "rosie")
lis.configure({"wake": "twisty"})
cmd = lambda t: (speech.robot_language.parse(t) or {}).get("cmd")
check("the control phrase can change", lis.configure({"take": " Over to you! "})["ok"] and cmd("over to you") == "take" and lis.status()["take"] == "over to you"
      and cmd("take control") == "take" and cmd("over to him") is None)
check("it is kept over a restart", speech.Listener(lambda a, b: None) and speech.robot_language.TAKE[0] == "over to you")
bad = ["stop", "turn left", "go", "e-stop", "raise your arm", "never mind", "resume", "release", "", "one two three four five"]
check("phrases that mean something else are refused", not any(lis.configure({"take": t})["ok"] for t in bad) and cmd("over to you") == "take")
lis._knows = lambda w: w != "xyzzy"
check("so are words the model can't hear", "xyzzy" in lis.configure({"take": "xyzzy now"})["error"])
lis._knows = None
lis.configure({"take": "take control"})
check("the old phrase is gone after a change", cmd("over to you") is None)
for phrase in ("take control", "engage"):
    lis.configure({"take": phrase})
    lis._attention = 0
    check("%s: alone it does nothing" % phrase, say(phrase) is None and say("please %s" % phrase) is None and lis._out.empty())
    check("%s: nor inside other talk" % phrase, say("he should %s of it" % phrase) is None and cmd("they should %s of it" % phrase) is None
          and cmd("%s of the situation" % phrase) is None)
    check("%s: nor before his name" % phrase, say("%s twisty" % phrase) is None)
    lis._attention = 0
    check("%s: his name, then the phrase" % phrase, say("twisty %s" % phrase) == phrase and cmd(phrase) == "take")
    check("%s: it does not stay open afterwards" % phrase, say(phrase) is None)
lis.configure({"take": "take control"})
while not lis._out.empty():
    lis._out.get_nowait()

# ---- a cough, or "huh": Vosk makes such words of noise
lis = new()
lis.auto = True
for opens in ("twisty", "hello twisty", "twisty the", "twisty huh"):
    for t in ("huh", "uh", "hm", "um the", "[unk]"):
        lis._attention = 0
        say(opens)
        check("%r, then %r is nothing he answers" % (opens, t), lis._attention > time.monotonic() and say(t) is None and last()[0] == "noise", last())
    check("%r: he goes on waiting for the rest" % opens, say("what time is it") == "what time is it")
lis._attention = 0
check("his name and a noise only call him", say("twisty the") is None and last()[0] == "name", last())
for t in ("huh", "hmm", "um"):
    lis._attention = 0
    check("with his name %r gets the answer that he didn't catch it" % t, say("twisty " + t) == t and speech.training_sets.small_answer(t) == speech.training_sets.SAY_AGAIN, last())
    lis._attention = 0
    check("and without it nothing", say(t) is None and last()[0] == "ignored", last())
check("a greeting with one is still a greeting", say("hi twisty uh") == "hi")
for t in ("yes", "no", "yeah", "okay", "why", "help"):
    lis._attention = 0
    say("twisty")
    check("%r is an answer" % t, say(t) == t, last())
say("twisty")
check("the command pass may know better", say("huh", "turn left") == "turn left")
bot.moving, bot.calls = True, []
say("twisty")
say("uh stop")
check("and a stop with one stops him", len(bot.calls) == 1, bot.calls)
bot.moving, bot.calls, lis._attention = False, [], 0

# ---- chat mode
lis = new()
lis.auto = True
lis._attention = 0
check("chat mode is off at first, and needs his name to begin", not lis.chat and say("chat mode") is None and say("what time is it") is None)
check("Twisty, chat mode", say("twisty chat mode") == "chat mode" and cmd("chat mode") == "chat" and "on" in lis.chat_mode(True))
check("then he needs no name", say("what do you see") == "what do you see" and say("tell me a joke") == "tell me a joke" and last()[0] == "sent")
lis.final("how are you today")
check("it is marked as said without his name", lis._out.get_nowait()[2] is True)
lis.final("twisty how are you today")
check("and not if his name was said", lis._out.get_nowait()[2] is False)
for t in ("drive forward", "turn left for two seconds", "go to the couch", "raise your left arm", "take control", "all clear", "shut down", "go to sleep", "look around", "resume",
          "set your speed to eight", "turn right until you see a motorcycle", "learn about cats", "forget the couch", "please drive forward", "chat mode"):
    check("needs his name all the same: %s" % t, say(t) is None and last()[0] == "needs name", last())
    check("and works with it: %s" % t, say("twisty " + t) is not None)
check("noise is dropped", all(say(t) is None for t in ("huh", "the", "uh yeah", "oh well", "chair")) and say("hello") == "hello")
bot.moving, bot.calls = True, []
lis.partial("oh no stop")
say("stop")
check("chat mode or not, stop alone does nothing", bot.calls == [] and last()[0] == "needs name", (bot.calls, last()))
for t in ("twisty drive forward and stop when you see a chair", "twisty don't stop", "twisty halt", "twisty freeze", "twisty whoa", "e stop", "we stop here"):
    lis.partial(t)
    lis._acted = False
    check("no stop: %s" % t, bot.calls == [], bot.calls)
for t in ("twisty stop", "twisty uh stop", "twisty stop right there"):
    bot.calls = []
    lis.partial(t)
    lis._acted = False
    check("a stop: %s" % t, bot.calls == ["halt"], bot.calls)
bot.calls = []
lis.partial("emergency stop")
lis._acted = False
check("emergency stop without his name", bot.calls == ["estop"], bot.calls)
bot.moving, bot.calls = False, []
class Mouth(object):
    words, _end, said, talks = "i see a motorcycle and a red cart", 0.0, [], False
    speaking = lambda self: self.talks
    expects = lambda self: False
    warm = lambda self: None
    def say(self, text, **how):
        self.said.append(text)
lis.voice = Mouth()
lis.voice._end = time.monotonic()
check("his own echo is not an answer", say("a red cart") is None and say("what else do you see") is not None)
lis.voice._end -= 10
check("later the same words count", say("a red cart") == "a red cart")
lis.voice.talks = bot.moving = True
lis.partial("i will stop at the door")
check("his own stop does not stop him", bot.calls == [])
lis.voice.talks = bot.moving = False
lis._chat_watch(time.monotonic() + speech.CHAT_S - 5)
check("it stays on for a while", lis.chat)
lis._chat_watch(time.monotonic() + speech.CHAT_S + 5)
check("and ends when nobody talks to him", not lis.chat and "off" in lis.voice.said[-1] and say("what do you see") is None)
lis.chat_mode(True)
check("chat mode off needs no name", say("chat mode off") == "chat mode off" and lis.chat and "off" in lis.chat_mode(False) and not lis.status()["chat"])
lis.chat_mode(True)
check("also when only the command pass got it", say("chat mowed off", "chat mode off", "") == "chat mode off")
speech.rest.sleep()
check("asleep there is none", say("what do you see") is None and not lis.chat)
speech.rest.wake()
check("and not after he woke up", say("what do you see") is None)
lis.configure({"chat": True})
check("from the page too", lis.status()["chat"] and lis.configure({"chat": False})["ok"] and not lis.chat)
sent_ = []
lis._send = lambda text, heard, unnamed=False: sent_.append((text, unnamed))
threading.Thread(target=lambda: lis._sender(lis._out), daemon=True).start()
lis.chat_mode(True)
lis.final("tell me a joke")
end = time.monotonic() + 3
while not sent_ and time.monotonic() < end:
    time.sleep(0.05)
check("the mark goes along", sent_ == [("tell me a joke", True)], sent_)
lis.stop()

# ---- plugging in and out
class Fake(object):
    script = []

    def __init__(self, wake, extra):
        loads.append(wake)
        if wake == "xyzzy":
            raise ValueError("The speech model does not know the word")

    def reset(self):
        pass

    def feed(self, data):
        time.sleep(0.01)
        return ("final", self.script.pop(0), "", "") if self.script else ("partial", "")


here, loads, sent = [None], [], []
speech.SCAN_S = 0.1
speech.RETRY_S = 0.1
speech.find_mic = lambda: here[0]
speech.open_mic = lambda dev: subprocess.Popen(["cat", dev], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
# A Vosk that crashes when it is loaded must not take the agent down.
CRASH = os.path.join(TMP, "crash")
os.makedirs(CRASH, exist_ok=True)
old_path = os.environ.get("PYTHONPATH")
for body, kind, name in (("import os, signal\nos.kill(os.getpid(), signal.SIGSEGV)\n", RuntimeError, "a crash of Vosk is caught and named"),
                         ("raise OSError('undefined symbol: x')\n", ImportError, "a library that does not load is named")):
    with open(os.path.join(CRASH, "vosk.py"), "w") as f:
        f.write(body)
    os.environ["PYTHONPATH"] = CRASH + (os.pathsep + old_path if old_path else "")
    try:
        REAL("twisty")
        got = None
    except Exception as e:
        got = e
    check(name, type(got) is kind and "setup_speech.sh" in str(got), repr(got))
os.environ.pop("PYTHONPATH")
if old_path is not None:
    os.environ["PYTHONPATH"] = old_path

# ---- a slow answer must not delay a robot command said after it
slow, done = threading.Event(), []


def answers(text, heard):
    if "see" in text:
        slow.wait(5)
    if "joke" in text:
        raise RuntimeError("no model")
    done.append(text)


# ---- what he really took it for, from his log: (the open vocabulary, the pass with his name and orders, what follows his name, what goes on, whether he asks first)
for heard_, orders, rest_, goes, asks in (
        ("to see you doing", "twisty reboot", "you doing", "reboot", True), ("twisty do", "twisty reboot", "do", "reboot", True),
        ("twisty reboot", "twisty reboot", "reboot", "reboot", False), ("whiskey restart", "twisty restart", "restart", "restart", False),
        ("i be to", "twisty turn left", "be to", "turn left", True), ("hostility", "twisty shut down", "", "shut down", True),
        ("to has the time left", "twisty turn left", "time left", "turn left", False), ("twisty ten less", "twisty turn left", "ten less", "turn left", False),
        ("speaker tournament for four seconds", "twisty turn left for four seconds", "tournament for four seconds", "turn left for 4 seconds", False),
        ("twas the backup for two seconds", "twisty back up for two seconds", "the backup for two seconds", "back up for 2 seconds", False),
        ("hi the", "hi twisty", "", "hi", False), ("your twist", "hello twisty", "", "hello", False), ("electricity", "good morning twisty", "", "good morning", False)):
    l = new()
    l.auto = True
    l.final(heard_, orders, rest_)
    got = [q.get()[:5] for q in (l._out, l._now) if not q.empty()]
    check("\"%s\" is \"%s\"%s" % (heard_, goes, ", and he asks first" if asks else ""), len(got) == 1 and got[0][0] == goes and got[0][4] is asks, got)
l = new()
l.auto, bot.moving, bot.calls = True, True, []
l.final("to see it", "twisty stop", "it")
check("a stop is never asked about", bot.calls == ["halt"] and l._now.empty() and l._out.empty(), bot.calls)
bot.moving, bot.calls = False, []


# ---- his own words, sound that waits, and the better ear
class Said(Mouth):
    words = "i see a motorcycle and a red tool cart in front of me"
echo = new(lambda text, heard: None)
echo.voice, echo.chat = Said(), True
echo.voice._end = time.monotonic()
check("his own words are known again, also if some of them are wrong", echo.final("i sea a motorcycle and the red tool cart") is None and echo.result == "noise")
check("not somebody else's", echo.final("what is behind the red tool cart then") is not None)
check("nor what has his name", echo.final("twisty what is the motorcycle in front of me") is not None)
echo.voice.spoke_at = lambda at, tail=True: at < 100.0
echo._at = 99.0
check("sound from when he spoke is his, however late it is", echo._own_voice())
echo._at = 101.0
check("and what came after is not", not echo._own_voice())
echo.chat, echo._at = False, None


# ---- he hears himself, also late: what his own voice says must never come back as a message
class OwnVoice(Mouth):
    """Speaks from a to b, by the clock of the sound."""
    words, a, b = "", 0.0, 0.0
    def spoke_at(self, at, tail=True):
        return self.a <= at < self.b + (0.7 if tail else 0.0)
    def expects(self):
        return self.asks
    def hush(self, why=""):
        self.b = self._end = min(self.b, self.now)
    asks, now = False, 0.0


class Script(object):
    """A recognizer that hears what it is told to."""
    ear, deaf, quiet_s = None, False, 0.0
    def __init__(self):
        self.next = ("partial", "")
    def reset(self):
        pass
    def stop_words(self, data, begin=False):
        return ""
    def feed(self, data):
        got, self.next = self.next, ("partial", "")
        return got


def scene(own, heard, opens=None, delay=0.0, wait=False, chat=False, asks=False):
    """opens: what somebody says before he answers, who then speaks for 4 s. heard: [(seconds after he began, what is heard)].
    delay: so late the recognizer gets to all sound. Returns what came through of heard."""
    l, r, out = new(), Script(), []
    l._waiting = lambda: wait
    l.auto, l.voice, l.chat = True, OwnVoice(), chat
    l._chat_at = time.monotonic()       # as chat_mode() does: else it is over at once on a computer that has run for long
    t = time.monotonic() - delay
    l.voice.words, l.voice.a, l.voice.b, l.voice._end, l.voice.asks = own, t, t + 4.0, t + 4.0, asks
    come = {} if not opens else {-5: ("final", opens, "", "")}
    for at, text in heard:
        come[int(round(at * 10))] = text if isinstance(text, tuple) else ("partial", text)
        if not isinstance(text, tuple):
            come[int(round(at * 10)) + 3] = ("final", text, "", "")
    for n in range(-6, max(come) + 2):          # a tenth of a second at a time, also where nobody says anything
        r.next, l.voice.now = come.get(n, ("partial", "")), t + n / 10.0
        l._chunk(b"\1\1" * 1600, r, t + n / 10.0)
        if n == -5:
            while not l._out.empty():
                l._out.get()
    for lane in (l._out, l._now):
        while not lane.empty():
            out.append(lane.get()[0])
    return out


OWN = "where is my map why are you not able to explore on your own this might be useful for them"
BEFORE = [None, "twisty", "hello twisty"]
for late in (0.0, 20.0):                # seconds the recognizer is behind
    for chat in (False, True):
        got = [(o, at, w) for o in BEFORE for at in (1.0, 3.9, 4.3, 5.0, 6.0) for w in ("my map", "explorer", "for them", "map", "for then")
               if scene(OWN, [(at, w)], o, late, chat=chat)]
        check("scraps of his own voice, %d s late%s" % (late, ", chat mode" if chat else ""), not got, got)
got = [h for h in ("twisty map", "twisty for them", "where is twisty map") if scene(OWN, [(2.0, h)])]
check("his name over his voice and then his own words: he waits for the rest", not got, got)
check("and takes it", scene(OWN, [(2.0, "twisty map"), (4.5, "what time is it")]) == ["what time is it"])
check("but not himself", not scene(OWN, [(2.0, "twisty"), (3.5, "my map")]))
for w in ("yes", "no", "go", "cancel"):
    check("an answer right after he spoke: " + w, scene("say yes or go to do it no or cancel to leave it", [(4.9, w)], wait=True) == [w])
check("his name right after he spoke", scene(OWN, [(4.9, "twisty where is the map")]) == ["where is the map"] and scene(OWN, [(4.9, "twisty map")]) == ["map"])
check("and over his voice", scene(OWN, [(2.0, "twisty turn left")]) == ["turn left"])
check("and an order in his own words", scene("shall i turn left", [(2.0, "twisty turn left")]) == ["turn left"])
got = [w for w in ("what time", "how far", "good morning", "thanks", "really", "tell me", "who me", "not now", "how come") if not scene(OWN, [(5.0, w)], chat=True)]
check("somebody else's short words in chat mode", not got, got)
for at, heard in ((2.0, "twisty stop"), (4.3, "twisty stop"), (4.9, "twisty stop"), (4.9, "emergency stop")):
    bot.moving, bot.calls = True, []
    scene("i will stop at the map", [(at, heard)])
    check("%s, %.1f s after he began to say that himself" % (heard, at), bot.calls == ["estop" if "emergency" in heard else "halt"], bot.calls)
bot.moving, bot.calls = False, []


class Stream(object):
    def __init__(self, n):
        self.n, self.stop = n, threading.Event()
    def read(self, size):
        if self.n == 0:
            return b""
        self.n -= 1
        return bytes([self.n % 256]) * size
seen = []
tape = speech.Tape(Stream(5), lambda data, at: seen.append(data[0]))
time.sleep(0.2)
got = [tape.next(0.1) for _ in range(6)]
check("no sound is lost while he thinks", [g[0][0] for g in got[:5]] == [4, 3, 2, 1, 0] == seen and got[5] is None and tape.lost == 0, got[5])
tape = speech.Tape(Stream(130))
time.sleep(0.3)
check("what waits too long is dropped, the oldest first, and counted", abs(tape.lost - 3.0) < 0.01 and tape.next(0.1)[0][0] == 99, tape.lost)

# ---- the sound stays away for some seconds, and comes back from the same program
def paused(first, gap_s, script="import sys, time\nn = 0\nwhile True:\n    sys.stdout.buffer.write(bytes(3200)); sys.stdout.buffer.flush()\n    n += 1\n    time.sleep(%r if n == 3 and sys.argv[1] == '1' else 0.05)"):
    return subprocess.Popen([sys.executable, "-c", script % gap_s, "1" if first else "0"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class Counts(object):
    ear, deaf, fed, quiet_s = None, False, 0, 0.0
    def reset(self):
        pass
    def feed(self, data):
        self.fed += 1
        return "partial", ""
opened, old = [], (speech.open_mic, speech.Recognizer, speech.find_mic, speech.SCAN_S, speech.NO_SOUND_S, speech.os.path.isdir, speech.mics)
counts = Counts()
def open_paused(device):
    opened.append(paused(not opened, 4.0))
    return opened[-1]
speech.open_mic, speech.Recognizer, speech.find_mic, speech.mics = open_paused, (lambda *a: counts), (lambda root="": ("plughw:1,0", "Mic")), (lambda root="": [("plughw:1,0", "Mic")])
speech.SCAN_S, speech.NO_SOUND_S, speech.os.path.isdir = 0.3, 1.0, lambda path: True
l = speech.Listener(lambda text, heard: None, bot, lambda: False)
l.on, l.volume = True, None
l.start()
end = time.monotonic() + 8
while time.monotonic() < end and counts.fed < 15:
    time.sleep(0.05)
check("the microphone sends nothing for a while: he opens it again and listens on", counts.fed >= 15 and len(opened) == 2 and opened[0].poll() is not None, (counts.fed, len(opened)))
l.stop()
check("and says so meanwhile", "no sound for" in speech.mic_trouble(speech.NO_SOUND))
for p in opened:
    p.kill() if p.poll() is None else None
speech.open_mic, speech.Recognizer, speech.find_mic, speech.SCAN_S, speech.NO_SOUND_S, speech.os.path.isdir, speech.mics = old


late = new(lambda text, heard: None)
bot.moving, bot.calls, late.voice = True, [], None
class Ear2(object):
    said = ""
    def beside(self, data):
        return self.said
class Ear2Count(Ear2):
    calls = 0
    def beside(self, data):
        self.calls += 1
        return self.said
ear = Ear2Count()
each = late._beside(ear)
ear.said, bot.moving, late._heard_to = "twisty stop", False, 10.0
each(b"", 10.2)
check("idle and in time: stop-words skips extra recognition", ear.calls == 0 and bot.calls == [], (ear.calls, bot.calls))
bot.moving = True
each(b"", 10.2)
check("in time, a stop is left to the recognizer", ear.calls == 1 and bot.calls == [], (ear.calls, bot.calls))
each(b"", 12.0)
each(b"", 12.1)
check("if it is behind, he stops at once, and once", bot.calls == ["halt"], bot.calls)
late._at = 12.0
late.partial("twisty stop")
check("and not again when it gets there", bot.calls == ["halt"] and late._acted)
late._acted, late._at = False, 20.0
late.partial("twisty stop")
check("a later one counts", bot.calls == ["halt", "halt"])
ear.said, bot.moving, late._heard_to = "twisty stop", False, 20.0
each(b"", 30.0)
check("when nothing moves there is nothing to stop", bot.calls == ["halt", "halt"])
ear.said = ""
each(b"", 49.0)
check("a pause of the recognizer is no trouble", late.note == "")
each(b"", 51.0)
check("but it says when that hangs", "hangs" in late.note and late._told_stuck, late.note)
ear.said, late.note, late._heard_to = "emergency stop", "", 30.0
each(b"", 31.0)
check("emergency stop always", bot.calls[-1] == "estop")
bot.calls = []

import numpy as np
rs = np.random.RandomState(1)
bit = lambda loud: (rs.randn(1600) * loud).astype("<i2").tobytes()
for noise in (20, 400):
    p = speech.Pause()
    quiet = [p.feed(bit(noise)) for _ in range(30)]
    talk_ = [p.feed(bit(noise * 4)) for _ in range(12)]
    gap = [p.feed(bit(noise)) for _ in range(4)] + [p.feed(bit(noise * 4)) for _ in range(5)]
    after = [p.feed(bit(noise)) for _ in range(8)]
    check("a sentence ends with a pause, not with a breath, in noise of %d" % noise, set(quiet[6:]) == {"nothing"} and set(talk_ + gap) == {""} and after.index("end") == 6 and after.count("end") == 1, (quiet, after))
check("the ear never gets perfect silence", np.frombuffer(p.soften(bytes(32000)), "<i2").std() > 5 and len(p.soften(bytes(32000))) == 32000 + int(speech.RATE * 0.6) * 2)

import hearing
def piece(text, score):
    m = b"\x0a" + bytes([len(text)]) + text + b"\x15" + __import__("struct").pack("<f", score) + b"\x18\x03"
    return b"\x0a" + bytes([len(m)]) + m
check("the bits of words are read from the model", hearing.vocabulary(piece(b"<unk>", 0.0) + piece(b"TW", -2.5) + b"\x12\x02ab") == [("<unk>", 0.0), ("TW", -2.5)])
FAKE = """
import sys, struct, json
print(json.dumps({"ready": True}), flush=True)
while True:
    b = sys.stdin.buffer.read(4)
    if len(b) < 4: break
    n = struct.unpack("<i", b)[0]
    sys.stdin.buffer.read(2 * n)
    if n == 7: sys.exit(1)
    print(json.dumps({"tokens": ["\u2581T", "WISTY", "\u2581TURN", "\u2581LEFT"], "timestamps": [0.0, 0.1, 0.5, 0.9]}), flush=True)
"""
open(os.path.join(TMP, "fake_ear.py"), "w").write(FAKE)
def fake_ear():
    return hearing.Ear("twisty", command=[sys.executable, os.path.join(TMP, "fake_ear.py")])
better = fake_ear()
check("the better ear gives words and when they began", better.words(bytes(3200)) == [("twisty", 0.0), ("turn", 0.5), ("left", 0.9)])
try:
    better.words(bytes(14))
    check("its end is noticed", False)
except hearing.Problem as e:
    check("its end is noticed", "stopped" in str(e))
better.close()
rec_ = REAL.__new__(REAL)
rec_._wake = "twisty"
rec_._command_pass = lambda audio: ("twisty turn left", [{"word": "twisty", "start": 0.0, "end": 0.45}, {"word": "turn", "start": 0.5, "end": 0.8}, {"word": "left", "start": 0.9, "end": 1.2}])
check("and what comes after his name", rec_._cut_name([("christie", 0.0), ("turn", 0.5), ("left", 0.9)], b"", 0.2) == ("final", "christie turn left", "twisty turn left", "turn left"))
def cut_(name, end, *words):
    """words: word, when it begins, ..."""
    rec_._wake = name
    rec_._command_pass = lambda audio: (name + " [unk]", [{"word": name, "start": 0.0, "end": end}, {"word": "[unk]", "start": end, "end": 2.0}])
    return rec_._cut_name(list(zip(words[::2], words[1::2])), b"", speech.EARLY_S)
split = cut_("twisty", 0.5, "what's", 0.0, "the", 0.35, "what's", 0.52, "the", 0.7, "time", 0.8)
check("his name heard as \"what's the\" leaves no \"the\" behind", split[3] == "what's the time" and say(*split[1:]) == "what's the time", split)
check("the same with another name", cut_("robot", 0.5, "who", 0.0, "but", 0.3, "tell", 0.47, "me", 0.7)[3] == "tell me")
check("a name of one syllable", cut_("carl", 0.3, "call", 0.0, "the", 0.31, "lights", 0.5)[3] == "the lights")
check("a real \"the\" or \"to\" after his name stays", cut_("twisty", 0.5, "what's", 0.0, "to", 0.5, "the", 0.6, "left", 0.7)[3] == "to the left")
check("his name alone, heard as that, is only his name", cut_("twisty", 0.5, "what's", 0.0, "the", 0.3)[3] == "")
rec_._wake = "twisty"


class Vosk_(object):
    """Its clock never goes back, and the noise before a sentence belongs to the first word."""
    def __init__(self):
        self.heard = 0.0
    def AcceptWaveform(self, data):
        self.heard += len(data) / 32000.0
        return self.heard % 3.0 > 2.95 or self.heard % 3.0 < 0.01
    def Result(self):
        t = self.heard - 3.0
        return json.dumps({"text": "x", "result": [{"word": w, "start": t + at} for w, at in (("what's", 0.1), ("the", 1.4), ("turn", 1.6), ("left", 1.9))]})
    PartialResult = lambda self: "{}"
    FinalResult = Result
    Reset = lambda self: None
raw_ = REAL.__new__(REAL)
raw_._wake, raw_._open, raw_._open_s, raw_._audio, raw_._last, raw_._ages, raw_.ear, raw_.trouble, raw_._retry = "twisty", Vosk_(), 0.0, bytearray(), "", {}, None, "", 0.0
raw_._command_pass = lambda audio: ("twisty turn left", [{"word": "twisty", "start": 1.1, "end": 1.58}, {"word": "turn", "start": 1.6, "end": 1.9}, {"word": "left", "start": 1.9, "end": 2.2}])
finals = [g for g in (raw_.feed(bytes(speech.CHUNK)) for _ in range(90)) if g[0] == "final"]
check("noise before his name doesn't move where it ends, in any sentence", [f[3] for f in finals] == ["turn left"] * 3, finals)
rec_._command_pass = lambda audio: ("[unk]", [{"word": "[unk]", "start": 0.0, "end": 1.2}])
plain = rec_._cut_name([("what's", 0.0), ("the", 0.35), ("weather", 0.5), ("today", 0.9)], b"", speech.EARLY_S)
lis.chat, lis._attention = False, 0
check("without his name \"what's the\" is not for him", plain[3] == "" and say(*plain[1:]) is None and say("what's the turn after this one") is None, plain)
both = new(lambda text, heard: None)
both._better = True
check("if both hear a command, the better ear is believed", both.final("busy chat mode on", "twisty chat mode off", "chat mode on") == "chat mode on")
both._better = False
check("without it, the command words are", both.final("busy chat mode on", "twisty chat mode off", "chat mode on") == "chat mode off")
bad = {}
hearing.install, keep_install = lambda told: (_ for _ in ()).throw(hearing.Problem("No internet.")), hearing.install
check("it is fetched from the page", both.get_better()["ok"] and [time.sleep(0.2)] and both.status()["wrong"] == "No internet." and not both.status()["getting"])
hearing.install = keep_install

# ---- choosing the microphone
was, speech.mics = speech.mics, lambda: [("plughw:3,0", "Speakerphone"), ("plughw:2,0", "HD Webcam C270")]
pick = new(lambda text, heard: None)
check("without a choice it is left to him", pick._find_mic() is None and pick.status()["mics"] == ["Speakerphone", "HD Webcam C270"] and pick.status()["pick"] == "")
check("the camera's microphone can be chosen", pick.configure({"mic": "HD Webcam C270"})["ok"] and pick._find_mic() == ("plughw:2,0", "HD Webcam C270") and pick._other)
check("one that isn't there can't", not pick.configure({"mic": "Other"})["ok"] and pick.pick == "HD Webcam C270")
pick.mic = "HD Webcam C270"
pick.keep_volume(70)
check("remembered after a restart, with the volume that belongs to it", (new(lambda text, heard: None).pick, new(lambda text, heard: None).volume_mic) == ("HD Webcam C270", "HD Webcam C270"))
speech.mics = lambda: [("plughw:3,0", "Speakerphone")]
check("unplugged: another one until it is back", pick._find_mic() is None)
pick.configure({"mic": ""})
speech.mics = was

old_find, speech.find_mic = speech.find_mic, lambda: None
talk = new(answers)
talk.auto = True
talk.start()
talk.final("twisty what do you see")
talk.final("twisty turn left")
t0 = time.time()
while not done and time.time() - t0 < 3:
    time.sleep(0.02)
check("a command does not wait behind a slow answer", done == ["turn left"], done)
slow.set()
talk.final("twisty tell me a joke")
t0 = time.time()
while talk.status()["result"] != "failed" and time.time() - t0 < 3:
    time.sleep(0.02)
check("no answer is reported", talk.status()["result"] == "failed" and done == ["turn left", "what do you see"], (done, talk.status()))
talk.stop()
speech.find_mic = old_find

why = "Home directory not accessible: Permission denied\narecord: pcm_read:2103: read error: Input/output error"
check("a USB dropout is explained", "stopped sending sound" in speech.mic_trouble(why) and "directory" not in speech.mic_trouble(why))
check("other trouble shows the last line only", "sample format" in speech.mic_trouble("x\narecord: sample format not available")
      and "x\n" not in speech.mic_trouble("x\narecord: sample format not available"))

speech.Recognizer = Fake
volumes = []
speech.set_volume = lambda device, percent: volumes.append(percent) or ""
new().keep_volume(80)
lis = new(lambda t, heard: sent.append(t)).start()
lis.configure({"auto": True})
time.sleep(0.4)
check("no microphone: nothing loaded, nothing said", not loads and (lis.mic, lis.level, lis.note) == (None, 0, ""))
here[0] = ("/dev/urandom", "USB Audio")
check("missing model is explained", wait(lambda: "setup_speech.sh" in lis.note))
os.makedirs(speech.MODEL)
Fake.script = ["twisty turn left"]
check("microphone plugged in: it listens", wait(lambda: sent == ["turn left"]) and lis.status()["state"] == "listening" and lis.level > 50 and not lis.note, (sent, lis.status()))
check("the volume from the check is used", volumes == [80] and new().volume == 80, volumes)
lis.configure({"wake": "xyzzy"})
check("an unknown wake word is explained", wait(lambda: "does not know" in lis.note), lis.note)
lis.configure({"wake": "rosie"})
check("a new wake word is used at once", wait(lambda: loads[-1] == "rosie" and not lis.note))
lis.configure({"wake": "twisty"})
wait(lambda: loads[-1] == "twisty")
here[0] = ("/dev/zero", "USB Audio")
lis.configure({"on": False})
check("turning it off", wait(lambda: lis.level == 0) and wait(lambda: lis.status()["state"] == "") and lis.status()["mic"] == "USB Audio" and not new().on)
speech.SILENT_S = 0.2
lis.configure({"on": True})
check("a dead input is reported", wait(lambda: lis.note.startswith("No sound")), lis.status())
lis.configure({"on": False})
time.sleep(0.6)
short = os.path.join(TMP, "short")
open(short, "wb").write(b"\1\2" * 5000)
here[0] = (short, "USB Audio")
lis.configure({"on": True})
check("a microphone that stops is reported", wait(lambda: "stopped" in lis.note), lis.note)
speech.RETRY_S, before = 60, len(loads)
here[0] = ("/dev/urandom", "USB Audio")
check("it listens again soon after a dropout, without loading the model again",
      wait(lambda: lis.status()["state"] == "listening" and lis.level > 50 and not lis.note) and len(loads) == before, lis.status())
lis.configure({"on": False})        # the stand-in file never ends by itself
wait(lambda: lis.status()["state"] == "")
here[0] = None
lis.configure({"on": True})
check("unplugged: it goes quiet", wait(lambda: lis.mic is None and lis.note == ""))
lis.stop()

# ---- the real model
if MODEL and os.path.isdir(MODEL) and shutil.which("espeak-ng") and shutil.which("sox"):
    speech.MODEL = MODEL
    rec = REAL("twisty")
    lis = new()
    lis.fixes = {}


    def hear(voice, text):
        a = subprocess.Popen(["espeak-ng", "-v", voice, "-s", "140", "--stdout", text], stdout=subprocess.PIPE)
        pcm = subprocess.check_output(["sox", "-t", "wav", "-", "-r", "16000", "-c", "1", "-b", "16", "-e", "signed",
                                       "-t", "raw", "-", "pad", "0.3", "1.5"], stdin=a.stdout)
        rec.reset()
        out = None
        for i in range(0, len(pcm) - speech.CHUNK, speech.CHUNK):
            got = rec.feed(pcm[i:i + speech.CHUNK])
            if got[0] == "final":
                out = lis.final(*got[1:]) or out
        return out

    good = total = 0
    for t in ("drive forward for two seconds", "turn left", "back up slowly", "test your wheels", "raise your left arm",
              "drive forward at half speed", "turn right for three seconds then back up", "what do you see"):
        for voice in ("en-us", "en-us+f3", "en-gb"):
            got = hear(voice, "Twisty, " + t)
            total += 1
            good += got == speech.tidy(t)
            if got != speech.tidy(t):
                print("  %-9s %-45s => %s" % (voice, t, got))
    check("real model: most commands are right", good >= total * 0.85, (good, total))
    bot.moving, stops = True, {}
    for t in ("Twisty, stop", "Twisty stop now", "emergency stop", "stop", "please stop", "the bus stop is over there", "we should stop talking"):
        for voice in ("en-us", "en-us+f3", "en-gb"):
            bot.calls, lis._attention, lis._acted = [], 0, False
            hear(voice, t)
            stops.setdefault(t, []).append("".join(bot.calls))
    bot.moving = False
    print(" ", stops)
    check("real model: Twisty stop and emergency stop", all(all(v) for k, v in stops.items() if k[0] in "Te" ), stops)
    check("real model: other stops do nothing", not any(any(v) for k, v in stops.items() if k[0] not in "Te"), stops)
    lis._attention = 0
    talk = [t for t in ("we should drive to the store and turn left", "the misty morning drive was slow", "this is the evening news",
                        "he said back up your files", "yes", "well", "huh", "go ahead and move the chair") if hear("en-us", t) or lis._attention]
    check("real model: room talk is ignored", not talk, talk)
    print("  %d of %d right" % (good, total))
    try:
        REAL("xqzzt")
        check("real model: unknown wake word", False)
    except ValueError:
        check("real model: unknown wake word", True)
else:
    print("SKIP real model: set AGENT_STT_MODEL")

shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
