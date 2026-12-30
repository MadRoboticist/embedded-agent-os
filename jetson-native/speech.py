#!/usr/bin/env python3
"""
Speech to text from a USB microphone, offline, with Vosk.

Does nothing until a USB capture device shows up, and goes quiet again when it is unplugged.

What follows the wake word ("Twisty" unless changed), or something that sounds like it, counts,
wherever it is in the sentence. So does the next sentence within ATTENTION_S if nothing follows it. It is sent like typed chat, so the same rules apply to
motion, and it can be corrected or excluded from training on the chat message afterwards. With
"check before sending" on it waits in the text box of the web UI instead. Two things act at once:

  "Twisty, stop"     while he moves, whoever drives. If that is the joystick or the Xbox, it
                     latches the E-stop. Acts on the word itself, before the sentence is
                     over. "stop" must come right after the name, also in
                     chat mode. Alone or later in a sentence it does nothing
  "emergency stop"   without the wake word, always

While he speaks himself (voice.py), only those two and his name count, and each of them silences him.

While he sleeps (rest.py), besides those two only "Twisty, wake up" counts.

Each sentence is recognized twice: with the open vocabulary, and with only the words used in
robot commands. The second is far better at commands and at hearing the wake word.

Audio is never saved. Sentences meant for the robot are logged in speech_log.jsonl with their
corrections and grades, and corrections a person asked to remember are applied from then on.
Install: bash jetson-native/setup_speech.sh

Environment: AGENT_SPEECH=0 disables it, AGENT_MIC names an ALSA device such as plughw:2,0,
AGENT_STT_MODEL is the model folder.

Python 3.6 compatible.
"""
import array
import ctypes
import glob
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.request

import chat_turns
import rest
import robot_language
import wake_word
import weight_index

RATE = 16000
CHUNK = RATE // 10 * 2          # 0.1 s of 16 bit mono
SCAN_S = 3.0
RETRY_S = 60.0                  # after Vosk did not load
ATTENTION_S = 8.0
CHAT_S = 300.0                  # chat mode ends after this long without anybody talking to him
ECHO_S = 3.0
SILENT_S = 15.0
SILENT_PEAK = 40                # of 32767. An open microphone is always louder than this
MODEL = os.path.expanduser(os.environ.get("AGENT_STT_MODEL") or
                           os.path.join(weight_index.INDEX_ROOT, "models", "vosk-model-small-en-us-0.15"))
COMPAT = os.path.join(weight_index.INDEX_ROOT, "models", "vosk_compat.so")
SETTINGS = os.path.join(weight_index.INDEX_ROOT, "speech.json")
SETUP = "Run: bash jetson-native/setup_speech.sh"

WAKE = "twisty"
LOG = os.path.join(weight_index.INDEX_ROOT, "speech_log.jsonl")
MAX_FIXES = 500
MAX_NAMES = 30

# What command sentences are made of. The recognizer may recombine these words.
# The last line is no commands: it is there so that these don't get heard as "shut down" or "reboot".
PHRASES = """
W stop|W drive forward for two seconds|W move forward three seconds|W go forward|W drive backward for one second
W back up slowly|W go back|W turn left|W turn right for five seconds|W spin right|W drive forward at half speed
W at full speed|W slowly lower your arms|W raise your left arm|W raise your right arm|W lower both arms
W move your left arm up|W move your right arm down|W test your wheels|W move your wheels|W test your arms
W wave your right arm|and then turn left|then turn right|and then back up|then wait two seconds|for four seconds
for six seconds|for ten seconds|for half a second|W set your speed to eight|W go faster|W go slower|W slow down
W speed up|W resume|W take control|W all clear|W release control|W release|at fifty percent speed|quarter speed|W reverse|a little|very slowly|seven|nine|W|[unk]
W shut down|W shut yourself down|W power off|W restart|W restart yourself|W reboot|W reboot yourself|W restart the computer|W go to sleep|W sleep|W wake up
W chat mode|W chat mode on|W chat mode off|chat mode off|W stop chat mode
W shut up|W shut the door|W report|W remove it|W remember|W start|W are you asleep|W sit down|W what's up
"""

_STOP = re.compile(r"\bstop\b")
_ESTOP = re.compile(r"\bemergency stop\b")

_ONES = dict((w, i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
    "sixteen seventeen eighteen nineteen".split()))
_TENS = dict((w, 10 * i + 20) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split()))
_W = r"(?:%s)" % "|".join(sorted(list(_ONES) + list(_TENS) + ["hundred"], key=len, reverse=True))
_COUNT = re.compile(r"\b((?:(?:a|%s) )?%s)(?P<half> and a half)?(?= (?:percent|seconds?)\b)|(?<=speed to )(%s(?: %s)?)$" % (_W, _W, _W, _W))


def _digits(m):
    total = 0
    for w in (m.group(1) or m.group(3)).split():
        if w == "hundred":
            total = max(1, total) * 100
        else:
            total += _ONES.get(w, _TENS.get(w, 0))
    return "%d%s" % (total, ".5" if m.group("half") else "")


def tidy(text):
    """Spoken words to the way people type them: "fifty percent" becomes "50 percent"."""
    return _COUNT.sub(_digits, " ".join(text.split()))


def card_name(root, num, else_):
    """What a sound card is called by its maker. Linux calls the sound of every USB device "USB Audio", which tells nothing."""
    try:
        with open(os.path.join(root, "cards"), errors="replace") as f:
            m = re.search(r"^ *%d \[[^\]]*\]: *\S+ - (.+)$" % num, f.read(), re.M)
    except (OSError, IOError):
        m = None
    return m.group(1).strip() if m else else_


def find_mic(root="/proc/asound"):
    """(ALSA device, name) of a USB capture device, or None. Cameras with a microphone come last."""
    if os.environ.get("AGENT_MIC"):
        return os.environ["AGENT_MIC"], os.environ["AGENT_MIC"]
    return next(iter(mics(root)), None)


def mics(root="/proc/asound"):
    """[(ALSA device, name)] of all USB capture devices, those of cameras last."""
    found = []
    for card in glob.glob(os.path.join(root, "card[0-9]*")):
        if not os.path.exists(os.path.join(card, "usbid")):
            continue            # the TX1's own audio has capture devices but no microphone
        pcms = sorted(glob.glob(os.path.join(card, "pcm*c")))
        if not pcms:
            continue
        name = info = ""
        try:
            with open(os.path.join(pcms[0], "info")) as f:
                info = f.read()
            with open(os.path.join(card, "id")) as f:
                name = f.read().strip()
        except (OSError, IOError):
            continue            # unplugged just now
        m = re.search(r"^name: *(.+)$", info, re.M)
        num = int(re.search(r"(\d+)$", card).group(1))
        name = card_name(root, num, m.group(1).strip() if m else name)
        dev = int(re.search(r"pcm(\d+)c$", pcms[0]).group(1))
        found.append((bool(re.search(r"cam|video", name, re.I)), num, "plughw:%d,%d" % (num, dev), name))
    return [f[2:] for f in sorted(found)]


def _out(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def _card(device):
    m = re.search(r":(?:CARD=)?(\w+)", device)
    return m.group(1) if m else "0"


def capture_controls(device):
    """[(name, percent or None, on)] of the inputs in the sound card's mixer."""
    found = []
    for block in ("\n" + _out(["amixer", "-c", _card(device)])[1]).split("\nSimple mixer control ")[1:]:
        m = re.match(r"'([^']+)'", block)
        line = re.search(r"^ .*Capture \d+ \[(\d+)%\].*$", block, re.M)
        if m and line:
            found.append((m.group(1), int(line.group(1)), "[off]" not in line.group(0).split("Capture")[-1]))
    return found


def set_volume(device, percent):
    """Set the microphone volume and unmute it. Returns "" or what went wrong."""
    wrong = ""
    for c in capture_controls(device):
        code, text = _out(["amixer", "-c", _card(device), "sset", c[0], "%d%%" % percent, "cap"])
        if code:
            wrong = "Could not set %s: %s" % (c[0], text.strip()[-100:])
    return wrong


def open_mic(device):
    return subprocess.Popen(["arecord", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(RATE)],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE)


def load_vosk():
    if os.path.exists(COMPAT):          # see vosk_compat.cpp
        ctypes.CDLL(COMPAT, ctypes.RTLD_GLOBAL)
    import vosk
    return vosk


def check_vosk():
    """Load it in another process first: a crash in there would take the whole agent down."""
    p = subprocess.run([sys.executable, "-c", "import speech; speech.load_vosk()"], stdin=subprocess.DEVNULL,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=120,
                       cwd=os.path.dirname(os.path.abspath(__file__)))
    if p.returncode < 0:
        raise RuntimeError("Vosk crashes when it is loaded (signal %d). %s" % (-p.returncode, SETUP))
    if p.returncode:
        why = p.stderr.decode("utf-8", "replace").strip().splitlines()[-1:] or ["unknown error"]
        raise ImportError("Vosk does not load: %s. %s" % (why[0], SETUP))


class MicStopped(Exception):
    pass


def mic_trouble(why):
    """arecord's last words, for people."""
    if "Input/output error" in why:
        return "The USB microphone stopped sending sound. Trying again. If this stays, replug it, straight into the TX1 if you can."
    if "busy" in why:
        return "Another program is using the microphone. Trying again."
    if not why or "No such" in why:
        return "The microphone stopped. Is it still plugged in?"
    return "The microphone stopped: %s. Trying again." % why.splitlines()[-1][:100]


_QUIET = re.compile(r"^(?:be |please be |just be )?(?:quiet|silent|silence|hush|shush|shut up|stop talking|enough)(?: please| now)?$")
_TELLS = re.compile(r"\b(?:my name is|my name's|call me) \w.*$")
_NAMED = re.compile(r"^(?:my name is|my name's|call me) \w|^(?:i'm|i am) \w+(?: \w+)?$|^(?:yes|yeah|yep|no|nope)$")


class Recognizer(object):
    """Open vocabulary while the sentence runs, then a second pass with command words only."""

    def __init__(self, wake, extra=()):
        check_vosk()
        vosk = load_vosk()
        vosk.SetLogLevel(-1)
        model = vosk.Model(MODEL)
        missing = [w for w in wake.split() if model.vosk_model_find_word(w) < 0]
        if missing:
            raise ValueError("The speech model does not know the word \"%s\". Choose another wake word." % missing[0])
        phrases = [re.sub(r"\bW\b", wake, p.strip()) for p in PHRASES.replace("\n", "|").split("|") if p.strip()]
        self.knows = lambda word: model.vosk_model_find_word(word) >= 0
        extra = [p for p in extra if all(self.knows(w) for w in p.split())]
        self._wake = wake
        self._open = vosk.KaldiRecognizer(model, RATE)
        self._open.SetWords(True)
        self._commands = vosk.KaldiRecognizer(model, RATE, json.dumps(phrases + list(extra)))
        self._commands.SetWords(True)
        # While he speaks himself: only these, which it picks out of his voice far better.
        self._only = vosk.KaldiRecognizer(model, RATE, json.dumps(["emergency stop", wake + " stop", wake, wake + " at", wake + " what", "emergency", "stopped", "stop", "[unk]"]))
        self._audio = bytearray()
        self._last = ""

    def stop_words(self, data, begin=False):
        """"emergency stop", the wake word with "stop", or "" in what is heard while he speaks."""
        if begin:
            self._only.Reset()
        if self._only.AcceptWaveform(data):
            text = json.loads(self._only.Result()).get("text", "")
        else:
            text = json.loads(self._only.PartialResult()).get("partial", "")
        return "emergency stop" if "emergency stop" in text else self._wake + " stop" if self._wake + " stop" in text else ""

    def _command_pass(self, audio):
        self._commands.AcceptWaveform(audio)
        res = json.loads(self._commands.FinalResult())
        self._commands.Reset()
        return res.get("text", ""), res.get("result") or []

    def reset(self):
        self._open.Reset()
        self._audio = bytearray()

    def feed(self, data):
        """Returns ("partial", text) or ("final", text, command text, text after the wake word)."""
        self._audio += data
        del self._audio[:-15 * RATE * 2]
        if not self._open.AcceptWaveform(data):
            text = json.loads(self._open.PartialResult()).get("partial", "")
            if text != self._last and _STOP.search(text) and self._wake not in text:
                # The open vocabulary often mishears the wake word. Do not wait for the sentence to end.
                self._last = text
                said = self._command_pass(bytes(self._audio))[0]
                if self._wake in said and _STOP.search(said):
                    return "partial", said
            return "partial", text
        res = json.loads(self._open.Result())
        audio, self._audio = bytes(self._audio), bytearray()
        text = res.get("text", "")
        if not text:
            return "final", "", "", ""
        said, words = self._command_pass(audio)
        name, after = self._wake.split(), ""
        heard = [w["word"] for w in words]
        at = [i for i in range(len(heard)) if heard[i:i + len(name)] == name][:1]
        if at and res.get("result"):
            # Times of the two passes differ by an offset; both start at the first word heard.
            cut = res["result"][0]["start"] + words[at[0] + len(name) - 1]["end"] - words[0]["start"] - 0.1
            after = " ".join(w["word"] for w in res["result"] if w["start"] >= cut)
        return "final", text, said, after


def post_chat(port, text, heard, unnamed=False):
    """unnamed: said without his name in chat mode, so it may have been meant for somebody else."""
    req = urllib.request.Request("http://127.0.0.1:%d/api/chat" % port, data=json.dumps({"message": text, "heard": heard, "unnamed": unnamed}).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode("utf-8", "replace"))
    if res.get("error") and not res.get("reply") and not res.get("canceled"):
        raise RuntimeError(res["error"])


def _is_command(text):
    return (robot_language.parse(text) or {}).get("cmd") in ("plan", "until", "around", "creep", "creepset", "speed", "resume", "halt", "take", "release", "clear", "power", "chat")


# What a room is full of, and what the recognizer makes of noise.
_NOISE = set("the a an uh um hm hmm huh mm mhm ah oh eh er and but so or i it is in of to you he she they that this there yeah yep okay ok right well like just now then".split())
_ALONE = set("hello hi thanks why really goodbye bye".split())
_TEACHES = re.compile(r"^(?:(?:please|can you|could you|go|now) )*(?:learn|study|research|train|teach yourself|forget|remove|delete|erase)\b")


def _stop_first(text):
    """Whether "stop" is what follows his name. Only an "uh" may come between."""
    return next((w for w in text.split() if w not in _NOISE), "") == "stop"


def _chat_off(text):
    got = robot_language.parse(text) or {}
    return got.get("cmd") == "chat" and not got["on"]


def needs_name(text):
    """Also in chat mode: what moves him, stops him, switches something or changes what he knows. Somebody else in the room, or the TV, could have said it.
    Only "emergency stop" works without it."""
    import planner
    cmd = (robot_language.parse(text) or {}).get("cmd")
    return cmd not in (None, "estop") and not _chat_off(text) or bool(_TEACHES.match(text)) or planner.destination(text) is not None


def _switches(text):
    return (robot_language.parse(text) or {}).get("cmd") == "power"


def _wakes(text):
    return (robot_language.parse(text) or {}).get("what") == "wake"


class Listener(object):
    def __init__(self, send, robot=None, waiting=None):
        """send(text, heard) handles a sentence like typed chat; heard is the text before remembered fixes. robot is the RobotService or None.
        waiting() is True while a plan waits for "go" or "cancel"."""
        self._send = send
        self._robot = robot
        self._waiting = waiting or (lambda: False)
        self._quit = threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._out = queue.Queue(4)      # answers can take long; listening goes on
        self._now = queue.Queue(4)      # robot commands do not wait behind an answer
        self._attention = 0.0
        self.chat = False               # chat mode: his name isn't needed to talk to him. Off after a start
        self._chat_at = 0.0             # when somebody last talked to him, or he to them
        self._acted = False             # this sentence already stopped the robot
        self._loud_at = 0.0
        self._reload = False
        self._item = None               # the last sentence meant for the robot
        self._ids = int(time.time())    # so that a page left open does not mix up items after a restart
        self.voice = None               # see voice.py
        self._over = False              # he spoke during this sentence
        self._quiet = False             # and was told to stop
        self._own, self._tail = "", []  # what was heard until his last word, and the sound since then
        self._cut = False               # and somebody said his name over it: what comes before that is himself
        self.mic = None
        self.level = 0
        self.heard = ""
        self.note = ""
        self.state = ""                 # "loading" or "listening"
        self.talking = ""               # words of the sentence being spoken
        self.result = ""                # what was done with the last sentence, see self.heard
        self._result_at = 0.0
        cfg = {}
        try:
            with open(SETTINGS) as f:
                cfg = dict(json.load(f))
        except (OSError, IOError, ValueError, TypeError):
            pass
        self.on = bool(cfg.get("on", True)) and \
            os.environ.get("AGENT_SPEECH", "1").strip().lower() not in ("0", "false", "no", "off")
        self.auto = bool(cfg.get("auto", True))
        self.fixes = cfg.get("fixes") if isinstance(cfg.get("fixes"), dict) else {}
        self.names = dict((str(k), [str(n) for n in v][:MAX_NAMES]) for k, v in cfg["names"].items() if isinstance(v, list)) \
            if isinstance(cfg.get("names"), dict) else {}       # {wake word: what it was misheard as}
        self._missed = ""               # the last ignored sentence
        self.volume = cfg["volume"] if type(cfg.get("volume")) is int and 0 < cfg["volume"] <= 100 else None
        self.pick = str(cfg.get("mic") or "")                   # the microphone that a person chose, by name. "": the best that is there
        self.volume_mic = str(cfg.get("volume_mic") or "")      # the one that the volume was set for
        self._other = False                                     # another microphone was chosen
        self._use_wake(str(cfg.get("wake") or WAKE))
        self._knows = None              # asks the speech model about a word, once it is loaded
        robot_language.TAKE[0] = robot_language.take_phrase(cfg.get("take"))[0] or "take control"

    def _use_wake(self, wake):
        self.wake = wake
    def _find(self, text, sure=False):
        """(words before, words after) the wake word or something that sounds like it, or None.

        sure: the command pass heard it too. Without that, a sound-alike only counts near the start
        of a sentence that goes on after it."""
        got = wake_word.find(text, self.wake, self.names.get(self.wake, ()))
        if got is None:
            return None
        before, after, exact = got
        if not exact and not sure and (len(before) > 2 or (len(after) < 2 and not _is_command(" ".join(after)))):
            return None
        return before, " ".join(after)

    def _stops(self, text):
        got = self._find(text) if _STOP.search(text) else None
        return got is not None and _stop_first(got[1])

    def _save(self):
        try:
            with open(SETTINGS + ".tmp", "w") as f:
                json.dump({"on": self.on, "auto": self.auto, "wake": self.wake, "fixes": self.fixes,
                           "volume": self.volume, "volume_mic": self.volume_mic, "mic": self.pick, "names": self.names, "take": robot_language.TAKE[0]}, f)
            os.replace(SETTINGS + ".tmp", SETTINGS)
        except (OSError, IOError) as e:
            return {"ok": False, "error": "Could not save the setting: %s" % e}
        return {"ok": True}

    # ------------------------------------------------------------- words

    def partial(self, text):
        """Words so far. Only stopping happens before the sentence is over."""
        if self._acted or not self._robot:
            return
        if _ESTOP.search(text):
            self._acted = True
            self._did("emergency stop", text)
            self._robot.estop()
        elif (self._stops(text) or time.monotonic() < self._attention and _stop_first(text)) \
                and (self._robot.agent_moving() or self._robot.others_moving()):
            self._acted = True
            self._did("stopped", text)
            self._robot.stop_all()

    def _did(self, result, heard):
        """result: sent, check, name (only the wake word so far), ignored, failed (no answer),
        stopped, emergency stop"""
        self.heard, self.result, self._result_at = heard, result, time.monotonic()

    def final(self, text, command="", after=""):
        """A whole sentence, see Recognizer.feed(). Returns what was understood, or None."""
        text, command, after = tidy(text), tidy(command), tidy(after)
        if not text:
            return None
        self.partial(text)
        self.partial(command)           # it may have caught the wake word where the other pass did not
        acted, self._acted = self._acted, False
        if acted:
            self._attention = 0.0
            return None
        now = time.monotonic()
        if rest.asleep():
            self.chat = False
            return self._wake_up(text, command)
        attentive = now < self._attention
        clean = bool(command) and "[unk]" not in command
        c = wake_word.find(command, self.wake)
        c = c if c and c[2] else None
        if clean:
            alone = " ".join(c[1]) if c else command
            if _switches(alone) and len(after.split()) > len(alone.split()) + 1:
                clean = False           # "show me the town" is too long to have been "shut down"
        m = self._find(text, bool(c))
        if m:
            said = m[1]
        elif c:
            said = " ".join(c[1]) if clean else after
        elif attentive or (self._waiting() and robot_language.answer(text) is not None) or \
                (self.voice is not None and self.voice.expects() and _NAMED.match(text) and not _is_command(text)):
            said = text
        elif self.chatting():
            if clean and _chat_off(command):
                text = command
            why = self._not_for_him(text, now)
            if why:
                self._missed = ""
                self._did(why, text)
                return None
            if self.voice is not None:
                self.voice.warm()
            return self._meant(text, now, unnamed=not _chat_off(text))
        else:
            self._missed = text
            self._did("ignored", text)
            return None
        if clean and (c or attentive):
            alone = " ".join(c[1]) if c else command
            if _is_command(alone) and not _is_command(said):
                said = alone
        if m and wake_word.about_him(m[0]) and _is_command(said):
            said = text                 # "why did twisty turn left" is a question, not a command
        if self.voice is not None:
            self.voice.warm()
        if not said:
            self._attention = now + ATTENTION_S
            self._did("name", text)
            return None
        return self._meant(said, now)

    def chatting(self):
        return self.chat and not rest.asleep()

    def chat_mode(self, on):
        """Switch chat mode. Returns what he says to it."""
        was, self.chat, self._chat_at = self.chat, on, time.monotonic()
        name = self.wake.title()
        if on:
            return "Chat mode is on. Just talk to me. Say my name first if I should move. To end it, say chat mode off."
        return "Chat mode is off. Say %s first again." % name if was else "Chat mode was off already."

    def _chat_watch(self, now):
        """Ends chat mode when nobody talks to him any more."""
        if not self.chat:
            return
        if self.voice is not None and self.voice.speaking() or chat_turns.waiting():
            self._chat_at = max(self._chat_at, now)
        elif now - self._chat_at > CHAT_S or rest.asleep():
            quiet = not rest.asleep()
            self.chat = False
            if quiet and self.voice is not None:
                self.voice.say("Chat mode is off, because it was quiet.")

    def _not_for_him(self, text, now):
        """Why a sentence without his name isn't taken in chat mode, or ""."""
        words = text.split()
        own = getattr(self.voice, "words", "") if self.voice is not None else ""
        if all(w in _NOISE for w in words) or "[unk]" in words:
            return "noise"
        if own and now - getattr(self.voice, "_end", -99.0) < ECHO_S and set(words) <= set(re.findall(r"[a-z']+", own)):
            return "noise"              # his own last words, from the other end of the room
        if needs_name(text):
            return "needs name"
        if len(words) == 1 and words[0] not in _ALONE:
            return "noise"
        return "busy" if not self._out.empty() else ""

    def teach_name(self):
        """A person says that the last ignored sentence did start with the wake word."""
        words = self._missed.split()
        if not words or self.result != "ignored":
            return {"ok": False, "error": "He has heard something else since then."}
        full = self.wake.split()
        at = [i for i in range(1, 3) if words[i:i + len(full)] == full]
        n = at[0] + len(full) if at else 2 if len(words) > 2 and not _is_command(" ".join(words[1:])) and \
            (words[0] in wake_word.COMMON or _is_command(" ".join(words[2:]))) else 1
        name, rest = " ".join(words[:n]), " ".join(words[n:])
        if all(w in wake_word.COMMON for w in words[:n]):
            return {"ok": False, "error": "He heard \u201c%s\u201d. That is too common to react to. Try again, a bit slower or closer." % name}
        self._missed = ""
        names = self.names.setdefault(self.wake, [])
        if name not in names:
            names.append(name)
            del names[:-MAX_NAMES]
        self.log("name", name, self.wake, rest)
        saved = self._save()
        if rest:
            self._meant(rest, time.monotonic())
        return saved

    def _meant(self, said, now, unnamed=False):
        """These words are for the robot."""
        self._attention, self._chat_at = 0.0, now
        busy = bool(chat_turns.waiting()) or not self._out.empty()
        instead = chat_turns.correction(said) if busy else None
        if instead is not None:             # "never mind", "no, I meant ..."
            while not self._out.empty():
                try:
                    self._out.get_nowait()
                except queue.Empty:
                    break
            chat_turns.cancel()
            if not instead:
                self._did("canceled", said)
                return None
            said = instead
            if unnamed and needs_name(said):
                self._did("needs name", said)
                return None
        with self._lock:
            self._ids += 1
            guess = self.fixes.get(said, said)
            if unnamed and needs_name(guess):
                guess = said
            self._item = None if self.auto else {"id": self._ids, "heard": said, "text": guess, "at": now}
        self._did("sent" if self.auto else "check", guess)
        if self.auto:
            self.log("sent", said, guess, guess)
            try:
                now = _is_command(guess) or (self._waiting() and robot_language.answer(guess) is not None)
                (self._now if now else self._out).put_nowait((guess, said, unnamed))
            except queue.Full:
                self.note = "Still busy with what you said before."
        return guess

    def _wake_up(self, text, command):
        """He sleeps: only the wake word with "wake up" counts. Nothing else is kept or shown."""
        self._attention = 0.0
        for got in (wake_word.find(command, self.wake), wake_word.find(text, self.wake, self.names.get(self.wake, ()))):
            if got and _wakes(" ".join(got[1])):
                self._did("sent", "wake up")
                self.log("sent", text, "wake up", "wake up")
                try:
                    self._now.put_nowait(("wake up", text))
                except queue.Full:
                    pass
                return "wake up"
        return None

    def log(self, what, heard, guess, text):
        try:
            with open(LOG, "a") as f:
                f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "what": what, "heard": heard,
                                    "guess": guess, "text": text}) + "\n")
        except (OSError, IOError) as e:
            self.note = "Could not write the speech log: %s" % e

    def learn(self, heard, text, remember):
        """A person corrected what was heard. remember: apply it whenever the same is heard again."""
        text = " ".join(str(text or "").split())
        self.log("fix" if remember else "edited", heard, self.fixes.get(heard, heard), text)
        if not remember or not text:
            return {"ok": True}
        with self._lock:
            self.fixes.pop(heard, None)
            while len(self.fixes) >= MAX_FIXES:
                self.fixes.pop(next(iter(self.fixes)))
            if heard != text:
                self.fixes[heard] = text
        return self._save()

    def review(self, data):
        """The item in the text box is done. what: "bad" (cleared), "sent" or "fix" (sent, and
        remember the correction)."""
        what = data.get("what")
        if what == "fix" and data.get("heard"):         # of a sentence that was taken back to correct it
            return self.learn(str(data["heard"])[:500], data.get("text"), True)
        with self._lock:
            item = self._item
            if item is None or data.get("id") != item["id"]:
                return {"ok": False, "error": "He has heard something else since then."}
            if what not in ("bad", "sent", "fix"):
                return {"ok": False, "error": "what must be bad, sent or fix"}
            self._item = None
        if what == "fix":
            return self.learn(item["heard"], data.get("text"), True)
        self.log(what, item["heard"], item["text"], str(data.get("text") or ""))
        return {"ok": True}

    def unknown(self, phrase):
        """The first word the speech model does not know, or None. It can only tell once it is loaded."""
        knows = self._knows
        return next((w for w in phrase.split() if knows and not knows(w)), None)

    def relearn(self):
        """Load the recognizer again, with the commands there are now."""
        self._reload = True

    def configure(self, data):
        """Settings from the web UI: on, auto, wake, take (the phrase that gives him control)."""
        if "take" in data:
            take, why = robot_language.take_phrase(data["take"])
            unknown = self.unknown(take or "")
            if unknown:
                why = "The speech model does not know the word \"%s\". Choose another phrase." % unknown
            if why:
                return {"ok": False, "error": why}
            if take != robot_language.TAKE[0]:
                robot_language.TAKE[0] = take
                self._reload = True
        if "wake" in data:
            wake = " ".join(re.sub(r"[^a-z' ]", " ", str(data["wake"]).lower()).split())
            if not 3 <= len(wake) <= 30 or len(wake.split()) > 3:
                return {"ok": False, "error": "The wake word must be 1 to 3 words, 3 to 30 letters."}
            if wake != self.wake:
                self._use_wake(wake)
                self._reload = True
        if "mic" in data:
            pick = str(data["mic"] or "")
            if pick and pick not in [m[1] for m in mics()]:
                return {"ok": False, "error": "That microphone is not connected."}
            self.pick, self._other = pick, True
        if "auto" in data:
            self.auto = data["auto"] is True
            if self.auto:
                self._item = None
        if "chat" in data:
            said = self.chat_mode(data["chat"] is True)
            if self.voice is not None:
                self.voice.say(said)
            return {"ok": True}
        if "on" in data:
            self.on = data["on"] is True
            self.chat = self.chat and self.on
        return self._save()

    # ------------------------------------------------------------- threads

    def start(self):
        for target, name in ((self._run, "speech"), (lambda: self._sender(self._out), "speech-send"),
                             (lambda: self._sender(self._now), "speech-command")):
            t = threading.Thread(target=target, name=name)
            t.daemon = True
            t.start()
            self._thread = self._thread or t
        return self

    def stop(self, wait_s=2.0):
        self._quit.set()
        if self._thread is not None:
            self._thread.join(wait_s)

    def status(self):
        with self._lock:
            item = None if self._item is None else dict(self._item)
        if item:
            item["age"] = round(time.monotonic() - item.pop("at"), 1)
        return {"on": self.on, "mic": self.mic, "mics": [m[1] for m in mics()], "pick": self.pick, "level": self.level, "heard": self.heard, "note": self.note,
                "state": self.state, "talking": "" if rest.asleep() else self.talking, "result": self.result, "asleep": rest.asleep(), "speaking": self.voice is not None and self.voice.speaking(),
                "ago": round(time.monotonic() - self._result_at, 1) if self.result else None,
                "wake": self.wake, "take": robot_language.TAKE[0], "auto": self.auto, "chat": self.chatting(), "item": item}

    def _sender(self, lane):
        while not self._quit.is_set():
            try:
                text, heard, unnamed = (lane.get(timeout=0.5) + (False,))[:3]
            except queue.Empty:
                continue
            try:
                self._send(text, heard, **({"unnamed": True} if unnamed else {}))
            except Exception as e:
                print("[speech] no answer to %r: %s" % (text, e))
                self._did("failed", text)

    def _find_mic(self):
        """The microphone that was chosen, as long as it is there, or else the best one."""
        return next((m for m in mics() if m[1] == self.pick), None) if self.pick and not os.environ.get("AGENT_MIC") else None

    def _run(self):
        recognizer = None
        while not self._quit.is_set():
            if self._must_let_go():
                self._quit.wait(0.1)
                continue
            mic, self._other = self._find_mic() or find_mic(), False
            self.mic = mic[1] if mic else None
            if mic is None or not self.on:
                recognizer = None           # frees the model's memory
                self.level, self.heard, self.note = 0, "", ""
                self.state, self.talking, self.result = "", "", ""
                self._quit.wait(SCAN_S if mic is None else 0.5)
                continue
            try:
                if recognizer is None:
                    if not os.path.isdir(MODEL):
                        raise RuntimeError("Speech is not installed. " + SETUP)
                    self._reload = False
                    self.state = "loading"
                    recognizer = Recognizer(self.wake, [t for t in self.fixes.values() if _is_command(t)]
                                            + [p for t in [robot_language.TAKE[0]] + sorted(robot_language.CUSTOM) for p in (t, self.wake + " " + t)])
                    self._knows = getattr(recognizer, "knows", None)
                self._listen(mic[0], recognizer)
                if self._must_let_go():
                    continue
                if self._reload:
                    recognizer = None
                    continue
            except ImportError:
                self.note = "Speech is not installed. " + SETUP
                self.state = ""
                self._quit.wait(RETRY_S)
            except RuntimeError as e:
                self.state = ""
                self.note = str(e)[:160]
                self._quit.wait(RETRY_S)    # each try is a crash
            except Exception as e:
                self.state = ""
                self.note = str(e)[:160]
            self._quit.wait(SCAN_S)

    def _must_let_go(self):
        """While his voice looks for a fault of the speaker, for some seconds (voice.py)."""
        return getattr(self.voice, "alone", False) is True

    def keep_volume(self, percent):
        """Use this microphone volume from now on. The sound card forgets it when it is unplugged."""
        self.volume, self.volume_mic = percent, self.mic or ""
        return self._save()

    def _listen(self, device, recognizer):
        if self.volume is not None and self.volume_mic in ("", self.mic):
            wrong = set_volume(device, self.volume)
            print("[speech] microphone volume: %s" % (wrong or "%d%%" % self.volume))
        try:
            proc = open_mic(device)
        except OSError:
            raise RuntimeError("arecord is missing. " + SETUP)
        print("[speech] listening on %s (%s)" % (self.mic, device))
        self.note, self.state = "", "listening"
        self._acted = False
        self._loud_at = time.monotonic()
        self._over = self._cut = self._quiet = False
        recognizer.reset()
        looked = time.monotonic()
        try:
            while self.on and not self._reload and not self._other and not self._quit.is_set() and not self._must_let_go():
                if time.monotonic() - looked > SCAN_S:
                    looked, better = time.monotonic(), self._find_mic() or find_mic()
                    if better is not None and better[0] != device:
                        return              # a speakerphone was plugged in, and this is a camera's microphone
                data = proc.stdout.read(CHUNK)
                if len(data) < CHUNK:
                    why = proc.stderr.read().decode("utf-8", "replace").strip()
                    print("[speech] the microphone stopped: %s" % (why or "unplugged"))
                    raise MicStopped(mic_trouble(why))
                self._chunk(data, recognizer)
        finally:
            self.level, self.talking = 0, ""
            proc.terminate()                # lets arecord close the USB stream
            try:
                proc.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()                 # not communicate() again: Python 3.6 can fail on that
                proc.stdout.close()
                proc.stderr.close()

    def _over_him(self, got):
        """What is heard while he speaks is mostly himself."""
        texts = got[1:3] if got[0] == "final" else got[1:2]
        for text in texts:
            self.partial(text)
            if self._stops(text) and (self.wake not in self.voice.words or _ESTOP.search(text)):
                self._quiet = True          # also when he doesn't move: then it means his talking.
                                            # Not if he says his own name: his ear takes "Twisty at" for "Twisty stop".
                                            # While he moves it counts all the same, by partial().
            if self._acted or self._quiet:
                self.voice.hush("he thought he heard \"%s\"" % text)
                self._cut = False
            elif not self._cut and self.wake not in self.voice.words and self._named(text):
                self.voice.hush("he thought he heard \"%s\"" % text)
                self._cut = True
        if got[0] == "final":
            m = _TELLS.search(got[1]) if self.voice.expects() else None
            if self._cut and not self._acted:
                self._cut_in(got)
            elif m and not self._acted and not self._quiet:
                self.final(m.group(0))      # an answer that came quickly, right after his question
            self._acted = self._quiet = False

    def _named(self, text):
        """The words from his name on, if it was said exactly."""
        m = re.search(r"\b%s\b.*" % re.escape(self.wake), text)
        return m.group(0) if m else ""

    def _cut_in(self, got):
        """The end of a sentence that began while he spoke."""
        self._cut, self.talking = False, ""
        text = self._named(got[1])
        said = text[len(self.wake):].strip()
        if _QUIET.match(said):
            self._did("quiet", said)
        else:
            # The pass with command words makes orders of what is half drowned in his voice. So it has no say here,
            # and when only his name came through, the rest has to be said again.
            self.final(text or self.wake)

    def _chunk(self, data, recognizer):
        samples = array.array("h", data)
        peak = max(max(samples), -min(samples))
        self.level = min(100, int(100 * (peak / 32767.0) ** 0.5))
        now = time.monotonic()
        self._chat_watch(now)
        if peak > SILENT_PEAK:
            self._loud_at = now
            if self.note.startswith("No sound"):
                self.note = ""
        elif now - self._loud_at > SILENT_S:
            self.note = "No sound from the sound card. Is the microphone plugged in?"
        got = recognizer.feed(data)
        if self.voice is not None and self.voice.speaking():
            begin = not self._over
            if begin:
                self._over, self._attention, self.talking = True, 0.0, ""
            self._over_him(("partial", recognizer.stop_words(data, begin)))
            if self.voice.busy():
                self._tail, self._own = [], got[1] if got[0] == "partial" else ""
            else:
                self._tail.append(data)
                if got[0] == "final":
                    self._own = ""
            self._over_him(got)
            return
        if self._over:
            self._over_him(("partial", recognizer.stop_words(data)))
            new = got[1].split()[len(self._own.split()):]
            if self._cut or self._quiet or self._acted or any(w not in self.voice.words for w in new):
                self._over_him(got)         # somebody talks since before he was done: to the end of the sentence
                if got[0] == "final":
                    self._over = False
                return
            # Only himself until now. What came after his last word is heard again, without him before it.
            self._over = False
            recognizer.reset()
            for part in self._tail + [data]:
                self._heard(recognizer.feed(part))
            self._tail = []
            return
        self._heard(got)

    def _heard(self, got):
        self.talking = got[1] if got[0] == "partial" else ""
        if got[0] == "final":
            self.final(*got[1:])
        else:
            self.partial(got[1])


LISTENER = None


def start(port, robot, waiting):
    global LISTENER
    if LISTENER is None:
        LISTENER = Listener(lambda text, heard, **how: post_chat(port, text, heard, **how), robot, waiting).start()
    return LISTENER


def stop():
    if LISTENER is not None:
        LISTENER.stop()
