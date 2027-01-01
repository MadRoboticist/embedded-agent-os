#!/usr/bin/env python3
"""
Speech to text from a USB microphone, offline, with Vosk.

Does nothing until a USB capture device shows up, and goes quiet again when it is unplugged.

What follows the wake word ("Twisty" unless changed), or something that sounds like it, counts,
wherever it is in the sentence. So does the next sentence within ATTENTION_S if nothing follows it. A greeting may
also come before it: "Hi Twisty", "Good morning, Twisty". It is sent like typed chat, so the same rules apply to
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

With the better ear (hearing.py) installed, the open vocabulary is left to that: Vosk then only listens for the command
words and for the end of a sentence, and the better ear writes the sentence down.

Each bit of sound carries the time at which it was recorded. When the TX1 is busy the recognizer runs late, and by the
clock alone he would take his own words for somebody else's. A stop is listened for beside that and never waits for it.

Audio is never saved. Somebody can listen in on the page (listen_in.py). Sentences meant for the robot are logged in speech_log.jsonl with their
corrections and grades, and corrections a person asked to remember are applied from then on. What he heard, also what was not
for him, and what he did with it is in the voice log (voice_log.py). While he sleeps nothing is kept.
Install: bash jetson-native/setup_speech.sh

Environment: AGENT_SPEECH=0 disables it, AGENT_MIC names an ALSA device such as plughw:2,0,
AGENT_STT_MODEL is the model folder.

Python 3.6 compatible.
"""
import array
import collections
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
import traceback
import urllib.request

import numpy as np

import chat_turns
import hearing
import not_yet
import performance
import rest
import robot_language
import training_sets
import voice_log
import wake_word
import weight_index

RATE = 16000
CHUNK = RATE // 10 * 2          # 0.1 s of 16 bit mono
SCAN_S = 3.0
NO_SOUND_S = 5.0                # without any sound the microphone is opened again
NO_SOUND = "no sound came any more"
STUCK_S = 30.0                  # sound comes in and nobody listens to it
RETRY_S = 60.0                  # after Vosk did not load
ATTENTION_S = 8.0
CHAT_S = 300.0                  # chat mode ends after this long without anybody talking to him
ECHO_S = 3.0
SAME_SOUND = 0.2        # one or two words that differ less than this from his own are taken for them, see wake_word.difference()
NEAR_S = 10.0           # the log tells how long after his own words a sentence came, up to this
TIDY_S = 30.0
LATE_S = 0.6                    # so far behind, a stop is not left to the recognizer
GAP_S = 0.3                     # between two bits of sound from the microphone. Longer gaps are counted in performance.log
EACH_S = 2.0                    # of sound that waits for the stop words
KEEP_S = 10.0                   # of sound that waits for the recognizer. What is older is dropped
EARLY_S, EAR_EARLY_S = 0.1, 0.2 # see Recognizer._cut_name(), for Vosk and for the better ear
SILENT_S = 15.0
SILENT_PEAK = 40                # of 32767. An open microphone is always louder than this
TAPS = []                       # each(sound, when) also gets what the microphone hears, in its thread. See brake_sound.py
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
W play your intro song|W next song|W pause the music|W music off|W what song is this|W chat mode|W chat mode on|W chat mode off|chat mode off|W stop chat mode
W shut up|W shut the door|W report|W remove it|W remember|W start|W are you asleep|W sit down|W what's up
hi W|hello W|hey W|good morning W|good afternoon W|good evening W|good night W|thank you W|thanks W|bye W|goodbye W|W hello|W hi|W good morning
hi|hello|hey|good morning|hi there|hello there|hey there|thank you|hey what|hello how are you|hello W how are you|hi W how are you
W can you hear me|W what do you see|W who am i|W what time is it|W how are you|W follow me|W what's the weather today|W tell me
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


def last_words(proc):
    """Why arecord gave no more sound. If it still runs it is ended first: until then it would be waited for, without an end, and he would hear nothing
    more although the sound comes back."""
    try:
        proc.wait(1)
    except subprocess.TimeoutExpired:
        proc.kill()
        return NO_SOUND
    return proc.stderr.read().decode("utf-8", "replace").strip()


class Tape(object):
    """Reads the microphone in a thread of its own, so that no sound is lost while the recognizer thinks.
    each(data, at) is called for every bit as soon as possible, in another thread: it is a recognizer, too, and when the TX1 is busy it takes longer than
    the sound lasts. While it ran in the thread that reads, the sound came late for everybody then, and after 2 s some of it was lost."""

    def __init__(self, stream, each=None):
        self._stream, self._each = stream, each
        self._bits, self._new = collections.deque(), threading.Condition()
        self._end = False
        self.lost = 0.0                 # seconds of sound that were dropped
        self._due = collections.deque(maxlen=int(EACH_S * 10))
        self._some = threading.Event()
        for target, name in ((self._read, "microphone"),) + (((self._tell, "stop-words"),) if each is not None else ()):
            t = threading.Thread(target=target, name=name)
            t.daemon = True
            t.start()

    def _tell(self):
        while True:
            self._some.wait()
            self._some.clear()
            while self._due:
                try:
                    self._each(*self._due.popleft())
                except Exception as e:
                    print("[speech] stop words: %s" % e)
            if self._end and not self._due:
                return

    def _read(self):
        while not self._end:
            try:
                data = self._stream.read(CHUNK)
            except (OSError, IOError, ValueError):
                data = b""
            at = time.monotonic()
            if len(data) == CHUNK:
                performance.beat("microphone", GAP_S)
            for tap in TAPS[:] if len(data) == CHUNK else ():
                try:
                    tap(data, at)
                except Exception as e:          # his hearing goes on without it
                    print("[speech] a listener failed: %r" % e)
            if len(data) == CHUNK and self._each is not None:
                self._due.append((data, at))
                self._some.set()
            with self._new:
                if len(data) < CHUNK:
                    self._end = True
                else:
                    self._bits.append((data, at))
                    if len(self._bits) > KEEP_S * 10:
                        self._bits.popleft()
                        self.lost += 0.1
                self._new.notify()
        performance.pause("microphone")
        self._some.set()

    def next(self, wait_s=5.0):
        """(sound, when it was recorded), or None at the end."""
        with self._new:
            end = time.monotonic() + wait_s
            while not self._bits and not self._end and time.monotonic() < end:
                self._new.wait(0.5)
            return self._bits.popleft() if self._bits else None

    def close(self):
        self._end = True
        self._due.clear()
        self._some.set()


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
    if why == NO_SOUND:
        return "The microphone sent no sound for %d seconds. Trying again. If this stays, replug it, straight into the TX1 if you can." % NO_SOUND_S
    if not why or "No such" in why:
        return "The microphone stopped. Is it still plugged in?"
    return "The microphone stopped: %s. Trying again." % why.splitlines()[-1][:100]


_QUIET = re.compile(r"^(?:be |please be |just be )?(?:quiet|silent|silence|hush|shush|shut up|stop talking|enough)(?: please| now)?$")
_TELLS = re.compile(r"\b(?:my name is|my name's|call me) \w.*$")
_NAMED = re.compile(r"^(?:my name is|my name's|call me) \w|^(?:i'm|i am) \w+(?: \w+)?$|^(?:yes|yeah|yep|no|nope)$")


class Pause(object):
    """Tells when a sentence is over, from how loud it is against the room's own noise."""
    ENDS_S, LONGEST_S = 0.7, 14.0

    def __init__(self):
        self._levels = collections.deque(maxlen=60)
        self._seed = 1
        self.reset()

    def loudness(self):
        """How many times louder than the room the last bit was."""
        return self._levels[-1] / self._floor() if self._levels else 0.0

    def reset(self):
        """The noise of the room stays known."""
        self._loud, self._quiet, self._long = 0, 0, 0

    def _floor(self):
        return max(12.0, sorted(self._levels)[len(self._levels) * 15 // 100]) if self._levels else 12.0

    def feed(self, data):
        """0.1 s of sound. "nothing" while nobody talks, "" within a sentence, "end" once it is over."""
        x = np.frombuffer(data, "<i2").astype(np.float32)
        level = float(np.sqrt(np.mean((x - x.mean()) ** 2)))
        self._levels.append(level)
        if level > 1.6 * self._floor():
            self._loud, self._quiet = self._loud + 1, 0
        else:
            self._quiet += 1
        self._long += 1
        if self._loud < 2:
            if self._quiet > 5:
                self._loud = self._long = 0
                return "nothing"
            return ""
        if self._quiet < self.ENDS_S * 10 and self._long < self.LONGEST_S * 10:
            return ""
        self.reset()
        return "end"

    def soften(self, audio):
        """The sentence with a moment of the quiet room behind it, and never in perfect silence: there the better ear makes up a last word."""
        x, noise = np.frombuffer(audio, "<i2").astype(np.float32), np.random.RandomState(1).randn(len(audio) // 2 + int(RATE * 0.6)).astype(np.float32)
        noise[:len(x)] *= 12.0
        noise[len(x):] *= min(200.0, self._floor())
        noise[:len(x)] += x
        return np.clip(noise, -32768, 32767).astype("<i2").tobytes()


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
        self._new = lambda: vosk.KaldiRecognizer(model, RATE)
        self._open = self._new()
        self._open.SetWords(True)
        self._commands = vosk.KaldiRecognizer(model, RATE, json.dumps(phrases + list(extra)))
        self._commands.SetWords(True)
        # While he speaks himself: only these, which it picks out of his voice far better.
        self._only = vosk.KaldiRecognizer(model, RATE, json.dumps(["emergency stop", wake + " stop", wake, wake + " at", wake + " what", "emergency", "stopped", "stop", "[unk]"]))
        # The same for the thread of the microphone, which runs when the rest is late.
        self._beside = vosk.KaldiRecognizer(model, RATE, json.dumps(["emergency stop", wake + " stop", wake, wake + " at", wake + " what", "emergency", "stopped", "stop", "[unk]"]))
        self._live = vosk.KaldiRecognizer(model, RATE, json.dumps(phrases + list(extra)))
        self._audio = bytearray()
        self._last = ""
        self._pause, self._before = Pause(), ""
        self._ages = {}                 # bytes that each recognizer has heard since it was tidied
        self.deaf = False               # what comes in is himself: only his name in it is worth writing down
        self._past = 0.0                # seconds that the command pass has heard so far: its clock goes on
        self._open_s = 0.0              # the same for the open vocabulary
        self.quiet_s = 0.0              # how long nothing was said any more before the last sentence counted as over
        self.ear, self.trouble, self._retry = None, "", 0.0
        self._get_ear()

    def _get_ear(self):
        """The better ear, if it is installed. If it fails he goes on with Vosk alone, and tries again later."""
        self._retry = time.monotonic() + RETRY_S
        if not hearing.installed():
            return
        try:
            self.ear, self.trouble = hearing.Ear(self._wake), ""
        except (hearing.Problem, OSError, IOError) as e:
            self.ear, self.trouble = None, str(e)
            print("[speech] %s" % e)

    def close(self):
        if self.ear is not None:
            self.ear.close()
            self.ear = None

    def write_down(self, audio):
        """The words in this sound. Has nothing to do with what he listens to meanwhile, so it may run in another thread."""
        k = self._new()
        k.AcceptWaveform(audio)
        return json.loads(k.FinalResult()).get("text", "")

    def _tidy(self, k, data, idle):
        """Vosk keeps up to 10 minutes of what a recognizer has heard, 40 MB for each. In a quiet moment it can let go of that."""
        self._ages[k] = self._ages.get(k, 0) + len(data)
        if idle and self._ages[k] > TIDY_S * RATE * 2:
            self._ages[k] = 0
            k.FinalResult()
            k.Reset()

    def beside(self, data):
        """Like stop_words(), for a thread of its own."""
        return self.stop_words(data, k=self._beside)

    def stop_words(self, data, begin=False, k=None):
        """"emergency stop", the wake word with "stop", or "" in what is heard while he speaks."""
        k = k or self._only
        if begin:
            k.Reset()
        if k.AcceptWaveform(data):
            text = json.loads(k.Result()).get("text", "")
        else:
            text = json.loads(k.PartialResult()).get("partial", "")
        self._tidy(k, data, not text)
        return "emergency stop" if "emergency stop" in text else self._wake + " stop" if self._wake + " stop" in text else ""

    def _command_pass(self, audio):
        self._commands.AcceptWaveform(audio)
        res = json.loads(self._commands.FinalResult())
        self._commands.Reset()
        past, self._past = self._past, self._past + len(audio) / 2.0 / RATE
        return res.get("text", ""), [dict(w, start=w["start"] - past, end=w["end"] - past) for w in res.get("result") or []]

    def _feed_light(self, data):
        """feed() with the better ear: Vosk only listens for command words here, and takes other words for silence. So the end of a sentence comes from the sound."""
        if self._live.AcceptWaveform(data):
            self._before = (self._before + " " + json.loads(self._live.Result()).get("text", ""))[-300:]
            text = ""
        else:
            text = json.loads(self._live.PartialResult()).get("partial", "")
        what = self._pause.feed(data)
        if what == "nothing":
            del self._audio[:-RATE * 2]     # a second is enough of a start
            self._before = ""
            self._tidy(self._live, data, not text)
        else:
            self._tidy(self._live, data, False)
        if what != "end":
            return "partial", " ".join((self._before + " " + text).replace("[unk]", " ").split())
        heard = self._before + " " + text
        audio, self._audio, self._before = bytes(self._audio), bytearray(), ""
        self._live.Reset()
        self.quiet_s = Pause.ENDS_S
        if self.deaf and self._wake not in heard:
            return "final", "", "", ""      # his own voice, or his music: nobody needs that in writing
        try:
            return self._cut_name(self.ear.words(self._pause.soften(audio)), audio, EAR_EARLY_S)
        except hearing.Problem as e:
            print("[speech] %s" % e)
            self.close()
            self.trouble = str(e)
            self._open.Reset()
            began, self._open_s = self._open_s, self._open_s + len(audio) / 2.0 / RATE
            self._open.AcceptWaveform(audio)
            words = [(w["word"], w["start"] - began) for w in json.loads(self._open.FinalResult()).get("result") or []]
            self._open.Reset()
            return self._cut_name(words, audio, EARLY_S)

    def _cut_name(self, words, audio, early):
        """What feed() returns for a sentence. words: [(word, second in the sound at which it begins)].
        early: what begins so many seconds before the end of his name is still the first word after it, as the two passes don't agree to the last bit.
        By time and not by the words, so that it doesn't matter what his name is, or what it was taken for: "what's the" for "twisty", "who but" for "robot"."""
        if not words:
            return "final", "", "", ""
        said, com = self._command_pass(audio)
        name, after = self._wake.split(), ""
        heard = [w["word"] for w in com]
        at = [i for i in range(len(heard)) if heard[i:i + len(name)] == name][:1]
        if at:
            cut = com[at[0] + len(name) - 1]["end"] - early
            after = " ".join(w for w, t in words if t >= cut)
        return "final", " ".join(w for w, t in words), said, after

    def reset(self):
        self._open.Reset()
        self._live.Reset()
        self._pause.reset()
        self._before = ""
        self._audio = bytearray()

    def feed(self, data):
        """Returns ("partial", text) or ("final", text, command text, text after the wake word)."""
        self._audio += data
        del self._audio[:-15 * RATE * 2]
        if self.ear is None and time.monotonic() > self._retry and self.trouble:
            self._get_ear()
        if self.ear is not None:
            return self._feed_light(data)
        self._open_s += len(data) / 2.0 / RATE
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
        self._tidy(self._open, audio, True)
        if not text:
            return "final", "", "", ""
        # Both passes count from the start of the sound. Not from their first word: noise before a sentence can stretch that by a second.
        began = self._open_s - len(audio) / 2.0 / RATE
        self.quiet_s = max(0.0, self._open_s - res["result"][-1].get("end", self._open_s))
        return self._cut_name([(w["word"], w["start"] - began) for w in res["result"]], audio, EARLY_S)


def post_chat(port, text, heard, unnamed=False, **more):
    """unnamed: said without his name in chat mode, so it may have been meant for somebody else."""
    req = urllib.request.Request("http://127.0.0.1:%d/api/chat" % port, data=json.dumps(dict(more, message=text, heard=heard, unnamed=unnamed)).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode("utf-8", "replace"))
    if res.get("error") and not res.get("reply") and not res.get("canceled"):
        raise RuntimeError(res["error"])
    return res


def _is_command(text):
    return (robot_language.parse(text) or {}).get("cmd") in ("plan", "until", "around", "creep", "creepset", "speed", "resume", "halt", "take", "release", "clear", "power", "chat", "music")


# What a room is full of, and what the recognizer makes of noise.
_NOISE = set("the a an uh um hm hmm huh mm mhm ah oh eh er and but so or i it is in of to you he she they that this there yeah yep okay ok right well like just now then".split())
# The part of it that says nothing to him either after his name, or while he waits for the rest: "yeah" and "okay" may be an answer
_FILLER = _NOISE - set("yeah yep okay ok right well like just now then this that there you".split())
# What changes something when it is done, so that it isn't done on a guess. A stop isn't among them: that is always believed
_ACTS = ("plan", "until", "around", "creep", "power", "take", "clear", "resume")
SURE, SURE_LONG = 0.35, 0.6     # an order that differs more than this from the words of the sentence was probably made up by the pass that knows only orders.
                                # The second is for one to move of three words and more: those don't come from noise so easily, and he hears them badly enough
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
    got = robot_language.parse(text) or {}
    cmd = got.get("cmd")
    if cmd == "music" and got["what"] in ("find", "list", "any"):
        return True                     # "play ..." can come from anybody
    return cmd not in (None, "estop", "music") and not _chat_off(text) or bool(_TEACHES.match(text)) or planner.destination(text) is not None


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
        self._beside_at = -99.0         # the sound in which a stop was heard beside the recognizer
        self.music = None               # music.Music: what he plays himself is not somebody talking to him
        self._better = False            # the sentence was written down by the better ear
        self.late = 0.0                 # how many seconds the recognizer is behind
        self.lost = 0.0                 # seconds of sound it never got to, since he listens
        self.getting = ""               # the better ear is being installed: how far
        self.wrong = ""                 # why that failed
        self._loud_at = 0.0
        self._waited = (0.0, 0.0)       # for the log: the silence that ended the last sentence, and from its last sound until the words were there
        self._at = None                 # when the sound was recorded that the recognizer works on
        self._heard_to = 0.0            # and up to when it has got
        self._told_stuck = False
        self._reload = False
        self._ear_now = None            # the recognizer
        self._item = None               # the last sentence meant for the robot
        self._ids = int(time.time())    # so that a page left open does not mix up items after a restart
        self.voice = None               # see voice.py
        self.early = None               # early(device): not_yet.Ears, who listen while the recognizer loads
        self.missed = None              # missed(text, heard, reply): somebody said this to him before that
        self._missed_sound = not_yet.fetch
        self.looked = False             # whether he knows by now if there is a microphone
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
        self.record = voice_log.Log()
        self._raw = ""                  # the whole sentence as it was heard, for the log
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

    def _greeting(self, text, m):
        """The greeting that his name ended, or "". m: what _find() got, None if only the command pass heard his name.
        Then the last word or two are what the other pass took it for."""
        if m:
            return wake_word.greeting(m[0])
        words = text.split()
        return wake_word.greeting(words[:-1]) or wake_word.greeting(words[:-2])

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
        if self._at is not None and self._at - self._beside_at < 1.5 and _STOP.search(text):
            self._acted = True          # that stop has been heard already, before the recognizer got to it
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

    def _himself_again(self, text):
        """Whether these are his own words that came back late or from the other end of the room, roughly: the ear gets some of them wrong."""
        own = getattr(self.voice, "words", "") if self.voice is not None else ""
        if not own or self.voice.expects() or self._named(text) or self._sound_at() - getattr(self.voice, "_end", -99.0) > ECHO_S:
            return False
        words = text.split()
        if len(words) < 3:
            return self._scrap(text)
        own = set(re.findall(r"[a-z']+", own))
        return sum(w in own for w in words) >= 0.7 * len(words)

    def _scrap(self, text):
        """Whether one or two words are in what he said last, or sound like it. Never an order, a stop or an answer such as "yes": people say those, too,
        right after he did, and it is worse to miss them."""
        words = text.split()
        own = re.findall(r"[a-z']+", getattr(self.voice, "words", "") if self.voice is not None else "")
        if not own or not 0 < len(words) < 3 or "stop" in words or words[0] in _ALONE or _is_command(text) or robot_language.answer(text) is not None:
            return False
        if all(w in own for w in words):
            return True
        n = len(words)                  # as they followed each other: word by word, nearly everything sounds like something
        return any(wake_word.difference(text, " ".join(own[i:i + n])) <= SAME_SOUND for i in range(len(own) - n + 1))

    def _since_he_spoke(self):
        """Seconds from his last word to the end of this sentence, 0 if he was still speaking, None if that was long ago. For the log: was it himself?"""
        if not getattr(self.voice, "words", ""):
            return None
        at, spoke = self._at, getattr(self.voice, "spoke_at", None)     # _at once only: a stop beside the recognizer comes from another thread
        if self.voice.speaking() if at is None or spoke is None else spoke(at):
            return 0.0
        gone = (time.monotonic() if at is None else at) - self._waited[0] - getattr(self.voice, "_end", -99.0)
        return round(max(0.0, gone), 1) if gone < NEAR_S else None

    def _sound_at(self):
        """When the sound was recorded that is worked on now."""
        return self._at if self._at is not None else time.monotonic()

    def _stuck(self, at):
        """Writes down once where the recognizer hangs, if sound comes in and it gets to none of it."""
        if at - self._heard_to < STUCK_S:
            if self._told_stuck:
                self._told_stuck, self.note = False, ""
        elif not self._told_stuck:
            self._told_stuck = True
            self.note = "He hears sound, but his recognition hangs. Only \"stop\" still works. Restart him, and send the log."
            frame = sys._current_frames().get(getattr(self._thread, "ident", None))
            print("[speech] %s the recognizer hangs for %.0f s:\n%s" % (time.strftime("%H:%M:%S"), at - self._heard_to, "".join(traceback.format_stack(frame)) if frame else "its thread is gone"))

    def _beside(self, recognizer):
        """What is done with each bit of sound, in a thread of its own: hear a stop at once, however late the recognizer is."""
        hear = getattr(recognizer, "beside", None)
        if hear is None or not self._robot:
            return None

        def each(data, at):
            self._stuck(at)
            behind = at - self._heard_to >= LATE_S
            if not behind and not (self._robot.agent_moving() or self._robot.others_moving() or self.music is not None and self.music.playing):
                return
            said = hear(data)
            if not said or not behind or at - self._beside_at < 2.0:
                return
            if self.voice is not None and self.voice.speaking() and self.wake in self.voice.words and "emergency" not in said:
                return
            if "emergency" in said:
                self._beside_at = at
                self._did("emergency stop", said)
                self._robot.estop()
            elif self._robot.agent_moving() or self._robot.others_moving() or self.music is not None and self.music.playing:
                self._beside_at = at
                self._did("stopped", said)
                self._robot.stop_all()
            else:
                return
            if self.voice is not None:
                self._silence("")
        return each

    def get_better(self):
        """Install the better ear, from the page."""
        with self._lock:
            if self.getting:
                return {"ok": False, "error": "It is being installed already."}
            self.getting, self.wrong = "Starting", ""

        def told(text):
            self.getting = text

        def work():
            try:
                hearing.install(told)
                self._reload = True
                print("[speech] better hearing installed")
            except Exception as e:
                self.wrong = str(e)[:200]
                print("[speech] better hearing: %s" % e)
            self.getting = ""
        t = threading.Thread(target=work, name="hearing-install")
        t.daemon = True
        t.start()
        return {"ok": True}

    def _did(self, result, heard, raw="", why=""):
        """result: sent, check, name (only the wake word so far), ignored, failed (no answer),
        stopped, emergency stop. For the log: raw is all that was heard, why a more exact result. Returns the id of the entry."""
        self.heard, self.result, self._result_at = heard, result, time.monotonic()
        if result in ("ignored", "noise") and all(w in _NOISE or w == "[unk]" for w in heard.split()):
            return None                 # a door, a cough
        entry, since = self.record.add(why or result, raw or heard, heard), self._since_he_spoke()
        if since is not None:
            self.record.change(entry, since=since)
        return entry

    def final(self, text, command="", after=""):
        """A whole sentence, see Recognizer.feed(). Returns what was understood, or None."""
        text, command, after = tidy(text), tidy(command), tidy(after)
        if not text:
            return None
        self._raw = text
        self.partial(text)
        self.partial(command)           # it may have caught the wake word where the other pass did not
        acted, self._acted = self._acted, False
        if acted:
            self._attention = 0.0
            return None
        now = time.monotonic()
        if self._himself_again(text):
            self._did("noise", text, why="own voice")
            return None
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
            said = " ".join(c[1]) if clean and not (self._better and _is_command(after)) else after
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
        if said and all(w in _FILLER or w == "[unk]" for w in said.split()) and not (self._waiting() and robot_language.answer(said) is not None):
            if not (m or c):            # a cough while he waits for the rest: he goes on waiting
                self._did("noise", text)
                return None
            # "twisty, huh": he says that he didn't get it, see training_sets.small_answer(). "twisty the": as if only his name was said
            if self._greeting(text, m) or not (training_sets._FILLER.match(said) and training_sets.small_answer(said)):
                said = ""
            else:
                got = self._meant(said, now)
                self._attention = now + ATTENTION_S     # the rest may still follow
                return got
        if self.voice is not None:
            self.voice.warm()
        hello = "" if said else self._greeting(text, m) or (wake_word.greeting(c[0]) if c else "")
        if hello:
            got = self._meant(hello, now)
            self._attention = now + ATTENTION_S     # as after his name alone: what he is to do may still follow
            return got
        if not said:
            self._attention = now + ATTENTION_S
            self._did("name", text)
            return None
        return self._meant(said, now, unsure=not attentive and self._doubtful(text, said))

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
        if own and self._sound_at() - getattr(self.voice, "_end", -99.0) < ECHO_S and set(words) <= set(re.findall(r"[a-z']+", own)):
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
        self._raw, self._missed = self._missed, ""
        names = self.names.setdefault(self.wake, [])
        if name not in names:
            names.append(name)
            del names[:-MAX_NAMES]
        self.log("name", name, self.wake, rest)
        saved = self._save()
        if rest:
            self._meant(rest, time.monotonic())
        return saved

    def _doubtful(self, text, said):
        """Whether neither his name nor the order was heard clearly: the pass that knows only his name and orders took "to see you doing" for "twisty reboot".
        For a restart and the like a clear name isn't enough."""
        names = [self.wake] + list(self.names.get(self.wake, ()))
        cmd = (robot_language.parse(said) or {}).get("cmd")
        if cmd not in _ACTS or said in self.fixes or cmd != "power" and any(" %s " % n in " %s " % text for n in names):
            return False
        words = text.split()
        return min(wake_word.difference(" ".join(words[i:]), said) for i in range(len(words))) > \
            (SURE_LONG if cmd == "plan" and len(said.split()) > 2 else SURE)

    def _meant(self, said, now, unnamed=False, unsure=False):
        """These words are for the robot. unsure: he asks before he does it."""
        self._attention, self._chat_at = 0.0, now
        busy = bool(chat_turns.waiting()) or not self._out.empty()
        instead = chat_turns.correction(said) if busy else None
        if instead is not None:             # "never mind", "no, I meant ..."
            while not self._out.empty():
                try:
                    self.record.change((self._out.get_nowait() + (None,) * 4)[3], result="canceled")
                except queue.Empty:
                    break
            chat_turns.cancel()
            if not instead:
                self._did("canceled", said, self._raw)
                return None
            said = instead
            if unnamed and needs_name(said):
                self._did("needs name", said, self._raw)
                return None
        with self._lock:
            self._ids += 1
            guess = self.fixes.get(said, said)
            if unnamed and needs_name(guess):
                guess = said
            entry = self._did("sent" if self.auto else "check", guess, self._raw)
            self._item = None if self.auto else {"id": self._ids, "heard": said, "text": guess, "at": now, "entry": entry}
        if self.auto:
            self.log("sent", said, guess, guess)
            try:
                now = _is_command(guess) or (self._waiting() and robot_language.answer(guess) is not None)
                (self._now if now else self._out).put_nowait((guess, said, unnamed, entry, unsure))
            except queue.Full:
                self.record.change(entry, result="busy")
                self.note = "Still busy with what you said before."
        return guess

    def _wake_up(self, text, command):
        """He sleeps: only the wake word with "wake up" counts. Nothing else is kept or shown."""
        self._attention = 0.0
        for got in (wake_word.find(command, self.wake), wake_word.find(text, self.wake, self.names.get(self.wake, ()))):
            if got and _wakes(" ".join(got[1])):
                entry = self._did("sent", "wake up", text)
                self.log("sent", text, "wake up", "wake up")
                try:
                    self._now.put_nowait(("wake up", text, False, entry, False))
                except queue.Full:
                    self.record.change(entry, result="busy")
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
        self.record.change(item["entry"], result="bad" if what == "bad" else "sent by hand", said=item["text"] if what == "bad" else data.get("text") or item["text"])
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
        self.record.start()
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
        self.record.stop()

    def status(self):
        with self._lock:
            item = None if self._item is None else dict(self._item)
        if item:
            item["age"] = round(time.monotonic() - item.pop("at"), 1)
            item.pop("entry")
        return {"on": self.on, "mic": self.mic, "mics": [m[1] for m in mics()], "pick": self.pick, "level": self.level, "heard": self.heard, "note": self.note,
                "state": self.state, "talking": "" if rest.asleep() else self.talking, "result": self.result, "asleep": rest.asleep(), "speaking": self.voice is not None and self.voice.speaking(),
                "late": round(self.late, 1), "lost": round(self.lost), "better": hearing.installed(), "getting": self.getting, "wrong": self.wrong,
                "ago": round(time.monotonic() - self._result_at, 1) if self.result else None,
                "wake": self.wake, "take": robot_language.TAKE[0], "auto": self.auto, "chat": self.chatting(), "item": item}

    def _sender(self, lane):
        while not self._quit.is_set():
            try:
                text, heard, unnamed, entry, unsure = lane.get(timeout=0.5)
            except queue.Empty:
                continue
            began, waited = time.monotonic(), self._waited
            try:
                res = self._send(text, heard, **dict([("unnamed", True)] * unnamed + [("unsure", True)] * unsure))
                res = res if isinstance(res, dict) else {}
                # No words here: this goes into the log of the agent
                print("[speech] %s a sentence was over after %.1f s of silence, in words %.1f s later, answered after %.1f s (%s)" % (
                    time.strftime("%H:%M:%S"), waited[0], waited[1], time.monotonic() - began, res.get("route_method") or "-"))
                self.record.change(entry, result="canceled" if res.get("canceled") else "sent", reply=res.get("reply"), took=round(time.monotonic() - began, 1))
            except Exception as e:
                print("[speech] no answer to %r: %s" % (text, e))
                self.heard, self.result, self._result_at = text, "failed", time.monotonic()
                self.record.change(entry, result="failed", error=str(e)[:200], took=round(time.monotonic() - began, 1))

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
            self.looked = self.looked or mic is None or not self.on
            if (mic is None or not self.on or self._reload) and hasattr(recognizer, "close"):
                recognizer.close()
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
                    self.state, self.looked = "loading", True
                    ears = self._early_ears(mic[0])
                    try:
                        recognizer = Recognizer(self.wake, [t for t in self.fixes.values() if _is_command(t)]
                                                + [p for t in [robot_language.TAKE[0]] + sorted(robot_language.CUSTOM) for p in (t, self.wake + " " + t)])
                    finally:
                        sounds = ears.stop() if ears is not None else []
                    self._catch_up(recognizer, sounds)
                    self._knows = getattr(recognizer, "knows", None)
                self._listen(mic[0], recognizer)
                if self._must_let_go():
                    continue
                if self._reload:
                    if hasattr(recognizer, "close"):
                        recognizer.close()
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
        if hasattr(recognizer, "close"):
            recognizer.close()

    def loading(self):
        """Whether somebody who talks to him now isn't understood yet."""
        return not self.looked or self.state == "loading"

    def _early_ears(self, device):
        if self.early is None:
            return None
        try:
            if self.volume is not None and self.volume_mic in ("", self.mic):
                set_volume(device, self.volume)
            return self.early(device)
        except Exception as e:
            print("[speech] while it loads: %s" % e)
            return None

    def _catch_up(self, recognizer, sounds):
        """Writes down what was said before he could hear, for the chat only. In a thread of its own: listening comes first."""
        sounds, self._missed_sound = self._missed_sound() + sounds, lambda: []
        if not sounds or self.missed is None or not hasattr(recognizer, "write_down"):
            return

        def work():
            for sound, reply, at in sounds:
                try:
                    heard = tidy(recognizer.write_down(sound))
                    got = self._find(heard)
                    if all(w in _NOISE for w in heard.split()):
                        continue
                    said = (got[1] or self._greeting(heard, got)) if got else ""
                    if all(w in _FILLER for w in said.split()):
                        said = ""
                    entry = self.record.add("ignored" if got is None else "early", heard, said)
                    self.record.change(entry, time=round(at, 1), **({"reply": reply} if reply else {}))
                    if said:            # else it was not for him, as far as he can tell
                        self.missed(said, heard, reply)
                except Exception as e:
                    print("[speech] what was said earlier: %s" % e)
        t = threading.Thread(target=work, name="speech-catch-up")
        t.daemon = True
        t.start()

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
        self._heard_to = looked
        tape, told = Tape(proc.stdout, self._beside(recognizer)), looked
        try:
            while self.on and not self._reload and not self._other and not self._quit.is_set() and not self._must_let_go():
                if time.monotonic() - looked > SCAN_S:
                    looked, better = time.monotonic(), self._find_mic() or find_mic()
                    if better is not None and better[0] != device:
                        return              # a speakerphone was plugged in, and this is a camera's microphone
                got = tape.next(NO_SOUND_S)
                if got is None:
                    why = last_words(proc)
                    print("[speech] %s the microphone stopped: %s" % (time.strftime("%H:%M:%S"), why or "unplugged"))
                    raise MicStopped(mic_trouble(why))
                self._chunk(got[0], recognizer, got[1])
                self._heard_to = got[1]
                self.late = max(time.monotonic() - got[1], self.late * 0.98)
                self.lost = tape.lost
                if self.lost and time.monotonic() - told > 60:
                    told = time.monotonic()
                    print("[speech] too slow: %.0f s of sound were not listened to" % self.lost)
        finally:
            tape.close()
            self.level, self.talking, self._at, self.late = 0, "", None, 0.0
            proc.terminate()                # lets arecord close the USB stream
            try:
                proc.communicate(timeout=1)
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(5)            # not communicate() again: Python 3.6 can fail on that
                except subprocess.TimeoutExpired:
                    print("[speech] arecord can't be ended, the sound card hangs")
                proc.stdout.close()
                proc.stderr.close()

    def _over_him(self, got):
        """What is heard while he speaks is mostly himself."""
        texts = got[1:3] if got[0] == "final" else got[1:2]
        for text in texts:
            self.partial(text)
            if self._stops(text) and (self.wake not in self._own_words() or _ESTOP.search(text)):
                if not self._quiet and not self._acted:
                    self.record.add("quiet", text)
                self._quiet = True          # also when he doesn't move: then it means his talking.
                                            # Not if he says his own name: his ear takes "Twisty at" for "Twisty stop".
                                            # While he moves it counts all the same, by partial().
            if self._acted or self._quiet:
                self._silence("he thought he heard \"%s\"" % text)
                self._cut = False
            elif not self._cut and self.wake not in self._own_words() and self._named(text):
                self.voice.hush("he thought he heard \"%s\"" % text)
                if self.music is not None:
                    self.music.name_heard()
                self._cut = True
        if got[0] == "final":
            m = _TELLS.search(got[1]) if self.voice.expects() else None
            if self._cut and not self._acted:
                self._cut_in(got)
            elif m and not self._acted and not self._quiet:
                self.final(m.group(0))      # an answer that came quickly, right after his question
            elif not self._acted and not self._quiet and self.wake not in self._own_words() and self._find(got[1]):
                self.record.add("unsure", got[1])
            self._acted = self._quiet = False

    def _named(self, text):
        """The words from his name on, if it was said exactly."""
        m = re.search(r"\b%s\b.*" % re.escape(self.wake), text)
        return m.group(0) if m else ""

    def _cut_in(self, got):
        """The end of a sentence that began while he spoke."""
        self._cut, self.talking = False, ""
        text = self._named(got[1]) or (self.wake + " " + got[3] if self._better and got[3] else "")
        said = text[len(self.wake):].strip()
        if _QUIET.match(said):
            self._did("quiet", said, text)
        else:
            # The pass with command words makes orders of what is half drowned in his voice. So it has no say here,
            # and when only his name came through, the rest has to be said again. So it is when the rest is his own words.
            self.final(self.wake if self._scrap(said) else text or self.wake)

    def _own_voice(self, tail=True):
        """Whether he spoke, or played music, when this sound was recorded."""
        if self.music is not None and self.music.heard_at(self._sound_at(), tail):
            return True
        spoke = getattr(self.voice, "spoke_at", None)
        if spoke is None or self._at is None:
            return self.voice.speaking() if tail else self.voice.busy()
        return spoke(self._at, tail)

    def _own_words(self):
        """What he is saying himself. The words of a song nobody knows."""
        spoke = getattr(self.voice, "spoke_at", None)
        his = self.voice.speaking() if spoke is None or self._at is None else spoke(self._at)
        return self.voice.words if his or self.music is None or not self.music.heard_at(self._sound_at()) else ""

    def _silence(self, why):
        """Somebody stopped him: no more words, and no more music."""
        self.voice.hush(why)
        if self.music is not None:
            self.music.stop()

    def _chunk(self, data, recognizer, at=None):
        self._at, self._better = at, getattr(recognizer, "ear", None) is not None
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
        self._ear_now = recognizer
        got = recognizer.feed(data)
        if self.voice is not None and self._own_voice():
            begin = not self._over
            recognizer.deaf = True
            if begin:
                self._over, self._attention, self.talking = True, 0.0, ""
            self._over_him(("partial", recognizer.stop_words(data, begin)))
            if self._own_voice(False):
                self._tail, self._own = [], got[1] if got[0] == "partial" else ""
            else:
                self._tail.append(data)
                if got[0] == "final":
                    self._own = ""
            self._over_him(got)
            return
        recognizer.deaf = False
        if self._over:
            self._over_him(("partial", recognizer.stop_words(data)))
            new = got[1].split()[len(self._own.split()):]
            if self._cut or self._quiet or self._acted or getattr(recognizer, "ear", None) is None and any(w not in self.voice.words for w in new):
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
            self._waited = getattr(self._ear_now, "quiet_s", 0.0), time.monotonic() - self._sound_at()
            self.final(*got[1:])
        else:
            self.partial(got[1])


LISTENER = None


def start(port, robot, waiting, early=None):
    global LISTENER
    if LISTENER is None:
        LISTENER = Listener(lambda text, heard, **how: post_chat(port, text, heard, **how), robot, waiting)
        LISTENER.early = early
        LISTENER.missed = lambda text, heard, reply: post_chat(port, text, heard, missed=reply or True)
        LISTENER.start()
    return LISTENER


def stop():
    if LISTENER is not None:
        LISTENER.stop()
