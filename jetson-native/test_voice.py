#!/usr/bin/env python3
"""voice.py with a fake program and speaker, and speech.py while he speaks."""
import io
import numpy as np
import array
import json
import os
import shutil
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="voice-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ.pop("AGENT_MIC", None)
os.environ.pop("AGENT_SPEAKER", None)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rest
import speech
import voice

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


def wait(test, timeout=4.0):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


# ---- what he says
sp = lambda t: voice.spoken(t, "twisty")
check("a hint with his stop is left out", sp("On my way. Say \"Twisty stop\" to stop me.") == ["On my way."], sp("On my way. Say \"Twisty stop\" to stop me."))
check("other hints are not", sp("I restart in 6 seconds. Say \"cancel\" to keep me on.") == ["I restart in 6 seconds.", "Say \"cancel\" to keep me on."])
for t in ("The E-stop is set.", "An emergency stop. Emergency-stop!", "The e stop", "EMERGENCY  STOP is on"):
    check("never his own emergency stop: %s" % t, sp(t) and not any(speech._ESTOP.search(s.lower().replace("-", " ")) for s in sp(t)), sp(t))
check("marks of the chat are not read out", sp("**Yes**, see [the map](http://x.y/z) \U0001F600\n- one\n- two\n```\ncode\n```") == ["Yes , see the map", "one", "two"], sp("**Yes**, see [the map](http://x.y/z) \U0001F600\n- one\n- two\n```\ncode\n```"))
long_ = sp("This is a sentence of some length. " * 30)
check("a long answer ends early and says so", long_[-1] == "The rest is in the chat." and sum(map(len, long_)) < 380)
check("one endless sentence too", len(sp("word " * 300)[0]) <= 320)
check("nothing to say", sp("") == [] and sp("...") == [] and sp(None) == [])

# ---- when he starts or wakes up
said = [voice.greeting() for _ in range(40)]
check("a greeting with his name, never the same twice in a row", all("Twisty" in s for s in said) and all(a != b for a, b in zip(said, said[1:])) and len(set(said)) == len(voice.GREETINGS), said)


class Later(object):
    set, _quit, asked = {"on": True}, threading.Event(), []
    _wake = lambda self: "robo"

    def say(self, text, **how):
        self.asked.append(text)
        return len(self.asked) > 1          # the first time his speaker isn't there yet


voice.VOICE = Later()
voice.greet(5.0)
check("he waits for his speaker, and says it once", wait(lambda: len(Later.asked) == 2) and "Robo" in Later.asked[1] and not time.sleep(1.2) and len(Later.asked) == 2, Later.asked)
voice.VOICE = None

# ---- the speaker
proc = os.path.join(TMP, "asound")


def card(n, name, play=True, mic=False, usb=True):
    d = os.path.join(proc, "card%d" % n)
    os.makedirs(d)
    with open(d + "/id", "w") as f:
        f.write(name.split()[0])
    if usb:
        open(d + "/usbid", "w").close()
    for on, k in ((play, "p"), (mic, "c")):
        if on:
            os.mkdir(d + "/pcm0" + k)
            with open(d + "/pcm0%s/info" % k, "w") as f:
                f.write("card: %d\nname: %s\n" % (n, name))


card(0, "HDMI", usb=False)
card(1, "HD Webcam", play=False, mic=True)
check("neither the TX1's own sound nor a camera is a speaker", voice.find_speaker(proc) is None)
card(2, "USB Speaker")
check("a USB speaker is", voice.find_speaker(proc) == ("plughw:2,0", "USB Speaker"))
card(3, "Speakerphone", mic=True)
check("a speakerphone comes first, for both", voice.find_speaker(proc) == ("plughw:3,0", "Speakerphone") and speech.find_mic(proc) == ("plughw:3,0", "Speakerphone"))


long_ = "I see a motorcycle and a red tool cart in front of me, and somebody is standing behind it."
check("a long first sentence begins with a part of it", voice.quick([long_, "Two."]) == ["I see a motorcycle", "and a red tool cart in front of me,", "and somebody is standing behind it.", "Two."], voice.quick([long_, "Two."]))
check("nothing gets lost by that", " ".join(voice.quick([long_])) == long_)
wiki = "Wikipedia says: Gothenburg is the second-largest city in Sweden, after the capital Stockholm, and the fifth-largest in the Nordic countries."
check("he doesn't stop after a lead-in to wait for the long rest", voice.quick([wiki]) == [wiki[:64], wiki[65:]], voice.quick([wiki]))
check("a long sentence after a short one is made in parts, and nothing gets lost", voice.quick(["Yes.", wiki])[1] == wiki[:64] and " ".join(voice.quick(["Yes.", wiki])) == "Yes. " + wiki)
check("but not when there is time to make it whole", voice.quick(["x" * 200 + ".", wiki]) == ["x" * 200 + ".", wiki])
check("a short one stays whole", voice.quick(["Good day, David.", "How are you?"]) == ["Good day, David.", "How are you?"] and voice.quick([]) == [])
check("and one without a pause too", voice.quick(["x" * 60]) == ["x" * 60])
check("his voice never waits behind training", "nice" not in voice.program(voice.FIRST))

quiet_, loud_ = b"\0\0" * 400, b"\x00\x40" * 1000
check("silence around a sentence is cut, but not all of it", len(voice.trim(quiet_ + loud_ + quiet_, 1000)) == 2 * (40 + 1000 + 80), len(voice.trim(quiet_ + loud_ + quiet_, 1000)))
check("a pause within it stays", voice.trim(loud_ + quiet_ + loud_, 1000) == loud_ + quiet_ + loud_)
check("silence alone and nothing at all are left as they are", voice.trim(quiet_, 1000) == quiet_ and voice.trim(b"", 1000) == b"")

# ---- speaking, with a fake program and speaker
class Maker(object):
    made, closed, fail = [], 0, None

    def __init__(self, which, pace):
        self.which, self.said = (which, pace), []
        Maker.made.append(self)

    def begin(self, s):
        self.said.append(s)
        return s

    def wait(self, path):
        if Maker.fail:
            raise voice.Problem(Maker.fail)
        return 1000, b"\x00\x40" * 100

    def alive(self):
        return True

    def close(self):
        Maker.closed += 1


class Player(object):
    all, slow, code, why = [], 0.0, 0, b""

    def __init__(self, device, rate, channels=1):
        self.how = rate, channels
        self.device, self.returncode, self.data, self._gone = device, None, b"", threading.Event()
        Player.all.append(self)

    def communicate(self, data, timeout):
        self.data = data
        self._gone.wait(Player.slow)
        self.returncode = -9 if self._gone.is_set() else Player.code
        return None, Player.why

    def kill(self):
        self._gone.set()

    def wait(self):
        pass


real = tempfile.mkdtemp()
for n, name, plays, cam in ((1, "HD Pro Webcam C920", False, True), (2, "USB PnP Sound Device", True, False), (3, "Office Speakerphone", True, False)):
    for way in "pc":
        if way == "c" or plays:
            os.makedirs("%s/card%d/pcm0%s" % (real, n, way))
            with open("%s/card%d/pcm0%s/info" % (real, n, way), "w") as f:
                f.write("id: USB Audio\nname: USB Audio\n")
    for file, text in (("usbid", ""), ("id", "Device")):
        with open("%s/card%d/%s" % (real, n, file), "w") as f:
            f.write(text)
with open(real + "/cards", "w") as f:
    f.write(" 0 [tegrahda ]: tegra-hda - tegra-hda\n 1 [C920   ]: USB-Audio - HD Pro Webcam C920\n                      HD Pro Webcam at usb\n 2 [Device  ]: USB-Audio - USB PnP Sound Device\n 3 [Phone  ]: USB-Audio - Office Speakerphone\n")
check("they are called by their own names, not all USB Audio", voice.speakers(real) == [("plughw:3,0", "Office Speakerphone"), ("plughw:2,0", "USB PnP Sound Device")], voice.speakers(real))
check("he speaks through the speakerphone, unless told otherwise", voice.find_speaker(real)[1] == "Office Speakerphone" and voice.find_speaker(real, "USB PnP Sound Device")[0] == "plughw:2,0")
check("and doesn't listen by the camera, although it comes first", speech.find_mic(real)[1] != "HD Pro Webcam C920", speech.find_mic(real))
MIXER = """Simple mixer control 'Speaker',0
  Capabilities: pvolume pswitch pswitch-joined
  Playback channels: Front Left - Front Right
  Limits: Playback 0 - 37
  Mono:
  Front Left: Playback 8 [22%%] [-29.00dB] [%s]
  Front Right: Playback 8 [22%%] [-29.00dB] [%s]
Simple mixer control 'Master',0
  Capabilities: pswitch
  Playback channels: Mono
  Mono: Playback [off]
Simple mixer control 'Mic',0
  Capabilities: pvolume cvolume pswitch cswitch
  Limits: Playback 0 - 32 Capture 0 - 35
  Mono: Playback 23 [72%%] [0.00dB] [off] Capture 30 [86%%] [20.00dB] [on]
""" % ("on", "on")
ran, out = [], speech._out
speech._out = lambda cmd: ran.append(cmd) or (0, MIXER)
check("its own volume and mute", voice._controls("plughw:3,0") == [("Speaker", 22, True), ("Master", None, False)], voice._controls("plughw:3,0"))
ran[:] = []
voice.open_up("plughw:3,0")
check("are both opened, the microphone is left alone", [c[4:] for c in ran[1:]] == [["Speaker", "playback", "100%", "unmute"], ["Master", "playback", "unmute"]], ran)
check("afterwards he says what to look at", "Speaker is at 22%" in voice.played(("plughw:3,0", "Phone"), False) and "Speaks through" in voice.played(("plughw:3,0", "Phone"), True))
speech._out = out
voice.open_up = lambda device: None
speech.SCAN_S = 0.1
there, ready = [("plughw:3,0", "Speakerphone")], [True]
make = lambda: voice.Voice(lambda: "twisty", Maker, Player, lambda: there[0], lambda which: ready[0])
v = make().start()
wait(lambda: v.speaker)
check("he answers what is said", v.say("Hello there. How are you?") and wait(lambda: len(Player.all) == 2) and Maker.made[0].said == ["Hello there.", "How are you?"])
wait(lambda: not v.busy())
top = lambda p: max(array.array("h", p.data))
check("at 70 percent, about half as loud", 7500 < top(Player.all[0]) < 8500, top(Player.all[0]))
check("the program stays loaded", len(Maker.made) == 1 and Maker.closed == 0)
said_at = v._spoke[-1]
check("he knows when he spoke, for sound that is worked on later", v.spoke_at(sum(said_at) / 2) and v.spoke_at(said_at[1] + 0.3) and not v.spoke_at(said_at[1] + 0.3, False)
      and not v.spoke_at(said_at[0] - 0.1) and not v.spoke_at(said_at[1] + voice.TAIL_S + 0.1), said_at)
check("the microphone may still hear him just after", v.speaking() and wait(lambda: not v.speaking(), 1.0))
check("typed messages are not answered aloud", not v.say("x y", typed=True) and v.configure({"typed": True})["ok"] and v.say("x y", typed=True))
wait(lambda: len(Player.all) == 3 and not v.busy())
Player.slow = 5.0
v.say("One. Two. Three.")
v.say("Four.")
wait(v.busy)
t = time.time()
v.hush()
check("silenced at once, with all he still wanted to say", wait(lambda: not v.busy(), 0.5) and time.time() - t < 0.5)
time.sleep(0.7)
check("and nothing of it comes later", len(Player.all) == 4, len(Player.all))
Player.slow = 0.0
v.say("Five.")
check("he goes on afterwards", wait(lambda: len(Player.all) == 5))
wait(lambda: not v.busy())
shape, shaped = voice.melody.shape, []
voice.melody.shape = lambda sound, *a: shaped.append(len(Player.all)) or sound
Player.slow, n = 0.5, len(Player.all)
v.say("Five and a half. Five and three quarters.")
check("the next sentence is made ready while he says this one", wait(lambda: len(Player.all) == n + 1) and wait(lambda: len(shaped) == 2, 0.3) and len(Player.all) == n + 1, (shaped, n))
wait(lambda: not v.busy())
del Player.all[n:]
v._moving = lambda: True
v.say("On my way. It is a nice day.")
check("but not while he moves", wait(lambda: len(Player.all) == n + 1) and wait(lambda: not v.busy()) and len(shaped) == 3 and not v._ahead.join(1.0) and not v._ahead.is_alive(), shaped)
del Player.all[n:]
Player.slow, voice.melody.shape = 0.0, shape
v._moving = lambda: True
v.say("On my way. It is a nice day.")
check("one sentence while he moves", wait(lambda: len(Player.all) == 6) and not time.sleep(0.3) and len(Player.all) == 6, len(Player.all))
v._moving = lambda: False
v.say("What is your name?", asks=True)
check("after his question a name counts", wait(v.expects))
rest.sleep()
check("asleep he tells nothing by himself, but answers", not v.say("I stopped.") and v.say("Good night.", anyway=True))
rest.wake()
wait(lambda: not v.busy() and v._todo.empty())
Player.code, Player.why = 1, b"aplay: main: audio open error: Device or resource busy"
voice.BUSY_S, asked, was = 1.0, [], (voice.holder, voice.free_desktop, voice.mic_rate)
voice.holder, voice.free_desktop, voice.mic_rate = lambda d: (77, "mpv"), lambda: asked.append(1), lambda d: None
v.say("Six.")
check("a busy speaker is told, and who has it", wait(lambda: "Another program" in v.note and "mpv" in v.note), v.note)
voice.holder, n = (lambda d: (78, "pulseaudio")), len(Player.all)
v.say("Six and a half.")
check("the desktop is asked once to let go of it", wait(lambda: "PulseAudio" in v.note) and asked == [1] and len(Player.all) > n, (v.note, asked, len(Player.all) - n))
voice.BUSY_S = 8.0

# Somebody talks to him while he waits for the speaker: that is not his own voice, and his answer still comes
Player.code, Player.why = 0, b""
free, told, opened, opens = time.monotonic() + 2.6, [], [], voice.open_up
voice.holder, voice.open_up, ends = (lambda d: (78, "pulseaudio") if time.monotonic() < free else None), opened.append, voice.end_desktop_sound
voice.end_desktop_sound, asked[:] = lambda who: told.append(who), []
n, began = len(Player.all), time.monotonic()
time.sleep(voice.TAIL_S)
v.say("Six and five eighths.")
time.sleep(1.2)
check("while something else has the speaker he takes nothing he hears for himself", not v.busy() and not v.speaking() and not v.spoke_at(time.monotonic() - 0.1) and len(Player.all) == n)
check("he speaks when it is free", wait(lambda: len(Player.all) == n + 1, 4) and time.monotonic() >= free, len(Player.all) - n)
check("PulseAudio was asked, then ended, and the speaker unmuted", asked == [1] and len(told) <= 1 and len(opened) == 1, (asked, told, opened))
wait(lambda: not v.busy())
voice.open_up, voice.end_desktop_sound = opens, ends
Player.code, Player.why = 1, b"aplay: main: audio open error: Device or resource busy"
voice.holder = lambda d: None

# PulseAudio starts again as a new process right after it was ended: he ends that one too, and speaks
ended_pids = []
def end_it(who):
    ended_pids.append(who[0])
    return "ended it"
def holder_again(d):
    if len(ended_pids) >= 2:
        Player.code, Player.why = 0, b""
        return None
    return (79, "pulseaudio") if ended_pids else (78, "pulseaudio")
Player.code, Player.why = 1, b"aplay: main: audio open error: Device or resource busy"
voice.holder, voice.end_desktop_sound, voice.open_up = holder_again, end_it, opened.append
voice.free_desktop = lambda: asked.append(1) or "asked"
asked[:] = []
n = len(Player.all)
v.note = ""
v.say("Six and seven eighths.")
check("PulseAudio came back as a new process: he ends it again and speaks", wait(lambda: len(Player.all) > n and not v.busy(), 12)
      and ended_pids == [78, 79] and v.note == "", (ended_pids, v.note, len(Player.all) - n))
voice.open_up, voice.end_desktop_sound = opens, ends
Player.code, Player.why = 1, b"aplay: main: audio open error: Device or resource busy"
voice.holder = lambda d: None

# A reply he will not say aloud says why in the log
import contextlib
out = io.StringIO()
was_typed = v.set["typed"]
v.set["typed"] = False
with contextlib.redirect_stdout(out):
    refused = v.say("Typed words.", typed=True)
    empty = v.say("😀")
v.set["typed"] = was_typed
check("a reply that stays in the chat says why", not refused and "typed message" in out.getvalue() and (empty or "nothing in the answer" in out.getvalue()), out.getvalue())


def lets_go():
    Player.code, Player.why = 0, b""


voice.free_desktop = lets_go
voice.holder = lambda d: (78, "pulseaudio") if Player.code else None
n = len(Player.all)
v.say("Six and three quarters.")
check("when it does he says it after all", wait(lambda: len(Player.all) > n and v.note == "" and not v.busy()), v.note)
Player.code, Player.why = 1, b"aplay: main: audio open error: Device or resource busy"
play, rates = v._player, []


def clock(device, rate):
    rates.append(rate)
    Player.code, Player.why = (0, b"") if rate == 16000 else (1, b"Device or resource busy")
    return play(device, rate)


v._player, voice.holder, voice.mic_rate = clock, lambda d: None, lambda d: 16000
v.note = "?"
v.say("Seven eighths.")
check("a speakerphone that has one clock for both gets the rate of its microphone", wait(lambda: v.note == "") and rates[-1] == 16000 and len(rates) == 2, (rates, v.note))
v._player = play
voice.holder, voice.free_desktop, voice.mic_rate = was
root = tempfile.mkdtemp()
for name, text in (("card2/pcm0p/sub0/status", "state: RUNNING\nowner_pid   : 1234\ntrigger_time: 1.0\n"), ("card2/pcm0c/sub0/hw_params", "access: RW_INTERLEAVED\nrate: 48000 (48000/1)\n"), ("card3/pcm0p/sub0/status", "closed\n"), ("proc/1234/comm", "pulseaudio\n")):
    os.makedirs(os.path.dirname(os.path.join(root, name)))
    with open(os.path.join(root, name), "w") as f:
        f.write(text)
check("Linux tells who has the speaker", voice.holder("plughw:2,0", root, root + "/proc") == (1234, "pulseaudio") and voice.holder("plughw:3,0", root) is None and voice.holder("default", root) is None)
check("and how fast its microphone runs", voice.mic_rate("plughw:2,0", root) == 48000 and voice.mic_rate("plughw:3,0", root) is None and voice.mic_rate("default", root) is None)
Player.code, Player.why = 0, b""
v.say("Seven.")
check("and forgotten when it works again", wait(lambda: v.note == ""))
Maker.fail = "The voice program stopped."
v.say("Eight.")
check("a crash of the program is told and it starts anew", wait(lambda: "stopped" in v.note))
Maker.fail, n = None, len(Maker.made)
v.say("Nine.")
check("a new one", wait(lambda: len(Maker.made) == n + 1 and v.note == ""), v.note)
v._all = lambda: [there[0], ("plughw:4,0", "Dongle")] if there[0] else []
time.sleep(0.8)
check("one of several can be chosen", v.configure({"speaker": "Dongle", "test": True})["ok"] and wait(lambda: Player.all[-1].device == "plughw:4,0") and wait(lambda: "through Dongle" in v.tested), v.tested)
check("two tones come first, that need no voice", len(Player.all[-3].data) > 90000 and 5000 < top(Player.all[-3]) < 14000, [len(p.data) for p in Player.all[-4:]])
v.say("Something else.")
wait(lambda: not v.busy() and v._todo.empty())
time.sleep(0.2)
check("what came of it stays there while he goes on talking", "through Dongle" in v.tested and v.note == "", v.tested)
Maker.fail = "The voice program stopped."
v.configure({"test": True})
check("if only the voice fails, that is told", wait(lambda: "tones were played, but not" in v.tested and "stopped" in v.tested), v.tested)
Maker.fail, Player.slow = None, 3.0
v.configure({"test": True})
wait(v.busy)
v.hush('he thought he heard "stop"')
check("and also who interrupted him", "heard \"stop\"" in v.tested, v.tested)
Player.slow = 0.0
time.sleep(0.5)
check("which nothing covers up", "heard" in v.tested)
seen_alone, old_play = [], v._player
v._player = lambda *a: seen_alone.append(v.alone) or old_play(*a)
check("he looks for the fault", v.configure({"fault": True})["ok"] and wait(lambda: v.tested.startswith("Done"), 20), v.tested)
check("in four ways, with all microphones let go", seen_alone == [True] * 4 and [p.how for p in Player.all[-4:]] == [(48000, 1), (44100, 2), (48000, 2), (48000, 2)], seen_alone)
check("the microphone comes back, and he tells what he saw", not v.alone and "4. stereo, while" in v.state()["facts"] and v.state()["facts"].count("no error") == 4, v.facts)
check("n beeps", len(voice.beeps(3, 48000, 2)) > len(voice.beeps(2, 48000, 2)) and len(voice.beeps(1, 48000, 2)) == 2 * len(voice.beeps(1, 48000, 1)))
v._moving = lambda: True
check("not while he moves", not v.configure({"fault": True})["ok"])
v._moving, v._player = (lambda: False), old_play
usb = tempfile.mkdtemp()
hub = usb + "/devices/1-3/1-3.1"
os.makedirs(hub + "/1-3.1:1.0/sound/card3")
os.makedirs(usb + "/class/card3")
os.symlink(hub + "/1-3.1:1.0", usb + "/class/card3/device")
for d, own in ((hub, "80"), (usb + "/devices/1-3", "e0")):
    for file, text in (("idVendor", "1235"), ("idProduct", "0001"), ("bmAttributes", own), ("product", "Thing")):
        with open(d + "/" + file, "w") as f:
            f.write(text + "\n")
way = voice.usb_way("plughw:3,0", usb + "/class").split("\n")
check("the way to it over the hubs, and their power", len(way) == 2 and "1-3.1 1235:0001" in way[0] and "power from USB" in way[0] and "its own power" in way[1], way)
rs = np.random.RandomState(3)
def room(n, loud, noise, delay=0.7, hz=16000):
    """What the camera's microphone gets of n beeps: quieter, with an echo, in a noisy room."""
    b = np.frombuffer(voice.beeps(n, hz, 1), "<i2") / 20000.0 if n else np.zeros(hz)
    out = np.concatenate([np.zeros(int(delay * hz)), b, np.zeros(hz)])
    out[800:] += 0.4 * out[:-800]
    hum = np.cumsum(rs.normal(0, 1, len(out)))
    hum -= np.convolve(hum, np.ones(400) / 400, "same")
    return np.clip(out * loud + rs.normal(0, noise, len(out)) + hum / hum.std() * noise, -32000, 32000).astype("<i2").tobytes()
check("beeps are heard, loud or faint", all(voice.heard(room(n, l, 300, d), n) for n in (1, 2, 3, 4) for l in (8000, 600) for d in (0.5, 1.3)))
check("and not where there are none", not any(voice.heard(room(0, 0, 300, 1.0 + 0.2 * k), n) for n in (1, 2, 3, 4) for k in range(12)))
check("the number counts", not any(voice.heard(room(m, 4000, 200), n) for n in (1, 2, 3, 4) for m in (1, 2, 3, 4) if m != n), [(m, n) for n in (1, 2, 3, 4) for m in (1, 2, 3, 4) if m != n and voice.heard(room(m, 4000, 200), n)])
check("a dead microphone proves nothing", voice.heard(b"\0" * 64000, 2) is None)
class Ear(object):
    """The camera's microphone: it misses the first beep."""
    def __init__(self, device):
        self.data = room(min(4, len(ears) + 1), 5000 if ears else 0, 200)
        ears.append(device)
        self.stdout, self.stderr = io.BytesIO(self.data), io.BytesIO(b"")
    def terminate(self):
        pass
    kill = wait = terminate
ears, old_mics, old_open = [], speech.mics, speech.open_mic
speech.mics, speech.open_mic = (lambda: [v.speaker, ("plughw:5,0", "HD Webcam")]), Ear
check("the camera's microphone listens", v.configure({"fault": True})["ok"] and wait(lambda: "below" in v.tested, 25) and ears == ["plughw:5,0"] * 4 + [v.speaker[0], "plughw:5,0"], (v.tested, ears))
check("and tells which way works", "HD Webcam heard number 2, 3, 4, but not 1" in v.tested and "own microphone heard the beeps" in v.tested, v.tested)
check("the lost one is played once more, as he speaks", "5. once more" in v.facts and "the second time either" in v.tested, (v.tested, v.facts))
four, cam = [1, 2, 3, 4], ["Cam"]
check("only the first sound got lost", "only the first sound" in voice.verdict(four, cam, {"a": [False, True, True, True, True]}))
check("or something else had the speaker", "could not be played: pulseaudio had" in voice.verdict(four, cam, {"a": [False, True, True, True, True]}, [(1, "pulseaudio had the speaker")]))
free, told[:] = time.monotonic() + 3.0, []
old_hold, old_free, ends = voice.holder, voice.free_desktop, voice.end_desktop_sound
voice.holder = lambda d: (78, "pulseaudio") if time.monotonic() < free else None
voice.free_desktop, voice.end_desktop_sound = (lambda: "leave it"), lambda who: told.append(who) or "ended it"
check("here, too, PulseAudio is ended if it keeps the speaker", v.configure({"fault": True})["ok"] and wait(lambda: "below" in v.tested, 30) and told == [(78, "pulseaudio")] and "ended it" in v.facts, (told, v.facts))
voice.holder, voice.free_desktop, voice.end_desktop_sound = old_hold, old_free, ends
speech.mics, speech.open_mic = old_mics, old_open
check("but only one that is there", not v.configure({"speaker": "Gone"})["ok"] and v.configure({"speaker": "Speakerphone"})["ok"] and v.speaker[1] == "Speakerphone")
v._all = lambda: []
v._moving = lambda: True
n = len(Player.all)
v.say("I am Twisty.")
v.say("I drive now.")
check("while he moves he doesn't say his own name", wait(lambda: len(Player.all) == n + 1) and not wait(lambda: len(Player.all) > n + 1, 1.0) and v.words == "i drive now.", (len(Player.all) - n, v.words))
v._moving = lambda: False
time.sleep(0.8)
check("wrong settings are refused", not v.configure({"volume": 0})["ok"] and not v.configure({"volume": "9"})["ok"] and not v.configure({"voice": "../x"})["ok"])
check("settings are kept", v.configure({"volume": 40, "voice": "alan", "manner": "upbeat"})["ok"] and make().set == {"on": True, "volume": 40, "voice": "alan", "typed": True, "pace": 120, "pitch": 1, "swing": 130, "speaker": "Speakerphone"})
check("off is off", v.configure({"on": False})["ok"] and not v.say("Ten.") and not v.configure({"test": True})["ok"])
v.configure({"on": True})
v.say("Good day.")
check("another voice and manner need another program", wait(lambda: Maker.made[-1].which == ("alan", 120)) and not v.configure({"manner": "rude"})["ok"])
cmd = lambda *a: " ".join(voice.program(*a))
check("upbeat is brisker", "--length_scale 1.40" in cmd("surrey") and "--length_scale 1.17" in cmd("surrey", 120), cmd("surrey", 120))
v.configure({"pitch": 5})
check("the parts of a manner can be set one by one", v.state()["manner"] == "" and v.set["pace"] == 120 and not v.configure({"swing": 900})["ok"] and not v.configure({"pitch": 1.5})["ok"])
v.configure({"manner": "happy"})
check("and all at once", v.state()["manner"] == "happy" and v.set["pitch"] == 3)
there[0] = None
check("no speaker, no voice, no error", wait(lambda: v.speaker is None) and not v.say("Eleven.") and v.note == "")
there[0], ready[0] = ("plughw:3,0", "Speakerphone"), False
wait(lambda: v.speaker)
check("not installed", not v.say("Twelve.") and v.state()["ready"] is False)
real_install = voice.install


def broken(which, told):
    told("Voice, 3 MB")
    raise voice.Problem("The download failed.")


voice.install = broken
v.configure({"get": True})
check("a failed download is told", wait(lambda: v.note == "The download failed." and v.getting == ""))
voice.install = lambda which, told: ready.__setitem__(0, True)
n = len(Player.all)
v.configure({"get": True})
check("after the download he introduces himself", wait(lambda: len(Player.all) > n) and v.note == "")
voice.install = real_install
json.dumps(v.state())
v.stop()
check("he ends", not v._thread.is_alive())

# ---- the download
junk = os.path.join(TMP, "junk")
with open(junk, "wb") as f:
    f.write(b"not the program")
voice.MACHINE = "x86_64"
voice.PROGRAM["x86_64"] = ("file://" + junk, voice.PROGRAM["x86_64"][1])
try:
    voice.install("surrey")
    why = ""
except voice.Problem as e:
    why = str(e)
check("a changed download is not installed", "damaged" in why and os.listdir(voice.DIR) == [], why)


# ---- listening while he speaks
class Robot(object):
    def __init__(self):
        self.moving, self.calls = True, []

    def others_moving(self):
        return None

    def agent_moving(self):
        return self.moving

    def stop_all(self):
        self.calls.append("halt")

    def estop(self):
        self.calls.append("estop")


class Him(object):
    def __init__(self):
        self.on = self.tail = self.asked = False
        self.words, self.hushed = "", 0

    def busy(self):
        return self.on

    def speaking(self):
        return self.on or self.tail

    def expects(self):
        return self.asked

    def warm(self):
        pass

    def hush(self, why=""):
        self.hushed += 1
        self.on, self.tail = False, True


class Ears(object):
    def __init__(self):
        self.next, self.resets, self.fed, self.only = ("partial", ""), 0, 0, ""

    def feed(self, data):
        self.fed += 1
        return self.next

    def stop_words(self, data, begin=False):
        return self.only

    def reset(self):
        self.resets += 1
        self.next = ("partial", "")


def scene(moving=True):
    bot, him, ears, sent = Robot(), Him(), Ears(), []
    bot.moving = moving
    lis = speech.Listener(lambda t, h: None, bot)
    lis.voice = him

    def hear(*got):
        ears.next = got
        lis._chunk(b"\x01\x10" * 1600, ears)
        while not (lis._now.empty() and lis._out.empty()):
            sent.append((lis._now if not lis._now.empty() else lis._out).get()[0])
    return bot, him, ears, sent, lis, hear


F = lambda t, c="", a="": ("final", t, c, a)
bot, him, ears, sent, lis, hear = scene()
him.on, him.words = True, "i drive forward to the couch"
hear("partial", "i drive forward")
hear(*F("i drive forward to the couch", "drive forward"))
check("he takes no orders from himself", sent == [] and bot.calls == [] and not him.hushed and lis.result == "")
hear("partial", "i drive emergency stop")
check("emergency stop works while he speaks, and silences him", bot.calls == ["estop"] and him.hushed == 1)
bot, him, ears, sent, lis, hear = scene()
him.on, him.words = True, "i drive forward to the couch"
hear("partial", "i drive forward twisty stop")
check("Twisty stop too", bot.calls == ["halt"] and him.hushed)
hear("partial", "i drive forward twisty stop emergency")
hear(*F("i drive forward twisty stop"))
check("and is not answered as a message", sent == [] and bot.calls == ["halt"], (sent, bot.calls))
bot, him, ears, sent, lis, hear = scene()
him.on, him.words, ears.only = True, "there is a long story", "emergency stop"
hear("partial", "there is a long gemstone")
hear("partial", "there is a long gemstone")
check("the ear for stop words alone is enough, and stops once", bot.calls == ["estop"] and him.hushed, bot.calls)
bot, him, ears, sent, lis, hear = scene(False)
him.on, him.words = True, "what is your name"
hear("partial", "what is your name")
him.on, him.tail = False, True
hear("partial", "what is your name my")
him.tail, him.asked = False, True
hear("partial", "what is your name my name is")
hear(*F("what is your name my name is eric"))
check("a quick answer to his question counts too", sent == ["my name is eric"], sent)
bot, him, ears, sent, lis, hear = scene(False)
him.on, him.words = True, "there is a long story"
hear("partial", "there is a long twisty stop")
check("at rest Twisty stop only silences him", bot.calls == [] and him.hushed)
hear("partial", "there is a long twisty stop emergency stop")
check("and an emergency stop right after it still counts", bot.calls == ["estop"], bot.calls)
bot, him, ears, sent, lis, hear = scene(False)
him.on, him.words = True, "there is a long story"
hear("partial", "there is a long twisty")
check("his name cuts in", him.hushed == 1)
him.tail = False
hear("partial", "there is a long twisty turn left")
hear(*F("there is a long twisty turn left", "[unk] twisty turn left", "turn left"))
check("and what follows is the order, without his own words", sent == ["turn left"], sent)
hear(*F("nice weather"))
check("then all is as before", sent == ["turn left"] and lis.result == "ignored")
bot, him, ears, sent, lis, hear = scene(False)
him.on, him.words = True, "there is a long story"
hear(*F("there is a long tooth", "twisty lower your arms", ""))
check("an order that only the pass with command words heard over him is not carried out", sent == [], sent)
hear(*F("a twisty what time", "twisty lower your arms", ""))
check("what the other one heard is taken", sent == ["what time"] , sent)
for said in ("quiet", "be quiet", "shut up please"):
    bot, him, ears, sent, lis, hear = scene(False)
    him.on, him.words = True, "blah"
    hear(*F("blah twisty " + said, "", ""))
    check("Twisty, %s: no answer to that" % said, him.hushed and sent == [] and lis.result == "quiet")
bot, him, ears, sent, lis, hear = scene(False)
him.on, him.words = True, "good day twisty at your service"
hear("partial", "good day twisty")
hear(*F("good day twisty at your service"))
check("his own name in his own mouth does nothing", not him.hushed and sent == [])
hear("partial", "good day twisty stop")
check("also when it sounds like a stop to him, while nothing moves", not him.hushed and bot.calls == [])
hear("partial", "good day twisty emergency stop")
check("an emergency stop counts even then", him.hushed == 1 and bot.calls == ["estop"], bot.calls)
bot, him, ears, sent, lis, hear = scene()
him.on, him.words = True, "good day twisty at your service"
hear("partial", "good day twisty stop")
check("and while he moves Twisty stop always stops him", him.hushed == 1 and bot.calls == ["halt"], bot.calls)
bot, him, ears, sent, lis, hear = scene(False)
him.on, him.words = True, "what is your name"
hear("partial", "what is your name")
him.on, him.tail = False, True
hear("partial", "what is your name")
hear("partial", "what is your name")
him.tail, him.asked, n = False, True, ears.fed
hear("partial", "what is your name")
check("when he is done his words are forgotten, and the sound after them is heard again", ears.resets == 1 and ears.fed == n + 4 and not lis._over, (ears.resets, ears.fed - n))
hear(*F("my name is eric"))
check("a name needs no wake word after his question", sent == ["my name is eric"], sent)
hear(*F("drive forward"))
check("an order does", sent == ["my name is eric"], sent)
him.asked = False
hear(*F("my name is eric"))
check("and later the name does too", len(sent) == 1)
bot, him, ears, sent, lis, hear = scene()
him.on, him.words = True, "i am on my way"
hear("partial", "i am on my way")
him.on, him.tail = False, True
hear("partial", "i am on my way emergency")
him.tail = False
hear("partial", "i am on my way emergency")
hear("partial", "i am on my way emergency stop")
check("an emergency stop begun over his last word is not lost", bot.calls == ["estop"] and ears.resets == 0, (bot.calls, ears.resets))
bot, him, ears, sent, lis, hear = scene(False)
lis._attention = time.monotonic() + 8
him.on = True
hear("partial", "turn left")
check("his own words are not the rest of somebody's sentence", lis._attention == 0.0)

# ---- a speakerphone that is plugged in while a camera listens
mics = [("plughw:1,0", "HD Webcam")]
speech.find_mic = lambda: mics[0]


class Mic(object):
    opened = []

    def __init__(self, device):
        Mic.opened.append(device)
        self.stdout = self.stderr = self

    def read(self, n=0):
        time.sleep(0.02)
        return b"\0\0" * (n // 2)

    def terminate(self):
        pass

    def communicate(self, timeout=None):
        pass


speech.open_mic = Mic
os.makedirs(speech.MODEL)
speech.Recognizer = lambda wake, extra=(): Ears()
lis = speech.Listener(lambda t, h: None).start()
wait(lambda: Mic.opened)
mics[0] = ("plughw:3,0", "Speakerphone")
check("he changes over to it", wait(lambda: Mic.opened[-1] == "plughw:3,0"), Mic.opened)
lis.stop()
shutil.rmtree(TMP, ignore_errors=True)
print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
