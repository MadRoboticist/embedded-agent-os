#!/usr/bin/env python3
"""
His voice: he says his answers out loud over a USB speaker, offline, with Piper.

Does nothing until there is a USB sound card with a speaker and his voice is installed (Settings, Voice, "Get this voice").
He says answers to what was spoken to him and what he tells by himself. Answers to typed messages only when that is switched on.

He hears himself. So speech.py takes nothing that is heard meanwhile for an order, except "emergency stop", "Twisty stop"
and his name, which also silences him. And he never says a sentence that would work as one of the two (see spoken()).

Installing needs no password and changes nothing in the system: everything is in models/voice on the SSD. Piper needs a
newer C library than Ubuntu 18.04 has. A private copy lies next to it and only Piper uses it, by being started through
that copy's own loader.

Environment: AGENT_SPEAKER names an ALSA device such as plughw:2,0.
Python 3.6 compatible. Test: test_voice.py
"""
import collections
import glob
import hashlib
import json
import os
import platform
import queue
import random
import re
import shutil
import signal
import subprocess
import tarfile
import tempfile
import threading
import time
import urllib.request
import wave

import numpy as np

import melody
import rest
import speech
import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "models", "voice")
SETTINGS = os.path.join(weight_index.INDEX_ROOT, "voice.json")
MACHINE = platform.machine()

_PIPER = "https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_%s.tar.gz"
_VOICES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/vits-piper-en_GB-%s.tar.bz2"
_UBUNTU = "http://ports.ubuntu.com/ubuntu-ports/pool/main/g/"
# (address, sha256). What differs from these is not installed.
PROGRAM = {
    "aarch64": (_PIPER % "aarch64", "fea0fd2d87c54dbc7078d0f878289f404bd4d6eea6e7444a77835d1537ab88eb"),
    "x86_64": (_PIPER % "x86_64", "a50cb45f355b7af1f6d758c1b360717877ba0a398cc8cbe6d2a7a3a26e225992"),
}
LIBRARIES = {
    "aarch64": [(_UBUNTU + "glibc/libc6_2.31-0ubuntu9_arm64.deb", "783130400addeedde4c32e020d8e6bb612d9c8296eea66c74f2f86cbc938c033"),
                (_UBUNTU + "gcc-10/libstdc++6_10-20200411-0ubuntu1_arm64.deb", "bf29481e8373a4da958104daeaf32bb05fa405121a3aa0bbfbbd5d462725df3c"),
                (_UBUNTU + "gcc-10/libgcc-s1_10-20200411-0ubuntu1_arm64.deb", "ac157ece7e0d41abf7c05309d8c85742f5f895a09c573add08152198390840ee")],
}
LOADER = "ld-linux-aarch64.so.1"
PRIVATE = (LOADER, "libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2", "librt.so.1", "libstdc++.so.6", "libgcc_s.so.1")
MODELS = {
    "vctk-medium": "abafd35bdab0a72a3c6b947228ae3cccdf3624db83313c77d1abb5cbc75e1f64",
    "alan-medium": "a48d4017da0f77668b27bed63fe6e04dd64c6397e1fadad4f460efb0ef7c9012",
    "northern_english_male-medium": "2bb2c1e709f58c11f17c693b3b38f500e110e7f54f2651774ec48b8d41f12c55",
}
# id: (name, note, model, speaker in it, pace: more is slower)
VOICES = {
    "surrey": ("Surrey, deep", "Free to use, also in a business", "vctk-medium", 76, 1.4),
    "surrey2": ("Surrey, lighter", "Free to use, also in a business", "vctk-medium", 95, 1.4),
    "southern": ("Southern, lively", "Free to use, also in a business", "vctk-medium", 60, 1.4),
    "midlands": ("Midlands, bright", "Free to use, also in a business", "vctk-medium", 69, 1.4),
    "alan": ("Alan", "Private use only, not for a business", "alan-medium", None, 1.1),
    "northern": ("Northern", "Free to use, also in a business", "northern_english_male-medium", None, 1.1),
}
ORDER = ["northern", "southern", "midlands", "surrey", "surrey2", "alan"]
FIRST = "northern"
# What he can be set to: (lowest, highest). pace and swing (rise and fall) in percent of the voice's own, pitch in semitones.
TUNING = {"pace": (60, 160), "pitch": (-4, 8), "swing": (40, 260)}
MANNERS = {"calm": {"pace": 100, "pitch": 0, "swing": 100}, "upbeat": {"pace": 120, "pitch": 1, "swing": 130},
           "happy": {"pace": 120, "pitch": 3, "swing": 170}}

LONGEST = 320           # characters of one answer. The rest is in the chat
TAIL_S = 0.7            # his last word is still in the room and in the recognizer
WARM_S = 180.0          # the program stays loaded this long after he spoke
QUIET_S = 5.0           # nobody wanted anything of his voice for so long: time to record what he may need while it isn't loaded
MAKE_S = 40.0           # for one sentence, while he trains
BUSY_S = 8.0            # so long he tries to get a speaker that something else has. The desktop lets go after 5 when it plays nothing
PULSE_ENDS = 4          # so often he ends a PulseAudio that has the speaker, or a new one that took it again, for one sentence
PULSE_AGAIN_S = 1.0     # after ending it he waits this long before ending the one that holds the speaker now
TONE_HZ = 48000
LEAD_S = 0.25           # many speakerphones swallow the first moment
ANSWER_S = 10.0         # after a question of his, a name counts without the wake word


class Problem(Exception):
    """Said to the user as it is."""


# ------------------------------------------------------------- what he says

_STOPS = re.compile(r"\bstop\b", re.I)


def spoken(text, wake):
    """[sentences] to say for an answer in the chat. None of them can work as a stop when he hears himself."""
    text = re.sub(r"```.*?(?:```|$)", " ", str(text or ""), flags=re.S)
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"(?m)^\s*(?:[-*#>]+|\d+[.)])\s+", "", text)
    text = text.replace(u"\u00b0", " degrees").replace("&", " and ").replace(u"\u2019", "'")
    text = re.sub(u"[\u201c\u201d]", '"', text)
    text = re.sub(r"[*_`#|<>~^{}\[\]\\]", " ", text)
    text = re.sub(u"[^\\s!-~\u00a1-\u024f\u2013\u2014\u2026]", " ", text)        # emojis
    # "emergency stop" works without his name, so he has other words for it.
    text = re.sub(r"\b(?:emergency[\s-]*stop|e[\s-]*stop)\b", "safety brake", text, flags=re.I)
    name = re.compile(r"\b%s\b" % r"\W+".join(re.escape(w) for w in wake.split()), re.I)
    out, size = [], 0
    for line in text.splitlines():
        for s in re.split(r"(?<=[.!?\u2026])[\"')]*\s+", " ".join(line.split())):
            s = s.strip(" -")
            if not re.search(r"\w", s) or (name.search(s) and _STOPS.search(s)):
                continue
            if size + len(s) > LONGEST:
                if not out:
                    out.append(s[:LONGEST].rsplit(" ", 1)[0])
                out.append("The rest is in the chat.")
                return out
            out.append(s)
            size += len(s)
    return out


# ------------------------------------------------------------- the speaker

def speakers(root="/proc/asound"):
    """[(ALSA device, name)] of the USB sound cards that can play, the likeliest first: a speakerphone, then one with a microphone too."""
    found = []
    for card in glob.glob(os.path.join(root, "card[0-9]*")):
        pcms = sorted(glob.glob(os.path.join(card, "pcm*p")))
        if not pcms or not os.path.exists(os.path.join(card, "usbid")):
            continue
        try:
            with open(os.path.join(pcms[0], "info")) as f:
                info = f.read()
        except (OSError, IOError):
            continue            # unplugged just now
        m = re.search(r"^name: *(.+)$", info, re.M)
        num = int(re.search(r"(\d+)$", card).group(1))
        dev = int(re.search(r"pcm(\d+)p$", pcms[0]).group(1))
        name = speech.card_name(root, num, m.group(1).strip() if m else "USB speaker")
        found.append((not re.search(r"speaker ?phone|conference", name, re.I), not glob.glob(os.path.join(card, "pcm*c")), num, "plughw:%d,%d" % (num, dev), name))
    return [f[3:] for f in sorted(found)]


def find_speaker(root="/proc/asound", wish=""):
    """(ALSA device, name) of the one he speaks through, or None. wish: the name of the one that a person chose, if it is there."""
    if os.environ.get("AGENT_SPEAKER"):
        return os.environ["AGENT_SPEAKER"], os.environ["AGENT_SPEAKER"]
    all_ = speakers(root)
    return next((s for s in all_ if s[1] == wish), all_[0] if all_ else None)


def _controls(device):
    """[(name, percent or None, whether it lets sound through)] of what the sound card can play louder, softer or not at all."""
    found = []
    for block in ("\n" + speech._out(["amixer", "-c", speech._card(device)])[1]).split("\nSimple mixer control ")[1:]:
        m = re.match(r"'([^']+)'", block)
        line = re.search(r"^ .*Playback (?:\d+ )?((?:\[[^\]]+\] ?)+)", block, re.M)
        if m and line and not re.search(r"mic|sidetone|capture|gain", m.group(1), re.I):
            percent = re.search(r"\[(\d+)%\]", line.group(1))
            found.append((m.group(1), int(percent.group(1)) if percent else None, "[off]" not in line.group(1)))
    return found


def open_up(device):
    """The sound card's own volume all the way up and not muted. How loud he is, he does himself."""
    for name, percent, _ in _controls(device):
        speech._out(["amixer", "-c", speech._card(device), "sset", name, "playback"] + (["100%"] if percent is not None else []) + ["unmute"])


def _tones(volume):
    """Two tones, half a second each, as loud as his voice."""
    t = np.arange(TONE_HZ // 2) / float(TONE_HZ)
    edge = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.02)       # without a click
    parts = [np.sin(2 * np.pi * hz * t) * edge * 14000 * (volume / 100.0) ** 2 for hz in (660, 880)]
    return np.concatenate([np.zeros(int(TONE_HZ * LEAD_S))] + parts + [np.zeros(TONE_HZ // 5)]).astype("<i2").tobytes()


def played(speaker, others):
    """After he has let himself be heard: what to look at if nobody heard it."""
    low = [c for c in _controls(speaker[0]) if not c[2] or c[1] is not None and c[1] < 50]
    return "Played two tones and his voice through %s without an error.%s Heard nothing? %s" % (
        speaker[1], " But its %s is %s." % (low[0][0], "muted" if not low[0][2] else "at %d%%" % low[0][1]) if low else "",
        "Choose the other one under \"Speaks through\"." if others else "Press \"Find the fault\".")


def beeps(n, rate, channels):
    """n short beeps, so that a person can tell which try was heard."""
    t = np.arange(int(rate * 0.18)) / float(rate)
    one = np.sin(2 * np.pi * 880 * t) * np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01) * 20000
    line = np.concatenate([np.zeros(int(rate * 0.4))] + [one, np.zeros(int(rate * 0.17))] * n + [np.zeros(int(rate * 0.2))])
    return np.repeat(line, channels).astype("<i2").tobytes()


def heard(data, n, rate=speech.RATE):
    """Whether these n beeps are in what a microphone recorded: the pitch, on and off in the same rhythm. None if it recorded nothing."""
    x = np.frombuffer(data[:len(data) // 2 * 2], "<i2").astype(float)
    step = rate // 100
    size = 6 * step                             # 60 ms, every 10 ms
    if len(x) < rate or np.abs(x).max() <= speech.SILENT_PEAK:
        return None
    t = np.arange(size) / float(rate)
    window = np.hanning(size)
    rows = np.array([x[i:i + size] for i in range(0, len(x) - size, step)])
    level = lambda hz: np.abs(rows.dot(window * np.exp(-2j * np.pi * hz * t))) / window.sum() * 2
    tone, other = level(880.0), np.mean([level(hz) for hz in (620.0, 740.0, 1020.0, 1140.0)], axis=0)
    loud = np.log((tone + 1.0) / (other + 1.0))
    # one more beep's place at both ends has to be quiet, so three beeps are not taken for two
    beat = np.array(([0.0] * 17 + [1.0] * 18) * (n + 1) + [0.0] * 17)[35:]
    beat = np.concatenate([np.zeros(35), beat, np.zeros(18)])
    if len(loud) < len(beat):
        return False
    on = beat > 0
    best = 0.0
    for i in range(len(loud) - len(beat) + 1):
        part = loud[i:i + len(beat)]
        if part.std() > 0 and np.median(part[on]) - np.median(part[~on]) > 0.9:
            best = max(best, np.corrcoef(part, beat)[0, 1])
    return bool(best > 0.7)


def _record(device, into):
    """Records with this microphone until the returned function is called."""
    proc = speech.open_mic(device)

    def read():
        while True:
            data = proc.stdout.read(4096)
            if not data:
                return
            into.append(data)
    t = threading.Thread(target=read, name="voice-ear")
    t.daemon = True
    t.start()

    def stop():
        proc.terminate()
        t.join(2.0)
        if t.is_alive():
            proc.kill()
            t.join(1.0)
        proc.wait()
        why = proc.stderr.read().decode("utf-8", "replace").strip()
        proc.stdout.close()
        proc.stderr.close()
        return why
    return stop


def verdict(ways, ears, got, silent=()):
    """What the other microphones say to it. got: {microphone: [heard() for each way]}, a fifth one is the first way once more.
    silent: (number, why) of those that could not be played at all."""
    ask = " Did you hear 1, 2, 3 or 4 beeps in a row, or none?"
    if not ears:
        return "Done. There is no other microphone to check it with." + ask
    good = [n for n in range(len(ways)) if any(got[e][n] for e in got)]
    names = " and ".join(ears)
    if len(good) == len(ways):
        return "The speaker works: %s heard all of the beeps." % names
    if good:
        text = "The speaker works only at times: %s heard number %s, but not %s." % (
            names, ", ".join(str(n + 1) for n in good), ", ".join(str(n + 1) for n in range(len(ways)) if n not in good))
        again = [got[e][len(ways)] for e in got if len(got[e]) > len(ways)]
        if 1 in [n for n, _ in silent]:
            text += " Number 1 could not be played: %s." % dict(silent)[1]
        elif any(again):
            text += " Number 1 was heard when it was played again at the end, so only the first sound got lost."
        elif again:
            text += " Number 1 wasn't heard the second time either, and that is the way he speaks."
        return text
    if all(v is None for e in got for v in got[e]):
        return "Done, but %s recorded nothing, so that proves nothing." % names + ask
    return "%s heard the room, but none of the beeps." % names + ask


def usb_way(device, sys_="/sys/class/sound"):
    """The USB devices from this sound card up to the TX1, and how each gets its power."""
    at, found = os.path.dirname(os.path.realpath(os.path.join(sys_, "card" + speech._card(device), "device"))), []
    while os.path.exists(os.path.join(at, "idVendor")) and len(found) < 8:
        get = lambda name: _text(os.path.join(at, name)).strip()
        try:
            power = "its own power" if int(get("bmAttributes"), 16) & 0x40 else "power from USB"
        except ValueError:
            power = "power unknown"
        found.append("%s %s:%s %s %s, %s, wants %s, %s Mbit/s, suspend %s/%s" % (
            os.path.basename(at), get("idVendor"), get("idProduct"), get("manufacturer"), get("product"), power, get("bMaxPower"), get("speed"),
            get("power/control"), get("power/runtime_status")))
        at = os.path.dirname(at)
    return "\n".join(found)


def facts(device, root="/proc/asound"):
    """What Linux knows of this sound device while it plays, for whoever looks for the fault."""
    card = os.path.dirname(os.path.dirname(_pcm(device, "p", root)))
    found = []
    for path in sorted(glob.glob(os.path.join(card, "stream*"))):
        found.append(_text(path).strip())
    for way in "pc":
        at = _pcm(device, way, root)
        found.append("%s: %s / %s" % ("plays" if way == "p" else "records", " ".join(_text(os.path.join(at, "hw_params")).split()),
                                      " ".join(_text(os.path.join(at, "status")).split())))
    return "\n".join(f for f in found if f)


def play(device, rate, channels=1):
    return subprocess.Popen(["aplay", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", str(channels), "-r", str(rate)],
                            stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)


def _pcm(device, way, root):
    """The folder of a sound device in /proc/asound, way: "p" plays, "c" records."""
    m = re.match(r"(?:plug)?hw:(\d+),(\d+)$", device)
    return os.path.join(root, "card%s" % m.group(1), "pcm%s%s" % (m.group(2), way), "sub0") if m else ""


def _text(path):
    try:
        with open(path) as f:
            return f.read()
    except (OSError, IOError):
        return ""


def holder(device, root="/proc/asound", procs="/proc"):
    """(process number, name) of the program that has the speaker open, or None."""
    m = re.search(r"^owner_pid *: *(\d+)", _text(os.path.join(_pcm(device, "p", root), "status")), re.M)
    return (int(m.group(1)), _text(os.path.join(procs, m.group(1), "comm")).strip() or "a program") if m else None


def mic_rate(device, root="/proc/asound"):
    """At how many Hz its microphone is recording now, or None. Some speakerphones have one clock for both."""
    for path in sorted(glob.glob(os.path.join(os.path.dirname(os.path.dirname(_pcm(device, "p", root))) or "-", "pcm*c", "sub0", "hw_params"))):
        m = re.search(r"^rate: (\d+)", _text(path), re.M)
        if m:
            return int(m.group(1))
    return None


def free_desktop(run=subprocess.Popen):
    """Ubuntu's desktop takes every sound card for itself, even if it plays nothing, and again whenever somebody else is done with one. Each time he had to
    wait some seconds for the speaker. So it is told to let go of the USB ones and to leave them alone (its profile "off", which it remembers). In Ubuntu's own
    sound settings they can be given back to it. Returns what it was told, for the log."""
    told = []
    env = dict(os.environ, LC_ALL="C")
    env.setdefault("XDG_RUNTIME_DIR", "/run/user/%d" % os.getuid())

    def ask(*args):
        p = run(["pactl"] + list(args), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
        try:
            return p.communicate(timeout=3)[0].decode("utf-8", "replace")
        except subprocess.TimeoutExpired:
            p.kill()
            told.append("%s: no answer" % args[0])
            return ""
    try:
        for line in ask("list", "short", "sinks").splitlines():
            name = (line.split("\t") + [""])[1]
            if name.startswith("alsa_output.usb"):
                ask("suspend-sink", name, "1")
        for line in ask("list", "short", "cards").splitlines():
            name = (line.split("\t") + [""])[1]
            if name.startswith("alsa_card.usb"):
                ask("set-card-profile", name, "off")
                told.append("leave %s alone" % name)
    except OSError:
        told.append("there is no pactl")
    return ", ".join(told) or "it knows no USB sound card, or is another user's"


def whose(pid, procs="/proc"):
    """Under which user and by what a program was started, for the log."""
    uid = re.search(r"^Uid:\s+(\d+)", _text(os.path.join(procs, str(pid), "status")), re.M)
    group = re.search(r"(?m)^1:[^:]*:(.*)$", _text(os.path.join(procs, str(pid), "cgroup")))
    return "user %s, %s" % (uid.group(1) if uid else "?", group.group(1) if group else "?")


def end_desktop_sound(who):
    """It was asked and still has the speaker, so end it. It also runs without the desktop, for the user who is logged in or under whom he runs, so turning
    the desktop off doesn't always help. It starts again when a program wants it. Returns what happened, for the log."""
    try:
        os.kill(who[0], signal.SIGTERM)
        return "ended it"
    except OSError as e:
        return "it can't be ended: %s" % e


def busy_words(who):
    if who is None:
        return "The speaker is taken, but no program says that it has it. Unplug it and plug it in again."
    if who[1].startswith("pulseaudio"):
        return "PulseAudio, the sound program of the TX1's Ubuntu, has the speaker, and he could not take it away from it. Restart the TX1, and send his log if it stays."
    return "Another program is using the speaker: %s." % who[1]


# ------------------------------------------------------------- installing

def _model_file(model):
    return os.path.join(DIR, model, "en_GB-%s.onnx" % model)


def installed(which):
    return os.path.isfile(os.path.join(DIR, "piper", "piper")) and os.path.isfile(_model_file(VOICES[which][2]) + ".json")


def fetch(url, sha, path, told):
    """Download with a check. told(bytes so far)"""
    h, n = hashlib.sha256(), 0
    try:
        with urllib.request.urlopen(url, timeout=60) as r, open(path, "wb") as f:
            while True:
                part = r.read(1 << 17)
                if not part:
                    break
                f.write(part)
                h.update(part)
                n += len(part)
                told(n)
    except (OSError, IOError) as e:
        if getattr(e, "errno", None) == 28:
            raise Problem("There is no room for it on the SSD.")
        raise Problem("The download failed. Is he on the internet? (%s)" % str(e)[:80])
    if h.hexdigest() != sha:
        raise Problem("The download arrived damaged or changed, so it was thrown away. Try again.")


def _unpack(path, into, wanted):
    """Files of the archive for which wanted(name) gives a relative path."""
    with tarfile.open(path) as t:
        for m in t:
            to = wanted(m.name)
            if not to or to.startswith("/") or ".." in to.split("/"):
                continue
            at = os.path.join(into, to)
            if m.issym():
                if "/" in m.linkname or not os.path.isdir(os.path.dirname(at)):
                    continue
                os.symlink(m.linkname, at)
            elif m.isfile():
                if not os.path.isdir(os.path.dirname(at)):
                    os.makedirs(os.path.dirname(at))
                with t.extractfile(m) as src, open(at, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                os.chmod(at, 0o755 if m.mode & 0o100 else 0o644)


def install(which, told=lambda text: None):
    """Download what this voice still needs. Nothing half done stays behind. Raises Problem."""
    if MACHINE not in PROGRAM:
        raise Problem("There is no voice for this kind of computer (%s)." % MACHINE)
    model = VOICES[which][2]
    if not os.path.isdir(DIR):
        os.makedirs(DIR)
    tmp = tempfile.mkdtemp(prefix=".new-", dir=DIR)
    try:
        if not os.path.isfile(os.path.join(DIR, "piper", "piper")):
            got = os.path.join(tmp, "a")
            fetch(PROGRAM[MACHINE][0], PROGRAM[MACHINE][1], got, lambda n: told("Program, %d MB" % (n >> 20)))
            new = os.path.join(tmp, "piper")
            _unpack(got, tmp, lambda n: n if n.startswith("piper/") else None)
            for url, sha in LIBRARIES.get(MACHINE, ()):
                fetch(url, sha, got, lambda n: told("Its libraries"))
                if subprocess.call(["dpkg-deb", "-x", got, os.path.join(tmp, "sys")]):
                    raise Problem("Could not unpack its libraries.")
            if LIBRARIES.get(MACHINE):
                os.mkdir(os.path.join(new, "lib"))
                for name in PRIVATE:
                    hits = [p for d in ("lib", "usr/lib") for p in glob.glob(os.path.join(tmp, "sys", d, "aarch64-linux-gnu", name))]
                    if not hits:
                        raise Problem("Its libraries are not complete: %s is missing." % name)
                    shutil.copy(hits[0], os.path.join(new, "lib", name))
                os.chmod(os.path.join(new, "lib", LOADER), 0o755)
            shutil.rmtree(os.path.join(DIR, "piper"), ignore_errors=True)
            os.rename(new, os.path.join(DIR, "piper"))
        if not os.path.isfile(_model_file(model) + ".json"):
            got = os.path.join(tmp, "m")
            fetch(_VOICES % model, MODELS[model], got, lambda n: told("Voice, %d MB" % (n >> 20)))
            told("Unpacking")
            base = "en_GB-%s.onnx" % model
            _unpack(got, os.path.join(tmp, "v"), lambda n: os.path.basename(n) if os.path.basename(n) in (base, base + ".json", "MODEL_CARD") else None)
            shutil.rmtree(os.path.join(DIR, model), ignore_errors=True)
            os.rename(os.path.join(tmp, "v"), os.path.join(DIR, model))
    except (OSError, IOError, tarfile.TarError) as e:
        raise Problem("There is no room for it on the SSD." if getattr(e, "errno", None) == 28 else "Could not install his voice: %s" % str(e)[:120])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


FIRST_PIECE = 32        # characters. A longer first sentence begins with a part of it, so that he starts to talk sooner
MAKING = 0.8            # as part of the time that it takes to say it: a careful guess for the TX1. Decides where a long sentence is made in parts


def _cut(line, at):
    return [line[:at].rstrip(), line[at:].strip()]


def quick(lines):
    """The same lines, but a long one is cut where one takes a breath anyway, if he would have to wait for it: the first one, so that he starts sooner,
    and one that takes longer to make than what comes before it takes to say. Never after a colon: "Wikipedia says:" is over long before the rest is made."""
    if not lines:
        return lines
    todo, out = list(lines), []
    if len(todo[0]) > FIRST_PIECE:
        cuts = [m.end() for m in re.finditer(r"[,;](?= )|(?= (?:and|but|or|because|so|which|while|then|with|next to|in front of) )", todo[0]) if 12 <= m.end() <= len(todo[0]) - 8]
        if cuts:
            todo[:1] = _cut(todo[0], next((c for c in reversed(cuts) if c <= FIRST_PIECE), cuts[0]))
    out.append(todo.pop(0))
    said, made = len(out[0]), 0         # characters: what he says before the next one, and what has to be made meanwhile
    while todo:
        line = todo.pop(0)
        most = said / MAKING - made     # so long it may be and still be ready in time
        cuts = [m.end() for m in re.finditer(r"[,;](?= )", line) if 12 <= m.end() <= len(line) - 8] if len(line) > most else []
        if cuts:
            line, rest = _cut(line, next((c for c in reversed(cuts) if c <= most), cuts[0]))
            todo.insert(0, rest)
        out.append(line)
        said, made = said + len(line), made + len(line)
    return out


def trim(sound, rate):
    """Without the silence that the voice program puts around every sentence, about half a second. A moment stays, for soft sounds like "s" and "f"."""
    x, step = np.frombuffer(sound, "<i2").astype(float), rate // 100
    if len(x) < 2 * step:
        return sound
    loud = np.sqrt((x[:len(x) // step * step].reshape(-1, step) ** 2).mean(1))
    on = np.nonzero(loud > 0.01 * loud.max())[0]
    if not len(on):
        return sound
    return sound[2 * step * max(0, on[0] - 4):2 * step * (on[-1] + 9)]


def program(which, pace_percent=100):
    """The command that turns lines of JSON into sound files."""
    """The command that turns lines of JSON into sound files."""
    name, note, model, speaker, pace = VOICES[which]
    home = os.path.join(DIR, "piper")
    cmd = [os.path.join(home, "piper")]
    if os.path.isdir(os.path.join(home, "lib")):
        cmd = [os.path.join(home, "lib", LOADER), "--library-path", os.path.join(home, "lib") + ":" + home] + cmd
    cmd += ["-q", "--json-input", "--model", _model_file(model), "--espeak_data", os.path.join(home, "espeak-ng-data")]
    cmd += ["--length_scale", "%.2f" % (pace * 100.0 / pace_percent)]
    # One core stays free for driving him, whatever he has to say.
    return (["taskset", "-c", "1-3"] if os.cpu_count() == 4 else []) + cmd


class Maker(object):
    """The program, loaded once for many sentences."""

    def __init__(self, which, pace=100):
        self.which, self.speaker = (which, pace), VOICES[which][3]
        self.dir = tempfile.mkdtemp(prefix="twisty-voice-", dir="/dev/shm" if os.access("/dev/shm", os.W_OK) else None)
        self._n, self._done = 0, queue.Queue()
        self._err = open(os.path.join(self.dir, "err"), "w+b")
        self._proc = subprocess.Popen(program(which, pace), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._err, cwd=self.dir)
        t = threading.Thread(target=self._read, name="voice-maker")
        t.daemon = True
        t.start()

    def _read(self):
        for line in self._proc.stdout:
            self._done.put(line.decode("utf-8", "replace").strip())
        self._done.put(None)

    def begin(self, sentence):
        """Returns the file it will be in. They come in the order they were begun."""
        self._n += 1
        path = os.path.join(self.dir, "%d.wav" % self._n)
        job = {"text": sentence, "output_file": path}
        if self.speaker is not None:
            job["speaker_id"] = self.speaker
        try:
            self._proc.stdin.write((json.dumps(job) + "\n").encode("utf-8"))
            self._proc.stdin.flush()
        except (OSError, IOError, ValueError):
            pass                # wait() tells
        return path

    def wait(self, path):
        """(rate, sound) of this file. Drops those before it that nobody wants any more."""
        end = time.monotonic() + MAKE_S
        while True:
            try:
                got = self._done.get(timeout=max(0.01, end - time.monotonic()))
            except queue.Empty:
                raise Problem("His voice takes too long. He may be short of memory.")
            if got is None:
                self._err.seek(0)
                why = self._err.read()[-300:].decode("utf-8", "replace").strip().splitlines()
                raise Problem("The voice program stopped%s" % (": " + why[-1][-120:] if why else "."))
            try:
                if got == path:
                    with wave.open(path) as w:
                        return w.getframerate(), w.readframes(w.getnframes())
            except (OSError, IOError, EOFError, wave.Error) as e:
                raise Problem("The voice program made no sound (%s)" % e)
            finally:
                try:
                    os.remove(got)
                except OSError:
                    pass

    def alive(self):
        return self._proc.poll() is None

    def close(self):
        self._proc.kill()
        self._proc.wait()
        for f in (self._proc.stdin, self._err):
            try:
                f.close()
            except (OSError, IOError):
                pass
        shutil.rmtree(self.dir, ignore_errors=True)


# ------------------------------------------------------------- he speaks

class Voice(object):
    def __init__(self, wake=lambda: speech.WAKE, maker=Maker, player=play, find=find_speaker, ready=installed, moving=lambda: False, all_=speakers):
        self._wake, self._make, self._player, self._find, self._ready = wake, maker, player, find, ready
        self._moving, self._all = moving, all_
        self.chatting = lambda: False   # whether chat mode is on: then his voice stays loaded
        self.music = None               # music.Music, which lets go of the speaker while he speaks
        self.first_s = 0.0              # how long it took from the answer to the first sound, the last time
        self.alone = False              # the microphone has to let go of the sound card for a moment (speech.py)
        self.facts, self._fault = "", None      # what the search for a fault found; the round it runs in
        self.tested = ""                # what came of that, until the next time
        self.speakers, self._test = [], None     # all that are there; the round in which he lets himself be heard for a person at the page
        self._lock = threading.Lock()
        self._todo = queue.Queue(6)
        self._quit = threading.Event()
        self._maker, self._proc = None, None
        self._ahead = None              # the thread that gets his next sentence ready while he says this one
        self._round = 0                 # goes up when he is silenced
        self._since, self._spoke = None, collections.deque(maxlen=40)       # since when he speaks, and when he did: [(from, to)]
        self._end, self.loudest = -99.0, 0
        self._asked = self._told = -99.0
        self.words = ""                 # what he is saying, in small letters
        self.speaker, self.note, self.getting = None, "", ""
        self._thread = None
        self.keep, self._unkept = [], 0     # sentences that he keeps recordings of, to say them while his voice isn't loaded; how often that failed
        self.set = {"on": True, "volume": 70, "voice": FIRST, "typed": False, "speaker": ""}
        self.set.update(MANNERS["happy"])
        try:
            with open(SETTINGS) as f:
                got = json.load(f)
            self.set.update((k, got[k]) for k in ("on", "typed") if isinstance(got.get(k), bool))
            if got.get("voice") in VOICES:
                self.set["voice"] = got["voice"]
            self.set.update((k, got[k]) for k, (lo, hi) in TUNING.items() if type(got.get(k)) is int and lo <= got[k] <= hi)
            if isinstance(got.get("speaker"), str):
                self.set["speaker"] = got["speaker"]
            if type(got.get("volume")) is int and 0 < got["volume"] <= 100:
                self.set["volume"] = got["volume"]
        except (OSError, IOError, ValueError, AttributeError):
            pass

    def start(self):
        self._thread = threading.Thread(target=self._run, name="voice")
        self._thread.daemon = True
        self._thread.start()
        return self

    def stop(self, wait_s=2.0):
        self._quit.set()
        self.hush()
        if self._thread is not None:
            self._thread.join(wait_s)

    @property
    def _busy(self):
        return self._since is not None

    @_busy.setter
    def _busy(self, on):
        now = time.monotonic()
        if on and self._since is None:
            self._since = now
        elif not on and self._since is not None:
            self._spoke.append((self._since, now))
            self._since = None

    # ------------------------------------------------------------- used by others

    def spoke_at(self, at, tail=True):
        """Whether he could be heard at that time, which may be some seconds ago."""
        since = self._since
        return since is not None and at >= since or any(a <= at < b + (TAIL_S if tail else 0.0) for a, b in list(self._spoke))

    def say(self, text, typed=False, asks=False, anyway=False):
        """Say it as soon as he is done with what he is saying. typed: it answers a typed message.
        asks: he wants to know a name. anyway: even while he sleeps."""
        why = "his voice is switched off" if not self.set["on"] else "it answers a typed message, and he doesn't speak those" if typed and not self.set["typed"] \
            else "he sleeps" if rest.asleep() and not anyway else "he is stopping" if self._quit.is_set() \
            else "there is no USB speaker" if self.speaker is None else "his voice isn't on him yet" if not self._ready(self.set["voice"]) else ""
        if why:
            print("[voice] not spoken, only in the chat: %s" % why)
            return False
        lines = quick(spoken(text, self._wake()))
        if not lines:
            print("[voice] not spoken, only in the chat: nothing in the answer can be said aloud")
            return False
        self._told = time.monotonic()
        try:
            self._todo.put_nowait((self._round, lines, asks))
        except queue.Full:
            print("[voice] not spoken, only in the chat: %d sentences were already waiting to be said" % self._todo.qsize())
            return False
        return True

    def _record_of(self, text):
        """The file of the recording of this sentence, in the voice and manner he has now."""
        how = json.dumps([self.set[k] for k in ("voice", "pace", "pitch", "swing")] + [" ".join(spoken(text, self._wake()))])
        return os.path.join(DIR, "recorded", hashlib.sha1(how.encode("utf-8")).hexdigest()[:20] + ".wav")

    def kept(self, text):
        """Whether he can say this without his voice being loaded."""
        return os.path.isfile(self._record_of(text))

    def _record(self):
        """He has nothing to say, and his voice is loaded: records one of the sentences to keep, if one is missing. Stops as soon as somebody wants something."""
        text = next((t for t in self.keep if not self.kept(t)), None)
        if text is None or self._unkept > 2 or self._ahead is not None and self._ahead.is_alive():
            return
        path, sound, rate = self._record_of(text), b"", 0
        try:
            for s in spoken(text, self._wake()):
                if not self._todo.empty() or self._moving() or self._quit.is_set():
                    return
                rate, part = self._maker.wait(self._maker.begin(s))
                part = trim(part, rate)
                try:
                    part = melody.shape(part, rate, self.set["pitch"], self.set["swing"] / 100.0)
                except Exception as e:
                    print("[voice] melody: %s" % e)
                sound += part + b"\0\0" * int(rate * 0.2)
            if path != self._record_of(text):
                return                          # another voice or manner was chosen meanwhile
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with wave.open(path + ".tmp", "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes(sound)
            os.replace(path + ".tmp", path)
            if all(self.kept(t) for t in self.keep):        # then those of another voice can go
                now = set(self._record_of(t) for t in self.keep)
                for old in glob.glob(os.path.join(DIR, "recorded", "*")):
                    if old not in now:
                        os.remove(old)
        except Exception as e:
            self._unkept += 1
            print("[voice] could not record a sentence: %s" % e)
            self._drop()

    def _play_kept(self, turn, text):
        """Says it from the recording. False if there is none."""
        try:
            with wave.open(self._record_of(text)) as w:
                rate, sound = w.getframerate(), w.readframes(w.getnframes())
        except (OSError, IOError, EOFError, wave.Error):
            return False
        sound = (np.frombuffer(sound, "<i2") * (self.set["volume"] / 100.0) ** 2).astype("<i2").tobytes()
        try:
            self.first_s = round(time.monotonic() - self._told, 1)
            print("[voice] first sound %.1f s after the answer, from a recording" % self.first_s)
            self._play(turn, text.lower(), b"\0\0" * int(rate * LEAD_S) + sound, rate)
        finally:
            self._end = time.monotonic()
            self._busy = False
        return True

    def hush(self, why=""):
        """Be quiet now, and forget what he still wanted to say. why: for the page, if he was just letting himself be heard."""
        with self._lock:
            if self._test == self._round and self._test is not None:
                self._test, self.tested = None, "He stopped in the middle, because %s." % (why or "something else came up")
            self._round += 1
            proc = self._proc
        self._asked = -99.0
        if proc is not None:
            try:
                proc.kill()
            except OSError:
                pass

    def speaking(self):
        """Whether what the microphone hears may be himself."""
        return self._busy or time.monotonic() - self._end < TAIL_S

    def busy(self):
        return self._busy

    def expects(self):
        """Whether he has just asked somebody for a name."""
        return not self._busy and time.monotonic() - self._asked < ANSWER_S

    def warm(self):
        """Somebody talks to him: load the program already, so that the answer comes sooner."""
        try:
            self._todo.put_nowait((self._round, [], False))
        except queue.Full:
            pass

    def state(self):
        return dict(self.set, first_s=self.first_s, speaker=self.speaker[1] if self.speaker else None, speakers=[s[1] for s in self.speakers], ready=self._ready(self.set["voice"]), speaking=self._busy,
                    note=self.note, tested=self.tested, facts=self.facts, getting=self.getting, manner=next((m for m in MANNERS if all(self.set[k] == v for k, v in MANNERS[m].items())), ""),
                    voices=[{"id": k, "name": VOICES[k][0], "note": VOICES[k][1], "here": self._ready(k)} for k in ORDER])

    def configure(self, data):
        """From the page: on, typed, volume, voice, manner or its parts (TUNING); get downloads the chosen voice, test lets him speak."""
        new = dict(self.set)
        for k in ("on", "typed"):
            if k in data:
                new[k] = data[k] is True
        if "volume" in data:
            v = data["volume"]
            if type(v) is not int or not 0 < v <= 100:
                return {"ok": False, "error": "The volume must be from 1 to 100."}
            new["volume"] = v
        if "speaker" in data:
            if data["speaker"] not in [s[1] for s in self.speakers]:
                return {"ok": False, "error": "That speaker isn't connected any more."}
            new["speaker"] = data["speaker"]
        if "voice" in data:
            if data["voice"] not in VOICES:
                return {"ok": False, "error": "There is no such voice."}
            new["voice"] = data["voice"]
        if "manner" in data:
            if data["manner"] not in MANNERS:
                return {"ok": False, "error": "He can be calm, upbeat or happy."}
            new.update(MANNERS[data["manner"]])
        for k, (lo, hi) in TUNING.items():
            if k in data:
                if type(data[k]) is not int or not lo <= data[k] <= hi:
                    return {"ok": False, "error": "That must be from %d to %d." % (lo, hi)}
                new[k] = data[k]
        if new != self.set:
            if any(new[k] != self.set[k] for k in ("on", "voice", "speaker")):
                self.hush()
            self.set = new
            self._look()
            try:
                with open(SETTINGS + ".tmp", "w") as f:
                    json.dump(new, f)
                os.replace(SETTINGS + ".tmp", SETTINGS)
            except (OSError, IOError) as e:
                return {"ok": False, "error": "Could not save the setting: %s" % e}
        if data.get("get") is True and not self._ready(new["voice"]):
            with self._lock:
                if self.getting:
                    return {"ok": False, "error": "He is already downloading."}
                self.getting = "Starting"
            t = threading.Thread(target=self._get, args=(new["voice"],), name="voice-install")
            t.daemon = True
            t.start()
        if data.get("fault") is True:
            if self.speaker is None or not new["on"]:
                return {"ok": False, "error": "Switch \"Speak\" on first, with a speaker connected."}
            if self._moving():
                return {"ok": False, "error": "Not while he moves: he can't hear \"stop\" for some seconds of this."}
            self.hush()
            with self._lock:
                self._fault, self.facts = self._round, ""
                self.tested = "He beeps and listens with his other microphones. This takes about 20 seconds."
            return {"ok": True}
        if data.get("test") is True:
            self.hush()
            self._test, self.tested, self.note = self._round, "Two tones, then his voice. Listen.", ""
            if not self.say("Good day. At your service.", anyway=True):
                self._test, self.tested = None, ""
                return {"ok": False, "error": "He can't speak now: " + ("switch \"Speak\" on first." if not new["on"] else "there is no USB speaker." if self.speaker is None
                                                                       else "this voice is not on him yet.")}
        return {"ok": True}

    def _get(self, which):
        def told(text):
            self.getting = text
        try:
            install(which, told)
            self.note = ""
            print("[voice] installed %s" % which)
        except Problem as e:
            self.note = str(e)
        except Exception as e:
            self.note = "Could not install his voice: %s" % str(e)[:120]
        self.getting = ""
        if not self.note and self.set["voice"] == which:
            self.say("Good day. At your service.", anyway=True)

    # ------------------------------------------------------------- his thread

    def _drop(self):
        if self._maker is not None:
            self._maker.close()
            self._maker = None

    def _find_fault(self, turn):
        """The same speaker in four ways: one beep for the first, two for the second and so on. The camera's microphone tells which were heard, or else a person."""
        device, name = self.speaker
        ears = [m for m in speech.mics() if speech._card(m[0]) != speech._card(device)]
        got = dict((e[0], []) for e in ears)
        log = ["Device: %s (%s)" % (name, device)]
        own, own_heard = next((m for m in speech.mics() if speech._card(m[0]) == speech._card(device)), None), None
        ways = [("as he speaks", 48000, 1), ("stereo, 44100 Hz", 44100, 2), ("stereo, its own volume at 40%", 48000, 2), ("stereo, while its own microphone records", 48000, 2)]
        plays, silent = list(ways), []
        log.append(usb_way(device))
        try:
            for n, (what, rate, channels) in enumerate(plays, 1):       # it may grow by one, see the end
                count = n if n <= len(ways) else 1
                if turn != self._round or self._moving():
                    self.tested = "Stopped, because he was told to be quiet or began to move."
                    return
                open_up(device)
                if n == 3:
                    for control, percent, _ in _controls(device):
                        if percent is not None:
                            speech._out(["amixer", "-c", speech._card(device), "sset", control, "playback", "40%"])
                self.alone = True               # he listens with one of them, and only one program can record from each
                who = holder(device)
                if who is not None:
                    log.append("\n%s had the speaker." % who[1])
                    if who[1].startswith("pulseaudio"):
                        log.append("It was told: %s" % free_desktop())
                end, ended = time.monotonic() + 5.0, False
                while (holder(device) or any(mic_rate(m[0]) for m in ears + [self.speaker])) and time.monotonic() < end:
                    who = holder(device)
                    if who and who[1].startswith("pulseaudio") and not ended and time.monotonic() > end - 3.0:
                        ended = True
                        log.append("It still had the speaker: %s" % end_desktop_sound(who))
                    time.sleep(0.1)
                if who is not None and holder(device) is None:
                    open_up(device)             # it may have left it muted
                sound, seen = beeps(count, rate, channels), []
                tapes = []
                for e in ears + ([own] if own and n == 4 else []):
                    tapes.append((e, []))
                    try:
                        tapes[-1] += (_record(e[0], tapes[-1][1]),)
                    except OSError:
                        pass
                time.sleep(0.5 if ears else 0)          # a microphone takes a moment to open
                with self._lock:
                    if turn == self._round:
                        self.words, self._busy = "", True
                        proc = self._proc = self._player(device, rate, channels)
                    else:
                        proc = None
                if proc is None:
                    for tape in tapes:
                        if len(tape) > 2:
                            tape[2]()
                    continue
                look = threading.Timer(0.6, lambda: seen.append(facts(device)))
                look.start()
                try:
                    why = (proc.communicate(sound, timeout=len(sound) / 2.0 / channels / rate + 6.0)[1] or b"").decode("utf-8", "replace").strip()
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    why = "it hangs"
                finally:
                    with self._lock:
                        self._proc = None
                    self._busy, self._end = False, time.monotonic()
                look.join()
                if proc.returncode:
                    who = holder(device)
                    silent.append((n, "%s had the speaker" % who[1] if who else (why.splitlines() or ["it failed"])[-1][-100:]))
                log.append("\n%d. %s: %s\n%s" % (n, what, why or ("no error" if not proc.returncode else "failed"), "".join(seen)))
                time.sleep(0.6)
                for tape in tapes:
                    why = tape[2]() if len(tape) > 2 else "no arecord"
                    data = b"".join(tape[1])
                    result = heard(data, count)
                    if tape[0] == own:
                        own_heard = result
                    else:
                        got[tape[0][0]].append(result)
                    log.append("%s: %s, %.1f s, loudest %d %s" % (tape[0][1], {True: "heard it", False: "did not hear it", None: "recorded nothing"}[result],
                                                                 len(data) / 2.0 / speech.RATE, np.abs(np.frombuffer(data[:len(data) // 2 * 2], "<i2").astype(int)).max() if len(data) > 1 else 0, why))
                if n == len(ways) and ears and not any(g[0] for g in got.values()) and any(any(g) for g in got.values()):
                    plays.append(("once more as he speaks, one beep", 48000, 1))       # was it the way, or only the first sound?
                time.sleep(0.6)
            log.append("\nVolume: %s" % (_controls(device) or "it has none of its own"))
            log.append(speech._out(["amixer", "-c", speech._card(device)])[1].strip())
            log.append("\nKernel:\n%s" % "\n".join([l for l in speech._out(["dmesg"])[1].splitlines() if re.search(r"usb|snd|audio|over-?current", l, re.I) and "usb_suspend_both" not in l][-20:]))
            self.tested = verdict(ways, [e[1] for e in ears], got, silent) + ("" if own is None else " The speaker's own microphone %s." % {
                True: "heard the beeps, so sound does come out", False: "works, but heard no beeps, which is normal: it takes its own sound out", None: "recorded nothing"}[own_heard]) + " The details are below."
        finally:
            self.alone = False
            open_up(device)
            self.facts = "\n".join(log)
            print("[voice] looked for the fault: %s\n%s" % (self.tested, self.facts))      # for his log

    def _look(self):
        found = self._find()
        self.speakers = self._all() or ([found] if found else [])
        self.speaker = next((s for s in self.speakers if s[1] == self.set["speaker"]), found) if found else None

    def _run(self):
        used, looked, known = 0.0, -99.0, None
        while not self._quit.is_set():
            now = time.monotonic()
            if now - looked > speech.SCAN_S:
                looked = now
                self._look()
                if self.speaker and self.speaker != known and self.set["on"]:
                    open_up(self.speaker[0])
                    known = self.speaker
                elif not self.speaker:
                    known = None
            if self._maker is not None and (now - used > WARM_S and not self.chatting() or not self.set["on"] or self.speaker is None or rest.asleep()):
                self._drop()
            if self._fault is not None:
                turn, self._fault = self._fault, None
                if self.speaker is not None and turn == self._round:
                    try:
                        if self.music is not None:
                            self.music.stop()
                        self._find_fault(turn)
                    except Exception as e:
                        self.tested = "The search failed: %s" % str(e)[:150]
                    self.words = ""
            try:
                item = self._todo.get(timeout=0.5)
            except queue.Empty:
                if self._maker is not None and time.monotonic() - max(used, self._end) > QUIET_S and self._maker.which == self._wanted() and not self._moving():
                    self._record()
                continue
            if item[0] != self._round or not self.set["on"] or self.speaker is None or not self._ready(self.set["voice"]):
                print("[voice] not spoken, only in the chat: %s" % ("he was told to be quiet before it was his turn" if item[0] != self._round
                      else "his voice is switched off" if not self.set["on"] else "there is no USB speaker" if self.speaker is None else "his voice isn't on him yet"))
                continue
            test = item[0] == self._test and bool(item[1])
            tones = False
            quiet = self.music if item[1] else None
            if quiet is not None:
                quiet.hold(True)
            try:
                if test:                        # tones first: they need no voice program, so they tell which of both is silent
                    open_up(self.speaker[0])    # something may have turned it down since
                    tones = self._play(item[0], "", _tones(self.set["volume"]), TONE_HZ)
                    self._busy, self._end = False, time.monotonic()
                if item[1] and not test and self._play_kept(item[0], " ".join(item[1])):
                    self.note = ""
                    continue
                if self._maker is not None and (self._maker.which != self._wanted() or not self._maker.alive()):
                    self._drop()
                if self._maker is None:
                    self._maker = self._make(*self._wanted())
                if item[1]:
                    self.loudest = 0
                    self._speak(*item)
                    self.note = ""
                    if test and item[0] == self._test and self.speaker:
                        self.tested = played(self.speaker, len(self.speakers) > 1) if self.loudest > 1000 else "The two tones were played, but his voice came out silent. Download it again: choose another voice and then this one."
            except Problem as e:
                self.note = str(e)
                print("[voice] %s" % e)
                self._drop()
            except Exception as e:
                self.note = "His voice failed: %s" % str(e)[:120]
                print("[voice] %s" % self.note)
                self._drop()
            finally:
                self._busy = False
                if quiet is not None:
                    quiet.hold(False)
                if test and item[0] == self._test:
                    self._test = None
                    if self.note:
                        self.tested = ("The two tones were played, but not his voice. " if tones else "") + self.note
                        self.note = ""
            used = time.monotonic()
        self._drop()

    def _wanted(self):
        return self.set["voice"], self.set["pace"]

    def _play(self, turn, words, sound, rate):
        """False if he was told to be quiet. While something else has the speaker he tries to get it for a few seconds."""
        end, asked, had = time.monotonic() + BUSY_S, 0, None
        ended, ended_at, came_back = [], -99.0, 0       # PulseAudio processes he ended for this sentence, when, and how often a new one took the speaker again
        while True:
            # As long as something else has the speaker he isn't heard, so he must not take what he hears for himself
            who = holder(self.speaker[0]) if self.speaker else None
            while who is not None and turn == self._round and time.monotonic() < end - BUSY_S / 8:
                had = who
                if who[1].startswith("pulseaudio"):
                    now = time.monotonic()
                    if asked == 0:
                        asked = 1
                        print("[voice] PulseAudio (%d, %s) has the speaker. Told it: %s" % (who[0], whose(who[0]), free_desktop()))
                    elif (not ended or now - ended_at >= PULSE_AGAIN_S) and len(ended) < PULSE_ENDS and now > end - BUSY_S + 2.0:
                        # It starts again when a program wants it, often at once and as a new process. Ending it only once left the new one holding the speaker.
                        if ended and who[0] not in ended:
                            came_back += 1
                            print("[voice] PulseAudio (%d) took the speaker again after he ended %d" % (who[0], ended[-1]))
                        if who[0] not in ended:
                            ended.append(who[0])
                        ended_at = now
                        print("[voice] PulseAudio (%d, %s) has the speaker. Told it: %s" % (who[0], whose(who[0]), end_desktop_sound(who)))
                time.sleep(0.2)
                who = holder(self.speaker[0]) if self.speaker else None
            if had is not None and who is None and self.speaker:
                open_up(self.speaker[0])        # who had it may have left it muted or turned down, and then he plays and nobody hears it
            with self._lock:
                if turn != self._round or self.speaker is None:
                    return False
                # words before busy: who hears him speak wants to know what he says
                self.words, self._busy = words, True
                device, began = self.speaker[0], time.monotonic()
                proc = self._proc = self._player(device, rate)
            why = b""
            try:
                why = proc.communicate(sound, timeout=len(sound) / 2.0 / rate + 5.0)[1] or b""
            except subprocess.TimeoutExpired:
                proc.kill()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:       # the sound card hangs. He goes on without this sentence
                    print("[voice] aplay can't be ended, the sound card hangs")
                why = b"it hangs"
            finally:
                with self._lock:
                    self._proc = None
            if turn != self._round:
                print("[voice] cut off while playing: he was told to be quiet")
                return False
            if not proc.returncode:
                if end - BUSY_S < began - 0.3:
                    print("[voice] the speaker was taken for %.1f s by %s" % (began - end + BUSY_S, had))
                print("[voice] played %.1f s%s" % (len(sound) / 2.0 / rate, " (PulseAudio had the speaker, ended %d times)" % len(ended) if ended else ""))
                return True
            why = why.decode("utf-8", "replace").strip()
            if "busy" not in why:
                raise Problem("The speaker did not play%s" % (": " + why.splitlines()[-1][-100:] if why else "."))
            with self._lock:
                self._since = None              # he wasn't heard, so nothing of it was himself
            who, hz = holder(device), mic_rate(device)
            had = who or had
            if time.monotonic() > end:
                print("[voice] the speaker %s is taken by %s, its microphone runs at %s Hz%s" % (device, who, hz,
                      "; PulseAudio was ended %d times and came back %d times" % (len(ended), came_back) if ended else ""))
                raise Problem(busy_words(who))
            if who is None and hz and hz != rate:
                old = np.frombuffer(sound, "<i2")
                n = int(len(old) * float(hz) / rate)
                if hz < rate:                   # what the lower rate can't carry would come back as a hiss
                    k = int(round(float(rate) / hz)) + 1
                    old = np.convolve(old, np.ones(k) / k, "same")
                sound, rate = np.interp(np.arange(n) * float(rate) / hz, np.arange(len(old)), old).astype("<i2").tobytes(), hz
                continue
            time.sleep(0.4)

    def _get_ready(self, maker, files, ready, over):
        """Each sentence in turn, trimmed and with its melody: (number, rate, sound, what went wrong). Rests while he moves: driving comes first."""
        for i, path in enumerate(files):
            while i and self._moving() and not over.wait(0.1):
                pass
            if over.is_set():
                return                  # the files are dropped by the next wait()
            try:
                rate, sound = maker.wait(path)
                sound = trim(sound, rate)
                try:
                    sound = melody.shape(sound, rate, self.set["pitch"], self.set["swing"] / 100.0)
                except Exception as e:          # then he says it in the voice's own melody
                    print("[voice] melody: %s" % e)
                ready.put((i, rate, sound, None))
            except Exception as e:
                ready.put((i, 0, b"", e))
                return

    def _speak(self, turn, lines, asks):
        if self._ahead is not None:
            self._ahead.join()          # after he was silenced it may still be at a sentence of before
        files = [self._maker.begin(s) for s in lines]
        ready, over = queue.Queue(), threading.Event()
        self._ahead = threading.Thread(target=self._get_ready, args=(self._maker, files, ready, over), name="voice-ahead")
        self._ahead.daemon = True
        self._ahead.start()
        said_n = 0
        try:
            for i in range(len(files)):
                if turn != self._round or i and self._moving():
                    print("[voice] stopped saying it after %d of %d parts: %s" % (said_n, len(files), "he was told to be quiet" if turn != self._round else "he moves, and he hears orders better when he is quiet"))
                    return
                if self._moving() and self._wake() in lines[i].lower():
                    print("[voice] a part with his name in it was left out while he moves: it could sound like '%s stop' to himself" % self._wake())
                    continue            # it would sound like "Twisty stop" to himself, and he would stop. It is in the chat
                n = -1
                while n < i:
                    if turn != self._round or i and self._moving():        # he hears orders better when he is quiet
                        print("[voice] stopped saying it after %d of %d parts: %s" % (said_n, len(files), "he was told to be quiet" if turn != self._round else "he moves, and he hears orders better when he is quiet"))
                        return
                    try:
                        n, rate, sound, wrong = ready.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    if wrong is not None:
                        raise wrong
                sound = (np.frombuffer(sound, "<i2") * (self.set["volume"] / 100.0) ** 2).astype("<i2").tobytes()
                self.loudest = max(self.loudest, int(np.abs(np.frombuffer(sound, "<i2").astype(int)).max()) if len(sound) > 1 else 0)
                if i == 0:
                    sound = b"\0\0" * int(rate * LEAD_S) + sound
                    self.first_s = round(time.monotonic() - self._told, 1)
                    print("[voice] first sound %.1f s after the answer" % self.first_s)
                if not self._play(turn, " ".join(lines).lower(), sound + b"\0\0" * int(rate * (0.2 if lines[i][-1:] in ".!?" else 0.03)), rate):
                    print("[voice] stopped saying it after %d of %d parts: he was told to be quiet" % (said_n, len(files)))
                    return
                said_n += 1
            if not said_n:
                print("[voice] not spoken, only in the chat: none of its %d parts could be said while he moves" % len(files))
            if asks:
                self._asked = time.monotonic()
        finally:
            over.set()
            self._end = time.monotonic()
            self._busy = False


VOICE = None


GREETINGS = ("%s at your service.", "%s here, ready when you are.", "Hello! %s is up and running.", "%s reporting for duty.", "Rise and shine, %s is awake.", "%s is back. What shall we do?")
_SAID = [None]


def greeting():
    """What he says when he has started or woken up: another one each time."""
    _SAID[0] = random.choice([g for g in GREETINGS if g != _SAID[0]])
    return _SAID[0] % ((VOICE._wake() if VOICE is not None else "") or "Twisty").title()


def greet(wait_s=90.0, loading=lambda: False):
    """Says so as soon as his speaker is there: after a start that takes a while. Doesn't wait for it itself.
    loading(): he can't hear yet. "At your service" would be wrong then, so that is waited for, at most five minutes."""
    def soon():
        end = time.monotonic() + 300.0
        while loading() and time.monotonic() < end and VOICE is not None:
            if VOICE._quit.wait(0.5):
                return
        end = time.monotonic() + wait_s
        while time.monotonic() < end and VOICE is not None and not VOICE._quit.is_set():
            if say(greeting()):
                return
            if VOICE._quit.wait(1.0):
                return
    if VOICE is not None and VOICE.set["on"] and not os.environ.get("AGENT_SIM_FROM"):
        t = threading.Thread(target=soon, name="greeting")
        t.daemon = True
        t.start()


def start(wake, moving):
    """wake() is his name at the moment, moving() whether anything drives him."""
    global VOICE
    if VOICE is None:
        VOICE = Voice(wake, moving=moving).start()
    return VOICE


def stop():
    if VOICE is not None:
        VOICE.stop()


def say(text, **how):
    """Never in the way of what he does: whatever goes wrong here, he only stays silent."""
    try:
        return VOICE is not None and VOICE.say(text, **how)
    except Exception as e:
        print("[voice] %s" % e)
        return False
