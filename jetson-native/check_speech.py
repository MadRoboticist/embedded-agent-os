#!/usr/bin/env python3
"""
Check the USB microphone and speech to text, step by step. Nothing is sent to the robot or saved.

  python3 jetson-native/check_speech.py              check, then show what is heard for 40 seconds
  python3 jetson-native/check_speech.py --play       also play your voice back on the green jack
  python3 jetson-native/check_speech.py --volume 80  set the microphone volume (percent) first

Stop the agent first: only one program can use the microphone at a time.

Python 3.6 compatible.
"""
import argparse
import array
import os
import re
import subprocess
import sys
import time

import robot_language
import speech

SECOND = speech.RATE * 2        # bytes
QUIET, LOUD = 1.5, 98.0         # percent of full scale


def ok(text):
    print("  OK    " + text)


def warn(text):
    print("  WARN  " + text)


def fail(text, fix):
    print("  FAIL  %s\n        %s" % (text, fix))
    sys.exit(1)


def peak(data):
    s = array.array("h", data[:len(data) // 2 * 2])
    return 100.0 * max(max(s), -min(s)) / 32768 if s else 0.0


def out(cmd):
    try:
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=10)
        return p.returncode, p.stdout.decode("utf-8", "replace")
    except (OSError, subprocess.TimeoutExpired) as e:
        return 1, str(e)


def capture_controls(card):
    """[(name, percent or None, on)] of the inputs in the sound card's mixer."""
    found = []
    for block in re.split(r"(?=^Simple mixer control )", out(["amixer", "-c", card])[1], flags=re.M):
        m = re.match(r"Simple mixer control '([^']+)'", block)
        line = re.search(r"^ .*Capture \d+ \[(\d+)%\].*$", block, re.M)
        if m and line:
            found.append((m.group(1), int(line.group(1)), "[off]" not in line.group(0).split("Capture")[-1]))
    return found


class Mic(object):
    def __init__(self, device):
        self.proc = speech.open_mic(device)

    def read(self):
        data = self.proc.stdout.read(speech.CHUNK)
        if len(data) == speech.CHUNK:
            return data
        why = self.proc.stderr.read().decode("utf-8", "replace").strip()
        if "busy" in why:
            fail("Another program is using the microphone.", "Stop the agent (Exit button in the web UI) and run this again.")
        if "ermission" in why or os.geteuid() and not os.access("/dev/snd", os.X_OK):
            fail("No permission to use the sound card.", "Run: sudo usermod -aG audio $USER   then log out and back in.")
        fail("Recording stopped: %s" % (why or "no data"), "Unplug the sound card, plug it back in and run this again.")

    def seconds(self, n):
        return b"".join(self.read() for _ in range(int(n * SECOND / speech.CHUNK)))

    def close(self):
        self.proc.kill()
        self.proc.communicate()


def main():
    ap = argparse.ArgumentParser(description="Check the USB microphone and speech to text.")
    ap.add_argument("--play", action="store_true", help="play your voice back on the green jack")
    ap.add_argument("--volume", type=int, metavar="PERCENT", help="set the microphone volume")
    ap.add_argument("--seconds", type=int, default=40, help="how long to listen (default 40)")
    args = ap.parse_args()

    print("1. Sound card")
    mic = speech.find_mic()
    if mic is None:
        fail("No USB microphone input found.", "Check the plug with: lsusb   and: arecord -l   Try another USB port.")
    device, name = mic
    ok("%s (%s)" % (name, device))
    m = re.search(r":(?:CARD=)?(\w+)", device)
    card = m.group(1) if m else "0"

    print("2. Microphone volume")
    controls = capture_controls(card)
    if args.volume is not None:
        for c in controls:
            code, text = out(["amixer", "-c", card, "sset", c[0], "%d%%" % min(100, max(0, args.volume)), "cap"])
            if code:
                warn("Could not set %s: %s" % (c[0], text.strip()[-100:]))
        controls = capture_controls(card)
    if not controls:
        warn("The sound card shows no microphone volume control. Going on without it.")
    for c in controls:
        if c[1] and c[2]:
            ok("%s at %d%%" % (c[0], c[1]))
        else:
            fail("%s is %s." % (c[0], "at 0%" if c[2] else "muted"), "Run this again with: --volume 80")

    print("3. Sound")
    rec = Mic(device)
    rec.seconds(0.5)                    # the click of switching on
    print("        Be quiet for 2 seconds...")
    noise = peak(rec.seconds(2))
    print("        Now talk for 4 seconds, from where you would normally stand...")
    voice = rec.seconds(4)
    rec.close()
    level = peak(voice)
    print("        background %.1f%%, your voice %.1f%%" % (noise, level))
    if level < 0.2:
        fail("No sound at all.", "Is the microphone in the jack with the microphone symbol (not the green one), and switched on?")
    if level < QUIET:
        warn("Very quiet. Get closer, or run this again with: --volume 100")
    elif level > LOUD:
        warn("Too loud, so it distorts. Run this again with: --volume 50")
    elif level < noise * 2:
        warn("Your voice is hardly louder than the background.")
    else:
        ok("Your voice comes through")
    if args.play:
        print("        Playing it back on the green jack...")
        p = subprocess.Popen(["aplay", "-q", "-D", device, "-t", "raw", "-f", "S16_LE", "-c", "1", "-r", str(speech.RATE)],
                             stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        why = p.communicate(voice)[1].decode("utf-8", "replace").strip()
        if p.returncode:
            warn("Playing failed: %s" % why[-120:])
        else:
            ok("Played. Did you hear yourself?")

    print("4. Speech model")
    if not os.path.isdir(speech.MODEL):
        fail("Not installed: %s" % speech.MODEL, speech.SETUP)
    lis = speech.Listener(lambda text, heard: None)
    lis.auto = False                    # only show, never send or log
    t0 = time.time()
    try:
        recognizer = speech.Recognizer(lis.wake)
    except ImportError as e:
        fail("Vosk is not installed (%s)." % e, speech.SETUP)
    except Exception as e:
        fail(str(e), speech.SETUP)
    ok("Loaded in %.1f s. Wake word: %s" % (time.time() - t0, lis.wake))

    w = lis.wake.capitalize()
    print("5. Voice to text, for %d seconds (Ctrl+C ends it). Twisty will not move." % args.seconds)
    print('        Try: "%s, turn left"   "%s, drive forward for two seconds"   "%s, stop"' % (w, w, w))
    heard = understood = 0
    rec = Mic(device)
    try:
        for _ in range(args.seconds * SECOND // speech.CHUNK):
            got = recognizer.feed(rec.read())
            if got[0] != "final" or not got[1]:
                continue
            heard += 1
            text = lis.final(*got[1:])
            if speech._ESTOP.search(got[1]):
                note, good = "EMERGENCY STOP", True
            elif text is None:
                note, good = ("wake word heard, waiting for the rest", True) if time.monotonic() < lis._attention else \
                    ("ignored, no wake word", False)
            else:
                cmd = robot_language.parse(text)
                note, good = ("robot command: " if cmd else "chat message: ") + text, True
            understood += good
            print('        heard "%s"  ->  %s' % (got[1], note))
    except KeyboardInterrupt:
        print("")
    finally:
        rec.close()

    print("Result")
    if understood:
        ok("Working: %d of %d sentences were meant for %s. Start the agent and talk to him." % (understood, heard, w))
        return 0
    if heard:
        fail("He hears words but not his wake word.", "Speak closer and start with \"%s\". You can change the wake word on the Controls page." % w)
    fail("No words were recognized.", "If step 3 showed a warning, fix that first. Otherwise speak closer to the microphone.")


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
