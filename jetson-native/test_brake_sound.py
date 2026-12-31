#!/usr/bin/env python3
"""brake_sound.py: a recording of all microphones and the stick. With made-up microphones and a made-up robot."""
import array
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import wave
import zipfile

TMP = tempfile.mkdtemp(prefix="brakes-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brake_sound
import speech

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    PASS, FAIL = PASS + bool(cond), FAIL + (not cond)
    print("PASS" if cond else "FAIL", name, "" if cond else detail)


# In place of arecord: 0.1 s of sound every 0.1 s, or a sound card that is taken
SOUND = "import sys,time\nwhile True:\n    sys.stdout.buffer.write(b'\\x00\\x10' * 1600); sys.stdout.flush(); time.sleep(0.1)"
TAKEN = "import sys; sys.stderr.write('arecord: main:788: audio open error: Device or resource busy'); sys.exit(1)"
opened, plugged = [], [("plughw:2,0", "P10S"), ("plughw:3,0", "Webcam")]


def open_mic(device):
    opened.append(device)
    return subprocess.Popen([sys.executable, "-c", TAKEN if device == "taken" else SOUND], stdout=subprocess.PIPE, stderr=subprocess.PIPE)


class Robot(object):
    def __init__(self):
        self.taps = []


class Listener(object):
    on, mic, voice = True, "P10S", None


speech.mics, speech.open_mic = lambda root="": list(plugged), open_mic
robot = Robot()
rec = brake_sound.Recorder(lambda: robot, os.path.join(TMP, "brakes"))
check("nothing to download at first", rec.zip() is None and not rec.state()["file"])

speech.LISTENER = Listener()
check("it starts", rec.start()["busy"])
check("the microphone of his hearing is not opened a second time", opened == ["plughw:3,0"] and len(speech.TAPS) == 1, opened)
check("a second press changes nothing", rec.start()["busy"] and opened == ["plughw:3,0"] and len(speech.TAPS) == 1)


class Stream(object):
    n = 5
    def read(self, size):
        self.n -= 1
        return b"\x00\x20" * (size // 2) if self.n >= 0 else b""


heard = []
speech.Tape(Stream(), lambda data, at: heard.append(at))
for x in (0, 3, 40, 60, 60, 0, 0, 50, 0):           # two pushes, and a stick that rests off center
    robot.taps[0](time.monotonic(), {"x": x, "y": 0, "dial": 2, "source": "xbox", "reply": "FE54"}, [(time.monotonic(), {"ok": True, "a": [1, 2, 3]})])
    time.sleep(0.05)
time.sleep(0.6)
st = rec.stop()
check("it ends", not st["busy"] and st["file"] and robot.taps == [] and speech.TAPS == [], st)
check("his hearing got all of its sound, too", len(heard) == 5, heard)
check("two pushes are counted", st["pushes"] == 2, st)
check("both microphones have sound, and he says how loud", [m["name"] for m in st["mics"]] == ["P10S", "Webcam"] and st["mics"][0]["seconds"] == 0.5 and
      st["mics"][1]["seconds"] > 0.3 and [m["loudest"] for m in st["mics"]] == [25, 13] and st["mics"][0]["his_hearing"], st["mics"])
z = zipfile.ZipFile(io.BytesIO(rec.zip()))
check("one file with everything", sorted(z.namelist()) == ["1.wav", "2.wav", "about.json", "log.jsonl"], z.namelist())
w = wave.open(io.BytesIO(z.read("1.wav")))
check("the sound is as it was", w.getframerate() == 16000 and w.getnframes() == 8000 and set(array.array("h", w.readframes(8000))) == {8192})
rows = [json.loads(r) for r in z.read("log.jsonl").decode().splitlines()]
check("the stick is in it, once for each change", [r["stick"][0] for r in rows if "stick" in r] == [0, 3, 40, 60, 0, 50, 0], rows)
check("the motion sensor, too", sum("imu" in r for r in rows) == 9)
check("the log tells when each bit of sound came", sum(r["n"] for r in rows if r.get("mic") == "1.wav") == 8000 and all(0 <= r["t"] < 5 for r in rows))

plugged[1] = ("taken", "Webcam")
rec.start()
time.sleep(0.6)
st = rec.stop()
check("a microphone that is taken is told, and the rest is kept", "using the microphone" in st["mics"][1]["error"] and st["file"], st)

speech.LISTENER, plugged[1] = None, ("plughw:3,0", "Webcam")
del opened[:]
brake_sound.LONGEST_S = 0.5
rec.start()
time.sleep(1.5)
check("without his hearing both are opened, and it ends by itself", len(opened) == 2 and not rec.busy() and all(m.proc.poll() is not None for m in rec.mics) and rec.state()["file"])
plugged[:] = []
check("without a microphone he says so", "no USB microphone" in rec.start()["error"])

print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
