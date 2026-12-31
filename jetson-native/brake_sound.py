#!/usr/bin/env python3
"""
Records his brakes: what every microphone hears, together with the stick, so that it can be found out whether he could hear them.

His brake clicks when it opens and when it closes, and the wheelbase doesn't tell either (BRAKE.md). A person presses Record under Settings,
Driving and arms, drives a few short moves and downloads one file. Best with the Xbox: the Mega tells each change of its stick at once, but that
of the page and of the built-in joystick only 5 times a second, too rarely for quick taps. In it:
  1.wav, 2.wav ...   16 kHz, 16 bit, one for each USB microphone
  log.jsonl          {"t", "mic", "n"}: when that microphone's next n samples had come in. The sound itself is up to about 0.2 s older
                     {"t", "stick": [x, y, dial], "by", "reply"}: what the wheels were told, and the wheelbase's answer
                     {"t", "imu": {...}}: the motion sensor, which may feel the click
                     {"t", "speaks": true}: he spoke, or played music
  about.json         names of the microphones, and which one his hearing uses

The microphone that his hearing uses is not opened a second time, which it would refuse: speech.py passes its sound on. The others get a small
program of their own (arecord) for as long as this runs. He hears the clicks himself in brake_ear.py. This is for finding out more.
Only the newest recording is kept. Test: test_brake_sound.py. Python 3.6 compatible.
"""
import array
import collections
import io
import json
import os
import shutil
import threading
import time
import wave
import zipfile

import speech
import weight_index

ROOT = os.path.join(weight_index.INDEX_ROOT, "brakes")
LONGEST_S = 180.0
PUSHED = 10                     # percent of the stick. Less is a stick that rests off center


class Mic(object):
    """One microphone and its file."""

    def __init__(self, folder, number, name, his):
        self.name, self.his, self.file = name, his, "%d.wav" % number
        self.bytes, self.peak, self.error, self.proc = 0, 0, "", None
        self.wav = wave.open(os.path.join(folder, self.file), "wb")
        self.wav.setnchannels(1)
        self.wav.setsampwidth(2)
        self.wav.setframerate(speech.RATE)

    def about(self):
        return {"name": self.name, "file": self.file, "his_hearing": self.his, "seconds": round(self.bytes / 2.0 / speech.RATE, 1),
                "loudest": int(round(self.peak / 327.67)), "error": self.error}


class Recorder(object):
    def __init__(self, robot=lambda: None, folder=ROOT):
        self._robot, self._folder = robot, folder
        self._lock = threading.Lock()
        self._new = collections.deque()         # (when, what, value) from the threads of others, which must not wait for the disk
        self._quit, self._thread = threading.Event(), None
        self._his = None                        # what is among speech.TAPS
        self.mics, self.pushes, self.began, self.error = [], 0, 0.0, ""

    def busy(self):
        return self._thread is not None and self._thread.is_alive()

    def start(self):
        with self._lock:
            if self.busy():
                return self.state()
            robot, lis = self._robot(), speech.LISTENER
            found = speech.mics()
            if not found:
                return {"ok": False, "error": "He finds no USB microphone."}
            if robot is None:
                return {"ok": False, "error": "He has no contact with his wheels, so the stick could not be recorded."}
            shutil.rmtree(self._folder, ignore_errors=True)
            try:
                os.makedirs(self._folder)
                self.mics = [Mic(self._folder, n + 1, name, lis is not None and lis.on and lis.mic == name) for n, (_, name) in enumerate(found)]
                log = open(os.path.join(self._folder, "log.jsonl"), "w")
            except (OSError, IOError) as e:
                return {"ok": False, "error": "It can't be saved: %s" % e}
            self._new.clear()
            self._quit.clear()
            self.pushes, self.began, self.error = 0, time.monotonic(), ""
            for mic, (device, _) in zip(self.mics, found):
                if mic.his:
                    self._his = self._tap(mic)
                    speech.TAPS.append(self._his)
                    continue
                try:
                    mic.proc = speech.open_mic(device)
                except OSError as e:
                    mic.error = str(e)
                    continue
                threading.Thread(target=self._read, args=(mic,), name="brake-sound", daemon=True).start()
            robot.taps.append(self._stick)
            self._thread = threading.Thread(target=self._run, args=(robot, log), name="brake-sound", daemon=True)
            self._thread.start()
        return self.state()

    def stop(self):
        self._quit.set()
        t = self._thread
        if t is not None:
            t.join(5.0)
        return self.state()

    # ---- called by others: the microphone's thread and the one that drives him

    def _tap(self, mic):
        return lambda data, at: self._new.append((at, mic, data))

    def _stick(self, now, stat, imu):
        self._new.append((now, "stat", stat))
        for at, line in imu or ():
            self._new.append((at, "imu", line))

    # ----

    def _read(self, mic):
        while not self._quit.is_set():
            data = mic.proc.stdout.read(speech.CHUNK)
            if len(data) < speech.CHUNK:
                if not self._quit.is_set():
                    mic.error = speech.mic_trouble(mic.proc.stderr.read().decode("utf-8", "replace").strip()).replace(" Trying again.", "")
                return
            self._new.append((time.monotonic(), mic, data))

    def _run(self, robot, log):
        last, pushed, spoke = None, False, False
        try:
            while True:
                over = self._quit.wait(0.25) or time.monotonic() - self.began > LONGEST_S
                lis = speech.LISTENER
                if lis is not None and lis.voice is not None:
                    speaks = bool(lis._own_voice())
                    if speaks != spoke:
                        spoke = speaks
                        log.write(json.dumps({"t": round(time.monotonic() - self.began, 3), "speaks": speaks}) + "\n")
                while self._new:
                    at, what, value = self._new.popleft()
                    row = {"t": round(at - self.began, 3)}
                    if isinstance(what, Mic):
                        what.wav.writeframes(value)
                        what.bytes += len(value)
                        s = array.array("h", value)
                        what.peak = max(what.peak, max(s), -min(s))
                        row.update(mic=what.file, n=len(value) // 2)
                    elif what == "imu":
                        row["imu"] = value
                    else:
                        st = value or {}
                        new = [st.get("x") or 0, st.get("y") or 0, st.get("dial") or 0], st.get("source"), st.get("reply")
                        if new == last:
                            continue
                        last = new
                        row.update(stick=new[0], by=new[1], reply=new[2])
                        far = max(abs(new[0][0]), abs(new[0][1])) >= PUSHED
                        self.pushes += far and not pushed
                        pushed = far
                    log.write(json.dumps(row) + "\n")
                if over:
                    break
        except (OSError, IOError, ValueError) as e:
            self.error = "It could not be saved: %s" % e
        finally:
            self._quit.set()
            robot.taps.remove(self._stick)
            if self._his is not None:
                speech.TAPS.remove(self._his)
                self._his = None
            for mic in self.mics:
                if mic.proc is not None:
                    mic.proc.terminate()
                    try:
                        mic.proc.wait(2)
                    except Exception:
                        mic.proc.kill()
                        mic.proc.wait()
                try:
                    mic.wav.close()
                except (OSError, IOError):
                    pass
            try:
                log.close()
                with open(os.path.join(self._folder, "about.json"), "w") as f:
                    json.dump({"mics": [m.about() for m in self.mics], "pushes": self.pushes, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            except (OSError, IOError) as e:
                self.error = "It could not be saved: %s" % e

    def state(self):
        busy = self.busy()
        return {"ok": True, "busy": busy, "seconds": int(time.monotonic() - self.began) if busy else 0, "longest": int(LONGEST_S), "pushes": self.pushes,
                "mics": [m.about() for m in self.mics], "error": self.error, "file": not busy and os.path.exists(os.path.join(self._folder, "about.json"))}

    def zip(self):
        """The recording as one file, or None."""
        if self.busy() or not os.path.exists(os.path.join(self._folder, "about.json")):
            return None
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
            for name in sorted(os.listdir(self._folder)):
                z.write(os.path.join(self._folder, name), name)
        return out.getvalue()


RECORDER = None


def start(robot):
    global RECORDER
    RECORDER = Recorder(robot)
    return RECORDER
