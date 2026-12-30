#!/usr/bin/env python3
"""Tests for sleeping, waking, restarting and shutting down by words (rest.py, agent_server.py). Python 3.6 compatible."""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
TMP = tempfile.mkdtemp(prefix="tx1_rest_test_")
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_TEST_NO_EXIT="1", AGENT_SKIP_LLAMA_RESTART="1", AGENT_CAN_UPDATE="1", ROBOT_BASE="0")

import numpy as np

import agent_server
import rest
import voice
import robot_language
import speech
import trt_detector
import vision_detector

N = [0, 0]


def check(name, ok, detail=""):
    N[0 if ok else 1] += 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


def wait(f, s=6.0):
    end = time.time() + s
    while time.time() < end:
        if f():
            return True
        time.sleep(0.03)
    return bool(f())


def what(text):
    return (robot_language.parse(text) or {}).get("what")


# ---- words
for w, says in {"poweroff": ["shut down", "Twisty, shut yourself down.", "power off", "shutdown", "turn yourself off", "please shut down the computer", "shut down the TX1", "shut down now"],
                "restart": ["restart", "restart yourself", "Restart the robot"], "reboot": ["reboot", "reboot yourself", "restart the computer", "restart the tx1", "can you reboot please"],
                "sleep": ["go to sleep", "sleep", "Twisty, go to sleep now"], "wake": ["wake up", "Twisty, wake up!"]}.items():
    check("words for " + w, all(what(t) == w for t in says), [(t, what(t)) for t in says])
for t in ("did you shut down", "shut down the lights", "shut the door", "how do I restart the computer", "don't shut down", "never go to sleep", "is my brother asleep", "turn off", "the cat went to sleep",
          "restart the training", "shut down in ten minutes", "why did you reboot", "resume", "don't restart", "wake up the wheels"):
    check("no such command: " + t, what(t) is None, what(t))
check("and nobody can give these words another meaning", robot_language.custom_check("go to sleep", "turn left")[2] and robot_language.custom_check("reboot", "turn left")[2])


class Base(object):
    """Stands in for robot_service.SERVICE."""
    def __init__(self):
        self.did, self.by, self.agent = [], None, False
        self.auto = True

    def halt(self, by_controls=False):
        self.did.append("halt")
        return {"ok": True, "message": "Stopped."}

    def stop_all(self, by_controls=False):
        self.did.append("stop_all")
        return {"ok": True, "message": "Stopped."}

    def disarm(self):
        self.did.append("disarm")

    def status(self):
        return {"stat": {"autonomy": self.auto}}

    def human_control(self):
        return self.by

    def agent_moving(self):
        return self.agent

    def others_moving(self):
        return self.by["by"] if self.by and self.by["by"] != "web" and abs(self.by["x"]) > 10 else None

    def wheels(self):
        return 0, 0, 0

    def paused(self):
        return False


class Cap(object):
    open = []

    def __init__(self, name):
        self.name = name
        Cap.open.append(name)

    def read(self):
        time.sleep(0.02)
        return True, np.random.randint(60, 200, (48, 64, 3)).astype(np.uint8)

    def release(self):
        Cap.open.remove(self.name)


vision_detector.garbled = lambda f: False
vision_detector.usb_cameras = lambda: [{"id": "usb", "name": "USB", "device": 1}]
vision_detector.has_csi = lambda: True
vision_detector.open_camera = lambda label, device=None: (Cap(device or "csi"), np.zeros((48, 64, 3), np.uint8), "")
svc = agent_server.robot_service.SERVICE = Base()
V = agent_server.VISION = vision_detector.VisionSystem()
V.start()
second = V.second = vision_detector.SecondCamera(V)
second.start()
sent = []
lis = speech.LISTENER = speech.Listener(lambda text, heard: sent.append(text), svc, agent_server.robot_plan_waiting)
lis.mic, lis._thread = "USB Audio", None
exits, asked = [], []
agent_server.schedule_exit = lambda server, delay=0.35: exits.append(agent_server.POWEROFF[0])
agent_server.stop_everything = lambda reset_base=False, stand_still=False: exits.append((reset_base, stand_still)) or ({}, False)
agent_server.update.request_restart = lambda: asked.append(1) or {"ok": True}
can = [True]
agent_server.update.service_can_power = lambda: can[0]
agent_server.update.can_sudo = lambda: can[0]
agent_server.POWER_WAIT_S = 0.6
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()


def post(path, **data):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (server.server_port, path), json.dumps(data).encode(), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=20).read().decode())


def say(text, **more):
    return post("/api/chat", message=text, **more).get("reply")


both = lambda: V.fresh_frame() is not None and second.frame() is not None
check("awake: both cameras run", wait(both) and sorted(map(str, Cap.open)) == ["1", "csi"], Cap.open)

# ---- shutting down and restarting
r = say("shut down", heard="shut down")
check("shut down: he stops, and says how to keep him on", "cancel" in r and svc.did[-1] == "halt" and not exits, (r, svc.did))
check("\"cancel\" counts without his name now", agent_server.robot_plan_waiting() and lis.final("cancel", "[unk]") == "cancel")
lis._now.get_nowait()
check("cancel: he stays on", say("cancel") == "OK, I stay on." and not wait(lambda: exits, 1.0), exits)
say("reboot")
check("so does stop", say("stop", heard="stop") == "OK, I stay on." and not wait(lambda: exits, 1.0), exits)
say("shut down")
time.sleep(0.3)
say("cancel")
say("reboot")
check("a canceled one doesn't come back with the next", not wait(lambda: exits, 0.45), exits)
check("reboot: he stops everything first, then the TX1 restarts", wait(lambda: len(exits) == 2) and exits == [(False, True), "reboot"], exits)
del exits[:]
agent_server.POWEROFF[0] = None
say("restart")
check("restart: himself and the base controller", wait(lambda: len(exits) == 2) and exits == [(True, True), None] and asked == [1], (exits, asked))
del exits[:]
can[0] = False
check("not allowed: he says so at once and stays on", "cancel" not in say("shut down") and agent_server.POWER_SAID[0] is None and not wait(lambda: exits, 0.8))
can[0] = True
check("it was only for an API: nothing happens", agent_server.POWER_SAID[0] is None)

lis.final("please the show me the town", "twisty shut down", "show me the town")
check("a longer sentence forced into command words doesn't switch him off", lis._now.empty() and lis._out.get_nowait()[0] == "show me the town")
check("a short one that was misheard does", lis.final("with the removed", "twisty reboot", "removed") == "reboot" and lis._now.get_nowait()[0] == "reboot")

# ---- sleeping
trt_detector.note_user_activity()
svc.by = {"by": "xbox", "x": 60, "y": 0, "left": 0, "right": 0}
check("while somebody drives him he stays awake", "stay awake" in say("go to sleep") and not rest.asleep())
svc.by = {"by": "xbox", "x": 0, "y": 0, "left": 0, "right": 0}
del svc.did[:]
r = say("go to sleep", heard="go to sleep")
check("he says how to wake him", "Twisty, wake up" in r and rest.asleep(), r)
check("he gave up control", svc.did == ["halt", "disarm"], svc.did)
check("both cameras are closed", wait(lambda: not Cap.open), Cap.open)
check("no old picture is left", V.fresh_frame() is None and second.frame() is None and V.camera_error == rest.NOTE, V.camera_error)
check("the detector has left the memory", wait(trt_detector.daemon_paused) and agent_server.perception_tick(lambda: b"x") == "asleep" and trt_detector.trt_should_pause(False) == (True, "asleep"))
now = time.time()
check("training doesn't wait for him to be idle", now - agent_server.LAST_ACTIVITY_TS[0] > agent_server.idle_learn_seconds() and not trt_detector.is_user_active(now))
began = []
agent_server.weight_index.llama_health = lambda *a, **k: True
agent_server.agent_router.get_idle_auto_learn = lambda: True
agent_server.exam.start = lambda **k: None
agent_server.practice.start = lambda t: began.append(t) or True
check("he practises at once", agent_server.use_idle_time() and began)

for t, c in (("twisty drive forward", "twisty drive forward"), ("twisty shut down", "twisty shut down"), ("wake up", "[unk]"), ("we have to wake up early", "[unk]"), ("twisty", "twisty"), ("twisty what time is it", "twisty [unk]")):
    check("asleep he doesn't react to: " + t, lis.final(t, c, "") is None and lis._now.empty() and lis._out.empty() and rest.asleep())
check("and what he heard shows nowhere", lis.status()["asleep"] and "early" not in lis.heard and not lis._missed, lis.heard)
svc.estop = lambda: svc.did.append("estop")
lis.final("emergency stop", "[unk]", "")
check("emergency stop always counts", svc.did[-1] == "estop" and rest.asleep(), svc.did)
svc.agent = True
lis.partial("twisty stop")
check("Twisty stop too", svc.did[-1] == "stop_all", svc.did)
svc.agent = False
lis._acted = False
wait(lambda: False, 0.5)
rest.sleep()
lis.auto = False
check("\"Twisty, wake up\", also if he only checks what he heard", lis.final("please the wake up", "twisty wake up", "wake up") == "wake up" and lis._now.get_nowait()[0] == "wake up")
check("and by a name that sounds close", lis.final("whiskey wake up", "[unk]", "") == "wake up" and lis._now.get_nowait()[0] == "wake up")
lis.auto = True
check("he wakes", any(g % "Twisty" == say("wake up", heard="twisty wake up") for g in [voice.GREETINGS[0]]) or not rest.asleep() and voice._SAID[0] in voice.GREETINGS and not rest.asleep())
check("both cameras run again", wait(both, 8) and sorted(map(str, Cap.open)) == ["1", "csi"], (Cap.open, V.camera_error))
check("the detector may run", trt_detector.trt_should_pause(False) == (False, ""))

post("/api/sleep", on=True)
check("the button on the page puts him to sleep", rest.asleep() and agent_server.idle_status_fields()["asleep"])
svc.by = {"by": "joy", "x": 40, "y": 0, "left": 0, "right": 0}
check("driving him wakes him", wait(lambda: not rest.asleep()))
svc.by = None
post("/api/sleep", on=True)
time.sleep(0.6)
check("he goes on sleeping while nothing moves", rest.asleep())
agent_server.robot_chat_reply = lambda s, text, api=False, spoken=False: ("asleep" if rest.asleep() else "awake", "x")
check("writing to him wakes him first", say("hello there") == "awake" and not rest.asleep())
post("/api/sleep", on=True)
check("he can be shut down from there too", "cancel" in say("shut down") and rest.asleep() and wait(lambda: len(exits) == 2) and exits[1] == "poweroff", exits)
check("the button wakes him", post("/api/sleep", on=False)["asleep"] is False)
lis.mic = None
r = post("/api/sleep", on=True)["message"]
check("without a microphone he says how else to wake him", "no microphone" in r and "wake up" not in r, r)
rest.wake()

V.stop()
second.stop()
server.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("\nRESULT %d passed, %d failed" % tuple(N))
sys.exit(1 if N[1] else 0)
