#!/usr/bin/env python3
"""robot_service.py against a fake Mega, plus chat command parsing and the HTTP API. No hardware."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

os.environ["TRAIN_AFTER_USE"] = "0"          # test_pause_training.py tests that wait
os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="robot-test-")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ.pop("ROBOT_MAX_SPEED", None)
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import simulator
import robot_service
import weight_index

PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


class FakeMega(object):
    """Stands in for RobotBase and follows the Mega's grant and E-stop rules."""

    def __init__(self, port="fake"):
        self.ser = object()
        self.status_time = 0.0
        self.st = {"fw": 4, "connected": 1, "xbox": 0, "autonomy": 0, "estop": 0, "estop_by": "", "source": "idle"}
        self.sent = []
        self.arms = (128, 128)
        self.enable = self.clear = False
        self.silent = False
        self.in_use = False

    def open(self):
        return True

    def close(self):
        self.ser = None

    def poll_status(self):
        if not self.silent:
            self.status_time = time.monotonic()
        return dict(self.st)

    def send_drive(self, x, y, dial=0, l_arm=128, r_arm=128, estop=False, enable=False, clear=False,
                   release=False):
        self.sent.append((x, y))
        self.arms = (l_arm, r_arm)
        self.dial = dial
        if estop:
            self.st.update(estop=1, estop_by="usb", autonomy=0)
        elif clear and not self.clear and (self.st["estop_by"] == "usb" or self.st["fw"] >= 6 and not self.st["xbox"]):
            self.st.update(estop=0, estop_by="")
        elif release:
            self.st["autonomy"] = 0
        elif enable and not self.enable and not self.st["estop"] and not self.in_use:
            self.st["autonomy"] = 1
        elif self.enable and not enable:
            self.st["autonomy"] = 0
        self.enable, self.clear = enable, clear
        return True


def wait(test, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


mega = FakeMega()
svc = robot_service.RobotService(base_factory=lambda port: mega, find_port=lambda: "fake").start()
check("connects", wait(lambda: svc.status()["fresh"]))
n = len(mega.sent)
time.sleep(0.4)
check("streams heartbeats well inside the 400 ms watchdog", len(mega.sent) - n >= 5, len(mega.sent) - n)
check("move refused until armed", not svc.move(1, 0, 1)["ok"])


class SlowRecorder(object):
    """Somebody writes the list of topics to a busy SSD, and the recorder's status waits for it."""
    still = False

    def status(self):
        time.sleep(1.0)
        return {"on": True}


robot_service.drive_recorder.RECORDER, robot_service.performance._TOOK = SlowRecorder(), {}
n, asked = len(mega.sent), threading.Thread(target=svc.status)
asked.start()
time.sleep(0.8)
check("a status that waits for the SSD doesn't hold up the wheels", asked.is_alive() and len(mega.sent) - n >= 10, len(mega.sent) - n)
asked.join()
check("the log tells what holds them up", max(robot_service.performance._longest()["wheels"]) < 200)
with svc._lock:
    time.sleep(0.3)
time.sleep(0.1)
check("and that they had to wait", 150 < robot_service.performance._longest()["wheels"][1] < 400)
robot_service.drive_recorder.RECORDER = None

armed = svc.arm()
check("arm", armed["ok"] and svc.status()["armed"], armed)
check("a second page cannot take the arm", not svc.arm()["ok"])
check("move accepted", svc.move(1, -0.5, 0.3)["ok"])
check("full speed is 100", wait(lambda: (100, -50) in mega.sent), mega.sent[-3:])
check("motion ends by itself", wait(lambda: mega.sent[-1] == (0, 0), 1.0) and not svc.status()["moving"])
check("long moves are capped", svc.move(1, 0, 99)["seconds"] == robot_service.MAX_MOVE_S)
check("halt stops now", svc.halt()["ok"] and wait(lambda: mega.sent[-1] == (0, 0), 0.3))
for bad in ((2, 0, 1), (float("nan"), 0, 1), (1, 0, 0), ("x", 0, 1), (None, 0, 1), (1, 0, float("nan"))):
    check("move rejects %r" % (bad,), not svc.move(*bad)["ok"])
check("arm motors follow the stick directions", svc.arms(1, 1, 0.3)["ok"] and wait(lambda: mega.arms == (255, 1), 0.2), mega.arms)
check("arm motors stop by themselves", wait(lambda: mega.arms == (128, 128), 1.0))
low = dict(svc.arms_at)
svc.arms(left=-1, right=1, seconds=0.5)
check("he follows his arms for the map", wait(lambda: svc.arms_at["left"] > low["left"] + 15 and svc.arms_at["right"] > low["right"] + 15, 1.0), (low, svc.arms_at))
wait(lambda: mega.arms == (128, 128), 1.0)
high = dict(svc.arms_at)
time.sleep(0.2)
check("and they stay where they stopped", svc.arms_at == high, (high, svc.arms_at))
mega.st.update(source="xbox", rh=255, rv=255)
check("the Xbox sticks move them too, and not beyond their ends", wait(lambda: svc.arms_at == {"left": 14.0, "right": 14.0}, 2.5), svc.arms_at)
mega.st.update(source="none", rh=128, rv=128)
svc.arms(left=-1, seconds=2)
svc.arms(right=-0.5, seconds=2)
svc.move(1, 0, 2)
check("both arms and the wheels move together", wait(lambda: mega.arms == (1, 192) and mega.sent[-1] == (100, 0)), mega.arms)
svc.arms(left=0, seconds=0.5)
check("one arm stops alone", wait(lambda: mega.arms == (128, 192) and mega.sent[-1] == (100, 0)), mega.arms)
svc.halt()
check("halt stops the arms too", wait(lambda: mega.arms == (128, 128) and mega.sent[-1] == (0, 0), 0.3))
for bad in ((None, None, 1), (2, 0, 1), ("x", 0, 1), (float("nan"), 0, 1), (1, 0, 0)):
    check("arms rejects %r" % (bad,), not svc.arms(*bad)["ok"])
mega.st["connected"] = 0
time.sleep(0.15)
check("arms work without the wheelbase, driving does not", svc.arms(left=1, seconds=0.2)["ok"] and not svc.move(1, 0, 1)["ok"])
mega.st["connected"] = 1
time.sleep(0.15)

svc.move(1, 0, 3)
svc.arms(1, 1, 3)
check("E-stop is confirmed", svc.estop()["ok"] and mega.arms == (128, 128) and mega.st["estop"] == 1 and mega.sent[-1] == (0, 0))
check("E-stop disarms", not svc.status()["armed"] and not svc.arm()["ok"] and not svc.move(1, 0, 1)["ok"])
check("clear works for our own E-stop", svc.clear_estop()["ok"] and mega.st["estop"] == 0)
check("clear does not re-arm", not svc.status()["armed"])
mega.st.update(estop=1, estop_by="xbox")
time.sleep(0.15)
check("Guide E-stop cannot be cleared here", not svc.clear_estop()["ok"] and mega.st["estop"] == 1)
mega.st.update(estop=0, estop_by="")
time.sleep(0.15)

svc.arm()
svc.move(1, 0, 3)
time.sleep(0.15)
mega.st["autonomy"] = 0
check("Mega taking control back ends motion and arm",
      wait(lambda: not svc.status()["armed"] and mega.sent[-1] == (0, 0)))
forward = lambda s: [dict(forward=1.0, turn=0.0, left=None, right=None, dial=None, seconds=s, say="forward")]
svc.arm()
check("a plan runs to its end with no page", svc.run_plan(forward(4))["ok"] and not wait(lambda: mega.sent[-1] == (0, 0) and not svc.agent_moving(), 3.7)
      and wait(lambda: mega.sent[-1] == (0, 0) and not svc.agent_moving(), 1.5))
check("and control stays", svc.status()["armed"] and mega.st["autonomy"])
mega.st["autonomy"] = 0
check("the Xbox still takes control back", wait(lambda: not svc.status()["armed"]) and not svc.run_plan(forward(1))["ok"])

mega.st["xbox"] = 1
time.sleep(0.15)
mega.in_use = True
res = svc.arm()
check("arm fails while the Xbox is in use", not res["ok"] and "using the Xbox" in res["error"], res)
mega.in_use = False
time.sleep(0.2)
check("a failed arm is not retried", not svc.status()["armed"] and not mega.st["autonomy"])
check("arm works with an Xbox connected", svc.arm()["ok"])
mega.st["xbox"] = 0
time.sleep(0.15)
check("losing the Xbox keeps the arm", svc.status()["armed"] and svc.move(1, 0, 0.1)["ok"])
svc.disarm()
check("release", wait(lambda: not mega.st["autonomy"]))
time.sleep(0.4)
mega.st["xbox"] = 1
time.sleep(0.15)
mega.st["autonomy"] = 1
time.sleep(0.15)
check("Share grant allows motion without arming", svc.move(1, 0, 0.2)["ok"])
check("Share grant is shown", "Share" in svc.status()["note"], svc.status()["note"])
check("arm refused while the agent has control", not svc.arm()["ok"])
mega.st["xbox"] = 0
time.sleep(0.15)
check("Share grant outlives the Xbox", svc.move(1, 0, 0.2)["ok"])
svc.disarm()
check("release ends a Share grant", wait(lambda: not mega.st["autonomy"]))
time.sleep(0.4)
check("dial is set and limited", svc.set_dial(99)["dial"] == 14 and svc.set_dial(3)["dial"] == 3
      and not svc.set_dial(None)["ok"])
mega.st.update(xbox=0, autonomy=0, fw=3)
time.sleep(0.15)
check("old firmware refused", "firmware" in svc.arm()["error"])
mega.st["fw"] = 4
mega.silent = True
check("silent Mega is reported", wait(lambda: not svc.status()["fresh"]))
check("E-stop is not claimed without confirmation", "NOT CONFIRMED" in svc.estop().get("error", ""))
mega.silent = False
check("pending E-stop lands when the Mega returns", wait(lambda: not svc.status()["estop_pending"]))
svc.clear_estop()

# ---- plans
def step(say, secs, f=0.0, t=0.0, left=None, right=None):
    return {"say": say, "seconds": secs, "forward": f, "turn": t, "left": left, "right": right, "dial": None}


svc.arm()
del mega.sent[:]
check("plan starts", svc.run_plan([step("a", 0.3, 0.5), step("wait", 0.2), step("b", 0.3, 0, -1), step("c", 0.2, left=1.0)])["ok"])
check("plan shows its step", wait(lambda: svc.status()["step"] == "a" and svc.status()["steps_left"] == 3, 0.3), svc.status())
check("plan reaches the arm step", wait(lambda: mega.arms == (255, 128)))
check("plan ends", wait(lambda: not svc.agent_moving() and mega.arms == (128, 128)) and svc.status()["step"] is None)
order = [v for n, v in enumerate(mega.sent) if n == 0 or mega.sent[n - 1] != v]
check("plan steps ran in order", [v for v in order if v != (0, 0)] == [(50, 0), (0, -100)] and (0, 0) in order[1:-1], order)
svc.run_plan([step("a", 5, 1), step("b", 5, -1)])
time.sleep(0.15)
svc.halt()
time.sleep(0.2)
check("halt drops the whole plan", mega.sent[-1] == (0, 0) and not svc.agent_moving())
svc.run_plan([step("a", 0.2, 1), step("b", 5, -1)])
time.sleep(0.1)
mega.st["connected"] = 0
time.sleep(0.4)
check("losing the wheelbase ends the plan", not svc.agent_moving() and "stopped early" in svc.status()["note"], svc.status()["note"])
mega.st["connected"] = 1
time.sleep(0.15)
check("the plan does not come back", not svc.agent_moving() and mega.sent[-1] == (0, 0))
svc.run_plan([step("a", 5, 1), step("b", 5, -1)])
time.sleep(0.1)
mega.st["autonomy"] = 0
check("losing control ends the plan", wait(lambda: not svc.agent_moving()))
check("plan refused without control", not svc.run_plan([step("a", 1, 1)])["ok"])
mega.st.update(x=0, y=40, source="xbox", rh=200)
time.sleep(0.15)
check("Xbox driving is not agent motion", not svc.agent_moving())
mega.st.update(x=0, y=0, rh=126)
mega.st["source"] = "idle"

# ---- a person interrupts the agent
svc.arm()
for name, act in (("drive", lambda: svc.move(-1, 0, 0.2)), ("arm", lambda: svc.arms(left=1, seconds=0.2)),
                  ("Stop", lambda: svc.halt(by_controls=True))):
    svc.run_plan([step("a", 5, 0.5), step("b", 5, 0.5)])
    wait(lambda: mega.sent[-1] == (50, 0))
    act()
    check("%s button takes over" % name, svc.paused() and not svc.agent_moving()
          and wait(lambda: mega.sent[-1] == ((-100, 0) if name == "drive" else (0, 0)), 0.2), mega.sent[-1])
    check("agent refuses until resumed (%s)" % name, "Resume" in svc.run_plan([step("a", 1, 1)]).get("error", ""))
    time.sleep(0.3)
    check("person can still drive (%s)" % name, svc.move(1, 0, 0.1)["ok"])
    time.sleep(0.25)
    check("resume lets the agent move, without the old plan (%s)" % name,
          svc.resume()["ok"] and not svc.agent_moving() and svc.run_plan([step("a", 0.1, 1)])["ok"])
    time.sleep(0.3)
svc.halt(by_controls=True)
svc.move(1, 0, 0.5)
check("web driving alone does not pause the agent", not svc.paused())
check("agent does not grab the wheel from a person", "driving" in svc.run_plan([step("a", 1, 1)]).get("error", ""))
svc.halt()
svc.run_plan([step("a", 5, 1)])
svc.halt(by_controls=True)
svc.disarm()
time.sleep(0.5)
svc.arm()
check("Arm is also a restart signal", not svc.paused() and svc.run_plan([step("a", 0.1, 1)])["ok"])
svc.disarm()
time.sleep(0.5)

# ---- language
import robot_language as rl

P = rl.parse
for t in ("stop", "Stop!", "please stop", "robot, stop now", "Twisty stop"):
    check("halt: %s" % t, (P(t) or {}).get("cmd") == "halt", P(t))
for t in ("Emergency stop!", "Twisty, emergency stop"):
    check("estop: %s" % t, (P(t) or {}).get("cmd") == "estop", P(t))
for t in ("e-stop", "estop", "halt", "freeze", "whoa", "stop moving", "stop the robot", "stop your wheels"):
    check("only the two that were asked for, not %s" % t, P(t) is None, P(t))
F, B, L, R = (1, 0), (-1, 0), (0, -1), (0, 1)
for t, want in (
        ("drive forward", [F + (1,)]), ("move forward for 2 seconds", [F + (2,)]), ("back up", [B + (1,)]),
        ("go back", [B + (1,)]), ("reverse for 1.5s", [B + (1.5,)]), ("turn left", [L + (1,)]),
        ("Please turn right for a second.", [R + (1,)]), ("Twisty, move your wheels", [F + (1,)]),
        ("Can you move your wheels?", [F + (1,)]), ("spin your wheels backwards", [B + (1,)]),
        ("hey twisty can you please drive forward for half a second", [F + (0.5,)]),
        ("drive forward slowly for 2 seconds, then turn left", [F + (2,), L + (1,)]),
        ("slowly drive forward at 20% for three seconds", None),
        ("drive forward at 20 percent for three seconds", [(.2, 0, 3)]),
        ("back up at half speed and then wait 2 seconds and turn right a little", [(-.5, 0, 1), (0, 0, 2), R + (0.5,)]),
        ("I want you to drive straight ahead for 1.5 seconds. Then stop.", [F + (1.5,)]),
        ("turn left and then stop", [L + (1,)]), ("turn to the right fast", [R + (1,)]),
        ("test your wheels", [F + (1,), (0, 0, .5), B + (1,), (0, 0, .5), L + (1,), (0, 0, .5), R + (1,)])):
    c = P(t) or {}
    got = [(s["forward"], s["turn"], s["seconds"]) for s in c.get("steps", [])] or None
    check("plan: %s" % t, got == want, c)
c = P("move your left arm left, then move the right arm up at 80% for 2 seconds") or {}
check("arm phrases", [(s["left"], s["right"], s["seconds"]) for s in c.get("steps", [])] == [(-0.5, None, 1), (None, 0.8, 2)], c)
for t, want in (("raise your left arm", [(-.5, None)]), ("Twisty, lift your arms", [(-.5, .5)]), ("lower the right arm", [(None, -.3)]),
                ("move your left arm up", [(-.5, None)]), ("move both arms down", [(.3, -.3)]), ("lower both arms at 60%", [(.6, -.6)]),
                ("move your left arm right", [(.3, None)]), ("lower your left arm", [(.3, None)]),
                ("move your left arm", [(-.5, None), (None, None), (.3, None)]),
                ("test your arms", [(-.5, None), (None, None), (.3, None), (None, None), (None, .5), (None, None), (None, -.3)]),
                ("wave your right arm", [(None, .5), (None, None), (None, -.3)])):
    c = P(t) or {}
    check("arms: %s" % t, [(s["left"], s["right"]) for s in c.get("steps", [])] == want, c)
rl.ARM_POWER[0] = 1.0
check("chat follows the arm power slider", P("raise your left arm")["steps"][0]["left"] == -1.0)
rl.ARM_POWER[0] = 0.5
check("arm power is limited", svc.set_arm_power(500)["arm_power"] == 100 and svc.set_arm_power(50)["arm_power"] == 50
      and not svc.set_arm_power("x")["ok"])
check("down has a power of its own", svc.set_arm_power(None, 40)["arm_down"] == 40 and rl.ARM_POWER[0] == 0.5 and svc.status()["arm_down"] == 40 and not svc.set_arm_power(None)["ok"])
rl.ARM_DOWN[0] = 0.9
svc._load_arm_power()
check("and it is kept", rl.ARM_DOWN[0] == 0.4)
check("said in words", [rl.parse(t) for t in ("set your arm down speed to 30%", "set the arm power to 60", "change arm speed up to 5%")] ==
      [{"cmd": "armpower", "percent": 30, "up": False}, {"cmd": "armpower", "percent": 60, "up": None}, {"cmd": "refuse", "why": "The arms take 10 to 100%."}])
rl.ARM_DOWN[0] = 0.3
for t, want in (("move forward 2 seconds at full speed", 1.0), ("move forward for 2 seconds at half speed", 0.5),
                ("turn left at quarter speed", 0.25),
                ("go forward as fast as you can for 1 second", 1.0), ("go back fast", 1.0)):
    c = P(t) or {}
    check("speed: %s" % t, [max(abs(s["forward"]), abs(s["turn"])) for s in c.get("steps", [{"forward": 9, "turn": 9}])][0] == want and c["steps"][0]["dial"] is None and c["steps"][0]["creep"] is None, c)
for t, want in (("slowly drive forward", "creep"), ("back up very slowly", "ultra"), ("drive forward", "creep"), ("test your wheels slowly", "creep"), ("move forward 2 seconds", "creep"), ("turn left at ultra creep for 3 seconds", "ultra"),
                ("drive forward in creep mode", "creep"), ("creep back", "creep"), ("drive forward bearing left", "creep"), ("turn right at speed 3", None), ("turn right with half stick", None)):
    check("without a speed or stick he creeps: %s" % t, ((P(t) or {}).get("steps") or [{"creep": "?"}])[0]["creep"] == want, P(t))
check("two answers to how fast are none", all((P(t) or {}).get("cmd") != "plan" for t in ("turn right at 20% in creep mode", "turn right in creep mode at speed 3", "raise your arms in creep mode")))
import creep
creep._save({"ultra": {"stick": .2, "rate": 2}, "creep": {"stick": .4, "rate": 6}, "clear": True, "forward": .15, "backward": .3})
for t, want in (("slowly lower your arms", (.35, -.35)), ("Twisty, slowly lower his arms", (.35, -.35)),
                ("raise your left arm at full speed", (-1.0, None)), ("lower your arms slowly for 2 seconds", (.35, -.35)),
                ("lift both arms at half power", (-.5, .5))):
    c = P(t) or {}
    check("arm speed: %s" % t, [(s["left"], s["right"]) for s in c.get("steps", [])] == [want], c)
run = robot_service.run_command
for t, want in (("set your speed to 8", 8), ("set speed to 50%", 7), ("go faster", 10), ("slow down", 7), ("slower", 4),
                ("set the speed to full", 14), ("speed up", 14), ("set your speed to 3", 3)):
    run(svc, P(t))
    check("dial by chat: %s" % t, svc.dial == want, svc.dial)
check("bad speed refused", P("set your speed to 50")["cmd"] == "refuse" and P("speed limit") is None and P("faster internet") is None)
svc.arm()
svc.run_plan(P("drive forward for half a second at 60% at speed 14, then turn left for half a second, then back up very slowly for half a second")["steps"])
check("named speed sets the dial", wait(lambda: mega.dial == 14 and mega.sent[-1] == (60, 0), 0.4), mega.dial)
check("the next step creeps, whatever the slider says", wait(lambda: mega.dial == 0 and mega.sent[-1] == (0, -40), 1), (mega.dial, mega.sent[-1]))
check("and very slowly is ultra creep", wait(lambda: mega.dial == 0 and mega.sent[-1] == (-30, 0), 1), (mega.dial, mega.sent[-1]))
check("and so does everything after", wait(lambda: not svc.agent_moving(), 1.5) and mega.dial == 3 and svc.dial == 3)
# A percentage is the stick, the speed setting is another thing: "turn right at 1%" once was the stick all the way over
for t, want in (("turn right at 1% for half a second", (3, (0, 1))), ("turn right at one percent for half a second", (3, (0, 1))), ("back up at 10% for half a second", (3, (-10, 0))),
                ("turn left with 20% stick at speed 0 for half a second", (0, (0, -20))), ("turn right at 100% for half a second at speed setting nine", (9, (0, 100)))):
    svc.run_plan(P(t)["steps"])
    check("the wheels get what was asked for: %s" % t, wait(lambda: (mega.dial, mega.sent[-1]) == want, 0.4), (mega.dial, mega.sent[-1]))
    wait(lambda: not svc.agent_moving(), 1.5)
check("then the speed setting is as before", svc.dial == 3 and wait(lambda: mega.dial == 3, 0.5))
for t, want in (("turn right at twenty-five percent for two seconds", .25), ("turn right at ninety nine percent", .99), ("turn right at one hundred percent", 1.0), ("turn right at six per cent", .06)):
    check("percent in words: %s" % t, ((P(t) or {}).get("steps") or [{"turn": "?"}])[0]["turn"] == want, P(t))
check("no speed setting 15", (P("turn right at speed 15") or {}).get("cmd") == "refuse", P("turn right at speed 15"))
check("a slow search is slow", P("turn right at 5% until you see a chair")["speed"] == .05 and P("turn right until you see a chair")["speed"] == "creep" and P("turn right very slowly until you see a chair")["speed"] == "ultra" and P("turn right at speed 2 until you see a chair")["cmd"] == "refuse")
check("the model may not change a percentage", rl.translate("swing to the right at 1% a bit", lambda m, g: "turn right at 100% for 5 seconds") is None)
svc.disarm()
time.sleep(0.5)
for t in ("drive forward if the path is clear", "drive forward until I say stop", "drive forward two feet",
          "turn left 90 degrees", "spin around", "drive forward for 60 seconds", "drive forward at 200%",
          "drive forward at 0%", "drive forward but don't turn", "drive forward for 10 seconds, " * 3 + "back up"):
    check("refused with a reason: %s" % t[:45], (P(t) or {}).get("cmd") == "refuse", P(t))
for t in ("don't stop", "stop training", "how do I drive forward", "what is an e-stop?", "go to the kitchen",
          "turn on the light", "don't drive forward", "did anything move?", "why did you turn left?", "right",
          "go", "yes", "head of state", "turn the volume up", "/grok drive forward", "back in the day", "", None):
    check("not a command: %s" % t, P(t) is None, P(t))
for t in ("scoot ahead a touch", "drive toward the door", "move a hair to the left and creep back"):
    check("goes to the model: %s" % t, (P(t) or {}).get("cmd") == "ask", P(t))
check("model reply is parsed", len(rl.translate("x", lambda m, g: "drive forward at 25% for 0.5 seconds, then turn left for 1 seconds")) == 2)
for bad in ("none", "", "Sure! I will drive forward.", "drive forward for 99 seconds"):
    check("model reply rejected: %r" % bad, rl.translate("x", lambda m, g: bad) is None)
for q, a in rl._SHOTS:
    check("example answer is valid: %s" % q, a == "none" or rl._plan(a), a)
moves = ("drive forward", "drive backward", "turn left", "turn right", "move left arm up", "move left arm down",
         "move right arm up", "move right arm down")
check("every grammar phrase parses", all(rl._plan(m + s + " for 0.5 seconds") for m in moves
                                         for s in ("", " at 25%", " at 100%")))

# ---- training stops for the agent's own motion (test_trainer_stop.py covers the trainer itself)
import subprocess
import lora_trainer
import motion_priority
import trt_detector


def trainer():
    p = subprocess.Popen(["sleep", "60"])
    lora_trainer.track_process(p)
    return p


motion_priority.HOLD_S = 0.6
motion_priority.start(svc.agent_moving)
proc = trainer()
time.sleep(0.3)
check("trainer runs while the robot is still", proc.poll() is None and not motion_priority.held())
svc.arm()
mega.st.update(x=0, y=40, source="xbox")
svc.move(1, 0, 1)
time.sleep(0.4)
check("people driving does not stop training", proc.poll() is None and not motion_priority.held())
mega.st.update(x=0, y=0, source="idle")
svc.halt()
svc.run_plan([step("a", 1.0, 1)])
check("agent motion stops the trainer", wait(lambda: proc.poll() is not None, 0.5) and lora_trainer.stopped_for_motion(proc))
check("motion pauses the detector", wait(lambda: trt_detector.daemon_status().get("paused"), 0.5), trt_detector.daemon_status())
check("hold is reported", svc.status()["training_hold"])
late = trainer()
check("a trainer that starts late is stopped too", wait(lambda: late.poll() is not None, 0.5))
ran = []
lora_trainer.submit_job("general", "fix_model", lambda j: ran.append(1))
time.sleep(0.5)
check("no job starts during motion", not ran)
check("a queued job starts after the hold", wait(lambda: ran, 4) and not svc.agent_moving())
wait(lambda: not lora_trainer.training_busy())
trt_detector.apply_trt_policy(False)      # the perception loop does this twice a second
check("detector may run again", wait(lambda: not trt_detector.daemon_status().get("paused"), 1.0))
motion_priority.HOLD_S = 30
svc.run_plan([step("a", 5, 1)])
wait(motion_priority.held)
svc.move(1, 0, 0.2)
check("taking over ends the hold at once", wait(lambda: not motion_priority.held(), 0.5))
svc.resume()
svc.halt()
motion_priority.stop()
asked = []
motion_priority.start(lambda: asked.append(1) or True)
time.sleep(1.0)
check("the watcher pauses while he moves, and leaves the processor to the rest", 5 <= len(asked) <= 15 and motion_priority.held(), len(asked))
motion_priority.stop()
check("stopping releases the hold", not motion_priority.held())
motion_priority.end_hold()
motion_priority.start(lambda: False)
time.sleep(0.2)
trt_detector.apply_trt_policy(False)
proc = trainer()
motion_priority.TALKS[0] = lambda: True
check("chat mode comes before training", wait(lambda: proc.poll() is not None and motion_priority.held(), 0.6))
check("but he can still see what he is asked about", not motion_priority.moving() and not trt_detector.daemon_status().get("paused"))
motion_priority.TALKS[0] = lambda: False
check("training goes on when it is over", wait(lambda: not motion_priority.held(), 0.6))
motion_priority.stop()
svc.disarm()
time.sleep(0.5)

# ---- HTTP
import agent_server

server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
URL = "http://127.0.0.1:%d" % server.server_address[1]


def post(path, body, ctype="application/json"):
    req = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": ctype})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode())


check("API reports disabled without a service", post("/api/robot/arm", {})[0] == 503)
robot_service.SERVICE = svc
code, res = post("/api/robot/arm", {})
check("HTTP arm", code == 200 and res["ok"], res)
check("HTTP dial", post("/api/robot/dial", {"dial": 5})[1].get("dial") == 5)
check("cross-site style request refused", post("/api/robot/move", {"forward": 1}, "text/plain")[0] == 415)
check("HTTP arms", post("/api/robot/arms", {"left": 0.5, "seconds": 0.1})[1]["ok"])
check("HTTP move", post("/api/robot/move", {"forward": 1, "seconds": 0.2})[1]["ok"])
t0 = time.time()
code, res = post("/api/chat", {"message": "stop"})
check("chat stop bypasses the model", res.get("route_method") == "direct command" and res["reply"] == "Stopped."
      and time.time() - t0 < 1.0, res)
check("chat drive", post("/api/chat", {"message": "drive forward"})[1]["reply"] == "Drive forward at creep for 1 s.")
check("he knows how he is, to tell the language model", "E-stop is off" in svc.facts() and "can't explore" in svc.facts(), svc.facts())
check("a made-up E-stop is not said", svc.put_right("E-stop is active.").startswith("The E-stop is off."), svc.put_right("E-stop is active."))
check("other answers stay as they are", all(svc.put_right(t) == t for t in ("I see a red cart.", "The E-stop is off.", "If the E-stop is on, I can't move.", "Press E-stop to stop me.")))
import agent_router
old = [{"role": "user", "content": "drive"}, {"role": "assistant", "content": "E-stop is active.", "index": "robot_control"},
       {"role": "user", "content": "what is a lathe?"}, {"role": "assistant", "content": "A machine.", "index": "general"}, {"role": "user", "content": "and a mill?"}]
check("what his software answered to a command is no example for the language model", [h["content"] for h in agent_router.history_messages(old)] == ["what is a lathe?", "A machine.", "and a mill?"])
check("chat E-stop", post("/api/chat", {"message": "emergency stop"})[1]["reply"] == "E-stop is active.")
check("E-stop accepts any content type", post("/api/robot/estop", {}, "text/plain")[1]["ok"])
check("unknown action", post("/api/robot/nope", {})[0] == 404)
check("and then he knows that it is on", "E-stop is ON" in svc.facts() and svc.put_right("The E-stop isn't active.") == "The E-stop is on.", svc.facts())
svc.clear_estop()
svc.arm()


def say(text, **kw):
    return post("/api/chat", dict({"message": text}, **kw))[1]


# "stop" and more, typed: he stops first, then comes the rest
for t, want in (("stop", None), ("stop now", None), ("emergency stop", None), ("we should stop here", None), ("stopwatch", None), ("drive forward and stop", None), ("stop right there", ""), ("Twisty, stop moving!", ""),
                ("stop, turn left", "turn left"), ("Stop. Turn left", "Turn left"), ("stop and turn left", "turn left"), ("stop turn left", "turn left"), ("stop then what do you See?", "what do you See?"),
                ("stop chat mode", "stop chat mode"), ("stop the music", None), ("Twisty, stop the music", None), ("stop, and play some jazz", "play some jazz"), ("stop driving until I say go", "stop driving until I say go"), ("stop when you see a chair", "stop when you see a chair")):
    check("typed: %s" % t, rl.stop_first(t) == want, rl.stop_first(t))
def moving():
    svc.stop_all()
    say("drive forward for 8 seconds")
    assert wait(svc.agent_moving)
moving()
check("stop right there", say("stop right there")["reply"] == "Stopped." and not svc.agent_moving())
moving()
say("stop the music")
say("Twisty, music off", heard="twisty music off")
check("ending the music doesn't end the drive, typed or spoken", svc.agent_moving())
moving()
res, order, real = None, [], (svc.stop_all, svc.run_plan)
svc.stop_all, svc.run_plan = lambda *a: order.append("stop") or real[0](*a), lambda s: order.append("plan") or real[1](s)
res = say("stop and turn left")
check("stop and turn left: in that order", order == ["stop", "plan"] and res["reply"] == "Stopped. Turn left at creep for 1 s.", (order, res))
svc.stop_all, svc.run_plan = real
moving()
seen, chat_ = [], agent_server.local_agent.handle_local_chat
agent_server.local_agent.handle_local_chat = lambda t, **k: seen.append((t, svc.agent_moving())) or {"reply": "A cart.", "index": "general"}
res = say("stop, tell me a joke")
check("he stands before the language model gets the rest", seen == [("tell me a joke", False)] and res["reply"] == "Stopped. A cart.", (seen, res))
kept = agent_server.conversation_store.get(res["conversation_id"])["messages"][-2]
check("the chat keeps what was typed", "stop, tell me a joke" in json.dumps(kept), kept)
check("standing still he doesn't say that he stopped", say("stop signs are red")["reply"] == "A cart." and seen[-1][0] == "stop signs are red")
moving()
say("stop right there", heard="stop right there")
check("spoken goes the way of speech.py", seen[-1][0] == "stop right there")
agent_server.local_agent.handle_local_chat = chat_
svc.stop_all()
agent_server.ROBOT_PENDING[0] = (rl.parse("drive forward")["steps"], time.monotonic() + 60)
check("stop, go: nothing he had asked about is confirmed by that", rl.stop_first("stop, go") == "go" and agent_server.stop_by_chat() == "" and agent_server.ROBOT_PENDING[0] is None)
asked = []
agent_server._robot_model = lambda m, g: asked.append(m[-1]["content"]) or "drive forward at 25% for 0.5 seconds"
res = say("scoot ahead a touch")
check("loose wording asks first", "Say \"go\"" in res["reply"] and not svc.agent_moving() and asked == ["scoot ahead a touch"], res)
check("go runs it", say("go")["reply"] == "Drive forward with 25% stick for 0.5 s." and wait(lambda: (25, 0) in mega.sent[-8:], 0.4))
svc.halt()
say("scoot ahead a touch")
check("cancel", "won't move" in say("cancel")["reply"] and agent_server.ROBOT_PENDING[0] is None)
say("scoot ahead a touch")
say("stop")
check("stop also cancels a waiting plan", agent_server.ROBOT_PENDING[0] is None and not svc.agent_moving())

# heard, but neither his name nor the order was clear, see Listener._doubtful()
res = say("turn left", heard="i be to", unsure=True)
check("an order that is only a guess is asked about, and nothing is done", "Did you say \"turn left\"" in res["reply"] and not svc.agent_moving() and agent_server.robot_plan_waiting(), res)
res = say("go", heard="go")
check("go does it", res["reply"].startswith("Turn left") and wait(svc.agent_moving, 0.5), res)
svc.stop_all()
switched, real_power = [], (agent_server.power_why, agent_server._power_now)
agent_server.power_why, agent_server._power_now = lambda what: None, lambda mine: switched.append(mine)
res = say("reboot", heard="to see you doing", unsure=True)
check("no restart on a guess", "Did you say \"reboot\"" in res["reply"] and agent_server.POWER_SAID[0] is None, res)
check("cancel", "don't" in say("cancel", heard="cancel")["reply"] and not agent_server.robot_plan_waiting() and agent_server.POWER_SAID[0] is None)
say("reboot", heard="to see you doing", unsure=True)
say("what time is it", heard="twisty what time is it")
check("something else said instead: a later go does nothing", not agent_server.robot_plan_waiting() and "restart" not in say("go", heard="go")["reply"] and agent_server.POWER_SAID[0] is None)
say("reboot", heard="to see you doing", unsure=True)
check("go restarts, and that can still be canceled", "restart the TX1" in say("go", heard="go")["reply"] and agent_server.POWER_SAID[0] is not None and "stay on" in say("cancel", heard="cancel")["reply"] and agent_server.POWER_SAID[0] is None)
agent_server.power_why, agent_server._power_now = real_power


say("drive forward for 5 seconds")
post("/api/robot/halt", {})
check("Stop button pauses the agent in chat too", "Resume" in say("drive forward")["reply"] and not svc.agent_moving())
check("chat resume", say("Twisty, resume")["reply"].startswith("Ready") and "Drive" in say("drive forward")["reply"])
svc.halt()
class NoControl(object):
    why, ran = "I don't have control of the base.", []

    def why_blocked(self):
        return self.why


held, run_was = NoControl(), robot_service.run_command
robot_service.run_command = lambda s, cmd, spoken=False: s.why or s.ran.append(cmd["cmd"]) or "Done."
check("without control he says so", agent_server.robot_chat_reply(held, "turn left")[0] == held.why)
held.why = None
asked, model_was = [], agent_server._robot_model
agent_server._robot_model = lambda messages, grammar, *a, **k: (asked.append(messages[-1]["content"]), says[0])[1]
agent_server.meaning.PATH, agent_server.meaning._known = os.path.join(tempfile.mkdtemp(), "meanings.json"), None
says = ["no"]
check("something else is not about that", agent_server.robot_chat_reply(held, "what a nice day") == (None, None) and len(asked) == 1 and held.ran == [], asked)
says = ["yes"]
got = agent_server.robot_chat_reply(held, "alright then, off you go")[0]
check("what his model guesses is asked first, and moves nothing", "turn left" in got and "cancel" in got and held.ran == [], (got, held.ran))
check("go: that turn", agent_server.robot_chat_reply(held, "go")[0] == "Done." and held.ran == ["plan"], held.ran)
check("only once", agent_server.robot_chat_reply(held, "alright then, off you go") == (None, None) and len(held.ran) == 1, held.ran)


def refused(what="turn left"):
    held.why = "No."
    agent_server.robot_chat_reply(held, what)
    held.why = None


refused()
n = len(asked)
check("the next time these words are enough", agent_server.robot_chat_reply(held, "Alright then, off you go!")[0] == "Done." and held.ran.count("plan") == 2 and len(asked) == n, held.ran)
refused()
held.why = "No."
check("still no control: he says so and it stays open", agent_server.robot_chat_reply(held, "alright then, off you go")[0] == "No." and agent_server.HELD_BACK[0][0] == "turn left", agent_server.HELD_BACK)
held.why = None
agent_server.robot_chat_reply(held, "stop")
check("not after a stop", agent_server.robot_chat_reply(held, "alright then, off you go") == (None, None) and held.ran.count("plan") == 2)
refused()
agent_server.robot_chat_reply(held, "the cat is asleep")
agent_server.robot_chat_reply(held, "cancel")
refused()
n = len(asked)
check("cancel: these words don't mean it, and he doesn't ask again", agent_server.robot_chat_reply(held, "the cat is asleep") == (None, None) and len(asked) == n and held.ran.count("plan") == 2)
check("rated Bad: forgotten", agent_server.meaning.wrong("alright then, off you go") and agent_server.meaning.same("turn left", "alright then, off you go", None) is None)
refused()
agent_server.HELD_BACK[0] = "turn left", time.monotonic() - 1
check("nor after two minutes", agent_server.robot_chat_reply(held, "and now go on please") == (None, None) and held.ran.count("plan") == 2)
agent_server._robot_model = model_was
robot_service.run_command = run_was
check("resume means nothing when not paused", agent_server.robot_chat_reply(svc, "continue") == (None, None))
agent_server._robot_model = lambda m, g: svc.halt(by_controls=True) and "drive forward for 1 seconds"
check("taking over while it is planning", "Resume" in say("scoot ahead a touch")["reply"] and svc.paused()
      and agent_server.ROBOT_PENDING[0] is None and not svc.planning)
svc.resume()

# the microphone alone is enough when no Xbox is connected
off = lambda: svc.disarm() and wait(lambda: not mega.st["autonomy"]) and time.sleep(0.4) is None
speak = lambda text: say(text, heard=text)["reply"]
off()
check("a typed command still needs Take control", "Take control" in say("drive forward")["reply"] and not mega.st["autonomy"])
check("a question takes no control", say("stop", heard="stop")["reply"] == "Stopped." and not mega.st["autonomy"])
check("a spoken command takes control and runs", speak("drive forward") == "Drive forward at creep for 1 s." and wait(lambda: mega.sent[-1] != (0, 0)), svc.status())
check("and it says so", "spoken" in svc.status()["note"], svc.status()["note"])
off()
agent_server._robot_model = lambda m, g: "drive forward for 0.5 seconds"
check("loose wording too", "Say \"go\"" in speak("scoot ahead a touch") and "Drive" in speak("go"))
off()
mega.st["xbox"] = 1
time.sleep(0.15)
check("not while an Xbox is connected", "Xbox has control" in speak("drive forward") and not mega.st["autonomy"])
mega.st["xbox"] = 0
mega.in_use = True
time.sleep(0.15)
check("not while the joystick is in use", "sticks are centered" in speak("drive forward") and not mega.st["autonomy"] and not svc.agent_moving())
mega.in_use = False
svc.estop()
clear = "Twisty, all clear"
check("the words emergency stop never clear it", "all clear" in say("clear the emergency stop")["reply"] and mega.st["estop"] == 1)
mega.st["xbox"] = 1
time.sleep(0.15)
check("no clearing by voice with an Xbox connected", "Xbox is connected" in speak(clear) and mega.st["estop"] == 1)
mega.st["xbox"] = 0
time.sleep(0.15)
check("E-stop cleared by voice, and he stays put", "cleared" in speak(clear) and mega.st["estop"] == 0 and not mega.st["autonomy"] and not svc.agent_moving())
check("the next command works", speak("drive forward").startswith("Drive") and mega.st["autonomy"])
off()
mega.st.update(estop=1, estop_by="xbox")
time.sleep(0.15)
check("a Guide E-stop needs new firmware", "firmware updated" in speak("all clear") and mega.st["estop"] == 1)
mega.st["fw"] = 6
time.sleep(0.15)
check("then it clears too, with the Xbox off", "cleared" in speak("all clear") and mega.st["estop"] == 0)
mega.st["fw"] = 4
svc.estop()
check("not after an E-stop", "E-stop" in speak("drive forward") and mega.st["estop"] == 1 and not mega.st["autonomy"])
check("taking control clears it", speak("take control") == "I have control." and mega.st["estop"] == 0 and mega.st["autonomy"] and not svc.agent_moving())
check("and he can go on", speak("drive forward").startswith("Drive"))
svc.estop()
mega.st["xbox"] = 1
time.sleep(0.15)
check("not with an Xbox connected", "Xbox is connected" in speak("take control") and mega.st["estop"] == 1 and not mega.st["autonomy"])
svc.clear_estop()
time.sleep(0.4)
mega.st["xbox"] = 1
time.sleep(0.15)
check("armed by voice, with an idle Xbox connected", speak("take control") == "I have control." and mega.st["autonomy"] and not svc.agent_moving())
check("already armed", "already has control" in speak("take control"))
check("disarmed by voice", speak("release control") == "Released." and wait(lambda: not mega.st["autonomy"]))
time.sleep(0.4)
mega.in_use = True
check("arming by voice fails while the Xbox is in use", "using the Xbox" in speak("take control") and not mega.st["autonomy"])
mega.in_use = False
mega.st["xbox"] = 0
time.sleep(0.15)
cmd = lambda t: (rl.parse(t) or {}).get("cmd")
check("control words", [cmd(t) for t in ("Twisty, take control", "take control of the base", "you have control", "release", "release control", "give up control")]
      == ["take"] * 3 + ["release"] * 3)
check("the arm motors are something else", [cmd(t) for t in ("raise your arm", "move your left arm up", "test your arms")] == ["plan"] * 3
      and [cmd(t) for t in ("arm yourself", "release the hounds", "take control of the tv")] == [None] * 3)
# the operator's own commands
svc.arm()
add = lambda s, d: post("/api/commands", {"say": s, "do": d})[1]
check("add a command", add("Do a dance!", "turn left, then turn right, then wave your left arm") == {"ok": True, "error": None, "say": "do a dance"})
check("it runs like the commands it stands for", say("Twisty, do a dance please")["reply"].startswith("Turn left at creep for 1 s, then turn right") and svc.agent_moving())
svc.halt()
check("a phrase that would need the model can be one", add("spin around", "turn left for 5 seconds")["ok"] and cmd("spin around") == "plan")
bad = [("stop now", "turn left"), ("emergency", "turn left"), ("turn left", "turn right"), ("take control", "turn left"), ("all clear", "turn left"), ("go ahead", "turn left"),
       ("do not move", "turn left"), ("ab", "turn left"), ("wild ride", "drive forward for 60 seconds"), ("hop", "jump up"), ("party", "do a dance"),
       ("freedom", "take control"), ("sorry", "all clear"), ("", ""), ("nothing", "")]
check("what can't be one", not [b for b in bad if add(*b)["ok"]], [b for b in bad if add(*b)["ok"]])
rl.CUSTOM.clear()
rl.custom_load()
check("kept over a restart", sorted(rl.CUSTOM) == ["do a dance", "spin around"])
with open(rl.CUSTOM_PATH) as f:
    kept = f.read()
with open(rl.CUSTOM_PATH, "w") as f:
    f.write('{"stop": "drive forward", "ok fine": "turn left", "nod": "fly"}')
rl.custom_load()
check("a file edited by hand is checked too", "stop" not in rl.CUSTOM and cmd("stop") == "halt" and "nod" not in rl.CUSTOM, rl.CUSTOM)
with open(rl.CUSTOM_PATH, "w") as f:
    f.write(kept)
rl.custom_load()
check("remove", post("/api/commands", {"remove": "do a dance"})[1]["ok"] and cmd("do a dance") is None and not post("/api/commands", {"remove": "x"})[1]["ok"])
with urllib.request.urlopen(URL + "/api/commands") as r:
    got = json.loads(r.read().decode())
check("the help lists them", got["custom"] == [{"say": "spin around", "do": "turn left for 5 seconds"}] and got["take"] == "take control" and got["wake"] == "twisty", got["custom"])
import chat_turns
rows = [r[0].replace("TAKE", got["take"]) for g in got["help"] for r in g["rows"] 
        if g["title"] in ("Stopping", "Control", "Driving", "How fast", "Driving until he sees something", "Arms", "Sleeping and switching off", "While he is thinking or asking")]      # test_commands.py checks all
check("everything in the help works", len(rows) > 20 and all(cmd(t) not in (None, "ask", "refuse") or rl.answer(t) is not None or chat_turns.correction(t) for t in rows),
      [t for t in rows if cmd(t) in (None, "ask", "refuse")])
svc.arm()
svc.run_plan(forward(5))
wait(svc.agent_moving)
svc.halt(by_controls=True)
check("take control is also a restart signal", svc.paused() and speak("take control").startswith("Ready") and not svc.paused())


def down(m, g):
    raise RuntimeError("down")


agent_server._robot_model = down
check("no model, no motion", "isn't available" in say("scoot ahead a touch")["reply"] and not svc.agent_moving())
svc.disarm()
time.sleep(0.5)
n = len(asked)
check("not armed is said before asking the model", "take control" in say("scoot ahead a touch")["reply"] and len(asked) == n)
server.shutdown()

# ---- a stuck joystick or Xbox
before = dict(mega.st)
mega.st.update(estop=0, estop_by="", autonomy=0, source="joy", x=2, y=-3)
time.sleep(0.2)
check("stop with a resting joystick is no E-stop", svc.stop_all()["ok"] and not mega.st["estop"] and svc.others_moving() is None)
for who, st, word in (("joy", dict(x=60, y=0), "joystick"), ("xbox", dict(x=0, y=0, rh=128, rv=250), "Xbox")):
    mega.st.update(estop=0, estop_by="", source=who, **st)
    time.sleep(0.2)
    check("letting go of a web button does not E-stop the %s" % who, svc.halt(by_controls=True)["ok"] and not mega.st["estop"])
    reply = robot_service.run_command(svc, {"cmd": "halt"})
    check("stop ends what the %s does" % who, mega.st["estop"] == 1 and word in reply and "all clear" in reply, reply)
# ---- restarting or updating is never refused because of who has control: he stops first
ended = []
agent_server.schedule_exit = lambda srv: ended.append(srv)
agent_server.robot_service.stop = lambda reset_base=False: None
agent_server.lora_trainer.cancel_all_processes = lambda **k: {}
agent_server.update.service_can_power = lambda: True
agent_server.update.request_restart = agent_server.update.request = lambda *a: {"ok": True}
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
def post(path, data):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (server.server_address[1], path), data=json.dumps(data).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=15) as r:
        return json.loads(r.read().decode())
agent_server.robot_service.SERVICE = svc
for path, data in (("/api/reboot", {}), ("/api/poweroff", {}), ("/api/restart", {}), ("/api/update", {"action": "apply", "pull": True})):
    for push in (0, 60):
        mega.st.update(estop=0, estop_by="", autonomy=0, source="joy", x=push, y=0)
        time.sleep(0.2)
        n, res = len(ended), post(path, data)
        check("%s, joystick %s" % (path, "pushed" if push else "at rest"), res["ok"] and wait(lambda: len(ended) == n + 1, 2) and mega.st["estop"] == (1 if push else 0) and res["estop"] == bool(push), res)
server.shutdown()
mega.st.clear()
mega.st.update(before)
time.sleep(0.2)

log = lambda: open(os.path.join(weight_index.INDEX_ROOT, "wheelbase.log")).read()
mega.st.update(connected=1, up=500, drops=0)
time.sleep(0.2)
mega.st.update(connected=0, up=1200, drops=1, drop_after=900, drop_idle=600, ctl_last="37FE")
time.sleep(0.2)
check("a lost wheelbase is explained and logged", "15 min connected, 10 min after the last drive" in svc._wheels_note and "NOT connected" in log(), svc._wheels_note)
mega.st.update(connected=1)
time.sleep(0.2)
mega.st.update(connected=0, up=3)
time.sleep(0.2)
check("so is a Mega restart", svc._wheels_note == "The Mega restarted." and "last bytes 37FE" in log(), svc._wheels_note)

mega.st.update(estop=0, autonomy=0, source="xbox", connected=1, up=9, x=0, y=0, reply="FE5402A0A13137")
time.sleep(0.4)
mega.st.update(x=80, reply="FE5402A8A1312F")
time.sleep(0.4)
told = [l for l in log().splitlines() if "new answer" in l and "reply FE5402A8A1312F" in l]
check("a new answer of the wheelbase is logged once, with what it was told", len(told) == 1 and "xbox in control, told 80, 0" in told[0], told or log()[-600:])
got = svc.wheel_log()
check("the page can show the log and how it is now", got["ok"] and "told 80, 0" in got["now"] and "new answer" in got["lines"][-1], got)
mega.st.update(before)
mega.st.update(x=0, y=0)
time.sleep(0.2)

mega.wake = {"first": 0, "us": [120000, 5000, 286]}
time.sleep(0.2)
check("the power button's signal is shown and logged", svc.status()["button"] == "low 120 ms, high 5 ms, low 0.286 ms, then high" and "joystick line" in log(), svc._button)
mega.st.update(connected=0); time.sleep(0.2)
mega.st.update(connected=1, way=2); time.sleep(0.2)
check("what brought the wheelbase back is logged", "connected after holding the line low" in log())

import pty
import termios
fd, tty_fd = pty.openpty()
attrs = termios.tcgetattr(tty_fd)
attrs[2] |= termios.HUPCL
termios.tcsetattr(tty_fd, termios.TCSANOW, attrs)
port = os.fdopen(tty_fd, "rb", 0)
robot_service.robot_base.keep_running(port)
check("closing the port does not reset the Mega", not termios.tcgetattr(port.fileno())[2] & termios.HUPCL)

svc.stop()
check("shutdown sends stop and closes the port", mega.sent[-1] == (0, 0) and mega.ser is None)


class Port(object):
    """Notes what is done to the line that resets the Mega."""
    did = []

    def __setattr__(self, name, value):
        self.did.append((name, value, mega.sent[-1:]))

    def flush(self):
        self.did.append(("flush",))


for again in (False, True):
    mega = FakeMega()
    mega.ser, Port.did = Port(), []
    s = robot_service.RobotService(base_factory=lambda port: mega, find_port=lambda: "fake").start()
    for _ in range(100):
        if s._base is not None:
            break
        time.sleep(0.02)
    s.stop(reset_base=again)
    if again:
        check("Restart robot: he stops first, then the Mega restarts", Port.did == [("flush",), ("dtr", False, [(0, 0)]), ("dtr", True, [(0, 0)])] and mega.ser is None, Port.did)
        check("and what it was like before is in the log", "Restart robot was pressed |" in log())
    else:
        check("a plain exit doesn't restart the Mega", Port.did == [] and mega.ser is None, Port.did)


# ---- a refused Take control says what is in the way
mega = FakeMega()
svc = robot_service.RobotService(base_factory=lambda port: mega, find_port=lambda: "fake").start()
wait(lambda: svc.status()["fresh"])
rest = dict(xbox=1, lh=128, lv=128, rh=128, rv=128, lt=0, rt=0, btns=0)
mega.in_use = True
for fw, now, want in ((14, {}, "just connected"), (14, {"rh": 141}, "the right stick is 10% off center"), (14, {"lv": 112}, "the left stick is 12% off center"),
                      (14, {"lv": 118, "rv": 120}, "just connected"), (14, {"lt": 30}, "the left trigger is pressed"), (14, {"btns": 0x0110}, "LB is pressed and Menu is pressed"),
                      (15, {"rh": 141, "btns": 1}, "just connected"), (15, {"lv": 0}, "the left stick is 100% off center")):
    mega.st.update(dict(rest, fw=fw, **now))
    res = svc.arm()
    check("refused with firmware %d and %s" % (fw, now), not res["ok"] and want in res["error"] and ("needs firmware 15" in res["error"]) == (fw == 14 and bool(now) and want != "just connected"), res)
mega.in_use = False
time.sleep(0.2)
check("and it works once nothing is", svc.arm()["ok"])


class Refused(FakeMega):
    error = OSError(13, "could not open port")

    def open(self):
        return False


svc = robot_service.RobotService(Refused, lambda: "/dev/serial/by-id/usb-Arduino")
svc._connect()
check("no permission for the port is said in words", "no permission" in svc._link and "by-id" not in svc._link, svc._link)
Refused.error = None
svc._connect()
check("another reason names the port", "by-id" in svc._link, svc._link)

# ---- plugged in late: usb_ports.py with a made-up sysfs
import usb_ports
usb_ports.ROOT, usb_ports.DISKS = tempfile.mkdtemp(), tempfile.mkdtemp()


def sysfs(path, **files):
    os.makedirs(os.path.join(usb_ports.ROOT, path), exist_ok=True)
    for name, text in files.items():
        with open(os.path.join(usb_ports.ROOT, path, name), "w") as f:
            f.write(text + "\n")


sysfs("1-1", idVendor="0bda", idProduct="5411", product="Hub", bDeviceClass="09")
sysfs("1-1.2", idVendor="046d", idProduct="0825", product="Webcam", bDeviceClass="ef")
up = [False]
res = usb_ports.find_mega(lambda: up[0], 0.3)
check("reconnect: not on USB, says what is", not res["ok"] and "It sees: Webcam." in res["error"] and "Restart" in res["error"], res)
sysfs("usb1", authorized="1", idVendor="1d6b")
wrote, was = [], usb_ports.time.sleep
usb_ports.time.sleep = lambda s: wrote.append(open(usb_ports.ROOT + "/usb1/authorized").read()) or was(min(s, 0.05))
res = usb_ports.find_mega(lambda: up[0], 0.3)
check("it makes the TX1 look again, and leaves USB on", "0" in wrote and open(usb_ports.ROOT + "/usb1/authorized").read() == "1" and "looking again" in res["error"], (wrote[:3], res))
os.makedirs(usb_ports.DISKS + "/x/usb1")
os.symlink(usb_ports.DISKS + "/x/usb1", usb_ports.DISKS + "/sda")
del wrote[:]
check("never with a disk on USB", not usb_ports.rescan() and not wrote)
usb_ports.time.sleep = was
sysfs("1-1.3", idVendor="2341", idProduct="0042", product="Mega", bDeviceClass="02")
check("there, without a port", "no serial port" in usb_ports.find_mega(lambda: False, 0.3)["error"])
sysfs("1-1.3/1-1.3:1.0/tty/ttyACM0")
svc = robot_service.RobotService(Refused, lambda: "/dev/ttyACM0")
Refused.error = OSError(13, "x")
svc._connect()
find, usb_ports.find_mega = usb_ports.find_mega, lambda c: find(c, 0.3)
res = svc.reconnect()
check("there, but not allowed", "ttyACM0" in res["error"] and "no permission" in res["error"] and "seen" not in res, res)
usb_ports.find_mega = find
check("connected", usb_ports.find_mega(lambda: True)["ok"])

# ---- a wheelbase that went idle
class Sleepy(FakeMega):
    """As firmware 12 does: asleep it answers nothing useful, and the wake flag starts it again after a while."""
    back = flag = 0

    def send_drive(self, x, y, wake=False, **k):
        if wake and not self.flag and self.back is not None:
            self.st.update(connected=0, asleep=0)
            self.back = time.monotonic() + 0.8
        self.flag = wake
        if self.back and time.monotonic() > self.back:
            self.st["connected"], self.back = 1, 0
        return FakeMega.send_drive(self, x, y, **k)


mega = Sleepy()
mega.st.update(fw=12, asleep=1)
svc = robot_service.RobotService(base_factory=lambda port: mega, find_port=lambda: "fake").start()
wait(lambda: svc.status()["fresh"])
check("asleep and without control: not woken", not svc.move(1, 0, 0.5)["ok"] and mega.st["asleep"])
check("taking control wakes it", svc.arm()["ok"] and wait(lambda: not mega.st["connected"]) and wait(lambda: mega.st["connected"]) and not mega.st["asleep"])
mega.st.update(asleep=1)
time.sleep(0.6)
check("asleep is no reason to refuse", svc.status()["drive_blocked"] is None)
res = svc.move(1, 0, 0.5)
check("a drive button wakes it and says so", not res["ok"] and res["error"] == robot_service.ASLEEP and not svc.status()["moving"], res)
wait(lambda: mega.st["connected"] and not mega.st["asleep"], 3)
time.sleep(0.2)
check("then it drives", svc.move(1, 0, 0.3)["ok"] and wait(lambda: (100, 0) in mega.sent))
time.sleep(0.5)
del mega.sent[:]
mega.st.update(connected=0, asleep=1)
time.sleep(0.2)
res = svc.run_plan([{"forward": 1, "turn": 0, "left": None, "right": None, "seconds": 0.3, "dial": None, "say": "forward"}])
check("a chat command waits until it is awake, then runs", res["ok"] and mega.st["connected"] and wait(lambda: (100, 0) in mega.sent), res)
wait(lambda: not svc.status()["moving"])
mega.back = None
mega.st.update(connected=0, asleep=1)
time.sleep(0.2)
was, robot_service.WAKE_S = robot_service.WAKE_S, 0.7
res = svc.run_plan([{"forward": 1, "turn": 0, "left": None, "right": None, "seconds": 0.3, "dial": None, "say": "forward"}])
check("one that stays silent is reported", not res["ok"] and "does not answer" in res["error"], res)
robot_service.WAKE_S = was
mega.st.update(connected=1, asleep=0, x=40)
time.sleep(0.2)
check("no new session while he is driven", not svc.wake_wheels()["ok"])
mega.st.update(x=0, fw=11)
time.sleep(0.2)
check("older firmware can't", "firmware" in svc.wake_wheels()["error"])
log = open(os.path.join(weight_index.INDEX_ROOT, "wheelbase.log")).read()
story = svc.wheel_log()["sleep"]
check("the last sleep in a few lines", 2 <= len(story) <= 10 and any("asleep" in l for l in story) and any("asked to wake it" in l for l in story) and max(map(len, story)) < 130, story)
L = "2026-12-26 21:0%d:00 wheelbase %s | connected, joy in control, reply 4a 0%d, 5 valid, 0 not, Mega up 9 s"
story = svc.sleep_story([L % (1, "new answer", 1), L % (2, "asked to wake it", 2), "2026-12-26 21:03:00 wheelbase connected after 2 silent seconds | It stopped answering. | Mega up 9 s, last bytes 1, reply 4a 03, 5 valid, 0 not"])
check("waking without having noticed the sleep is said", "did not notice" in story[0] and "21:02:00  asked to wake it  [4a 02]" in story and "It stopped answering" in story[-1], story)
check("no sleep, no story", svc.sleep_story([L % (1, "new answer", 1)]) == [])
check("sleep and waking are in the log", "asleep, left alone" in log and "asked to wake it" in log)
svc.stop()
# ---- "turn right until you see ...": what is said, and what the detector is asked. The driving is in test_seek.py
import seek
class Asked(object):
    def start(self, do, see, match, speed):
        self.got = (do, see, [d["label"] for d in match([{"label": "motorcycle", "conf": .9}, {"label": "person", "conf": .9}])], speed)
        return "going"
class Free(object):
    dial = 5
    arm_by_voice = why_blocked = staticmethod(lambda: None)
seek.SEEK, was = Asked(), agent_server.trt_detector.available
agent_server.trt_detector.available = lambda: True
was_running = agent_server.trt_detector.running
agent_server.trt_detector.running = lambda: True
say = lambda t: agent_server.robot_chat_reply(Free(), t, spoken=True)[0]
check("until he sees it", say("turn right until you see a motorcycle") == "going" and seek.SEEK.got == ("right", "a motorcycle", ["motorcycle"], "creep"), seek.SEEK.got)
check("until he sees the person who asks", say("drive forward slowly until you see me") == "going" and seek.SEEK.got == ("forward", "you", ["person"], "creep"), seek.SEEK.got)
seek.SEEK.got = None
check("a thing that he can't recognize: he says so and stays", "doesn't know what a welder looks like" in say("turn left until you see a welder") and seek.SEEK.got is None)
agent_server.trt_detector.available = lambda: False
check("no detector: he says so and stays", "isn't installed" in say("turn left until you see a dog") and seek.SEEK.got is None)
check("\"look for a job\" is no order to move", say("look for a job") is None)
agent_server.trt_detector.available, seek.SEEK = was, None
agent_server.trt_detector.running = was_running
class Eye(object):
    n = 1
    def fresh_frame(self):
        return self.n, None
keep = agent_server.VISION, agent_server.vision_detector.small_jpeg, agent_server.trt_detector.detect_jpeg, agent_server.trt_detector.ram_ok_for_trt
agent_server.VISION, agent_server.vision_detector.small_jpeg = Eye(), lambda *a: b"x"
agent_server.trt_detector.detect_jpeg = lambda j, **k: {"ok": not agent_server.trt_detector.daemon_paused(), "detections": [{"label": "dog", "conf": .9, "box": [1, 1, 9, 9]}]}
agent_server.trt_detector.ram_ok_for_trt = lambda *a: True
was_running2 = agent_server.trt_detector.running
agent_server.trt_detector.running = lambda: True
agent_server.trt_detector.pause_daemon()
check("the detector is woken for it, and each picture counts once", agent_server._seek_look()[0]["label"] == "dog" and agent_server._seek_look() is None)
agent_server.VISION, agent_server.vision_detector.small_jpeg, agent_server.trt_detector.detect_jpeg, agent_server.trt_detector.ram_ok_for_trt = keep
agent_server.trt_detector.running = was_running2
class Round(object):
    why, n = None, 0
    def start(self, what="around"):
        self.n += 1
        return self.why
agent_server.around.AROUND = Round()
got = agent_server.robot_chat_reply(svc, "Twisty, look around")
check("look around in the chat begins a round", got[0] and "Twisty stop" in got[0] and agent_server.around.AROUND.n == 1, got)
agent_server.around.AROUND.why = "No room."
check("or he says why not", agent_server.robot_chat_reply(svc, "map this room")[0] == "No room." and agent_server.robot_chat_reply(svc, "look around", for_api=True) == (None, None))
agent_server.around.AROUND = None

# ---- a finger on the map while he turns for it
class Turning(object):
    on, ended = True, 0.0

    def busy(self):
        return self.on

    def stop(self):
        self.on = False

    def show(self):
        return {}


keep_around, agent_server.around.AROUND = agent_server.around.AROUND, Turning()
out = agent_server.his_map({"action": "go", "do": "plan", "x": 1.0, "y": 1.0})
check("a tap on the map doesn't end the round", agent_server.around.AROUND.on and "Stop first" in out.get("error", ""), out.get("error"))
agent_server.his_map({"action": "go", "do": "stop"})
check("Stop does", not agent_server.around.AROUND.on)
agent_server.around.AROUND = keep_around


# ---- a Mega that restarts waits for new firmware first, and stays there as long as anything is sent to it
class Booting(FakeMega):
    """BOOT_S after a restart its program starts. A byte before that holds it until the line was quiet for QUIET_S. (Really about 1 s and 5 s.)"""
    BOOT_S, QUIET_S = 0.3, 0.8

    def __init__(self, port="fake"):
        FakeMega.__init__(self, port)
        self.said, self.last, self.at = None, 0.0, []
        self.restart()

    def restart(self):
        self.up, self.starts = False, time.monotonic() + self.BOOT_S

    def poll_status(self):
        self.up = self.up or time.monotonic() >= self.starts
        if self.up and not self.silent:
            self.status_time, self.said = time.monotonic(), dict(self.st)
        return self.said

    def send_drive(self, *a, **k):
        self.at.append(time.monotonic())
        self.poll_status()
        if not self.up:
            self.starts = time.monotonic() + self.QUIET_S
            return True
        return FakeMega.send_drive(self, *a, **k)


keep_mute, robot_service.MUTE_S = robot_service.MUTE_S, 0.4
boards = []
svc = robot_service.RobotService(lambda port: boards.append(Booting(port)) or boards[-1], lambda: "fake").start()


def until(test, seconds=5.0):
    end = time.monotonic() + seconds
    while time.monotonic() < end and not test():
        time.sleep(0.02)
    return bool(test())


check("nothing is sent before the Mega has said something", until(lambda: boards and boards[0].at) and boards[0].up and boards[0].at[0] >= boards[0].starts)
b = boards[0]
b.restart()
check("a Mega that restarts by itself comes back, although it was sent something at first", until(lambda: b.up) and until(lambda: svc.status()["fresh"], 1) and len(boards) == 1)
n = len(b.at)
check("then he sends again", until(lambda: len(b.at) > n, 1))
b.silent = True
time.sleep(0.6)
n = len(b.at)
time.sleep(0.3)
check("a silent Mega is left alone", len(b.at) == n, len(b.at) - n)
svc.estop()
check("but a new E-stop is sent at once", b.st["estop"] == 1 and len(b.at) > n)
time.sleep(0.2)
n = len(b.at)
time.sleep(0.3)
check("not for ever", len(b.at) == n, len(b.at) - n)
b.st.update(estop=0, estop_by="")
b.silent = False
check("and again when the Mega is back", until(lambda: b.st["estop"] == 1, 1))
svc.stop()
robot_service.MUTE_S = keep_mute

print("RESULT {0} passed, {1} failed".format(PASS, FAIL))
sys.exit(1 if FAIL else 0)
