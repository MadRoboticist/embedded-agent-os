#!/usr/bin/env python3
"""
Keeps the robot base (Mega 2560 on USB) under control of the TX1 agent.

One thread owns the serial port. It sends a packet every 50 ms, which is the
heartbeat the Mega needs, and reads the STAT telemetry. Everything else only
changes the state that thread sends.

The base moves on a TX1 command only while the Mega reports autonomy=1:
  - Share on the Xbox grants it.
  - arm() from the web UI grants it, with or without an Xbox. It does not depend on
    that page staying open, so the agent can be commanded by voice alone.
  - A spoken motion command does the same as arm() while no Xbox is connected.
Losing the Xbox does not end it. An Xbox connecting or waking up does.

Every motion has an end time, so nothing keeps driving because a caller vanished.

Environment: ROBOT_BASE=0 disables this, ROBOT_PORT names the port,
ROBOT_MAX_SPEED (percent, default 100) and ROBOT_DIAL (starting speed dial, default 0, at most 14).

Python 3.6 compatible.
"""
import collections
import errno
import json
import math
import os
import re
import sys
import threading
import time
import uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "external", "overlay", "opt", "agent", "hardware"))

import drive_recorder
import gyro
import motion_priority
import performance
import sensor_topics
import bag
import robot_base
import robot_language
import simulator
import usb_ports
import weight_index

LATE_S = 0.2                # between two commands: half of the time after which the Mega lets go
PERIOD_S = 0.05
STAT_STALE_S = 1.0
# Without a word from the Mega for this long, nothing is sent to it. It may have restarted: then it first waits for new firmware, and any byte
# that comes in that time keeps it there until the line has been quiet for some seconds. Its own program would never start.
MUTE_S = 2.0
ESTOP_TRY_S = 1.0          # but a new E-stop is sent anyway, for this long
REOPEN_S = 2.0
MAX_MOVE_S = 3.0           # for move() and arms(); plans have the limits in robot_language
MIN_FIRMWARE = 4
ARMS_PATH = os.path.join(simulator.ROOT, "arms.json")
LOG_MAX = 200000
WAKE_FIRMWARE = 12
STILL_FIRMWARE = 15         # before it, the Mega took an Xbox stick that rests off center, or a stuck button, for use without end
XBOX_BUTTONS = ("A", "B", "X", "Y", "LB", "RB", "View", "Share", "Menu", "Guide", "the left stick's button", "the right stick's button",
                "up on the D-pad", "down on the D-pad", "left on the D-pad", "right on the D-pad")
HOLD_GAIN = 1.0             # stick for each radian off course while a plan drives straight, at the highest speed setting
HOLD_MOST = 0.3             # and at most, also of what is added against his pull
STEER_S = 0.4             # a steering command of drive_to lives this long
CREEP_S = 2.5             # and one to creep. So slowly he doesn't get far in that time, but each time the stick goes to rest his brake closes: looking takes long on a busy TX1
WAKE_S = 12.0              # waking the wheelbase takes about 3 s
ASLEEP = "The wheelbase was asleep. I'm waking it, so try again in a few seconds."
TAKEN_OVER = "You took over, so I'm waiting. Press Resume or say \"resume\" when I may move again."


def _env_int(name, default, lo, hi):
    try:
        return robot_base.clamp_int(os.environ.get(name, default), lo, hi)
    except (TypeError, ValueError):
        return default


def xbox_in_use(stat):
    """What the Mega takes for use of the Xbox right now, in words, or None. The same limits as in Twisty.ino."""
    old, found = int(stat.get("fw") or 0) < STILL_FIRMWARE, []
    for stick, axes in (("left", ("lh", "lv")), ("right", ("rh", "rv"))):
        v = max((int(stat.get(a, 128)) for a in axes), key=lambda n: abs(n - 128))
        drive = stick == "left"
        if (abs(v * 200 / 255.0 - 100) >= 11 if drive else abs(2 * v - 255) >= 20) if old else abs(v - 128) > 32:
            found.append("the %s stick is %d%% off center" % (stick, round(abs(v - 128) / 1.28)))
    if old:
        found += ["the %s trigger is pressed" % name for name, key in (("left", "lt"), ("right", "rt")) if int(stat.get(key) or 0) > 10]
        found += ["%s is pressed" % name for n, name in enumerate(XBOX_BUTTONS) if int(stat.get("btns") or 0) >> n & 1]
    return " and ".join(found) or None


def _span(seconds):
    s = int(seconds or 0)
    return "%d s" % s if s < 120 else "%d min" % (s // 60)


def wake_words(wake):
    """"low 120 ms, high 5 ms, low 0.29 ms" for a WAKE line."""
    level, out = wake["first"], []
    for us in wake["us"]:
        out.append("%s %.3g ms" % ("high" if level else "low", us / 1000.0))
        level = not level
    out.append("then %s" % ("high" if level else "low"))
    return ", ".join(out)


def open_problem(port, error):
    """Why the Mega could not be opened, for people. The full error is in agent.log."""
    code = getattr(error, "errno", None)
    if code == errno.EACCES:
        return ("the Mega is plugged in, but Twisty has no permission to use it. "
                "Restarting the TX1 should give it to him")
    if code == errno.EBUSY:
        return "the Mega is plugged in, but another program is using it"
    return "could not open the Mega (%s)" % (error or port)


class RobotService(object):
    def __init__(self, base_factory=None, find_port=None):
        self._make_base = base_factory or robot_base.RobotBase
        self._find_port = find_port or robot_base.find_mega_port
        self.max_speed = _env_int("ROBOT_MAX_SPEED", 100, 0, robot_base.USB_MAX_SPEED)
        self.dial = _env_int("ROBOT_DIAL", 0, 0, robot_base.MAX_DIAL)
        self._wheels = None         # (connected, drops, seconds the Mega runs) of the last status
        self._wheels_note = ""      # how the wheelbase was last lost
        self._asleep = False
        self._gentle_at = -99.0     # when the Mega was last told how hard the Xbox stick may push an arm down
        self._load_arm_power()
        self._told = 0              # status lines in a row with the wheels told to move
        self._replies = set()       # what the wheelbase has answered, and whether it was told to move
        self._button = ""               # what the joystick's power button sent last
        self._lock = sensor_topics.TimedLock(threading.RLock(), "robot_service._lock")
        self._log_later = []
        self._wake = threading.Event()
        self._quit = threading.Event()
        self._thread = None
        self._base = None
        self._reset_base = False
        self._link = "not connected"
        self._stat = None
        self._stat_at = 0.0
        self.taps = []                  # each(when, STAT, motion sensor lines) is called every round, see brake_ear.py and brake_sound.py
        self._person_drove_at = None
        self.told = collections.deque(maxlen=3000)      # (when, (x, y, dial) at the wheels or None): what they were told, without gaps
        self._motion = None        # (x, y, end time)
        # Where his arms are, in degrees as in simulator.py. Nothing on him measures that: it is worked out from what the motors were told,
        # and right again whenever an arm reaches its end
        self.arms_at, self._armed_at = {"left": simulator.ARM_MIN, "right": simulator.ARM_MIN}, None
        self._arms = {}            # "left" / "right": (packet byte, end time)
        self._plan = []            # steps still to run, see robot_language
        self._plan_step = None     # the step running now
        self._plan_until = 0.0
        self._trip = None           # token of a drive to a place, see drive_to
        self._trip_end = None, ""   # the last one that something ended, and what: it may be over again when somebody asks
        self._trip_says = ""
        self._let_go, self._zero_since = 0.0, None      # see _arriving()
        self._moved_by = ""         # where the last move of a person came from
        self._sent_at = None        # when he last told the wheels to move
        self._mute = False          # nothing is sent, because the Mega says nothing
        self.slips = 0              # how often a push ended because this program was late
        self._trip_dial = None      # the speed setting that a drive asks for, instead of the usual one
        self._paused = False       # a person interrupted the agent and has not resumed it
        self.planning = False      # the language model is working out a motion
        self._enable = False       # web arm requested or active
        self._confirmed = False    # the Mega has granted that request
        self._token = None
        self._estop_since = None   # unconfirmed E-stop request
        self._clear_until = 0.0
        self._release_until = 0.0
        self._wake_until = 0.0     # the Mega is being asked to wake the wheelbase
        self.steering = None        # steering.Steering: how he pulls to one side, and how far he was seen to turn
        self._course = None         # (step, how far he had turned when it began)
        self._unmoved = False      # told to move, but the camera's view doesn't change
        self._note = ""

    # ------------------------------------------------------------- thread

    def start(self):
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="robot-base")
            self._thread.daemon = True
            self._thread.start()
        return self

    def stop(self, wait_s=1.0, reset_base=False):
        """Stop the base and release the port. reset_base: and restart the Mega, as its reset button does."""
        with self._lock:
            self._release("Agent stopped")
        if reset_base:
            self._log("Restart robot was pressed | " + self._now())
        self._reset_base = reset_base
        self._quit.set()
        self._wake.set()
        if self._thread is not None and self._thread is not threading.current_thread():
            self._thread.join(wait_s)

    def _run(self):
        while not self._quit.is_set():
            try:
                if self._base is None and not self._connect():
                    self._quit.wait(REOPEN_S)
                    continue
                self._step()
                performance.beat("wheels", LATE_S)
            except Exception as e:
                print("[robot] %s" % e)
                self._disconnect("error: %s" % str(e)[:100])
                self._quit.wait(REOPEN_S)
                continue
            self._wake.wait(PERIOD_S)
            self._wake.clear()
        if self._base is not None:
            bag.put("cmd", time.monotonic(), {"x": 0, "y": 0, "dial": self.dial})
            self._base.send_drive(0, 0, self.dial)
            if self._reset_base:
                try:
                    ser = self._base.ser
                    ser.flush()
                    time.sleep(0.05)        # it has stopped
                    ser.dtr = False
                    time.sleep(0.1)
                    ser.dtr = True          # this edge resets the board
                    time.sleep(0.05)
                except Exception as e:
                    print("[robot] could not restart the Mega: %s" % e)
            self._base.close()
            self._base = None

    def _connect(self):
        if robot_base.serial is None and self._make_base is robot_base.RobotBase:
            self._link = "pyserial is not installed (sudo apt-get install python3-serial)"
            return False
        port = self._find_port()
        if not port:
            self._link = "Mega not found on USB (set ROBOT_PORT if it is a ttyUSB port)"
            return False
        self._link = "connecting to %s" % port
        base = self._make_base(port)
        if not base.open():
            self._link = open_problem(port, getattr(base, "error", None))
            return False
        with self._lock:
            self._release("")
            self._stat = None
            self._stat_at = 0.0
            self._base = base
            self._link = "ok"
        return True

    def _disconnect(self, why):
        performance.pause("wheels")
        with self._lock:
            base, self._base = self._base, None
            self._release("Lost the Mega")
            self._stat = None
            self._link = why
        if base is not None:
            base.close()

    def _step(self):
        base, begun = self._base, time.monotonic()
        stat = base.poll_status()
        read = time.monotonic()
        with self._lock:
            now, was = time.monotonic(), self._stat
            if stat is not self._stat:
                self.told.append((now, (stat.get("x") or 0, stat.get("y") or 0, stat.get("dial") or 0) if stat and stat.get("connected") else None))
            self._stat, self._stat_at = stat, base.status_time
            self._watch_wheels(stat)
            self._watch_button(base)
            if stat and stat is not was:
                bag.put("stat", self._stat_at or now, stat)
            imu = getattr(base, "imu", None)
            for at, line in imu or ():
                bag.put("imu", at, line)
            for tap in self.taps[:]:
                tap(now, stat, imu)
            if imu:
                base.imu = []
                driven = not stat or bool(stat.get("x") or stat.get("y"))
                for at, line in imu:
                    gyro.GYRO.feed(line, at, driven)
            self._follow_arms(now, stat)
            self._update(now)
            self._advance(now)
            x = y = 0
            if self._motion is not None:
                if now >= self._motion[2]:
                    self._motion = None
                    if self._plan_step is None:         # whoever lets go says so. This one just stopped coming
                        self._slip("no new command came in time from %s" % ("his own program" if self._trip else self._moved_by))
                else:
                    x, y = self._motion[:2]
            for side in list(self._arms):
                if now >= self._arms[side][1]:
                    del self._arms[side]
            stopped = (robot_base.ARM_STOP, 0)
            dial = self.dial
            if self._plan_step is not None and self._plan_step.get("dial") is not None:
                dial = self._plan_step["dial"]
            elif self._plan_step is not None and self._plan_step.get("creep"):
                dial = 0
            elif self._trip and self._trip_dial is not None:
                dial = self._trip_dial
            x, y = self._steady(x, y, dial)
            x, y = self._arriving(now, stat, x, y)
            if (x or y) and self._sent_at is not None and now - self._sent_at > 0.35:
                self._slip("nothing was sent for %.1f s" % (now - self._sent_at))        # the Mega lets go after 0.4 s
            mute = self._muted(now)
            self._sent_at = now if (x or y) and not mute else None
            waking = now < self._wake_until
            if waking:
                x = y = 0                   # the Mega ignores the request while anything is commanded
            args = dict(dial=dial, l_arm=self._arms.get("left", stopped)[0],
                        r_arm=self._arms.get("right", stopped)[0], estop=self._estop_since is not None,
                        enable=self._enable, clear=now < self._clear_until, release=now < self._release_until)
            if waking:
                args["wake"] = True
        done = time.monotonic()
        self._write_logs()                  # what _log kept while the lock was held
        if base.ser is not None and not mute:
            bag.put("cmd", done, dict(args, x=x, y=y))
        if base.ser is None or not mute and not base.send_drive(x, y, **args):
            self._disconnect("USB link lost, reconnecting")
        performance.took("wheels", (read - begun, now - read, done - now, time.monotonic() - done))
        down = int(round(robot_language.ARM_DOWN[0] * 100))
        if stat and not mute and stat.get("arm_down") not in (None, down) and now - self._gentle_at > 1.0:
            self._gentle_at = now
            bag.put("cmd", time.monotonic(), {"arm_down": down})
            base.send_arm_down(down)

    def _muted(self, now):
        """Whether to send nothing now. See MUTE_S. Called with the lock held."""
        mute = self._stat is None or now - self._stat_at > MUTE_S
        if mute and not self._mute and self._stat is not None:
            self._log("the Mega sends no status any more, so nothing is sent to it until it does")
        self._mute = mute
        return mute and not (self._estop_since is not None and now - self._estop_since < ESTOP_TRY_S)

    @staticmethod
    def _load_arm_power():
        try:
            with open(ARMS_PATH) as f:
                got = json.load(f)
            for at, key in ((robot_language.ARM_POWER, "arm_power"), (robot_language.ARM_DOWN, "arm_down")):
                at[0] = robot_base.clamp_int(got[key], 10, 100) / 100.0
        except (OSError, IOError, ValueError, KeyError, TypeError):
            pass

    def _slip(self, why):
        self.slips += 1
        if self.slips <= 5 or self.slips % 50 == 0:
            self._log("the stick went back to rest while he drove, %s (%d times since the start) | %s" % (why, self.slips, self._now()))

    def _arriving(self, now, stat, x, y):
        """The wheelbase dropped out for a moment while he was driving: then the Mega holds back every push until the stick was at rest once. A
        person lets go by himself. The agent, who pushes on, must be made to."""
        if not (x or y) or not stat:
            self._zero_since = None
            return x, y
        if stat.get("x") or stat.get("y"):
            self._zero_since = None
        elif self._zero_since is None:
            self._zero_since = now
        if stat.get("hold") and self.agent_moving() and now - self._let_go > 1.5:
            self._let_go = now
            self._log("he lets go of the stick, because the Mega holds it back after a new connection | " + self._now())
        return (0, 0) if now - self._let_go < 0.4 else (x, y)

    def note(self, text):
        """For the wheelbase log."""
        with self._lock:
            self._log("%s | %s" % (text, self._now()))

    def not_arriving(self):
        """Why what he tells the wheels hasn't reached them for three seconds, or None."""
        with self._lock:
            st = self._stat or {}
            if self._zero_since is None or time.monotonic() - self._zero_since < 3.0:
                return None
            self._log("told to drive, but the Mega passes on nothing | " + self._now())
            return "the wheelbase is not connected" if not st.get("connected") else "the Mega holds my commands back" if st.get("hold") else \
                "the %s has control" % st["source"] if st.get("source") not in (None, "usb", "idle") else "the Mega passes none of my commands on"

    def _follow_arms(self, now, stat):
        dt, self._armed_at = 0.0 if self._armed_at is None else min(0.3, max(0.0, now - self._armed_at)), now
        if not stat or stat.get("estop"):
            return
        if stat.get("source") == "xbox":
            told = stat.get("rh", robot_base.ARM_STOP), stat.get("rv", robot_base.ARM_STOP)
        else:
            told = [self._arms.get(side, (robot_base.ARM_STOP, 0))[0] for side in ("left", "right")]
        for side, up, v in (("left", robot_language.LEFT_ARM_UP, told[0]), ("right", -1.0, told[1])):        # the stick's Y axis reads low when pushed up
            power = ((v or 0) - robot_base.ARM_STOP) / 127.0 if v is not None else 0.0
            if abs(power) > 0.1:
                self.arms_at[side] = min(simulator.ARM_MAX, max(simulator.ARM_MIN, self.arms_at[side] + power * up * simulator.ARM_DEG_S * dt))

    def _watch_wheels(self, stat):
        """Note every loss of the wheelbase and what came before it."""
        if not stat:
            return
        on, drops, up = bool(stat.get("connected")), int(stat.get("drops") or 0), int(stat.get("up") or 0)
        old, self._wheels = self._wheels, (on, drops, up)
        asleep = bool(stat.get("asleep"))
        if asleep != self._asleep:
            self._asleep = asleep
            self._log(("asleep, left alone until someone wants to drive | " if asleep else "no longer asleep | ") + self._now())
        rec = drive_recorder.RECORDER
        unmoved = bool(rec is not None and rec.still)
        if unmoved and not self._unmoved:
            self._log("told to move, but the camera's view doesn't change | " + self._now())
        self._unmoved = unmoved
        if "up" not in stat:            # older firmware
            why = "Lost." if old and old[0] and not on else None
        elif old and up < old[2]:
            why = "The Mega restarted." if old[0] else None
        elif old and drops != old[1]:
            why = "It stopped answering after %s connected, %s after the last drive command." % (
                _span(stat.get("drop_after")), _span(stat.get("drop_idle")))
        else:
            why = None
        if why:
            self._wheels_note = why
        if why or old is None or on != old[0]:
            self._log("%s | %s | Mega up %s s, last bytes %s, reply %s, %s valid, %s not" % (
                ("connected" + self._way(stat)) if on else "NOT connected", why or "-", up, stat.get("ctl_last"), stat.get("reply"), stat.get("ctl_ok"), stat.get("ctl_bad")))

        # It can answer and still refuse to drive. Its answers may tell, so note each new one.
        moving = on and max(abs(stat.get("x") or 0), abs(stat.get("y") or 0)) >= 30
        self._told = self._told + 1 if moving else 0
        key = (stat.get("reply"), moving)
        if on and stat.get("reply") and key not in self._replies and self._told != 1 and len(self._replies) < 60:
            self._replies.add(key)
            self._log("new answer | " + self._now())

    def _now(self):
        """What the Mega tells the wheelbase, and what that says, for the log."""
        st = self._stat
        if not st:
            return "the Mega sends no status (%s)" % self._link
        return "%s%s, %s in control, told %s, %s at speed %s, E-stop %s, held back %s, reply %s, %s valid, %s not, Mega up %s s" % (
            "connected" if st.get("connected") else "NOT connected", ", asleep" if st.get("asleep") else "", st.get("source"), st.get("x"), st.get("y"), st.get("dial"),
            "on" if st.get("estop") else "off", "yes" if st.get("hold") else "no", st.get("reply"), st.get("ctl_ok"), st.get("ctl_bad"), st.get("up"))

    def wheel_log(self, lines=150):
        """The end of the log, after a line on how it is now."""
        try:
            with open(os.path.join(weight_index.INDEX_ROOT, "wheelbase.log")) as f:
                old = f.read().splitlines()
        except OSError:
            old = []
        with self._lock:
            return {"ok": True, "now": self._now(), "lines": old[-lines:], "sleep": self.sleep_story(old)}

    @staticmethod
    def sleep_story(lines):
        """The last time it slept or was woken, a few short lines: when, what happened, what it answered."""
        got = []
        for line in lines:
            m = re.match(r"\S+ (\S+) wheelbase (.*)$", line)
            if m:
                what = m.group(2).split(" | ")
                reply = re.search(r"reply (.*?), \S+ valid", m.group(2))
                got.append((m.group(1), what[0].split(",")[0] + (": " + what[1] if len(what) > 2 and what[1] != "-" else ""), reply.group(1) if reply else ""))
        slept = [i for i, g in enumerate(got) if g[1] == "asleep"]
        woken = [i for i, g in enumerate(got) if g[1] == "asked to wake it"]
        if not slept and not woken:
            return []
        at = slept[-1] if slept else woken[-1]
        note = []
        if woken and at < woken[-1] and any(g[1] == "no longer asleep" for g in got[at:woken[-1]]) or not slept:
            at, note = woken[-1], ["He did not notice that it was asleep before it was woken."]
        return note + ["%s  %s%s" % (t, what, "  [%s]" % reply if reply else "") for t, what, reply in got[max(0, at - 3):at + 6]]

    @staticmethod
    def _way(stat):
        """What the Mega did right before the wheelbase answered."""
        return {1: " after playing the power button", 2: " after holding the line low", 3: " after 2 silent seconds", 4: " after 10 silent seconds"}.get(stat.get("way"), "")

    def _watch_button(self, base):
        """Note what the joystick's power button sent."""
        wake = getattr(base, "wake", None)
        if wake:
            base.wake = None
            self._button = wake_words(wake)
            self._log("joystick line after a silence: %s" % self._button)

    def _log(self, line):
        """A line for the log. Called with _lock held, often: the disk is written after the lock is let go (see _step),
        so the wheels and the stick don't wait for the SSD."""
        line = "%s wheelbase %s" % (time.strftime("%Y-%m-%d %H:%M:%S"), line)
        self._log_later.append(line)
        raw = getattr(self._lock, "_lock", self._lock)
        try:
            held = raw._is_owned()
        except AttributeError:
            held = False
        if not held:
            self._write_logs()

    def _write_logs(self):
        """Writes the lines _log kept. Never with _lock held."""
        while self._log_later:
            try:
                line = self._log_later.pop(0)
            except IndexError:
                return
            self._write_log(line)

    @staticmethod
    def _write_log(line):
        print("[robot] " + line)
        path = os.path.join(weight_index.INDEX_ROOT, "wheelbase.log")
        try:
            if os.path.exists(path) and os.path.getsize(path) > LOG_MAX:
                os.replace(path, path + ".old")
            with open(path, "a") as f:
                f.write(line + "\n")
        except OSError:
            pass

    def _update(self, now):
        """Apply telemetry and timeouts. Called with the lock held."""
        if self._estop_since is not None and self._stat_at > self._estop_since and self._flag("estop"):
            self._estop_since = None
        if self._enable:
            if self._flag("autonomy"):
                self._confirmed = True
            elif self._confirmed:
                self._release("Control was taken back from the agent")
        elif self._flag("autonomy") and now >= self._release_until:
            self._note = "Share handed control to the agent"
        if not self._flag("autonomy"):
            self._paused = False       # getting control back takes "take control" or Share, which is a restart signal
            if motion_priority.held():
                motion_priority.end_hold()
        blocked = self._blocked(now)
        if blocked:
            self._arms.clear()
        drive_blocked = self._drive_blocked(now)
        if self._motion is not None and drive_blocked:
            self._motion = None
        if self._plan_step is not None or self._plan or self._trip:
            why = blocked or (drive_blocked if self._trip or self._drives(self._plan + [self._plan_step]) else None)
            if why:
                self._trip_end = self._trip, why
                self._motion = None
                self._arms.clear()
                self._drop_plan()
                self._note = "Plan stopped early. " + why

    @staticmethod
    def _drives(steps):
        return any(s and (s["forward"] or s["turn"]) for s in steps)

    def _drop_plan(self):
        self._plan = []
        self._plan_step = None
        self._trip = self._trip_dial = None

    def _advance(self, now):
        """Start the next plan step when the current one is over."""
        if self._plan_step is not None and now < self._plan_until:
            return
        if not self._plan:
            self._plan_step = None
            return
        s = self._plan_step = self._plan.pop(0)
        end = self._plan_until = now + s["seconds"]
        self._motion = None
        self._arms.clear()
        if s["forward"] or s["turn"]:
            push = self.max_speed
            if s.get("creep"):
                import creep            # not above: it needs the cameras' modules
                g = creep.gears(s["creep"] == "ultra")
                push = 100 * g["forward" if s["forward"] > 0 else "backward" if s["forward"] else "turn"]
            x, y = [int(math.copysign(max(1, round(abs(v) * push)), v)) if v else 0 for v in (s["forward"], s["turn"])]
            self._motion = (x, y, end)
        self._set_arms(s["left"], s["right"], end)

    def _steady(self, x, y, dial):
        """What to tell the wheels so that he goes where the agent wants: against his pull, and straight where a plan says
        straight. A person's stick is never changed."""
        feel = self.steering
        if feel is None or not x or not self.agent_moving():
            return x, y
        add, step = -feel.pull(x) * x / 100.0, self._plan_step
        # Backward only once it was seen that the stick turns him the same way there: else this would steer him off course
        if step is not None and not step["turn"] and (x > 0 or feel.knows(x)):
            turned = feel.turned()
            if turned is not None:
                if self._course is None or self._course[0] is not step:
                    self._course = (step, turned)
                add -= HOLD_GAIN / max(0.4, simulator.pace(dial)) * (turned - self._course[1])        # a slow base answers less to the same stick
        most = min(HOLD_MOST, 0.6 * abs(x) / 100.0) * 100
        return x, max(-self.max_speed, min(self.max_speed, int(round(y + max(-most, min(most, add * 100))))))

    def _set_arms(self, left, right, end):
        # The stick's Y axis reads low when pushed up.
        for side, v in (("left", left), ("right", None if right is None else -right)):
            if v is not None:
                self._arms[side] = (robot_base.ARM_STOP + int(round(v * 127)), end)

    def _release(self, note):
        self._motion = None
        self._arms.clear()
        self._drop_plan()
        self._enable = self._confirmed = False
        self._token = None
        if note:
            self._note = note

    # ------------------------------------------------------------- state

    def _flag(self, name):
        return bool(self._stat and self._stat.get(name))

    def _link_problem(self, now):
        if self._base is None:
            return "The robot base is not connected: %s." % self._link
        if self._stat is None or now - self._stat_at > STAT_STALE_S:
            return "The Mega is not sending status."
        return None

    def facts(self):
        """How he is right now, in words for the language model, or it makes that up."""
        with self._lock:
            now = time.monotonic()
            link = self._link_problem(now)
            stop = self._estop_since is not None or self._flag("estop")
            who = None if link or stop else self._blocked(now)
        return ("You are the robot Twisty. What is true at this moment: %s What you can do: drive when told how (\"drive forward for 2 seconds\"), go to a spot that is tapped on "
                "your map, turn once around to take photos for your map, move your arms. You can't explore by yourself yet. You think on an NVIDIA Jetson TX1 computer inside you, not in a cloud. You have two arms that go up and down, and no hands. If you don't know something, say so." % (
                    link if link else "The E-stop is ON, so you can't move." if stop else "The E-stop is off. " + (who or "You have control of your wheels.")))

    def put_right(self, reply):
        """reply of the language model, without a wrong claim that the E-stop is on or off."""
        with self._lock:
            on = None if self._link_problem(time.monotonic()) else self._estop_since is not None or self._flag("estop")
        said = robot_language.says_estop(reply)
        if said is None or on is None or said == on:
            return reply
        return "The E-stop is on." if on else "The E-stop is off. What I was going to say about it was wrong, so please ask me again."

    def _problem(self, now):
        """Why autonomy cannot be used at all, or None."""
        p = self._link_problem(now)
        if p:
            return p
        if int(self._stat.get("fw") or 0) < MIN_FIRMWARE:
            return "The Mega needs the new firmware (scripts/flash_mega.sh in robot-base-controller)."
        if self._estop_since is not None or self._flag("estop"):
            return "E-stop is active."
        return None

    def _blocked(self, now):
        """Why the agent does not have control, or None."""
        p = self._problem(now)
        if p:
            return p
        if not self._flag("autonomy"):
            if self._flag("xbox"):
                return "The Xbox has control. Press Share on it, or say \"%s\"." % robot_language.TAKE[0]
            return "I don't have control of the base. Press Take control, or say \"%s\"." % robot_language.TAKE[0]
        return None

    def _drive_blocked(self, now):
        """Why the wheels would not move, or None. The arms do not need the wheelbase."""
        p = self._blocked(now)
        if p is None and not self._flag("connected") and not self._flag("asleep"):
            p = "The Mega is not connected to the wheelbase. %sThe arms still work." % (self._wheels_note and self._wheels_note + " ")
        return p

    def _awake(self):
        return self._flag("connected") and not self._flag("asleep") and time.monotonic() >= self._wake_until

    def wake_wheels(self, wait=False):
        """Start a new session with the wheelbase, as restarting the Mega does, but nothing else restarts."""
        with self._lock:
            now = time.monotonic()
            p = self._link_problem(now)
            if p is None and int(self._stat.get("fw") or 0) < WAKE_FIRMWARE:
                p = "The Mega needs its newest firmware for that. Press Check for updates on the Settings page."
            if p is None and max(abs(self._stat.get("x") or 0), abs(self._stat.get("y") or 0)):
                p = "He is being told to move. Let go of the stick first."
            if p:
                return {"ok": False, "error": p}
            if now >= self._wake_until:
                self._log("asked to wake it | " + self._now())
                self._motion = None
                self._wake_until = now + 0.5
        if wait and not self._wait(self._awake, WAKE_S):
            return {"ok": False, "error": "The wheelbase does not answer. Is it switched on? The wheelbase log in Settings, Driving and arms, Wheelbase doesn't respond, may tell more."}
        return {"ok": True, "message": "The wheelbase is awake." if wait else "Waking the wheelbase. It takes a few seconds."}

    def _wait(self, test, timeout):
        self._wake.set()
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if test():
                    return True
            time.sleep(0.02)
        return False

    def agent_moving(self):
        """True while the agent plans or runs its own motion. People driving do not count."""
        with self._lock:
            return bool(self.planning or self._plan or self._plan_step is not None or self._trip)

    def wheels(self):
        """(x, y, dial) that the wheelbase is being told, whoever drives. None if that is unknown."""
        with self._lock:
            st = self._stat
            if self._link_problem(time.monotonic()) or not st or not st.get("connected"):
                return None
            return st.get("x") or 0, st.get("y") or 0, st.get("dial") or 0

    def told_since(self, since):
        """(now, [(seconds, (x, y, dial) or None)]): what the wheels were told from then until now, however long nobody asked.
        None where that is unknown."""
        now = time.monotonic()
        with self._lock:
            got = list(self.told)
        out, at, was, heard = [], since, None, None

        def add(until):
            """From at until then it was the last known command, but one that is older than STAT_STALE_S is not known to go on."""
            fine = max(at, min(until, heard + STAT_STALE_S)) if heard is not None else at
            for dt, w in ((fine - at, was), (until - fine, None)):
                if dt <= 0:
                    continue
                if out and out[-1][1] == w and out[-1][0] + dt < 0.25:
                    out[-1] = out[-1][0] + dt, w
                else:
                    out.append((dt, w))
        for t, w in got:
            if t > at:
                add(t)
                at = t
            was, heard = w, t
        if now > at:
            add(now)
        return now, out

    def reconnect(self):
        """Look for the Mega now, if need be by making the TX1 look at its USB again. Says what is wrong."""
        def connected():
            with self._lock:
                return self._link_problem(time.monotonic()) is None
        res = usb_ports.find_mega(connected)
        if res.pop("seen", None):
            port = res.pop("port")
            res["error"] = "The Mega is plugged in as %s, but it doesn't answer: %s." % (port, "it sends no status" if self._link == "ok" else self._link)
        return res

    def human_control(self):
        """What a person is commanding right now, for drive_recorder. None if nobody is."""
        with self._lock:
            if self.agent_moving() or self._link_problem(time.monotonic()) or self._flag("estop"):
                return None
            st = self._stat
            out = {"by": st.get("source"), "x": st.get("x") or 0, "y": st.get("y") or 0, "dial": st.get("dial") or 0,
                   "left": 0.0, "right": 0.0, "took_over": self._paused, "reply": st.get("reply")}
            if out["by"] == "xbox":
                arms = (st.get("rh", 128), st.get("rv", 128))
            elif out["by"] == "joy":
                arms = (robot_base.ARM_STOP, robot_base.ARM_STOP)
            elif self._motion is not None or self._arms:
                stopped = (robot_base.ARM_STOP, 0)
                x, y = self._motion[:2] if self._motion else (0, 0)
                told = st.get("source") == "usb" and (st.get("x") or st.get("y"))        # what the wheels really got, as the Mega says it
                out.update(by="web", x=x, y=y, dial=(st.get("dial") or 0) if told else self.dial)
                arms = (self._arms.get("left", stopped)[0], self._arms.get("right", stopped)[0])
            else:
                return None
            # Same signs as plan steps: positive is stick right (left arm) and stick up (right arm).
            out["left"] = round((arms[0] - robot_base.ARM_STOP) / 127.0, 2)
            out["right"] = round((robot_base.ARM_STOP - arms[1]) / 127.0, 2)
            return out

    def _interrupt(self):
        """A person used the web controls. If the agent was moving, it waits for resume()."""
        if self.agent_moving():
            self._drop_plan()
            self._motion = None
            self._arms.clear()
            self._paused = True
            self._note = TAKEN_OVER
        motion_priority.end_hold()

    def paused(self):
        with self._lock:
            return self._paused

    def resume(self):
        """The restart signal after an interruption. The interrupted plan does not continue."""
        with self._lock:
            self._paused = False
            self._note = "The agent may move again"
        return {"ok": True, "message": "Ready. I won't finish the old plan, so tell me what to do."}

    def status(self):
        # What others have to tell comes first, without the lock: it may wait for the SSD, and the wheels would wait with it
        steering, turning = self.steering.status() if self.steering else None, gyro.GYRO.state().get("rate") if gyro.GYRO.live() else None
        record = drive_recorder.RECORDER.status() if drive_recorder.RECORDER else None
        with self._lock:
            now = time.monotonic()
            fresh = self._link_problem(now) is None
            return {
                "ok": True, "link": self._link, "fresh": fresh,
                "blocked": self._blocked(now),
                "drive_blocked": self._drive_blocked(now), "armed": self._confirmed,
                "moving": self._motion is not None or bool(self._arms) or self._plan_step is not None,
                "step": self._plan_step["say"] if self._plan_step else self._trip_says if self._trip else None, "steps_left": len(self._plan),
                "agent_paused": self._paused, "training_hold": motion_priority.held(), "estop_pending": self._estop_since is not None,
                "note": self._note, "max_speed": self.max_speed, "dial": self.dial, "button": self._button,
                "arm_power": int(round(robot_language.ARM_POWER[0] * 100)), "arm_down": int(round(robot_language.ARM_DOWN[0] * 100)),
                "steering": steering, "turning": turning,
                "record": record,
                "stat": dict(self._stat) if fresh else None,
                "pad": getattr(self._base, "pad", None) if fresh else None,
            }

    # ------------------------------------------------------------- commands

    def estop(self):
        """Latch E-stop. ok is True only once the Mega has confirmed it."""
        with self._lock:
            self._release("E-stop pressed")
            self._clear_until = 0.0
            self._estop_since = time.monotonic()
        if self._wait(lambda: self._estop_since is None, 1.0):
            return {"ok": True, "message": "E-stop is active."}
        return {"ok": False, "error": "E-STOP NOT CONFIRMED by the Mega. Use the Guide button or cut the power."}

    def clear_estop(self):
        with self._lock:
            now = time.monotonic()
            p = self._link_problem(now)
            if p:
                return {"ok": False, "error": p}
            self._estop_since = None
            if not self._flag("estop"):
                return {"ok": True, "message": "E-stop is already clear."}
            if self._stat.get("estop_by") != "usb":
                if self._flag("xbox"):
                    return {"ok": False, "error": "The Guide button set this E-stop. Center the sticks and press Guide."}
                if int(self._stat.get("fw") or 0) < 6:
                    return {"ok": False, "error": "The Guide button set this E-stop, so press Guide to clear it. "
                                                  "To clear it without an Xbox the Mega needs its firmware updated."}
            self._motion = None
            self._clear_until = now + 0.3
        if self._wait(lambda: not self._flag("estop"), 1.0):
            with self._lock:
                self._note = "E-stop cleared"
            return {"ok": True, "message": "E-stop cleared. The agent does not have control yet."}
        return {"ok": False, "error": "The Mega kept the E-stop. Check that all sticks are centered."}

    def arm(self, by="Take control was pressed on the page"):
        """Ask for autonomy. The Mega refuses while the Xbox is in use."""
        with self._lock:
            now = time.monotonic()
            p = self._problem(now)
            if p:
                return {"ok": False, "error": p}
            if self._enable or self._flag("autonomy"):
                return {"ok": False, "error": "The agent already has control."}
            self._motion = None
            self._release_until = 0.0
            self._enable = True
            self._confirmed = False
            token = self._token = uuid.uuid4().hex
        if self._wait(lambda: self._confirmed and self._token == token, 1.0):
            with self._lock:
                self._note = by
                asleep = self._flag("asleep")
            if asleep:
                self.wake_wheels()
            return {"ok": True, "message": "I have control."}
        with self._lock:
            if self._token == token:
                self._release("Could not take control")
            if self._flag("xbox"):
                what, old = xbox_in_use(self._stat), int(self._stat.get("fw") or 0) < STILL_FIRMWARE
                if what and old:
                    return {"ok": False, "error": "Refused: the Mega takes the Xbox controller as in use, because %s. If nobody touches it, "
                                                  "the Mega needs firmware %d, which goes by movement." % (what, STILL_FIRMWARE)}
                return {"ok": False, "error": "Refused: %s. Leave it alone for 2 seconds, then try again." % (
                    "someone is using the Xbox controller, " + what if what else "someone is using the Xbox controller, or it has just connected")}
        return {"ok": False, "error": "The Mega did not grant control. Check that all sticks are centered."}

    def clear_by_voice(self):
        with self._lock:
            if self._flag("estop") and self._flag("xbox"):
                return {"ok": False, "error": "An Xbox is connected, so I can't clear the E-stop by voice. "
                                              "Press Guide on it, or Clear E-stop."}
        return self.clear_estop()

    def estopped(self):
        with self._lock:
            return self._flag("estop") and self._link_problem(time.monotonic()) is None

    def arm_by_voice(self):
        """Take control for a spoken command when no Xbox is connected. Returns why that failed, or None.
        The Mega refuses while the joystick is in use."""
        with self._lock:
            now = time.monotonic()
            if self._flag("autonomy") or self._problem(now) or self._flag("xbox"):
                return None             # nothing to do, or run_plan() says why not
        res = self.arm("Took control for a spoken command")
        with self._lock:
            return None if res["ok"] or self._flag("autonomy") else res["error"]

    def disarm(self):
        """Give up control, whether Share or the web UI granted it."""
        with self._lock:
            self._release_until = time.monotonic() + 0.3
            self._release("Released")
        self._wake.set()
        return {"ok": True, "message": "Released."}

    def move(self, forward=0.0, turn=0.0, seconds=0.5, by="the page or Robolink"):
        """For a person at the web controls; the agent uses run_plan().

        forward and turn are -1..1 of max_speed. Positive is forward and right. by: where it comes from, for the log.
        """
        try:
            forward, turn, seconds = float(forward), float(turn), float(seconds)
        except (TypeError, ValueError):
            return {"ok": False, "error": "forward, turn and seconds must be numbers"}
        if not (abs(forward) <= 1 and abs(turn) <= 1 and 0 < seconds):   # also rejects NaN
            return {"ok": False, "error": "forward and turn must be -1..1, seconds above 0"}
        seconds = min(seconds, MAX_MOVE_S)
        with self._lock:
            now = time.monotonic()
            p = self._drive_blocked(now)
            if p is None and self._flag("asleep"):
                self.wake_wheels()
                p = ASLEEP
            if p:
                return {"ok": False, "error": p}
            self._interrupt()
            self._moved_by = by
            self._person_drove_at = time.monotonic()
            self._motion = (int(round(forward * self.max_speed)), int(round(turn * self.max_speed)), now + seconds)
        motion_priority.drive_event("a person is driving him")
        self._wake.set()
        return {"ok": True, "seconds": seconds}

    def run_plan(self, steps):
        """Run steps from robot_language one after another, replacing whatever is running."""
        with self._lock:
            asleep = self._drives(steps) and self._flag("asleep") and not self._drive_blocked(time.monotonic()) and not self._paused
        if asleep:
            res = self.wake_wheels(wait=True)
            if not res["ok"]:
                return res
        with self._lock:
            now = time.monotonic()
            p = self._drive_blocked(now) if self._drives(steps) else self._blocked(now)
            if p is None and self._paused:
                p = TAKEN_OVER
            if p is None and self._plan_step is None and self._trip is None and (self._motion is not None or self._arms):
                p = "You're driving right now, so I didn't move."
            if p:
                return {"ok": False, "error": p}
            if self._trip:
                self._motion = None
            self._drop_plan()
            self._plan = [dict(s) for s in steps]
        motion_priority.note_motion()
        self._wake.set()
        return {"ok": True}

    def begin_way(self, says):
        """The agent drives itself to a place, steering all the time. {"ok", "token"}: for steer() and end_way()."""
        with self._lock:
            asleep = self._flag("asleep") and not self._drive_blocked(time.monotonic()) and not self._paused
        if asleep:
            res = self.wake_wheels(wait=True)
            if not res["ok"]:
                return res
        with self._lock:
            p = self._drive_blocked(time.monotonic())
            if p is None and self._paused:
                p = TAKEN_OVER
            if p is None and not self.agent_moving() and (self._motion is not None or self._arms):
                p = "You're driving right now, so I didn't move."
            if p:
                return {"ok": False, "error": p}
            self._drop_plan()
            self._motion, self._trip, self._trip_says = None, uuid.uuid4().hex, says
            token = self._trip
        motion_priority.note_motion()
        return {"ok": True, "token": token}

    def steer(self, token, forward, turn, dial=None, life=STEER_S):
        """Go on like this for so many seconds at most, if nothing else is said. dial: with this speed setting, whatever the usual one is. False when the drive has been ended: by a stop, a person, or a problem."""
        with self._lock:
            why = self._drive_blocked(time.monotonic()) if token is not None and self._trip == token else None
            if why:
                self._trip_end = token, why
            if token is None or self._trip != token or why:
                return False
            forward, turn = [min(1.0, max(-1.0, float(v))) for v in (forward, turn)]
            self._trip_dial = dial
            self._motion = (int(round(forward * self.max_speed)), int(round(turn * self.max_speed)), time.monotonic() + life) if forward or turn else None
        self._wake.set()
        return True

    def end_way(self, token):
        with self._lock:
            if self._trip == token:
                self._trip = self._motion = self._trip_dial = None
        self._wake.set()

    def why_ended(self, token):
        """What ended this drive, even if it lasted only for a moment. "" if somebody stopped him."""
        with self._lock:
            return (self._trip_end[1] if token is not None and self._trip_end[0] == token else "") or self._blocked(time.monotonic()) or (TAKEN_OVER if self._paused else "")

    def why_blocked(self):
        with self._lock:
            return self._blocked(time.monotonic()) or (TAKEN_OVER if self._paused else None)

    def arms(self, left=None, right=None, seconds=0.5):
        """Run the arm motors at -1..1 of full power, or "up" and "down" with the power that is set for that. None leaves that arm as it is.

        Signs follow the Xbox right stick: left arm positive is stick right,
        right arm positive is stick up.
        """
        words = {"up": robot_language.arm_power(True), "down": -robot_language.arm_power(False)}
        left, right = words[left] * robot_language.LEFT_ARM_UP if left in ("up", "down") else left, words[right] if right in ("up", "down") else right
        try:
            want = dict((k, float(v)) for k, v in (("left", left), ("right", right)) if v is not None)
            seconds = float(seconds)
        except (TypeError, ValueError):
            return {"ok": False, "error": "left, right and seconds must be numbers"}
        if not want or not all(abs(v) <= 1 for v in want.values()) or not 0 < seconds:
            return {"ok": False, "error": "left and right must be -1..1, seconds above 0"}
        seconds = min(seconds, MAX_MOVE_S)
        with self._lock:
            now = time.monotonic()
            p = self._blocked(now)
            if p:
                return {"ok": False, "error": p}
            self._interrupt()
            self._set_arms(want.get("left"), want.get("right"), now + seconds)
        self._wake.set()
        return {"ok": True, "seconds": seconds}

    def set_arm_power(self, percent, down=None):
        """Arm power up, and down, for chat commands that do not name one and for the buttons. None leaves it.
        Down holds for the Xbox stick too, by the Mega's firmware 14."""
        try:
            new = [(at, robot_base.clamp_int(v, 10, 100)) for at, v in ((robot_language.ARM_POWER, percent), (robot_language.ARM_DOWN, down)) if v is not None]
        except (TypeError, ValueError, OverflowError):
            return {"ok": False, "error": "percent must be a number"}
        if not new:
            return {"ok": False, "error": "percent must be a number"}
        for at, v in new:
            at[0] = v / 100.0
        now = {"arm_power": int(round(robot_language.ARM_POWER[0] * 100)), "arm_down": int(round(robot_language.ARM_DOWN[0] * 100))}
        try:
            with open(ARMS_PATH + ".tmp", "w") as f:
                json.dump(now, f)
            os.replace(ARMS_PATH + ".tmp", ARMS_PATH)
        except (OSError, IOError) as e:
            print("[robot] arm power not saved: %s" % e)
        return dict(now, ok=True)

    def set_dial(self, dial):
        """Wheelbase speed dial, 0 to 14, as LB and RB set it on the Xbox."""
        try:
            dial = int(dial)
        except (TypeError, ValueError, OverflowError):
            return {"ok": False, "error": "dial must be a number"}
        with self._lock:
            self.dial = robot_base.clamp_int(dial, 0, robot_base.MAX_DIAL)
            return {"ok": True, "dial": self.dial}

    def driven_by_page(self):
        """Whether a person moves the wheels or arms from the page now. The joystick and the Xbox need no TX1: the Mega does that."""
        now = self.human_control()
        return bool(now) and now["by"] == "web" and self._pushed(now)

    @staticmethod
    def _pushed(now):
        return max(abs(now["x"]), abs(now["y"])) > 10 or max(abs(now["left"]), abs(now["right"])) > 0.16

    def person_at_the_controls(self):
        """A person drives him, or drove him in the last few seconds, or the page's driving controls are open."""
        if self.driven_by_person():
            self._person_drove_at = time.monotonic()
            return True
        at = self._person_drove_at
        if at is not None and time.monotonic() - at < 20.0:
            return True
        return stick_line_open()

    def driven_by_person(self):
        """Whether a person drives him now, from the page, the joystick or the Xbox. Training stands back for all of them."""
        return bool(self.driven_by_page() or self.others_moving())

    def others_moving(self):
        """"joy" or "xbox" if that moves the wheels or arms now, else None."""
        now = self.human_control()
        return now["by"] if now and now["by"] in WHO and self._pushed(now) else None

    def stop_all(self, by_controls=False):
        """"Twisty stop" or the Stop button: whatever moves him must end. Only an E-stop ends what the
        joystick or the Xbox commands, for example when one of them is stuck."""
        res = self.halt(by_controls)
        by = self.others_moving()
        if by:
            res = self.estop()
            if res["ok"]:
                res["message"] = "Stopped. The %s was moving me, so the E-stop is on. Let go of it, then say \"all clear\" or press Clear E-stop." % WHO[by]
        return res

    def halt(self, by_controls=False):
        """Stop the wheels and both arms. by_controls: a web button, which interrupts the agent."""
        with self._lock:
            if by_controls:
                self._interrupt()
            self._motion = None
            self._arms.clear()
            self._drop_plan()
            p = self._link_problem(time.monotonic())
        self._wake.set()
        return {"ok": False, "error": p} if p else {"ok": True, "message": "Stopped."}


WHO = {"joy": "joystick", "xbox": "Xbox controller"}


def run_command(service, cmd, spoken=False):
    """Carry out a command from robot_language.parse(). Returns the chat reply."""
    if cmd["cmd"] == "refuse":
        return cmd["why"]
    if cmd["cmd"] == "estop":
        res = service.estop()
    elif cmd["cmd"] == "clear":
        res = service.clear_by_voice() if spoken else service.clear_estop()
    elif cmd["cmd"] == "halt":
        res = service.stop_all()
    elif cmd["cmd"] == "resume":
        res = service.resume()
    elif cmd["cmd"] == "take":
        if service.estopped():      # only these words clear it, not a motion command
            res = service.clear_by_voice() if spoken else service.clear_estop()
            if not res["ok"]:
                return res["error"]
        res = service.resume() if service.paused() else service.arm("The agent was told to take control")
    elif cmd["cmd"] == "release":
        res = service.disarm()
    elif cmd["cmd"] == "creepset":
        import creep
        why = creep.set_by_hand(cmd["kind"], cmd["which"], cmd["percent"])
        return why or "%s is now %d%% stick%s." % ("Ultra creep" if cmd["which"] == "ultra" else "Creep", cmd["percent"], {None: "", "turn": " for turns"}.get(cmd["kind"], " " + (cmd["kind"] or "")))
    elif cmd["cmd"] == "armpower":
        got = service.set_arm_power(None if cmd["up"] is False else cmd["percent"], None if cmd["up"] else cmd["percent"])
        return "My arms now go up with %d%% and down with %d%% power." % (got["arm_power"], got["arm_down"])
    elif cmd["cmd"] == "speed":
        if "to" in cmd:
            dial = round(cmd["to"] * robot_base.MAX_DIAL)
        else:
            dial = cmd["dial"] if "dial" in cmd else service.dial + cmd["by"]
        return "Speed is now %d out of %d." % (service.set_dial(dial)["dial"], robot_base.MAX_DIAL)
    else:
        res = service.run_plan(cmd["steps"])
        if res["ok"]:
            return "%s." % robot_language.describe(cmd["steps"])
    return res.get("message") or res.get("error")


SERVICE = None


def start():
    """Start the shared service unless ROBOT_BASE=0."""
    global SERVICE
    if os.environ.get("ROBOT_BASE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    if SERVICE is None:
        SERVICE = RobotService().start()
        motion_priority.start(SERVICE.agent_moving, SERVICE.driven_by_person)
        try:
            import trt_detector
            trt_detector.DRIVING[0] = SERVICE.person_at_the_controls
        except Exception:
            pass
    return SERVICE


def stop(reset_base=False):
    drive_recorder.stop()
    motion_priority.stop()
    if SERVICE is not None:
        SERVICE.stop(reset_base=reset_base)


_STICK_LINE_AT = [None]


def note_stick_line():
    """The page's driving controls are open: it says so every 5 s."""
    _STICK_LINE_AT[0] = time.monotonic()
    motion_priority.drive_event("the driving controls are open")


def stick_line_open():
    at = _STICK_LINE_AT[0]
    return at is not None and time.monotonic() - at < 12.0
