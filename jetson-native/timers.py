#!/usr/bin/env python3
"""Routines: commands that Twisty gives himself at set times.

A routine runs "every N seconds", "daily at HH:MM" or "once at a time". It can be limited to certain states:
only while he is awake, only while he is idle (nobody has used him for a while), only while nobody drives him,
and only between two times of day. Routines are kept in routines.json in the data folder (~/ssd-weights), with
their last run, next run and last result, so they survive a restart.

One thread with the lowest CPU priority runs them. It sleeps until the next routine is due. A routine that is
late runs once, and the runs it missed are skipped, so nothing piles up. How late routines ran is written to
performance.log ("routines").

Commands go through the same paths as the page and chat use (see ACTIONS). By default only safe commands can be
scheduled: keeping the wheelbase awake, saying something, taking a photo, checking the map, starting training.
Anything that moves him is refused unless the setting "allow motion" is on, and even then it goes through the
robot command path with all its safety checks. A stop or an E-stop always wins: a motion routine does nothing
while the E-stop is latched or he was told to stop.

The built-in routine "Keep the wheelbase awake" is on by default. See keep_awake().

Python 3.6 compatible. Test: test_timers.py
"""
import datetime
import json
import os
import re
import threading
import time
import uuid

ROOT = os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights")
PATH = os.path.join(ROOT, "routines.json")
KEEP_ID = "keep-awake"
KEEP_EVERY_S = 20.0         # well under the 60 s after which the wheelbase counts as asleep (SLEEP_IDLE_MS in Twisty.ino)
MIN_EVERY_S = 5.0
MAX_EVERY_S = 7 * 86400.0
TICK_S = 30.0               # the thread looks at least this often, to pick up changes of the clock
MAX_ROUTINES = 50
LONG_AGO = 1767225600       # 2026: a clock before that was never set

_LOCK = threading.RLock()
_WAKE = threading.Event()
_QUIT = threading.Event()
_THREAD = [None]
_STATE = [None]             # {"routines": [...], "allow_motion": bool}
_HOOKS = {}                 # what the routines may use, set by start()
_LATE = {"runs": 0, "late": 0, "worst_s": 0.0, "last_s": 0.0}
_mono = time.monotonic
_now = time.time

# What can be scheduled. motion: moves him or his arms.
ACTIONS = {
    "keep_awake": {"label": "Keep the wheelbase awake", "motion": False},
    "say": {"label": "Say something", "motion": False, "text": True},
    "photo": {"label": "Take a photo", "motion": False},
    "check_map": {"label": "Check the map", "motion": False},
    "start_training": {"label": "Start training", "motion": False},
    "command": {"label": "A command, as said to him", "motion": None, "text": True},
}
# Commands from robot_language.parse() that move him or change how he moves.
MOTION_CMDS = ("plan", "until", "around", "creep", "creepset", "speed", "resume", "take", "armpower")
STOP_CMDS = ("estop", "halt")


def _log(text):
    print("[routines] %s" % text)


# ------------------------------------------------------------------ time

def _parse_hm(text):
    m = re.match(r"^\s*(\d{1,2}):(\d{2})\s*$", str(text or ""))
    if not m or int(m.group(1)) > 23 or int(m.group(2)) > 59:
        return None
    return int(m.group(1)), int(m.group(2))


def _parse_when(value):
    """A time for "once": seconds since 1970, or "YYYY-MM-DD HH:MM" or "YYYY-MM-DDTHH:MM" in his local time."""
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    text = str(value or "").strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
        try:
            return time.mktime(datetime.datetime.strptime(text, fmt).timetuple())
        except ValueError:
            pass
    return None


def _next_daily(hm, after):
    h, m = hm
    d = datetime.datetime.fromtimestamp(after)
    at = d.replace(hour=h, minute=m, second=0, microsecond=0)
    if at.timestamp() <= after:
        at = (at + datetime.timedelta(days=1)).replace(hour=h, minute=m)
    return at.timestamp()


def _first_next(r, now):
    if r["kind"] == "every":
        return now + r["every_s"]
    if r["kind"] == "daily":
        return _next_daily(_parse_hm(r["at"]), now)
    return r["when"]


def _after_run(r, due, now):
    """The next time after a run that was due at 'due'. Missed runs are skipped: the next one is after now."""
    if r["kind"] == "every":
        step = max(MIN_EVERY_S, float(r["every_s"]))
        missed = int(max(0.0, now - due) // step) + 1
        return due + missed * step
    if r["kind"] == "daily":
        return _next_daily(_parse_hm(r["at"]), max(now, due))
    return None


# ------------------------------------------------------------------ keeping them

def _keep_job():
    return {"id": KEEP_ID, "name": "Keep the wheelbase awake", "builtin": True, "enabled": True, "kind": "every",
            "every_s": KEEP_EVERY_S, "action": "keep_awake", "text": "", "conditions": {"awake": True},
            "last_run": None, "next_run": None, "last_result": "", "last_ok": None, "runs": 0}


def _load():
    state = {"routines": [], "allow_motion": False}
    try:
        with open(PATH) as f:
            got = json.load(f)
        if isinstance(got, dict):
            state["allow_motion"] = got.get("allow_motion") is True
            state["routines"] = [r for r in got.get("routines") or [] if isinstance(r, dict) and r.get("id")]
    except (OSError, IOError, ValueError):
        pass
    keep = [r for r in state["routines"] if r.get("id") == KEEP_ID]
    rest = [r for r in state["routines"] if r.get("id") != KEEP_ID]
    k = _keep_job()
    if keep:
        k["enabled"] = keep[0].get("enabled") is not False
        for key in ("last_run", "next_run", "last_result", "last_ok", "runs"):
            if key in keep[0]:
                k[key] = keep[0][key]
    state["routines"] = [k] + rest
    now = _now()
    for r in state["routines"]:
        # After a restart, a routine that was due while he was off runs once soon, not for every missed time.
        if r.get("next_run") is None:
            r["next_run"] = _first_next(r, now) if r["kind"] != "once" else r.get("when")
    return state


def _save(state):
    try:
        if not os.path.isdir(ROOT):
            os.makedirs(ROOT)
        tmp = PATH + ".tmp"
        with open(tmp, "w") as f:
            json.dump(state, f, indent=1)
        os.replace(tmp, PATH)
    except (OSError, IOError) as e:
        _log("could not save %s: %s" % (PATH, e))


def _state():
    if _STATE[0] is None:
        _STATE[0] = _load()
    return _STATE[0]


def _find(state, rid):
    for r in state["routines"]:
        if r["id"] == rid:
            return r
    return None


# ------------------------------------------------------------------ commands

def _motion_of(action, text):
    """Whether this command moves him. None: not a command that can be scheduled."""
    if action != "command":
        a = ACTIONS.get(action)
        return None if a is None else a["motion"]
    import robot_language
    cmd = robot_language.parse(text or "")
    if not cmd or cmd.get("cmd") in (None, "ask", "refuse"):
        return False            # not a robot command: it is refused later for another reason
    return cmd["cmd"] in MOTION_CMDS


def check_command(action, text, allow_motion):
    """None if this command may be scheduled, else why not."""
    if action not in ACTIONS:
        return "Unknown command."
    if ACTIONS[action].get("text") and not str(text or "").strip():
        return "Say what he should say." if action == "say" else "Say which command."
    if action == "command":
        import robot_language
        cmd = robot_language.parse(str(text))
        if cmd and cmd.get("cmd") in STOP_CMDS:
            return None
        if not cmd or cmd.get("cmd") in ("ask", "refuse"):
            return "He does not know the command \"%s\"." % str(text)[:60]
    if _motion_of(action, text) and not allow_motion:
        return "That moves him. Routines may not move him unless \"Allow routines to move him\" is on."
    return None


def _svc():
    import robot_service
    return robot_service.SERVICE


def _driving():
    svc = _svc()
    if svc is None:
        return False
    try:
        return bool(svc.agent_moving() or svc.driven_by_person() or svc.others_moving())
    except Exception:
        return False


def _asleep():
    import rest
    return rest.asleep()


def keep_awake():
    """The built-in routine. Returns (ok, result, state) where state names what it found, for logging changes only.

    The wheelbase goes idle when it has had no drive command (a stick not at rest) for about 60 s. The Mega already
    changes the speed setting every 30 s while the stick is at rest, which cannot move the wheels, but the logs show
    the wheelbase still going idle after about 60 s. The only thing known to count as use is a stick that is not at
    rest, and that is a drive command. So this routine sends nothing to the wheels: it watches, and says when the
    wheelbase is asleep, so the next drive will have to wake it first."""
    if _asleep():
        return True, "Paused while he sleeps.", "paused"
    svc = _svc()
    if svc is None:
        return False, "The robot base is turned off.", "nobase"
    st = svc.status()
    stat = st.get("stat") or {}
    if not st.get("fresh") or not stat:
        return False, "No word from the Mega (%s)." % (st.get("link") or "not connected"), "nolink"
    if stat.get("asleep"):
        return False, "The wheelbase is asleep. The next drive wakes it, which takes a few seconds.", "asleep"
    if not stat.get("connected"):
        return False, "The Mega is not connected to the wheelbase.", "disconnected"
    if stat.get("estop"):
        return True, "E-stop on; nothing sent.", "estop"
    return True, "The wheelbase is awake.", "awake"


def _do_say(text):
    tell = _HOOKS.get("say")
    if tell is None:
        return False, "He cannot say anything right now."
    ok = tell(text)
    return bool(ok), "Said: %s" % text if ok else "It did not get through."


def _do_photo():
    grab = _HOOKS.get("photo")
    jpg = grab() if grab else None
    if not jpg:
        return False, "No picture from the camera." + (" He is asleep." if _asleep() else "")
    folder = os.path.join(ROOT, "routine-photos")
    try:
        if not os.path.isdir(folder):
            os.makedirs(folder)
        name = time.strftime("%Y%m%d-%H%M%S") + ".jpg"
        with open(os.path.join(folder, name), "wb") as f:
            f.write(jpg)
    except (OSError, IOError) as e:
        return False, "Could not save the photo: %s" % e
    return True, "Photo saved as routine-photos/%s." % name


def _do_check_map():
    import awareness
    m = awareness.MAP
    if m is None:
        return False, "His map is not running."
    words = m.summary()
    return True, ("His map: %s." % words) if words else "His map has nothing noted yet."


def _do_start_training():
    import lora_trainer
    if _driving():
        return True, "Not now: he is being driven."
    was = lora_trainer.paused()
    lora_trainer.resume_training()
    return True, "Training may go on." if was else "Training was not paused."


def _do_command(text, allow_motion):
    import robot_language
    import robot_service
    cmd = robot_language.parse(text)
    if cmd and cmd.get("cmd") in STOP_CMDS:
        hook = _HOOKS.get("stop")
        if hook:
            return True, hook(text) or "Stopped."
        svc = _svc()
        if svc is None:
            return False, "The robot base is turned off."
        res = svc.estop() if cmd["cmd"] == "estop" else svc.stop_all()
        return bool(res.get("ok")), res.get("message") or res.get("error") or "Stopped."
    why = check_command("command", text, allow_motion)
    if why:
        return False, why
    svc = _svc()
    if svc is None:
        return False, "The robot base is turned off."
    if cmd["cmd"] in MOTION_CMDS:
        # Stop and E-stop win: nothing moves while the E-stop is latched or he was told to stop and stay.
        if svc.estopped():
            return False, "The E-stop is on, so the routine did not move him."
        if svc.paused():
            return False, "He was told to stop, so the routine did not move him."
        if _asleep():
            return False, "He is asleep, so the routine did not move him."
        import motion_priority
        motion_priority.note_motion()
    reply = robot_service.run_command(svc, cmd)
    return True, reply or "Done."


def _run_action(r, allow_motion):
    action, text = r.get("action"), r.get("text") or ""
    if action == "keep_awake":
        return keep_awake()
    why = check_command(action, text, allow_motion)
    if why:
        return False, why, None
    if action == "say":
        return _do_say(text) + (None,)
    if action == "photo":
        return _do_photo() + (None,)
    if action == "check_map":
        return _do_check_map() + (None,)
    if action == "start_training":
        return _do_start_training() + (None,)
    return _do_command(text, allow_motion) + (None,)


# ------------------------------------------------------------------ conditions

def _in_window(window, now):
    a, b = _parse_hm(window[0]), _parse_hm(window[1])
    if a is None or b is None:
        return True
    t = datetime.datetime.fromtimestamp(now)
    cur = (t.hour, t.minute)
    if a <= b:
        return a <= cur < b
    return cur >= a or cur < b          # over midnight


def _condition_why(r, now):
    """Why this routine does not run now, or None."""
    c = r.get("conditions") or {}
    if c.get("awake") and _asleep():
        return "Skipped: he is asleep."
    if c.get("not_driving") and _driving():
        return "Skipped: he is being driven."
    if c.get("idle"):
        import motion_priority
        if _driving() or motion_priority.in_use():
            return "Skipped: he is in use."
    if c.get("between") and not _in_window(c["between"], now):
        return "Skipped: outside %s to %s." % tuple(c["between"])
    return None


# ------------------------------------------------------------------ running

def tick(now=None):
    """Run every routine that is due. Returns how many ran."""
    now = _now() if now is None else now
    ran = 0
    with _LOCK:
        state = _state()
        due = [r for r in state["routines"] if r.get("enabled") and r.get("next_run") is not None and r["next_run"] <= now]
    for r in due:
        with _LOCK:
            state = _state()
            r = _find(state, r["id"])
            if r is None or not r.get("enabled") or r.get("next_run") is None or r["next_run"] > now:
                continue
            at = r["next_run"]
            late = max(0.0, now - at)
            allow = state["allow_motion"]
        why = _condition_why(r, now)
        state_name = None
        if why:
            ok, result = True, why
            if r.get("action") == "keep_awake":
                state_name = "paused"
        else:
            try:
                ok, result, state_name = _run_action(r, allow)
            except Exception as e:
                ok, result = False, "Failed: %s" % str(e)[:120]
        ran += 1
        with _LOCK:
            state = _state()
            r = _find(state, r["id"])
            if r is None:
                continue
            before = r.get("last_state")
            r["last_run"] = now
            r["runs"] = int(r.get("runs") or 0) + 1
            r["last_ok"] = bool(ok)
            r["last_result"] = result
            if state_name is not None:
                r["last_state"] = state_name
            if r["kind"] == "once":
                r["next_run"] = None
                r["enabled"] = False
                r["done"] = True
            else:
                r["next_run"] = _after_run(r, at, now)
            _LATE["runs"] += 1
            _LATE["last_s"] = round(late, 2)
            if late > 1.0:
                _LATE["late"] += 1
            _LATE["worst_s"] = max(_LATE["worst_s"], round(late, 2))
            _save(state)
        if r.get("builtin"):
            if state_name != before:
                _log("%s: %s" % (r["name"], result))
        elif not ok:
            _log("%s: %s" % (r["name"], result))
    return ran


def _sleep_s():
    with _LOCK:
        state = _state()
        now = _now()
        waits = [r["next_run"] - now for r in state["routines"] if r.get("enabled") and r.get("next_run") is not None]
    if not waits:
        return TICK_S
    return max(0.2, min(TICK_S, min(waits)))


def _lower_priority():
    try:
        import ctypes
        tid = ctypes.CDLL(None, use_errno=True).syscall(178)      # gettid, arm64 and x86_64
        os.setpriority(os.PRIO_PROCESS, tid, 19)
    except Exception:
        pass


def _loop():
    _lower_priority()
    while not _QUIT.is_set():
        try:
            if _now() >= LONG_AGO:
                tick()
        except Exception as e:
            _log("trouble: %s" % e)
        _WAKE.wait(_sleep_s())
        _WAKE.clear()


def performance_more():
    """For performance.log: how late routines ran since the last line."""
    with _LOCK:
        out = dict(_LATE)
        _LATE.update(runs=0, late=0, worst_s=0.0)
    with _LOCK:
        state = _state()
        out["on"] = sum(1 for r in state["routines"] if r.get("enabled"))
        keep = _find(state, KEEP_ID)
        if keep is not None:
            out["wheelbase"] = keep.get("last_state")
    return {"routines": out}


def start(say=None, photo=None, stop=None):
    with _LOCK:
        _HOOKS.update(say=say, photo=photo, stop=stop)
        _state()
    if _THREAD[0] is None:
        _QUIT.clear()
        t = threading.Thread(target=_loop, name="routines")
        t.daemon = True
        _THREAD[0] = t
        t.start()


def stop():
    _QUIT.set()
    _WAKE.set()
    t, _THREAD[0] = _THREAD[0], None
    if t is not None:
        t.join(1.0)


# ------------------------------------------------------------------ the page

def _words_when(r):
    if r["kind"] == "every":
        s = float(r["every_s"])
        if s % 3600 == 0:
            return "every %g h" % (s / 3600)
        if s % 60 == 0:
            return "every %g min" % (s / 60)
        return "every %g s" % s
    if r["kind"] == "daily":
        return "daily at %s" % r["at"]
    return "once at %s" % time.strftime("%Y-%m-%d %H:%M", time.localtime(r["when"]))


def _words_conditions(r):
    c = r.get("conditions") or {}
    out = []
    if c.get("awake"):
        out.append("only while awake")
    if c.get("idle"):
        out.append("only while idle")
    if c.get("not_driving"):
        out.append("only while not driving")
    if c.get("between"):
        out.append("only %s to %s" % tuple(c["between"]))
    return out


def listing():
    with _LOCK:
        state = _state()
        out = []
        for r in state["routines"]:
            a = ACTIONS.get(r.get("action")) or {}
            out.append(dict(r, when_words=_words_when(r), condition_words=_words_conditions(r),
                            action_label=a.get("label", r.get("action")),
                            motion=bool(_motion_of(r.get("action"), r.get("text")))))
        return {"ok": True, "routines": out, "allow_motion": state["allow_motion"],
                "actions": [dict(id=k, label=v["label"], text=bool(v.get("text"))) for k, v in ACTIONS.items() if k != "keep_awake"],
                "running": _THREAD[0] is not None}


def _clean_conditions(c):
    c = c if isinstance(c, dict) else {}
    out = {}
    for k in ("awake", "idle", "not_driving"):
        if c.get(k):
            out[k] = True
    b = c.get("between")
    if b:
        if not (isinstance(b, (list, tuple)) and len(b) == 2 and _parse_hm(b[0]) and _parse_hm(b[1])):
            raise ValueError("Between: give two times like 08:00 and 22:00.")
        out["between"] = [str(b[0]).strip(), str(b[1]).strip()]
    return out


def _apply(r, data):
    if "name" in data:
        name = " ".join(str(data.get("name") or "").split())[:60]
        if not name:
            raise ValueError("Give the routine a name.")
        r["name"] = name
    if "kind" in data:
        kind = data.get("kind")
        if kind not in ("every", "daily", "once"):
            raise ValueError("Choose every so often, daily at a time, or once.")
        r["kind"] = kind
    if r["kind"] == "every":
        if "every_s" in data or "every_s" not in r:
            try:
                s = float(data.get("every_s", r.get("every_s", 60)))
            except (TypeError, ValueError):
                raise ValueError("Every: give a number of seconds.")
            if not MIN_EVERY_S <= s <= MAX_EVERY_S:
                raise ValueError("Every: from %d seconds to 7 days." % MIN_EVERY_S)
            r["every_s"] = s
    elif r["kind"] == "daily":
        if "at" in data or "at" not in r:
            if _parse_hm(data.get("at")) is None:
                raise ValueError("Daily: give a time like 08:30.")
            r["at"] = "%02d:%02d" % _parse_hm(data.get("at"))
    else:
        if "when" in data or "when" not in r:
            w = _parse_when(data.get("when"))
            if w is None:
                raise ValueError("Once: give a date and time like 2027-01-02 08:30.")
            r["when"] = w
    if "action" in data:
        r["action"] = data.get("action")
    if "text" in data:
        r["text"] = " ".join(str(data.get("text") or "").split())[:200]
    if "conditions" in data:
        r["conditions"] = _clean_conditions(data.get("conditions"))


def change(data):
    """From the page: add, edit, delete, enable, disable, run (now), allow_motion."""
    do = data.get("do")
    now = _now()
    with _LOCK:
        state = _state()
        try:
            if do == "allow_motion":
                state["allow_motion"] = data.get("on") is True
            elif do == "add":
                if len(state["routines"]) >= MAX_ROUTINES:
                    raise ValueError("There are already %d routines." % MAX_ROUTINES)
                r = {"id": uuid.uuid4().hex[:8], "name": "", "builtin": False, "enabled": data.get("enabled") is not False,
                     "kind": "every", "action": "say", "text": "", "conditions": {}, "last_run": None, "next_run": None,
                     "last_result": "", "last_ok": None, "runs": 0}
                _apply(r, data)
                why = check_command(r.get("action"), r.get("text"), state["allow_motion"])
                if why:
                    raise ValueError(why)
                if r["kind"] == "once" and r["when"] <= now:
                    raise ValueError("That time has passed.")
                r["next_run"] = _first_next(r, now)
                state["routines"].append(r)
            else:
                r = _find(state, str(data.get("id") or ""))
                if r is None:
                    raise ValueError("There is no such routine.")
                if do == "edit":
                    if r.get("builtin"):
                        if "every_s" in data:
                            _apply(r, {"kind": "every", "every_s": data["every_s"]})
                            r["next_run"] = now + r["every_s"]
                    else:
                        _apply(r, data)
                        why = check_command(r.get("action"), r.get("text"), state["allow_motion"])
                        if why:
                            raise ValueError(why)
                        r["next_run"] = _first_next(r, now)
                        r.pop("done", None)
                        if r["kind"] == "once":
                            r["enabled"] = True
                elif do == "delete":
                    if r.get("builtin"):
                        raise ValueError("The built-in routine can be turned off, but not deleted.")
                    state["routines"].remove(r)
                elif do in ("enable", "disable"):
                    r["enabled"] = do == "enable"
                    if r["enabled"]:
                        r["next_run"] = _first_next(r, now) if r["kind"] != "once" else r.get("when")
                        r.pop("done", None)
                elif do == "run":
                    pass
                else:
                    raise ValueError("Unknown action.")
        except ValueError as e:
            return {"ok": False, "error": str(e)}
        _save(state)
    if do == "run":
        with _LOCK:
            r = _find(_state(), str(data.get("id") or ""))
            allow = _state()["allow_motion"]
            name = r["name"]
        why = _condition_why(r, now)
        if why:
            ok, result = True, why
        else:
            try:
                ok, result, state_name = _run_action(r, allow)
            except Exception as e:
                ok, result, state_name = False, "Failed: %s" % str(e)[:120], None
            with _LOCK:
                if state_name is not None and _find(_state(), r["id"]) is not None:
                    _find(_state(), r["id"])["last_state"] = state_name
        with _LOCK:
            r = _find(_state(), str(data.get("id") or ""))
            if r is not None:
                r["last_run"], r["last_ok"], r["last_result"] = now, bool(ok), "Run now: %s" % result
                _save(_state())
        _log("%s run now: %s" % (name, result))
    _WAKE.set()
    return listing()
