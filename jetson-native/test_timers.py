#!/usr/bin/env python3
"""Routines: timing, no pile-up, persistence, the allowlist, the wheelbase keep-awake routine, and the API."""
import json
import os
import sys
import tempfile
import threading
import time
import urllib.request
import urllib.error

T = tempfile.mkdtemp(prefix="routines-")
os.environ.update(AGENT_WEIGHTS_ROOT=os.path.join(T, "weights"), AGENT_SPEECH="0", ROBOT_BASE="0")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import timers
import rest
import robot_language

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


CLOCK = [time.mktime((2027, 1, 2, 10, 0, 0, 0, 0, -1))]
timers._now = lambda: CLOCK[0]


def reset():
    timers._STATE[0] = {"routines": [timers._keep_job()], "allow_motion": False}
    timers._STATE[0]["routines"][0]["next_run"] = CLOCK[0] + 20
    timers._STATE[0]["routines"][0]["enabled"] = False


def job(rid):
    return [r for r in timers._STATE[0]["routines"] if r["id"] == rid][0]


said = []
timers._HOOKS["say"] = lambda text: said.append(text) or True

# ---- every N seconds, with a fake clock
reset()
res = timers.change({"do": "add", "name": "hello", "kind": "every", "every_s": 60, "action": "say", "text": "hello"})
check("a routine can be added", res["ok"], res)
rid = [r for r in res["routines"] if r["name"] == "hello"][0]["id"]
check("its next run is one interval away", job(rid)["next_run"] == CLOCK[0] + 60)
CLOCK[0] += 30
timers.tick()
check("not run before it is due", not said)
CLOCK[0] += 30
timers.tick()
check("runs when due", said == ["hello"], said)
check("next run one interval later", job(rid)["next_run"] == CLOCK[0] + 60)
check("last run and result are kept", job(rid)["last_run"] == CLOCK[0] and job(rid)["last_result"].startswith("Said"))

# ---- no pile-up
said[:] = []
CLOCK[0] += 60 * 10 + 5          # late by ten intervals
timers.tick()
check("a late routine runs once", said == ["hello"], said)
check("missed runs are skipped, next is in the future", CLOCK[0] < job(rid)["next_run"] <= CLOCK[0] + 60, job(rid)["next_run"] - CLOCK[0])
timers.tick()
check("and not again straight away", said == ["hello"])

# ---- daily and once
reset()
res = timers.change({"do": "add", "name": "morning", "kind": "daily", "at": "08:00", "action": "say", "text": "morning"})
d = [r for r in res["routines"] if r["name"] == "morning"][0]
lt = time.localtime(d["next_run"])
check("daily: next is 08:00 tomorrow", res["ok"] and (lt.tm_hour, lt.tm_min, lt.tm_mday) == (8, 0, 3), (res, lt))
res = timers.change({"do": "add", "name": "once", "kind": "once", "when": "2027-01-02 12:00", "action": "say", "text": "once"})
o = [r for r in res["routines"] if r["name"] == "once"][0]
check("once: at the given time", res["ok"] and o["next_run"] == time.mktime((2027, 1, 2, 12, 0, 0, 0, 0, -1)), res)
said[:] = []
CLOCK[0] = time.mktime((2027, 1, 5, 9, 0, 0, 0, 0, -1))      # three days later
timers.tick()
check("daily, three days late: runs once", said.count("morning") == 1, said)
m = [r for r in timers._STATE[0]["routines"] if r["name"] == "morning"][0]
check("daily: next is tomorrow 08:00", time.localtime(m["next_run"])[:5] == (2027, 1, 6, 8, 0), time.localtime(m["next_run"]))
o = [r for r in timers._STATE[0]["routines"] if r["name"] == "once"][0]
check("once: ran once and is off", said.count("once") == 1 and not o["enabled"] and o["next_run"] is None, o)
res = timers.change({"do": "add", "name": "past", "kind": "once", "when": "2027-01-01 12:00", "action": "say", "text": "x"})
check("once in the past is refused", not res["ok"])

# ---- conditions
reset()
res = timers.change({"do": "add", "name": "awake only", "kind": "every", "every_s": 10, "action": "say", "text": "awake",
                     "conditions": {"awake": True, "between": ["08:00", "22:00"]}})
a = [r for r in res["routines"] if r["name"] == "awake only"][0]
check("conditions are kept and worded", a["condition_words"] == ["only while awake", "only 08:00 to 22:00"], a)
said[:] = []
rest.sleep()
CLOCK[0] += 10
timers.tick()
rest.wake()
check("only while awake: skipped while he sleeps, but still scheduled", not said and job(a["id"])["last_result"].startswith("Skipped"), said)
CLOCK[0] = time.mktime((2027, 1, 5, 23, 0, 0, 0, 0, -1))
timers.tick()
check("only between hours: skipped outside", not said and "outside" in job(a["id"])["last_result"], job(a["id"])["last_result"])
CLOCK[0] = time.mktime((2027, 1, 6, 9, 0, 0, 0, 0, -1))
timers.tick()
check("and runs inside", said == ["awake"], said)

# ---- persistence
timers._save(timers._STATE[0])
timers._STATE[0] = None
names = sorted(r["name"] for r in timers.listing()["routines"])
check("routines survive a restart", names == ["Keep the wheelbase awake", "awake only"], names)
check("the file is in the data folder", os.path.exists(os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "routines.json")))
h = [r for r in timers.listing()["routines"] if r["name"] == "awake only"][0]
check("with last run, next run and last result", h["last_run"] and h["next_run"] and h["last_result"], h)

# ---- allowlist
for text in ("go forward", "turn left", "go to the door"):
    cmd = robot_language.parse(text)
print("   parsed:", [(t, (robot_language.parse(t) or {}).get("cmd")) for t in ("go forward", "turn left", "go forward")])
res = timers.change({"do": "add", "name": "move", "kind": "every", "every_s": 60, "action": "command", "text": "go forward"})
check("a motion command is refused by default", not res["ok"] and "moves him" in res.get("error", ""), res)
res = timers.change({"do": "add", "name": "nonsense", "kind": "every", "every_s": 60, "action": "command", "text": "blorp florp"})
check("an unknown command is refused", not res["ok"], res)
res = timers.change({"do": "add", "name": "photo", "kind": "every", "every_s": 60, "action": "photo"})
check("taking a photo is allowed", res["ok"], res)
res = timers.change({"do": "add", "name": "map", "kind": "daily", "at": "07:00", "action": "check_map"})
check("checking the map is allowed", res["ok"], res)
res = timers.change({"do": "add", "name": "train", "kind": "daily", "at": "03:00", "action": "start_training"})
check("starting training is allowed", res["ok"], res)
res = timers.change({"do": "add", "name": "bad", "kind": "every", "every_s": 1, "action": "say", "text": "x"})
check("too short an interval is refused", not res["ok"])
timers.change({"do": "allow_motion", "on": True})
res = timers.change({"do": "add", "name": "move", "kind": "every", "every_s": 60, "action": "command", "text": "go forward"})
check("with the setting on, a motion command can be scheduled", res["ok"], res)
timers.change({"do": "allow_motion", "on": False})
mv = [r for r in timers.listing()["routines"] if r["name"] == "move"]
if mv:
    said_before = mv[0]["id"]
    r = timers.change({"do": "run", "id": said_before})
    got = [x for x in r["routines"] if x["name"] == "move"][0]["last_result"]
    check("and refused again when the setting goes off", "moves him" in got, got)

# stop always allowed and goes to the robot
check("stop can be scheduled", timers.check_command("command", "stop", False) is None)

# motion with estop
class Svc(object):
    def __init__(self):
        self.estop_on, self.paused_on, self.ran = False, False, []
    def estopped(self):
        return self.estop_on
    def paused(self):
        return self.paused_on
import robot_service
svc = Svc()
robot_service.SERVICE = svc
robot_service.run_command = lambda s, cmd, spoken=False: s.ran.append(cmd) or "moved"
svc.estop_on = True
ok, why = timers._do_command("go forward", True)
check("motion routine does nothing while the E-stop is on", not ok and not svc.ran, why)
svc.estop_on, svc.paused_on = False, True
ok, why = timers._do_command("go forward", True)
check("motion routine does nothing after a stop", not ok and not svc.ran, why)
svc.paused_on = False
ok, why = timers._do_command("go forward", True)
check("otherwise it goes through the robot command path", ok and len(svc.ran) == 1, why)
robot_service.SERVICE = None

# ---- keep the wheelbase awake
class Base(object):
    def __init__(self, stat):
        self.stat = stat
        self.sent = []
    def status(self):
        return {"fresh": True, "link": "ok", "stat": self.stat}
    def __getattr__(self, name):
        self.sent.append(name)
        raise AttributeError(name)

timers._STATE[0] = None
if os.path.exists(timers.PATH):
    os.remove(timers.PATH)
timers._STATE[0] = None
k = timers.listing()["routines"][0]
check("built-in keep-awake is there and on", k["id"] == "keep-awake" and k["enabled"] and k["builtin"], k)
check("every 20 s, under the 60 s sleep", k["every_s"] == 20 and k["every_s"] < 60)
base = Base({"connected": 1, "asleep": 0, "estop": 0})
robot_service.SERVICE = base
ok, res, st = timers.keep_awake()
check("keep-awake: awake", ok and st == "awake", res)
base.stat = {"connected": 1, "asleep": 1}
ok, res, st = timers.keep_awake()
check("keep-awake: says when the wheelbase is asleep", not ok and st == "asleep" and "asleep" in res, res)
check("keep-awake sends nothing to the wheels", not base.sent, base.sent)
rest.sleep()
ok, res, st = timers.keep_awake()
rest.wake()
check("keep-awake pauses while he sleeps", ok and st == "paused", res)
robot_service.SERVICE = None
res = timers.change({"do": "delete", "id": "keep-awake"})
check("built-in cannot be deleted", not res["ok"])
res = timers.change({"do": "disable", "id": "keep-awake"})
check("built-in can be turned off", res["ok"] and not [r for r in res["routines"] if r["id"] == "keep-awake"][0]["enabled"])
res = timers.change({"do": "edit", "id": "keep-awake", "every_s": 15})
check("built-in interval can be changed", res["ok"] and [r for r in res["routines"] if r["id"] == "keep-awake"][0]["every_s"] == 15, res)
res = timers.change({"do": "run", "id": "keep-awake"})
check("run now works", res["ok"] and "Run now" in [r for r in res["routines"] if r["id"] == "keep-awake"][0]["last_result"])

# lateness for performance.log
timers._LATE.update(runs=0, late=0, worst_s=0.0)
timers.change({"do": "enable", "id": "keep-awake"})
CLOCK[0] += 25
timers.tick()
p = timers.performance_more()["routines"]
check("lateness goes to performance", p["runs"] >= 1 and p["worst_s"] >= 4.9, p)
check("and is reset after reading", timers.performance_more()["routines"]["runs"] == 0)

# delete
timers.change({"do": "add", "name": "gone", "kind": "every", "every_s": 60, "action": "photo"})
hid = [r for r in timers.listing()["routines"] if r["name"] == "gone"][0]["id"]
res = timers.change({"do": "delete", "id": hid})
check("a routine can be deleted", res["ok"] and not [r for r in res["routines"] if r["id"] == hid])

# ---- API
import agent_server
agent_server.robot_service.SERVICE = None
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base_url = "http://127.0.0.1:%d" % server.server_address[1]
got = json.loads(urllib.request.urlopen(base_url + "/api/routines", timeout=10).read().decode())
check("GET /api/routines lists routines", got["ok"] and any(r["id"] == "keep-awake" for r in got["routines"]), got)
req = urllib.request.Request(base_url + "/api/routines", data=json.dumps({"do": "add", "name": "api", "kind": "every", "every_s": 120,
                             "action": "say", "text": "from the page"}).encode(), headers={"Content-Type": "application/json"})
got = json.loads(urllib.request.urlopen(req, timeout=10).read().decode())
check("POST adds a routine", got["ok"] and any(r["name"] == "api" for r in got["routines"]), got)
req = urllib.request.Request(base_url + "/api/routines", data=json.dumps({"do": "add", "name": "mv", "kind": "every", "every_s": 120,
                             "action": "command", "text": "turn left"}).encode(), headers={"Content-Type": "application/json"})
got = json.loads(urllib.request.urlopen(req, timeout=10).read().decode())
check("POST refuses motion", not got["ok"], got)
req = urllib.request.Request(base_url + "/api/routines", data=b"do=add", headers={"Content-Type": "application/x-www-form-urlencoded"})
try:
    urllib.request.urlopen(req, timeout=10)
    code = 200
except urllib.error.HTTPError as e:
    code = e.code
check("a form post from another site is refused", code == 415, code)
page = urllib.request.urlopen(base_url + "/", timeout=20).read().decode()
check("the page has a Routines tab", 'id="tabRoutines"' in page and 'id="deskTabRoutines"' in page and 'id="routinesPane"' in page)
server.shutdown()

print("%d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
