#!/usr/bin/env python3
"""His connection to the tele-op app (robolink-control), so that people reach him from anywhere.

It begins when he starts, as soon as the address of the app, his name and his password are set on his page (Settings, Robolink).
A new name adds him to the app; the first person who opens him there with the password owns him.

Two ways lead to him:
  - The door, robolink_door.py. That is a program of its own, so it stays open while this one restarts: cloudflared keeps a tunnel
    open from there to an address of its own. Browsers get in only with a pass that the app signs with a secret which the door made.
    Video, driving, his position and this whole page go straight through it, which is fast and costs the app nothing. What the app
    asks there comes to answer().
  - The app itself, only while there is no door: its command stream brings commands, but there is no video.
The app hears from him when something changes, and every BEAT_S. Base44 counts calls, so not more often.

Someone at the app is in the same position as someone at the web page: they have to take control, the joystick and the Xbox go
first, and he moves only while a button there is held, for HOLD_S after the last sign of it.

Missions: the app shares the spots of a mission out to the robots that are on its map. He takes one at a time, drives there with
drive_to.py, and says how it went. If somebody stops him or takes over he leaves the mission until a person lets him go on.
Python 3.6. Test: test_robolink.py
"""
import hmac
import http.client
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

import awareness
import drive_to
import map_share
import maps
import robot_base
import relief
import rest
import robolink_door
import robot_service
import simulator
import stitch
import weight_index
import wifi

BEAT_S = 600.0
ALONE_S = 60.0               # without a door nobody can see for themselves whether he is there, so he says it more often
SOON_S = 5.0                # changes that come together are told together
HOLD_S = 0.6                # he goes on for so long after the last sign that a button is held
OLD_MS = 1000               # a movement that was under way for longer doesn't count
BESIDE_M = 0.4              # near enough to a spot of a mission, when he can't get closer
SURE_S = 30.0               # so long after news the app is asked once more whether it has them
QUIET_S = 15.0              # without the app for so long he stops a drive of a mission
DOOR_WAIT_S = 45.0          # no door after this: commands come through the app
MIN_PASSWORD = 8
THROUGH = robolink_door.THROUGH      # his page sees by it that a request came from outside
Problem = map_share.Problem


def call(function, timeout=15, who=None, **data):
    """Ask a function of the app. Raises Problem."""
    s = who or map_share.settings()
    app = map_share.settings()["app"]
    body = json.dumps(dict(data, robot_id=s["robot_id"], password=s["password"])).encode("utf-8")
    req = urllib.request.Request(app + "/functions/" + function, body, {"Content-Type": "application/json"})
    try:
        with map_share._OPEN.open(req, timeout=timeout) as r:
            got = json.loads(r.read(1000000).decode("utf-8"))
        if not isinstance(got, dict):
            raise ValueError("no object")
        return got
    except urllib.error.HTTPError as e:
        try:
            got = json.loads(e.read(100000).decode("utf-8"))
            why = got.get("error") if isinstance(got, dict) else None
        except (ValueError, OSError):
            why = None
        if e.code == 404 and not why:
            why = "The app doesn't answer at that address. Is it right, and is the app's newest version published?"
        raise Problem(str(why or "The app answered with error %d." % e.code)[:200], e.code)
    except (OSError, ValueError, http.client.HTTPException) as e:
        raise Problem("The app can't be reached: %s" % str(e)[:120])


# ----------------------------------------------------------------- where he is, as all robots on that map say it

def frames():
    """(id of the map, where his origin is in the app's frame, the app's origin in his) or None if that map isn't in the app."""
    w = awareness.MAP
    if w is None or w.stitch is None:
        return None
    i = w.m["map"]
    there, mine = maps.app_frame(i) if maps.good_id(i) else None, w.stitch.poses()
    if not there or not mine:
        return None
    out, back = maps.between(there, mine), maps.between(mine, there)
    return (i, out, back) if out and back else None


def place():
    """{"map_id", "map_name", "pose"}: the pose only when he is sure of it."""
    w = awareness.MAP
    if w is None or w.stitch is None:
        return {"map_id": "", "map_name": "", "pose": None}
    i, f = w.m["map"], frames()
    sure = f and f[0] == i and w.trusted() and w.m["pose"]["err"] < 1.0
    p = stitch.add(f[1], w._pose()) if sure else None
    return {"map_id": "" if w.m["lost"] and w.stitch.views else i, "map_name": maps.info(i).get("name") or "",
            "pose": dict(zip("xyh", [round(float(v), 3) for v in p])) if p else None}


# ----------------------------------------------------------------- what somebody at the app commands

class Hands(object):
    """Carries out commands, from the door and from the app's stream alike."""
    def __init__(self):
        self._lock, self._last, self._held = threading.Lock(), {}, set()

    def do(self, commands, at=None):
        """at: when it was sent, by clock(). Returns {"ok", "error"}."""
        error = None
        for c in commands[:8] if isinstance(commands, list) else []:
            kind = c.get("command_type") if isinstance(c, dict) else None
            data = c.get("payload")
            if not isinstance(data, dict):
                try:
                    data = json.loads(data or "{}")
                except (TypeError, ValueError):
                    data = {}
            if kind != "emergency_stop" and at is not None and clock() - at > OLD_MS:
                res = {"ok": False, "error": "The connection is too slow: that command took longer than a second."}
            else:
                res = self._one(kind, data if isinstance(data, dict) else {})
            if not res.get("ok"):
                error = error or res.get("error") or "That did not work."
        return {"ok": error is None, "error": error}

    def _newer(self, kind, data):
        """False for a movement that something sent later has overtaken."""
        key, n = (str(data.get("session"))[:40], kind), data.get("seq")
        if not isinstance(n, (int, float)):
            return True
        with self._lock:
            if n <= self._last.get(key, -1):
                return False
            if len(self._last) > 200:
                self._last.clear()
            self._last[key] = n
            return True

    def _one(self, kind, data):
        svc = robot_service.SERVICE
        if svc is None:
            return {"ok": False, "error": "The robot base is turned off."}
        if kind == "emergency_stop":
            return svc.estop()
        if kind == "clear_stop":
            return svc.clear_estop()
        if kind == "take_control":
            return svc.arm("Somebody took control from Robolink")
        if kind == "release":
            return svc.disarm()
        if kind == "resume":
            return svc.resume()
        if kind == "stop":
            return svc.stop_all(by_controls=True)
        if kind == "arm_power":
            return svc.set_arm_power(data.get("up"), data.get("down"))
        if kind == "camera":
            return {"ok": True}
        if kind not in ("drive", "left_arm", "right_arm"):
            return {"ok": False, "error": "He doesn't know that command."}
        if not self._newer(kind, data):
            return {"ok": True}
        if kind == "drive":
            try:
                forward, turn, top = [max(-100.0, min(100.0, float(data.get(k) or 0))) / 100 for k in ("forward", "turn", "max_speed")]
            except (TypeError, ValueError):
                return {"ok": False, "error": "Not a movement."}
            if not (forward or turn) or top <= 0:
                return self._end(kind, lambda: svc.halt(by_controls=True))
            dial = max(1, int(round(top * robot_base.MAX_DIAL)))
            if svc.dial != dial:
                svc.set_dial(dial)
            res = svc.move(forward, turn, HOLD_S)
        else:
            side, action = kind.split("_")[0], data.get("action")
            if action == "stop":
                return self._end(kind, lambda: svc.arms(seconds=0.05, **{side: 0}))
            if action not in ("shoulder_up", "shoulder_down"):
                return {"ok": False, "error": "His arms only go up and down."}
            res = svc.arms(seconds=HOLD_S, **{side: action[9:]})
        if res.get("ok"):
            self._held.add(kind)
        return res

    def _end(self, kind, stop):
        """Only what was moved from there is stopped from there: a page that says stop three times must not end something else."""
        if kind not in self._held:
            return {"ok": True}
        self._held.discard(kind)
        stop()
        return {"ok": True}


def clock():
    return int(time.monotonic() * 1000)


def live():
    """What the app shows of him, many times a minute."""
    svc, d, f = robot_service.SERVICE, drive_to.DRIVE, frames()
    st = svc.status() if svc else {}
    stat = st.get("stat") or {}
    out = dict(place(), now=clock(), robot_id=map_share.settings()["robot_id"], estopped=bool(stat.get("estop")), armed=bool(stat.get("autonomy")),
               paused=bool(st.get("agent_paused")), wheels=bool(stat.get("connected")), blocked=(st.get("drive_blocked") if svc else "The robot base is turned off."),
               by={"joy": "the joystick", "xbox": "the Xbox controller"}.get(stat.get("source")) if stat.get("source") in ("joy", "xbox") else None,
               moving=bool(st.get("moving")), speed=int(round(100.0 * st.get("dial", 0) / robot_base.MAX_DIAL)), note=st.get("note") or "",
               arms="up_down", arm_up=st.get("arm_power"), arm_down=st.get("arm_down"), cameras=[c for c in ("up", "front", "back") if FRAME(c, 0) is not None], map=awareness.MAP is not None and awareness.MAP.stitch is not None,
               doing=doing(), asleep=rest.asleep(), wifi=wifi.WIFI.where()[0], ip_address=wifi.WIFI.where()[1], way=[], mission=MISSION.words())
    if d is not None and f and d.state == "going":
        out["way"] = [[round(v, 2) for v in stitch.add(f[1], (p[0], p[1], 0.0))[:2]] for p in d.show()["way"]]
    return out


MAP_LAYERS = {"floor": "image/jpeg", "shape": "application/octet-stream", "photos": "image/jpeg", "fresh": "application/octet-stream", "freshphotos": "image/jpeg", "stands": "application/json"}


class Watched(object):
    """His map for people who look at it in the app. They may be many, so nothing is worked out for them: they get what is there
    already. The state is made anew at most twice a second, however many ask, and a layer is asked for only when its number is new."""
    STATE_S = 0.5
    SIZES = ("height", "length", "width", "axle", "wheel", "back_camera", "back_off", "back_side", "tow_out", "tow_up")      # what his model in the app is drawn by

    def __init__(self):
        self._lock, self._state, self._stands = threading.Lock(), (-1e6, None), (None, b"")

    def state(self):
        with self._lock:
            if time.monotonic() - self._state[0] > self.STATE_S:
                self._state = time.monotonic(), self._now()
            return self._state[1]

    def _now(self):
        w, d = awareness.MAP, drive_to.DRIVE
        st = w.stitch if w is not None else None
        if st is None:
            return {"on": False}
        r = lambda v: round(float(v), 3)
        with w._lock:
            i, x, y, h = (w.m["map"],) + tuple(w._pose())
            things = [dict(((k, r(t[k])) for k in ("x", "y", "z", "w", "l", "h", "turn")), name=t["name"]) for t in w.m["things"]]
            walls = [dict((k, r(a[k])) for k in ("x1", "y1", "x2", "y2")) for a in w.m["walls"]]
        pic, made, size = st.drawn(), relief.RELIEF, simulator.sizes()
        mine = made.key is st.key           # not made.state(): that has him work on it
        return {"on": True, "id": i, "name": maps.info(i).get("name") or "", "x": r(x), "y": r(y), "heading": r(h), "sure": w.trusted(), "things": things, "walls": walls,
                "way": d.show()["way"] if d is not None and d.state == "going" else [], "size": dict(((k, r(size[k])) for k in self.SIZES), tow=bool(size["tow"])),
                "arms": dict((k, r(v)) for k, v in robot_service.SERVICE.arms_at.items()) if robot_service.SERVICE is not None else None,
                "floor": dict(pic[2], v=pic[0]) if pic else None, "stands": w.solid.version,
                "shape": made.versions.get("whole") if mine else None, "fresh": made.versions.get("fresh") if mine else None}

    def layer(self, name):
        """What is behind one of the numbers in state(), or None."""
        w = awareness.MAP
        st = w.stitch if w is not None else None
        if st is None:
            return None
        if name == "floor":
            pic = st.drawn()
            return pic and pic[1]
        if name == "stands":
            with self._lock:
                if self._stands[0] != (w.m["map"], w.solid.version):
                    got = w.solid.picture()
                    self._stands = (w.m["map"], got["v"]), json.dumps({"cell": got["cell"], "cubes": got["cubes"]}).encode("ascii")
                return self._stands[1]
        with relief.RELIEF.lock:
            if relief.RELIEF.key is not st.key:
                return None
            return (relief.RELIEF.files.get("fresh" if name.startswith("fresh") else "whole") or (None, None))[name.endswith("photos")]


def doing():
    d = drive_to.DRIVE
    if d is not None and d.state == "going":
        return "Driving to %s" % d.name
    svc = robot_service.SERVICE
    return "Moving" if svc is not None and svc.agent_moving() else ""


# ----------------------------------------------------------------- the door

def answer(h):
    """What robolink_door.py passes on from the app. h: the request at the port of his page. Nobody else has the key."""
    try:
        body = h.rfile.read(min(100000, max(0, int(h.headers.get("Content-Length") or 0))))
    except ValueError:
        body = b""
    if TUNNEL is None or not TUNNEL.is_door(h.headers.get(robolink_door.KEY)):
        return h._json({"error": "not found"}, 404)
    LINK.opened()
    path, _, query = h.path.partition("?")
    if path == "/_robolink/live":
        return h._json(live())
    if path == "/_robolink/frame":
        q = urllib.parse.parse_qs(query)
        try:
            width = max(160, min(1280, int((q.get("w") or ["640"])[0])))
        except ValueError:
            width = 640
        jpeg = FRAME((q.get("cam") or ["front"])[0], width)
        return h._send(200, jpeg, "image/jpeg") if jpeg else h._json({"error": "This camera shows nothing."}, 404)
    if path == "/_robolink/map":
        return h._json(WATCHED.state())
    if path.startswith("/_robolink/map/"):
        name = path[len("/_robolink/map/"):]
        got = WATCHED.layer(name) if name in MAP_LAYERS else None
        return h._send(200, got, MAP_LAYERS[name]) if got else h._json({"error": "There is nothing yet."}, 404)
    if h.command != "POST":
        return h._json({"error": "Use POST"}, 405)
    if path == "/_robolink/mission":
        MISSION.wake()
        return h._json({"ok": True})
    if path == "/_robolink/do":
        try:
            data = json.loads(body.decode("utf-8"))
            commands, at = data["commands"], data.get("at")
        except (ValueError, KeyError, TypeError):
            return h._json({"error": "Not a command."}, 400)
        return h._json(HANDS.do(commands, at if isinstance(at, (int, float)) else None))
    h._json({"error": "not found"}, 404)


UNIT = os.path.join(os.path.dirname(os.environ.get("AGENT_UNIT") or "/etc/systemd/system/twisty-agent.service"), "twisty-door.service")     # see run.sh


class Door(object):
    """This side of robolink_door.py: starts it if nobody else did, and knows how it is. It goes on when this program ends."""
    LOOK_S, SILENT_S = 2.0, 10.0
    UNIT_S = 30.0               # so long the system may take to start it

    def __init__(self, changed):
        self.url, self.note, self.why, self.secret, self.skew = None, "", "", "", 0
        self._changed, self._key, self._child = changed, "", None
        self._stop, self._lock = threading.Event(), threading.Lock()
        self._began = self._heard = time.monotonic()
        self._started = self._renewed = -1e6
        self._lock_out = False      # the password changed, and the door has not heard it yet

    def start(self):
        t = threading.Thread(target=self._run, name="robolink-door")
        t.daemon = True
        t.start()
        return self

    def is_door(self, key):
        if key and key != self._key:                # a new one may have started since
            self._key = robolink_door.kept().get("key") or ""
        return bool(key and self._key) and hmac.compare_digest(str(key).encode("utf-8"), self._key.encode("utf-8"))

    def tell(self, do, **more):
        """Returns whether it heard that."""
        with self._lock:
            got = self._ask(dict(more, do=do))
            if got is None:
                return False
            was = self.url, self.secret
            if got["why"] and got["why"] != self.why:
                print("[robolink] %s" % got["why"])
            self.url, self.note, self.why, self.secret, self.skew = got["url"], got["note"], got["why"], got["secret"], got["skew"]
            self._heard, code = time.monotonic(), got["code"]
        if was != (self.url, self.secret):
            self._changed()
        if code != robolink_door.CODE and do == "look" and time.monotonic() - self._renewed > 60:
            print("[robolink] the door takes the new version of itself")
            self._renewed = time.monotonic()
            self.tell("renew")
        return True

    def _ask(self, data):
        at = robolink_door.kept()
        if not at.get("control") or not at.get("key"):
            return None
        self._key = at["key"]
        con = http.client.HTTPConnection("127.0.0.1", at["control"], timeout=5)
        try:
            con.request("POST", "/", json.dumps(data), {robolink_door.KEY: at["key"]})
            res = con.getresponse()
            got = json.loads(res.read(100000).decode("utf-8")) if res.status == 200 else None
            return got if isinstance(got, dict) and "secret" in got else None
        except (OSError, ValueError, http.client.HTTPException):
            return None
        finally:
            con.close()

    def _run(self):
        while not self._stop.is_set():
            try:
                if not self.tell("look"):
                    self._missing()
                elif self._lock_out:
                    self.new_secret()
            except Exception as e:
                print("[robolink] door: %r" % e)
            self._stop.wait(self.LOOK_S if self.secret else 0.5)

    def _missing(self):
        now = time.monotonic()
        if now - self._heard > self.SILENT_S and self.url:
            self.url, self.note = None, "The program that keeps his direct way open has stopped. Starting it again..."
            self._changed()
        if self._child is not None and self._child.poll() is None:
            return
        since = now - max(self._began, self._heard)
        if now - self._started < 15 or since < (self.UNIT_S if os.path.exists(UNIT) else self.LOOK_S if self.secret else 0):
            return
        self._started, folder = now, robolink_door._tunnel_file("")
        if not os.path.isdir(folder):
            os.makedirs(folder)
        with open(os.path.join(folder, "door.log"), "wb") as out:
            self._child = subprocess.Popen([sys.executable, os.path.abspath(robolink_door.__file__)], stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                           env=dict(os.environ, AGENT_PORT=str(PORT)), start_new_session=True)

    def moved(self):
        self.tell("moved")

    def poke(self):
        self.tell("poke")

    def new_secret(self):
        """Ends every pass and visit."""
        self._lock_out = not self.tell("secret")

    def set_skew(self, ms):
        if abs(ms - self.skew) > 500:
            self.tell("skew", ms=ms)

    def stop(self, stay=False):
        """stay: he comes back at once, and whoever is connected stays connected."""
        self._stop.set()
        if not stay:
            self.tell("stop")


# ----------------------------------------------------------------- being known to the app

def beat():
    """How often the app hears from him. It takes him for offline when he misses it."""
    return BEAT_S if TUNNEL is not None and TUNNEL.url and not (LINK is not None and LINK.lost) else ALONE_S


class Link(object):
    def __init__(self):
        self.note, self.known, self.claimed, self.at, self.relay = "", False, False, 0.0, False
        self._stop, self._wake, self._told, self._told_at = threading.Event(), threading.Event(), None, -1e6
        self._stream, self._opened_at = None, -1e6
        self.guests = None                                  # whether the app lets guests in, None: it is too old to say
        self.lost, self._sure = False, True                 # lost: the app says that it has no address of him, though he gave one
        self._began, self._saying = time.monotonic(), threading.Lock()

    def ready(self):
        s = map_share.settings()
        return bool(s["link"] and s["app"] and s["robot_id"] and s["password"])

    def start(self):
        for target in (self._run, self._listen):
            t = threading.Thread(target=target, name="robolink")
            t.daemon = True
            t.start()
        return self

    def wake(self):
        self._wake.set()

    def opened(self):
        """Somebody came in with a pass, so by now he belongs to a person."""
        if self.known and not self.claimed and time.monotonic() - self._opened_at > 30:
            self._opened_at = time.monotonic()
            self.wake()

    def stop(self, stay=False):
        """stay: the door stays open, so the app keeps its address."""
        self._stop.set()
        self._wake.set()
        self._hang_up()
        if self.known and self.ready() and not stay:
            def bye():
                mine = self._saying.acquire(timeout=1.5)
                try:
                    call("robotConnect", 3, action="offline", door=None)
                except Problem:
                    pass
                finally:
                    if mine:
                        self._saying.release()
            t = threading.Thread(target=bye)
            t.daemon = True
            t.start()
            t.join(3.0)

    def _news(self):
        svc, at = robot_service.SERVICE, place()
        st = (svc.status().get("stat") if svc else None) or {}
        url = TUNNEL.url if TUNNEL else None
        # Without a door the app is the only one who can tell people that he is stopped
        # The app checks passwords, so it has to know the one for guests, too. It is only ever set here: "" takes it away there
        return {"guest_password": map_share.settings()["guest_password"], "door": {"url": url, "secret": TUNNEL.secret} if url else None, "door_note": TUNNEL.why[:200] if TUNNEL and self.relay and not url else "", "ip_address": wifi.WIFI.where()[1], "map_id": at["map_id"], "map_name": at["map_name"], "estopped": bool(st.get("estop")) if not url else False}, at["pose"]

    def tell(self):
        """Raises Problem."""
        s = map_share.settings()
        if s["was"]:
            self._rename(s)
            s = map_share.settings()
        news, pose = self._news()
        got = call("robotConnect", action="register", robot_name=s["robot_id"], beat_s=beat(), camera_active=bool(news["door"]), pose=pose, doing=doing(), **news)
        if isinstance(got.get("now"), (int, float)):
            TUNNEL.set_skew(got["now"] - time.time() * 1000)
        self._sure = news == self._told
        self._told, self._told_at, self.known, self.at = news, time.monotonic(), True, time.time()
        self.guests = got.get("guests")
        self.lost = bool(news["door"]) and got.get("door") is False
        was, self.claimed = self.claimed, got.get("claimed") is not False
        if self.claimed and not was and map_share.SHARE is not None:
            map_share.SHARE.look()              # before, the app had no maps for him
        self.note = "! The app did not keep the address for his video. He tries again every minute, and commands go through the app until then." if self.lost else "" if self.claimed else "He is in the app. Open him there with his name and password, and he is yours."
        if got.get("mission"):
            MISSION.wake()

    def _rename(self, s):
        """His name or password was changed here."""
        was = s["was"]
        try:
            call("robotConnect", who=was, action="change", new_id=s["robot_id"], new_password=s["password"])
        except Problem as e:
            if e.status == 401:                 # the app doesn't know him under the old one, so there is nothing to change
                pass
            elif e.status in (400, 409):
                map_share.save(dict(s, robot_id=was["robot_id"], password=was["password"], was=None))
                raise Problem("%s He keeps the old name and password." % e, e.status)
            else:
                raise
        map_share.save(dict(map_share.settings(), was=None))

    def _run(self):
        tries = 0
        while not self._stop.is_set():
            self._wake.wait(1.0)
            asked = self._wake.is_set()
            self._wake.clear()
            if self._stop.is_set():
                return
            if not self.ready():
                if self.known:
                    self.known = False
                    try:
                        call("robotConnect", 5, action="offline", door=None)
                    except Problem:
                        pass
                self.note, self._told = "", None
                continue
            now = time.monotonic()
            self.relay = (not TUNNEL.url or self.lost) and now - self._began > DOOR_WAIT_S
            try:
                news = self._news()[0]
            except Exception as e:
                print("[robolink] %r" % e)
                continue
            due = asked or news != self._told or now - self._told_at > (ALONE_S if self.lost else beat() if self._sure else SURE_S)
            if not due or (not asked and now - self._told_at < SOON_S * (1 if tries == 0 else min(60, 3 * 2 ** tries))):
                continue
            if self._told is None and not asked and not TUNNEL.url and now - self._began < DOOR_WAIT_S and self.known:
                continue
            try:
                self.tell()
                tries = 0
            except Problem as e:
                self.note, self._told_at, tries = "! " + str(e), now, tries + 1
            except Exception as e:
                print("[robolink] %r" % e)
                self.note, self._told_at, tries = "! %s" % str(e)[:100], now, tries + 1

    # ---------------------------------------------------------------- commands through the app, while there is no door
    def _hang_up(self):
        s, self._stream = self._stream, None
        if s is not None:
            try:
                s.close()
            except Exception:
                pass

    def _listen(self):
        while not self._stop.wait(1.0):
            if not (self.relay and self.known and self.ready()):
                continue
            began = time.monotonic()
            try:
                self._hear()
            except (OSError, ValueError, AttributeError, http.client.HTTPException) as e:
                print("[robolink] stream: %s" % str(e)[:100])
            self._hang_up()
            self._stop.wait(2.0 if time.monotonic() - began > 30 else 20.0)

    def _hear(self):
        s = map_share.settings()
        req = urllib.request.Request(s["app"] + "/functions/robotCommandStream", json.dumps({"robot_id": s["robot_id"], "password": s["password"]}).encode("utf-8"), {"Content-Type": "application/json"})
        with map_share._OPEN.open(req, timeout=6) as r:
            self._stream = r
            while self.relay and self.ready() and not self._stop.is_set():
                line = r.readline(100000)
                if not line:
                    return
                if not line.startswith(b"data:"):
                    continue
                got = json.loads(line[5:].decode("utf-8"))
                rows = got.get("commands") or []
                for c in rows:
                    res = HANDS.do([c])
                    if c.get("command_type") == "emergency_stop" and res["ok"]:
                        with self._saying:              # after signing off this would make him look present again
                            if not self._stop.is_set():
                                call("robotConnect", 5, action="heartbeat", estopped=True, beat_s=beat(), ack=[c.get("id")])


# ----------------------------------------------------------------- missions with other robots

class Mission(object):
    def __init__(self):
        self.on, self.name, self.task, self.why, self.others = False, "", None, "", []
        self._heard = 0.0
        self._stop, self._wake = threading.Event(), threading.Event()

    def start(self):
        drive_to.OTHERS[0] = self.near
        t = threading.Thread(target=self._run, name="robolink-mission")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()

    def wake(self):
        self._wake.set()

    def words(self):
        return {"name": self.name, "task": self.task["label"] or "a spot" if self.task else "", "why": self.why} if self.on else None

    def near(self):
        """The other robots, on his own map."""
        f = frames() if self.others else None
        if not f:
            return []
        out = []
        for o in self.others:
            p = stitch.add(f[2], (o["x"], o["y"], 0.0))
            out.append((str(o["robot_id"])[:40], p[0], p[1]))
        return out

    def _ready(self):
        w, d, svc = awareness.MAP, drive_to.DRIVE, robot_service.SERVICE
        return bool(w and d and svc and not rest.asleep() and d.state != "going" and w.trusted() and frames())

    def round(self):
        """Tell the app how it goes, and do what it says. Returns how long to wait, None: until there is a mission. Raises Problem."""
        d, said = drive_to.DRIVE, None
        if self.task:
            if d.state == "going":
                said = {"state": "going", "note": d.note}
            else:
                said = {"state": {"done": "done", "failed": "failed"}.get(d.outcome, "left"), "note": d.note}
            if said["state"] == "failed" and self._beside(self.task):
                said["state"] = "done"
            said["id"] = self.task["id"]
        got = self._report(said)
        if said and said["state"] != "going":
            self.task = None
        return self._obey(got)

    def _report(self, said):
        at = place()
        got = call("robotMissions", 8, action="report", task=said, can=self._ready(), doing=doing(), beat_s=60 if self.on else beat(), **at)
        self._heard = time.monotonic()
        self.on, self.name, self.why = got.get("on") is True, str(got.get("name") or ""), str(got.get("why") or "")
        self.others = [o for o in got.get("others") or [] if isinstance(o, dict) and all(isinstance(o.get(k), (int, float)) for k in "xy")]
        return got

    def _obey(self, got):
        d, t = drive_to.DRIVE, got.get("task")
        if self.task and (not self.on or not t or t["id"] != self.task["id"]):
            self.task = None
            d.stop("The mission was stopped in the app.")
        if not self.on:
            return None
        if t and not self.task:
            why = self._begin(t)
            if why:
                return self._obey(self._report(dict(why, id=t["id"])))
        return 3.0 if self.task else 8.0

    @staticmethod
    def _beside(t):
        """Whether he stands next to the spot, though he could not get exactly there."""
        p = place()["pose"]
        return bool(p) and math.hypot(p["x"] - t["x"], p["y"] - t["y"]) <= BESIDE_M

    def _begin(self, t):
        """Returns None or how it failed."""
        d, svc, f = drive_to.DRIVE, robot_service.SERVICE, frames()
        if not f:
            return {"state": "failed", "note": "He doesn't know where he is on this map."}
        x, y = stitch.add(f[2], (float(t["x"]), float(t["y"]), 0.0))[:2]
        why = svc.arm_by_voice() or svc.why_blocked()       # as when somebody tells him to drive
        if why:
            return {"state": "left", "note": why}
        res = d.plan(float(x), float(y))
        if not res["ok"]:
            return {"state": "failed", "note": res["error"]}
        d.name = t.get("label") or "a spot of the mission"
        res = d.go()
        if not res["ok"]:
            return {"state": "left", "note": res["error"]}
        self.task = {"id": t["id"], "label": str(t.get("label") or ""), "x": float(t["x"]), "y": float(t["y"])}
        return None

    def _run(self):
        wait = None
        while not self._stop.is_set():
            self._wake.wait(wait)
            self._wake.clear()
            if self._stop.is_set():
                break
            if not (LINK and LINK.known and LINK.ready()):
                wait = 5.0 if self.on else None
            else:
                try:
                    wait = self.round()
                except Problem as e:
                    self.why, wait = str(e), 4.0
                    if e.status in (401, 403, 404):
                        self.on, wait = False, None
                except Exception as e:
                    print("[robolink] mission: %r" % e)
                    self.why, wait = str(e)[:100], 8.0
            if self.task and time.monotonic() - self._heard > QUIET_S:
                # Nobody could stop him from the app now, and he doesn't hear where the others are. He asks for the spot again later
                self.task, self.why = None, "He lost the app, so he waits."
                drive_to.DRIVE.stop(self.why)
            if not self.on and not self.task:
                self.others = []


# ----------------------------------------------------------------- all together

TUNNEL = LINK = MISSION = FRAME = None
PORT = 8888
HANDS = Hands()
WATCHED = Watched()


def start(port, frame):
    """port: of his page. frame(camera, width) -> JPEG of "front" or "back", or None. Width 0: just whether there is one."""
    global TUNNEL, LINK, MISSION, FRAME, PORT
    PORT, FRAME = port, frame
    MISSION, LINK = Mission(), Link()
    TUNNEL = Door(LINK.wake).start()
    LINK.start()
    MISSION.start()


def stop():
    if TUNNEL is None:
        return
    # update.py starts him again at once if this is there
    again = os.path.exists(os.path.join(weight_index.INDEX_ROOT, "update", "request.json"))
    MISSION.stop()
    LINK.stop(stay=again and bool(TUNNEL.url))
    TUNNEL.stop(stay=again)


def moved():
    """He is in another network."""
    if TUNNEL is not None:
        TUNNEL.moved()
        LINK.wake()


def state():
    s = map_share.settings()
    told = LINK is not None and LINK.known and (LINK._told or {}).get("guest_password") == s["guest_password"]
    guests = "waiting" if not told else "old app" if LINK.guests is None else "in" if LINK.guests else "none"
    return {"ok": True, "on": s["link"], "app": s["app"], "robot_id": s["robot_id"], "has_password": bool(s["password"]), "has_guest_password": bool(s["guest_password"]), "guests": guests, "known": bool(LINK and LINK.known), "claimed": bool(LINK and LINK.claimed),
            "note": LINK.note if LINK else "", "at": LINK.at if LINK else 0, "door": bool(TUNNEL and TUNNEL.url), "door_note": TUNNEL.note if TUNNEL else "", "told_door": bool(LINK and (LINK._told or {}).get("door")), "mission": MISSION.words() if MISSION else None}


def act(data):
    """{"on"} or {"app", "robot_id", "password"}, {"guest_password"} ("": no guests), or {"again": true}: try the direct way at once. Returns None or what is wrong."""
    if data.get("again"):
        if TUNNEL is not None:
            TUNNEL.moved()
        return None
    s = map_share.settings()
    old = dict(s)
    if "app" in data:
        s["app"] = map_share.clean_app(data["app"])
        if data["app"] and not s["app"]:
            return "The address of the app begins with https://."
    if "robot_id" in data:
        s["robot_id"] = str(data["robot_id"] or "").strip()
        if not re.match(r"^\w[\w .-]{0,39}$", s["robot_id"], re.ASCII):
            return "A name has 1 to 40 letters, digits, spaces, dots or dashes, and begins with a letter or a digit."
    if data.get("password"):
        s["password"] = str(data["password"])
        if not MIN_PASSWORD <= len(s["password"]) <= 200:
            return "The password needs at least %d characters." % MIN_PASSWORD
    elif s["app"] != old["app"] and old["app"]:
        return "Type the password, too: it is for another address now."
    if "guest_password" in data:
        s["guest_password"] = str(data["guest_password"] or "")
        if s["guest_password"] and not MIN_PASSWORD <= len(s["guest_password"]) <= 200:
            return "The guest password needs at least %d characters." % MIN_PASSWORD
    if s["guest_password"] and s["guest_password"] == s["password"]:
        return "The guest password must be another one than his own, or guests could drive him."
    if "on" in data:
        s["link"] = data["on"] is True
    if ("app" in data or "robot_id" in data) and not (s["app"] and s["password"]):
        return "Fill in the address of the app, a name and a password."
    if s["app"] != old["app"]:
        s["was"] = None
    elif (s["robot_id"], s["password"]) != (old["robot_id"], old["password"]) and old["robot_id"] and old["password"] and not s["was"]:
        s["was"] = {"robot_id": old["robot_id"], "password": old["password"]}
    map_share.save(s)
    if LINK is not None:
        if s["password"] != old["password"]:
            TUNNEL.new_secret()
        LINK._began = time.monotonic()
        LINK.wake()
        TUNNEL.poke()
    return None
