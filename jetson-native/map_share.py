#!/usr/bin/env python3
"""Sharing maps with other robots through the catalog of the tele-op app (robolink-control, function robotMaps).

Off until somebody turns it on under Settings, Robolink. Then, while he stands: maps that the catalog doesn't have are sent, what
other robots added is put to his copy, and maps of other places are fetched, so that he knows those places when he comes there.
A map holds landmarks, points and the floor from above. Photos stay here. No AI is involved, with one exception: where() asks
the model behind the app which place a photo shows. That happens only when a person presses the button, each answer is kept, and
a view that was asked about before is answered from there.
Python 3.6. Test: test_map_share.py
"""
import base64
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request

import agent_router
import api_use
import maps
import stitch

try:
    import cv2
    import numpy as np
except ImportError:
    cv2 = np = None

EVERY_S = 20.0                      # he looks whether there is something to do. That asks nobody
LOOK_S = 600.0                      # he asks the app for news. Base44 counts every call and every file
LOST_S = 60.0                       # the same, while he doesn't know where he is
SEND_S = 600.0                      # he goes on mapping, so not after every view
LEAST = 5                           # views, before a map is worth sending
ASKED = os.path.join(maps.ROOT, "asked")


class Problem(Exception):
    def __init__(self, text, status=0, data=None):
        Exception.__init__(self, text)
        self.status, self.data = status, data or {}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    """The password must not follow a redirect to somewhere else."""
    def redirect_request(self, *a, **k):
        return None


_OPEN = urllib.request.build_opener(NoRedirect)


def _path():
    return os.path.join(agent_router.config_dir(), "map_share.json")


def settings():
    got = maps._read(_path())
    return {"on": got.get("on") is True, "app": str(got.get("app") or ""), "robot_id": str(got.get("robot_id") or ""), "password": str(got.get("password") or ""), "guest_password": str(got.get("guest_password") or ""),
            "link": got.get("link") is not False, "was": got.get("was") if isinstance(got.get("was"), dict) else None}


def save(s):
    agent_router._atomic_write_secret(_path(), json.dumps(s))


def clean_app(text):
    text = str(text or "").strip().rstrip("/")
    if text and "://" not in text:
        text = "https://" + text
    m = re.match(r"^(https://[A-Za-z0-9.-]+(?::\d+)?|http://(?:127\.0\.0\.1|localhost)(?::\d+)?)(?:/.*)?$", text)
    return m.group(1) if m else ""


class Share(object):
    def __init__(self, world, moving=lambda: False):
        self.world, self.moving = world, moving         # world(): the awareness that is running, or None
        self.note, self.guess, self.busy, self.at = "", None, False, 0.0
        self.others = 0
        self._stop, self._wake, self._lock, self._looked_for = threading.Event(), threading.Event(), threading.Lock(), (None, set())
        self._sent_at = self._looked_at = -1e6

    # ---------------------------------------------------------------- the app
    def _call(self, action, timeout=60, **data):
        s = settings()
        if not (s["app"] and s["robot_id"] and s["password"]):
            raise Problem("Fill in the address of the app, his name and his password under Settings, Robolink.")
        body = json.dumps(dict(data, action=action, robot_id=s["robot_id"], password=s["password"])).encode("utf-8")
        row = api_use.sending(s["app"] + "/functions/robotMaps", json.dumps({"model": "the app's own", "photo": "data:image/"}), "Tele-op app") if action == "where" else None
        ok = False
        try:
            req = urllib.request.Request(s["app"] + "/functions/robotMaps", body, {"Content-Type": "application/json"})
            with _OPEN.open(req, timeout=timeout) as r:
                got = json.loads(r.read(4000000).decode("utf-8"))
            if not isinstance(got, dict):
                raise ValueError("no object")
            ok = True
            return got
        except urllib.error.HTTPError as e:
            try:
                got = json.loads(e.read(100000).decode("utf-8"))
                got = got if isinstance(got, dict) else {}
            except (ValueError, OSError):
                got = {}
            if e.code == 404 and not got.get("error"):
                raise Problem("The app has no map catalog at that address. Is its newest version published?", 404)
            raise Problem(str(got.get("error") or "The app answered with error %d." % e.code)[:200], e.code, got)
        except (OSError, ValueError) as e:
            raise Problem("The app can't be reached: %s" % str(e)[:120])
        finally:
            api_use.ended(row, ok)

    def _file(self, i):
        got = self._call("get", id=i)
        url = str(got.get("url") or "")
        if not clean_app(url):
            raise Problem("The app gave no link to the map.")
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                return r.read(maps.MAX_FILE + 1), got.get("rev")
        except (OSError, ValueError) as e:
            raise Problem("The map could not be fetched: %s" % str(e)[:120])

    # ---------------------------------------------------------------- exchanging
    def step(self):
        """One round. Raises Problem."""
        w = self.world()
        if w is None or w.stitch is None:
            return
        for i in maps.forgotten("joined"):
            try:
                self._call("joined", id=i)
            except Problem as e:
                if e.status not in (404, 409, 410):
                    raise
            maps.forget(i, "joined", False)
        got = self._call("list")
        there = dict((m["id"], m) for m in got.get("maps") or [] if isinstance(m, dict) and maps.good_id(m.get("id")))
        gone = set(got.get("gone") or [])
        skip = set(maps.forgotten("removed"))
        self.others = len([i for i in there if i not in skip])
        for m in maps.every():
            i, d = m["id"], maps.info(m["id"])
            if i in gone:
                if d.get("rev"):
                    maps.change(i, rev=None, alone=True)
                continue
            if self.moving() or self._stop.is_set():
                return
            if i in there:
                self._names(i, d, there[i])
                if there[i].get("rev") != d.get("rev"):
                    self._pull(w, i, d)
            self._push(w, i, there.get(i))
        self._fetch(w, there, skip)

    @staticmethod
    def _names(i, d, m):
        name = maps.clean_name(m.get("name"))
        if name and name != d.get("name") and (name != d.get("app_name") or not d.get("name")):
            maps.change(i, name=name, app_name=name)        # somebody named it there

    def _pull(self, w, i, d):
        blob, rev = self._file(i)
        dirty = maps.signature(i, w) != d.get("sent")
        try:
            n = w.merge(blob, i)
            maps.app_frame(i, blob)
        except ValueError as e:
            raise Problem("%s: %s" % (d.get("name") or "A map", e))
        maps.change(i, rev=rev, **({} if dirty else {"sent": maps.signature(i, w)}))
        if n:
            self.note = "%d new views from other robots on %s." % (n, d.get("name") or "a map without a name")

    def _push(self, w, i, m):
        d = maps.info(i)
        if d.get("alone") or d.get("bad"):
            return
        if m and d.get("name") and d["name"] != m.get("name") and d["name"] != d.get("app_name"):
            self._call("rename", id=i, name=d["name"])
            maps.change(i, app_name=d["name"])
        sig = maps.signature(i, w)
        if sig == d.get("sent") or (d.get("views") or 0) < LEAST or (d.get("rev") and time.monotonic() - self._sent_at < SEND_S):
            return
        blob, floor, views, things = w.file(i, settings()["robot_id"])
        try:
            got = self._call("put", timeout=180, id=i, base=d.get("rev") or "", name=d.get("name") or "", views=views, things=things,
                             floor_rect=maps.frame_of(blob)[1] if floor else None, file=base64.b64encode(blob).decode("ascii"), floor=base64.b64encode(floor).decode("ascii") if floor else "")
        except Problem as e:
            if e.status == 409:                 # somebody was faster: next round he puts his to theirs
                return
            if e.status == 410:
                maps.change(i, rev=None, alone=True)
                return
            raise
        self._sent_at = time.monotonic()
        maps.app_frame(i, blob)
        maps.change(i, rev=got.get("rev"), sent=sig, app_name=d.get("name") or "")
        self.note = "Sent %s: %d views, %d kB." % (d.get("name") or "a map without a name", views, len(blob) // 1024)

    def _fetch(self, w, there, skip):
        """One map of another place a round. The newest stay here; the rest only pass by while he doesn't know where he is."""
        here = maps.every()
        have, now = set(m["id"] for m in here), w.m["map"]
        if self._looked_for[0] != now:
            self._looked_for = (now, set())
        want = [m for m in sorted(there.values(), key=lambda m: -(m.get("changed_ms") or 0)) if m["id"] not in have and m["id"] not in skip and m["id"] not in self._looked_for[1]]
        room = len([m for m in here if m["from"]]) < maps.KEEP
        if not want or not (room or not maps.info(now).get("name")):
            return
        i = want[0]["id"]
        self._looked_for[1].add(i)
        blob, rev = self._file(i)
        try:
            got = maps.unpack(blob)
        except ValueError as e:
            self.note = "A map in the app can't be used: %s" % e
            return
        if got[0]["id"] != i:
            self.note = "A map in the app can't be used: it is another one."
            return
        maps.tidy(now, maps.KEEP - 1)
        maps.store(*got, came_from=got[0]["by"] or "the app", rev=rev)
        maps.app_frame(i, blob)
        self._names(i, maps.info(i), want[0])
        maps.change(i, sent=maps.signature(i, w))
        w.recheck = True                        # is that where he is?
        self._wake.set() if len(want) > 1 else None

    # ---------------------------------------------------------------- where am I
    def where(self, jpeg):
        """Ask the model behind the app which place this photo shows. Only because a person asked."""
        w = self.world()
        if jpeg is None or w is None or w.stitch is None:
            raise Problem("His camera shows nothing.")
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        got = self._asked_before(img)
        if got is None:
            with api_use.asked("Where is he? One photo and the names on the maps in the app"):
                got = self._call("where", timeout=90, photo=base64.b64encode(jpeg).decode("ascii"))
            self._remember(jpeg, got)
        m = got.get("map") if isinstance(got.get("map"), dict) else None
        things = [str(t)[:40] for t in got.get("things") or []][:12]
        if m is None or not maps.good_id(m.get("id")):
            self.guess = {"id": None, "things": things}
            return
        i = m["id"]
        if not maps.info(i):
            blob, rev = self._file(i)
            try:
                got_map = maps.unpack(blob)
            except ValueError as e:
                raise Problem(str(e))
            maps.store(*got_map, came_from="the app", rev=rev)
            maps.app_frame(i, blob)
            maps.change(i, name=maps.clean_name(m.get("name")), app_name=maps.clean_name(m.get("name")), sent=maps.signature(i, w))
        w.recheck = True                        # the landmarks tell whether it fits, and a person decides
        self.guess = {"id": i, "name": maps.info(i).get("name") or "a map without a name", "sure": round(float(got.get("sure") or 0), 2), "things": things}

    @staticmethod
    def _asked_before(img):
        """The answer to a photo of the same spot, if that map is still there."""
        what = stitch.details(stitch.small(img))[1] if img is not None else []
        for r in reversed(maps._read(os.path.join(ASKED, "answers.json")).get("rows") or []):
            old = cv2.imread(os.path.join(ASKED, "%d.jpg" % r["n"]))
            if old is not None and len(stitch.same(stitch.details(stitch.small(old))[1], what, 0.75)) >= 60:
                return r["answer"] if r["answer"].get("map") else None
        return None

    @staticmethod
    def _remember(jpeg, answer):
        if not os.path.isdir(ASKED):
            os.makedirs(ASKED)
        path = os.path.join(ASKED, "answers.json")
        rows = maps._read(path).get("rows") or []
        n = rows[-1]["n"] + 1 if rows else 1
        with open(os.path.join(ASKED, "%d.jpg" % n), "wb") as f:
            f.write(jpeg)
        maps._write(path, {"rows": rows + [{"n": n, "at": time.time(), "answer": answer}]})

    # ---------------------------------------------------------------- the page
    def state(self):
        s = settings()
        w = self.world()
        guess = self.guess
        if guess and w is not None and guess["id"] == w.m["map"]:
            guess = self.guess = None
        return {"on": s["on"], "app": s["app"], "robot_id": s["robot_id"], "has_password": bool(s["password"]), "note": self.note, "busy": self.busy, "at": self.at, "others": self.others, "guess": guess}

    def act(self, data, photo=lambda: None):
        """{"do": "set", "on", "app", "robot_id", "password"} | {"do": "where"} | {"do": "sync"}. Returns None or what is wrong."""
        do = data.get("do")
        if do == "set":
            s = settings()
            if "app" in data:
                app = clean_app(data["app"])
                if data["app"] and not app:
                    return "The address of the app begins with https://."
                if app != s["app"] and not data.get("password"):
                    s["password"] = ""          # it belongs to the other address
                s["app"] = app
            if "robot_id" in data:
                s["robot_id"] = str(data["robot_id"]).strip()[:40]
            if data.get("password"):
                s["password"] = str(data["password"])[:200]
            if "on" in data:
                s["on"] = data["on"] is True
            if s["on"] and not (s["app"] and s["robot_id"] and s["password"]):
                s["on"] = False
                agent_router._atomic_write_secret(_path(), json.dumps(s))
                return "Fill in the address of the app, his name and his password first: Settings, Robolink."
            agent_router._atomic_write_secret(_path(), json.dumps(s))
            self.note = ""
            self._wake.set()
        elif do == "sync":
            self._wake.set()
        elif do == "where":
            if not settings()["on"]:
                return "Turn on sharing first."
            if not self._lock.acquire(False):
                return "He is talking to the app. Try again in a moment."
            try:
                self.busy = True
                self.where(photo())
            except Problem as e:
                return str(e)
            finally:
                self.busy = False
                self._lock.release()
        else:
            return "Unknown action."
        return None

    def look(self):
        """Ask the app now."""
        self._wake.set()

    def _due(self):
        """Whether it is time to ask the app."""
        w, ago = self.world(), time.monotonic() - self._looked_at
        if w is None or w.stitch is None:
            return False
        if ago > (LOST_S if w.m["lost"] else LOOK_S):
            return True
        d = maps.info(w.m["map"])
        return ago > LOST_S and time.monotonic() - self._sent_at > SEND_S and not d.get("alone") and (d.get("views") or 0) >= LEAST and maps.signature(w.m["map"], w) != d.get("sent")

    def _run(self):
        wait = 5.0
        while not self._stop.is_set():
            asked = self._wake.wait(wait)
            self._wake.clear()
            wait = EVERY_S
            if self._stop.is_set() or not settings()["on"] or self.moving() or not (asked or self._due()):
                continue
            self._looked_at = time.monotonic()
            with self._lock:
                try:
                    self.step()
                    self.at = time.time()
                    if self.note.startswith("!"):
                        self.note = ""
                except Problem as e:
                    self.note, wait = "! " + str(e), 60.0
                    self._looked_at = -1e6 if e.status != 403 else self._looked_at
                except Exception as e:
                    print("[maps] sharing: %r" % e)
                    self.note, wait = "! Sharing failed: %s" % str(e)[:100], 120.0

    def start(self):
        t = threading.Thread(target=self._run, name="map sharing")
        t.daemon = True
        t.start()
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()


SHARE = None


def start(world, moving):
    global SHARE
    SHARE = Share(world, moving).start()
    return SHARE


def stop():
    if SHARE is not None:
        SHARE.stop()
