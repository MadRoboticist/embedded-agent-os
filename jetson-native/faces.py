"""Who is there: the people he knows, and asking the ones he doesn't for their name.

He learns a face only from what a person says or does: somebody gives a name, or adds or confirms a picture in the
web UI. His own guesses are never added, so a mistake can't grow. Faces of people without a name are only in memory,
for the web UI to name, and are gone when he restarts. Everything is worked out on the robot and nothing is sent away.

  <weights>/faces/people.json    names, notes, and the numbers of each picture
  <weights>/faces/<person>/      the pictures themselves
Python 3.6 compatible.
"""
import base64
import hashlib
import json
import os
import re
import shutil
import threading
import time
import urllib.request

import face_net
from face_net import cv2, np

DIR = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "faces")
MODEL = os.path.join(DIR, "sface.onnx")
MODEL_SHA = "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79"
MODEL_URLS = ["https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx",
              "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"]
# How alike two pictures are, -1 to 1. On 300 labelled pairs of photos the same person got 0.61 or more, others 0.35 or less.
SURE, STRANGER, MARGIN = 0.42, 0.32, 0.06
SAME = 0.5                      # the face of a moment ago
EVERY_S, HERE_S = 1.0, 3.5
LEAST_PX, GOOD_PX = 36, 60      # width of a face: to be looked at, to be learned from
ASIDE, GOOD_ASIDE = 0.6, 0.35
SHARP = 25.0
ASK_LOOKS, UNSURE_LOOKS, ASK_AFTER_S, ASK_AGAIN_S = 5, 15, 4.0, 60.0
OPEN_S = 180.0                  # how long an answer to his question is taken as one
MOST_PICTURES, MOST_SAMPLES, MOST_SEEN = 40, 5, 16
_NOT_NAMES = set("""a an the and or not no yes yeah yep nope ok okay hi hello hey thanks thank you your my me i it he she we they nobody none
 nothing here there fine good great tired busy sorry back home stop go wait what who where when why how so very just going trying done ready right wrong
 sure twisty robot test testing cool nice bad left really only still now later cancel never mind skip on off in out up down from with for to of at is are
 was am hungry happy sad sick lost late early cold hot new old""".split())


def clean_name(text):
    """A name as it will be written, or "" if this can't be one."""
    s = re.sub(r"\s+", " ", str(text or "").replace(u"\u2019", "'")).strip(" .!?,\"")
    if not s or len(s) > 40 or len(s.split(" ")) > 4 or re.search(r"[^\w' .-]|[\d_]", s, re.U):
        return ""
    return " ".join(w[:1].upper() + w[1:] for w in s.split(" ")) if s == s.lower() else s


def _alike(name):
    return name.strip().lower()


class Seen(object):
    """One face over the time he sees it. Never saved."""
    count = 0

    def __init__(self, now):
        Seen.count += 1
        self.id, self.first, self.last, self.looks = "s%d" % Seen.count, now, now, 0
        self.recent, self.samples = [], []      # numbers of the last looks; (goodness, numbers, jpeg) worth learning from
        self.box, self.who, self.sim, self.state, self.asked, self.thumb = None, None, 0.0, "", False, None

    def mean(self):
        m = np.mean(self.recent, 0)
        return m / (np.linalg.norm(m) or 1.0)


def _overlap(a, b):
    w = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    h = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    both = max(0, w) * max(0, h)
    return both / float(a[2] * a[3] + b[2] * b[3] - both or 1)


def _jpeg(img, box):
    """The face with some room around it, as a small JPEG."""
    x, y, w, h = box
    m = 0.35 * max(w, h)
    y0, y1, x0, x1 = [int(max(0, v)) for v in (y - m, y + h + m, x - m, x + w + m)]
    part = img[y0:y1, x0:x1]
    k = 240.0 / max(part.shape[:2])
    if k < 1:
        part = cv2.resize(part, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    return cv2.imencode(".jpg", part, [int(cv2.IMWRITE_JPEG_QUALITY), 88])[1].tobytes()


def _sharp(img, face):
    return float(cv2.Laplacian(cv2.cvtColor(face_net.crop(img, face), cv2.COLOR_BGR2GRAY), cv2.CV_64F).var())


class People(object):
    def __init__(self, frame=None, busy=None, ask=None, show=None, clock=time.time, nets=None):
        self.frame, self.busy = frame or (lambda: None), busy or (lambda: False)
        self.ask, self.show, self.clock = ask, show or (lambda marks: None), clock
        self.nets, self.fixed = nets, nets is not None
        self.lock, self.net_lock = threading.RLock(), threading.Lock()
        self.seen = []                  # newest last
        self.asking = None              # {seen, until, name}: his open question; name: heard, but not confirmed
        self.last_ask, self.ms, self.note, self._quit, self._thread, self._at = 0.0, 0, "", threading.Event(), None, None
        self.set = {"on": True, "ask": True}
        self.people = []
        try:
            with open(os.path.join(DIR, "people.json"), encoding="utf-8") as f:
                data = json.load(f)
            self.set.update({k: bool(v) for k, v in data.get("set", {}).items() if k in self.set})
            self.people = [p for p in data.get("people", []) if p.get("id") and p.get("name")]
        except (OSError, IOError):
            pass
        except (ValueError, AttributeError) as e:
            # Never write over a list that can't be read
            os.rename(os.path.join(DIR, "people.json"), os.path.join(DIR, "people.damaged-%d.json" % time.time()))
            print("[faces] people.json could not be read and was set aside: %s" % e)

    # ------------------------------------------------------------- memory

    def _save(self):
        os.makedirs(DIR, exist_ok=True)
        os.chmod(DIR, 0o700)
        path = os.path.join(DIR, "people.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"set": self.set, "people": self.people}, f)
        os.replace(path + ".tmp", path)

    def _person(self, pid):
        for p in self.people:
            if p["id"] == pid:
                return p
        return None

    def named(self, name):
        for p in self.people:
            if _alike(p["name"]) == _alike(name):
                return p
        return None

    def _new(self, name):
        p = {"id": "p%d" % (time.time() * 1000), "name": name, "note": "", "added": self.clock(), "seen": None, "pictures": []}
        while self._person(p["id"]):
            p["id"] += "0"
        self.people.append(p)
        return p

    def _add(self, p, numbers, jpeg, how):
        """Keep a picture. Full: the one most like another makes room."""
        pics = p["pictures"]
        if any(np.dot(q["numbers"], numbers) > 0.995 for q in pics):
            return False
        pid = "%d" % (time.time() * 1000)
        while any(q["id"] == pid for q in pics):
            pid += "0"
        folder = os.path.join(DIR, p["id"])
        os.makedirs(folder, exist_ok=True)
        with open(os.path.join(folder, pid + ".jpg"), "wb") as f:
            f.write(jpeg)
        pics.append({"id": pid, "at": self.clock(), "how": how, "numbers": [round(float(v), 5) for v in numbers]})
        if len(pics) > MOST_PICTURES:
            m = np.array([q["numbers"] for q in pics])
            alike = m.dot(m.T) - 2 * np.eye(len(pics))
            self._drop(p, pics[int(alike[:-1].max(1).argmax())]["id"])
        return True

    def _drop(self, p, pic):
        p["pictures"] = [q for q in p["pictures"] if q["id"] != pic]
        try:
            os.remove(os.path.join(DIR, p["id"], pic + ".jpg"))
        except OSError:
            pass

    def compare(self, v):
        """(person, how alike, how alike the next best is)"""
        got = []
        for p in self.people:
            if p["pictures"]:
                best = np.sort(np.array([q["numbers"] for q in p["pictures"]]).dot(v))[-2:]
                got.append((float(best.mean()), p))
        got.sort(key=lambda g: -g[0])
        return (got[0][1], got[0][0], got[1][0] if len(got) > 1 else -1.0) if got else (None, -1.0, -1.0)

    # ------------------------------------------------------------- looking

    def _ready(self):
        """Load the networks, and get the big one first if it is not here. False while that is not possible."""
        if self.fixed or self.nets is not None:
            return True
        if cv2 is None:
            self.note = "OpenCV is missing."
            return False
        if not os.path.isfile(MODEL) and not self._fetch():
            return False
        try:
            self.nets = face_net.Nets(MODEL)
        except Exception as e:
            self.note = "The face model does not load: %s" % str(e)[-200:]
            return False
        self.note = ""
        return True

    def _fetch(self):
        self.note = "Getting the face model (37 MB)..."
        why = ""
        os.makedirs(DIR, exist_ok=True)
        for url in MODEL_URLS:
            try:
                got = hashlib.sha256()
                with urllib.request.urlopen(url, timeout=30) as src, open(MODEL + ".part", "wb") as f:
                    while not self._quit.is_set():
                        part = src.read(1 << 16)
                        if not part:
                            break
                        got.update(part)
                        f.write(part)
                if self._quit.is_set():
                    return False
                if got.hexdigest() == MODEL_SHA:
                    os.replace(MODEL + ".part", MODEL)
                    return True
                why = "it arrived damaged"
            except Exception as e:
                why = str(e)
        self.note = "The face model could not be fetched, trying again soon: %s" % why[-150:]
        return False

    def look(self, img, now=None):
        """One picture. Returns the faces that are here now."""
        now = self.clock() if now is None else now
        t0 = time.monotonic()
        with self.net_lock:
            found = [f for f in self.nets.find(img)[:4] if f.box[2] >= LEAST_PX and f.aside() <= ASIDE]
            faces = [(f, self.nets.numbers(img, f)) for f in found]
        self.ms = int((time.monotonic() - t0) * 1000)
        with self.lock:
            taken = set()
            for f, v in faces:
                near = sorted(((float(s.mean().dot(v)), s) for s in self.seen if s.id not in taken), key=lambda g: -g[0])
                s = near[0][1] if near and near[0][0] >= SAME else None
                if s is None:           # turned away for a moment, but still in the same spot
                    for sim, o in near:
                        if sim >= STRANGER and now - o.last <= HERE_S and _overlap(o.box, f.box) >= 0.4:
                            s = o
                            break
                if s is None:
                    s = Seen(now)
                else:
                    self.seen.remove(s)
                    if now - s.last > 60:
                        s.first, s.looks, s.recent = now, 0, []
                self.seen.append(s)
                taken.add(s.id)
                s.box, s.last, s.looks = f.box, now, s.looks + 1
                s.recent = (s.recent + [v])[-5:]
                self._sample(s, img, f, v)
                self._decide(s, now)
            del self.seen[:-MOST_SEEN]
            here = self.here(now)
            self.show([(s.box, self._label(s)) for s in here])
            self._maybe_ask(here, now)
            return here

    def _sample(self, s, img, f, v):
        """Keep the few best pictures of a face that differ, in case somebody gives it a name."""
        if s.thumb is None:
            s.thumb = _jpeg(img, f.box)
        sharp = _sharp(img, f)
        if f.box[2] < GOOD_PX or f.aside() > GOOD_ASIDE or f.score < 0.85 or sharp < SHARP:
            return
        good = f.score - f.aside()
        for i, (g, o, _) in enumerate(s.samples):
            if o.dot(v) > 0.93:
                if good > g:
                    s.samples[i] = (good, v, _jpeg(img, f.box))
                    s.thumb = s.samples[i][2]
                return
        s.samples.append((good, v, _jpeg(img, f.box)))
        s.samples = sorted(s.samples, key=lambda x: -x[0])[:MOST_SAMPLES]
        s.thumb = s.samples[0][2]

    def _decide(self, s, now):
        p, sim, second = self.compare(s.mean())
        s.who, s.sim = p["id"] if p else None, sim
        if p and sim >= SURE and sim - second >= MARGIN and s.looks >= 2:
            s.state = "known"
            if not p["seen"] or now - p["seen"] > 600:
                p["seen"] = now
                self._save()
        else:
            s.state = "" if s.looks < 3 else "stranger" if sim < STRANGER else "unsure"

    def here(self, now=None):
        now = self.clock() if now is None else now
        return [s for s in self.seen if now - s.last <= HERE_S]

    def _name(self, s):
        p = self._person(s.who) if s.who else None
        return p["name"] if p else ""

    def _label(self, s):
        return self._name(s) if s.state == "known" else self._name(s) + "?" if s.state == "unsure" else "?"

    def _maybe_ask(self, here, now):
        if not (self.set["ask"] and self.ask) or now - self.last_ask < ASK_AGAIN_S or self.asking and now < self.asking["until"]:
            return
        for s in sorted(here, key=lambda s: -s.box[2]):
            if s.asked or not s.samples or now - s.first < ASK_AFTER_S or s.looks < (ASK_LOOKS if s.state == "stranger" else UNSURE_LOOKS) \
                    or s.state not in ("stranger", "unsure"):
                continue
            where = ""
            if len(here) > 1:
                x = sorted(here, key=lambda o: o.box[0] + o.box[2] / 2.0).index(s)
                where = "To the person on the left of my picture: " if x == 0 else "To the person on the right of my picture: " if x == len(here) - 1 else \
                    "To the person in the middle of my picture: "
            text = "Hello, I don't think we have met. What is your name?" if s.state == "stranger" else "I'm not sure who you are. Are you %s, or what is your name?" % self._name(s)
            if self.ask(where + text + " Say \"Twisty, my name is ...\" or type it here."):
                s.asked, self.last_ask = True, now
                self.asking = {"seen": s, "until": now + OPEN_S, "name": self._name(s) if s.state == "unsure" else ""}
            return

    # ------------------------------------------------------------- a name for a face

    def learn(self, s, name, how, force=False):
        """Somebody says who this is. Returns (ok, what to say)."""
        with self.lock:
            name = clean_name(name)
            if not name:
                return False, "That doesn't look like a name."
            if not s.samples:
                return False, "I haven't had a good look at that face yet. Come closer and look at the camera."
            p = self.named(name)
            if p and p["pictures"] and not force:
                alike = max(float(np.dot(q["numbers"], v)) for q in p["pictures"] for _, v, _j in s.samples)
                if alike < STRANGER:
                    return False, "I already know a %s who looks different. If this is somebody else, use another name, like \"%s B\". If it is the same person, name the face under Settings, People." % (p["name"], p["name"])
            new = p is None
            p = p or self._new(name)
            for _, v, jpeg in s.samples:
                self._add(p, v, jpeg, how)
            p["seen"] = self.clock()
            s.who, s.state, s.sim, s.asked = p["id"], "known", 1.0, True
            if self.asking and self.asking["seen"] is s:
                self.asking = None
            self._save()
            return True, "Nice to meet you, %s. I'll remember you." % p["name"] if new else "Thanks, %s. I'll know you better next time." % p["name"]

    def picture(self, pid, data, force=False):
        """A photo with one face on it, for somebody he knows. data: JPEG or PNG bytes."""
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if cv2 is not None and data else None
        if img is None:
            return {"ok": False, "error": "That picture can't be read. Use a JPEG or PNG."}
        if self.nets is None:
            return {"ok": False, "error": self.note or "Face recognition is off."}
        with self.net_lock:
            found = self.nets.find(img)
            found = [f for f in found if f.box[2] >= max(LEAST_PX, found[0].box[2] * 0.4)]
            v = self.nets.numbers(img, found[0]) if len(found) == 1 else None
        if v is None:
            return {"ok": False, "error": "There are %d faces on that picture. Cut it so that only one is left." % len(found) if found else "I can't find a face on that picture."}
        if found[0].box[2] < GOOD_PX or found[0].aside() > ASIDE:
            return {"ok": False, "error": "The face is too small or turned too far away."}
        with self.lock:
            p = self._person(pid)
            if not p:
                return {"ok": False, "error": "That person is no longer on the list."}
            if not force:
                other, sim, _ = self.compare(v)
                own = max([float(np.dot(q["numbers"], v)) for q in p["pictures"]] or [1.0])
                if other and other is not p and sim >= SURE:
                    return {"ok": False, "ask": True, "error": "That looks like %s, not %s." % (other["name"], p["name"])}
                if own < STRANGER:
                    return {"ok": False, "ask": True, "error": "That doesn't look like the other pictures of %s." % p["name"]}
            if not self._add(p, v, _jpeg(img, found[0].box), "photo"):
                return {"ok": False, "error": "He has that picture already."}
            self._save()
        return {"ok": True}

    # ------------------------------------------------------------- talking

    def words(self):
        """Who is there now, in words, or ""."""
        with self.lock:
            here = self.here()
            names = [self._name(s) for s in here if s.state == "known"]
            maybe = ["someone who may be " + self._name(s) for s in here if s.state == "unsure"]
            n = sum(1 for s in here if s.state == "stranger")
        out = names + maybe + (["someone I don't know"] if n == 1 else ["%d people I don't know" % n] if n else [])
        return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else ""

    def context(self):
        """For the local model only."""
        got = self.words()
        if not got:
            return ""
        with self.lock:
            notes = ["%s: %s" % (self._name(s), self._person(s.who)["note"]) for s in self.here() if s.state == "known" and self._person(s.who)["note"]]
        return "In front of the robot now: %s.%s" % (got, " " + ". ".join(notes) + "." if notes else "")

    def chat(self, text):
        """Answer a message about who somebody is, or None if it is about something else."""
        if not self.set["on"]:
            return None
        raw = re.sub(r"\s+", " ", str(text or "").replace(u"\u2019", "'")).strip()
        raw = re.sub(r"^(?:hey |ok |okay )?twisty[, ]+", "", raw, flags=re.I).rstrip(".!? ")
        raw = re.sub(r"^(?:hi|hello|hey)(?: there)?[,.!]? (?=(?:my|i|call)\b)", "", raw, flags=re.I)
        s = raw.lower()
        with self.lock:
            now = self.clock()
            if self.asking and now >= self.asking["until"]:
                self.asking = None
            open_ = self.asking
            if re.match(r"^(?:who (?:am i|is (?:this|that|there|here)|do you (?:see|recognize)|can you see|are you (?:looking at|seeing))|who's (?:this|that|there|here)|do you (?:know|recognize|remember) (?:me|who i am)|what(?:'s| is) my name)(?: now| right now)?$", s):
                here = self.here()
                if self.nets is None:
                    return self.note or None
                if not here:
                    return "I don't see a face right now. Come closer and look at my camera."
                if len(here) == 1:
                    one = here[0]
                    if one.state == "known":
                        return "You are %s." % self._name(one) if re.search(r"\b(?:i|me|my)\b", s) else "That is %s." % self._name(one)
                    if one.state == "unsure":
                        return "I'm not sure. It may be %s." % self._name(one)
                    if one.state == "stranger":
                        self.asking = {"seen": one, "until": now + OPEN_S, "name": ""}
                        one.asked = True
                        return "I don't know this person yet. Tell me: \"my name is ...\""
                    return "I need a moment longer to look."
                return "I see %s." % self.words()
            m = re.match(r"^(?:my name is|my name's|call me) (.+)$", raw, re.I)
            if m:
                return self._told(m.group(1), open_)
            if not open_:
                return None
            if open_["name"] and re.match(r"^(?:yes|yeah|yep|yup|correct|right|that's right|yes i am|i am|yes it is)$", s):
                return self.learn(open_["seen"], open_["name"], "said")[1]
            if re.match(r"^(?:no|nope|never mind|nevermind|skip|cancel|i won't say|i'd rather not(?: say)?|no thanks?)$", s):
                had = open_["name"]
                open_["name"] = ""
                if had and s in ("no", "nope"):
                    return "Then what is your name? Say \"my name is ...\""
                self.asking = None
                return "OK, I won't ask again."
            m = re.match(r"^(?:i'm|i am|this is|that is|that's|it's|it is|the name is|name's) (.+)$", raw, re.I)
            name = clean_name(m.group(1) if m else raw)
            if name and len(name.split(" ")) <= 3 and not set(re.split(r"[ '.-]+", name.lower())) & _NOT_NAMES:
                open_["name"] = name
                open_["until"] = now + OPEN_S
                return "Is your name %s? Say yes or no." % name
        return None

    def _told(self, name, open_):
        name = clean_name(re.sub(r"(?:,| and| but) .*$", "", name))
        if not name or set(name.lower().split(" ")) & _NOT_NAMES:
            return "Sorry, I didn't get the name. Say \"my name is ...\""
        s = open_["seen"] if open_ else None
        if s is None:
            here = self.here()
            if not here:
                return "I can't see your face right now, %s. Look at my camera and tell me again." % name if self.nets is not None else None
            if len(here) > 1:
                return "I see more than one person, so I don't know who said that. You can name each face under Settings, People."
            s = here[0]
            if s.state == "known":
                known = self._name(s)
                return "I know, %s." % known if _alike(known) == _alike(name) else \
                    "I took you for %s. If that is wrong, put it right under Settings, People: name this face there." % known
        return self.learn(s, name, "said")[1]

    # ------------------------------------------------------------- the page

    def state(self):
        now = self.clock()
        with self.lock:
            here = dict((s.who, True) for s in self.here(now) if s.state == "known")
            return {"ok": True, "set": dict(self.set), "ready": self.nets is not None, "note": self.note, "ms": self.ms,
                    "people": [{"id": p["id"], "name": p["name"], "note": p["note"], "seen": p["seen"], "here": p["id"] in here,
                                "pictures": [{"id": q["id"], "at": q["at"], "how": q["how"]} for q in p["pictures"]]}
                               for p in sorted(self.people, key=lambda p: p["name"].lower())],
                    "faces": [{"id": s.id, "at": s.last, "here": now - s.last <= HERE_S, "state": s.state, "name": self._name(s) if s.state in ("known", "unsure") else "",
                               "sure": round(max(0.0, s.sim), 2), "good": bool(s.samples)} for s in reversed(self.seen) if s.thumb]}

    def image(self, person=None, pic=None, face=None):
        with self.lock:
            if face:
                return next((s.thumb for s in self.seen if s.id == face), None)
            p = self._person(person)
            if not p or not any(q["id"] == pic for q in p["pictures"]):
                return None
            path = os.path.join(DIR, p["id"], pic + ".jpg")
        try:
            with open(path, "rb") as f:
                return f.read()
        except (OSError, IOError):
            return None

    def act(self, data):
        what = data.get("action")
        if what == "photo":
            try:
                raw = base64.b64decode(str(data.get("jpeg") or "").split(",")[-1])
            except ValueError:
                raw = b""
            return self.picture(data.get("id"), raw, data.get("force") is True)
        if what == "now":
            got = self.frame()
            if not got:
                return {"ok": False, "error": "The camera has no picture now."}
            ok, jpg = cv2.imencode(".jpg", got[1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
            return self.picture(data.get("id"), jpg.tobytes(), data.get("force") is True)
        with self.lock:
            p = self._person(data.get("id"))
            if what == "set":
                for k in self.set:
                    if isinstance(data.get(k), bool):
                        self.set[k] = data[k]
            elif what == "add":
                name = clean_name(data.get("name"))
                if not name or self.named(name):
                    return {"ok": False, "error": "He knows a %s already." % name if name else "That doesn't look like a name."}
                self._new(name)
            elif what == "face":
                s = next((s for s in self.seen if s.id == data.get("face")), None)
                if not s:
                    return {"ok": False, "error": "He has forgotten that face. It is gone from memory after a while."}
                if data.get("drop"):
                    self.seen.remove(s)
                    if self.asking and self.asking["seen"] is s:
                        self.asking = None
                    return {"ok": True}
                ok, text = self.learn(s, data.get("name"), "named", True)
                return {"ok": ok, "error": "" if ok else text}
            elif not p:
                return {"ok": False, "error": "That person is no longer on the list."}
            elif what == "edit":
                if "name" in data:
                    name = clean_name(data["name"])
                    if not name or self.named(name) not in (None, p):
                        return {"ok": False, "error": "He knows a %s already." % name if name else "That doesn't look like a name."}
                    p["name"] = name
                if "note" in data:
                    p["note"] = re.sub(r"\s+", " ", str(data["note"] or "")).strip()[:200]
            elif what == "remove_picture":
                self._drop(p, str(data.get("picture")))
            elif what == "remove":
                self.people.remove(p)
                shutil.rmtree(os.path.join(DIR, p["id"]), ignore_errors=True)
            else:
                return {"ok": False, "error": "unknown action"}
            for s in self.here():
                self._decide(s, self.clock())
            self._save()
            return {"ok": True}

    # ------------------------------------------------------------- running

    def start(self):
        self._thread = threading.Thread(target=self._run, name="faces")
        self._thread.daemon = True
        self._thread.start()

    def stop(self):
        self._quit.set()
        if self._thread:
            self._thread.join(2)

    def _run(self):
        last, wait = None, 20.0
        self._quit.wait(5)
        while not self._quit.is_set():
            pause = EVERY_S
            try:
                if not self.set["on"]:
                    if self.nets is not None:
                        with self.net_lock:
                            self.nets = None
                        self.show([])
                    self.note = ""
                elif not self._ready():
                    pause, wait = wait, min(600.0, wait * 2)
                elif not self.busy():
                    wait = 20.0
                    got = self.frame()
                    if got and got[0] != last:
                        last = got[0]
                        t0 = time.monotonic()
                        self.look(got[1])
                        pause = max(EVERY_S, 3 * (time.monotonic() - t0))       # never more than a third of the time
            except Exception as e:
                print("[faces] %s" % e)
                pause = 10.0
            self._quit.wait(pause)


PEOPLE = None


def start(frame, busy, ask, show):
    global PEOPLE
    PEOPLE = People(frame, busy, ask, show)
    PEOPLE.start()
    return PEOPLE


def stop():
    if PEOPLE:
        PEOPLE.stop()
