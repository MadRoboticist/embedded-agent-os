"""Who is there: the people he knows, and asking the ones he doesn't for their name.

He learns a face only from what a person says or does: somebody gives a name, or adds or confirms a picture in the
web UI. His own guesses are never added, so a mistake can't grow. Faces he doesn't know wait in a list until somebody
names or skips them, at most MOST_WAITING of them and KEEP_DAYS long. Everything is worked out on the robot and nothing
is sent away.

  <weights>/faces/people.json    names, notes, and the numbers of each picture
  <weights>/faces/<person>/      the pictures themselves
  <weights>/faces/unnamed.json   the faces that wait for a name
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
import rest
import scheduler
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
SLOW_S, SLOW_WAIT_S = 4.0, 1.5  # while he trains: to notice a face, and at most between looks at one he has to make out
# Measured with 28 faces made smaller, darker and smeared: the same person got 0.58 or more at 32 pixels, others 0.34 or less at any size
LEAST_PX, GOOD_PX = 26, 32      # width of a face: to be looked at, to be learned from
ASIDE, GOOD_ASIDE = 0.6, 0.35
SHARP = 25.0
ASK_LOOKS, UNSURE_LOOKS, ASK_AFTER_S, ASK_AGAIN_S = 4, 9, 2.0, 60.0     # children don't stand still for long
FAR_LOOKS = 8                   # after so many without a good one he asks them to come closer
NEXT_S = 15.0                   # so soon he asks the next one when the one he asked has gone
OPEN_S = 180.0                  # how long an answer to his question is taken as one
MOST_PICTURES, MOST_SAMPLES, MOST_SEEN = 40, 5, 24
MOST_WAITING, KEEP_DAYS = 16, 30
QUIET_S = 12 * 3600             # somebody he knows, confirmed or cleared on the page, is not listed there again for so long
NEAR = 0.93                     # pictures so alike teach nothing new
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
    """One face over the time he sees it."""
    count = 0

    def __init__(self, now):
        Seen.count += 1
        self.id, self.first, self.last, self.looks = "s%d-%d" % (time.time(), Seen.count), now, now, 0
        self.done = None                        # the person this was dealt with as, on the page
        self.skip, self.message = False, None   # not to be asked about; the chat message with the question
        self.recent, self.samples = [], []      # numbers of the last looks; (goodness, numbers, jpeg) worth learning from
        self.box, self.who, self.sim, self.state, self.asked, self.thumb = None, None, 0.0, "", False, None
        self.told = None                        # a name that was said before he had a good look
        self.beside = set()                     # who was in one picture with this one: brothers and sisters look alike, but are two
        self.cam = ""                           # what saw it last: "" the main camera, "back", "up", or "second" when nobody said where that looks

    def waits(self):
        """He needs a person to say who this is."""
        return self.state in ("stranger", "unsure") and bool(self.samples) and not self.skip and not self.cleared()

    def cleared(self):
        return self.done is not None and self.done == self.who

    def twin(self, o):
        """Most likely the same person. Two faces in one picture never are."""
        if self is o or self.last == o.last and self.cam == o.cam or o.id in self.beside or self.id in o.beside:
            return False
        a, b = [np.array([s.mean()] + [v for _, v, _j in s.samples]) for s in (self, o)]
        return float(a.dot(b.T).max()) >= SURE

    def pack(self):
        r = lambda v: [round(float(x), 5) for x in v]
        return {"id": self.id, "first": self.first, "last": self.last, "state": self.state, "asked": self.asked, "message": self.message,
                "box": r(self.box), "recent": [r(self.mean())], "samples": [[float(g), r(v), base64.b64encode(j).decode()] for g, v, j in self.samples]}

    @classmethod
    def unpack(cls, d):
        s = cls(d["last"])
        s.id, s.first, s.looks, s.state, s.asked, s.message, s.box = d["id"], d["first"], 3, d["state"], bool(d["asked"]), d.get("message"), d["box"]
        s.recent = [np.array(v) for v in d["recent"]]
        s.samples = [(g, np.array(v), base64.b64decode(j)) for g, v, j in d["samples"]]
        s.thumb = s.samples[0][2]
        return s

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
    gray = cv2.cvtColor(face_net.crop(img, face), cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var()) * min(3.0, max(1.0, (45.0 / max(1.0, float(gray.std()))) ** 2))     # dim light makes everything fainter


class People(object):
    def __init__(self, frame=None, busy=None, ask=None, show=None, clock=time.time, nets=None, slow=None, told=None, second=None, show_second=None, third=None, show_third=None):
        self.third, self.show_third = third or (lambda: None), show_third or (lambda marks: None)      # the one that looks up in front of him: (number, picture, "up")
        self.second, self.show_second = second or (lambda: None), show_second or (lambda marks: None)      # second: (number, picture, "back" or "second")
        self.frame, self.busy = frame or (lambda: None), busy or (lambda: False)
        self.ask, self.show, self.clock = ask, show or (lambda marks: None), clock
        self.slow, self.told = slow or (lambda: False), told    # he trains; a question in the chat was answered
        self.quiet = {}                 # person: until when not to list them among the faces he saw
        self.window, self._kept, self._kept_at = HERE_S, None, 0.0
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
        try:
            with open(os.path.join(DIR, "unnamed.json"), encoding="utf-8") as f:
                self.seen = [s for s in map(Seen.unpack, json.load(f)) if self.clock() - s.last < KEEP_DAYS * 86400]
            for s in self.seen:
                self._decide(s, s.last)
        except (OSError, IOError):
            pass
        except (ValueError, KeyError, TypeError, IndexError) as e:
            print("[faces] the list of faces without a name could not be read: %s" % e)

    # ------------------------------------------------------------- memory

    def _save(self):
        os.makedirs(DIR, exist_ok=True)
        os.chmod(DIR, 0o700)
        path = os.path.join(DIR, "people.json")
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"set": self.set, "people": self.people}, f)
        os.replace(path + ".tmp", path)

    def _keep(self, soon=False):
        """Save the faces that wait for a name, not more than once a minute unless it matters."""
        waiting = [s for s in self.seen if s.waits()]
        sig = [(s.id, s.state, s.asked, len(s.samples)) for s in waiting]
        if sig == self._kept or not soon and self._kept is not None and self.clock() - self._kept_at < 60 and [k[0] for k in sig] == [k[0] for k in self._kept]:
            return
        path = os.path.join(DIR, "unnamed.json")
        if not sig and not os.path.exists(path):
            return
        os.makedirs(DIR, exist_ok=True)
        os.chmod(DIR, 0o700)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump([s.pack() for s in waiting], f)
        os.replace(path + ".tmp", path)
        self._kept, self._kept_at = sig, self.clock()

    def _forget_some(self, now):
        """Room for new faces: those that need nobody go first."""
        waiting = [s for s in self.seen if s.waits() and now - s.last < KEEP_DAYS * 86400][-MOST_WAITING:]
        others = [s for s in self.seen if not s.waits()][-(MOST_SEEN - MOST_WAITING):]
        self.seen = [s for s in self.seen if s in waiting or s in others]

    def _look_again(self):
        """The people he knows have changed."""
        for s in self.seen:
            before = s.state
            self._decide(s, s.last)
            if s.state == "known" and before != "known":
                self._answered(s)
        self._keep(True)

    def _answered(self, s):
        """The question in the chat now shows who it is, or that nobody needs to answer."""
        if self.asking and self.asking["seen"] is s:
            self.asking = None
        ref, s.message = s.message, None
        if ref and self.told:
            p = self._person(s.who) if s.state == "known" else None
            pic = p["pictures"][-1]["id"] if p and p["pictures"] else ""
            try:
                self.told(ref, p["name"] if p else "", "id=%s&p=%s" % (p["id"], pic) if pic else "")
            except Exception as e:
                print("[faces] chat: %s" % e)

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
        if any(np.dot(q["numbers"], numbers) > (0.995 if how == "photo" else NEAR) for q in pics):     # chosen photos are all kept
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

    def look(self, img, now=None, cam=""):
        """One picture of one camera. Returns the faces that are here now, on any."""
        now = self.clock() if now is None else now
        t0 = time.monotonic()
        with self.net_lock:
            found = [f for f in self.nets.find(img)[:4] if f.box[2] >= LEAST_PX and f.aside() <= ASIDE]
            faces = [(f, self.nets.numbers(img, f)) for f in found]
        self.ms = int((time.monotonic() - t0) * 1000)
        with self.lock:
            taken = set()
            shown = []
            for f, v in faces:
                near = sorted(((float(s.mean().dot(v)), s) for s in self.seen if s.id not in taken), key=lambda g: -g[0])
                s = near[0][1] if near and near[0][0] >= SAME else None
                if s is None:           # turned away for a moment, but still in the same spot
                    for sim, o in near:
                        if o.cam == cam and sim >= STRANGER and now - o.last <= self.window and _overlap(o.box, f.box) >= 0.4:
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
                s.box, s.last, s.looks, s.cam = f.box, now, s.looks + 1, cam
                s.recent = (s.recent + [v])[-5:]
                self._sample(s, img, f, v)
                self._decide(s, now)
                for o in shown:
                    s.beside.add(o.id)
                shown.append(s)
                if s.state != "known" and not s.skip and s.looks <= ASK_LOOKS:      # the same person from another side
                    twins = [o for o in self.seen if o.state != "known" and (o.skip or o.asked) and s.twin(o)]
                    s.skip = any(o.skip for o in twins)
                    s.asked = s.asked or bool(twins)
            self._forget_some(now)
            here = self.here(now)
            mine = [s for s in here if s.cam == cam]
            (self.show_third if cam == "up" else self.show_second if cam else self.show)([(s.box, self._label(s)) for s in mine])
            self._maybe_ask(mine, now)
            self._keep()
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
            if o.dot(v) > NEAR:
                if good > g:
                    s.samples[i] = (good, v, _jpeg(img, f.box))
                    s.thumb = s.samples[i][2]
                return
        s.samples.append((good, v, _jpeg(img, f.box)))
        s.samples = sorted(s.samples, key=lambda x: -x[0])[:MOST_SAMPLES]
        s.thumb = s.samples[0][2]
        if s.told:                      # now he can remember who said the name
            name, s.told = s.told, None
            self.learn(s, name, "said")

    def _decide(self, s, now):
        p, sim, second = self.compare(s.mean())
        s.who, s.sim = p["id"] if p else None, sim
        if p and sim >= SURE and sim - second >= MARGIN and s.looks >= 2:
            if s.state != "known" and s.message:
                s.state = "known"
                self._answered(s)
            s.state = "known"
            if not p["seen"] or now - p["seen"] > 600:
                p["seen"] = now
                self._save()
        else:
            s.state = "" if s.looks < 3 else "stranger" if sim < STRANGER else "unsure"

    def here(self, now=None):
        now = self.clock() if now is None else now
        return [s for s in self.seen if now - s.last <= self.window]

    def _name(self, s):
        p = self._person(s.who) if s.who else None
        return p["name"] if p else ""

    def _label(self, s):
        return self._name(s) if s.state == "known" else self._name(s) + "?" if s.state == "unsure" else "?"

    def _maybe_ask(self, here, now):
        # One question at a time. Who has gone, or doesn't answer, must not keep him from asking the next one: under the picture it can still be answered
        waits = self.asking is not None and now < self.asking["until"] and now - self.asking["seen"].last <= self.window
        if not (self.set["ask"] and self.ask) or now - self.last_ask < (ASK_AGAIN_S if waits else NEXT_S):
            return
        for s in sorted(here, key=lambda s: -s.box[2]):
            far = not s.samples and s.state == "stranger" and s.looks >= FAR_LOOKS and s.sim < 0.25        # a look from the side says little: it may be somebody he knows
            if s.asked or s.skip or not s.samples and not far or now - s.first < ASK_AFTER_S or s.looks < (ASK_LOOKS if s.state == "stranger" else UNSURE_LOOKS) \
                    or s.state not in ("stranger", "unsure"):
                continue
            where = ""
            view = {"": "my picture", "back": "my back camera's picture", "up": "my picture"}.get(s.cam, "my second camera's picture")
            if len(here) > 1:
                x = sorted(here, key=lambda o: o.box[0] + o.box[2] / 2.0).index(s)
                where = "To the person on the left of %s: " % view if x == 0 else "To the person on the right of %s: " % view if x == len(here) - 1 else \
                    "To the person in the middle of %s: " % view
            elif s.cam and s.cam != "up":
                where = "To the person behind me: " if s.cam == "back" else "To the person my second camera sees: "
            text = "Hello, I don't think we have met. What is your name?" if s.state == "stranger" else "I'm not sure who you are. Are you %s, or what is your name?" % self._name(s)
            if far:
                text += " Please come closer and look at my camera, so that I can remember you."
            sent = self.ask(where + text + " Say \"Twisty, my name is ...\", or put the name under the picture.", s.id)
            if sent:
                s.message = sent if isinstance(sent, (list, tuple)) else None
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
                if self.clock() - s.last > self.window:
                    return False, "I haven't had a good look at that face yet. Come closer and look at the camera."
                s.told = name
                self.asking = None
                return True, "Hello, %s. I haven't had a good look at you yet. Come closer and look at my camera, then I'll remember you." % name
            p = self.named(name)
            if p and p["pictures"] and not force:
                alike = max(float(np.dot(q["numbers"], v)) for q in p["pictures"] for _, v, _j in s.samples)
                if alike < STRANGER:
                    return False, "I already know a %s who looks different. If this is somebody else, use another name, like \"%s B\". If it is the same person, name the face in the People tab." % (p["name"], p["name"])
            new = p is None
            p = p or self._new(name)
            for _, v, jpeg in s.samples:
                self._add(p, v, jpeg, how)
            p["seen"] = self.clock()
            s.who, s.state, s.sim, s.asked = p["id"], "known", 1.0, True
            self._answered(s)
            self._save()
            self._look_again()
            return True, "Nice to meet you, %s. I'll remember you." % p["name"] if new else "Thanks, %s. I'll know you better next time." % p["name"]

    def picture(self, pid, data, force=False, which=None, choose=False):
        """A photo for somebody he knows. data: JPEG or PNG bytes. which: the face to take if there are several."""
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR) if cv2 is not None and data else None
        if img is None:
            return {"ok": False, "error": "That picture can't be read. Use a JPEG or PNG."}
        if self.nets is None:
            return {"ok": False, "error": self.note or "Face recognition is off."}
        with self.net_lock:
            found = self.nets.find(img)
            found = [f for f in found if f.box[2] >= max(LEAST_PX, found[0].box[2] * 0.3)][:12]
            if isinstance(which, int) and 0 <= which < len(found):
                found = [found[which]]
            v = self.nets.numbers(img, found[0]) if len(found) == 1 else None
        if v is None and found and choose:
            return {"ok": False, "pick": ["data:image/jpeg;base64," + base64.b64encode(_jpeg(img, f.box)).decode() for f in found],
                    "error": "There are %d faces on that picture. Which one is it?" % len(found)}
        if v is None:
            return {"ok": False, "error": "I see %d faces. Only one person should be in view." % len(found) if found else "I can't find a face on that picture."}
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
            self._look_again()
        return {"ok": True}

    # ------------------------------------------------------------- talking

    def words(self, cam=None):
        """Who is there now, in words, or "". cam: only what this camera sees, without saying where."""
        if cam is None:
            parts = [(self.words(c), w) for c, w in (("", ""), ("back", " behind me"), ("second", " on my second camera"))]
            return ", and ".join(p + w for p, w in parts if p)
        with self.lock:
            here = [s for s in self.here() if s.cam == cam or cam == "" and s.cam == "up"]        # both look forward
            names = [self._name(s) for s in here if s.state == "known"]
            maybe = ["someone who may be " + self._name(s) for s in here if s.state == "unsure"]
            n = sum(1 for s in here if s.state == "stranger")
        out = names + maybe + (["someone I don't know"] if n == 1 else ["%d people I don't know" % n] if n else [])
        return out[0] if len(out) == 1 else ", ".join(out[:-1]) + " and " + out[-1] if out else ""

    def context(self):
        """For the local model only."""
        got = ". ".join(w + " now: " + p for w, p in (("In front of the robot", self.words("")), ("Behind the robot", self.words("back")),
                                                       ("On the second camera", self.words("second"))) if p)
        if not got:
            return ""
        with self.lock:
            notes = ["%s: %s" % (self._name(s), self._person(s.who)["note"]) for s in self.here() if s.state == "known" and self._person(s.who)["note"]]
        return "%s.%s" % (got, " " + ". ".join(notes) + "." if notes else "")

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
                        return "You are %s." % self._name(one) if re.search(r"\b(?:i|me|my)\b", s) else "That is %s%s." % (self._name(one), " behind me" if one.cam == "back" else "")
                    if one.state == "unsure":
                        return "I'm not sure. It may be %s." % self._name(one)
                    if one.state == "stranger":
                        self.asking = {"seen": one, "until": now + OPEN_S, "name": ""}
                        one.asked = True
                        return "I don't know this person yet. Tell me: \"my name is ...\""
                    return "I need a moment longer to look."
                return "I see %s." % self.words()
            if re.match(r"^(?:who(?:'s| is)|is (?:there )?(?:someone|somebody|anyone|anybody)) behind you(?: now| right now)?$", s) and self.nets is not None:
                got = self.words("back")
                return "I see %s behind me." % got if got else "I don't see a face behind me."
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
                return "I see more than one person, so I don't know who said that. You can name each face in the People tab."
            s = here[0]
            if s.state == "known":
                known = self._name(s)
                s.done = None               # so that the page lists it
                self.quiet.pop(s.who, None)
                return "I know, %s." % known if _alike(known) == _alike(name) else \
                    "I took you for %s. If that is wrong, put it right in the People tab: name this face there." % known
        return self.learn(s, name, "said")[1]

    # ------------------------------------------------------------- the page

    def _listed(self, now):
        """The faces for the page, newest first, one for each person: [(the one to show, all that are the same)]"""
        groups = []
        for s in reversed(self.seen):
            if not s.thumb or s.skip or s.cleared() or s.state == "known" and now < self.quiet.get(s.who, 0):
                continue
            if not s.state and now - s.last > self.window and (not s.samples or s.sim >= STRANGER):
                continue                    # a glimpse, nothing to say about it any more
            for g in groups:
                if g[0].who == s.who if s.state == g[0].state == "known" else "known" not in (s.state, g[0].state) and s.twin(g[0]):
                    g.append(s)
                    break
            else:
                groups.append([s])
        return [(next((s for s in g if s.waits()), None) or next((s for s in g if s.samples), g[0]), g) for g in groups]

    def _done(self, group, pid):
        """These were dealt with: they and everything else he takes for this person leave the list."""
        self.quiet[pid] = self.clock() + QUIET_S
        for s in self.seen:
            if s in group or s.state == "known" and s.who == pid:
                s.done = pid

    def state(self):
        now = self.clock()
        with self.lock:
            here = dict((s.who, True) for s in self.here(now) if s.state == "known")
            return {"ok": True, "set": dict(self.set), "ready": self.nets is not None, "note": self.note, "ms": self.ms, "last": self.last(),
                    "people": [{"id": p["id"], "name": p["name"], "note": p["note"], "seen": p["seen"], "here": p["id"] in here,
                                "pictures": [{"id": q["id"], "at": q["at"], "how": q["how"]} for q in p["pictures"]]}
                               for p in sorted(self.people, key=lambda p: p["name"].lower())],
                    "faces": [{"id": s.id, "at": g[0].last, "here": now - g[0].last <= self.window, "waits": s.waits(), "state": s.state, "name": self._name(s) if s.state in ("known", "unsure") else "",
                               "sure": round(max(0.0, s.sim), 2), "good": bool(s.samples)} for s, g in self._listed(now)]}

    def last(self):
        """In words: the newest face that he had no name for, and what came of it. So that nobody has to guess why he didn't ask."""
        s = next((s for s in reversed(self.seen) if s.state != "known"), None)
        if s is None:
            return None
        why = "told not to ask" if s.skip else "he asked" if s.asked else "asking is turned off" if not self.set["ask"] else \
            "it was too small, blurred or turned away for a good look (%d pixels wide)" % s.box[2] if not s.samples else \
            "he saw it only %d time%s" % (s.looks, "" if s.looks == 1 else "s") if s.looks < (ASK_LOOKS if s.state == "stranger" else UNSURE_LOOKS) else "he was driving, talking or had just asked somebody"
        return {"at": s.last, "why": why}

    def waiting(self):
        """How many faces wait for a name."""
        with self.lock:
            return sum(1 for s, _ in self._listed(self.clock()) if s.waits()) if self.set["on"] else 0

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
            return self.picture(data.get("id"), raw, data.get("force") is True, data.get("which"), True)
        if what == "now":
            got = self.third()          # it sees faces better
            if got:
                ok, jpg = cv2.imencode(".jpg", got[1], [int(cv2.IMWRITE_JPEG_QUALITY), 95])
                res = self.picture(data.get("id"), jpg.tobytes(), data.get("force") is True)
                if res["ok"] or res.get("ask"):
                    return res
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
                p = self._new(name)
                self._save()
                return {"ok": True, "id": p["id"]}
            elif what == "face":
                s = next((s for s in self.seen if s.id == data.get("face")), None)
                if not s:
                    return {"ok": False, "error": "He has forgotten that face. Wait until he sees them again."}
                group = next((g for _, g in self._listed(self.clock()) if s in g), [s])
                if data.get("drop"):
                    if s.state == "known":
                        self._done(group, s.who)
                    else:
                        for o in group:
                            o.skip = o.asked = True         # stays in memory, so that he does not ask again at once
                            self._answered(o)
                    self._keep(True)
                    return {"ok": True}
                ok, text = self.learn(s, data.get("name"), "named", True)
                if ok and s.state == "known":
                    self._done(group, s.who)
                    for o in group:
                        if o.cleared() and o.message:
                            self._answered(o)
                    self._keep(True)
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
            self._look_again()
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

    def _pause(self, here, took):
        """How long until the next look. Training goes on meanwhile, so then he only hurries for a face he has to make out."""
        hz = scheduler.knob("faces_hz")
        if hz is not None:
            if hz <= 0.02:
                return SLOW_S
            return max(1.0 / hz, 3 * took)
        pause = max(EVERY_S, 3 * took)          # never more than a third of the time
        if not self.slow():
            return pause
        now = self.clock()
        new = any(s.state != "known" and not s.asked and not s.skip and now - s.first < 90 for s in here)
        return min(pause, SLOW_WAIT_S) if new else max(pause, SLOW_S)

    def _run(self):
        last, wait = {}, 20.0
        self._quit.wait(5)
        while not self._quit.is_set():
            pause = EVERY_S
            try:
                if not self.set["on"] or rest.asleep():
                    if self.nets is not None:
                        with self.net_lock:
                            self.nets = None
                        self.show([])
                        self.show_second([])
                        self.show_third([])
                    self.note = ""
                elif not self._ready():
                    pause, wait = wait, min(600.0, wait * 2)
                elif not self.busy():
                    wait = 20.0
                    t0, here = time.monotonic(), None
                    for which, get in enumerate((self.frame, self.second, self.third)):
                        got = get()
                        if got and got[0] != last.get(which) and not self._quit.is_set() and (which == 0 or not self.busy()):
                            last[which] = got[0]
                            here = self.look(got[1], cam=got[2] if which else "")
                    if here is not None:
                        took = time.monotonic() - t0
                        pause = self._pause(here, took)
                        self.window = max(HERE_S, 1.3 * (pause + took) + 1)
            except Exception as e:
                print("[faces] %s" % e)
                pause = 10.0
            self._quit.wait(pause)


PEOPLE = None


def start(frame, busy, ask, show, slow=None, told=None, second=None, show_second=None, third=None, show_third=None):
    global PEOPLE
    PEOPLE = People(frame, busy, ask, show, slow=slow, told=told, second=second, show_second=show_second, third=third, show_third=show_third)
    PEOPLE.start()
    return PEOPLE


def stop():
    if PEOPLE:
        PEOPLE.stop()
