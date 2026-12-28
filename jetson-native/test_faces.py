#!/usr/bin/env python3
"""faces.py with made-up faces: who he knows, whom he asks, and that he only learns what a person told him."""
import json
import os
import sys
import time
import tempfile

import numpy as np

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import face_net
import faces

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


rnd = np.random.RandomState(3)
unit = lambda v: v / np.linalg.norm(v)
BASIS = np.linalg.qr(rnd.normal(size=(128, 128)))[0]
now = [1000.0]


def one(who, x=100, w=120, like=None, turned=0.0):
    """A face in a picture. who: number of a person. like: how alike it is to person 0 instead."""
    v = BASIS[who] if like is None else like * BASIS[0] + (1 - like ** 2) ** 0.5 * BASIS[who]
    f = face_net.Face([x, 50, w, w], np.array([[x + 30, 80], [x + 80, 80], [x + 55 + 50 * turned, 100], [x + 35, 130], [x + 75, 130]], float), 0.95)
    f.v = v
    return f


class Nets(object):
    def __init__(self):
        self.now = []

    def find(self, img):
        return sorted(self.now, key=lambda f: -f.box[2])

    def numbers(self, img, f):
        return unit(f.v + rnd.normal(0, 0.025, 128))


picture = rnd.randint(0, 255, (480, 640, 3)).astype(np.uint8)
asked, shown, told, training = [], [], [], [False]
nets = Nets()
make = lambda: faces.People(lambda: (1, picture), None, lambda t, face: asked.append(t) or ["c1", "m%d" % len(asked)], lambda m: shown.append(m), lambda: now[0], nets,
                             slow=lambda: training[0], told=lambda *a: told.append(a))
P = make()


def look(*who, **kw):
    nets.now = list(who)
    for _ in range(kw.get("n", 8)):
        now[0] += 1
        P.look(picture)


names = lambda: sorted(p["name"] for p in P.people)
pics = lambda n: len(P.named(n)["pictures"])

look(one(0))
check("somebody new is asked once, not at the first look", len(asked) == 1 and "What is your name" in asked[0], asked)
look(one(0), n=100)
check("and not again", len(asked) == 1, asked)
check("the face waits in a list, also after a restart, and nobody is added", P.waiting() == 1 and os.listdir(faces.DIR) == ["unnamed.json"] and not P.people)
Q = make()
check("after a restart: same face, same picture, not asked again", Q.waiting() == 1 and Q.seen[0].id == P.seen[0].id and Q.image(face=P.seen[0].id)[:2] == b"\xff\xd8" and Q.seen[0].asked)
training[0] = True
check("while he trains he looks less often, but he looks", 1 < P._pause([], 0.5) <= 10 and P._pause([P.seen[0]], 0.5) >= faces.SLOW_S)
fresh = faces.Seen(now[0])
check("and sooner at somebody new", P._pause([fresh], 3.0) <= faces.SLOW_WAIT_S)
training[0] = False
check("other messages are left to others", P.chat("what is two plus two in words my friend") is None and P.chat("drive forward for 2 seconds") is None)
P.asking = {"seen": P.seen[-1], "until": now[0] + 100, "name": ""}
for t in ("hello", "I'm tired", "stop", "status report please for all of it", "I am not sure"):
    check("no name: " + t, P.chat(t) is None and not P.people)
check("a bare name is checked first", P.chat("dana") == "Is your name Dana? Say yes or no." and not P.people)
check("no: he asks for it", "what is your name" in P.chat("no") and not P.people)
check("the name is learned", "Nice to meet you, Dana" in P.chat("Twisty, my name is dana.") and names() == ["Dana"] and pics("Dana") >= 1)
check("the question in the chat shows the answer", told[-1][0] == ["c1", "m1"] and told[-1][1] == "Dana" and told[-1][2].startswith("id=") and P.waiting() == 0, told)
look(one(0), n=2)
check("he knows them now", P.words() == "Dana" and shown[-1][0][1] == "Dana" and P.chat("Who am I?") == "You are Dana." and P.chat("twisty, who is this") == "That is Dana.")
n = pics("Dana")
look(one(0), n=50)
check("his own recognition adds no pictures", pics("Dana") == n)
P.people[0]["note"] = "likes robots"
check("the model is told, with the note", "Dana" in P.context() and "likes robots" in P.context())
now[0] += 100
check("nobody there", P.words() == "" and P.context() == "" and "don't see a face" in P.chat("who do you see"))

look(one(0, 400), one(1, 50), n=8)
check("two people: he says whom he means", len(asked) == 2 and "on the left" in asked[1], asked)
check("both in words", P.words() in ("Dana and someone I don't know", "someone I don't know and Dana"), P.words())
check("the answer goes to the one he asked", "Nice to meet you, Sam Lee" in P.chat("my name is Sam Lee") and P.named("Sam Lee")["id"] == [s for s in P.here() if s.box[0] == 50][0].who)
now[0] += 100
look(one(2, 50), one(3, 400), n=8)
P.asking = None
check("several strangers and no question: he does not guess who spoke", "more than one person" in P.chat("my name is Alex") and names() == ["Dana", "Sam Lee"])
now[0] += 100
asked[:] = []
look(one(1), n=6)
check("wrong name for somebody he knows: nothing is changed", "I took you for Sam Lee" in P.chat("my name is Dana") and pics("Dana") == n)
now[0] += 700
look(one(5), n=8)
check("another person of the same name is not mixed in", "looks different" in P.chat("my name is Dana") and pics("Dana") == n, asked)
now[0] += 200

look(one(6, like=0.37), n=7)
check("not sure: no name is given", P.here()[0].state == "unsure" and "may be Dana" in P.words() and "may be Dana" in P.chat("who is this"), (P.here()[0].state, P.here()[0].sim))
check("nor asked at once", not any("not sure" in a for a in asked))
look(one(6, like=0.37), n=8)
check("later he asks if it is them", "Are you Dana" in asked[-1], asked)
check("no: for the name, never mind: he lets it be", "what is your name" in P.chat("no") and "won't ask" in P.chat("never mind") and P.asking is None)
now[0] += 700
k = len(asked)
look(one(7, w=28), n=30)
check("too far away to learn from: he asks once, and to come closer", len(asked) == k + 1 and "come closer" in asked[-1] and not P.here()[0].samples, asked[k:])
check("the name is kept until he sees them well, nobody is added yet", "come closer" in P.chat("my name is Robin").lower() and "Robin" not in names()  and P.asking is None)
look(one(7, w=90), n=2)
check("then he knows them", "Robin" in names() and P.here()[0].state == "known" and pics("Robin") >= 1, names())
P.act({"action": "remove", "id": P.named("Robin")["id"]})
now[0] += 700
look(one(9), n=1)
check("the page says why he didn't ask", "only 1 time" in P.state()["last"]["why"], P.state()["last"])
now[0] += 700
look(one(8, turned=0.5), n=30)
check("nor turned away", not P.here()[0].samples and "good look" in P.chat("my name is Kim"))
P.set["ask"] = False
now[0] += 700
k = len(asked)
look(one(9), n=30)
check("asking can be turned off", len(asked) == k and P.words() == "someone I don't know")

# the page
st = P.state()
check("the page gets no numbers", "numbers" not in json.dumps(st) and st["faces"][0]["state"] == "stranger" and st["faces"][0]["here"])
face = st["faces"][0]["id"]
check("the face to name can be seen", P.image(face=face)[:2] == b"\xff\xd8")
check("named on the page", P.act({"action": "face", "face": face, "name": "kim"})["ok"] and "Kim" in names())
kim = P.named("Kim")["id"]
pic = P.state()["people"][1]["pictures"][0]["id"]
check("pictures can be looked at", P.image(kim, pic)[:2] == b"\xff\xd8" and P.image(kim, "../people") is None and P.image("..", "x") is None)
nets.now = [one(9)]
nets.now[0].v = unit(one(9).v + 0.5 * BASIS[40])
check("a picture with his camera", P.act({"action": "now", "id": kim})["ok"] and pics("Kim") >= 2)
jpg = __import__("base64").b64encode(faces.cv2.imencode(".jpg", picture)[1].tobytes()).decode()
nets.now = [one(0)]
nets.now[0].v = unit(one(0).v + 0.4 * BASIS[41])
r = P.act({"action": "photo", "id": kim, "jpeg": "data:image/jpeg;base64," + jpg})
check("a photo of somebody else is questioned", not r["ok"] and r["ask"] and "looks like Dana" in r["error"], r)
nets.now = [one(9), one(3, 400)]
check("a photo with two faces is refused", "2 faces" in P.act({"action": "photo", "id": kim, "jpeg": jpg})["error"])
r = P.act({"action": "photo", "id": kim, "jpeg": jpg})
k = pics("Kim")
i = [f.box[0] for f in nets.find(None)].index(400)
check("he asks which one, and takes that one", len(r["pick"]) == 2 and r["pick"][0].startswith("data:image/jpeg") and P.act({"action": "photo", "id": kim, "jpeg": jpg, "which": i, "force": True})["ok"] and pics("Kim") == k + 1)
P._drop(P._person(kim), P._person(kim)["pictures"][-1]["id"])
now[0] += 700
P.set["ask"] = True
look(one(20), n=30)
s, k = P.here()[0], len(asked)
check("skipped: out of the list, and not asked again", s.waits() and P.act({"action": "face", "face": s.id, "drop": True})["ok"] and not s.waits() and told[-1][1:] == ("", ""), told[-1:])
now[0] += 100
look(one(20), n=30)
check("not even later", len(asked) == k and not P.here()[0].waits() and P.here()[0].id not in [f["id"] for f in P.state()["faces"]])
now[0] += 700
look(one(21), n=8)
s = P.seen[-1]
r = P.act({"action": "add", "name": "Lou"})
nets.now = [one(21)]
nets.now[0].v = unit(one(21).v + 0.3 * BASIS[60])
check("added with a photo: the waiting face is known too", s.waits() and P.act({"action": "photo", "id": r["id"], "jpeg": jpg})["ok"] and not s.waits() and P._name(s) == "Lou" and told[-1][1] == "Lou")
for i in range(30):
    now[0] += 100
    look(one(70 + i), n=4)
check("the list does not grow without end", 10 <= P.waiting() <= faces.MOST_WAITING and len(P.seen) <= faces.MOST_SEEN, (P.waiting(), len(P.seen)))
now[0] += 31 * 86400
look(one(0), n=3)
check("faces nobody named are gone after a month", P.waiting() == 0 and json.load(open(os.path.join(faces.DIR, "unnamed.json"))) == [], P.waiting())

# the list on the page: one row for each person, and what was dealt with leaves it
rows = lambda: [(f["name"], f["state"], f["id"]) for f in P.state()["faces"]]
P.seen, P.quiet = [], {}
side = lambda who, k, w=120: setattr(one, "f", one(who, w=w)) or setattr(one.f, "v", unit(BASIS[who] + 1.1 * BASIS[k])) or one.f
dana = P.named("Dana")
for k in (0, 1, 2):
    P._add(dana, unit(BASIS[0] + 1.1 * BASIS[100 + k]), b"x", "photo")
    P._add(dana, unit(BASIS[0] + 1.1 * BASIS[100 + k] + 0.12 * BASIS[110]), b"x", "photo")
for k in (0, 1, 2):
    now[0] += 100
    look(side(0, 100 + k), n=4)
check("one person seen from three sides is one row", len(P.seen) == 3 and [r[0] for r in rows()] == ["Dana"], (len(P.seen), rows()))
P.act({"action": "face", "face": rows()[0][2], "name": "Dana"})
check("confirmed: the row and its doubles are gone", rows() == [], rows())
now[0] += 100
look(side(0, 101), n=4)
check("and he does not list them again soon, but knows them", rows() == [] and P.words() == "Dana", rows())
P.chat("my name is Kim")
check("unless he took somebody for them", [r[0] for r in rows()] == ["Dana"], rows())
P.act({"action": "face", "face": rows()[0][2], "drop": True})
check("cleared with Forget too, the person stays", rows() == [] and P.named("Dana"))
now[0] += 100
look(side(30, 120), n=8)
now[0] += 100
P.set["ask"], k = True, len(asked)
P.seen[-1].asked = True
look(side(30, 121), n=8)
check("a stranger from two sides: one row, one to name, not asked twice", len(P.seen) >= 5 and len(rows()) == 1 and P.waiting() == 1 and len(asked) == k, (rows(), P.waiting(), len(asked) - k))
P.act({"action": "face", "face": rows()[0][2], "name": "Pat"})
check("named once: both are gone", rows() == [] and P.waiting() == 0 and P.named("Pat"), rows())
now[0] += 100
P.seen, P.asking, P.last_ask = [s for s in P.seen if s.state == "known"], None, 0.0
kid = lambda who, x: (lambda f: (setattr(f, "v", unit(BASIS[60] * 0.72 + BASIS[who] * 0.69)), f)[1])(one(who, x))
k = len(asked)
look(kid(61, 60), kid(62, 400), n=8)
check("brother and sister: he asks one of them", len(asked) == k + 1 and "What is your name" in asked[-1], asked[k:])
now[0] += 20
look(kid(62, 400) if "left" in asked[-1] else kid(61, 60), n=8)
check("and the other one, even when the first has gone without an answer", len(asked) == k + 2, asked[k:])
now[0] += 100
P.act({"action": "face", "face": P.seen[-1].id, "drop": True}), P.act({"action": "face", "face": P.seen[-2].id, "drop": True})
P.asking = None
now[0] += 100
look(side(31, 122), n=8)
P.act({"action": "face", "face": rows()[0][2], "drop": True})
now[0] += 100
look(side(31, 123), n=8)
check("skipped: also from another side", rows() == [], rows())
now[0] += 100
look(one(32, 50), one(34, 400), n=8)
check("two people in one picture are two rows", len(rows()) == 2, rows())
now[0] += 100
look(one(0), n=1)
now[0] += 100
check("a glimpse of somebody he knows leaves no row", len(rows()) == 2, rows())
n = pics("Dana")
P._add(dana, unit(np.array(dana["pictures"][0]["numbers"]) + 0.02 * BASIS[111]), b"x", "named")
check("a picture almost like one he has is not kept", pics("Dana") == n)
P.act({"action": "remove", "id": P.named("Pat")["id"]})
P.seen, P.quiet = [], {}
P._keep(True)

# the second camera
back, P.show_second = [], lambda m: back.append(m)
now[0] += 700
k, shown[:] = len(asked), []
for _ in range(8):
    now[0] += 1
    nets.now = [one(0)]
    P.look(picture)
    nets.now = [one(33, 100)]
    P.look(picture, cam="back")
check("each camera's names go on its own picture", shown[-1][0][1] == "Dana" and back[-1][0][1] == "?" and len(shown[-1]) == len(back[-1]) == 1, (shown[-1], back[-1]))
check("the same spot on the other camera is another person", len(P.here()) == 2)
check("he asks the one behind him", len(asked) == k + 1 and asked[-1].startswith("To the person behind me: Hello"), asked[-1])
check("said and told where", P.words() == "Dana, and someone I don't know behind me" and "In front of the robot now: Dana. Behind the robot now: someone" in P.context(), P.context())
check("who is behind you", P.chat("Twisty, who is behind you?") == "I see someone I don't know behind me.")
now[0] += 700
nets.now = [one(0)]
for _ in range(4):
    now[0] += 1
    P.look(picture, cam="back")
check("he knows somebody from the front camera on the back one", P.words() == "Dana behind me" and P.chat("who is this") == "That is Dana behind me." and P.chat("who am i") == "You are Dana." and P.context().startswith("Behind"), P.words())
# the one that looks up in front of him
up, P.show_third = [], lambda m: up.append(m)
now[0] += 700
k = len(asked)
for _ in range(8):
    now[0] += 1
    nets.now = [one(0)]
    P.look(picture)
    P.look(picture, cam="up")
check("one person on both front cameras is one person in front", P.words() == "Dana" and len(P.here()) == 1 and up[-1][0][1] == "Dana" and P.context().startswith("In front of the robot now: Dana") and P.chat("who is this") == "That is Dana.", P.words())
now[0] += 700
for _ in range(8):
    now[0] += 1
    nets.now = [one(44, 100)]
    P.look(picture, cam="up")
check("he asks somebody whose face only that one sees", len(asked) == k + 1 and asked[-1].startswith("Hello"), asked[k:])
P.seen = [x for x in P.seen if x.cam not in ("back", "up") or x.state == "known"]
P._keep(True)
hits, ev, tick = [], faces.EVERY_S, [0]
def count():
    tick[0] += 1
    return tick[0]
T = faces.People(lambda: (count(), picture), None, None, None, nets=nets, second=lambda: (count(), picture, "back"))
T.look = lambda img, now=None, cam="": hits.append(cam) or []
faces.EVERY_S = 0.02
T._quit.wait = lambda t=None, w=T._quit.wait: w(min(t or 0, 0.05))
T.start()
time.sleep(0.6)
T.frame = lambda: None
time.sleep(0.2)
hits2 = len(hits)
time.sleep(0.4)
T.stop()
faces.EVERY_S = ev
check("he looks through both in turn, and through the second alone", hits[:4] == ["", "back", "", "back"] and set(hits[hits2:]) == {"back"}, hits)
now[0] += 700
P.set["ask"] = False
nets.now = []
check("without a face, or not a photo", "can't find" in P.act({"action": "photo", "id": kim, "jpeg": jpg})["error"] and "can't be read" in P.act({"action": "photo", "id": kim, "jpeg": "eHg="})["error"])
check("two people can't get one name", not P.act({"action": "edit", "id": kim, "name": "DANA"})["ok"] and not P.act({"action": "add", "name": "sam lee"})["ok"])
check("name and note", P.act({"action": "edit", "id": kim, "name": "Kim Z", "note": "neighbor"})["ok"] and P._person(kim)["note"] == "neighbor")
p = P._person(kim)
for i in range(faces.MOST_PICTURES + 5):
    P._add(p, unit(BASIS[9] + 0.6 * BASIS[50 + i]), b"x", "photo")
check("not more pictures than he can use, files and list agree", len(p["pictures"]) == faces.MOST_PICTURES and sorted(os.listdir(os.path.join(faces.DIR, kim))) == sorted(q["id"] + ".jpg" for q in p["pictures"]))
check("a picture can be deleted", P.act({"action": "remove_picture", "id": kim, "picture": p["pictures"][0]["id"]})["ok"] and len(p["pictures"]) == faces.MOST_PICTURES - 1)
Q = make()
check("he remembers after a restart, but no strangers", sorted(x["name"] for x in Q.people) == names() and Q.set["ask"] is False and not Q.seen)
check("only the owner can read it", os.stat(faces.DIR).st_mode & 0o77 == 0)
check("forgotten, with all pictures", P.act({"action": "remove", "id": kim})["ok"] and not os.path.exists(os.path.join(faces.DIR, kim)) and "Kim Z" not in names())
open(os.path.join(faces.DIR, "people.json"), "w").write("{broken")
Q = make()
check("a damaged list is set aside, not written over", not Q.people and any(f.startswith("people.damaged") for f in os.listdir(faces.DIR)))
for text, want in (("dana", "Dana"), ("  JR ", "JR"), ("mary-ann o'neil", "Mary-ann O'neil"), (u"jos\u00e9", u"Jos\u00e9"), ("<b>", ""), ("a1", ""), ("", ""), ("x" * 50, "")):
    check("name %r" % text, faces.clean_name(text) == want, faces.clean_name(text))

# the network that finds faces is in the repo and loads
net = face_net.Nets(None)
check("no faces in noise, for any size", all(net.find(rnd.randint(0, 255, (h, w, 3)).astype(np.uint8)) == [] for h, w in ((480, 640), (333, 500), (1200, 900), (480, 640))))
print("RESULT %d passed, %d failed" % (sum(results), len(results) - sum(results)))
sys.exit(0 if all(results) else 1)
