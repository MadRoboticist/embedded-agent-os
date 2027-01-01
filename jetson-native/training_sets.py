"""What Twisty knows about himself, and finding saved examples that are like a question.

training_sets_data/about_twisty.json holds [[questions], answer] pairs. They go into the index
about_twisty. A question that matches one is answered from it at once; one that is only close goes
to the model with the closest pairs as examples. small_talk.json is the same for the index small_talk.
"""
import collections
import json
import math
import os
import re
import time

import weight_index

ABOUT = "about_twisty"
ABOUT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "training_sets_data", "about_twisty.json")
ROUTER_FILE = os.path.join(os.path.dirname(ABOUT_FILE), "router.json")
VERSION = 6          # raise it when the file, router.json or routing_check.json changes
CHECK_FILE = os.path.join(os.path.dirname(ABOUT_FILE), "routing_check.json")
SMALL = "small_talk"
SMALL_FILE = os.path.join(os.path.dirname(ABOUT_FILE), "small_talk.json")
SMALL_VERSION = 2
SOURCE = "starter_set"
KNOWN, NEARLY, ROUTE, PART, LIKE = 0.9, 0.7, 0.62, 0.5, 0.35
_YOU = re.compile(r"\byou(?:r|rs|rself|'re)?\b")
_FILL = set("should would could will i me now right then there exactly actually kind sort of".split())

_SAME = {"i'm": "i am", "im": "i am", "that's": "that is", "whats": "what is", "what's": "what is", "who's": "who is", "how's": "how is", "you're": "you are", "e-stop": "estop", "emergency stop": "estop",
         "can't": "can not", "don't": "do not", "won't": "will not", "doesn't": "does not", "jetson": "computer", "tx1": "computer",
         "wheel base": "wheelbase", "controller": "controller", "quick": "fast", "quickly": "fast", "colour": "color", "batteries": "battery", "buttons": "button"}
_SKIP = set("a an the please twisty hey ok okay so well just really currently".split())
_CACHE = {}


def words(text):
    text = " " + re.sub(r"[^a-z0-9'\- ]+", " ", (text or "").lower()) + " "
    for a, b in _SAME.items():
        text = text.replace(" " + a + " ", " " + b + " ")
    out = set()
    for w in re.sub(r"[-']", " ", text).split():
        if w not in _SKIP:
            out.add(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def _pairs(index_id):
    """[(question, answer, words, record type)] of an index, newest last, and how rare each word is."""
    path = weight_index._examples_path(weight_index._slug(index_id))
    try:
        st = os.stat(path)
        sig = (st.st_mtime, st.st_size)
    except OSError:
        return [], {}
    if _CACHE.get(index_id, (None,))[0] != sig:
        found, bad = {}, set()
        for r in weight_index.load_examples(index_id):
            q, kind = (r.get("prompt") or "").strip(), r.get("type")
            a = {"good": r.get("response"), "correction": r.get("correction"), "teacher_correction": r.get("corrected_reply") or r.get("correction"),
                 "fix_model_example": r.get("ideal_reply"), "web_learn_example": r.get("ideal_reply"), "api_answer": r.get("ideal_reply")}.get(kind)
            key = frozenset(words(q))
            if kind == "bad":
                bad.add((key, (r.get("response") or "").strip()))
            elif key and a and a.strip():
                bad.discard((key, a.strip()))
            if kind == "bad" and key in found and (r.get("response") or "").strip() == found[key][1]:
                del found[key]                 # he was told this answer is wrong
            elif key and a and a.strip():
                found.pop(key, None)
                found[key] = (q, a.strip(), key)
        rows, _CACHE["bad", index_id] = list(found.values()), bad
        n = {}
        for row in rows:
            for w in row[2]:
                n[w] = n.get(w, 0) + 1
        _CACHE[index_id] = (sig, rows, dict((w, math.log(1.0 + float(len(rows)) / c)) for w, c in n.items()))
    return _CACHE[index_id][1:]


def lesson_count(index_id):
    """How many different questions this index has a confirmed answer to."""
    return len(_pairs(index_id)[0])


def similar(index_id, text, limit=3, least=LIKE):
    """[(question, answer, likeness 0..1)] of the saved examples most like text, the closest last."""
    mine = words(text)
    rows, rare = _pairs(index_id) if mine else ([], {})
    unknown = math.log(1.0 + len(rows))
    size = lambda ws: math.sqrt(sum(rare.get(w, unknown) ** 2 for w in ws))
    out = []
    for q, a, ws in rows:
        both = sum(rare[w] ** 2 for w in mine & ws)
        if both:
            like = both / (size(mine) * size(ws))
            if like >= least:
                out.append((q, a, like))
    out.sort(key=lambda r: r[2])
    return out[-limit:]


_FIRST = re.compile(r"^(?:(?:alright|all right|ok|okay|oh|well|so|anyway|anyways|right|hey|yeah|yep|yes|and|then|now|twisty|um|uh)\b[\s,.!-]*)+(?=\w)")
_LAST = re.compile(r"[\s,]+(?:then|now|for now|for today|for tonight|guys|everybody|everyone|twisty|again)[\s.!]*$")
_GO = r"(?:(?:get(?:ting)? |be )?(?:outta|out of) here|(?:be )?(?:off|leaving|heading out|heading home|heading off|taking off|going home|going now|signing off|calling it a (?:day|night))|" \
      r"(?:go|leave|run|bounce|head out|head home|head off|take off|get going|get home|go home|call it a (?:day|night)))"
_BYE = (re.compile(r"^(?:i'?m|i am|we'?re|we are) (?:just )?(?:about to |going to |gonna |gotta |ready to )?" + _GO + r"$"),
        re.compile(r"^(?:i|we)(?:'ve|'ll|'d)? ?(?:have to|have got to|got to|gotta|must|better|had better|should|need to|will|think i'll|think i will)? (?:probably )?(?:be )?" + _GO + r"$"),
        re.compile(r"^(?:gotta|got to|time to|time for me to) " + _GO + r"$"),
        re.compile(r"^(?:good ?bye|bye(?: bye)?|see (?:you|ya)|catch you|talk to you|until|till)(?: (?:all|there|later|soon|around|tomorrow|tonight|next (?:time|week)|(?:on )?(?:mon|tues|wednes|thurs|fri|satur|sun)day|in the morning|next time))*$"),
        re.compile(r"^(?:peace out|later|laters|so long|farewell|take care|cheerio|ciao|adios|i'?ll see (?:you|ya)(?: \w+){0,2})$"))


def is_goodbye(text):
    """Whether this says that somebody leaves, in whatever common words. Only as the whole sentence: "I have to run a test" doesn't."""
    t = " ".join((text or "").lower().replace("\u2019", "'").split()).strip(" .!")
    t = re.sub(r"\b(?:lol|(?:ha){2,}h?|buddy|man|dude|my friend)\b[\s.!]*$", "", t).strip(" ,.!")
    t = _LAST.sub("", _FIRST.sub("", t)).strip(" ,.!")
    return any(p.match(t) for p in _BYE)


# Nothing to answer. The model makes up anything from it: "huh" got six questions about maps and robot friends.
_FILLER = re.compile(r"^(?!u+h+[ -]huh)(?:(?:huh|h+m+|hmph|u+h+|u+m+|eh|er+m?)[\s.,!?-]*)+$")
SAY_AGAIN = "Sorry, I didn't catch that. Could you say it again?"


def small_answer(text):
    """His answer to small talk that he knows, or None. What a person corrected counts at once."""
    low = " ".join((text or "").lower().replace("\u2019", "'").split())
    bare = " ".join(re.sub(r"\b(?:lol|lmao|rofl|(?:ha){2,}h?|buddy|man|dude|my friend)\b", " ", low).split())
    if not words(bare):                     # only words that say nothing in a longer sentence
        bare = low if words(low) else "hello" if re.search(r"\bhey\b", low) else "all right" if re.search(r"\bok(?:ay)?\b", low) else ""
    plain = _LAST.sub("", _FIRST.sub("", bare))
    best = (similar(SMALL, low, 1, KNOWN) or similar(SMALL, bare, 1, KNOWN) or similar(SMALL, plain, 1, KNOWN)) if bare else None
    if not best and is_goodbye(text):
        best = similar(SMALL, "see you later" if re.search(r"\b(?:see|catch|talk to) (?:you|ya)\b", low) else "i'm outta here", 1, KNOWN)
    if not best and _FILLER.match(low) and weight_index.get_index(SMALL):
        best = similar(SMALL, low, 1, KNOWN) or [(low, SAY_AGAIN, 1.0)]
    return best[0][1] if best else None


def known_index(text):
    """(index, answer) if an answer is known without the model, else (None, None)."""
    for i, answer in ((ABOUT, known_answer), (SMALL, small_answer)):
        a = answer(text)
        if a:
            return i, a
    return None, None


def own_examples(index_id, text, limit=3):
    """weight_index.few_shot_messages(), but only of what came with the program."""
    return [m for q, a, _ in similar(index_id, text, limit) if built_in(a) and q in _CACHE["questions"] for m in ({"role": "user", "content": q}, {"role": "assistant", "content": a})]


def built_in(answer):
    """Whether this answer came with the program, rather than from a conversation with somebody."""
    if not _CACHE.get(SOURCE):
        found, asked = set(), set()
        for name in (ABOUT_FILE, SMALL_FILE):
            with open(name, encoding="utf-8") as f:
                for qs, a in json.load(f):
                    found.add(a.strip())
                    asked.update(qs)
        _CACHE["questions"], _CACHE[SOURCE] = asked, found
    return (answer or "").strip() in _CACHE[SOURCE]


_IT = re.compile(r"\b(does|can|is) it(?= (?:have|talk|speak|hear|grab|pick|carry|learn|see|avoid|follow|measure|know|a robot|alive)\b)")
_HIM = ((re.compile(r"\b(?:the|this|that) robot's\b|\btwisty's\b|\bits\b"), "your"), (re.compile(r"\b(does|is|can|has) (?:(?:the|this|that) robot|twisty)\b"), None))
_TO_YOU = {"does": "do you", "is": "are you", "can": "can you", "has": "have you"}


def as_you(text):
    """A question about "the robot", in the words of one that is put to him: "what can its hands do", "does the robot have arms"."""
    t = (text or "").lower().replace(u"\u2019", "'")
    t = re.sub(r"\bwhere it is\b", "where you are", _IT.sub(lambda m: _TO_YOU[m.group(1)], t))
    return _HIM[1][0].sub(lambda m: _TO_YOU[m.group(1)], _HIM[0][0].sub("your", t))


# His computer, his program and his parts. Nothing of that is in a picture, though "where is" mostly asks for something that is.
_PARTS = r"(?:hands?|arms?|brain|computer|processor|batter(?:y|ies)|motors?|model|software|program|memory|sensors?|laser scanner|voice|microphone|speaker)"
_SELF = re.compile(r"^(?:(?:hey|ok|okay|so|and|but|then|twisty)[ ,]+)*(?:"
                   r"(?:where|how|what|who)(?:'s| is| are| does| do)? (?:all )?(?:this |that |the |your |these )?(?:\w+ )?(?:processing|thinking|computing|computation|brain|software|calculations?)\b"
                   r"|(?:where|how|what|which)\b(?: \w+)?(?: is| are| does| do)? (?:this|it|you|he) (?:run|runs|running|hosted|processed|computed)\b(?! (?:to|from|into|over|away)\b)"
                   r"|(?:is|are|does|do) (?:this|it|you|he|all this) (?:run|running|hosted|processed|computed|really )\b.*\b(?:on|in|by|at|locally|robot)\b"
                   r"|(?:what (?:can|do|does|is|are|kind of|sort of)|which|how many|how (?:do|does)|where (?:is|are)|is|are|do|does|can) (?:\w+ )?your (?:\w+ )?" + _PARTS + r"\b(?! (?:camera|see)\b)"
                   r")")


def about_self(text):
    """Whether this asks about his computer, his program or his body."""
    return bool(_SELF.match(" ".join(as_you(text).split())))


HOW_KNOWN = "My program tells me: facts about me are written in it, and it checks what it can. I didn't work that out by myself."
_HOW = re.compile(r"^(?:(?:and|but|so|ok|okay|twisty)[ ,]+)*(?:how (?:do|did|can|would|could) (?:you|he|it) (?:know|find out|tell)(?: (?:that|this|it))?|how come (?:you|he|it) knows? (?:that|this)|(?:are|is) (?:you|he|it) sure(?: (?:about|of) (?:that|this|it))?|who (?:told|says) (?:you )?(?:that|so|this))[ ?.!]*$")


def how_known(text, before):
    """"How do you know that?" after an answer about himself that came from his program, not from the model. before: what he said last. None: another question."""
    b = (before or "").strip()
    return HOW_KNOWN if b and (built_in(b) or b == HOW_KNOWN or b in TOLD) and _HOW.match((text or "").strip().lower()) else None


TOLD = collections.deque(maxlen=60)         # what he said about himself from what he had just checked


# Words for what he is made of and how he is controlled. A question that shares one with a listed question is answered with that fact even if it
# is worded quite differently. The small model makes things up instead, also with the facts before it: 9 of the exam's 22 questions about himself right.
_MINE = set("arm hand battery voltage volt sensor camera speaker microphone xbox button bumper joystick estop scanner laser lidar motor brain jetson arduino esp32 wheelbase internet".split())
_ASKS = (set(["where"]), set(["when"]), set(["who"]), set(["why"]), set(["thi", "that"]), set(["see", "look"]), set(["long"]), set(["old"]))


def _same_kind(text, q):
    """Whether two questions that share most words also ask for the same kind of thing: not "what do you think" and "where do you think"."""
    a, b = words(text), words(q)
    return not any(bool(a & k) != bool(b & k) for k in _ASKS)


def _closest_fact(text):
    """The fact about one of his parts that is most like this question, as similar() gives it, or []."""
    mine = words(text)
    if not (_YOU.search(text.lower()) and mine & _MINE or "xbox" in mine):
        return []
    return [b for b in similar(ABOUT, text, 3, PART)[::-1] if mine & _MINE & words(b[0]) and _same_kind(text, b[0])][:1]


def known_answer(text):
    """His answer to a question about himself, or None."""
    best = [b for b in similar(ABOUT, text, 1, KNOWN) if _same_kind(text, b[0])]
    if not best and as_you(text) != (text or "").lower():
        text = as_you(text)
        best = similar(ABOUT, text, 1, KNOWN)
    if not best and len((text or "").split()) > 3 and _YOU.search((text or "").lower()) and words(text) <= set(_pairs(ABOUT)[1]) | _FILL:
        best = [b for b in similar(ABOUT, text, 1, NEARLY) if _same_kind(text, b[0])]      # in other words, but about him, and with no word that he has no answer for
    best = best or _closest_fact(text)
    if best and (frozenset(words(text)), best[0][1]) in _CACHE.get(("bad", ABOUT), ()):
        return None                         # he was told that this is no answer to it
    return best[0][1] if best and weight_index.get_index(ABOUT) else None


def about_question(text, world=False):
    """world: it is built like a question about the world, so only the same words as a lesson of his count."""
    return about_self(text) or bool(similar(ABOUT, text, 1, KNOWN if world and (not words(text) & _MINE or re.search(r"\b(?:a|an)\b", text.lower())) else ROUTE))


def _install_small_talk():
    """Its first lessons. What a person taught him there stays."""
    with weight_index._LOCK:
        data = weight_index._read()
        if (data.get("starter_sets") or {}).get(SMALL) == SMALL_VERSION:
            return
        with open(SMALL_FILE, encoding="utf-8") as f:
            rows = json.load(f)
        keep = [r for r in weight_index.load_examples(SMALL, excluded=True) if r.get("source") != SOURCE]
        weight_index.rewrite_examples(SMALL, [{"type": "fix_model_example", "source": SOURCE, "prompt": q, "ideal_reply": a} for qs, a in rows for q in qs] + keep)
        data = weight_index._read()
        data.setdefault("starter_sets", {})[SMALL] = SMALL_VERSION
        weight_index._write(data)


def install():
    """Add or refresh about_twisty and the routes everyone agrees on. If the operator deleted the index it stays deleted."""
    import agent_router
    weight_index.ensure_index()
    _install_small_talk()
    with weight_index._LOCK:
        data = weight_index._read()
        had = (data.get("starter_sets") or {}).get(ABOUT)
    if had == VERSION or (had and weight_index.get_index(ABOUT) is None):
        return False
    with open(ABOUT_FILE, encoding="utf-8") as f:
        rows = json.load(f)
    weight_index.create_index(ABOUT, description="Questions about Twisty himself: who he is, his parts, his commands and his limits.",
                              system_prompt="You are Twisty, a robot built on a wheelchair base. Answer questions about yourself in one or two sentences. If you do not know, say so.",
                              auto_created=False)
    weight_index.ensure_router_index()
    with open(ROUTER_FILE, encoding="utf-8") as f:
        routes = json.load(f)
    with open(CHECK_FILE, encoding="utf-8") as f:
        more = json.load(f)
    for i, qs in more["questions"].items():         # everyday wordings. The word rules were made with them, so they are lessons, not a test for the router
        if i not in more["topics"]:
            known = set(" ".join(sorted(words(q))) for q in routes.get(i, []))
            routes[i] = routes.get(i, []) + [q for q in qs if q not in more["also_right"] and " ".join(sorted(words(q))) not in known]
    old = [r for r in weight_index.load_examples("router", excluded=True) if r.get("source") != SOURCE]
    taken = set(" ".join(sorted(words(r.get("prompt")))) for r in old if r.get("corrected"))
    weight_index.rewrite_examples("router", old + [
        {"type": "router_example", "source": SOURCE, "prompt": q, "norm": agent_router.normalize_route_text(q), "target_index": i, "use_vision": i.startswith("vision_"),
         "ideal_reply": json.dumps({"index": i, "use_vision": i.startswith("vision_")}), "trained": False, "updated": time.time(), "index": "router"}
        for i, qs in sorted(routes.items()) for q in qs if " ".join(sorted(words(q))) not in taken])
    had = weight_index.load_examples(ABOUT, excluded=True)
    # What the list said before and doesn't say any more isn't true any more, also where somebody rated it Good
    old = set(str(r.get("ideal_reply") or "").strip() for r in had if r.get("source") == SOURCE) - set(a.strip() for _, a in rows)
    keep = [dict(r, excluded=True) if r.get("type") == "good" and str(r.get("response") or "").strip() in old else r for r in had if r.get("source") != SOURCE]
    new = [{"type": "fix_model_example", "source": SOURCE, "prompt": q, "ideal_reply": a} for qs, a in rows for q in qs]
    weight_index.rewrite_examples(ABOUT, new + keep)
    with weight_index._LOCK:
        data = weight_index._read()
        data.setdefault("starter_sets", {})[ABOUT] = VERSION
        weight_index._write(data)
    return True
