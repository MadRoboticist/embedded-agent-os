"""
Finds the wake word, or something that sounds like it, in recognized text.

Works for any wake word: spellings are turned into rough sounds and compared, so "whiskey" passes
for "twisty" and "rosy" for "rosie". Everyday words never count as a mishearing.

Python 3.6 compatible.
"""
import re

LIMIT = 0.28            # largest difference per sound that still counts as the same word

# Never taken for a misheard wake word: these start or fill ordinary sentences and commands.
COMMON = set("""
a about after again ah all alright also am an and another any are around arm arms as ask at away back bad be because been before
best better big bit both but by call came can can't come could day did didn't different do does doesn't doing don't done door
down drive each eight either emergency end even ever every far fast faster few fifteen fifty find first five for forty forward
four fourteen friend from full get getting give go goes going gone good got great guess guy guys had half hand has have he
he's hear hello help her here hey hi him his hold home hot house how huh hundred i i'll i'm i've if in inside into is isn't it
it's its just keep kind knew know last later least left less let let's lift light like list listen little long look looking
lot love low lower made make man many may maybe me mean meant might mind minute more most move much must my name near need
never new next nice night nine nineteen ninety no not nothing now of off oh okay old on once one only open or other our out
outside over part people place please point pretty probably put quarter quick quickly quite raise ready really reverse right
room run said same say saying second seconds see set seven seventeen seventy she should show side six sixteen sixty slow
slower slowly small so some somebody someone something soon sorry speed spin start still stop stuff sure take talk tell ten
test than thank thanks that that's the their them then there there's these they thing things think thirteen thirty this those
though thought three through time to today together told tomorrow tonight too took top toward towards tried try trying turn
twelve twenty twice two uh um under until up us use very wait want wanted was wasn't watch wave way we we'll we're week well
went were what what's wheel wheels when where which while who whole why will with without won't wonder work working world
would wrong yeah year years yes yesterday yet you you're your
""".split())

# Words that make a sentence a question about him, or the opposite of a command
_ABOUT = set("don't dont not never didn't didnt doesn't won't can't cannot shouldn't why did does if when how was were is has had should "
             "stop unless because".split())

_RULES = [(re.compile("^" + a), b) for a, b in (
    (r"tch", "C"), (r"sch", "x K"), (r"ch", "C"), (r"sh", "X"), (r"th", "T"), (r"ph", "F"), (r"wh", "W"), (r"ck", "K"), (r"qu", "K W"),
    (r"ng\b", "N"), (r"dge", "J"), (r"^kn", "N"), (r"wr", "R"), (r"igh", "a"), (r"tion", "X e N"), (r"x", "K S"),
    (r"(?:ie|ey|y|ee|ea)(?=s?$)", "i"), (r"(?:ee|ea|ie|ei)", "i"), (r"(?:ai|ay|ey)", "a"), (r"(?:oo|ou|ow|ew|ue)", "u"),
    (r"(?:oa|oe|au|aw|oi|oy)", "o"), (r"(?:er|ir|ur|or|ar)(?![aeiouy])", "e R"), (r"es$", "S"), (r"ed$", "e D"), (r"e$", ""),
    (r"c(?=[eiy])", "S"), (r"c", "K"), (r"q", "K"), (r"g(?=[eiy])", "J"), (r"y(?=[aeiou])", "Y"), (r"y", "i"),
    (r"([bdfghjklmnpqrstvwz])\1", None), (r"([aeiou])", None), (r"([bdfghjklmnprstvwz])", None), (r".", ""))]
_VOWELS = "aeiou"
_CLOSE = [("P", "B", .3), ("T", "D", .3), ("K", "G", .3), ("F", "V", .3), ("S", "Z", .2), ("X", "C", .4), ("C", "J", .3), ("X", "S", .4),
          ("M", "N", .4), ("P", "T", .5), ("T", "K", .5), ("P", "K", .5), ("B", "D", .5), ("D", "G", .5), ("B", "G", .5), ("W", "V", .5),
          ("L", "R", .6), ("W", "R", .6), ("W", "L", .6), ("W", "M", .5), ("B", "V", .5), ("F", "T", .6), ("S", "F", .5), ("S", "T", .7), ("X", "J", .5),
          ("Z", "J", .5), ("i", "e", .3), ("i", "a", .4), ("a", "e", .3), ("a", "o", .4), ("o", "u", .3), ("e", "o", .4), ("e", "u", .4)]
_COST = dict([((a, b), c) for a, b, c in _CLOSE] + [((b, a), c) for a, b, c in _CLOSE])


def sounds(word):
    out, rest, first = [], re.sub(r"[^a-z]", "", word.lower()), True
    while rest:
        for rule, to in _RULES:
            m = rule.match(rest)
            if not m or (not first and rule.pattern.startswith("^^")):
                continue
            if to is None:
                g = m.group(1)
                out.append(g if g in _VOWELS else g.upper())
            else:
                out += to.split()
            rest, first = rest[m.end():], False
            break
    return out


def difference(a, b):
    """0 for the same sound, up to 1."""
    a, b = sounds(a), sounds(b)
    if not a or not b:
        return 1.0
    gap = lambda s: 0.7 if s in "aeiouHYR" else 1.0
    row = [0.0]
    for y in b:
        row.append(row[-1] + gap(y))
    for x in a:
        new = [row[0] + gap(x)]
        for j, y in enumerate(b):
            sub = 0.0 if x == y else _COST.get((x, y), 0.5 if x in _VOWELS and y in _VOWELS else 1.0)
            new.append(min(row[j] + sub, row[j + 1] + gap(x), new[-1] + gap(y)))
        row = new
    return row[-1] / max(len(a), len(b))


def find(text, wake, taught=()):
    """Where the wake word is in a sentence: (words before, words after, exact) or None.

    The word itself or a taught mishearing counts first, then the closest sound."""
    words = text.split()
    names = [n.split() for n in [wake] + list(taught)]
    for i in range(len(words)):
        for n in names:
            if words[i:i + len(n)] == n:
                return words[:i], words[i + len(n):], True
    best, size, own = None, len(wake.split()), wake.split()
    for i in range(len(words)):
        for n in (size, size + 1):
            part = words[i:i + n]
            if len(part) < n or any(w in COMMON and w != own[k] for k, w in enumerate(part[:size])) or "[unk]" in part:
                continue
            d = difference("".join(part), wake) + 0.02 * (n - size)
            if d <= LIMIT and (best is None or d < best[0]):
                best = d, words[:i], words[i + n:]
    return (best[1], best[2], False) if best else None


# What people say to him with his name at the end. "hey" alone isn't one: it calls him, and the rest comes after it.
_HELLO = "|".join((
    "(?:hi|high|hello|howdy|greetings)(?: there| again)?", "hey (?:there|again)", "welcome (?:back|home)",
    "(?:good )?(?:morning|afternoon|evening)", "good (?:day|night)", "goodnight",
    "(?:good ?)?bye(?: bye| for now)?", "see you(?: later| soon| tomorrow| again)?",
    "how are you(?: doing)?(?: today)?", "how's it going", "what's up", "thanks(?: a lot)?", "thank you(?: (?:so|very) much)?",
    "merry christmas", "happy (?:new year|birthday|easter|halloween|thanksgiving)"))
_GREETING = re.compile(r"^(?:(?:oh|ah|uh|um|well|okay|ok|and|so|hey) )*((?:%s)(?: (?:and )?(?:%s))*)$" % (_HELLO, _HELLO))


def greeting(words):
    """The greeting if these words before his name are nothing else, or "": "hi" twisty, "good morning" twisty. Not "she said hi" twisty."""
    m = _GREETING.match(" ".join(words))
    return re.sub(r"^high\b", "hi", m.group(1)) if m else ""


def about_him(before):
    """True for "why did twisty ...", "don't let twisty ...": talk, not a command."""
    return any(w in _ABOUT for w in before)
