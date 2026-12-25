#!/usr/bin/env python3
"""
Turns plain language into robot motion plans.

parse() understands exact phrases and accepts a message only when it understood every
word of it, so nothing the operator said is silently ignored. Those run at once.

translate() handles other wording that looks like a motion request. The local language
model may only answer with phrases parse() accepts. Small models misread things, so the
operator has to confirm the result before anything moves.

A plan is a list of steps: {"forward", "turn", "left", "right": -1..1, "seconds", "say"}.

Python 3.6 compatible.
"""
import re

MAX_STEP_S = 10.0
MAX_PLAN_S = 30.0
DEFAULT_S = 1.0
ARM_POWER = 0.5

_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "a couple": 2, "a couple of": 2, "a few": 3, "half a": 0.5}
_N = r"(\d+(?:\.\d+)?|\.\d+|%s)" % "|".join(sorted(_NUM, key=len, reverse=True))

_NAME = r"(?:hey |ok |okay )?(?:twisty|robot)"
_LEAD = re.compile(r"^(?:(?:%s|please|okay|ok|now|hey|just|(?:can|could|would|will) you(?: please)?"
                   r"|(?:i want|i need|i'd like) you to|let's|go ahead and|try to)[, ]+)+" % _NAME)
_TAIL = re.compile(r"(?:[, ]+(?:please|now|twisty|robot|for me))+$")
_ASK = re.compile(r"^(?:%s[, ]+)?(?:please )?(?:can|could|would|will) you\b" % _NAME)

_ESTOP = re.compile(r"^(?:e[- ]?stop|emergency stop)$")
_HALT = re.compile(r"^(?:stop|halt|freeze|whoa)(?: (?:moving|driving|turning|the robot|right|it|everything"
                   r"|(?:your |the )?(?:wheels|arms)))?$")

_RESUME = re.compile(r"^(?:resume|continue|carry on|restart|start again|take (?:over|control)|you have control|you (?:can|may) (?:move|drive)(?: again)?|resume (?:control|moving|driving))$")

_DUR = re.compile(r"(?:\bfor )?(?:about )?(?<![\w.])%s ?(?:s|secs?|seconds?)\b" % _N)
_BRIEF = re.compile(r"\b(?:for )?(?:just )?a (?:little(?: bit)?|bit|moment|tiny bit)\b|\b(?:briefly|slightly)\b")
_PCT = re.compile(r"\b(?:at )?(\d+) ?(?:%|percent)(?: (?:speed|power))?(?!\w)")
_SPEEDS = (
    (re.compile(r"\b(?:at )?(?:full (?:speed|power)|top speed)\b|\b(?:fast|quickly)\b"), 1.0),
    (re.compile(r"\b(?:at )?half (?:speed|power)\b"), 0.5),
    (re.compile(r"\bvery slowly\b"), 0.2),
    (re.compile(r"\b(?:slowly|slow|gently|at low speed)\b"), 0.35),
)

_VERB = r"(?:drive|go|move|roll|run|head|spin|turn|creep|scoot)"
_WHEELS = r"(?:(?:your|the|his|her|its|their) (?:drive )?wheels|(?:the )?wheels|yourself|the (?:base|robot))"
_FWD = re.compile(r"^(?:%s(?: %s)? (?:straight )?(?:forwards?|ahead)|%s straight)$" % (_VERB, _WHEELS, _VERB))
_BACK = re.compile(r"^(?:%s(?: %s)? (?:straight )?(?:backwards?|back|in reverse)|back up|reverse)$" % (_VERB, _WHEELS))
_TURN = re.compile(r"^(?:turn|rotate|spin|pivot|go|steer|move)(?: %s)? (?:to (?:the|your) )?(left|right)$" % _WHEELS)
_WHEELS_ONLY = re.compile(r"^(?:move|spin|turn|run|roll) %s$" % _WHEELS)
_TEST = re.compile(r"^(?:test|check|exercise|try)(?: out)? %s$" % _WHEELS)
_ARM_L = re.compile(r"^(?:move|swing|run) (?:your |the )?left arm (?:to (?:the|your) )?(left|right)$")
_ARM_R = re.compile(r"^(?:move|run) (?:your |the )?right arm (up|down)$")
_WAIT = re.compile(r"^(?:wait|pause|hold still)$")
_END = re.compile(r"^(?:stop|halt)$")

_SPLIT = re.compile(r"\s*(?:[,;]|\.(?!\d)|\band then\b|\bthen\b|\band\b)\s*")
_CONDITION = re.compile(r"\b(?:if|unless|until|till|when|while|before|after|once|as soon as|as long as)\b")
_NEGATED = re.compile(r"\b(?:don'?t|do not|never|without|not|stop)\b")
_MEASURE = re.compile(r"(?:\b%s ?(?:feet|foot|ft|inch(?:es)?|in|meters?|metres?|m|cm|yards?|degrees?|deg|turns?|times)\b"
                      r"|\d ?°|\b(?:all the way )?around\b|\bin a circle\b)" % _N)
_MOTION = re.compile(r"^(?:(?:drive|move|roll|reverse|rotate|spin|pivot|creep|scoot|inch|nudge|steer|advance|veer"
                     r"|swing|wiggle)\b|back (?:up|off|away)\b"
                     r"|(?:go|head|turn)(?: \w+){0,2} (?:forwards?|ahead|straight|back(?:wards?)?|left|right|around)\b"
                     r"|(?:raise|lower|lift|turn|test) (?:your|the|his|her|its|their) (?:left |right )?(?:arms?|wheels)\b)")

CANT_MEASURE = ("I can't measure distance or angle, because the base doesn't report them. "
                "Give me a time instead, like \"drive forward for 2 seconds\".")
CANT_CONDITION = ("I can't check conditions while moving yet, so I didn't move. "
                  "Give me a plain command, like \"drive forward for 2 seconds\".")
EXAMPLE = "Try something like \"drive forward slowly for 2 seconds, then turn left\"."


def _clean(text):
    text = str(text or "").lower().replace(u"\u2019", "'")
    return re.sub(r"\s+", " ", text).strip()


def _number(word):
    return float(_NUM[word]) if word in _NUM else float(word)


def _step(say, seconds, forward=0.0, turn=0.0, left=None, right=None):
    return {"say": say, "seconds": seconds, "forward": forward, "turn": turn, "left": left, "right": right}


def _take(regex, text):
    """Remove the first match. Returns (match or None, remaining text)."""
    m = regex.search(text)
    if m:
        text = re.sub(r"\s+", " ", text[:m.start()] + " " + text[m.end():]).strip()
    return m, text


def _clause(text):
    """One clause to steps. None if any word of it is not understood."""
    m, text = _take(_DUR, text)
    seconds = _number(m.group(1)) if m else None
    if seconds is None:
        m, text = _take(_BRIEF, text)
        seconds = 0.5 if m else None
    speed = None
    m, text = _take(_PCT, text)
    if m:
        speed = int(m.group(1)) / 100.0
    else:
        for regex, value in _SPEEDS:
            m, text = _take(regex, text)
            if m:
                speed = value
                break
    text = text.strip(" ,")
    if _END.match(text):
        return [] if seconds is None and speed is None else None
    if seconds is None:
        seconds = DEFAULT_S
    if _WAIT.match(text):
        return [_step("wait", seconds)] if speed is None else None
    v = 1.0 if speed is None else speed
    how = "" if speed is None else " at %d%%" % round(v * 100)
    if _FWD.match(text) or _WHEELS_ONLY.match(text):
        return [_step("drive forward" + how, seconds, forward=v)]
    if _BACK.match(text):
        return [_step("back up" + how, seconds, forward=-v)]
    m = _TURN.match(text)
    if m:
        return [_step("turn %s%s" % (m.group(1), how), seconds, turn=-v if m.group(1) == "left" else v)]
    if _TEST.match(text):
        out = []
        for say, f, t in (("drive forward", v, 0.0), ("back up", -v, 0.0), ("turn left", 0.0, -v), ("turn right", 0.0, v)):
            out += [_step(say + how, seconds, f, t), _step("wait", 0.5)]
        return out[:-1]
    a = ARM_POWER if speed is None else speed
    how = " at %d%%" % round(a * 100)
    m = _ARM_L.match(text)
    if m:
        return [_step("move the left arm %s%s" % (m.group(1), how), seconds, left=a if m.group(1) == "right" else -a)]
    m = _ARM_R.match(text)
    if m:
        return [_step("move the right arm %s%s" % (m.group(1), how), seconds, right=a if m.group(1) == "up" else -a)]
    return None


def _plan(text):
    """Steps for a whole message, or None."""
    steps, ended = [], False
    for part in _SPLIT.split(text):
        if not part:
            continue
        got = None if ended else _clause(_TAIL.sub("", _LEAD.sub("", part)))
        if got is None:
            return None
        ended = not got
        steps += got
    return steps or None


def _check(steps):
    """Why this plan cannot run, or None."""
    for s in steps:
        if not 0 < s["seconds"] <= MAX_STEP_S:
            return "Each step can last at most %g seconds. I didn't move." % MAX_STEP_S
        if not all(0 < abs(v) <= 1 for v in (s["forward"], s["turn"], s["left"], s["right"]) if v):
            return "Speed must be 1 to 100%. I didn't move."
    if sum(s["seconds"] for s in steps) > MAX_PLAN_S:
        return "A plan can last at most %g seconds in total. I didn't move." % MAX_PLAN_S
    if not any(s["forward"] or s["turn"] or s["left"] or s["right"] for s in steps):
        return "That has no movement in it."
    return None


def describe(steps):
    out = []
    for s in steps:
        out.append("%s for %g s" % (s["say"], s["seconds"]))
    text = ", then ".join(out)
    return text[:1].upper() + text[1:]


def parse(text):
    """Returns None for anything that is not a robot command, or a dict with "cmd":
    "estop", "halt", "resume", "plan" (with "steps"), "refuse" (with "why"), or
    "ask" for a motion request in words only translate() might understand.
    """
    text = _clean(text)
    if not text or text.startswith("/"):
        return None
    if "?" in text:
        if not _ASK.match(text) or not text.endswith("?"):
            return None
    text = text.rstrip(".!? ")
    core = _TAIL.sub("", _LEAD.sub("", text)).strip()
    if _ESTOP.match(core):
        return {"cmd": "estop"}
    if _HALT.match(core):
        return {"cmd": "halt"}
    if _RESUME.match(core):
        return {"cmd": "resume"}
    steps = _plan(core)
    if steps:
        why = _check(steps)
        return {"cmd": "refuse", "why": why} if why else {"cmd": "plan", "steps": steps}
    if not _MOTION.match(core):
        return None
    if _CONDITION.search(core):
        return {"cmd": "refuse", "why": CANT_CONDITION}
    if _MEASURE.search(core):
        return {"cmd": "refuse", "why": CANT_MEASURE}
    if _NEGATED.search(core):
        return {"cmd": "refuse", "why": "I'm not sure what you want me to do, so I didn't move. " + EXAMPLE}
    return {"cmd": "ask", "text": core}


# ----------------------------------------------------------------- local language model

GRAMMAR = r'''root ::= "none" | step (", then " step)? (", then " step)? (", then " step)?
step ::= move speed? time | arm speed? time | "wait" time
move ::= "drive forward" | "drive backward" | "turn left" | "turn right"
arm ::= "move left arm left" | "move left arm right" | "move right arm up" | "move right arm down"
speed ::= " at 25%" | " at 50%" | " at 75%" | " at 100%"
time ::= " for " ("0.5" | "1" | "2" | "3" | "4" | "5") " seconds"
'''

_SYSTEM = ("Rewrite the user's request as robot commands. Use only these: drive forward, drive backward, "
           "turn left, turn right, move left arm left, move left arm right, move right arm up, "
           "move right arm down, wait. Each ends with a time, such as: for 1 seconds. "
           "Join them with: , then. If the request is not one of these movements, answer: none")
_SHOTS = (
    ("scoot ahead a touch and swing left", "drive forward for 0.5 seconds, then turn left for 1 seconds"),
    ("roll toward the couch", "none"),
    ("creep backwards real slow", "drive backward at 25% for 1 seconds"),
    ("move the chair", "none"),
    ("rotate a bit to your right then back off", "turn right for 0.5 seconds, then drive backward for 1 seconds"),
)


def translate(text, chat):
    """Ask the model. chat(messages, grammar) returns its reply. Returns steps or None."""
    messages = [{"role": "system", "content": _SYSTEM}]
    for q, a in _SHOTS:
        messages += [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    messages.append({"role": "user", "content": text})
    reply = _clean(chat(messages, GRAMMAR)).rstrip(". ")
    steps = _plan(reply)
    return None if not steps or _check(steps) else steps


_YES = re.compile(r"^(?:go|go ahead|yes|yep|yeah|do it|confirm|run it)$")
_NO = re.compile(r"^(?:no|nope|cancel|never ?mind|don'?t)$")


def answer(text):
    """True for "go", False for "cancel", None for anything else."""
    core = _TAIL.sub("", _clean(text).rstrip(".! ")).strip()
    return True if _YES.match(core) else False if _NO.match(core) else None
