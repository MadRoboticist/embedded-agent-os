#!/usr/bin/env python3
"""
Turns plain language into robot motion plans.

parse() understands exact phrases and accepts a message only when it understood every
word of it, so nothing the operator said is silently ignored. Those run at once.

translate() handles other wording that looks like a motion request. The local language
model may only answer with phrases parse() accepts. Small models misread things, so the
operator has to confirm the result before anything moves.

A plan is a list of steps: {"forward", "turn", "left", "right": -1..1, "seconds", "say", "dial", "creep"}.
Two things decide how fast he goes, as on his joystick. A percentage ("at 25%", "with 25% stick", "slowly") is how far the stick is pushed: that part of
the top speed which the speed setting allows. dial is the speed setting, 0 to 14 ("at speed 3"), or None to use the operator's.
creep is "creep" when neither is named or for "slowly", "ultra" for "very slowly", else None: then the wheels get what creep.py found, at speed setting 0.

Python 3.6 compatible.
"""
import json
import os
import re

MAX_STEP_S = 10.0
MAX_PLAN_S = 30.0
DEFAULT_S = 1.0
ARM_POWER = [0.5]      # up, used when no power is named; follows the slider
ARM_DOWN = [0.3]       # the same for down, where the weight of the arm helps

_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
        "eight": 8, "nine": 9, "ten": 10, "a couple": 2, "a couple of": 2, "a few": 3, "half a": 0.5}
_N = r"(\d+(?:\.\d+)?|\.\d+|%s)" % "|".join(sorted(_NUM, key=len, reverse=True))

_NAME = r"(?:hey |ok |okay )?(?:twisty|robot)"
_LEAD = re.compile(r"^(?:(?:%s|please|okay|ok|now|hey|just|(?:can|could|would|will) you(?: please)?"
                   r"|(?:i want|i need|i'd like) you to|let's|go ahead and|try to)[, ]+)+" % _NAME)
_TAIL = re.compile(r"(?:(?<!\bthe)[, ]+(?:please|now|twisty|robot|for me))+$")      # "restart the robot" is not "restart the"
_ASK = re.compile(r"^(?:%s[, ]+)?(?:please )?(?:can|could|would|will) you\b" % _NAME)

_ESTOP = re.compile(r"^emergency stop$")
_CLEAR = re.compile(r"^all clear$")       # the words "emergency stop" only ever stop
_HALT = re.compile(r"^stop$")             # these two and no other words: the operator wants it so. By voice "stop" needs his name, see speech.py

_RESUME = re.compile(r"^(?:resume|continue|carry on|start again|you (?:can|may) (?:move|drive)(?: again)?|resume (?:control|moving|driving))$")

# Control of the base. Not called "arm", because he has arms.
_OF = r"(?: of (?:yourself|the (?:robot|base|wheels)))?"
_TAKE = re.compile(r"^(?:take (?:over|(?:back )?control%s)|you have control)$" % _OF)
_GIVE = re.compile(r"^(?:release(?: (?:control%s|the (?:base|robot)|yourself))?|give up control%s)$" % (_OF, _OF))

TAKE = ["take control"]     # what the operator chose to say for it; the words above work too

_SET_ARMS = re.compile(r"^(?:set|change) (?:your |the )?arms?(?: (up|down))? (?:power|speed)(?: (up|down))? to (\d+) ?(?:%|percent)?$")
_SET_SPEED = re.compile(r"^(?:set|change) (?:your |the )?(?:driving |wheel )?speed to (.+)$|^(?:use|go to) speed (\d+)$")
_FASTER = re.compile(r"^(?:(?:go|drive|move) )?(?:a (?:little|bit) )?(faster|slower)$|^(speed up|slow down)(?: a (?:little|bit))?$")

_DUR = re.compile(r"(?:\bfor )?(?:about )?(?<![\w.])%s(?:(?<=\d) ?| )(?:s|secs?|seconds?)\b" % _N)
_BRIEF = re.compile(r"\b(?:for )?(?:just )?a (?:little(?: bit)?|bit|moment|tiny bit)\b|\b(?:briefly|slightly)\b")
_STICK = re.compile(r"\b(?:(?:with|at) )?(?:(\d+) ?(?:%|percent)|(half)|(full)) (?:of the )?stick\b")       # how far it is pushed; the speed setting stays
_DIAL = re.compile(r"\b(?:(?:at|on|in|with|using) )?(?:the )?speed(?: setting| dial| level)? (?:of )?(\d+|%s)(?! ?(?:%%|percent))\b" % "|".join("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen".split()[::-1]))
_CREEPING = re.compile(r"\b(?:at|in|on|using) (?:your )?(ultra[- ]?)?creep(?: mode| speed)?\b|\b(ultra[- ]?)?creep mode\b")
_PCT = re.compile(r"\b(?:at )?(\d+) ?(?:%|percent)(?: (?:speed|power))?(?!\w)")
_SPEEDS = (
    (re.compile(r"\b(?:at )?(?:full (?:speed|power)|(?:top|max(?:imum)?) speed)\b|\bas fast as you can\b|\b(?:fast|quickly)\b"), 1.0),
    (re.compile(r"\b(?:at )?three[- ]quarters? (?:speed|power)\b"), 0.75),
    (re.compile(r"\b(?:at )?half (?:speed|power)\b"), 0.5),
    (re.compile(r"\b(?:at )?(?:a )?quarter (?:speed|power)\b"), 0.25),
    (re.compile(r"\bvery slowly\b"), 0.2),
    (re.compile(r"\b(?:slowly|slow|gently|at (?:low|slow) speed)\b"), 0.35),
)

_VERB = r"(?:drive|go|move|roll|run|head|spin|turn|creep|scoot)"
_WHEELS = r"(?:(?:your|the|his|her|its|their) (?:drive )?wheels|(?:the )?wheels|yourself|the (?:base|robot))"
_FWD = re.compile(r"^(?:%s(?: %s)? (?:straight )?(?:forwards?|ahead)|%s straight)$" % (_VERB, _WHEELS, _VERB))
_BACK = re.compile(r"^(?:%s(?: %s)? (?:straight )?(?:backwards?|back|in reverse)|back up|reverse)$" % (_VERB, _WHEELS))
_TURN = re.compile(r"^(?:turn|rotate|spin|pivot|go|steer|move)(?: %s)? (?:to (?:the|your) )?(left|right)$" % _WHEELS)
_BEAR = re.compile(r" (?:and )?(?:bearing|veering|curving|steering) (?:to (?:the|your) )?(left|right)$")
_CURVE = re.compile(r"^(?:bear|veer|curve) (?:to (?:the|your) )?(left|right)$")
BEARING = 0.4           # sideways for each forward
_WHEELS_ONLY = re.compile(r"^(?:move|spin|turn|run|roll) %s$" % _WHEELS)
_TEST = re.compile(r"^(?:test|check|exercise|try)(?: out)? %s$" % _WHEELS)
_WHICH = r"(?:(?:your|the|my|his|her|its|their|both|both your|both of your) )?(?:(left|right) )?arms?(?: motors?)?"
LEFT_ARM_UP = -1.0      # the left arm goes up with the Xbox right stick to the left
_ARM_UP = r"up|upwards?|right|forwards?|out"
_ARM_DOWN = r"down|downwards?|left|back|backwards?|in"
_ARM_GO = re.compile(r"^(?:move|swing|run|put|bring|raise|lift|lower|drop|turn) %s (?:to (?:the|your) )?(?:(%s)|(%s))$"
                     % (_WHICH, _ARM_UP, _ARM_DOWN))
_ARM_RAISE = re.compile(r"^(?:raise|lift|extend) (?:up )?%s$" % _WHICH)
_ARM_LOWER = re.compile(r"^(?:lower|drop|retract|put down) %s$" % _WHICH)
_ARM_TEST = re.compile(r"^(?:test|check|exercise|try|move|run|wave|wiggle|use)(?: out)? %s$" % _WHICH)
_WAIT = re.compile(r"^(?:wait|pause|hold still)$")
_END = re.compile(r"^stop$")

_SPLIT = re.compile(r"\s*(?:[,;]|\.(?!\d)|\band then\b|\bthen\b|\band\b)\s*")
_CONDITION = re.compile(r"\b(?:if|unless|until|till|when|while|before|after|once|as soon as|as long as)\b")
_NEGATED = re.compile(r"\b(?:don'?t|do not|never|without|not|stop)\b")
_MEASURE = re.compile(r"(?:\b%s(?:(?<=\d) ?| )(?:feet|foot|ft|inch(?:es)?|in|meters?|metres?|m|cm|yards?|degrees?|deg|turns?|times)\b"
                      r"|\d ?°|\b(?:all the way )?around\b|\bin a circle\b)" % _N)
_MOTION = re.compile(r"^(?:(?:drive|move|roll|reverse|rotate|spin|pivot|creep|scoot|inch|nudge|steer|advance|veer"
                     r"|swing|wiggle|raise|lower|lift|wave|extend|retract)\b|back (?:up|off|away)\b"
                     r"|(?:go|head|turn)(?: \w+){0,2} (?:forwards?|ahead|straight|back(?:wards?)?|left|right|around)\b"
                     r"|(?:raise|lower|lift|turn|test) (?:your|the|his|her|its|their) (?:left |right )?(?:arms?|wheels)\b)")

_SAYS_STOP = re.compile(r"\b(?:e[- ]?stop|emergency stop)(?: button)?(?: is| has been|'s| was)?(?P<no> not| no longer|n't)?(?: currently| now| still| already)?(?: been)? "
                        r"(?P<how>active|activated|on|engaged|set|latched|pressed|triggered|off|inactive|clear|cleared|released)\b", re.I)


def says_estop(text):
    """Whether this answer claims that the E-stop is on (True) or off (False), or None."""
    m = _SAYS_STOP.search(text or "")
    if m is None or re.search(r"\b(?:if|when|once|until|unless|while)\b[^.!?]*$", text[:m.start()], re.I):
        return None
    return (m.group("how").lower() in ("active", "activated", "on", "engaged", "set", "latched", "pressed", "triggered")) != bool(m.group("no"))


CANT_MEASURE = ("I can't measure distance or angle, because the base doesn't report them. "
                "Give me a time instead, like \"drive forward for 2 seconds\".")
CANT_CONDITION = ("The only condition I can watch for while I move is seeing something, so I didn't move. "
                  "Say it like \"turn right until you see a chair\" or \"drive forward until you see a person\".")
_THING = r"(?P<thing>(?:(?:a|an|the|my|your|some|any) )?[a-z][a-z' -]{0,38}?[a-z])"
_SEE = r"(?:(?:can )?(?:see|spot|find|notice|detect)|(?:are|re) (?:looking at|facing)|face)"
_UNTIL = re.compile(r"^(?P<move>.+?),? (?:until|till|til) (?:you |you'|he |it )?%s %s$" % (_SEE, _THING))
_STOP_WHEN = re.compile(r"^(?P<move>.+?),? (?:and |then |and then )?stop (?:when|once|if|as soon as) (?:you |you'|he )?%s %s$" % (_SEE, _THING))
_LOOK_FOR = re.compile(r"^(?:(?:turn|spin|rotate) (?:around )?(?:and|to) )?(?:look|search) (?:around )?for %s$" % _THING)
_AROUND = re.compile(r"^(?:turn|spin|rotate|look)(?: around)?$")


def _until(core):
    """"turn right until you see a chair" -> the command, or None"""
    core = re.sub(r",? (?:and |then |and then )?stop$", "", core)
    m = _LOOK_FOR.match(core)
    move = "turn right" if m else None
    if m is None:
        m = _UNTIL.match(core) or _STOP_WHEN.match(core)
        if m is None:
            return None
        move = "turn right" if _AROUND.match(m.group("move")) else m.group("move")
    thing = m.group("thing")
    if re.search(r"\b(?:and|or|then|not|no|with|if|while|on|in|near|is|are|that)\b", thing):
        return None                     # more than one thing, or more about it than a detector can tell
    steps = _plan(move)
    if not steps or len(steps) != 1 or steps[0]["left"] is not None or steps[0]["right"] is not None or not (steps[0]["forward"] or steps[0]["turn"]) or _DUR.search(move):
        return None
    s = steps[0]
    if s["dial"] is not None:
        return {"cmd": "refuse", "why": "For that I use the speed that is set, so I didn't move. Say \"set your speed to %d\" first." % s["dial"]}
    if s["forward"] < 0:
        return {"cmd": "refuse", "why": "I only look for things ahead of me, so I didn't back up. I can turn or drive forward until I see something."}
    if s["forward"] and s["turn"]:
        return None
    return {"cmd": "until", "do": "forward" if s["forward"] else "left" if s["turn"] < 0 else "right", "see": thing, "speed": s["creep"] or max(abs(s["forward"]), abs(s["turn"])), "asked": move != "turn right" or not _LOOK_FOR.match(core)}
EXAMPLE = "Try something like \"drive forward slowly for 2 seconds, then turn left\"."


_ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
_TENS = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_WORDS = re.compile(r"\b(?:(%s)(?:[- ](%s))?|(%s)|(?:a|one) (hundred)) ?(?=%%|percent\b|per cent\b)" % ("|".join(_TENS), "|".join(_ONES[1:10]), "|".join(sorted(_ONES, key=len, reverse=True))))


def _percent(m):
    if m.group(4):
        return "100 "
    if m.group(3):
        return "%d " % _ONES.index(m.group(3))
    return "%d " % (20 + 10 * _TENS.index(m.group(1)) + (_ONES.index(m.group(2)) if m.group(2) else 0))


def _clean(text):
    text = str(text or "").lower().replace(u"\u2019", "'")
    text = _WORDS.sub(_percent, text).replace("per cent", "percent")       # speech comes in words
    return re.sub(r"\s+", " ", text).strip()


def _core(text):
    return _TAIL.sub("", _LEAD.sub("", text)).strip()


def take_phrase(text):
    """(phrase, "") if text can be the phrase that gives him control, else (None, why not)."""
    text = " ".join(re.sub(r"[^a-z' ]", " ", _clean(text)).split())
    core = _core(text)
    if len(core) < 3 or len(text) > 30 or len(text.split()) > 4:
        return None, "The phrase must be 1 to 4 words, 3 to 30 letters."
    if _TAKE.match(core):
        return text, ""
    if parse(text + " ") is not None and core != _core(TAKE[0]) or answer(core) is not None \
            or re.search(r"\b(?:stop|halt|freeze|whoa|cancel|never ?mind)\b", text):
        return None, "\"%s\" already means something else to him. Choose another phrase." % text
    return text, ""


def _number(word):
    return float(_NUM[word]) if word in _NUM else float(word)


def _step(say, seconds, forward=0.0, turn=0.0, left=None, right=None, dial=None, creep=None):
    return {"say": say, "seconds": seconds, "dial": dial, "creep": creep, "forward": forward, "turn": turn, "left": left, "right": right}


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
    speed, stick, dial, creep = None, None, None, None
    m, text = _take(_CREEPING, text)
    if m:
        creep = "ultra" if m.group(1) or m.group(2) else "creep"
    m, text = _take(_DIAL, text)
    if m:
        dial = _ONES.index(m.group(1)) if m.group(1) in _ONES else int(m.group(1))
    m, text = _take(_STICK, text)
    if m:
        stick = int(m.group(1)) / 100.0 if m.group(1) else 0.5 if m.group(2) else 1.0
    m, text = _take(_PCT, text)
    if m:
        speed = int(m.group(1)) / 100.0
        if creep:
            return None                 # two different answers to how fast
    else:
        for regex, value in _SPEEDS:
            m, text = _take(regex, text)
            if m:
                speed = value
                creep = creep or {0.2: "ultra", 0.35: "creep"}.get(value)          # slowly. For the arms it is a part of their power
                break
    text = text.strip(" ,")
    if _END.match(text):
        return [] if seconds is None and speed is None and dial is None and creep is None else None
    if seconds is None:
        seconds = DEFAULT_S
    if _WAIT.match(text):
        return [_step("wait", seconds)] if speed is None and stick is None and dial is None else None
    asked = creep
    if creep:
        if stick is not None or dial is not None or speed not in (None, 0.2, 0.35):
            return None                 # two different answers to how fast
        push, how = 1.0, " at ultra creep" if creep == "ultra" else " at creep"
    elif stick is not None and speed is not None:
        return None                     # both say how far to push it
    else:
        push = stick if stick is not None else speed if speed is not None else 1.0
        how = ("" if stick is None and speed is None else " with %d%% stick" % round(push * 100)) + ("" if dial is None else " at speed %d" % dial)
        if not how:
            creep, how = "creep", " at creep"
    m = _CURVE.match(text)
    if m:
        text = "drive forward bearing " + m.group(1)
    m, text = _take(_BEAR, text)
    side = 0.0 if not m else -BEARING * push if m.group(1) == "left" else BEARING * push
    bearing = " bearing " + m.group(1) if m else ""
    if _FWD.match(text) or _WHEELS_ONLY.match(text) and not bearing:
        return [_step("drive forward" + bearing + how, seconds, forward=push, turn=side, dial=dial, creep=creep)]
    if _BACK.match(text):
        return [_step("back up" + bearing + how, seconds, forward=-push, turn=side, dial=dial, creep=creep)]
    if bearing:
        return None
    m = _TURN.match(text)
    if m:
        return [_step("turn %s%s" % (m.group(1), how), seconds, turn=-push if m.group(1) == "left" else push,
                      dial=dial, creep=creep)]
    if stick is not None:
        return None                     # of the wheels, not of the arms
    if _TEST.match(text):
        out = []
        for say, f, t in (("drive forward", 1.0, 0.0), ("back up", -1.0, 0.0), ("turn left", 0.0, -1.0),
                          ("turn right", 0.0, 1.0)):
            out += [_step(say + how, seconds, f * push, t * push, dial=dial, creep=creep), _step("wait", 0.5)]
        return out[:-1]
    if dial is not None or asked and speed is None:
        return None
    for regex in (_ARM_GO, _ARM_RAISE, _ARM_LOWER):
        m = regex.match(text)
        if m:
            up = bool(m.group(2)) if regex is _ARM_GO else regex is _ARM_RAISE
            word = (m.group(2) or m.group(3)) if regex is _ARM_GO else "up" if up else "down"
            return [_arm(m.group(1), word, up, speed, seconds)]
    m = _ARM_TEST.match(text)
    if m:
        out = []
        for side in ([m.group(1)] if m.group(1) else ["left", "right"]):
            out += [_arm(side, "up", True, speed, seconds), _step("wait", 0.5), _arm(side, "down", False, speed, seconds), _step("wait", 0.5)]
        return out[:-1]
    return None


def arm_power(up, speed=None):
    """The power for that direction, unless one is named."""
    return speed if speed is not None else (ARM_POWER if up else ARM_DOWN)[0]


def _arm(side, word, up, speed, seconds):
    """side is "left", "right" or None for both. up: up, or the stick to the right.
    The words left and right mean the stick, which moves the left arm sideways on the Xbox."""
    sideways = word in ("left", "right")
    right = arm_power(up, speed) * (1 if up else -1)
    left = arm_power(not up, speed) * (1 if up else -1) if sideways else right * LEFT_ARM_UP
    power = left if side == "left" else right
    return _step("move %s %s at %d%%" % ("the %s arm" % side if side else "both arms", word, round(abs(power) * 100)),
                 seconds, left=left if side != "right" else None, right=right if side != "left" else None)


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
        if not all(abs(v) <= 1 for v in (s["forward"], s["turn"], s["left"], s["right"]) if v):
            return "The stick goes from 1 to 100%. I didn't move."
        if s["dial"] is not None and not 0 <= s["dial"] <= 14:
            return "The speed setting goes from 0 to 14. I didn't move."
    if sum(s["seconds"] for s in steps) > MAX_PLAN_S:
        return "A plan can last at most %g seconds in total. I didn't move." % MAX_PLAN_S
    if not any(s["forward"] or s["turn"] or s["left"] or s["right"] for s in steps):
        return "That has no movement in it."
    return None


def _speed(text):
    m = re.match(r"^(\d+) ?(%|percent)?$", text)
    if m:
        n = int(m.group(1))
        if m.group(2) and n <= 100:
            return {"cmd": "speed", "to": n / 100.0}
        if not m.group(2) and n <= 14:
            return {"cmd": "speed", "dial": n}
    for word, v in (("full", 1.0), ("max", 1.0), ("maximum", 1.0), ("half", 0.5), ("low", 0.35), ("slow", 0.35)):
        if text == word:
            return {"cmd": "speed", "to": v}
    return {"cmd": "refuse", "why": "Speed goes from 0 to 14, or use a percentage, like \"set your speed to 50%\"."}


def describe(steps):
    out = []
    for s in steps:
        out.append("%s for %g s" % (s["say"], s["seconds"]))
    text = ", then ".join(out)
    return text[:1].upper() + text[1:]


# All that is understood word by word, without the language model, wherever that happens. A row is what to say, what it does, and other ways to say the
# same. "typed" and "spoken" on a group: it only works that way. test_commands.py tries every one of them, so a new command belongs in here, too.
HELP = [
    {"title": "Stopping", "note": "By voice only two things stop him: his name with \"stop\" right after it, and \"emergency stop\". Also in chat mode. A typed message that begins with \"stop\" stops him first, then he does the rest of it.", "rows": [
        ["stop", "Ends what he is doing. If the joystick or Xbox is moving him, it sets the E-stop"],
        ["emergency stop", "Latches the E-stop. Works without his name"],
        ["all clear", "Clears an E-stop, if no Xbox is connected. He does not take control"]]},
    {"title": "Control", "rows": [
        ["TAKE", "Gives him control of the base. Also clears an E-stop, if no Xbox is connected", ["take over", "take back control", "you have control"]],
        ["release control", "He gives it up", ["release", "give up control", "release the base"]],
        ["resume", "He may move again after you interrupted him on the web page", ["continue", "carry on", "start again", "you can move again"]]]},
    {"title": "Driving", "note": "A step lasts 1 second unless you say how long, at most 10. Together at most 30. Join steps with \"then\".", "rows": [
        ["drive forward", "", ["go forward", "move ahead", "go straight"]],
        ["back up", "", ["reverse", "drive backward", "go back"]],
        ["turn left", "Or right", ["spin left", "rotate left", "go to the left"]],
        ["drive forward for 2 seconds", "", ["drive forward for two seconds"]],
        ["drive forward for a moment", "Half a second", ["drive forward a little", "drive forward briefly"]],
        ["drive forward bearing left", "A curve", ["bear left", "veer left"]],
        ["drive forward, then wait for 2 seconds, then turn right", "Several steps", ["drive forward and then pause for 2 seconds and turn right"]],
        ["test your wheels", "Each direction for a second", ["check your wheels"]]]},
    {"title": "How fast", "note": "Without a speed he creeps: as fast as his cameras still see clearly.", "rows": [
        ["back up slowly", "At creep", ["back up at creep speed", "back up gently"]],
        ["turn right very slowly", "At ultra creep, the slowest that moves him", ["turn right at ultra creep"]],
        ["drive forward at 50%", "How far the stick is pushed: that part of the top speed at his speed setting", ["drive forward at half speed", "drive forward with half stick"]],
        ["drive forward at full speed", "", ["drive forward fast", "drive forward as fast as you can"]],
        ["turn right at 25% at speed 0", "With another speed setting, 0 to 14, for this move only", ["turn right with 25% stick at speed zero"]],
        ["set your speed to 8", "The speed setting, 0 to 14", ["use speed 8", "go to speed 8"]],
        ["set your speed to 50%", "Also \"full\" or \"slow\"", ["set your speed to half"]],
        ["faster", "3 steps up", ["speed up", "go a little faster"]],
        ["slower", "3 steps down", ["slow down", "go a bit slower"]],
        ["find your creep speeds", "He tries how slowly he can turn, and how fast with clear pictures", ["test your creep speeds", "learn to creep"]],
        ["set your creep speed to 30%", "By hand, for all directions"],
        ["set your ultra creep speed to 25%", "By hand, for all directions"],
        ["set your creep speed for turning to 30%", "Also \"forward\" or \"backward\"", ["set your creep speed when turning to 30%"]]]},
    {"title": "Driving until he sees something", "note": "Things his object detector knows, such as a person, chair, car, motorcycle or dog, and what you taught it. He stops, looks again to be sure, and tells you. At most once around, or 20 seconds ahead.", "rows": [
        ["turn right until you see a motorcycle", "", ["turn right and stop when you see a motorcycle"]],
        ["drive forward until you see a person", "Also stops where something is in the way", ["drive forward and stop as soon as you see a person"]],
        ["look for a dog", "Turns right until he sees one", ["search for a dog", "turn around and look for a dog"]]]},
    {"title": "Going to a place", "rows": [
        ["go to the couch", "To a thing on his map. He shows the way on the Map tab and waits for \"go\"", ["drive to the couch", "come over to the couch", "head towards the couch"]]]},
    {"title": "Arms", "rows": [
        ["raise your left arm", "Or right. Without a side it is both", ["lift your left arm", "move your left arm up"]],
        ["lower both arms", "", ["put down your arms", "drop your arms"]],
        ["move your right arm down for 2 seconds", "", ["lower your right arm for 2 seconds"]],
        ["raise your right arm at 40%", "With that much power, this time", ["lift your right arm at 40 percent"]],
        ["wave your right arm", "Up, then down", ["wiggle your right arm", "test your right arm"]],
        ["test your arms", "One after the other, up and down", ["check your arms"]],
        ["set your arm power to 50%", "Up and down, 10 to 100%", ["set your arm speed to 50%"]],
        ["set your arm up speed to 50%", "Only up"],
        ["set your arm down speed to 30%", "Only down, where the weight of the arm helps"]]},
    {"title": "Making his map", "rows": [
        ["look around", "Turns once around very slowly and takes photos for his map", ["map this room", "scan the garage", "turn around and take pictures", "do a full circle"]],
        ["explore", "Only in Sim so far: drives around by himself, wherever he hasn't looked yet, and takes photos for his map", ["explore the garage", "drive around and make a map", "map the whole room"]]]},
    {"title": "What is on his map", "note": "The Map tab shows it. What you tell him counts more than what he sees.", "rows": [
        ["what's around you", "Tells what is on his map", ["what is near you", "describe your surroundings", "what do you know about this room"]],
        ["where is the couch", "Tells where he believes it is", ["how far away is the couch"]],
        ["the couch is 6 feet away on your left", "Corrects the place", ["the couch is about 6 feet to your left"]],
        ["there is a box 3 feet ahead", "Adds it", ["there's a box three feet in front of you"]],
        ["that's not a table, it's a desk", "Corrects the name", ["the table is actually a desk"]],
        ["there is no chair", "Takes it off his map", ["forget the chair", "remove the chair from your map"]]]},
    {"title": "Room around him", "note": "From what he measured. If he measured nothing there, he looks with a camera or says so.", "rows": [
        ["is there anything behind you", "Also \"ahead of you\", \"on your left\" or \"on your right\"", ["is it clear behind you", "how much room do you have behind you"]],
        ["is the way clear", "Ahead of him", ["is the path free"]]]},
    {"title": "People", "note": "Needs face recognition, on the People tab.", "rows": [
        ["who am I", "", ["what's my name", "do you recognize me"]],
        ["who is there", "Whoever he sees now", ["who do you see", "who is this"]],
        ["who is behind you", "With the back camera", ["is there someone behind you"]],
        ["my name is Anna", "He learns your face", ["call me Anna"]]]},
    {"title": "Following somebody", "note": "For now he only watches and shows it under the picture: he doesn't drive after anybody yet. If he isn't sure who you are he asks in the chat, with photos. Answer \"yes\", \"no\", \"the one on the left\", or tap.", "rows": [
        ["follow me", "He keeps his eyes on you, and tells how far away you are and how sure he is", ["start following me", "can you follow me"]],
        ["who are you following", "", ["how far away am I", "can you still see me"]],
        ["stop following me", "Also \"stop\"", ["stop following", "don't follow me any more"]]]},
    {"title": "His sensors and what is attached", "rows": [
        ["what sensors do you have", "All of them, and whether they work", ["which cameras do you have"]],
        ["what's attached to you", "His tow post. He needs more room with it"],
        ["your tow post is on", "", ["I attached your tow post"]],
        ["your tow post is off", "", ["I took off your tow post"]]]},
    {"title": "Showing things in the picture", "note": "These also work inside a longer sentence.", "rows": [
        ["point out the chair", "Draws a box around it", ["highlight the chair", "find the chair", "draw a box around the chair"]],
        ["detect everything", "Boxes around all he knows", ["show boxes around everything"]],
        ["how many chairs are there", "Counts what his detector sees", ["count the chairs"]],
        ["clear the overlay", "Takes the boxes away. They also go by themselves after a minute", ["remove the overlays"]],
        ["look closer", "Zooms in on it", ["zoom in", "what is that"]]]},
    {"title": "Looking things up", "note": "He looks these up and doesn't guess. The weather and facts need the internet: Open-Meteo gets the town, Wikipedia the words of the question. The switch and the town are under Settings, Looking things up.", "rows": [
        ["what time is it", "From his clock", ["what's the time"]],
        ["what day is it", "Also \"tomorrow\" or \"yesterday\"", ["what's the date", "what is today's date"]],
        ["what is 17 times 23", "Plus, minus, times, divided by, percent of, squared, square root", ["how much is 17 times 23", "seventeen times twenty three"]],
        ["set a timer for 10 minutes", "He tells you when it is over, also after a restart", ["set a timer for ten minutes", "start a 10 minute timer"]],
        ["remind me in 10 minutes to check the oven", "", ["remind me to check the oven in 10 minutes"]],
        ["how much time is left", "On the timers that run", ["how long is left on the timer"]],
        ["cancel the timer", "All of them", ["cancel all timers", "turn off the timer"]],
        ["what's the weather", "Where you live. Also \"tomorrow\" or \"in Denver\"", ["how's the weather today", "is it going to rain"]],
        ["you live in Wichita, Kansas", "The town for the weather", ["we live in Wichita, Kansas"]],
        ["look up Nikola Tesla", "The first lines of Wikipedia", ["who was Nikola Tesla", "tell me about Nikola Tesla"]]]},
    {"title": "Learning from the web", "note": "Runs on the TX1 as a training job, without an API.", "rows": [
        ["learn about fireplaces", "Searches the web, trains on it with pictures", ["study fireplaces from the web", "research about fireplaces"]],
        ["learn about fireplaces without images", "Only text", ["learn about fireplaces text only"]]]},
    {"title": "Talking", "rows": [
        ["chat mode", "Then you can talk to him without his name. Driving, arms, control, switching off and learning still need it. Ends by itself after 5 quiet minutes", ["turn on chat mode", "conversation mode", "let's chat"]],
        ["chat mode off", "Works without his name while it is on", ["exit chat mode", "stop chat mode"]]]},
    {"title": "While he talks", "spoken": True, "rows": [
        ["be quiet", "Ends what he is saying", ["shut up", "stop talking", "silence"]]]},
    {"title": "While he is thinking or asking", "rows": [
        ["go", "Yes, do what you proposed", ["yes", "go ahead", "do it"]],
        ["cancel", "No, or forget what I just asked", ["never mind", "no"]],
        ["no, I meant turn left", "Replaces the last command", ["actually, turn left"]]]},
    {"title": "Sleeping and switching off", "note": "Before he restarts or shuts down he waits 6 seconds. Say \"cancel\" to keep him on.", "rows": [
        ["go to sleep", "Cameras off. He only trains and listens for \"wake up\", nothing else. Stopping always works", ["sleep", "take a nap", "sleep mode"]],
        ["wake up", "Driving him or writing to him wakes him too", ["wake"]],
        ["restart", "His software and the base controller", ["restart your software", "restart yourself"]],
        ["reboot", "The whole TX1", ["restart the computer", "reboot the TX1"]],
        ["shut down", "Switches the TX1 off. No words can wake him then: he needs his power button", ["power off", "turn yourself off", "shut down the computer"]]]},
    {"title": "Music", "note": "It plays while he does other things, quieter while he drives. To end only the music, say \"pause the music\" or \"music off\". By voice \"stop\" right after his name always stops all of him, the music too. He looks among his own songs and playlists first, then in the free music on the internet. Uploads, the queue and playlists are on the Music tab. YouTube and Spotify don't let him play their music.", "rows": [
        ["play your intro song", "The song that you made his intro on the Music tab", ["play your intro", "play the intro music"]],
        ["play some music", "Goes on with the queue, or plays his songs in any order", ["play a song", "resume the music", "music on"]],
        ["play the playlist party", "One of his playlists", ["play my party playlist"]],
        ["play blue danube", "A song of his, or one from the internet", ["play the song blue danube", "put on blue danube"]],
        ["play some jazz", "A kind of music: an internet radio station that plays it", ["play jazz music"]],
        ["play classical radio", "A station", ["play the station classical radio"]],
        ["play grateful dead from the internet archive", "A concert or an old recording. Also \"from Audius\"", ["play grateful dead on the internet archive"]],
        ["next song", "", ["skip this song", "play the next song"]],
        ["pause the music", "Only the music. He goes on with what he does", ["music off", "turn off the music", "turn the music off"]],
        ["turn the music up", "Or down", ["music louder", "turn up the music"]],
        ["set the music volume to 40%", "", ["set the music to 40 percent"]],
        ["what song is this", "", ["what's playing", "what song is playing"]]]},
    {"title": "Asking an API", "typed": True, "note": "Send stays on the TX1. These send your message, the recent conversation and usually a camera picture to a paid API, like the Ask button. What it answers becomes a lesson for him.", "rows": [
        ["/api what is this", "The API chosen in the settings"],
        ["/grok what is this", "One by name", ["/claude", "/openai", "/gemini", "/openrouter", "/base44"]]]},
    {"title": "Slash commands", "typed": True, "note": "On the TX1, without an API.", "rows": [
        ["/learn fireplaces", "Like \"learn about fireplaces\""],
        ["/search fireplaces", "Shows what the web says, without training"],
        ["/images fireplaces", "Fetches pictures from the web"],
        ["/zoom", "Zooms in on what he looks at"],
        ["/clear", "Takes the boxes out of the picture"]]},
]

# Phrases the operator made up, and the commands they stand for: {"do a dance": "turn left, then turn right"}
CUSTOM_PATH = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "commands.json")
CUSTOM = {}
MAX_CUSTOM = 100


def _save_custom(new):
    with open(CUSTOM_PATH + ".tmp", "w", encoding="utf-8") as f:
        json.dump(new, f, indent=1, sort_keys=True)
    os.replace(CUSTOM_PATH + ".tmp", CUSTOM_PATH)
    CUSTOM.clear()
    CUSTOM.update(new)


def custom_check(say, do):
    """(phrase, commands, why not). The phrase must be free, the commands ones he knows without the model."""
    text = " ".join(re.sub(r"[^a-z' ]", " ", _clean(say)).split())
    core, do = _core(text), str(do or "").strip()
    if len(core) < 3 or len(core) > 30 or len(core.split()) > 4:
        return core, do, "The phrase must be 1 to 4 words, 3 to 30 letters."
    now = parse(core, False)
    if (now and now["cmd"] not in ("ask", "refuse")) or answer(core) is not None or _NEGATED.search(core) or _CONDITION.search(core) \
            or re.search(r"\b(?:stop|halt|freeze|whoa|cancel|never ?mind|emergency)\b", core):
        return core, do, "\"%s\" already means something to him, or sounds like stopping. Choose another phrase." % core
    got = parse(do, False) if len(do) <= 300 else None
    if got and got["cmd"] == "refuse":
        return core, do, got["why"]
    if not got or got["cmd"] not in ("plan", "speed"):
        return core, do, "He can't turn \"%s\" into movements. Use the driving, arm and speed commands from this page, joined with \"then\"." % do[:80]
    return core, do, None


def custom_add(say, do):
    core, do, why = custom_check(say, do)
    if why is None and core not in CUSTOM and len(CUSTOM) >= MAX_CUSTOM:
        why = "There are already %d commands. Delete one first." % MAX_CUSTOM
    if why is None:
        try:
            _save_custom(dict(CUSTOM, **{core: do}))
        except (OSError, IOError) as e:
            why = "Could not save it: %s" % e
    return {"ok": why is None, "error": why, "say": core}


def custom_remove(say):
    if say not in CUSTOM:
        return {"ok": False, "error": "There is no such command."}
    try:
        _save_custom(dict((k, v) for k, v in CUSTOM.items() if k != say))
    except (OSError, IOError) as e:
        return {"ok": False, "error": "Could not save it: %s" % e}
    return {"ok": True}


def custom_load():
    try:
        with open(CUSTOM_PATH, encoding="utf-8") as f:
            saved = json.load(f)
        CUSTOM.clear()
        CUSTOM.update((k, v) for k, v in saved.items() if custom_check(k, v)[::2] == (k, None))
    except (OSError, IOError):
        pass
    except (ValueError, AttributeError) as e:
        print("[robot] %s can't be read: %s" % (CUSTOM_PATH, e))


_POWER = (          # the whole sentence must be one of these. "Please" at the end is gone already, see _TAIL
    ("poweroff", re.compile(r"^(?:shut ?(?:down|off)|power (?:down|off)|(?:shut|power|turn|switch) (?:yourself|the (?:tx1|t x one|computer|jetson)) (?:down|off)"
                            r"|(?:shut|power) (?:down|off) (?:yourself|the(?: (?:robot|tx1|t x one|computer|jetson))?))$")),
    ("reboot", re.compile(r"^(?:reboot(?: (?:yourself|the(?: (?:robot|tx1|t x one|computer|jetson))?))?|restart the (?:tx1|t x one|computer|jetson))$")),
    ("restart", re.compile(r"^restart(?: (?:yourself|the(?: robot)?|your (?:software|program)))?$")),
    ("sleep", re.compile(r"^(?:sleep|go to (?:sleep|bed)|take a nap|sleep mode|go into sleep mode)$")),
    ("wake", re.compile(r"^(?:wake|wake up|wake yourself up)$")),
)

_CHAT = re.compile(r"^(?:(?:turn on |start |enter |go into |go to |switch to |begin )?(?:the )?(?:chat|conversation|conversational) mode(?: on)?|(?:turn|switch) (?:the )?(?:chat|conversation|conversational) mode on)$")
_INTRO = re.compile(r"^play (?:your|the) intro(?: song| music)?$")
# Music. "play" with one of these is about something else.
_NO_MUSIC = re.compile(r"^(?:(?:a |the |another )?(?:games?|chess|cards|hide and seek|tag|catch|fetch|dead|dumb|along|around|nice|fair|ball)\b|with\b|(?:your|his|her|their) (?!songs?\b|music\b))")
_PLAYLIST = re.compile(r"^(?:play|start) (?:(?:the |my |your )?(?:playlist|play list) (?:called |named )?(.+)|(?:the |my |your )?(.+) (?:playlist|play list))$")
_PLAY = re.compile(r"^(?:play|put on) (.+)$")
_WHERE = ((re.compile(r"^(?:the )?(?:radio station|station) (?:called )?(.+)$|^(.+?) (?:on|from) (?:the )?(?:internet )?radio$|^(?:some |a |an |the )?(.+?) (?:internet )?(?:radio station|station)$|^(?:some )?(.+? radio)$"), "radio"),
          (re.compile(r"^(.+?) (?:on|from) audius$"), "audius"), (re.compile(r"^(.+?) (?:on|from) the internet archive$"), "archive"))
_ANY_MUSIC = re.compile(r"^(?:(?:some|the|my|your|any|more|a|another) )*(?:music|songs?|something|tunes?)$")
_MUSIC = (
    ("next", re.compile(r"^(?:(?:play |go to )?(?:the )?next (?:song|track|one)|skip (?:(?:this|the) )?(?:song|track))$")),
    ("pause", re.compile(r"^(?:pause|stop|end|mute|turn off|switch off) (?:the |your |this )?(?:music|song|radio)$|^(?:turn |switch )?(?:the |your )?(?:music|radio) off$|^no more music$")),
    ("any", re.compile(r"^(?:resume|continue|turn on|switch on|unpause) (?:the |your )?(?:music|song)$|^(?:turn |switch )?(?:the |your )?music (?:back )?on$")),
    ("tell", re.compile(r"^(?:what|which) (?:song|music|station) is (?:this|that|playing)$|^what(?:'s| is) (?:playing|this song|that song)(?: now)?$")),
)
_LOUDER = re.compile(r"^(?:turn (?:the )?music (up|down)|turn (up|down) the music|(?:make )?(?:the )?music (louder|quieter)|play (?:it )?(louder|quieter))$")
_MUSIC_AT = re.compile(r"^(?:set |turn )(?:the )?(?:music volume|volume of the music|music) to (\d+) ?(?:%|percent)?$")


def _music(core):
    """A sentence about his music, or None."""
    if _INTRO.match(core):
        return {"cmd": "music", "what": "intro"}
    for what, words in _MUSIC:
        if words.match(core):
            return {"cmd": "music", "what": what}
    m = _LOUDER.match(core)
    if m:
        return {"cmd": "music", "what": "volume", "by": 15 if set(m.groups()) & {"up", "louder"} else -15}
    m = _MUSIC_AT.match(core)
    if m:
        return {"cmd": "music", "what": "volume", "to": int(m.group(1))}
    m = _PLAYLIST.match(core)
    if m:
        return {"cmd": "music", "what": "list", "q": m.group(1) or m.group(2)}
    m = _PLAY.match(core)
    if m is None or _NO_MUSIC.match(m.group(1)):
        return None
    q, where = m.group(1), None
    if _ANY_MUSIC.match(q):
        return {"cmd": "music", "what": "any"}
    for words, src in _WHERE:
        got = words.match(q)
        if got:
            q, where = next(g for g in got.groups() if g), src
            break
    kind = re.match(r"^some (?!(?:songs?|music) (?:by|from)\b)(.+)$|^(.+) music$", q)
    if kind and where is None:          # "some jazz": a kind of music, not the name of a song
        where = "kind"
    q = re.sub(r"^(?:(?:some|a|an) )?(?:(?:the )?song (?:called |named )?|(?:songs?|music|something|anything) (?:by|from) )", "", q)
    q = re.sub(r"^some |(?<=.) (?:music|songs)$", "", q)
    return {"cmd": "music", "what": "find", "q": q, "in": where} if q and q not in ("radio", "the radio") else {"cmd": "refuse", "why": "Tell me which station or what kind of music, like \"play jazz radio\"."}


_LETS = re.compile(r"^(?:%s[, ]+)?let's chat$" % _NAME)         # "let's" is not in what _core() leaves
_CHAT_OFF = re.compile(r"^(?:(?:the )?(?:chat|conversation|conversational) mode (?:off|over)|(?:turn off|switch off|stop|end|exit|leave|quit) (?:the )?(?:chat|conversation|conversational) mode|(?:turn|switch) (?:the )?(?:chat|conversation|conversational) mode off)$")
_SET_CREEP = re.compile(r"^(?:set|change|make) (?:your |the )?(?:(ultra)[- ]?)?creep(?:ing)?(?: (?:mode|speed))?((?: (?:for |when |to )?(?:the )?(?:turns?|turning|forwards?|backwards?|back))?) to (\d+) ?(?:%|percent)?(?: stick)?$")
_CREEP = re.compile(r"^(?:find|learn|test|measure|check)(?: out)? (?:your|the) (?:ultra )?creep(?:ing)?(?: speeds?| modes?)?$|^learn (?:how )?to creep$|^(?:find|test)(?: out)? how slow(?:ly)? you can (?:turn|go)$")
_EXPLORE = re.compile(r"^(?:go |start )?explor(?:e|ing)(?: (?:here|around|on your own|by yourself|(?:this|the|your) (?:place|room|area|garage|shop|house|surroundings)))*$"
                      r"|^(?:drive|go|look) around (?:on your own|by yourself)(?: (?:and|to) (?:make|build|get) (?:a|the|your) map)?$|^(?:drive|go) around (?:and|to) (?:make|build|get) (?:a|the|your) map$"
                      r"|^(?:map|scan) the (?:whole|entire) (?:place|room|area|garage|shop|house)(?: (?:on your own|by yourself))?$")
_ONCE_AROUND = re.compile(r"^(?:take a )?(?:look|turn|spin|go)(?: all| once| slowly)*(?: the way)? around(?: slowly)?(?: here)? (?:and|to) (?:look|map|take (?:photos|pictures))(?: around)?(?: (?:it|this|here|(?:this|the) (?:place|room|spot|area|garage|shop)))?$"
                     r"|^(?:take a )?look (?:all )?around(?: you| yourself| here)?$|^(?:map|scan) (?:here|this|your surroundings|(?:this|the) (?:place|room|spot|area|garage|shop|house|yard))$"
                     r"|^(?:do|make|start) (?:a|the|your) (?:full |complete )?(?:circle|scan|look around)$"
                     # any way to say that he shall turn and take photos, as long as it names no side and no measure
                     r"|^(?:slowly )?(?:turn|spin|rotate|go|(?:do|make) (?:a|one) (?:full |complete |slow )*(?:turn|circle|rotation|spin|once around))(?: (?:in (?:a |one )?(?:full |complete |slow )*circle|in place|on the spot|all the way|around|once|slowly|360(?: degrees)?))*"
                     r"(?: and|,| while| to)? (?:take|taking|snap|get) (?:some |your |a few )?(?:photos|pictures|pics)(?: all)?(?: (?:around(?: you)?|slowly|for (?:your|the) map|of (?:everything|the (?:room|garage|shop|place))))*$"
                     r"|^take (?:some |your |a few )?(?:photos|pictures|pics) (?:all )?around(?: you)?(?: for (?:your|the) map)?$|^(?:do|go) (?:a |the )?once around$")


_FIRST = re.compile(r"^stop\b(?P<cut>[,.;:! -]*(?:\b(?:and|then)\b[, ]*)*)(?P<rest>.*)$")
_ONLY_STOP = set("right there here now moving driving turning going it that this please robot twisty the your wheels arms everything immediately at once".split())


def stop_first(text):
    """For a typed message that begins with "stop" and goes on, else None: what is left to do once he has stopped. "" if that was all,
    "turn left" for "stop, turn left" or "stop turn left", and the whole message if the words belong together ("stop chat mode", "stop when I say so")."""
    text = " ".join(str(text or "").replace(u"\u2019", "'").split())
    m = _FIRST.match(_LEAD.sub("", text.lower()))
    if (parse(text) or {}).get("cmd") == "music":
        return None                         # "stop the music": he goes on with what he does
    if m is None or _HALT.match(_core(_clean(text).rstrip(".!? "))):
        return None
    rest = m.group("rest").strip()
    if set(re.findall(r"[a-z']+", rest)) <= _ONLY_STOP:
        return ""
    if (parse(text) or {}).get("cmd") not in (None, "ask", "refuse"):
        return text
    rest = text[-len(rest):]                # as it was written
    return rest if m.group("cut").strip(" -") or (parse(rest) or {}).get("cmd") not in (None, "ask", "refuse") else text


def parse(text, custom=True):
    """Returns None for anything that is not a robot command, or a dict with "cmd":
    "estop", "clear" (the E-stop), "halt", "resume", "take", "release", "around" (once around on the spot, for his map), "explore" (drive around by himself, for his map), "creep" (find out how slowly he can turn), "creepset" (set such a speed by hand), "speed" (with "to" 0..1, "dial" 0..14 or "by" steps), "plan" (with "steps"), "refuse" (with "why"),
    "chat" (talking without his name, with "on"), "music" (with "what": intro, find, list, any, next, pause, tell or volume), "power" (with "what": poweroff, reboot, restart, sleep or wake), or "ask" for a motion request in words only translate() might understand.
    """
    text = _clean(text)
    if not text or text.startswith("/"):
        return None
    if _MUSIC[-1][1].match(_core(text.rstrip(".!? "))):         # a question
        return {"cmd": "music", "what": "tell"}
    if "?" in text:
        if not _ASK.match(text) or not text.endswith("?"):
            return None
    text = text.rstrip(".!? ")
    core = _core(text)
    if _ESTOP.match(core):
        return {"cmd": "estop"}
    if _HALT.match(core):
        return {"cmd": "halt"}
    if _CLEAR.match(core):
        return {"cmd": "clear"}
    if re.match(r"^(?:clear|reset|release|lift|undo) (?:the )?(?:e[- ]?stop|emergency stop)$", core):
        return {"cmd": "refuse", "why": "To clear the E-stop, say \"all clear\"."}
    if _RESUME.match(core):
        return {"cmd": "resume"}
    if _TAKE.match(core) or core == _core(TAKE[0]):
        return {"cmd": "take"}
    if _GIVE.match(core):
        return {"cmd": "release"}
    m = _SET_ARMS.match(core)
    if m:
        n = int(m.group(3))
        if not 10 <= n <= 100:
            return {"cmd": "refuse", "why": "The arms take 10 to 100%."}
        word = m.group(1) or m.group(2)
        return {"cmd": "armpower", "percent": n, "up": word != "down" if word else None}
    m = _SET_SPEED.match(core)
    if m:
        return _speed(m.group(1) or m.group(2))
    m = _FASTER.match(core)
    if m:
        return {"cmd": "speed", "by": 3 if m.group(0).find("fast") >= 0 or "up" in m.group(0) else -3}
    if custom and core in CUSTOM:
        return parse(CUSTOM[core], False)
    for what, words in _POWER:
        if words.match(core):
            return {"cmd": "power", "what": what}
    about = _music(core)
    if about:
        return about
    if _CHAT.match(core) or _CHAT_OFF.match(core) or _LETS.match(text):
        return {"cmd": "chat", "on": not _CHAT_OFF.match(core)}
    m = _SET_CREEP.match(core)
    if m:
        kind = re.sub(r"^(?:for |when |to )?(?:the )?", "", (m.group(2) or "").strip())
        return {"cmd": "creepset", "which": "ultra" if m.group(1) else "creep", "percent": int(m.group(3)),
                "kind": "forward" if kind.startswith("forward") else "backward" if kind.startswith("back") else "turn" if kind else None}
    if _CREEP.match(core):
        return {"cmd": "creep"}
    if _EXPLORE.match(core):
        return {"cmd": "explore"}
    if _ONCE_AROUND.match(core):
        return {"cmd": "around"}
    steps = _plan(core)
    if steps:
        why = _check(steps)
        return {"cmd": "refuse", "why": why} if why else {"cmd": "plan", "steps": steps}
    until = _until(core)
    if until:
        return until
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
arm ::= "move left arm up" | "move left arm down" | "move right arm up" | "move right arm down"
speed ::= " at 25%" | " at 50%" | " at 75%" | " at 100%"
time ::= " for " ("0.5" | "1" | "2" | "3" | "4" | "5") " seconds"
'''

_SYSTEM = ("Rewrite the user's request as robot commands. Use only these: drive forward, drive backward, "
           "turn left, turn right, move left arm up, move left arm down, move right arm up, "
           "move right arm down, wait. Each ends with a time, such as: for 1 seconds. "
           "Join them with: , then. If the request is not one of these movements, answer: none")
_SHOTS = (
    ("scoot ahead a touch and swing left", "drive forward for 0.5 seconds, then turn left for 1 seconds"),
    ("roll toward the couch", "none"),
    ("creep backwards real slow", "drive backward for 1 seconds"),
    ("move the chair", "none"),
    ("rotate a bit to your right then back off", "turn right for 0.5 seconds, then drive backward for 1 seconds"),
)


def translate(text, chat):
    """Ask the model. chat(messages, grammar) returns its reply. Returns steps or None."""
    if re.search(r"\d ?%|percent", _clean(text)):
        return None                     # it can only say 25, 50, 75 or 100%: that must not take the place of what was asked for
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


custom_load()
