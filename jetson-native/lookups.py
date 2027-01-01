#!/usr/bin/env python3
"""What he looks up instead of learning it: the time and date, sums, timers, the weather and facts.

A small language model makes such things up, and training doesn't change that. So they are answered here, before the model is asked:
  time, date, sums, timers   on the robot
  the weather                Open-Meteo, free and without a key, below 10,000 requests a day and not for commercial use. It gets the name of the town
  sizes                      Wikidata, Wikipedia's tables of numbers: "how wide is the moon". It gets the name of the thing
  facts                      Wikipedia. It gets the words of the question, and only if they sound like a question about the world:
                             nothing with "you", "my", "this" or the name of somebody he knows

chat() answers only when it is sure what was asked, else None, and then everything goes on as without it. What is found is said as it was
found; the language model doesn't touch it. Nothing here is a lesson for him. The internet part has a switch on the page (Settings, Looking things up).
lookups.json keeps the town, the switch and the timers, also over a restart. Python 3.6 compatible. Test: test_lookups.py"""
import datetime
import json
import os
import re
import threading
import time
import urllib.parse
import urllib.request
from fractions import Fraction

PATH = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "lookups.json")
WAIT_S = 5.0                    # for one answer from the internet
MOST_TIMERS, LONGEST_S = 20, 7 * 86400
LONG_AGO = 1767225600           # 2026: a clock before that was never set. The TX1 may start without the time
AGAIN_S = 600.0                 # so long the weather of a place is not asked for again
_LOCK = threading.RLock()
_WAKE = threading.Event()
_SET = [None]                   # what is in lookups.json
_TELL = [None]                  # tell(text): something he says by himself, True if it got through
_KNOWS = [lambda: []]           # names of the people he knows
_WEATHER = {}
_now = time.time


# ----------------------------------------------------------------------- what is kept

def _load():
    if _SET[0] is None:
        got = {}
        try:
            with open(PATH, encoding="utf-8") as f:
                got = json.load(f)
        except (OSError, IOError):
            pass
        except ValueError as e:
            print("[lookups] %s can't be read: %s" % (PATH, e))
        got = got if isinstance(got, dict) else {}
        home = got.get("home")
        timers = [t for t in got.get("timers") or [] if isinstance(t, dict) and isinstance(t.get("at"), (int, float)) and isinstance(t.get("long"), (int, float))]
        _SET[0] = {"web": got.get("web") is not False, "home": home if isinstance(home, dict) and "lat" in home and "lon" in home and home.get("name") else None,
                   "timers": [{"at": t["at"], "long": t["long"], "what": str(t.get("what") or "")[:120]} for t in timers][:MOST_TIMERS]}
    return _SET[0]


def _save():
    try:
        os.makedirs(os.path.dirname(PATH), exist_ok=True)
        with open(PATH + ".tmp", "w", encoding="utf-8") as f:
            json.dump(_SET[0], f)
        os.replace(PATH + ".tmp", PATH)
    except (OSError, IOError) as e:
        print("[lookups] not saved: %s" % e)


def state():
    """For the page."""
    with _LOCK:
        s = _load()
        return {"ok": True, "web": s["web"], "town": s["home"]["name"] if s["home"] else "", "clock": time.strftime("%A, %B %d, %Y, %I:%M %p %Z", time.localtime(_now())),
                "timers": [{"left": max(0, int(t["at"] - _now())), "what": t["what"]} for t in sorted(s["timers"], key=lambda t: t["at"])]}


def configure(data):
    """From the page: {"web": bool} or {"town": text}, "" forgets it."""
    why = None
    if isinstance(data.get("web"), bool):
        with _LOCK:
            _load()["web"] = data["web"]
            _save()
    if isinstance(data.get("town"), str):
        why = _live_in(data["town"].strip())
    return dict(state(), ok=not why, error=why)


# ---------------------------------------------------------------------- numbers in words

_ONES = dict((w, i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()))
_TENS = dict((w, 10 * i + 20) for i, w in enumerate("twenty thirty forty fifty sixty seventy eighty ninety".split()))
_BIG = {"thousand": 1000, "million": 1000000, "billion": 1000000000}


def digits(text):
    """"twenty three point five" becomes "23.5". Words that are no numbers stay."""
    words, out, i = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text).split(), [], 0
    while i < len(words):
        total, part, j, last = 0, None, i, None
        while j < len(words):
            w = words[j]
            if w in _ONES and last in (None, "hundred", "big", "and") or w in _ONES and last == "tens" and 0 < _ONES[w] < 10:
                part, last = (part or 0) + _ONES[w], "ones"
            elif w in _TENS and last in (None, "hundred", "big", "and"):
                part, last = (part or 0) + _TENS[w], "tens"
            elif w == "hundred" and last == "ones" and 0 < part < 100:
                part, last = part * 100, "hundred"
            elif w in _BIG and part:
                total, part, last = total + part * _BIG[w], 0, "big"
            elif w == "and" and last in ("hundred", "big") and j + 1 < len(words) and (words[j + 1] in _ONES or words[j + 1] in _TENS):
                last = "and"
            else:
                break
            j += 1
        if j == i:
            out.append(words[i])
            i += 1
            continue
        n = str(total + (part or 0))
        if j + 1 < len(words) and words[j] == "point" and words[j + 1] in _ONES and _ONES[words[j + 1]] < 10:
            n, j = n + ".", j + 1
            while j < len(words) and words[j] in _ONES and _ONES[words[j]] < 10:
                n, j = n + str(_ONES[words[j]]), j + 1
        out.append(n)
        i = j
    return " ".join(out)


def _plain(text):
    s = re.sub(r"\s+", " ", str(text or "").lower().replace(u"\u2019", "'")).strip().rstrip(".!? ")
    s = re.sub(r"^(?:(?:hey|ok|okay|so|well|please|now|and)[, ]+)*(?:twisty[, ]+)?(?:please[, ]+)?(?:(?:can|could|would|will) you (?:please )?(?:tell me|look up|say) |do you know |tell me (?=what|who|when|where|how|which))?", "", s)
    s = re.sub(r"\b(what|who|when|where|how|that|it)'s\b", r"\1 is", s)
    return re.sub(r"[, ]+(?:please|twisty|for me)$", "", s)


# -------------------------------------------------------------------------- the clock

_TIME = re.compile(r"^(?:what(?: is the)? time(?: is it| do you have)?(?: right)?(?: now)?|what is the (?:current )?time(?: right)?(?: now)?|the time|how late is it)$")
_WHEN = r"(today|tomorrow|yesterday)"
_DATE = re.compile(r"^(?:what(?: is)?(?: the)? (day|date|month|year)(?: of the (?:week|month))?(?: is| was| will)?(?: it| be)?(?: be)?(?: %s)?(?: right)?(?: now)?|what is %s's date|what is the date %s|what is today)$" % (_WHEN, _WHEN, _WHEN))


def _clock(s):
    time_, date = _TIME.match(s), _DATE.match(s)
    if not time_ and not date:
        return None
    if _now() < LONG_AGO:
        return "I don't know: my clock isn't set. It sets itself when I'm on the internet."
    now = datetime.datetime.fromtimestamp(_now())
    if time_:
        return "It is %s." % _hour(now)
    which = next((g for g in date.groups()[1:] if g), "today")
    day = now + datetime.timedelta(days={"today": 0, "tomorrow": 1, "yesterday": -1}[which])
    if date.group(1) == "year":
        return "It is %d." % now.year
    if date.group(1) == "month":
        return "It is %s." % now.strftime("%B")
    return "%s %s %s, %s %d, %d." % (which.capitalize(), "was" if which == "yesterday" else "is", day.strftime("%A"), day.strftime("%B"), day.day, day.year)


def _hour(when):
    return "%d:%02d %s" % (when.hour % 12 or 12, when.minute, "AM" if when.hour < 12 else "PM")


# -------------------------------------------------------------------------------- sums

_WORDS = [(r"\bto the power of 2\b|\bsquared\b", " ^2 "), (r"\bto the power of 3\b|\bcubed\b", " ^3 "), (r"\bmultiplied by\b|\btimes\b|(?<=[\d) ])x(?=[\d( ])|\u00d7", " * "), (r"\bdivided by\b|\u00f7", " / "), (r"\bplus\b", " + "), (r"\bminus\b|\u2212", " - "),
          (r"(\d+(?:\.\d+)?) ?(?:%|percent) of\b", r" \1 / 100 * "), (r"(?<=\d),(?=\d{3}\b)", "")]


def _sum(s):
    m = re.match(r"^(?:what is|what does|how much is|how much are|calculate|compute|work out)?\s*(.+?)(?: equal| equals| make| =)?$", s)
    t = digits(m.group(1)) if m else ""
    root = re.match(r"^(?:the )?square root of (\d{1,12}(?:\.\d{1,6})?)$", t)
    if root:
        return _say(float(root.group(1)) ** 0.5)
    if re.match(r"^(?:9/11|24/7|\d+/\d+/\d+|\d+-\d+(?:-\d+)+)$", t):
        return None
    for a, b in _WORDS:
        t = re.sub(a, b, t)
    t = t.strip()
    if len(t) > 120 or not re.match(r"^[-(\d][\d.+*/()^ -]*$", t) or not re.search(r"\d\)* *(?:[-+*/]|\^[23])", t) or s == t and re.match(r"^\d+-\d+$", t):
        return None
    toks = re.findall(r"\d+(?:\.\d+)?|\^[23]|[-+*/()]", t)
    if "".join(toks) != t.replace(" ", "") or any(len(k) > 15 for k in toks) or re.search(r"\d \d", re.sub(r"\^\d", "", t)):
        return None
    try:
        got = _add(toks)
        return _say(got) if not toks else None
    except ZeroDivisionError:
        return "Nothing can be divided by zero."
    except (IndexError, ValueError):
        return None


def _add(t):
    got = _mul(t)
    while t and t[0] in "+-":
        got = got + _mul(t) if t.pop(0) == "+" else got - _mul(t)
    return got


def _mul(t):
    got = _one(t)
    while t and t[0] in "*/":
        got = got * _one(t) if t.pop(0) == "*" else got / _one(t)
    return got


def _one(t):
    k = t.pop(0)
    if k == "-":
        return -_one(t)
    if k == "(":
        got = _add(t)
        if t.pop(0) != ")":
            raise ValueError("bracket")
    else:
        got = Fraction(k)
    while t and t[0][0] == "^":
        got = got ** int(t.pop(0)[1])
    return got


def _say(n):
    whole = n == int(n)
    if whole:
        return "That is {:,}.".format(int(n))
    short = round(float(n), 4 if abs(n) >= 0.01 else 8)
    return "That is %s%s." % ("" if Fraction(repr(short)) == n else "about ", "{:,.8f}".format(short).rstrip("0").rstrip("."))


# ------------------------------------------------------------------------------ timers

_LONG = r"((?:\d+(?:\.\d+)?|an?|half an?|a couple(?: of)?) ?(?:hours?|minutes?|mins?|seconds?|secs?)(?: and a half)?(?:(?:,? and |,? )\d+ ?(?:minutes?|mins?|seconds?|secs?))*)"
_START = [re.compile(p % _LONG) for p in (
    r"^(?:set|start|make)(?: (?:a|the|me a|another))? (?:timer|alarm)(?: (?:for|of|in))? %s$", r"^(?:set|start)(?: (?:a|me a|another))? %s timer$", r"^timer(?: for)? %s$", r"^%s timer$",
    r"^(?:remind me|wake me(?: up)?|tell me|let me know) (?:in|after) %s(?: (?:to|about|that) (?P<what>.+))?$")] + [re.compile(r"^remind me (?:to|about|that) (?P<what>.+?) in %s$" % _LONG)]
_LEFT = re.compile(r"^(?:how (?:much time|long) (?:is |do i have )?(?:left|remaining)?(?: is)?(?: ?(?:on|for) (?:the|my) timers?)?(?: left)?|how (?:is|are) (?:the|my) timers?(?: doing)?|what timers (?:are set|do i have))$")
_OFF = re.compile(r"^(?:cancel|clear|delete|remove|turn off|switch off) (?:the |my |all |all my |all the |every )?(?:timers?|reminders?|alarms?)$")
_WANTS = re.compile(r"^(?:set|start|make)(?: me)?(?: an?| the| another)? (?:\S+ ){0,3}?(?:timer|alarm|reminder)\b|^remind me\b|^wake me\b")


def _seconds(text):
    text, total, last = " " + text, 0.0, 60
    for n, unit in re.findall(r"(\d+(?:\.\d+)?|half an?|a couple(?: of)?|an?) ?(h(?=ours?\b)|m(?=in)|s(?=ec))[a-z]*", text):
        last = {"h": 3600, "m": 60, "s": 1}[unit]
        total += last * (0.5 if n.startswith("half") else 2 if n.startswith("a c") else 1 if n in ("a", "an") else float(n))
    return total + (0.5 * last if "and a half" in text else 0)


def _lasts(s):
    s = int(round(s))
    parts = [(s // 3600, "hour"), (s % 3600 // 60, "minute"), (s % 60, "second")]
    return " and ".join("%d %s%s" % (n, w, "" if n == 1 else "s") for n, w in parts if n) or "0 seconds"


def _timer(s):
    t = digits(s)
    for p in _START:
        m = p.match(t)
        if not m:
            continue
        long_, what = _seconds(m.group(1) if p is not _START[-1] else m.group(2)), (m.groupdict().get("what") or "").strip()
        if not 1 <= long_ <= LONGEST_S:
            return "I can do a timer from 1 second to 7 days."
        with _LOCK:
            timers = _load()["timers"]
            if len(timers) >= MOST_TIMERS:
                return "I have %d timers already. Say \"cancel all timers\" first." % len(timers)
            timers.append({"at": _now() + long_, "long": long_, "what": what})
            _save()
        _WAKE.set()
        return "OK, I'll remind you in %s: %s." % (_lasts(long_), _to_you(what)) if what else "OK, %s from now." % _lasts(long_)
    with _LOCK:
        timers = sorted(_load()["timers"], key=lambda x: x["at"])
        if _OFF.match(t):
            if not timers:
                return "No timer is running."
            _load()["timers"] = []
            _save()
            return "OK, the timer is off." if len(timers) == 1 else "OK, all %d timers are off." % len(timers)
        if _LEFT.match(t) and (timers or "timer" in t):
            return "%s left%s." % (", ".join("%s%s" % (_lasts(max(1, x["at"] - _now())), " (%s)" % _to_you(x["what"]) if x["what"] else "") for x in timers), "") if timers else "No timer is running."
    if _WANTS.match(t):
        return "I can only count a length of time. Say it like \"set a timer for 10 minutes\" or \"remind me in 10 minutes to check the oven\"."
    return None


def _to_you(what):
    return re.sub(r"\bi am\b|\bi'm\b", "you are", re.sub(r"\bmy\b", "your", re.sub(r"\bme\b", "you", what)))


def ring():
    """Tell about every timer that is over. Returns how long until the next one, or None."""
    with _LOCK:
        over = [t for t in _load()["timers"] if t["at"] <= _now()]
    for t in over:
        late = _now() - t["at"]
        text = "It is time: %s." % _to_you(t["what"]) if t["what"] else "Your timer for %s is over." % _lasts(t["long"])
        if late > 60:
            text += " I'm late, it was over at %s." % _hour(datetime.datetime.fromtimestamp(t["at"]))
        try:
            told = _TELL[0] is None or _TELL[0](text)
        except Exception as e:
            print("[lookups] could not tell about a timer: %s" % e)
            told = False
        if told or late > 600:          # not for ever
            with _LOCK:
                _load()["timers"] = [x for x in _load()["timers"] if x is not t]
                _save()
    with _LOCK:
        left = [t["at"] - _now() for t in _load()["timers"]]
    return max(0.5, min(left)) if left else None


def _watch():
    while True:
        _WAKE.clear()
        try:
            wait = ring()
        except Exception as e:
            print("[lookups] timers: %s" % e)
            wait = 5.0
        _WAKE.wait(min(wait, 30.0) if wait is not None else None)      # the clock may be put right meanwhile


def start(tell, knows=None):
    _TELL[0] = tell
    if knows:
        _KNOWS[0] = knows
    threading.Thread(target=_watch, name="timers", daemon=True).start()


# ------------------------------------------------------------------------ the internet

def _get(url, MOST=400000, **query):
    req = urllib.request.Request(url + "?" + urllib.parse.urlencode(query), headers={"User-Agent": "home-robot-lookup/1.0 (python-urllib)"})
    with urllib.request.urlopen(req, timeout=WAIT_S) as r:
        return json.loads(r.read(MOST).decode("utf-8", "replace"))


SKY = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "freezing fog", 51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 56: "freezing drizzle", 57: "freezing drizzle",
       61: "light rain", 63: "rain", 65: "heavy rain", 66: "freezing rain", 67: "heavy freezing rain", 71: "light snow", 73: "snow", 75: "heavy snow", 77: "snow grains",
       80: "light showers", 81: "showers", 82: "violent showers", 85: "snow showers", 86: "heavy snow showers", 95: "thunderstorms", 96: "thunderstorms with hail", 97: "heavy thunderstorms", 99: "thunderstorms with heavy hail"}
_PLACE = r"(?: (?:in|at|for|near) (?P<place>[a-z][a-z .,'-]{1,60}?))?"
_DAY = r"(?: (?P<day>today|tonight|tomorrow|now|right now|outside|out there|this (?:morning|afternoon|evening)))*"
_WEATHERS = [re.compile("^" + p + _DAY + _PLACE + _DAY.replace("<day>", "<day2>") + "$") for p in (
    r"(?:what is|how is|check|give me)? ?(?:the )?weather(?: forecast| report)?(?: like| going to be(?: like)?)?", r"what is the (?:weather )?forecast", r"what (?:will|is) the weather (?:be|going to be)(?: like)?",
    r"how (?:hot|cold|warm) (?:is it|will it be|is it going to be|will it get)(?= )", r"what is the (?:temperature|high|low)(?= )", r"what is the temperature",
    r"(?:is it|will it|is it going to|does it) (?:be )?(?:rain|raining|snow|snowing|hot|cold|warm|sunny|windy|storm|storming)", r"(?:do|will) i need (?:an umbrella|a jacket|a coat)")]
_HOME = re.compile(r"^(?:(?:you|we) (?:live|are)|your (?:home|town|city) is|we are at home|remember that (?:you|we) live) (?:in )?(?P<place>[a-z][a-z .,'-]{1,60})$")
_NO_TOWN = re.compile(r"^(?:the|a|an|my|your|this|that|here|there|front|trouble|charge|control)\b")
OFF = "Looking things up on the internet is switched off, under Settings, Looking things up."


def _find_town(name):
    """{"name", "lat", "lon", "us"} or None if there is no such place."""
    tries, words = [name], name.split()
    if "," not in name:
        tries += [" ".join(words[:-n]) + ", " + " ".join(words[-n:]) for n in (1, 2) if len(words) > n]      # "wichita kansas"
    for t in tries:
        got = (_get("https://geocoding-api.open-meteo.com/v1/search", name=t, count=1, language="en", format="json").get("results") or [None])[0]
        if got:
            us = got.get("country_code") == "US"
            return {"name": ", ".join(x for x in (got["name"], got.get("admin1"), None if us else got.get("country")) if x), "lat": got["latitude"], "lon": got["longitude"], "us": us}
    return None


def _live_in(name):
    """Remember the town. Returns what went wrong."""
    town = None
    if name:
        if not _load()["web"]:
            return OFF
        try:
            town = _find_town(name)
        except Exception as e:
            print("[lookups] town: %s" % e)
            return "I can't reach the internet to look for that town."
        if town is None:
            return "I found no town called %s. Try it with the state, like \"Springfield, Missouri\"." % name
    with _LOCK:
        _load()["home"] = town
        _save()
    return None


def _forecast(town):
    key = (town["lat"], town["lon"])
    if key not in _WEATHER or time.monotonic() - _WEATHER[key][0] > AGAIN_S:
        got = _get("https://api.open-meteo.com/v1/forecast", latitude=town["lat"], longitude=town["lon"], current="temperature_2m,apparent_temperature,weather_code,wind_speed_10m",
                   daily="weather_code,temperature_2m_max,temperature_2m_min,precipitation_probability_max", timezone="auto", forecast_days=2,
                   temperature_unit="fahrenheit" if town["us"] else "celsius", wind_speed_unit="mph" if town["us"] else "kmh")
        _WEATHER.clear()
        _WEATHER[key] = time.monotonic(), got
    return _WEATHER[key][1]


def _weather(s):
    home = _HOME.match(s)
    if home and (s.startswith(("we are", "you are")) and " in " not in s or _NO_TOWN.search(home.group("place"))):
        home = None                         # "you are great", "you are in the way"
    if home:
        return _live_in(home.group("place")) or "OK, I'll remember that we are in %s." % _load()["home"]["name"]
    m = next((m for m in (p.match(s) for p in _WEATHERS) if m), None)
    if not m or _NO_TOWN.search(m.group("place") or ""):
        return None
    if not _load()["web"]:
        return OFF
    try:
        town = _find_town(m.group("place")) if m.group("place") else _load()["home"]
        if town is None:
            return "I found no place called %s." % m.group("place") if m.group("place") else "I don't know which town we are in. Tell me, like \"you live in Wichita, Kansas\", or type it under Settings, Looking things up."
        got = _forecast(town)
        now, day, i = got["current"], got["daily"], int("tomorrow" in (m.group("day"), m.group("day2")))
        deg = "%.0f degrees" if town["us"] else "%.0f degrees Celsius"
        rain = day["precipitation_probability_max"][i]
        rest = "a high of %.0f and a low of %.0f%s" % (day["temperature_2m_max"][i], day["temperature_2m_min"][i], ", and a %.0f%% chance of rain or snow" % rain if rain is not None else "")
        sky = lambda c: SKY.get(c, "")
        if i:
            return "Tomorrow in %s: %s." % (town["name"], ", ".join(x for x in (sky(day["weather_code"][1]), rest) if x))
        feels, wind = now["apparent_temperature"], now["wind_speed_10m"]
        return "In %s it is %s%s%s, with wind of %.0f %s. Today: %s." % (town["name"], deg % now["temperature_2m"], " and " + sky(now["weather_code"]) if sky(now["weather_code"]) else "",
                                                                    ", and feels like %.0f" % feels if abs(feels - now["temperature_2m"]) >= 4 else "", wind, "miles an hour" if town["us"] else "kilometers an hour", rest)
    except Exception as e:
        print("[lookups] weather: %s" % e)
        return "I can't get the weather now. Maybe I have no internet."


# About him, the person, or what is around them: Wikipedia can't know that, and it is none of its business.
_HERE = re.compile(r"\b(?:i|i'm|me|my|mine|we|us|our|ours|you|you're|your|yours|yourself|he|him|his|she|her|hers|they|them|their|it|its|this|that|these|those|here|there|now|today|tonight|tomorrow|yesterday|twisty|"
                   r"room|house|garage|kitchen|picture|image|photo|camera|video|see|look|looking|behind|front|ahead|left|right|next|wrong|happening|new|news|up|"
                   r"mom|dad|wife|husband|son|daughter|neighbor|password|address|phone number)\b")
_ABOUT = re.compile(r"^(?P<ask>look up|search wikipedia for|(?:what|who) (?:is|are|was|were)|what do you know about|tell me about|define) (?:an? |the )?(?P<what>[\w][\w .,'&-]{1,80})$")
_FACT = re.compile(r"^(?:what|who|when|where|which|how (?:many|much|tall|far|old|high|long|big|deep|hot|fast|heavy)) .{6,120}$")
_LITTLE = set("a an the of in on at to for from by with and or is are was were be been do does did what who when where which how many much has have had name called".split())
_SAME = {"wrote": "written", "write": "written", "author": "written", "invent": "invented", "inventor": "invented", "painted": "painted", "paint": "painted", "discover": "discovered", "die": "died", "found": "founded"}


def _roots(text):
    out = set()
    for w in re.findall(r"[^\W_]+", re.sub(r"'s\b", "", text.lower())):
        w = _SAME.get(w, w)
        out.add(w[:-1] if len(w) > 3 and w.endswith("s") and not w.endswith("ss") else w)
    return out


def _tidy(text):
    """Without what is in brackets: how a name is pronounced or written elsewhere can't be said aloud."""
    for _ in range(3):
        text = re.sub(r"\s*[(\[][^()\[\]]*[)\]]", "", text)
    return re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s+", " ", text)).strip()


def _sentences(text):
    return re.split(r"(?<=[\w)][a-z0-9)\"][.!?]) (?=[A-Z\"])", text)


def _pages(words):
    got = _get("https://en.wikipedia.org/w/api.php", action="query", generator="search", gsrsearch=words, gsrlimit=4, prop="extracts|pageprops", ppprop="disambiguation",
               exintro=1, explaintext=1, exsentences=4, exlimit=4, redirects=1, format="json")
    pages = sorted(((got.get("query") or {}).get("pages") or {}).values(), key=lambda p: p.get("index", 99))
    return [(p["title"], _tidy(p.get("extract") or "")) for p in pages if p.get("title") and p.get("extract") and "disambiguation" not in (p.get("pageprops") or {})]


# How wide, tall, long or heavy something is. Articles mostly say that in a table, which their text doesn't have; Wikidata has the same numbers.
_SIZE = re.compile(r"^(?:how (?P<how>wide|big|large|tall|high|long|deep|heavy)(?: across)? (?:is|are|was)|what is the (?P<noun>diameter|width|height|length|depth|weight|mass) of) (?:(?:the|an?) )?(?P<what>[\w][\w .,'&-]{1,60})$")
_WIDE, _TALL = ("P2386", "P2120", "P2049"), ("P2048", "P2044")      # diameter, radius, width; height, how high it lies
_ASKS_FOR = {"wide": _WIDE, "diameter": _WIDE[:2], "width": _WIDE[::-1], "big": _WIDE + ("P2048",), "large": _WIDE + ("P2048",), "tall": _TALL, "high": _TALL, "height": _TALL,
             "long": ("P2043",), "length": ("P2043",), "deep": ("P4511",), "depth": ("P4511",), "heavy": ("P2067",), "weight": ("P2067",), "mass": ("P2067",)}
_IS = {"P2386": "{} across", "P2120": "{} across", "P2049": "{} wide", "P2048": "{} tall", "P2044": "{} high", "P2043": "{} long", "P4511": "{} deep", "P2067": None}
_METRES = {"Q11573": 1.0, "Q828224": 1000.0, "Q174728": 0.01, "Q174789": 0.001, "Q3710": 0.3048, "Q253276": 1609.344, "Q218593": 0.0254}
_KILOS = {"Q11570": 1.0, "Q41803": 0.001, "Q191118": 1000.0, "Q100995": 0.45359237}


def _round(n):
    """Three or four figures, as somebody would say it."""
    return "{:,.0f}".format(n) if n >= 100 else ("%.1f" % n).rstrip("0").rstrip(".") if n >= 1 else ("%.2g" % n)


def _measured(claims, prop):
    """(metres or kilograms) by Wikidata, or None. The preferred number, else the first; a radius counts twice."""
    rows = [c for c in claims.get(prop) or [] if c.get("rank") != "deprecated"]
    for c in sorted(rows, key=lambda c: c.get("rank") != "preferred"):
        v = ((c.get("mainsnak") or {}).get("datavalue") or {}).get("value") or {}
        unit = (_KILOS if prop == "P2067" else _METRES).get(str(v.get("unit") or "").rsplit("/", 1)[-1])
        try:
            n = float(v.get("amount")) * (unit or 0)
        except (TypeError, ValueError):
            continue
        if n > 0:
            return 2 * n if prop == "P2120" else n
    return None


def _size(s):
    m = _SIZE.match(s)
    if not m or not _for_the_world(s) or not _load()["web"]:
        return None
    what, props = m.group("what").strip(), _ASKS_FOR[m.group("how") or m.group("noun")]
    try:
        api = "https://www.wikidata.org/w/api.php"
        found = _get(api, action="wbsearchentities", search=what, language="en", type="item", limit=5, format="json").get("search") or []
        hit = next((f for f in found if what in (str(f.get("label") or "").lower(), str((f.get("match") or {}).get("text") or "").lower())), None)       # only the best known of that name
        if hit is None:
            return None
        claims = ((_get(api, action="wbgetentities", ids=hit["id"], props="claims", format="json", MOST=8000000).get("entities") or {}).get(hit["id"]) or {}).get("claims") or {}
    except Exception as e:
        print("[lookups] wikidata: %s" % e)
        return None
    for p in props:
        n = _measured(claims, p)
        if n is None:
            continue
        name = (hit.get("label") or what) if hit.get("label", "")[:1].isupper() else what
        name = ("the " if re.search(r"\b(?:is|are|was|of) the %s$" % re.escape(what), s) and not name.lower().startswith("the ") else "") + name
        if p == "P2067":
            if n >= 1e7:
                return None                     # a number that nobody can say
            return "%s%s weighs about %s pounds, or %s kilograms, by Wikidata." % (name[:1].upper(), name[1:], _round(n / 0.45359237), _round(n))
        said = "%s miles" % _round(n / 1609.344) if n >= 1609 * 1.5 and p != "P2044" and p != "P2048" else "%s feet" % _round(n / 0.3048) if n >= 0.6 else "%s inches" % _round(n / 0.0254)
        metric = "%s kilometers" % _round(n / 1000) if n >= 2000 and p != "P2044" and p != "P2048" else "%s meters" % _round(n) if n >= 1 else "%s centimeters" % _round(n * 100)
        return "%s%s is about %s, or %s, by Wikidata." % (name[:1].upper(), name[1:], _IS[p].format(said), metric)
    return None


_NUMBERS_AND_NAMES = re.compile(r"^(?:who|when|where|which|how)\b|^what (?:year|date|country|city|state|planet|animal|language|element|metal)\b|^what (?:is|was|are|were) the (?:[\w-]+ ){1,4}(?:of|in)\b|^what (?:is|was) the [a-z]+est\b")


def _names_somebody(s):
    return re.search(r"\b(?:%s)\b" % "|".join(re.escape(str(n).lower()) for n in list(_KNOWS[0]()) + ["twisty"] if n), s)


def _for_the_world(s):
    return not _HERE.search(re.sub(r"^what do you know about|^tell me about", "", s)) and not _names_somebody(s)


def is_fact(text):
    """Whether this asks for a number, a name or a date from the world. What the small language model says to that is often made up."""
    s = _plain(text)
    return len(s) <= 200 and bool(_FACT.match(s) and _NUMBERS_AND_NAMES.match(s) or _SIZE.match(s)) and _for_the_world(s)


def _facts(s):
    m = _ABOUT.match(s)
    asked = bool(m) and m.group("ask") in ("look up", "search wikipedia for")
    if not m and not _FACT.match(s):
        return None
    words = m.group("what") if m else s
    want = _roots(words) - (set() if m and len(words.split()) < 3 else _LITTLE)
    if not want or not asked and not _for_the_world(s):
        return None
    if not _load()["web"]:
        return OFF if asked else None
    try:
        pages = _pages(words)
    except Exception as e:
        print("[lookups] wikipedia: %s" % e)
        return "I can't reach Wikipedia now. Maybe I have no internet." if asked else None
    of = re.search(r"([^\W\d_]+) of (?:the |an? )?([^\W\d_]+)", words)
    if m and not of:                            # what the page itself is about
        for title, text in pages[:3]:
            first, name = _sentences(text), _roots(title) - _LITTLE
            if want <= name | _LITTLE and len(name) <= len(want) + 1 or title == pages[0][0] and want <= _roots(first[0]):
                return "Wikipedia says: %s" % (first[0] if len(first[0]) > 200 or len(first) < 2 else " ".join(first[:2]))
    count = re.match(r"^(?:how |when )", s)
    for title, text in pages:                   # else one sentence that has every word of the question; the title may stand for some of them
        if title.startswith("List of "):
            continue
        for one in _sentences(text):
            got = _roots(one)
            if len(want) < 2 or len(one) > 400 or not want <= got | _roots(title) or not want & got - _roots(title) and not of:
                continue
            if of and not re.search(r"\b%s\b[^.]{0,60}\bof (?:the |an? )?%s" % tuple(re.escape(w) for w in of.groups()), one, re.I):
                continue                        # "capital punishment in France" is not the capital of France
            if not count or re.search(r"\d|\b(?:%s)\b" % "|".join(list(_ONES)[1:] + list(_TENS) + list(_BIG)), one.lower()):
                return "Wikipedia says: %s" % one
    return "I found nothing on Wikipedia that fits." if asked else None


def chat(text, web=True, facts=True):
    """(answer, where it is from), or (None, None) if this is about something else. facts=False: Wikipedia is not asked."""
    s = _plain(text)
    if not s or len(s) > 200:
        return None, None
    for ask, how in ((_clock, "his clock"), (_sum, "his calculator"), (_timer, "his timers")) + (((_weather, "Open-Meteo"),) + (((_size, "Wikidata"), (_facts, "Wikipedia")) if facts else ()) if web else ()):
        got = ask(s)
        if got:
            return got, how
    return None, None


NO_TIMERS, NO_TOWN = "I only set timers for my owner.", "I don't tell guests which town I am in. Ask me about the weather in a place, like \"weather in Paris\"."


def guest(text, facts=True):
    """The same for a guest, or None: nothing is set or changed, and the town where he is stays his."""
    s = _plain(text)
    if not s or len(s) > 200:
        return None
    t = digits(s)
    if _WANTS.match(t) or _OFF.match(t) or _LEFT.match(t) and "timer" in t or any(p.match(t) for p in _START):
        return NO_TIMERS
    m = next((m for m in (p.match(s) for p in _WEATHERS) if m), None)
    if m and not m.group("place"):
        return NO_TOWN
    return _clock(s) or _sum(s) or m and _weather(s) or (_for_the_world(s) and (_size(s) or _facts(s)) if facts else None) or None
