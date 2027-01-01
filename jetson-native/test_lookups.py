#!/usr/bin/env python3
"""lookups.py with a pretended internet and clock. Run: python3 jetson-native/test_lookups.py"""
import datetime
import json
import os
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import lookups as lu  # noqa: E402

bad = [0]


def check(what, ok, more=""):
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else "   %s" % (more,)))
    bad[0] += not ok


def says(text):
    return lu.chat(text)[0]


def all_say(what, pairs):
    wrong = [(q, says(q), a) for q, a in pairs if says(q) != a]
    check(what, not wrong, wrong)


T = [datetime.datetime(2026, 12, 30, 15, 5).timestamp()]
lu._now = lambda: T[0]
ASKED = []
PAGES = []
THINGS = {"moon": [("Q405", "Moon"), ("Q9", "moon")], "space needle": [("Q243", "Space Needle")], "earth": [("Q2", "Earth")], "door": [("Q36794", "door"), ("Q1", "The Door")], "blue whale": [("Q42196", "blue whale")]}


def claim(amount, unit, rank="normal"):
    return {"rank": rank, "mainsnak": {"snaktype": "value", "datavalue": {"value": {"amount": amount, "unit": "http://www.wikidata.org/entity/" + unit}, "type": "quantity"}}}


SIZES = {"Q405": {"P2386": [claim("+3474.8", "Q828224")], "P2067": [claim("+7.3", "Q613726")]}, "Q243": {"P2048": [claim("+312", "Q11573"), claim("+300", "Q11573", "deprecated"), claim("+330", "Q11573", "preferred")]},
         "Q2": {"P2120": [claim("+6371", "Q828224")]}, "Q1": {"P2049": [claim("+80", "Q174728")]}, "Q42196": {"P2067": [claim("+150000", "Q11570")], "P2043": [{"rank": "normal", "mainsnak": {"snaktype": "somevalue"}}, claim("+25", "Q11573")]}}


def web(url, **q):
    ASKED.append((url, q))
    if "geocoding" in url:
        known = {"Wichita, Kansas": ("Wichita", "Kansas", "US", "United States"), "wichita, kansas": ("Wichita", "Kansas", "US", "United States"), "paris": ("Paris", "Ile-de-France", "FR", "France")}
        k = known.get(q["name"])
        return {"results": [{"name": k[0], "admin1": k[1], "country_code": k[2], "country": k[3], "latitude": 1.0 + len(k[0]), "longitude": 2.0}]} if k else {}
    if "open-meteo" in url:
        return {"current": {"temperature_2m": 41.3, "apparent_temperature": 33.0, "weather_code": 3, "wind_speed_10m": 12.4},
                "daily": {"weather_code": [3, 73], "temperature_2m_max": [45.1, 30.0], "temperature_2m_min": [28.0, 19.6], "precipitation_probability_max": [10, None]}}
    if "wikidata" in url:
        if q["action"] == "wbsearchentities":
            return {"search": [{"id": i, "label": l, "match": {"type": "label", "text": l}} for i, l in THINGS.get(q["search"], [])]}
        return {"entities": {q["ids"]: {"claims": SIZES.get(q["ids"], {})}}}
    return {"query": {"pages": dict((str(i), {"index": i, "title": t, "extract": e, "pageprops": {"disambiguation": ""} if "may refer" in e else {}}) for i, (t, e) in enumerate(PAGES))}} if PAGES else {}


lu._get = web

all_say("the clock", [("What time is it?", "It is 3:05 PM."), ("Twisty, can you tell me what time it is", None), ("what's the time", "It is 3:05 PM."), ("what day is it today", "Today is Wednesday, December 30, 2026."),
                      ("what is the date tomorrow", "Tomorrow is Thursday, December 31, 2026."), ("what day was it yesterday", "Yesterday was Tuesday, December 29, 2026."), ("what year is it", "It is 2026."), ("what is today's date", "Today is Wednesday, December 30, 2026.")])
T[0], keep = 1000.0, T[0]
check("a clock that was never set is not believed", "isn't set" in says("what time is it"))
T[0] = keep

all_say("sums", [("what is 17 times 23", "That is 391."), ("seventeen times twenty three", "That is 391."), ("what is two plus two", "That is 4."), ("how much is nine times three", "That is 27."), ("what's 15% of 80", "That is 12."),
                 ("what is fifteen percent of eighty", "That is 12."), ("10 divided by 4", "That is 2.5."), ("10 / 3", "That is about 3.3333."), ("what is 2 + 3 * 4", "That is 14."), ("(2+3)*4", "That is 20."), ("what is 12 squared", "That is 144."),
                 ("square root of 144", "That is 12."), ("what is 1,200 plus 5", "That is 1,205."), ("5 minus 8", "That is -3."), ("8 divided by 0", "Nothing can be divided by zero."), ("one hundred and five minus five", "That is 100."),
                 ("three point five times two", "That is 7."), ("two thousand three hundred plus one", "That is 2,301."), ("1 divided by 3", "That is about 0.3333.")])
all_say("no sums", [(q, None) for q in ("5", "what is 9/11", "24/7", "call 555-1234", "12-25", "10-4", "2 times", "drive 2 times", "12/30/2026", "what is a plus", "two", "1 2 + 3", "(2+3", "2+3)", "what is minus")])

check("a timer", says("set a timer for ten minutes") == "OK, 10 minutes from now.")
all_say("other ways", [("remind me in half an hour to check the oven", "OK, I'll remind you in 30 minutes: check the oven."), ("remind me to call my mom in 1 hour and 5 minutes", "OK, I'll remind you in 1 hour and 5 minutes: call your mom."),
                       ("set a timer for an hour and a half", "OK, 1 hour and 30 minutes from now."), ("start a 90 second timer", "OK, 1 minute and 30 seconds from now.")])
lu._SET[0]["timers"] = lu._SET[0]["timers"][:2]
lu._save()
T[0] += 60
check("how long is left", says("how much time is left") == "9 minutes left, 29 minutes (check the oven) left.".replace(" left, ", ", "), says("how much time is left"))
told = []
lu._TELL[0] = lambda text: told.append(text) or True
check("not too early", abs(lu.ring() - 540) < 1 and not told)
lu._SET[0] = None                       # a restart
T[0] += 545
lu.ring()
check("it rings, also after a restart, and once", told == ["Your timer for 10 minutes is over."], told)
lu.ring()
T[0] += 3600
lu.ring()
check("late, he says so", len(told) == 2 and told[1].startswith("It is time: check the oven. I'm late, it was over at 3:35 PM"), told)
check("none left", says("cancel the timer") == "No timer is running." and lu.ring() is None)
says("set a timer for 1 minute")
lu._TELL[0] = lambda text: 1 / 0
T[0] += 61
check("one that could not be told is kept", lu.ring() is not None and len(lu._SET[0]["timers"]) == 1)
check("canceled", says("cancel all timers") == "OK, the timer is off." and not lu._SET[0]["timers"])
check("what he can't do he says", "length of time" in says("set an alarm for 5 pm") and "length of time" in says("remind me tomorrow to buy milk"))
check("too long", "7 days" in says("set a timer for 900 hours"))

n = len(ASKED)
check("without a town he asks for it", "which town" in says("what's the weather like today") and len(ASKED) == n)
check("the town", says("you live in wichita kansas") == "OK, I'll remember that we are in Wichita, Kansas.", says("you live in wichita kansas"))
want = "In Wichita, Kansas it is 41 degrees and overcast, and feels like 33, with wind of 12 miles an hour. Today: a high of 45 and a low of 28, and a 10% chance of rain or snow."
wrong = [(q, says(q)) for q in ("what's the weather", "How is the weather today?", "how cold is it outside", "is it going to rain", "do I need an umbrella today", "what is the temperature outside", "weather") if says(q) != want]
check("the weather", not wrong, wrong)
check("asked for once in ten minutes", sum("v1/forecast" in u for u, _ in ASKED) == 1)
check("tomorrow, and without a chance of rain", says("will it snow tomorrow") == "Tomorrow in Wichita, Kansas: snow, a high of 30 and a low of 20.", says("will it snow tomorrow"))
check("elsewhere, in Celsius", "Paris, Ile-de-France, France it is 41 degrees Celsius" in says("what's the weather in Paris") and ASKED[-1][1]["temperature_unit"] == "celsius", says("what's the weather in Paris"))
check("no such place", says("what's the weather in Nowhereville") == "I found no place called nowhereville.")
all_say("not the weather", [(q, None) for q in ("you are great", "is it a dog", "is it hot in this room", "how cold is the fridge", "you are in the way", "is it going to work")])

PAGES[:] = [("Nikola Tesla", "Nikola Tesla (Serbian Cyrillic: X (Y); 10 July 1856) was an engineer. He was born in Smiljan. He moved to the U.S. in 1884.")]
for q in ("who was Nikola Tesla?", "look up Nikola Tesla", "tell me about nikola tesla", "Twisty, what do you know about Nikola Tesla"):
    check(q, lu.chat(q) == ("Wikipedia says: Nikola Tesla was an engineer. He was born in Smiljan.", "Wikipedia"), says(q))
PAGES[:] = [("List of capitals of France", "This is a chronological list of capitals of France."), ("Capital punishment in France", "Capital punishment in France is banned by the Constitution of the French Republic."), ("Paris", "Paris is the capital and largest city of France. It lies on the Seine.")]
check("one sentence that has all of it", says("what is the capital of France") == "Wikipedia says: Paris is the capital and largest city of France.", says("what is the capital of France"))
PAGES[:] = [("Hamlet", "The Tragedy of Hamlet is a tragedy written by William Shakespeare around 1600. It is long.")]
check("who wrote it", "Shakespeare" in says("who wrote Hamlet"), says("who wrote Hamlet"))
PAGES[:] = [("Eiffel Tower", "The Eiffel Tower is a lattice tower in Paris. It was built from 1887 to 1889. The tower is 330 metres tall.")]
check("the title may stand for some of the words", says("how tall is the Eiffel Tower") == "Wikipedia says: The tower is 330 metres tall." and says("how heavy is the Eiffel Tower") is None, says("how tall is the Eiffel Tower"))
PAGES[:] = [("Something else", "Something else is not what was meant.")]
check("nothing that fits: the model may answer", says("how do airplanes fly") is None and says("how many legs does a spider have") is None and says("who is Zebulon") is None)
check("unless he was told to look", says("look up zebulon pike") == "I found nothing on Wikipedia that fits.")
PAGES[:] = [("Mercury", "Mercury may refer to: a planet.")]
check("a page of meanings is no answer", says("what is mercury") is None)
lu._KNOWS[0] = lambda: ["Eric"]
n = len(ASKED)
private = ["who is Eric", "tell me about Eric", "who are you", "what is your name", "what do you see", "what is that", "what is this thing", "who is my wife", "where is my phone", "tell me about yourself", "what did I tell you", "what is in front of you",
           "how many people are in the room", "what is the password for the router", "tell me a joke", "hello", "how are you", "drive forward", "what is on the left", "I love you", "what do you know about me", "who is there", "when is he coming back"]
got = [(q, says(q)) for q in private if says(q)]
check("nothing personal leaves him", len(ASKED) == n and not got, (ASKED[n:], got))

PAGES = []
all_say("sizes", [("How wide is the moon?", "The Moon is about 2,159 miles across, or 3,475 kilometers, by Wikidata."), ("what is the diameter of the moon", "The Moon is about 2,159 miles across, or 3,475 kilometers, by Wikidata."),
                  ("how tall is the Space Needle", "The Space Needle is about 1,083 feet tall, or 330 meters, by Wikidata."), ("how big is the earth", "The Earth is about 7,918 miles across, or 12,742 kilometers, by Wikidata."),
                  ("how long is a blue whale", "Blue whale is about 82 feet long, or 25 meters, by Wikidata."), ("how heavy is a blue whale", "Blue whale weighs about 330,693 pounds, or 150,000 kilograms, by Wikidata."),
                  ("how wide is the door", None), ("how heavy is the moon", None), ("how deep is a zorb", None)])
n = len(ASKED)
check("how big he or a thing here is: nobody is asked", not [q for q in ("how wide are you", "how tall is Eric", "how wide is this box", "how long is your arm") if says(q)] and len(ASKED) == n, ASKED[n:])
check("what is a fact about the world", lu.is_fact("how wide is the moon") and lu.is_fact("who wrote Hamlet") and not lu.is_fact("how are you") and not lu.is_fact("what is your name") and not lu.is_fact("tell me a story"))
lu.configure({"town": "paris"})
before = json.dumps(lu._load(), sort_keys=True)
got = [lu.guest(q) for q in ("set a timer for 5 minutes", "remind me in 10 minutes to eat", "cancel all timers", "how much time is left on the timer")]
check("a guest sets no timers", got == [lu.NO_TIMERS] * 4, got)
check("nor hears where he is", lu.guest("what's the weather") == lu.guest("is it going to rain") == lu.NO_TOWN and lu.guest("you live in Wichita, Kansas") is None and json.dumps(lu._load(), sort_keys=True) == before, lu.guest("what's the weather"))
check("but may ask the rest", lu.guest("what's the weather in Paris").startswith("In Paris") and lu.guest("what is 2 plus 2") == "That is 4." and lu.guest("what time is it").startswith("It is ") and "2,159 miles" in lu.guest("how wide is the moon"), lu.guest("what's the weather in Paris"))
n = len(ASKED)
check("nothing about people he knows", lu.guest("look up Eric") is None and lu.guest("who is Eric") is None and len(ASKED) == n)
lu.configure({"town": ""})

r = lu.configure({"web": False})
n = len(ASKED)
check("switched off", r["ok"] and not r["web"] and says("who was Nikola Tesla") is None and says("what's the weather") == lu.OFF and says("look up Tesla") == lu.OFF and says("what is 2 plus 2") == "That is 4." and len(ASKED) == n)
check("and the page is told why no town", not lu.configure({"town": "paris"})["ok"])
lu.configure({"web": True})
check("a town from the page", lu.configure({"town": "paris"})["town"].startswith("Paris") and not lu.configure({"town": "Nowhereville"})["ok"] and lu.state()["town"].startswith("Paris") and lu.configure({"town": ""})["town"] == "")


def down(url, **q):
    raise OSError("no internet")


lu._get = down
lu._WEATHER.clear()
check("without internet", "no internet" in says("what's the weather in Paris") and "no internet" in says("look up Tesla") and says("who was Nikola Tesla") is None and "can't reach" in lu.configure({"town": "paris"})["error"])
with open(lu.PATH, "w") as f:
    f.write("[broken")
lu._SET[0] = None
check("a broken file is no crash", lu.state()["web"] and says("cancel the timer") == "No timer is running.")
with open(lu.PATH, "w") as f:
    json.dump({"timers": [{"at": "x"}, 5], "home": {"name": "x"}}, f)
lu._SET[0] = None
check("nor is one with nonsense in it", lu.state()["town"] == "" and lu.state()["timers"] == [])
print("%d failed" % bad[0])
raise SystemExit(bad[0] > 0)
