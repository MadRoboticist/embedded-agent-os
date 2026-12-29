#!/usr/bin/env python3
"""What a person means by a message that is no command, right after he couldn't do what he was told.

"Turn left." "I don't have control." Then somebody gives him control and says something like "okay, do it now", in whatever words. No list of
phrases tells him that. His local model guesses, and a guess never moves him: he asks whether he should. The answer is the truth, and only that
is kept (meanings.json, on the SSD). Words that a person has confirmed he understands at once the next time, and the model sees the ones most
like the new message as examples. So he learns how the people around him talk, and no answer is ever asked for twice.
Python 3.6 compatible. Test: test_meaning.py
"""
import json
import os
import re
import threading

PATH = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "meanings.json")
MOST = 400
SHOTS = 3                   # examples of either kind
GRAMMAR = 'root ::= "yes" | "no"\n'
_SYSTEM = ("A robot was told to do something, but it could not move at that moment. Now the person says something else. "
           "Does the person want the robot to do it now? Answer yes or no.")
# To show the model what is asked, until there are answers of real people. They decide nothing.
_START = [("wave your right arm", "you can go ahead with that now", True), ("turn right", "what is that on the floor", False),
          ("drive forward", "forget about it", False)]
_lock = threading.Lock()
_known = None               # {message: [what he was told, whether that was meant]}


def _plain(text):
    return " ".join(re.sub(r"[^\w' ]", " ", str(text).lower()).split())


def _load():
    global _known
    if _known is None:
        try:
            with open(PATH, encoding="utf-8") as f:
                _known = dict((str(k), [str(v[0]), bool(v[1])]) for k, v in json.load(f).items())
        except (OSError, IOError):
            _known = {}
        except (ValueError, AttributeError, IndexError, TypeError) as e:
            print("[meaning] %s can't be read: %s" % (PATH, e))
            _known = {}
    return _known


def learn(told, text, meant):
    """A person has said whether this message meant: do now what you were told."""
    with _lock:
        known = _load()
        known.pop(_plain(text), None)
        known[_plain(text)] = [_plain(told), bool(meant)]
        while len(known) > MOST:
            known.pop(next(iter(known)))
        try:
            with open(PATH + ".tmp", "w", encoding="utf-8") as f:
                json.dump(known, f, indent=1)
            os.replace(PATH + ".tmp", PATH)
        except (OSError, IOError) as e:
            print("[meaning] not saved: %s" % e)


def wrong(text):
    """What he did after this message was rated Bad: then it doesn't mean that. Returns whether he had learned it."""
    with _lock:
        got = _load().get(_plain(text))
    if not got or not got[1]:
        return False
    learn(got[0], text, False)
    return True


def _like(a, b):
    a, b = set(a.split()), set(b.split())
    return len(a & b) / max(1.0, (len(a) * len(b)) ** 0.5)


def same(told, text, chat):
    """Whether this message asks him to do now what he was told: "yes" if a person has confirmed these words, "maybe" if his model thinks so,
    or None. chat(messages, grammar) returns the model's reply; None: go by confirmed words only."""
    text, told = _plain(text), _plain(told)
    with _lock:
        known = dict(_load())
    if text in known:
        return "yes" if known[text][1] else None
    if chat is None:
        return None
    shots = []
    for meant in (True, False):
        some = sorted((k for k, v in known.items() if v[1] == meant), key=lambda k: -_like(k, text))[:SHOTS]
        shots += [(known[k][0], k, meant) for k in some] or [s for s in _START if s[2] == meant]
    ask = lambda a, b: "It was told: \"%s\". Now the person says: \"%s\"" % (a, b)
    messages = [{"role": "system", "content": _SYSTEM}]
    for a, b, meant in sorted(shots, key=lambda s: _like(s[1], text)):         # the one most like it comes last
        messages += [{"role": "user", "content": ask(a, b)}, {"role": "assistant", "content": "yes" if meant else "no"}]
    messages.append({"role": "user", "content": ask(told, text)})
    return "maybe" if _plain(chat(messages, GRAMMAR)).startswith("yes") else None
