#!/usr/bin/env python3
"""meaning.py with a pretended model."""
import os
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import meaning  # noqa: E402

bad = [0]


def check(what, ok, more=""):
    print(("ok   " if ok else "FAIL ") + what + ("" if ok else "   %s" % (more,)))
    bad[0] += not ok


seen = []


def chat(messages, grammar):
    seen.append(messages)
    return "yes"


check("a guess is only a maybe", meaning.same("turn left", "You may do that now.", chat) == "maybe")
check("it is shown both kinds of example", set(m["content"] for m in seen[0] if m["role"] == "assistant") == set(("yes", "no")))
meaning.learn("turn left", "You may do that now.", True)
meaning.learn("turn left", "Where is the dog?", False)
check("confirmed words need no model", meaning.same("drive forward", "you may do that NOW", None) == "yes" and meaning.same("x", "where is the dog", None) is None and len(seen) == 1)
meaning._known = None
check("and are still there after a restart", meaning.same("x", "you may do that now", None) == "yes")
meaning.same("wave", "you may do this now then", chat)
check("the model sees the answer to the most similar message last", "you may do that now" in seen[-1][-3]["content"] and seen[-1][-2]["content"] == "yes", seen[-1])
check("what was rated Bad doesn't mean it any more", meaning.wrong("You may do that now") and meaning.same("x", "you may do that now", None) is None and not meaning.wrong("never heard"))
for i in range(meaning.MOST + 5):
    meaning.learn("a", "words %d" % i, True)
check("it doesn't grow without end", len(meaning._known) == meaning.MOST)
with open(meaning.PATH, "w") as f:
    f.write("[broken")
meaning._known = None
check("a broken file is no crash", meaning.same("a", "words 3", chat) == "maybe")
print("%d failed" % bad[0])
raise SystemExit(bad[0] > 0)
