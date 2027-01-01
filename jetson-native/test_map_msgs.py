"""Mapping task results reach the HUD, and a poor laser fit no longer counts as knowing the place."""
import time
import map_msgs
import walls


class Drive(object):
    def __init__(self, state, note, failed=False):
        self.s = {"state": state, "note": note, "failed": failed}

    def show(self):
        return self.s


def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name)
    if not ok:
        raise SystemExit(1)


map_msgs.forget()
d = Drive("", "That is too complicated for me, I found no way in time.", True)
got = map_msgs.gather(d)
check("a failed look for a way is told", got and got["text"].startswith("That is too complicated") and got["err"])

map_msgs.forget()
d = Drive("looking", "Looking for a way to the spot you tapped...")
got = map_msgs.gather(d)
check("looking is told while it goes on", got and got["active"])

map_msgs.forget()
d = Drive("", "I don't fit there.", True)
got = map_msgs.gather(d)
check("I don't fit there is told", got and got["text"] == "I don't fit there." and got["err"])


class W(object):
    def __init__(self):
        self._fit = 0.3
        self._good = 0.0
        self.him = self

    def placed(self):
        return True

    def _mine(self):
        return True

    def _clock(self):
        return 1.0


w = W()
check("a poor laser fit is not sure", not walls.Walls.sure(w))
w._fit = 0.8
check("a good laser fit is sure", walls.Walls.sure(w))
w._fit = None
check("no fit yet keeps the old rule", walls.Walls.sure(w))
print("all ok")
