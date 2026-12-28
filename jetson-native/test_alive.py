#!/usr/bin/env python3
"""alive.py: what is left to read after he was switched off the hard way."""
import io
import os
import sys
import tempfile
import zipfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import alive

bad = 0


def check(name, ok, info=""):
    global bad
    bad += not ok
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else info))


a = alive.start([lambda: "Wi-Fi Garage", lambda: 1 / 0, lambda: ""])
check("nothing before the first start", alive.state() == {"before": "", "cut": False})
a.note()
line = a.last()
check("a line", "Wi-Fi Garage; ? division" in line and "MB free" in line and "load" in line, line)
b = alive.start([])
check("cut off: said, with how he was last", alive.state()["cut"] and alive.state()["before"] == line, alive.state())
alive.stop()
alive.start([])
check("ended in good order: not cut", not alive.state()["cut"], alive.state())
with open(alive.PATH, "ab") as f:
    f.write(b"x" * 99 + b"\n" + (b"y" * 99 + b"\n") * 11000)
b.note("last one")
check("it doesn't grow for ever", os.path.getsize(alive.PATH) < alive.MOST and alive.Alive.last() == "last one")
with open(os.path.join(alive.ROOT, "agent.log"), "w") as f:
    f.write("hello")
with open(os.path.join(alive.ROOT, "agent.log.old"), "w") as f:
    f.write("before")
z = zipfile.ZipFile(io.BytesIO(alive.log()))
check("the logs in one file, also of the time before this start", z.namelist() == ["alive.log", "agent.log", "agent.log.old"] and z.read("agent.log") == b"hello")
alive.PATH = "/nonexistent/x"
b.note()
check("no disk, no harm", True)
print("RESULT", "failed" if bad else "all passed")
sys.exit(1 if bad else 0)
