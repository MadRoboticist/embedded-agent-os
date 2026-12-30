#!/usr/bin/env python3
"""The terminal of his page, with a made-up login instead of su, and how full the drives are."""
import os
import shutil
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import drives
import terminal

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


HERE = tempfile.mkdtemp()
LOGIN = os.path.join(HERE, "login.sh")
with open(LOGIN, "w") as f:
    f.write('printf "Password: "; stty -echo; read p; stty echo; echo; [ "$p" = "right" ] || { echo "Authentication failure"; exit 1; }\n'
            'echo "keys: [$XAI_API_KEY]"; exec bash --norc --noprofile -i\n')
os.environ["XAI_API_KEY"] = "secret-key"
now = [100.0]
T = terminal.Terminal(lambda: (["setsid", "-c", "bash", LOGIN], ""), lambda: now[0])
terminal.WAIT_S = 0.3


def until(i, words, s=8.0):
    text, at, end, r = "", 0, time.time() + s, {}
    while time.time() < end:
        r = T.act({"do": "read", "id": i, "since": at})
        if not r["ok"]:
            break
        text, at = text + r["text"], r["at"]
        if words in text or r["over"]:
            break
    return text, r


r = T.act({"do": "open", "cols": 60})
i = r["id"]
text, _ = until(i, "Password: ")
time.sleep(0.2)
check("it asks for the password first, and the page hides it", "Password: " in text and T.act({"do": "read", "id": i, "since": 0})["hidden"])
T.act({"do": "write", "id": i, "text": "right\n"})
text, _ = until(i, "keys: ")
check("the password isn't shown, and his API keys aren't there", "right" not in text and "keys: []" in text, text)
T.act({"do": "write", "id": i, "text": "echo $((6*7)) gr\u00fc\u00df; stty size\n"})
text, r = until(i, "40 60")
check("commands work, in the width of the page", "42 gr\u00fc\u00df" in text and "40 60" in text and not r["hidden"], repr((text, r)))
T.act({"do": "write", "id": i, "text": "sleep 50\n"})
time.sleep(0.4)
T.act({"do": "write", "id": i, "text": "\x03"})
T.act({"do": "write", "id": i, "text": "echo ba''ck\n"})
now[0] += terminal.IN_S + 1
check("Ctrl+C ends what runs", "back" in until(i, "back")[0])
check("nobody gets in with another number", not T.act({"do": "write", "id": "x", "text": "id\n"})["ok"] and not T.act({"do": "read", "id": None})["ok"] and not T.act({"do": "read"})["ok"])
T.act({"do": "write", "id": i, "text": "head -c 400000 /dev/zero | tr '\\0' x; echo; echo en''d\n"})
time.sleep(1.5)
r = T.act({"do": "read", "id": i, "since": 0})
check("it keeps only the end of very much text", len(r["text"]) <= terminal.KEEP and "end" in r["text"][-60:], len(r["text"]))
pid, old = T.shell.run.pid, T.shell
T.act({"do": "close", "id": i})
time.sleep(0.8)
check("closed: nothing goes on running", old.run.poll() is not None and old.fd == -1 and not os.path.exists("/proc/%d" % pid))
check("the right password doesn't count as a wrong one", not T._wrong)
for k in range(terminal.TRIES - 1):
    i = T.act({"do": "open"})["id"]
    until(i, "Password: ")
    time.sleep(0.2)
    T.act({"do": "write", "id": i, "text": "wrong\n"})
    text, r = until(i, "nothing")
check("a wrong password: it ends", r["over"] and "failure" in text, (text, r))
i = T.act({"do": "open"})["id"]
T.act({"do": "write", "id": i, "text": "wrong\n"})
r = T.act({"do": "open"})                       # without waiting for the answer
check("after five of them it stays closed for a while", not r["ok"] and "10 minutes" in r["error"], r)
now[0] += terminal.WITHIN_S + 1
check("and then opens again", T.act({"do": "open"})["ok"])
T.stop()
geteuid, os.geteuid = os.geteuid, lambda: 0
check("not as root, where nobody would be asked", terminal.command()[0] is None)
os.geteuid = lambda: 1
check("otherwise by su", terminal.command()[0][2:4] == ["su", "-l"])
os.geteuid = geteuid

# The drives
SYS = os.path.join(HERE, "block")
for name, size, more in (("mmcblk0", 30535680, {"device/type": "MMC"}), ("mmcblk0boot0", 8192, {}), ("sda", 250069680, {"device/model": "Test SSD", "queue/rotational": "0"}), ("loop0", 0, {}), ("zram0", 100, {})):
    for path, text in dict(more, size=str(size)).items():
        p = os.path.join(SYS, name, path)
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, "w") as f:
            f.write(text + "\n")


class St(object):
    def __init__(self, **k):
        self.__dict__.update(k)


PLACES = {"/": (1, 1000, 100), "/mnt/ssd": (2, 30000, 20000), "/home/x/moved": (2, 30000, 20000), "/data": (2, 0, 0)}
real, drives.SYS, drives.MOUNTS = (os.stat, os.statvfs, os.path.realpath), SYS, os.path.join(HERE, "mounts")
with open(drives.MOUNTS, "w") as f:
    f.write("/dev/root / ext4 rw 0 0\n/dev/sda1 /mnt/ssd ext4 rw 0 0\n/dev/sda1 /home/x/moved ext4 rw 0 0\nproc /proc proc rw 0 0\n")
os.stat = lambda p, *a, **k: St(st_dev=PLACES[p][0]) if p in PLACES else real[0](p, *a, **k)
os.statvfs = lambda p: St(f_blocks=PLACES[p][1], f_bfree=PLACES[p][2], f_bavail=PLACES[p][2], f_frsize=1000000)
os.path.realpath = lambda p, *a: "/sys/devices/x/mmcblk0/mmcblk0p1" if p.startswith("/sys/dev/block/") else p
got = drives.look("/data")
os.stat, os.statvfs, os.path.realpath = real
check("eMMC and SSD, and nothing else", [(d["kind"], d["at"]) for d in got] == [("Built-in memory (eMMC)", ["/"]), ("SSD", ["/mnt/ssd"])], got)
check("how full, each counted once", [(d["used"], d["free"]) for d in got] == [(900000000, 100000000), (10000000000, 20000000000)], got)
check("and where his data lies", [d["his"] for d in got] == [False, True] and got[1]["model"] == "Test SSD", got)
shutil.rmtree(HERE)
print("RESULT %d passed, %d failed" % (good, bad))
sys.exit(1 if bad else 0)
