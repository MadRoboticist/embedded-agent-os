#!/usr/bin/env python3
"""update.py with a real git remote and the real start_agent.sh, around a stand-in agent."""
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
PASS = FAIL = 0
with socket.socket() as free:       # not a fixed one: an agent left by a run that was killed would answer there in place of the new one
    free.bind(("127.0.0.1", 0))
    PORT = free.getsockname()[1]


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


T = tempfile.mkdtemp(prefix="upd-")
ENV = dict(os.environ, HOME=T, AGENT_UNIT=T + "/twisty.service", AGENT_UPDATE_LOOK_S="1", ROBOT_DIAL="7", AGENT_WEIGHTS_ROOT=T + "/weights", AGENT_PORT=str(PORT), LLAMA_SERVER=T + "/llama", PATH=T + "/bin:" + os.environ["PATH"],
           GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t")
AGENT = '''import json, os, sys, threading
from http.server import BaseHTTPRequestHandler, HTTPServer
import update
VERSION = "%s"
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def out(self, d):
        b = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)
    def do_GET(self): self.out(dict(update.status(), v=VERSION))
    def do_POST(self):
        d = json.loads(self.rfile.read(int(self.headers["Content-Length"])).decode())
        if d.get("check"): self.out(update.status(fetch=True, firmware=d.get("fw"))); return
        if d.get("dot"): self.out({"n": update.WAITING[0]}); return
        if d.get("restart"):
            r = update.request_restart(); self.out(r); threading.Thread(target=self.server.shutdown).start(); return
        if d.get("delete"): self.out(update.delete_finished(d["delete"])); return
        if d.get("base"): self.out(update.switch_base(d["base"])); return
        if d.get("page"): self.out(update.update_page(d.get("branch"))); return
        r = update.request(d.get("pull"), d.get("scripts"), d.get("branch")); self.out(r)
        if r["ok"]: threading.Thread(target=self.server.shutdown).start()
if __name__ == "__main__":
    HTTPServer.allow_reuse_address = True
    s = HTTPServer(("127.0.0.1", int(os.environ["AGENT_PORT"])), H); update.confirm_later(); update.look_for_updates(); s.serve_forever(); s.server_close()
'''


def sh(cmd, cwd=None):
    p = subprocess.run(cmd, shell=True, cwd=cwd, env=ENV, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    return p.stdout.decode().strip()


def write(path, text, mode=0o644):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)


def get(path="/", data=None):
    try:
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (PORT, path), data=json.dumps(data).encode() if data else None)
        return json.loads(urllib.request.urlopen(req, timeout=20).read().decode())
    except Exception:
        return {}


def wait(test, timeout=25):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.1)
    return False


def publish(agent, msg, extra=None):
    write(T + "/dev/jetson-native/agent_server.py", agent)
    for name, text in (extra or {}).items():
        write(T + "/dev/jetson-native/" + name, text)
    sh("git add -A && git commit -qm '%s' && git push -q" % msg, T + "/dev")


proc = None
try:
    # health checks say yes, so no model is started; sudo works; swap exists
    curl = shutil.which("curl")
    write(T + "/bin/curl", "#!/bin/bash\n[[ \"$*\" == *8080* ]] && exit 0\nexec %s \"$@\"\n" % curl, 0o755)
    write(T + "/bin/swapon", "#!/bin/bash\necho swapfile\n", 0o755)
    write(T + "/bin/sudo", "#!/bin/bash\n[ -e %s/nosudo ] && exit 1\n[ \"$1\" = -n ] && shift\nexec \"$@\"\n" % T, 0o755)
    write(T + "/llama", "#!/bin/bash\n", 0o755)
    write(T + "/weights/models/qwen2.5-0.5b-instruct-q4_k_m.gguf", "x")
    sh("git init -q --bare gh.git && git clone -q gh.git dev 2>&1", T)
    for f in ("run.sh", "start_agent.sh", "update.py"):
        os.makedirs(T + "/dev/jetson-native", exist_ok=True)
        shutil.copy(HERE + "/" + f, T + "/dev/jetson-native/" + f)
    sh("git checkout -qb main && git add -A && git commit -qm first && git push -qu origin main && git --git-dir ../gh.git symbolic-ref HEAD refs/heads/main", T + "/dev")
    publish(AGENT % 1, "version one", {"weight_index.py": "", "mine.txt": "original\n", "setup_speech.sh": "exit 1\n",
                                       ".gitignore": "__pycache__\n"})
    sh("git clone -q gh.git robot", T)
    R = T + "/robot"
    # the robot base repo next to it, with a stand-in arduino-cli
    ino = 'PSTR("STAT {\\"fw\\":%d,\\"connected\\":%%d")\n'
    sh("git init -q --bare base.git && git clone -q base.git basedev 2>&1", T)
    write(T + "/basedev/Twisty/Twisty.ino", ino % 4)
    write(T + "/basedev/Xbox/Xbox.ino", "one\n")
    for f in ("flash_mega.sh", "flash_common.sh", "flash_esp32.sh"):
        src = os.path.join(os.path.dirname(os.path.dirname(HERE)), "robot-base-controller", "scripts", f)
        if os.path.exists(src):
            write(T + "/basedev/scripts/" + f, open(src).read())
        else:
            write(T + "/basedev/scripts/" + f, "arduino-cli compile && git -C \"$(dirname \"$0\")/..\" rev-parse HEAD:Twisty > \"$(dirname \"$0\")/../.flashed_mega\"\n")
    write(T + "/basedev/.gitignore", ".flashed_mega\n.flashed_esp32\n")
    write(T + "/basedev/scripts/base_ports.py", "import os, sys\nif sys.argv[1] == 'esp32' and not os.path.exists('%s/esp'): sys.exit(1)\nprint('%s/port')\n" % (T, T))
    write(T + "/port", "")
    write(T + "/bin/fuser", "#!/bin/bash\nexit 1\n", 0o755)
    os.makedirs(T + "/lib")
    write(T + "/lib/serial.py", "")
    ENV["PYTHONPATH"] = T + "/lib"
    sh("git checkout -qb main && git add -A && git commit -qm base1 && git push -qu origin main && git --git-dir ../base.git symbolic-ref HEAD refs/heads/main", T + "/basedev")
    sh("git clone -q base.git robot-base-controller", T)
    mega = lambda s: [x for x in s["scripts"] if x["id"] == "mega"][0]
    proc = subprocess.Popen(["bash", R + "/jetson-native/run.sh", "--foreground"], env=ENV, stdout=open(T + "/out", "w"), stderr=subprocess.STDOUT, start_new_session=True)
    check("runs", wait(lambda: get().get("v") == "1"), open(T + "/out").read()[-800:])
    check("nothing new", get("/", {"check": 1})["changes"] == [] and get()["version"].endswith("version one"))

    dot = lambda n: get("/", {"dot": 1}) == {"n": n}
    check("nothing new: no dot", dot(0))
    publish(AGENT % 2, "version two", {"setup_speech.sh": "echo hello from the script; sleep 3; touch %s/ran\n" % T})
    check("he looks by himself, and the dot appears", wait(lambda: dot(1)))
    s = get("/", {"check": 1})
    check("shows what is new and which script it needs", s["changes"] == ["version two"] and [x["id"] for x in s["scripts"] if x["suggested"]] == ["speech"], s)
    check("unknown scripts are not accepted", not get("/", {"pull": False, "scripts": ["; rm -rf /", "../x"]})["ok"])
    write(R + "/jetson-native/notes.txt", "local\n")
    check("accepted", get("/", {"pull": True, "scripts": ["speech"]})["ok"])
    check("progress is shown while the agent is down", wait(lambda: "hello from the script" in get("/api/update").get("log", "")))
    check("the new version runs, after its script", wait(lambda: get().get("v") == "2") and os.path.exists(T + "/ran"))
    check("installed: no dot any more", wait(lambda: dot(0)))
    check("the result is shown", get()["last"]["ok"] and "version two" in get()["last"]["text"], get()["last"])
    check("own files are kept, same process", os.path.exists(R + "/jetson-native/notes.txt") and proc.poll() is None)

    # the network comes up later than he does
    sh("git remote set-url origin %s/nowhere" % T, R)
    time.sleep(2.5)
    check("GitHub can't be reached: no dot, and he goes on", dot(0))
    publish(AGENT % 2, "while he was offline", {"extra.txt": "x"})
    sh("git remote set-url origin %s/gh.git" % T, R)
    check("reached at last: the dot appears without anybody asking", wait(lambda: dot(1)))
    get("/", {"pull": True})
    check("installed too", wait(lambda: dot(0) and get()["changes"] == []))

    # only the web page: no restart
    boot, code = get()["boot"], open(R + "/jetson-native/agent_server.py").read()
    publish(code, "new page", {"web_ui.html": "page 1", "README.md": "doc", "test_x.py": ""})
    s = get("/", {"check": 1})
    check("a web page change is recognized", s["changes"] == ["new page"] and s["page_only"], s)
    r = get("/", {"page": 1})
    check("it is installed while the agent keeps running", r["ok"] and open(R + "/jetson-native/web_ui.html").read() == "page 1"
          and get()["boot"] == boot and "without a restart" in get()["last"]["text"] and get()["changes"] == [], (r, get().get("last")))
    publish(code, "page again", {"web_ui.html": "page 2"})
    check("page only once more", get("/", {"check": 1})["page_only"])
    publish(code + "# more\n", "code too")
    r = get("/", {"page": 1})
    check("code that arrived after the check is not installed", not r["ok"] and "needs a restart" in r["error"] and open(R + "/jetson-native/web_ui.html").read() == "page 1", r)
    check("and a restart is asked for", not get("/", {"check": 1})["page_only"])
    sh("git merge -q --ff-only @{upstream}", R)
    publish(code + "# more\n", "page after a pull by hand", {"web_ui.html": "page 3"})
    check("code pulled by hand still needs the restart", not get("/", {"check": 1})["page_only"])
    get("/", {"pull": True})
    check("which works as before", wait(lambda: get().get("boot", boot) != boot) and get()["v"] == "2" and get()["page_only"])

    boot, before = get()["boot"], get()["last"]
    get("/", {"restart": 1})
    check("Restart robot: it comes back by itself, nothing else changes", wait(lambda: get().get("boot", boot) != boot) and get()["last"] == before, (before, get().get("last")))

    s = get("/", {"check": 1})
    check("no arduino-cli: says so and refuses", "arduino-cli" in mega(s)["why"] and not get("/", {"pull": False, "scripts": ["mega"]})["ok"], mega(s))
    write(T + "/.local/bin/arduino-cli", "#!/bin/bash\n[ $1 = core ] && echo arduino:avr && exit 0\necho flashing $@\n[ -e %s/badflash ] && exit 1\necho x >> %s/flashes\nexit 0\n" % (T, T), 0o755)
    s = get("/", {"check": 1, "fw": 4})
    check("same firmware: possible, not suggested", not mega(s)["blocked"] and not mega(s)["suggested"], mega(s))
    check("older firmware on the board: suggested", mega(get("/", {"check": 1, "fw": 3}))["suggested"])
    write(T + "/basedev/Twisty/Twisty.ino", ino % 5)
    sh("git commit -qam 'new firmware' && git push -q", T + "/basedev")
    s = get("/", {"check": 1, "fw": 4})
    check("new firmware on GitHub is shown and suggested", s["base"]["changes"] == ["new firmware"] and mega(s)["suggested"], s["base"])
    last = lambda: get().get("last", {}).get("text", "")
    open(T + "/badflash", "w").close()
    get("/", {"pull": True, "scripts": ["mega"]})
    check("a failed flash is reported and stays suggested", wait(lambda: "robot base: failed" in last()) and mega(get("/", {"check": 1, "fw": 4}))["suggested"], last())
    check("the base files were updated", '5' in open(T + "/robot-base-controller/Twisty/Twisty.ino").read())
    os.remove(T + "/badflash")
    get("/", {"pull": False, "scripts": ["mega"]})
    check("the Mega is flashed from the web UI", wait(lambda: "Mega flashed" in last()) and os.path.exists(T + "/flashes"), last())
    check("then it is up to date", not mega(get("/", {"check": 1, "fw": 5}))["suggested"])
    esp = lambda s: [x for x in s["scripts"] if x["id"] == "esp32"][0]
    s = esp(get("/", {"check": 1, "fw": 5}))
    check("ESP32 not plugged in: says what to do, not suggested", s["blocked"] and "Plug it into the TX1" in s["why"] and not s["suggested"]
          and not get("/", {"pull": False, "scripts": ["esp32"]})["ok"], s)
    open(T + "/esp", "w").close()
    s = esp(get("/", {"check": 1, "fw": 5}))
    check("plugged in: suggested", not s["blocked"] and s["suggested"], s)
    write(T + "/port2", "")         # with the laser scanner plugged in too, the port that xbox_link found is the one that is flashed
    write(R + "/jetson-native/xbox_link.py", "def find_port():\n    return '%s/port2'\n" % T)
    get("/", {"pull": False, "scripts": ["esp32"]})
    check("the ESP32 is flashed from the web UI", wait(lambda: "ESP32 flashed" in last()), last())
    check("on its own port", "Flashing the ESP32 on %s/port2" % T in get()["last"]["log"], get()["last"]["log"][-600:])
    os.remove(R + "/jetson-native/xbox_link.py")
    check("then it is not suggested again", not esp(get("/", {"check": 1, "fw": 5}))["suggested"])
    write(T + "/basedev/Twisty/Twisty.ino", ino % 5 + "// fix\n")
    sh("git commit -qam 'same number' && git push -q", T + "/basedev")
    check("a firmware change without a new number is noticed", mega(get("/", {"check": 1, "fw": 5}))["suggested"])
    if os.geteuid() == 0:
        # the agent runs as root, but the folder and the GitHub key belong to someone else
        base = T + "/robot-base-controller"
        write(T + "/bin/ssh", "#!/bin/bash\n[ $(id -un) = nobody ] || { echo 'Host key verification failed.' >&2; exit 255; }\nexec git-upload-pack %s/base.git\n" % T, 0o755)
        sh("chmod 755 %s; chown -R nobody %s %s/base.git; chown -R root %s/.git/objects" % (T, base, T, base))
        sh("git -c safe.directory='*' remote set-url origin git@git.test:x/base.git", base)
        s = get("/", {"check": 1, "fw": 5})
        check("a private repo is read as its owner", s["base"]["changes"] == ["same number"] and "error" not in s["base"], s["base"])
        check("no files of root are left in it", sh("find %s -user root" % base) == "")
        write(T + "/bin/ssh", "#!/bin/bash\necho 'Host key verification failed.' >&2\nexit 255\n", 0o755)
        s = get("/", {"check": 1, "fw": 5})
        check("else it says who has to log in", "as nobody and run once: cd %s && git pull" % base in s["base"].get("error", ""), s["base"])
        sh("chown -R root %s %s/base.git" % (base, T))
        sh("git remote set-url origin %s/base.git" % T, base)
    write(T + "/robot-base-controller/Twisty/Twisty.ino", "mine\n")
    flashed = len(open(T + "/flashes").readlines())
    get("/", {"pull": True, "scripts": ["mega"]})
    check("local edits there: nothing is overwritten or flashed", wait(lambda: "was not flashed" in last()) and len(open(T + "/flashes").readlines()) == flashed
          and open(T + "/robot-base-controller/Twisty/Twisty.ino").read() == "mine\n", last())

    publish("import nothing_like_this\n", "broken")
    get("/", {"pull": True})
    check("a version that does not load is not used", wait(lambda: "does not load" in get().get("last", {}).get("text", "")) and get()["v"] == "2", get().get("last"))
    publish(AGENT % 3 + "\n" if False else (AGENT % 3).replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    sys.exit(3)'), "crashes at start")
    get("/", {"pull": True})
    check("a version that stops at once is replaced", wait(lambda: "first minute" in get().get("last", {}).get("text", "")) and get()["v"] == "2", open(T + "/out").read()[-600:])
    publish(AGENT % 4, "version four", {"mine.txt": "theirs\n"})
    write(R + "/jetson-native/mine.txt", "my edit\n")
    get("/", {"pull": True})
    check("local edits are not overwritten", wait(lambda: "in the way" in get().get("last", {}).get("text", "")) and get()["v"] == "2"
          and open(R + "/jetson-native/mine.txt").read() == "my edit\n", get().get("last"))
    write(R + "/jetson-native/mine.txt", "original\n")
    open(T + "/nosudo", "w").close()
    check("without passwordless sudo scripts are refused", not get("/", {"pull": False, "scripts": ["speech"]})["ok"] and all(x["blocked"] for x in get()["scripts"] if x["id"] not in ("mega", "esp32", "trainer")))
    check("but updates work", get("/", {"pull": True})["ok"] and wait(lambda: get().get("v") == "4"))
    # another branch, to try something out
    sh("git checkout -q -- . && git config --replace-all remote.origin.fetch +refs/heads/main:refs/remotes/origin/main", T + "/robot-base-controller")
    sh("git config --replace-all remote.origin.fetch +refs/heads/main:refs/remotes/origin/main", R)
    on = lambda repo=R: sh("git rev-parse --abbrev-ref HEAD", repo)
    rev = lambda repo: sh("git rev-parse HEAD", repo)
    B = T + "/robot-base-controller"
    sh("git checkout -qb dev/try", T + "/dev")
    write(T + "/dev/jetson-native/agent_server.py", AGENT % "dev")
    sh("git commit -qam 'an experiment' && git push -qu origin dev/try", T + "/dev")
    sh("git checkout -q main && git checkout -qb dev/bad", T + "/dev")
    write(T + "/dev/jetson-native/agent_server.py", (AGENT % 9).replace('if __name__ == "__main__":', 'if __name__ == "__main__":\n    sys.exit(3)'))
    sh("git commit -qam 'a bad experiment' && git push -qu origin dev/bad", T + "/dev")
    sh("git checkout -q --orphan old && git rm -qrf . && touch x && git add x && git commit -qm old && git push -qu origin old && git checkout -q main", T + "/dev")
    sh("git checkout -qb dev/bad && mkdir -p Twisty Xbox && echo test > Xbox/Xbox.ino && echo test > Twisty/new.h && git add -A && git commit -qm 'other firmware' && git push -qu origin dev/bad && git checkout -q main", T + "/basedev")
    s = get("/", {"check": 1})
    check("the branches are offered, main first", s["branches"] == ["main", "dev/bad", "dev/try", "old"] and s["branch"] == "main", s.get("branches"))
    check("those of the robot base apart", s["base"]["branches"] == ["main", "dev/bad"] and s["base"]["branch"] == "main", s["base"])
    main_at = rev(R)
    check("only those", not get("/", {"branch": "--upload-pack=x"})["ok"] and not get("/", {"branch": "nope"})["ok"])
    get("/", {"branch": "dev/try"})
    check("he runs the other branch", wait(lambda: get().get("v") == "dev") and on() == "dev/try" and "dev/try now" in last(), last())
    check("the robot base stays on main", on(B) == "main")
    sh("git pull -q", B)
    boot, mine_at, base_was = get()["boot"], rev(R), rev(B)
    write(B + "/.flashed_mega", sh("git rev-parse HEAD:Twisty", B))
    check("the robot base goes to a branch that it has", not get("/", {"base": "dev/try"})["ok"] and not get("/", {"base": "--upload-pack=x"})["ok"] and on(B) == "main")
    r = get("/", {"base": "dev/bad"})
    s = get()
    check("alone, without a restart", r.get("ok") and on(B) == "dev/bad" and s["base"]["branch"] == "dev/bad" and (on(), rev(R), s["boot"]) == ("dev/try", mine_at, boot), r)
    check("other firmware is mentioned and offered", "Mega" in last() and [x["suggested"] for x in s["scripts"] if x["id"] == "mega"] == [True], last())
    write(T + "/dev/x.txt", "x")
    sh("git checkout -q dev/try && git add -A && git commit -qm 'more of it' && git push -q; git checkout -q main", T + "/dev")
    check("updates of that branch are found", wait(lambda: dot(1)) and get()["changes"] == ["more of it"], get().get("changes"))
    get("/", {"pull": True})
    check("and installed", wait(lambda: dot(0) and "more of it" in get().get("version", "")) and get()["v"] == "dev" and on() == "dev/try")
    listed = lambda: wait(lambda: get().get("branches"))
    listed()
    get("/", {"branch": "old"})
    check("a branch without the switch is refused", wait(lambda: "no way back" in last()) and on() == "dev/try" and get()["v"] == "dev", last())
    get("/", {"branch": "main"})
    check("back to main", wait(lambda: get().get("v") == "4") and on() == "main" and rev(R) == main_at, last())
    check("which leaves the robot base where it is", on(B) == "dev/bad")
    listed()
    check("until that goes back too", get("/", {"base": "main"}).get("ok") and on(B) == "main" and rev(B) == base_was and "Mega" not in last(), last())
    base_at = rev(B)
    listed()
    get("/", {"branch": "dev/bad"})
    check("a branch that stops at once: back to the one before", wait(lambda: "first minute" in last()) and get()["v"] == "4" and (on(), rev(R), on(B), rev(B)) == ("main", main_at, "main", base_at), (last(), on(), on(B)))
    check("a branch with other code needs a restart", listed() and get("/", {"page": 1, "branch": "dev/try"}).get("restart") and on() == "main")
    write(T + "/dev/jetson-native/web_ui.html", "another page")
    sh("git checkout -qb dev/page && git commit -qam 'only the page' && git push -qu origin dev/page && git checkout -q main", T + "/dev")
    get("/", {"check": 1})
    boot = get()["boot"]
    r = get("/", {"page": 1, "branch": "dev/page"})
    check("one with only another page does not", r.get("ok") and on() == "dev/page" and open(R + "/jetson-native/web_ui.html").read() == "another page" and get()["boot"] == boot and get()["branch"] == "dev/page", r)
    check("and back", get("/", {"page": 1, "branch": "main"}).get("ok") and on() == "main" and get()["boot"] == boot)
    get("/", {"branch": "dev/try"})
    wait(lambda: get().get("v") == "dev")
    sh("git push -q origin --delete dev/try", T + "/dev")
    check("a branch that was deleted says so", "no longer on GitHub" in get("/", {"check": 1}).get("error", ""), get("/", {"check": 1}).get("error"))
    listed()
    get("/", {"branch": "main"})
    check("and main is still there", wait(lambda: get().get("v") == "4") and on() == "main")
    # finished branches: offered, and deleted only when chosen
    D, G = T + "/dev", T + "/gh.git"
    # (work that starts from the middle of a branch that was merged long ago holds back only that one, not all since)
    sh("git checkout -qb f/old && git commit -q --allow-empty -m old1 && git checkout -qb f/onold && git commit -q --allow-empty -m onold && git push -q origin f/onold && git checkout -q main && git merge -q --no-ff -m m0 f/old", D)
    sh("git checkout -qb f/done && git commit -q --allow-empty -m done && git push -q origin f/done && git checkout -qb f/first main && git commit -q --allow-empty -m first && git push -q origin f/first", D)
    sh("git checkout -qb f/second && git commit -q --allow-empty -m second && git push -q origin f/second && git checkout -qb f/on main && git commit -q --allow-empty -m on && git push -q origin f/on", D)
    sh("git checkout -q main && git merge -q --no-ff -m m1 f/done && git merge -q --no-ff -m m2 f/first && git merge -q --no-ff -m m3 f/on && git push -q && git push -q origin main:f/new", D)
    sh("git checkout -qb f/later && git commit -q --allow-empty -m later && git push -q origin f/later && git checkout -q main", D)
    sh("git checkout -qb b/done && git commit -q --allow-empty -m bdone && git push -q origin b/done && git checkout -q main && git merge -q --no-ff -m bm b/done && git push -q", T + "/basedev")
    heads = lambda repo=G: set(sh("git for-each-ref --format='%(refname:lstrip=2)' refs/heads", repo).split())
    sh("git fetch -q && git checkout -q -b f/on --track origin/f/on", R)
    s = get("/", {"check": 1})
    all_of = s.get("finished", {})
    check("a finished branch is offered, not the one he is on, a new one, an unfinished one or one that another builds on", set(all_of) == {"f/done"}, all_of)
    sh("git checkout -q main", R)
    s = get("/", {"check": 1})
    check("the one he left is offered then, and that of the robot base apart", set(s["finished"]) == {"f/done", "f/on"} and set(s["base"]["finished"]) == {"b/done"}, (s["finished"], s["base"]))
    before = heads()
    check("looking deletes nothing", {"f/done", "f/on", "f/first", "f/new"} <= before)
    r = get("/", {"delete": {"agent": {"main": rev(D), "f/first": sh("git rev-parse f/first", D), "dev/bad": sh("git rev-parse dev/bad", D)}}})
    check("others can't be deleted this way", not r["ok"] and heads() == before, r)
    write(G + "/hooks/pre-receive", "#!/bin/bash\necho Permission to x denied to y\nexit 1\n", 0o755)
    r = get("/", {"delete": {"agent": {"f/done": all_of["f/done"]}}})
    check("a login that may not delete is reported", not r["ok"] and "not allowed" in r["error"] and heads() == before, r)
    os.remove(G + "/hooks/pre-receive")
    r = get("/", {"delete": {"agent": {"f/done": all_of["f/done"]}, "base": s["base"]["finished"]}})
    check("the chosen ones are deleted, and only those", r["ok"] and heads() == before - {"f/done"} and "b/done" not in heads(T + "/base.git") and all_of["f/done"][:9] in last(), r)
    check("and are not offered any more", set(get()["finished"]) == {"f/on"} and not get()["base"]["finished"])
    sh("git push -q origin main~2:refs/heads/f/again", D)
    sh("git config remote.origin.pushurl https://user:secret@127.0.0.1:9/x/gh.git", R)
    sh("git remote set-url origin %s/nobody/base.git" % T, B)
    again = get("/", {"check": 1})["finished"].get("f/again")
    r = get("/", {"delete": {"agent": {"f/again": again}}})
    check("no login: said without the password in the address", again and not r["ok"] and "secret" not in r["error"] and "f/again" in heads(), r)
    sh("git remote set-url origin %s/base.git" % T, B)
    r = get("/", {"delete": {"agent": {"f/again": again}}})
    check("the login of the robot base is used where his own has none", r["ok"] and "f/again" not in heads() and "main" in heads(), r)
    sh("git config --unset remote.origin.pushurl", R)
    write(T + "/bin/git", "#!/bin/bash\n[[ \"$*\" == *ls-remote* ]] && [ -e %s/stale ] && exec cat %s/stale\nexec %s \"$@\"\n" % (T, T, shutil.which("git")), 0o755)
    sh("git push -q origin main~2:refs/heads/f/lag", D)
    lag = get("/", {"check": 1})["finished"].get("f/lag")
    write(T + "/stale", sh("git ls-remote --heads origin", R) + "\n")
    r = get("/", {"delete": {"agent": {"f/lag": lag}}})
    check("deleted, although GitHub's list still has it for a moment", lag and r["ok"] and "f/lag" not in heads(), r)
    os.remove(T + "/stale")             # his own looks, here one a second, went by that list too
    check("and not offered again", "f/lag" not in get("/", {"check": 1})["finished"])
    os.remove(T + "/bin/git")
    old_on = s["finished"]["f/on"]
    sh("git checkout -q f/on && git commit -q --allow-empty -m more && git push -q origin f/on && git checkout -q main", D)
    r = get("/", {"delete": {"agent": {"f/on": old_on}}})
    check("one with new work since then stays", not r["ok"] and "Kept" in r["error"] and "f/on" in heads(), r)
    check("nonsense is harmless", all(get("/", {"delete": x}) for x in ("x", {"agent": "x"}, {"agent": {"f/on": None}})) and "f/on" in heads())
    os.rename(T + "/gh.git", T + "/away")
    check("GitHub not reachable is reported", "error" in get("/", {"check": 1}))
    os.killpg(proc.pid, signal.SIGINT)
    os.killpg(proc.pid, signal.SIGTERM)
    check("stops like before", wait(lambda: proc.poll() is not None, 8) and not get())

    def ended(pid=open(T + "/weights/agent.pid").read().strip()):
        try:
            return not open("/proc/%s/cmdline" % pid).read()
        except (OSError, IOError):
            return True
    wait(ended)                         # on a busy computer run.sh would still find the one that is just ending

    # started over SSH, which is then closed
    import pty
    run = "bash %s/jetson-native/run.sh " % R
    master, tty = pty.openpty()
    ssh = subprocess.Popen(["setsid", "--ctty", "bash", "-c", run], env=ENV, stdin=tty, stdout=tty, stderr=tty)
    os.close(tty)
    check("run.sh returns once the agent answers", ssh.wait(30) == 0 and get().get("v") == "4")
    said = os.read(master, 9999).decode()
    check("it says where", "Running: http" in said, said)
    os.close(master)                    # hangs up everything that is still attached to the terminal
    time.sleep(1.5)
    check("the agent survives the end of the session", get().get("v") == "4")
    pid = open(T + "/weights/agent.pid").read()
    check("status, and a second start changes nothing", "Running" in sh(run + "status") and "already running" in sh(run) and open(T + "/weights/agent.pid").read() == pid)
    write(T + "/dev/jetson-native/setup_speech.sh", "sleep 3\n")
    os.remove(T + "/nosudo")
    os.rename(T + "/away", T + "/gh.git")
    publish(AGENT % 5, "version five")
    get("/", {"pull": True, "scripts": ["speech"]})
    check("an update can't be stopped half way", wait(lambda: get("/api/update").get("state") == "updating") and "installing an update" in sh(run + "stop"))
    check("and works in the background, same process", wait(lambda: get().get("v") == "5") and open(T + "/weights/agent.pid").read() == pid)
    # start at power on, switched on from the web UI
    write(T + "/bin/systemctl", "#!/bin/bash\necho $@ >> %s/systemctl\n" % T, 0o755)
    ids = lambda: [x["id"] for x in get().get("scripts", []) if "autostart" in x["id"]]
    check("offered when off", ids() == ["autostart"])
    get("/", {"pull": False, "scripts": ["autostart"]})
    check("switched on from the web UI", wait(lambda: ids() == ["autostart_off"]) and "enable twisty.service" in open(T + "/systemctl").read(), get().get("last"))
    unit = open(T + "/twisty.service").read()
    want = ['Environment="HOME=%s"' % T, 'Environment="AGENT_PORT=%d"' % PORT, 'Environment="ROBOT_DIAL=7"', "UTF-8", "User=" + sh("id -un"), os.path.realpath(T + "/weights")]
    check("as the same user with the same settings", all(w in unit for w in want), unit)
    check("access is put right at every start", "run.sh\" autostart refresh" in unit and "ExecStopPost=-+" in unit, unit)
    check("he comes back after a crash, not after he was stopped", all(l in unit.splitlines() for l in ("Restart=on-failure", "SuccessExitStatus=130 143", "StartLimitIntervalSec=0")), unit)
    door = open(T + "/twisty-door.service").read()
    check("the way in through Robolink is a service of its own, with the same settings", all(w in door for w in want) and "robolink_door.py" in door and "KillMode=process" in door
          and "enable twisty-door.service" in open(T + "/systemctl").read() and "--no-block start twisty-door.service" in open(T + "/systemctl").read(), door)
    if os.geteuid() == 0:
        home = T + "/nohome"
        os.makedirs(home + "/data/sub")
        for f in ("speech_log.jsonl", "sub/x", "tx1-swapfile"):
            open(home + "/data/" + f, "w").close()
        os.symlink("/etc/hostname", home + "/data/link")
        os.symlink(home + "/data", home + "/ssd-weights")
        write(T + "/bin/usermod", "#!/bin/bash\necho $@ >> %s/usermod\n" % T, 0o755)
        # pictures that an earlier version saved, as somebody else, and a folder that was moved away
        os.makedirs(home + "/data/web_images/old")
        os.makedirs(home + "/elsewhere/kept")
        os.chown(home + "/data/web_images", 12345, 12345)
        os.chmod(home + "/data/web_images", 0o555)
        os.symlink(home + "/elsewhere", home + "/data/moved")
        os.symlink("/etc", home + "/data/system")
        sh("chmod 755 %s" % T)
        before = os.stat("/etc/hostname").st_uid
        sh(run + "access-only nobody %s %s/ssd-weights" % (home, home))
        uid = lambda f: os.lstat(home + "/data/" + f).st_uid
        nobody = int(sh("id -u nobody"))
        check("files of root go back to the user", [uid(f) for f in ("speech_log.jsonl", "sub/x", "link", "tx1-swapfile")] == [nobody] * 3 + [0]
              and os.stat("/etc/hostname").st_uid == before)
        can = sh("setpriv --reuid=%d --clear-groups bash -c 'mkdir %s/ssd-weights/web_images/idle-containers && echo yes'" % (nobody, home))
        check("and he can save pictures again, whoever made the folder", can.strip() == "yes", can)
        check("also in a folder that was moved away, but not in the system's", os.stat(home + "/elsewhere/kept").st_uid == nobody and os.stat("/etc").st_uid == 0)
        check("the user may use the serial port", "-aG dialout nobody" in open(T + "/usermod").read())
        sh("chown -R root %s" % R)
    if shutil.which("systemd-analyze"):
        shutil.copy(T + "/twisty.service", T + "/check.service")
        said = [l for l in sh("systemd-analyze verify %s/check.service" % T).splitlines() if "check.service" in l]
        check("systemd accepts it", said == [], said)
        said = [l for l in sh("systemd-analyze verify %s/twisty-door.service" % T).splitlines() if "twisty-door.service" in l]
        check("and the other one", said == [], said)
    check("stop", "Stopped" in sh(run + "stop") and not get() and "Not running" in sh(run + "status"), open(T + "/weights/agent.log").read()[-500:])
    # a service file of an older version, with settings of its own
    old = "\n".join(l for l in unit.splitlines() if "autostart refresh" not in l and "ExecStopPost" not in l).replace("ROBOT_DIAL=7", "ROBOT_DIAL=5%%") + "\n"
    write(T + "/twisty.service", old)
    write(T + "/systemctl", "")
    # what systemd does at power on: nothing but the environment in the file
    only = dict(l[len('Environment="'):-1].split("=", 1) for l in unit.splitlines() if l.startswith("Environment="))
    # the power was cut, and at power on the script gets the very number that is still in the file
    boot = subprocess.Popen(["bash", "-c", "echo $$ > %s/weights/agent.pid; exec bash %s/jetson-native/run.sh --service" % (T, R)], env=dict(only, AGENT_UNIT=T + "/twisty.service"), stdin=subprocess.DEVNULL,
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True, cwd="/")
    check("starts from the service file alone", wait(lambda: get().get("v") == "5"), open(T + "/weights/agent.log").read()[-600:])
    now = open(T + "/twisty.service").read()
    check("an old service file is brought up to date by itself", now == unit.replace("ROBOT_DIAL=7", "ROBOT_DIAL=5%%") and "daemon-reload" in open(T + "/systemctl").read(), now)
    os.remove(T + "/twisty-door.service")           # he comes from a version that had none
    for how in ("setup_ssd_swap.sh", "run.sh access a b c", "run.sh autostart refresh"):       # as root at power on, from any version of the file
        write(T + "/twisty.service", old)
        shutil.copy(HERE + "/setup_ssd_swap.sh", R + "/jetson-native/setup_ssd_swap.sh")
        write(T + "/bin/df", "#!/bin/bash\nexit 1\n", 0o755)          # no swap file is made here
        sh("bash %s/jetson-native/%s" % (R, how))
        check("root brings it up to date: " + how, open(T + "/twisty.service").read() == now)
    os.remove(T + "/bin/df")
    check("root also makes the service for Robolink", open(T + "/twisty-door.service").read() == door.replace("ROBOT_DIAL=7", "ROBOT_DIAL=5%%"))
    done = lambda: [l for l in open(T + "/systemctl").read().splitlines() if "no-block" in l and "twisty-door" not in l]
    power = lambda: sh(run + "power %s/weights" % T)
    power()
    write(T + "/weights/power", "rm -rf /")
    power()
    write(T + "/weights/power", "reboot")
    os.utime(T + "/weights/power", (1, 1))
    power()
    check("no word, a wrong one or an old one: nothing happens", done() == [] and not os.path.exists(T + "/weights/power"), done())
    write(T + "/weights/power", "reboot")
    power(), power()
    check("the word restarts the TX1, once", done() == ["--no-block reboot"], done())
    check("run.sh sees it", "already running" in sh(run))
    boot.send_signal(signal.SIGTERM)
    check("and it ends cleanly when the TX1 shuts down", wait(lambda: boot.poll() is not None, 10) and not get())
    check("switched off", "no longer" in sh(run + "autostart off") and not os.path.exists(T + "/twisty.service") and not os.path.exists(T + "/twisty-door.service") and sh(run + "autostart") == "off")
    write(R + "/jetson-native/agent_server.py", "import nothing_like_this\n")
    check("a failed start is shown", "did not start" in sh(run) and "nothing_like_this" in sh(run), sh(run)[-500:])
finally:
    if proc and proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
    sh("bash %s/robot/jetson-native/run.sh stop" % T)
    shutil.rmtree(T, ignore_errors=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import update as u
looks, os.environ["AGENT_CAN_UPDATE"] = [], "1"
u.newer, u.LOOK_FIRST_S, u.LOOK_EVERY_S, u.AWAY_S = lambda *a: looks.append(1) or {"changes": []}, 0, 99, 0.5
u.look_for_updates()
check("he looks right at the start", wait(lambda: looks))


def looked(loaded=False):
    time.sleep(0.1)
    n = len(looks)
    u.page_open(loaded)
    time.sleep(0.2)
    return len(looks) > n


check("somebody connects: he looks", looked())
check("not for every request of an open page", not looked() and not looked())
check("the page is loaded again: he looks", looked(True))
time.sleep(0.6)
check("somebody comes back to a page that was away: he looks", looked())

print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
