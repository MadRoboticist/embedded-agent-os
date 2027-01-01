#!/usr/bin/env python3
"""
Update the agent from the web UI: stop, pull from GitHub, run setup scripts, start again.

The web UI writes a request and shuts the agent down. start_agent.sh then hands over to
"update.py apply", which shows its progress on the agent's own port, so the open page keeps
following it, and ends by starting run.sh.

Only a clean fast-forward of the current branch is pulled; local changes are never overwritten.
If the new version can't be loaded, or stops with an error in its first minute, the previous
version is put back. Only the scripts in SCRIPTS can be run, never a command from the browser.

The robot-base-controller repo next to this one is pulled too, and its firmware can be flashed to
the Mega, and to the ESP32 while that is plugged in. Nothing is written to a board unless it compiled.

  python3 jetson-native/update.py status     what the web UI shows

Python 3.6 compatible.
"""
import json
import os
import pwd
import contextlib
import re
import shutil
import signal
import socketserver
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
import urllib.request
from urllib.parse import quote, urlsplit, unquote
from http.server import BaseHTTPRequestHandler, HTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
BASE = os.path.expanduser(os.environ.get("ROBOT_BASE_REPO") or os.path.join(os.path.dirname(REPO), "robot-base-controller"))
DIR = os.path.join(os.path.expanduser(os.environ.get("AGENT_WEIGHTS_ROOT") or "~/ssd-weights"), "update")
REQUEST = os.path.join(DIR, "request.json")
TRIAL = os.path.join(DIR, "trial.json")         # the version to go back to, until the new one has run a while
LAST = os.path.join(DIR, "last.json")
LOG = os.path.join(DIR, "log.txt")
TRIAL_S = 60
MIN_FREE_MB = 50
SCRIPT_LIMIT_S = 3 * 3600
BOOT = "%d-%d" % (time.time(), os.getpid())

# id: (label, command, needs sudo, suggested when one of these files changed)
SCRIPTS = {
    "speech": ("Speech to text (first install)", ["bash", "setup_speech.sh"], True, ("setup_speech.sh", "vosk_compat.cpp")),
    "trainer": ("Trainer (rebuild)", ["bash", "setup_lora_trainer.sh"], False,
                ("setup_lora_trainer.sh", "lora/tx1_lora_train.cpp", "lora/tx1_img_embed.cpp")),
    "weights": ("Swap weights without a restart (rebuild)", ["bash", "setup_fast_weights.sh"], True, ("setup_fast_weights.sh", "lora/llama-server-swap.patch")),
    "detector": ("Object detector (rebuild)", ["bash", "setup_detector.sh"], True, ("setup_detector.sh", "detector/tx1_detect.cpp")),
    "mega": ("Mega firmware: flash the robot base", ["bash", os.path.join(BASE, "scripts", "flash_mega.sh")]
             + [p for p in [os.environ.get("ROBOT_PORT", "").strip()] if p], False, ()),
    "esp32": ("Xbox receiver firmware: flash the ESP32",
              ["bash", os.path.join(BASE, "scripts", "flash_esp32.sh")], False, ()),
    "autostart": ("Start by itself when the TX1 powers on", ["bash", "run.sh", "autostart", "on"], True, ()),
    "autostart_off": ("Stop starting by itself when the TX1 powers on", ["bash", "run.sh", "autostart", "off"], True, ()),
    "vlm": ("Local model and llama.cpp (an hour or more)", ["bash", "setup_vlm.sh"], True, ()),
}
ORDER = ["mega", "esp32", "trainer", "weights", "detector", "vlm", "speech", "autostart", "autostart_off"]
UNIT = os.environ.get("AGENT_UNIT") or "/etc/systemd/system/twisty-agent.service"      # see run.sh

ENV = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_SSH_COMMAND="ssh -o BatchMode=yes", LC_ALL="C.UTF-8")
TOOLS = os.pathsep.join([os.path.expanduser("~/.local/bin"), os.path.expanduser("~/bin"), os.environ.get("PATH", "")])
_LOCK = threading.Lock()


def owner(repo):
    """The account to use git as when the agent runs as root, or None. The GitHub login is theirs."""
    try:
        who = pwd.getpwuid(os.stat(repo).st_uid)
    except (OSError, KeyError):
        return None
    return who if os.geteuid() == 0 and who.pw_uid != 0 else None


def give_back(repo):
    """Files that an earlier update as root left behind would block their owner."""
    who = owner(repo)
    if who:
        subprocess.call(["find", repo, "-xdev", "-user", "root", "-exec", "chown", "-h", "%d:%d" % (who.pw_uid, who.pw_gid), "{}", "+"],
                        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


CHECK_S = 90.0                  # the whole check that the page asks for, waiting for other looks included
_LIMIT = threading.local()


class CheckLate(Exception):
    pass


def git(*args, **kw):
    """(ok, output)"""
    repo = kw.get("repo", REPO)
    who = owner(repo)
    as_owner = ["runuser", "-u", who.pw_name, "--", "env", "HOME=" + who.pw_dir] if who else []
    cmd = as_owner + ["git", "-C", repo] + list(args)
    limit, until, shortened = kw.get("timeout", 20), getattr(_LIMIT, "until", None), False
    if until is not None:
        left = until - time.monotonic()
        if left <= 0:
            raise CheckLate()
        if left < limit:
            limit, shortened = left, True
    try:
        if until is None:
            p = subprocess.run(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, env=ENV, timeout=limit)
            return p.returncode == 0, p.stdout.decode("utf-8", "replace").strip()
        p = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=ENV, start_new_session=True)
        try:
            out, _ = p.communicate(timeout=limit)
        except subprocess.TimeoutExpired:
            try:                            # also what git started, such as ssh, which may keep its output open
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                p.kill()
            p.communicate()
            raise
        return p.returncode == 0, out.decode("utf-8", "replace").strip()
    except (OSError, subprocess.TimeoutExpired) as e:
        if shortened and isinstance(e, subprocess.TimeoutExpired):
            raise CheckLate()
        return False, "git: %s" % ("no answer from GitHub" if isinstance(e, subprocess.TimeoutExpired) else e)


@contextlib.contextmanager
def fetching():
    """One fetch at a time. A check from the page waits for it only within its time."""
    until = getattr(_LIMIT, "until", None)
    if until is None:
        _FETCHING.acquire()
    elif not _FETCHING.acquire(timeout=max(0.0, until - time.monotonic())):
        raise CheckLate()
    try:
        yield
    finally:
        _FETCHING.release()


START = git("rev-parse", "HEAD")        # the version this process runs, whatever is pulled later
START = START[1] if START[0] else ""


def page_only(there="@{upstream}"):
    """True when nothing that the running agent has loaded differs from the version on GitHub.
    The web page is read from disk for every visit."""
    if not START:
        return False
    ok, names = git("diff", "--name-only", "--no-renames", START, there)
    return ok and all(n == "jetson-native/web_ui.html" or n.endswith(".md") or re.match(r"jetson-native/test_\w+\.py$", n)
                      for n in names.splitlines())


def update_page(branch=None):
    """Pull both repos, or take the agent to another branch, while it keeps running. Refuses when that needs a restart after all."""
    if branch is not None and not known(branch):
        return {"ok": False, "error": "GitHub has no such branch. Press Check for updates and try again."}
    if not _LOCK.acquire(False):
        return {"ok": False, "error": "An update is already running."}
    try:
        problems, done = [], []
        for repo, name in ((REPO, "Web page"), (BASE, "Robot base files")):
            if repo == BASE and not os.path.isdir(os.path.join(BASE, ".git")):
                continue
            give_back(repo)
            if branch is not None:
                target = "refs/remotes/origin/" + branch
                ok = git("fetch", "origin", "+refs/heads/%s:%s" % (branch, target), timeout=60)[0]
                if not (ok and page_only(target)):
                    return {"ok": False, "restart": True, "error": "This needs a restart."}
                why = switch(REPO, branch)[2]
                if why:
                    problems.append("He was not switched. " + why)
                else:
                    done.append("He is on the branch %s now, without a restart" % branch)
                break
            ok, text = git("fetch", timeout=60, repo=repo)
            if ok and repo == REPO and not page_only():
                return {"ok": False, "error": "This update needs a restart. Check for updates again."}
            if ok:
                old = git("rev-parse", "HEAD", repo=repo)[1]
                ok, text = git("merge", "--ff-only", "@{upstream}", timeout=60, repo=repo)
            if not ok:
                problems.append("%s not updated. %s" % (name, explain(text, repo)))
            elif git("rev-parse", "HEAD", repo=repo)[1] != old:
                done.append(name + " updated, without a restart")
        text = ". ".join(problems + done) or "Already up to date"
        write_json(LAST, {"ok": not problems, "time": time.strftime("%Y-%m-%d %H:%M"), "text": text, "log": ""})
        return {"ok": not problems, "error": text}
    finally:
        _LOCK.release()


def switch_base(branch):
    """Take the robot base files to another branch. The agent has none of them loaded, so it keeps running, and the boards
    keep their firmware until they are flashed."""
    if not os.path.isdir(os.path.join(BASE, ".git")):
        return {"ok": False, "error": "robot-base-controller was not found at " + BASE}
    if not known(branch, BASE):
        return {"ok": False, "error": "GitHub has no such branch of the robot base. Press Check for updates and try again."}
    if not _LOCK.acquire(False):
        return {"ok": False, "error": "An update is already running."}
    try:
        why = switch(BASE, branch)[2]
        text = "The robot base was not switched. " + why if why else "The robot base files are on the branch %s now" % branch
        flash = [] if why else [n for n, old in (("Mega", mega_outdated([], None)), ("ESP32", esp32_outdated([]))) if old]
        if flash:
            text += ". Its firmware for the %s differs from what was flashed: flash it below to use it" % " and the ".join(flash)
        write_json(LAST, {"ok": not why, "time": time.strftime("%Y-%m-%d %H:%M"), "text": text, "log": ""})
        return {"ok": not why, "error": text if why else ""}
    finally:
        _LOCK.release()


def read_json(path):
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, IOError, ValueError):
        return {}


def write_json(path, data):
    os.makedirs(DIR, exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(data, f)
    os.replace(path + ".tmp", path)


def remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def explain(text, repo=REPO):
    """Git's words, with what to do about the usual ones."""
    if re.search(r"Host key verification failed|Permission denied \(publickey", text):
        who = owner(repo) or pwd.getpwuid(os.geteuid())
        return "GitHub did not let %s in over SSH. Log in to the robot as %s and run once: cd %s && git pull" % (who.pw_name, who.pw_name, repo)
    if re.search(r"could not read Username|Authentication failed|Permission denied|terminal prompts disabled", text):
        m = re.search(r"([^/:]+/[^/]+?)(\.git)?/?$", git("remote", "get-url", "origin", repo=repo)[1])
        return "This address of GitHub needs a login, and GitHub takes no passwords for that. If the robot has an SSH key, " \
               "run once in a terminal: git -C %s remote set-url origin git@github.com:%s.git" % (repo, m.group(1) if m else "OWNER/NAME")
    if "would be overwritten" in text:
        return "Files changed on the robot are in the way. " + text[-300:]
    if "Not possible to fast-forward" in text or "diverg" in text:
        return "This copy has commits that GitHub doesn't, so it can't simply move forward. Sort that out in a terminal."
    if "No space left" in text:
        return "The disk is full."
    return text[-300:]


def service_can_power():
    """Whether the service this runs in restarts or switches off the TX1 when the agent leaves word, see power() in run.sh."""
    name = os.path.basename(UNIT)
    try:
        with open("/proc/self/cgroup") as f:
            if "/" + name not in f.read():
                return False
        said = subprocess.run(["systemctl", "show", "-p", "ExecStopPost", name], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=10).stdout
        return b"run.sh power" in said.replace(b'"', b"")
    except (OSError, subprocess.TimeoutExpired):
        return False


def can_sudo():
    try:
        return subprocess.call(["sudo", "-n", "true"], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL, timeout=5) == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


# ----------------------------------------------------------------- for the running agent

def newer(repo, fetch):
    """What a pull would bring: {version, branch, changes, error}"""
    out = {"changes": []}
    if fetch:
        with fetching():
            give_back(repo)
            ok, text = git("fetch", "--quiet", timeout=60, repo=repo)
            gone = not ok and "couldn't find remote ref" in text
            listed = (ok or gone) and list_branches(repo)
            try:
                FINISHED[repo] = finished(repo) if ok and listed else {}
                if not (ok and listed):
                    FINISHED_NOTE.pop(repo, None)
            except CheckLate:
                FINISHED[repo] = {}     # half a list must never be offered for deleting
                raise
        if not ok:
            out["error"] = explain(text, repo)
        gone = gone or listed and git("rev-parse", "--abbrev-ref", "HEAD", repo=repo)[1] not in BRANCHES[repo]
    ok, head = git("log", "-1", "--format=%h %cd %s", "--date=short", repo=repo)
    if not ok:
        return dict(out, error=explain(head))
    out["version"] = head
    out["branch"] = git("rev-parse", "--abbrev-ref", "HEAD", repo=repo)[1]
    if fetch and gone:
        out["error"] = "The branch %s is no longer on GitHub. Choose another one below." % out["branch"]
    ok, log = git("log", "--format=%s", "HEAD..@{upstream}", repo=repo)
    if ok:
        out["changes"] = log.splitlines()
    else:
        out.setdefault("error", "This branch does not follow one on GitHub.")
    return out


MAIN = "main"
BRANCHES = {}                   # repo: the names of its branches on GitHub, as of the last look
HEADS = {}                      # repo: {branch: its last commit}, likewise
FINISHED = {}                   # repo: {branch: its last commit} of those that can go, likewise
FINISHED_NOTE = {}              # repo: why the list keeps more branches than it needs to
GITHUB_API = "https://api.github.com"
PULLS_S = 5.0                   # all the time for asking which branches open pull requests of one repo go into


def github_name(url):
    # (owner/repo, token in the address or None) of a GitHub address, else None.
    url = (url or "").strip()
    token = None
    m = re.match(r"^(?:[^@/:\s]+@)?github\.com:([^/]+)/([^/]+?)(?:\.git)?/?$", url)
    if not m:
        try:
            u = urlsplit(url)
            host = (u.hostname or "").lower()
        except ValueError:
            return None
        if u.scheme not in ("https", "http", "ssh", "git") or host not in ("github.com", "www.github.com", "ssh.github.com"):
            return None
        m = re.match(r"^/([^/]+)/([^/]+?)(?:\.git)?/?$", u.path)
        if m and u.scheme == "https" and u.password:
            token = unquote(u.password)
    if not m or any(x in (".", "..") for x in (m.group(1), m.group(2))):
        return None
    return m.group(1) + "/" + m.group(2), token


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None                             # the answer has to come from the address that was asked


def github_credential(repo, timeout):
    # What git's credential helper knows for GitHub, if anything. Never shown or kept.
    if timeout <= 0:
        return None
    who = owner(repo)
    as_owner = ["runuser", "-u", who.pw_name, "--", "env", "HOME=" + who.pw_dir] if who else []
    env = dict(ENV, GIT_ASKPASS="", SSH_ASKPASS="", GCM_INTERACTIVE="never")
    try:
        p = subprocess.Popen(as_owner + ["git", "-c", "core.askPass=", "-C", repo, "credential", "fill"],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env, start_new_session=True)
        try:
            out, _ = p.communicate(('protocol=https' + chr(10) + 'host=github.com' + chr(10) * 2).encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except OSError:
                p.kill()
            return None
        if p.returncode == 0:
            for line in out.decode("utf-8", "replace").splitlines():
                if line.startswith("password=") and line[9:]:
                    return line[9:]
    except (OSError, ValueError):
        pass
    return None


def github_repos(repo):
    # GitHub repositories this one fetches from and pushes to: {owner/repo: token in its address or None}.
    found = {}
    for args in (("remote", "get-url", "origin"), ("remote", "get-url", "--push", "origin")):
        ok, url = git(*args, repo=repo)
        got = github_name(url) if ok else None
        if got:
            found[got[0]] = got[1] or found.get(got[0])
    return found


def open_pull_bases(repo):
    # Branches that open pull requests go into. None when that can't be found out.
    repos = github_repos(repo)
    if not repos:
        return None
    until = getattr(_LIMIT, "until", None)
    end = time.monotonic() + PULLS_S
    if until is not None:
        if until - time.monotonic() <= 0:
            raise CheckLate()
        end = min(end, until)
    known = os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN")

    def ask(name, page, token):
        left = end - time.monotonic()
        if left <= 0:
            raise IOError("no time left")
        headers = {"Accept": "application/vnd.github+json", "User-Agent": "twisty-update"}
        if token:
            headers["Authorization"] = "token " + token
        owner_, name_ = name.split("/", 1)
        url = "%s/repos/%s/%s/pulls?state=open&per_page=100&page=%d" % (GITHUB_API, quote(owner_, safe=""), quote(name_, safe=""), page)
        with urllib.request.build_opener(_NoRedirect()).open(urllib.request.Request(url, headers=headers), timeout=left) as r:
            return json.loads(r.read().decode("utf-8"))

    answer = {}

    def work():
        try:
            bases = set()
            for name in sorted(repos):
                token, page = repos[name] or known, 1
                while True:
                    try:
                        pulls = ask(name, page, token)
                    except urllib.error.HTTPError as e:
                        if token or page != 1 or e.code not in (401, 403, 404):
                            raise
                        token = github_credential(repo, min(2.0, end - time.monotonic()))
                        if not token:
                            raise
                        pulls = ask(name, page, token)
                    if not isinstance(pulls, list):
                        raise ValueError("no list of pull requests")
                    for pull_ in pulls:
                        base = pull_.get("base") if isinstance(pull_, dict) else None
                        ref = base.get("ref") if isinstance(base, dict) else None
                        if not isinstance(ref, str) or not ref:
                            raise ValueError("a pull request without a base")
                        if pull_.get("state", "open") == "open":
                            bases.add(ref)
                    if len(pulls) < 100:
                        break
                    page += 1
            answer["bases"] = bases
        except Exception as e:
            answer["error"] = e.__class__.__name__     # no address and no login in the log

    t = threading.Thread(target=work, name="open-pull-requests")
    t.daemon = True
    t.start()
    t.join(max(0.0, end - time.monotonic()))       # DNS itself has no timeout: don't wait for it either
    if t.is_alive() or "bases" not in answer:
        print("[update] open pull requests of %s unknown: %s" % (repo, "no answer in time" if t.is_alive() else answer.get("error")))
        return None
    return answer["bases"]


def list_branches(repo):
    ok, text = git("ls-remote", "--heads", "origin", timeout=60, repo=repo)
    if ok:
        HEADS[repo] = dict(reversed(l.split("\trefs/heads/", 1)) for l in text.splitlines() if "\trefs/heads/" in l)
        BRANCHES[repo] = list(HEADS[repo])
    return ok


def finished(repo):
    """{branch: its last commit} of the branches on GitHub that are completely in main. Not among them: the one he is on, one
    without any work yet, and one that an open pull request goes into, as GitHub closes a pull request whose base is deleted."""
    FINISHED_NOTE.pop(repo, None)
    heads = dict(HEADS.get(repo, {}))
    main = heads.pop(MAIN, None)
    here = lambda: all(git("cat-file", "-e", c + "^{commit}", repo=repo)[0] for c in [main] + list(heads.values()))
    if not main or not heads:
        return {}
    if not here() and not (git("fetch", "--quiet", "origin", "+refs/heads/*:refs/remotes/origin/*", timeout=180, repo=repo)[0] and here()):
        return {}                       # some are unknown here, so nobody can say what builds on what
    by_git = lambda a, b: git("merge-base", "--is-ancestor", a, b, repo=repo)[0]
    # One look at the history instead of starting git for every question: there can be hundreds, and the TX1 is slow to start programs
    graph_ok, graph = git("rev-list", "--parents", *([main] + sorted(set(heads.values()))), repo=repo)
    parents, known = {}, {}
    if graph_ok:
        for l in graph.splitlines():
            p = l.split()
            if p:
                parents[p[0]] = p[1:]

    def inside(a, b):
        if a == b:
            return True
        if not graph_ok or a not in parents or b not in parents:
            return by_git(a, b)
        seen = known.get(b)
        if seen is None:
            seen, todo = set([b]), [b]
            while todo:
                for p in parents.get(todo.pop(), ()):
                    if p not in seen:
                        seen.add(p)
                        todo.append(p)
            known[b] = seen
        return a in seen

    now = git("rev-parse", "--abbrev-ref", "HEAD", repo=repo)[1]
    done, unfinished = {}, []
    for name, head in heads.items():
        if inside(head, main):
            if name != now and head != main:
                done[name] = head
        else:
            unfinished.append(head)
    if not done:
        return {}
    pulls = open_pull_bases(repo)
    if pulls is not None:
        return dict((n, h) for n, h in done.items() if n not in pulls)

    # GitHub didn't say which branches open pull requests go into: keep every one that unfinished work starts from, as before
    FINISHED_NOTE[repo] = "GitHub's open pull requests could not be checked, so finished branches that unfinished work starts from are kept back too"
    ok, line = git("rev-list", "--first-parent", main, repo=repo)
    if not ok:
        return {}
    order = line.split()                # main itself, newest first
    line, bases = set(order), set()
    for head in unfinished:
        ok, text = git("rev-list", "--boundary", main + ".." + head, repo=repo)
        if not ok:
            return {}
        bases.update(c[1:] for c in text.split() if c[0] == "-" and c[1:] not in line)      # where it left another branch

    def built_on(head):
        """Does unfinished work start from a commit that main got with this branch, not from one it had before?"""
        ours = [b for b in bases if inside(b, head)]
        if not ours:
            return False
        low, high = 0, len(order) - 1   # the oldest version of main that has it
        while low < high:
            mid = (low + high + 1) // 2
            low, high = (mid, high) if inside(head, order[mid]) else (low, mid - 1)
        return low + 1 >= len(order) or any(not inside(b, order[low + 1]) for b in ours)

    return dict((n, h) for n, h in done.items() if not built_on(h))


def can_go(repo, now):
    """What finished() said at the last look, without the branch he has switched to since."""
    return dict((n, h) for n, h in FINISHED.get(repo, {}).items() if n != now)


def push_to(repo):
    """Where to push, usually one address. A public repository can be fetched by https without a login, but not pushed to. Then
    it goes the way of the other repository, if that one goes by SSH, or has its login in the address, and has the same owner."""
    if not git("remote", "get-url", "--push", "origin", repo=repo)[1].startswith("http"):
        return ["origin"]
    def parts(r):
        m = re.match(r"(.*?)([^/:]+)/([^/]+?)(\.git)?/?$", git("remote", "get-url", "origin", repo=r)[1])
        return m.groups() if m else None
    own, other = parts(repo), parts(BASE if repo == REPO else REPO)
    if not own or not other or own[1].lower() != other[1].lower():
        return ["origin"]
    way = "%s%s/%s%s" % (other[0], other[1], own[2], other[3] or "")
    return ["origin", way] if way.startswith("http") else [way]     # by https nobody can tell beforehand which one has a login


def delete_finished(chosen):
    """Delete branches on GitHub, after somebody said yes to exactly these. chosen: {"agent" or "base": {branch: its last commit}}
    Looks again first: one that changed since it was shown, or that isn't finished any more, stays."""
    if not _LOCK.acquire(False):
        return {"ok": False, "error": "An update is already running."}
    try:
        gone, stay, problems = [], [], []
        for key, repo in (("agent", REPO), ("base", BASE)):
            want = chosen.get(key) if isinstance(chosen, dict) else None
            if not want or not isinstance(want, dict) or not os.path.isdir(os.path.join(repo, ".git")):
                continue
            with _FETCHING:
                give_back(repo)
                ok, text = git("fetch", "--quiet", timeout=60, repo=repo)
                now = finished(repo) if ok and list_branches(repo) else {}
                if not ok:
                    problems.append(explain(text, repo))
                    continue
                go = dict((n, h) for n, h in now.items() if want.get(n) == h)
                kept = [n for n in want if n not in go and n in HEADS[repo]]
                stay += kept
                if kept and FINISHED_NOTE.get(repo) and FINISHED_NOTE[repo] not in problems:
                    problems.append(FINISHED_NOTE[repo])
                if go:
                    left, text = list(go), ""
                    for to in push_to(repo):
                        ok, said = git("push", *["--force-with-lease=refs/heads/%s:%s" % (n, go[n]) for n in left] + [to]
                                       + [":refs/heads/" + n for n in left], timeout=120, repo=repo)
                        text = text or re.sub(r"//[^/@\s]+@", "//", said)       # an address can have a password in it
                        listed = list_branches(repo)
                        if ok:                  # git's word counts: GitHub's list can lag behind for a moment
                            for n in left:
                                HEADS[repo].pop(n, None)
                            BRANCHES[repo] = list(HEADS[repo])
                        elif not listed:
                            left = None
                            break
                        left = [n for n in left if n in HEADS[repo]]
                        if not left:
                            break
                    if left is None:
                        problems.append("GitHub can't be reached.")
                        continue
                    gone += ["%s (%s)" % (n, h[:9]) for n, h in go.items() if n not in left]
                    if left:
                        denied = re.search(r"error: 403|Permission to .* denied|read.only|Write access", text)
                        problems.append("Not deleted: %s. %s" % (", ".join(left), "The GitHub login on the robot is not allowed to delete branches."
                                                                 if denied else explain(text, repo)))
                FINISHED[repo] = dict((n, h) for n, h in now.items() if n in HEADS[repo])
        if stay:
            problems.append("Kept, because something changed: " + ", ".join(stay))
        text = ". ".join((["Deleted on GitHub: " + ", ".join(gone)] if gone else []) + problems) or "Nothing to delete"
        write_json(LAST, {"ok": not problems, "time": time.strftime("%Y-%m-%d %H:%M"), "text": text, "log": ""})
        return {"ok": not problems, "error": text}
    finally:
        _LOCK.release()


def branches(repo):
    """The versions to choose from: main, and any other branch, to try something out. The agent and the robot base are chosen apart."""
    names = set(BRANCHES.get(repo, []))
    return ([MAIN] if MAIN in names else []) + sorted(names - set([MAIN]))


def known(branch, repo=REPO):
    """Is there such a branch? Right after the start, or when it is new, that takes a look at GitHub."""
    if branch not in branches(repo):
        list_branches(repo)
    return branch in branches(repo)


def switch(repo, name):
    """Go to a branch of GitHub. Returns (branch before, commit before, what went wrong or "")."""
    give_back(repo)
    was, old = git("rev-parse", "--abbrev-ref", "HEAD", repo=repo)[1], git("rev-parse", "HEAD", repo=repo)[1]
    if not list_branches(repo):
        return was, old, explain(git("ls-remote", "--heads", "origin", timeout=60, repo=repo)[1] or "GitHub can't be reached.", repo)
    if name not in BRANCHES[repo]:
        return was, old, "There is no branch %s on GitHub." % name
    there = "refs/remotes/origin/" + name
    ok, text = git("fetch", "origin", "+refs/heads/%s:%s" % (name, there), timeout=180, repo=repo)
    if ok and repo == REPO and "\ndef switch(" not in git("show", there + ":jetson-native/update.py", repo=repo)[1]:
        return was, old, "The branch %s is older than this switch, so there would be no way back from the web page." % name
    if ok and "refs/heads/*:" not in git("config", "--get-all", "remote.origin.fetch", repo=repo)[1]:
        git("config", "--replace-all", "remote.origin.fetch", "+refs/heads/*:refs/remotes/origin/*", repo=repo)
        # This copy was made with one branch only. Naming branches there would break every update once one is deleted.
    if ok and name != was:
        ok, text = git("checkout", name, "--", timeout=60, repo=repo) if git("rev-parse", "--verify", "refs/heads/" + name, repo=repo)[0] else \
            git("checkout", "-b", name, "--track", "origin/" + name, timeout=60, repo=repo)
    if ok:
        git("branch", "--set-upstream-to=origin/" + name, name, repo=repo)
        ok, text = git("merge", "--ff-only", there, timeout=60, repo=repo)
        if not ok:
            go_back(repo, was, old)
    return was, old, "" if ok else explain(text, repo)


def go_back(repo, was, old):
    """Return to a branch, and to the commit it was at."""
    if git("rev-parse", "--abbrev-ref", "HEAD", repo=repo)[1] != was:
        ok, text = git("checkout", was, "--", timeout=60, repo=repo)
        if not ok:
            return ok, text
    return git("reset", "--keep", old, repo=repo)


WAITING = [0]                   # new changes on GitHub, as of the last look
# seconds: after the start, between looks, and again after a failed one (then twice as long each time, up to 5 minutes)
LOOK_FIRST_S, LOOK_EVERY_S, LOOK_AGAIN_S = (float(os.environ.get("AGENT_UPDATE_LOOK_S") or n) for n in (3, 1800, 20))
AWAY_S = 90.0                   # a page that asked nothing for this long was away (a hidden one asks once a minute)
_LOOK, _ASKED = threading.Event(), [None]
_FETCHING = threading.Lock()


def look_for_updates():
    """Keep WAITING up to date, for the dot on the Settings tab. Only looks, installs nothing."""
    def run():
        time.sleep(LOOK_FIRST_S)
        again = LOOK_AGAIN_S
        while True:
            _LOOK.clear()
            try:
                agent, base = newer(REPO, True), newer(BASE, True) if os.path.isdir(os.path.join(BASE, ".git")) else {"changes": []}
                count(agent, base)
                failed = agent.get("error") or base.get("error")
            except Exception as e:
                failed = str(e)
            if failed:                      # often the Wi-Fi, which is not up yet after power-on
                print("[update] looking for updates: %s" % failed)
                _LOOK.wait(again)
                again = min(300.0, again * 2)
            else:
                again = LOOK_AGAIN_S
                _LOOK.wait(LOOK_EVERY_S)
    if os.environ.get("AGENT_CAN_UPDATE") == "1":
        t = threading.Thread(target=run, name="look-for-updates")
        t.daemon = True
        t.start()


def page_open(loaded=False):
    """A page asks for something. When somebody connects, by loading it or by coming back to it, look for updates."""
    now, last = time.monotonic(), _ASKED[0]
    _ASKED[0] = now
    if loaded or last is None or now - last > AWAY_S:
        _LOOK.set()


def count(agent, base):
    WAITING[0] = len(agent["changes"]) + len(base["changes"])


def mega_blocked():
    """Why the Mega can't be flashed from here, or ""."""
    if not os.path.isfile(os.path.join(BASE, "scripts", "flash_mega.sh")):
        return "robot-base-controller was not found at " + BASE
    if not shutil.which("arduino-cli", path=TOOLS):
        return "arduino-cli is not installed. scripts/flash_mega.sh in a terminal says how"
    return ""


def esp32_port():
    """The ESP32's port while the laser scanner is plugged in too. Both have the same USB ID, so xbox_link asks which one is the scanner. None if unknown."""
    try:
        import xbox_link                # only here: updating must work whatever is wrong with the rest
        return xbox_link.find_port()
    except Exception as e:
        print("[update] which one is the ESP32? %s" % e, file=sys.stderr)
        return None


def esp32_blocked():
    """Why the ESP32 can't be flashed from here, or ""."""
    if not os.path.isfile(os.path.join(BASE, "scripts", "flash_esp32.sh")):
        return "robot-base-controller was not found at " + BASE
    if not shutil.which("arduino-cli", path=TOOLS):
        return "arduino-cli is not installed. scripts/flash_esp32.sh in a terminal says how"
    if esp32_port():
        return ""
    try:
        port = subprocess.run([sys.executable, os.path.join(BASE, "scripts", "base_ports.py"), "esp32"], stdout=subprocess.PIPE,
                              stderr=subprocess.DEVNULL, timeout=15).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        port = b""
    try:
        import lidar                    # only here: updating must work whatever is wrong with the rest
        if port and lidar.is_scanner(port.decode("utf-8", "replace")):
            return "what is plugged in is the laser scanner, not the ESP32"
    except Exception as e:
        print("[update] is that the laser scanner? %s" % e, file=sys.stderr)
    return "" if port else "he can't find it. Plug it into the TX1 and check again. If it is plugged in, unplug the laser scanner and check again"


def esp32_outdated(changes):
    """Would flashing put something else on it, as far as is known here?"""
    try:
        with open(os.path.join(BASE, ".flashed_esp32")) as f:
            return f.read().strip() != git("rev-parse", ("@{upstream}" if changes else "HEAD") + ":Xbox", repo=BASE)[1]
    except (OSError, IOError):
        return True


def mega_outdated(changes, running):
    """Would flashing put something else on the board? running: the version it reports, or None."""
    rev = "@{upstream}" if changes else "HEAD"
    ok, source = git("show", rev + ":Twisty/Twisty.ino", repo=BASE)
    m = re.search(r'\\"fw\\":(\d+)', source) if ok else None
    if m and running and int(running) < int(m.group(1)):
        return True
    try:
        with open(os.path.join(BASE, ".flashed_mega")) as f:
            return f.read().strip() != git("rev-parse", rev + ":Twisty", repo=BASE)[1]
    except (OSError, IOError):
        return False


def status(fetch=False, firmware=None, esp32=None):
    out = {"ok": True, "state": "idle", "boot": BOOT, "last": read_json(LAST),
           "can_apply": os.environ.get("AGENT_CAN_UPDATE") == "1"}
    out.update(newer(REPO, fetch))
    if "version" not in out:
        return dict(out, ok=False)
    files = git("diff", "--name-only", "HEAD...@{upstream}")[1].splitlines() if out["changes"] else []
    base = newer(BASE, fetch) if os.path.isdir(os.path.join(BASE, ".git")) else {"changes": []}
    count(out, base)
    out["waiting"] = WAITING[0]
    out["base"] = dict(base, firmware=firmware, esp32=esp32, branches=branches(BASE), finished=can_go(BASE, base.get("branch")), finished_note=FINISHED_NOTE.get(BASE, ""))
    out["branches"] = branches(REPO)
    out["finished"] = can_go(REPO, out["branch"])
    out["finished_note"] = FINISHED_NOTE.get(REPO, "")
    out["page_only"] = page_only()
    sudo = can_sudo()
    out["scripts"] = []
    for k in ORDER:
        if k == ("autostart" if os.path.exists(UNIT) else "autostart_off"):
            continue
        label, cmd, needs_sudo, sources = SCRIPTS[k]
        why = mega_blocked() if k == "mega" else esp32_blocked() if k == "esp32" else ""
        if needs_sudo and not sudo:
            why = "needs your password, so in a terminal, in jetson-native: " + " ".join(cmd)
        out["scripts"].append({"id": k, "label": label, "blocked": bool(why), "why": why, "suggested":
                               mega_outdated(base["changes"], firmware) if k == "mega" else
                               not why and esp32_outdated(base["changes"]) if k == "esp32" else
                               any(f == "jetson-native/" + n for f in files for n in sources)})
    return out


_CHECK_LOCK = threading.Lock()
_CHECKS = []                    # the last checks from the page, newest last
_CHECK_N = [0]


def check_failed(why):
    return {"ok": False, "check_error": "Could not check for updates. " + why, "boot": BOOT}


def page_check(fetch=False, prepare=None):
    """A check for the page, within CHECK_S. Always an answer: the updates, or why there is none."""
    began = time.monotonic()
    _LIMIT.until = began + CHECK_S
    try:
        firmware, esp32 = prepare() if prepare else (None, None)
        out = status(fetch=fetch, firmware=firmware, esp32=esp32)
        json.dumps(out, allow_nan=False)
        if time.monotonic() > _LIMIT.until:
            raise CheckLate()
        return out
    except CheckLate:
        return check_failed("It took longer than %d seconds, so he stopped. GitHub may be slow or the Wi-Fi weak, or another look at GitHub is still going. Try again in a moment." % CHECK_S)
    except Exception as e:
        traceback.print_exc()
        return check_failed("Something went wrong on the robot (%s: %s). His log has the details." % (e.__class__.__name__, str(e)[:200]))
    finally:
        _LIMIT.until = None
        if fetch:
            print("[update] %s checking for updates took %.1f s" % (time.strftime("%Y-%m-%d %H:%M:%S"), time.monotonic() - began))


def begin_check(fetch=False, prepare=None):
    """Does the check beside everything else. The page asks check_answer() with short requests, so a slow check doesn't need one long connection."""
    with _CHECK_LOCK:
        active = [j for j in _CHECKS if not j["done"].is_set()]
        for j in active:
            if time.monotonic() - j["began"] > CHECK_S + 10:
                return check_failed("The last check is still stuck on the robot. Wait a moment and try again.")
            if j["fetch"] or not fetch:
                return {"ok": True, "checking": j["id"], "boot": BOOT}
        _CHECK_N[0] += 1
        job = {"id": "%s-%d" % (BOOT, _CHECK_N[0]), "fetch": fetch, "began": time.monotonic(), "done": threading.Event(), "result": None}

        def run():
            try:
                job["result"] = page_check(fetch, prepare)
            finally:
                job["done"].set()
        t = threading.Thread(target=run, name="check-updates")
        t.daemon = True
        try:
            t.start()
        except Exception as e:
            return check_failed("The robot could not start the check (%s). Try again." % e.__class__.__name__)
        _CHECKS.append(job)
        del _CHECKS[:-8]
        return {"ok": True, "checking": job["id"], "boot": BOOT}


def check_answer(i):
    with _CHECK_LOCK:
        job = next((j for j in _CHECKS if j["id"] == i), None)
    if job is None:
        return check_failed("The robot no longer has this check. He may have restarted. Press Check for updates again.")
    if job["done"].is_set():
        return job["result"] or check_failed("The check ended without an answer. Try again.")
    if time.monotonic() - job["began"] > CHECK_S + 10:
        return check_failed("It took longer than %d seconds. Try again in a moment." % CHECK_S)
    return {"ok": True, "checking": i, "boot": BOOT, "seconds": int(time.monotonic() - job["began"])}


def request_restart():
    """Only start the agent again. The caller shuts it down when this returns ok."""
    if os.environ.get("AGENT_CAN_UPDATE") != "1":
        return {"ok": False, "error": "Start the agent with: bash jetson-native/run.sh   to restart from here."}
    try:
        write_json(REQUEST, {"restart": True})
    except (OSError, IOError) as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True}


def request(pull, scripts, branch=None):
    """Write the request. The caller shuts the agent down when this returns ok."""
    if os.environ.get("AGENT_CAN_UPDATE") != "1":
        return {"ok": False, "error": "Start the agent with: bash jetson-native/run.sh   to update from here."}
    names = [s for s in ORDER if s in scripts] if isinstance(scripts, list) else []
    if branch is not None:
        if not known(branch):
            return {"ok": False, "error": "GitHub has no such branch. Press Check for updates and try again."}
        pull, names = True, []
    if not pull and not names:
        return {"ok": False, "error": "Nothing to do."}
    if pull and shutil.disk_usage(REPO).free < MIN_FREE_MB * 1048576:
        return {"ok": False, "error": "The internal disk is full. Move big folders to the SSD first: "
                                      "sudo python3 jetson-native/move_to_ssd.py"}
    if any(SCRIPTS[n][2] for n in names) and not can_sudo():
        return {"ok": False, "error": "These scripts need your password. Run them in a terminal."}
    if "mega" in names and mega_blocked():
        return {"ok": False, "error": "The Mega can't be flashed from here: %s." % mega_blocked()}
    if "esp32" in names and esp32_blocked():
        return {"ok": False, "error": "The ESP32 can't be flashed from here: %s." % esp32_blocked()}
    try:
        write_json(REQUEST, {"pull": bool(pull), "scripts": names, "branch": branch})
    except (OSError, IOError) as e:
        return {"ok": False, "error": "Could not write the request: %s" % e}
    return {"ok": True, "boot": BOOT}


def confirm_later():
    """The new version runs: keep it."""
    t = threading.Timer(TRIAL_S, remove, [TRIAL])
    t.daemon = True
    t.start()


# ----------------------------------------------------------------- while the agent is stopped

PAGE = """<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Updating</title><style>body{background:#0d1014;color:#e6edf3;font:15px sans-serif;margin:14px}
pre{white-space:pre-wrap;background:#12161b;border:1px solid #2c3642;border-radius:10px;padding:10px;font-size:12px}</style></head>
<body><h3 id="t">Updating...</h3><pre id="l"></pre><script>
function go(){fetch('/api/update').then(function(r){return r.json()}).then(function(s){
if(s.state!=='updating'){location.replace('/');return}
document.getElementById('t').innerText=s.step;document.getElementById('l').innerText=s.log;
}).catch(function(){document.getElementById('t').innerText='Starting the agent...'}).then(function(){setTimeout(go,1500)})}
go()</script></body></html>"""


class Progress(object):
    def __init__(self):
        self.step = "Starting"
        self.server = None
        os.makedirs(DIR, exist_ok=True)
        self.log = open(LOG, "wb", 0)

    def say(self, text):
        self.step = text
        print("[update] " + text)
        sys.stdout.flush()
        self.log.write(("\n== %s\n" % text).encode("utf-8"))

    def serve(self, port):
        progress = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, kind, body):
                self.send_response(code)
                self.send_header("Content-Type", kind)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                path = self.path.split("?", 1)[0]
                if path == "/api/update":
                    body = {"ok": True, "state": "updating", "step": progress.step, "log": tail()}
                    self._send(200, "application/json", json.dumps(body).encode("utf-8"))
                elif path == "/":
                    self._send(200, "text/html; charset=utf-8", PAGE.encode("utf-8"))
                else:
                    self._send(503, "application/json", b'{"ok": false, "error": "updating"}')

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length") or 0))
                self._send(503, "application/json", b'{"ok": false, "error": "updating"}')

        class Server(socketserver.ThreadingMixIn, HTTPServer):
            daemon_threads = True

        for _ in range(20):
            try:
                self.server = Server(("0.0.0.0", port), Handler)
                break
            except OSError:
                time.sleep(0.5)         # the agent is still letting go of the port
        else:
            return
        t = threading.Thread(target=self.server.serve_forever)
        t.daemon = True
        t.start()

    def close(self):
        if self.server:
            self.server.shutdown()
            self.server.server_close()

    def run(self, cmd, limit=SCRIPT_LIMIT_S):
        self.log.write(("$ %s\n" % " ".join(cmd)).encode("utf-8"))
        try:
            p = subprocess.Popen(cmd, cwd=HERE, stdin=subprocess.DEVNULL, stdout=self.log, stderr=subprocess.STDOUT, env=ENV)
        except OSError as e:
            self.log.write(str(e).encode("utf-8"))
            return False
        try:
            return p.wait(limit) == 0
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            self.log.write(b"\nTook too long, stopped.\n")
            return False


def tail(n=6000):
    try:
        with open(LOG, "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - n))
            text = f.read().decode("utf-8", "replace")
    except (OSError, IOError):
        return ""
    return re.sub(r"\x1b\[[0-9;?]*[A-Za-z]", "", re.sub(r"[^\n]*\r(?!\n)", "", text))


def last_error(path=None):
    """What the agent said when it broke off, from its own log (run.sh), or nothing."""
    try:
        with open(path or os.path.join(os.path.dirname(DIR), "agent.log"), "rb") as f:
            f.seek(0, 2)
            f.seek(max(0, f.tell() - 20000))
            text = f.read().decode("utf-8", "replace")
    except (OSError, IOError):
        return ""
    at = text.rfind("Traceback (most recent call last)")
    return "\n== Why it stopped\n" + text[at:at + 2500].strip() + "\n" if at >= 0 else ""


def loads(progress):
    """Does this version of the agent load at all?"""
    return progress.run([sys.executable, "-c", "import agent_server"], limit=180)


def pull(repo, progress):
    """Returns (old commit, new commit, what went wrong or "")."""
    give_back(repo)
    old = git("rev-parse", "HEAD", repo=repo)[1]
    ok, text = git("fetch", timeout=180, repo=repo)
    if ok:
        ok, text = git("merge", "--ff-only", "@{upstream}", timeout=60, repo=repo)
    progress.log.write((text + "\n").encode("utf-8"))
    return old, git("rev-parse", "HEAD", repo=repo)[1], "" if ok else explain(text, repo)


def apply():
    req = read_json(REQUEST)
    remove(REQUEST)             # first, so that a crash here can't repeat it for ever
    if req.get("restart"):
        return
    progress = Progress()
    progress.serve(int(os.environ.get("AGENT_PORT", "8888")))
    problems, done = [], []
    branch = req.get("branch")
    if req.get("pull"):
        progress.say("Getting the %s from GitHub" % ("branch " + branch if branch else "new version"))
        was = git("rev-parse", "--abbrev-ref", "HEAD")[1]
        if branch:
            was, old, why = switch(REPO, branch)
            new = git("rev-parse", "HEAD")[1]
        else:
            old, new, why = pull(REPO, progress)
        now = git("rev-parse", "--abbrev-ref", "HEAD")[1]
        if why:
            problems.append(("He is still on the branch %s. " % now if branch else "The update was not installed. ") + why)
        elif new != old:
            progress.say("Checking that the new version loads")
            if loads(progress):
                write_json(TRIAL, {"old": old, "new": new, "branch": was})
                done.append(("He is on the branch %s now: " % now if branch else "Updated to ") + git("log", "-1", "--format=%h %s")[1])
            else:
                back, why = go_back(REPO, was, old)
                problems.append("The new version does not load, so the previous one %s. See the log." %
                                ("was put back" if back else "should be put back, but that failed: " + why[-200:]))
        else:
            done.append("He is on the branch %s now, with the same version" % now if branch else "Already up to date")
    base_failed = False
    if req.get("pull") and not branch and os.path.isdir(os.path.join(BASE, ".git")):
        progress.say("Getting the robot base files from GitHub")
        old, new, why = pull(BASE, progress)
        base_failed = bool(why)
        if why:
            problems.append("The robot base files were not updated. " + why)
        elif new != old:
            done.append("Robot base files updated")
    for name in req.get("scripts") or []:
        if name not in SCRIPTS:
            continue
        if name in ("mega", "esp32") and base_failed:
            problems.append("The %s was not flashed" % ("Mega" if name == "mega" else "ESP32"))
            continue
        label, cmd = SCRIPTS[name][:2]
        port = esp32_port() if name == "esp32" else None
        if port:
            cmd = cmd + [port]
        progress.say("Running: " + label)
        if progress.run(cmd):
            done.append("Mega flashed. If the wheelbase does not connect, unplug it and plug it back in" if name == "mega" else
                        "ESP32 flashed" if name == "esp32" else label + ": done")
        else:
            problems.append(label + ": failed. See the log.")
    write_json(LAST, {"ok": not problems, "time": time.strftime("%Y-%m-%d %H:%M"), "text": ". ".join(problems + done), "log": tail(3000)})
    progress.say("Starting the agent")
    time.sleep(1.6)             # so that an open page sees this step
    progress.close()


def rollback():
    """Called when the agent stopped with an error. True when the previous version was put back."""
    trial = read_json(TRIAL)
    remove(TRIAL)
    if not trial.get("old") or git("rev-parse", "HEAD")[1] != trial.get("new"):
        return False
    ok, text = go_back(REPO, trial.get("branch") or git("rev-parse", "--abbrev-ref", "HEAD")[1], trial["old"])
    print("[update] The new version stopped with an error. %s" %
          ("The previous version was put back." if ok else "Could not go back: " + text))
    write_json(LAST, {"ok": False, "time": time.strftime("%Y-%m-%d %H:%M"), "log": tail(3000) + last_error(),
                      "text": "The new version stopped with an error in its first minute, so the previous one was put back."})
    return ok


def restart():
    sys.stdout.flush()
    os.chdir(REPO)
    os.execvp("bash", ["bash", os.path.join(HERE, "run.sh"), "--foreground"])      # this process is in the background already


def main():
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    if what == "status":
        print(json.dumps(status(fetch=True), indent=1))
    elif what == "apply":
        try:
            apply()
        except Exception as e:
            print("[update] %s" % e)
            try:
                write_json(LAST, {"ok": False, "time": time.strftime("%Y-%m-%d %H:%M"), "text": "The update failed: %s" % e, "log": tail(3000)})
            except (OSError, IOError):
                pass
        restart()
    elif what == "rollback":
        if rollback():
            restart()
        return 1
    else:
        print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
