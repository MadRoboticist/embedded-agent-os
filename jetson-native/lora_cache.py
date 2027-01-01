#!/usr/bin/env python3
"""Which weight sets llama-server holds in memory, managed like a cache: the router and the sets he uses most stay, the one that wasn't used for
longest makes room. All sets stay on the SSD. Needs the command that setup_fast_weights.sh builds into llama-server; without it every set is
loaded when llama-server starts, and bring() says so by returning None. Python 3.6 compatible. Stdlib only."""
import os
import threading
import time
import urllib.error

import weight_index

ROOM = 10                   # sets in memory. AGENT_LORA_SETS changes it
ALWAYS = 2                  # of the sets he uses most, besides the router
TIGHT_MB = 200              # with less free memory than this, one more makes room
AGAIN_S = 60                # before a server without the command, or a file that it refused, is asked again

_LOCK = threading.RLock()
_USED = {}                  # file: when it last answered
_NOT = {}                   # server address, or (file, its time): when it said no


def room():
    try:
        return max(2, int(os.environ.get("AGENT_LORA_SETS") or ROOM))
    except ValueError:
        return ROOM


def used(path):
    _USED[os.path.realpath(path)] = time.time()


def _free_mb():
    try:
        with open("/proc/meminfo") as f:
            return next(int(line.split()[1]) // 1024 for line in f if line.startswith("MemAvailable"))
    except (OSError, StopIteration, ValueError, IndexError):
        return None


def _entries():
    """{file: its index}"""
    out = {}
    for e in weight_index.list_indices():
        if e.get("path"):
            out[os.path.realpath(os.path.expanduser(e["path"]))] = e
    return out


def to_drop(path, loaded, free_mb=None):
    """The sets that go when path comes, the one unused for longest first."""
    want, known = os.path.realpath(path), _entries()
    often = sorted((e for e in known.values() if e.get("id") != "router" and e.get("hit_count")), key=lambda e: -int(e.get("hit_count") or 0))[:ALWAYS]
    stay = set(f for f, e in known.items() if e.get("id") == "router" or any(e is o for o in often))
    there = [p for p in loaded if os.path.realpath(p) != want]
    gone = [p for p in there if os.path.realpath(p) not in known]                   # their index was deleted

    def last(p):
        f = os.path.realpath(p)
        try:
            return _USED.get(f) or float(known[f].get("last_used") or 0)
        except (TypeError, ValueError):
            return 0.0
    rest = sorted((p for p in there if p not in gone and os.path.realpath(p) not in stay), key=last)
    n = len(there) - len(gone) + 1 - room()
    if free_mb is not None and free_mb < TIGHT_MB:
        n = max(n, 0) + 1
    return gone + rest[:max(0, n)]


def bring(path, base_url=None, fresh=False, loaded=None):
    """Load this file into llama-server while it runs. fresh: also if it is there, because the file is new. Returns the list of loaded sets, or
    None if that didn't work; refused() tells whether llama-server has the command and didn't like the file."""
    base = (base_url or weight_index.LLAMA_URL).rstrip("/")
    try:
        mark = (os.path.realpath(path), os.stat(path).st_mtime)
    except OSError:
        return None
    with _LOCK:
        now = time.time()
        if now - _NOT.get(base, 0) < AGAIN_S or not fresh and now - _NOT.get(mark, 0) < AGAIN_S:
            return None
        loaded = weight_index.get_lora_adapters(base) if loaded is None or fresh else loaded
        have = [a.get("path") or "" for a in loaded]
        # as llama-server knows it, so that the set is replaced instead of being there twice
        name = next((p for p in have if os.path.realpath(p) == mark[0]), os.path.abspath(path))
        if name in have and not fresh:
            return loaded
        try:
            got = weight_index._http_json("POST", base + "/lora-adapters/swap", {"load": name, "drop": to_drop(path, have, _free_mb())}, timeout=90)
        except urllib.error.HTTPError as e:
            _NOT[base if e.code in (404, 405, 501) else mark] = now
            return None
        except Exception:                       # not there, or busy for too long
            return None
        if not isinstance(got, list):
            return None
        _NOT.pop(mark, None)
        used(path)
        return got


def refused(path):
    """Whether llama-server just said no to this file itself."""
    try:
        return time.time() - _NOT.get((os.path.realpath(path), os.stat(path).st_mtime), 0) < AGAIN_S
    except OSError:
        return False
