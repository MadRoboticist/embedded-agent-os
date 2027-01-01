#!/usr/bin/env python3
"""His map from the photos alone, as if somebody had handed over a heap of pictures without a word about the camera.

Which details are the same in many photos settles where each one was taken, how the lenses see (how wide, and how much they bend the
picture) and where the details are, all at once. That is done by a proven program (COLMAP, in rebuild_work.py), in a process of its
own that comes last on the TX1, and that is held while he moves. It is fetched once, by a button on the page (about 310 MB), into the
folder of the weights; nothing is installed in the system. Nothing leaves him, and no API is asked.

Pictures can't tell how big all of it is, nor what is up. That comes from the one thing that is known: his two cameras sit so and so
far from each other, and while he turns, the one behind goes around the one in front. Test: test_rebuild.py. Python 3.6"""
import hashlib
import io
import json
import math
import os
import shutil
import signal
import subprocess
import tarfile
import threading
import time
import urllib.request

import cv2
import numpy as np

import motion_priority
import simulator
import spots
import stitch

HERE = os.path.dirname(os.path.abspath(__file__))
DIR = os.path.join(simulator.ROOT, "rebuild_engine")
FETCH = "https://conda.anaconda.org/conda-forge/linux-aarch64/micromamba-2.10.0-1.tar.bz2"
SHA = "e36cb66243374ea21d98a635e5ed697f270e0b0d4007972512bab2a10bad2174"
MOST = 240                      # photos: every one is compared with every other
LEAST = 12
FREE_MB, SPACE_MB = 600, 2500
LONGEST_S = 3 * 3600.0


class Failed(Exception):
    """With what a person should read."""


# ------------------------------------------------------------- the program

def python():
    """The Python that has the program, or None."""
    p = os.environ.get("AGENT_REBUILD_PYTHON") or os.path.join(DIR, "env", "bin", "python3.11")
    return p if os.path.exists(p) and (os.environ.get("AGENT_REBUILD_PYTHON") or os.path.exists(os.path.join(DIR, "ready"))) else None


def fetch(say, stop=lambda: False):
    """Get the program. Exactly the files that rebuild_engine.txt names, each one checked."""
    if os.uname().machine != "aarch64":
        raise Failed("The program for it is only prepared for the TX1.")
    if not os.path.isdir(DIR):
        os.makedirs(DIR)
    if shutil.disk_usage(DIR).free / 1e6 < SPACE_MB:
        raise Failed("There is too little space for it: it needs %.1f GB." % (SPACE_MB / 1000.0))
    say("He fetches the program that puts photos together (310 MB, only once)...")
    tool, env = os.path.join(DIR, "micromamba"), os.path.join(DIR, "env")
    if not os.path.exists(tool):
        with urllib.request.urlopen(FETCH, timeout=60) as r:
            data = r.read()
        if hashlib.sha256(data).hexdigest() != SHA:
            raise Failed("The program could not be fetched: the file is not the expected one.")
        with tarfile.open(fileobj=io.BytesIO(data)) as t:
            body = t.extractfile("bin/micromamba").read()
        with open(tool + ".tmp", "wb") as f:
            f.write(body)
        os.chmod(tool + ".tmp", 0o755)
        os.replace(tool + ".tmp", tool)
    shutil.rmtree(env, ignore_errors=True)
    log = os.path.join(DIR, "fetch.log")
    with open(log, "wb") as f:
        p = subprocess.Popen(["nice", "-n", "15", tool, "create", "-y", "-q", "-p", env, "-f", os.path.join(HERE, "rebuild_engine.txt")], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                             env=dict(os.environ, MAMBA_ROOT_PREFIX=os.path.join(DIR, "root")))
        _wait(p, stop, 3600.0)
    if p.returncode == 0:
        p = subprocess.Popen([os.path.join(env, "bin", "python3.11"), "-c", "import pycolmap, numpy"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        _wait(p, stop, 300.0)
    if p.returncode != 0:
        with open(log, "rb") as f:
            print("[rebuild] fetching: %s" % f.read()[-1500:].decode("utf-8", "replace"))
        raise Failed("The program could not be fetched. Is he online? Try again later.")
    shutil.rmtree(os.path.join(DIR, "root"), ignore_errors=True)
    with open(os.path.join(DIR, "ready"), "w") as f:
        f.write("1")


def _wait(p, stop, most_s, line=None):
    """Until the process has ended. It is held while he moves by himself: then the TX1 is needed for that."""
    end, held = time.monotonic() + most_s, False
    try:
        while p.poll() is None:
            if stop():
                raise Failed("")
            if time.monotonic() > end:
                raise Failed("It took too long, so he gave it up.")
            # Only while he moves by himself. held() is also set while somebody talks with him in chat mode, and that could hold a
            # task a person started for as long as the chat goes on. Planning and driving by himself still pause it, for a while.
            if motion_priority.moving() != held:
                held = not held
                p.send_signal(signal.SIGSTOP if held else signal.SIGCONT)
            if line is not None:
                line()
            time.sleep(0.2)
    finally:
        if p.poll() is None:
            p.kill()
            p.wait(10)


# ------------------------------------------------------------- from pictures to places

def solve(photos, say=lambda part, what: None, stop=lambda: False):
    """photos: {"front/0001.jpg": JPEG}. What rebuild_work.py found."""
    exe = python()
    if exe is None:
        raise Failed("The program for it is not here yet.")
    job = os.path.join(simulator.ROOT, "rebuild_job")
    shutil.rmtree(job, ignore_errors=True)
    try:
        for name, data in photos.items():
            path = os.path.join(job, "images", name)
            if not os.path.isdir(os.path.dirname(path)):
                os.makedirs(os.path.dirname(path))
            with open(path, "wb") as f:
                f.write(data)
        log = os.path.join(job, "log.txt")
        with open(log, "wb") as f:
            p = subprocess.Popen(["nice", "-n", "15", exe, os.path.join(HERE, "rebuild_work.py"), job], stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                 env=dict((k, v) for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME", "LD_LIBRARY_PATH", "LD_PRELOAD")))
            seen = [0]

            def line():
                with open(log, "rb") as g:
                    g.seek(seen[0])
                    new = g.read()
                seen[0] += new.rfind(b"\n") + 1
                last = [l for l in new[:new.rfind(b"\n") + 1].decode("utf-8", "replace").split("\n") if l.startswith("P ")]
                if last:
                    _, part, what = last[-1].split(" ", 2)
                    say(float(part), what)
            _wait(p, stop, LONGEST_S, line)
            line()
        if p.returncode != 0:
            with open(log, "rb") as f:
                print("[rebuild] %s" % f.read()[-1500:].decode("utf-8", "replace"))
            raise Failed("The program for it ended with an error (%s)." % p.returncode)
        with open(os.path.join(job, "result.json")) as f:
            return json.load(f)
    finally:
        shutil.rmtree(job, ignore_errors=True)


def _middle(a):
    """Of angles."""
    a = np.asarray(a, float)
    m = math.atan2(np.median(np.sin(a)), np.median(np.cos(a)))
    return m + float(np.median((a - m + math.pi) % (2 * math.pi) - math.pi))


def _axle(x, y, h, mount):
    """Where the middle of his axle is when a camera is there and he (or his back, for the one behind) faces h."""
    d, e = mount["ahead"], mount.get("side") or 0.0
    return x - d * math.sin(h) - e * math.cos(h), y - d * math.cos(h) + e * math.sin(h)


def _strays(photos, sizes, pairs, rounds, front, back, most=0.12):
    """Leave out what contradicts how he is built: his cameras are bolted together, and in one full turn his axle stays about where it is.
    What repeats, like the boards of a wall, can put a photo in a wrong place without anything else giving it away. most: metres that the places
    of two photos from the same moment may be apart."""
    at = {}
    for n, p in photos.items():
        b = n.startswith("back")
        h = p[3] - math.radians(sizes["back_yaw" if b else "yaw"])
        at[n] = np.array(_axle(p[0], p[1], h, back if b else front)), h
    far = set()
    for r in rounds:
        r = [n for n in r if n in at]
        if len(r) >= 6:
            q = np.array([at[n][0] for n in r])
            off = np.hypot(*(q - np.median(q, 0)).T)
            far.update(n for n, o in zip(r, off) if o > max(1.25 * most, 3 * np.median(off)))
    gone = set(far)
    for a, b in pairs:
        if a in at and b in at and not (a in far or b in far) and (np.hypot(*(at[a][0] - at[b][0])) > most or abs(stitch.turned(at[b][1] - at[a][1] - math.pi)) > 0.07):
            gone.update((a, b))
    for n in gone:
        del photos[n]


def _by_both(P, pairs, front, back):
    """(which way is up, metres for each unit of the model), by how far his two cameras are from each other."""
    way = np.array([np.subtract(P[b]["at"], P[a]["at"]) for a, b in pairs])         # from the one in front to the one behind
    far = np.linalg.norm(way, axis=1)
    ok = np.abs(far / np.median(far) - 1) < 0.15
    real = math.hypot(math.hypot(front["ahead"] + back["ahead"], (front.get("side") or 0.0) + (back.get("side") or 0.0)), front["camera"] - back["camera"])
    if ok.sum() < 6 or ok.mean() < 0.6:
        raise Failed("The photos of his two cameras don't agree on how far they are from each other.")
    way, scale = way[ok], real / float(np.median(far[ok]))
    # He turns around up: along it, all of these ways are alike
    for _ in range(3):
        _, s, v = np.linalg.svd(way - way.mean(0), full_matrices=False)
        off = np.abs((way - way.mean(0)).dot(v[2]))
        way = way[off <= max(3 * np.median(off), 1e-9)]
    if s[1] < 0.25 * s[0] or len(way) < 5:
        raise Failed("He has to turn all the way around once, so that it shows what is up.")
    up = v[2]
    if np.mean([np.dot(up, P[n]["turn"][1]) for n in P]) > 0:       # the second row is down in the picture
        up = -up
    return up, scale


def _circle(p):
    """(middle, radius, how far the places are off) of the circle that most of the places lie on, n x 2."""
    a, y, w = np.hstack([2 * p, np.ones((len(p), 1))]), (p ** 2).sum(1), np.ones(len(p))
    for _ in range(20):
        c = np.linalg.lstsq(a * w[:, None], y * w, rcond=-1)[0]
        far = math.sqrt(max(1e-12, c[2] + c[:2].dot(c[:2])))
        off = np.abs(np.hypot(*(p - c[:2]).T) - far)
        w = 1.0 / (1.0 + (off / (0.1 * far)) ** 2)
    return c[:2], far, float(np.median(off))


def _by_turns(P, points, pairs, rounds, front, back):
    """(up, scale, {how the camera behind sits, by the names of simulator.size()}), or None.
    How far the camera in front is off comes out badly: it sits above his axle and hardly moves while he turns. But the one behind swings
    around him in a circle, all turns are around the same upright line, and much of what he sees lies on the floor."""
    rounds, axes = [[n for n in r if n in P] for r in rounds], []
    for r in rounds:
        for side in ("front", "back"):
            f = [np.array(P[n]["turn"]) for n in r if n.startswith(side)]
            for a, b in zip(f, f[4:]):
                q = b.T.dot(a)
                v = np.array([q[2, 1] - q[1, 2], q[0, 2] - q[2, 0], q[1, 0] - q[0, 1]])
                if np.linalg.norm(v) > 0.4:                     # turned by more than 12 degrees
                    v = v / np.linalg.norm(v)
                    axes.append(v if v.dot(a[1]) < 0 else -v)   # the second row is down in the picture
    if len(axes) < 8:
        return None
    up = np.median(axes, axis=0)
    up /= np.linalg.norm(up)
    if np.percentile(np.degrees(np.arccos(np.clip(np.array(axes).dot(up), -1, 1))), 80) > 5:
        return None                             # they don't agree on it
    x = np.cross([0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [1.0, 0.0, 0.0], up)
    x /= np.linalg.norm(x)
    flat, radii = np.stack([x, np.cross(up, x)]), []
    for r in rounds:
        b = [n for n in r if n.startswith("back")]
        if len(b) >= 10:
            c, far, off = _circle(np.array([flat.dot(P[n]["at"]) for n in b]))
            if off < 0.2 * far:
                radii.append((far, len(b), set(b)))
    if not radii or max(k[0] for k in radii) > 1.35 * min(k[0] for k in radii):
        return None
    far = float(np.average([k[0] for k in radii], weights=[k[1] for k in radii]))
    scale, both = math.hypot(back["ahead"], back.get("side") or 0.0) / far, [(a, b) for a, b in pairs if any(b in k[2] for k in radii)]
    if len(both) < 6:
        return None
    high = float(np.median([up.dot(P[a]["at"]) for a, _ in both]))
    # The floor: as deep below him as his camera in front is high. By that the size is surer than by the small circle
    below = (high - np.asarray(points, float).reshape(-1, 3).dot(up)) * scale / front["camera"]
    many = np.convolve(np.histogram(below, np.arange(0.4, 2.0, 0.04))[0], np.ones(3) / 3.0, "same")
    k = int(np.argmax(many))
    if not 0.5 < 0.42 + 0.04 * k < 1.8 or many[k] < max(20, 1.5 * np.median(many)):
        return None
    scale /= float(np.median(below[np.abs(below - 0.42 - 0.04 * k) < 0.06]))
    drop = float(np.median([up.dot(np.subtract(P[a]["at"], P[b]["at"])) for a, b in both])) * scale
    # Where the one behind sits, beside the one in front. What he turned around is the same for both, wherever that was
    head = dict((a, math.atan2(*flat.dot(P[a]["turn"][2])) - math.radians(front.get("yaw") or 0.0)) for a, _ in both)
    sits = []
    for _, _, those in radii:
        some = [p for p in both if p[1] in those]
        if len(some) >= 8:
            f, b = [_sits(np.array([flat.dot(P[p[k]]["at"]) for p in some]) * scale, [head[p[0]] for p in some]) for k in (0, 1)]
            sits.append(np.append(b - f, len(some)))
    if not sits:
        return None
    d = np.average(np.array(sits)[:, :2], axis=0, weights=np.array(sits)[:, 2])
    yaw = math.degrees(stitch.turned(_middle([math.atan2(*flat.dot(P[b]["turn"][2])) - head[a] - math.pi for a, b in both])))
    return up, scale, {"back_camera": (front["camera"] - drop) / INCH, "back_side": (d[0] + (front.get("side") or 0.0)) / INCH,
                       "back_off": -(d[1] + front["ahead"]) / INCH, "back_yaw": yaw, "yaw": front.get("yaw") or 0.0}


def _sits(at, heads):
    """(right, ahead) of what he turned around, of a camera that was at these places when he faced that way."""
    s, c, o = np.sin(heads), np.cos(heads), np.zeros(len(at))
    a = np.concatenate([np.stack([o + 1, o, c, s], 1), np.stack([o, o + 1, -s, c], 1)])
    y, w = at.T.ravel(), np.ones(len(at))
    for _ in range(20):
        ww = np.concatenate([w, w])
        got = np.linalg.lstsq(a * ww[:, None], y * ww, rcond=-1)[0]
        w = 1.0 / (1.0 + (np.hypot(*(y - a.dot(got)).reshape(2, -1)) / 0.03) ** 2)
    return got[2:]


def upright(model, pairs, front, back, rounds=()):
    """The model in metres, with up where up is, or Failed. pairs: names of photos (of the camera in front, of the one behind) that were taken
    from the same place. rounds: names of those of each full turn. front, back: as simulator.mount(); only where they sit is used: how high, and how far from the axle.
    {"photos": {name: (x, y, z, heading of the camera, tilt, lean)}, "sizes": {...}, "points": n x 3, "sees": {name: [numbers of points]}}"""
    P = model["photos"]
    pairs = [(a, b) for a, b in pairs if a in P and b in P]
    if len(pairs) < 6:
        raise Failed("Too few photos of both cameras fit together. Let him turn once around where there is more to see.")
    front, back, more = dict(front), dict(back), {}
    got = _by_turns(P, model["points"], pairs, rounds, front, back)
    if got is not None and max(abs(got[2]["back_camera"] * INCH - back["camera"]), abs(got[2]["back_off"] * INCH - back["ahead"]), abs(got[2]["back_side"] * INCH + (back.get("side") or 0.0))) < 0.07:
        got = None                              # it sits where he was told: then how far they are apart is the more exact measure
    if got is None:
        up, scale = _by_both(P, pairs, front, back)
    else:
        up, scale, more = got
        back.update(camera=more["back_camera"] * INCH, ahead=more["back_off"] * INCH, side=-more["back_side"] * INCH)
    # Turn it so that up is z
    x = np.cross([0.0, 1.0, 0.0] if abs(up[1]) < 0.9 else [1.0, 0.0, 0.0], up)
    x /= np.linalg.norm(x)
    turn = np.stack([x, np.cross(up, x), up])
    photos = {}
    for n, p in P.items():
        look, right = turn.dot(p["turn"][2]), turn.dot(p["turn"][0])
        level = np.cross(look, [0.0, 0.0, 1.0])                         # to the right, if the camera didn't lean
        level /= max(1e-9, np.linalg.norm(level))
        photos[n] = tuple(scale * turn.dot(p["at"])) + (math.atan2(look[0], look[1]), -math.asin(max(-1.0, min(1.0, look[2]))),
                                                        math.atan2(float(np.dot(right, np.cross(look, level))), float(np.dot(right, level))))
    heads = [(math.atan2(photos[a][0] - photos[b][0], photos[a][1] - photos[b][1]), photos[a], photos[b]) for a, b in pairs]
    sizes = {}
    for pre, side, k in (("", "front", 1), ("back_", "back", 2)):
        cam, mine = model["cameras"][side], [p for n, p in photos.items() if n.startswith(side)]
        sizes[pre + "fov"] = math.degrees(2 * math.atan(cam["w"] / 2.0 / cam["f"]))
        sizes[pre + "bend"] = 100 * cam["k"]
        sizes[pre + "tilt"] = math.degrees(float(np.median([p[4] for p in mine])))
        sizes[pre + "lean"] = math.degrees(float(np.median([p[5] for p in mine])))
        sizes[pre + "yaw"] = math.degrees(stitch.turned(_middle([h[k][3] - h[0] - (math.pi if k == 2 else 0) for h in heads])))
    sizes.update((k, float(v)) for k, v in more.items())
    # A photo that points somewhere else than its camera can was put in the wrong place
    for n in list(photos):
        pre = "back_" if n.startswith("back") else ""
        if abs(photos[n][4] - math.radians(sizes[pre + "tilt"])) > 0.07 or abs(photos[n][5] - math.radians(sizes[pre + "lean"])) > 0.07:
            del photos[n]
    _strays(photos, sizes, pairs, rounds, front, back, 0.3 if more else 0.12)      # that they are off by some is why it took the turns
    q = scale * np.asarray(model["points"], float).reshape(-1, 3).dot(turn.T)
    high = float(np.median([p[2] for n, p in photos.items() if n.startswith("front")])) - front["camera"]
    q = q - (0, 0, high)
    photos = dict((n, (p[0], p[1], p[2] - high) + p[3:]) for n, p in photos.items())
    return {"photos": photos, "sizes": sizes, "points": q, "sees": dict((n, P[n]["sees"]) for n in photos), "floor": _floor(q), "misfit": model["misfit"]}


def _floor(q):
    """How high the lowest level that much lies on is, by what is known of the cameras, or None."""
    z = q[(q[:, 2] > -1.0) & (q[:, 2] < 0.8), 2]
    if len(z) < 60:
        return None
    many = np.histogram(z, np.arange(-1.0, 0.81, 0.04))[0]
    k = np.nonzero(many >= max(15, 0.35 * many.max()))[0]
    at = -1.0 + 0.04 * k[0]
    near = z[np.abs(z - at - 0.02) < 0.06]
    return float(np.median(near))


INCH = 0.0254
LIMITS = {"back_camera": (4, 90), "back_off": (-10, 40), "back_side": (-20, 20), "tilt": (-20, 55), "fov": (30, 125), "bend": (-60, 60), "lean": (-20, 20), "yaw": (-40, 40)}


def checked(got):
    """Failed, if it can't be true."""
    for k, v in got["sizes"].items():
        lo, hi = LIMITS[k if k in LIMITS else k.replace("back_", "")]
        if not lo <= v <= hi:
            raise Failed("The photos fit together in a way that can't be right (%s: %.0f), so his map stays as it is." % (k.replace("_", " "), v))
    if got["floor"] is not None and abs(got["floor"]) > 0.3:
        raise Failed("The floor would be %.0f inches off, so his map stays as it is. Are the heights of his cameras right under Settings, Cameras and sensors?" % (abs(got["floor"]) / 0.0254))
    if got["misfit"] > 2.5:
        raise Failed("The photos don't fit together well enough, so his map stays as it is.")


# ------------------------------------------------------------- his map

def names(views):
    """{number of a view: name of its picture}"""
    return dict((v.n, "%s/%05d.jpg" % ("back" if v.back else "front", i)) for i, v in enumerate(views))


def standing(views, links):
    """(names()' pairs between which he didn't move, as numbers of (front, back); the numbers of the photos of each full turn)."""
    still, rings = set(), [[v.n for v in r] for r in spots.rings(views, links)]
    for a, b, p, _, _ in links:
        if math.hypot(p[0], p[1]) < 0.08 and abs(stitch.turned(p[2] - math.pi)) < 0.12:
            still.add((a, b))
            still.add((b, a))
    of = dict((n, i) for i, r in enumerate(rings) for n in r)
    return [(a.n, b.n) for a, b in zip(views, views[1:]) if not a.back and b.back and ((a.n, b.n) in still or a.n in of and of[a.n] == of.get(b.n))], rings


def run(st, say=lambda part, what: None, stop=lambda: False):
    """Photos of this map -> what upright() returns, by numbers of views. The map isn't changed."""
    with st.lock:
        views, links = [v for v in st.views if v.jpeg and v.cam is None][-MOST:], list(st.links)
    if len(views) < LEAST:
        raise Failed("There are too few photos on this map. Let him turn once around first.")
    if sum(v.back for v in views) < 6 or sum(not v.back for v in views) < 6:
        raise Failed("It takes photos of both cameras: how far they are from each other tells how big everything is.")
    name = names(views)
    res = solve(dict((name[v.n], bytes(v.jpeg)) for v in views), say, stop)
    if not res["models"]:
        raise Failed("The photos have too little in common to put them together.")
    model, back = res["models"][0], dict((s, n) for n, s in name.items())
    pairs, rounds = standing(views, links)
    got = upright(model, [(name[a], name[b]) for a, b in pairs], st.mount(False), st.mount(True), [[name[n] for n in r] for r in rounds])
    checked(got)
    if len(got["photos"]) < 0.4 * len(views):
        raise Failed("Only %d of %d photos fit together, so his map stays as it is. More photos in between would help." % (len(got["photos"]), len(views)))
    got["photos"] = dict((back[s], p) for s, p in got["photos"].items())
    got["sees"] = dict((back[s], p) for s, p in got["sees"].items())
    got.update(asked=len(views), seconds=res["seconds"])
    return got


def _tell(v, at, places):
    """His own landmarks beside a point that was found get its place: by them he knows where he is when he comes by again."""
    if not len(v.at) or not len(at):
        return
    d = np.hypot(v.at[:, None, 0].astype(float) - at[None, :, 0], v.at[:, None, 1].astype(float) - at[None, :, 1])
    n = d.argmin(1)
    ok = d[np.arange(len(n)), n] < 1.5
    v.spot[ok], v.sure[ok] = places[n[ok]], 5


def apply(st, got):
    """Lay the map out like that. st.mount must already give what got["sizes"] says. Numbers of the views that were placed."""
    with st.lock:
        by = dict((v.n, v) for v in st.views if v.n in got["photos"])
        if len(by) < 0.8 * len(got["photos"]):
            return set()                    # the map was changed meanwhile
        new = {}
        for n, v in by.items():
            m, (x, y, _, look) = st.mount(v.back), got["photos"][n][:4]
            h = look - math.radians(m.get("yaw") or 0.0)
            new[n] = _axle(x, y, h, m) + (stitch.turned(h),)
        last = [v for v in st.views if v.n in by][-1]           # where he is now stays where it is
        frame = stitch.add(last.pose, stitch.sub(new[last.n], (0.0, 0.0, 0.0)))
        old = st.poses()
        new = dict((n, stitch.add(frame, p)) for n, p in new.items())
        for v in st.views:
            if v.n in new:
                v.pose = tuple(float(k) for k in new[v.n])
            elif v.cam is None or stitch.which(v) == stitch.UP:     # goes along with its neighbour
                n = min(new, key=lambda n: math.hypot(old[n][0] - old[v.n][0], old[n][1] - old[v.n][1]) + 0.5 * abs(stitch.turned(old[n][2] - old[v.n][2])))
                v.pose = tuple(float(k) for k in stitch.add(new[n], stitch.sub(old[n], old[v.n])))
        ns, exact = [v.n for v in st.views if v.n in new], np.diag([0.01 ** -2, 0.01 ** -2, 0.004 ** -2])
        by_pose = st.poses()
        links, at = [], np.array([new[n] for n in ns])
        for i, n in enumerate(ns):
            d = np.hypot(at[:, 0] - at[i, 0], at[:, 1] - at[i, 1]) + 0.3 * np.abs((at[:, 2] - at[i, 2] + math.pi) % (2 * math.pi) - math.pi)
            for k in set(list(np.argsort(d)[1:4]) + ([i - 1] if i else [])):
                links.append((ns[int(k)], n, stitch.sub(new[ns[int(k)]], new[n]), exact, "landmarks"))
        # What was measured with wrong numbers ties nothing together any more: those photos only go along
        laser = [l for l in st.links if l[4] in ("laser", "depth")]
        st.links = links + laser + [(a, b, stitch.sub(by_pose[a], by_pose[b]), np.diag([1.0, 1.0, 9.0]), "moves") for a, b in set((l[0], l[1]) for l in st.links) if a not in new or b not in new]
        for n, v in by.items():
            q = got["points"][got["sees"][n]].reshape(-1, 3)
            v.sure[:], v.cloud, v.shape = 0, v.cloud[:0], None
            st._place_details(v)
            if len(q):
                flat = [stitch.sub(new[n], stitch.add(frame, (a, b, 0.0)))[:2] for a, b in q[:, :2]]
                q = np.concatenate([np.array(flat), q[:, 2:3]], 1)
                img = st._picture(v)
                p, front = st._lens(v).pixels(q)
                ok = front & (p[:, 0] >= 0) & (p[:, 1] >= 0) & (p[:, 0] < img.shape[1]) & (p[:, 1] < img.shape[0])
                c = p[ok].astype(int)
                st._more(v, np.concatenate([q[ok], img[c[:, 1], c[:, 0]].astype(float)], 1))
                _tell(v, p[ok], q[ok])
            st._write(v.n, st._arrays(v))
        for v in st.views:
            if v.n not in by and v.cam is None:
                v.sure[:], v.cloud, v.shape = 0, v.cloud[:0], None
            st._place_details(v)
        st._canvas = None
        st.version += 1
        st.points_version += 1
    st.save(True)
    return set(new)
