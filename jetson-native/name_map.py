#!/usr/bin/env python3
"""Naming everything on a map with an API. Only when a person presses the button, see awareness.Awareness.name_all.

He has photos from all over the map, each with the place he took it from. An API is good at one part of it only: what a thing is
called. Where it stands he measures himself (awareness._laser_in, solid.py). So a request shows it many photos at once, small and
numbered, and it answers with names and boxes. Photos that show nearly the same are left out.

Each answer is kept beside the map (names.json) as soon as it is there: no photo is ever sent for this twice, and after a stop or
a failure only the missing ones go out. The answers also teach him to know these things by sight and to describe such pictures.
Python 3.6. Test: test_name_map.py"""
import json
import math
import os

import restitch

IN_ONE = 24                     # photos in a request
NEAR_M, NEAR_H = 0.6, 0.4       # taken from as close as this, looking the same way within this (radians): one of them is enough
THINGS = 8                      # asked for in each photo at most
SYSTEM = (
    "You name things on the map of a small wheeled robot. You get photos that it took, on contact sheets; each photo has its number above it. "
    "Reply with this JSON only, without spaces or comments:\n"
    "{\"things\":[[photo,\"name\",x1,y1,x2,y2,floor,0,0,sure]],\"walls\":[]}\n"
    "photo: its number. x,y: whole percent of the width and height of that photo, 0,0 is its top left. The box is tight around the whole thing. "
    "floor: 1 if the lowest edge of the box is where the thing stands on the floor, else 0. sure: 0 to 100.\n"
    "At most %d things for each photo. First what the robot could bump into: furniture, tools, boxes, appliances, vehicles, doors. Then what stays in place and is easy to "
    "know again. The same thing gets the same name in every photo that shows it, and a different one than its neighbours: \"red tool cart\", not \"cart\". "
    "At most three words. Leave out people, animals, floor, walls and ceiling, loose small stuff, and parts of the robot at the edges: green metal arms, a green basket, "
    "a gray post, a tray with a circuit board." % THINGS)


def path(st):
    return os.path.join(st.folder, "names.json")


def kept(st):
    """{number of the photo: its things} of all that was answered already."""
    try:
        with open(path(st), encoding="utf-8") as f:
            got = json.load(f)
        return dict((int(k), v) for k, v in got.items())
    except (OSError, IOError, ValueError, AttributeError):
        return {}


def keep(st, new):
    data = dict(kept(st), **{})
    data.update(new)
    if not os.path.isdir(st.folder):
        os.makedirs(st.folder)
    with open(path(st) + ".tmp", "w", encoding="utf-8") as f:
        json.dump(dict((str(k), v) for k, v in data.items()), f)
    os.replace(path(st) + ".tmp", path(st))


def close(a, b):
    return a.back == b.back and math.hypot(a.pose[0] - b.pose[0], a.pose[1] - b.pose[1]) < NEAR_M and \
        abs((a.pose[2] - b.pose[2] + math.pi) % (2 * math.pi) - math.pi) < NEAR_H


def todo(st, known=None):
    """The photos that are still worth asking about: his own, in their place on the map, and unlike each other and those asked about before."""
    known = kept(st) if known is None else known
    off = st.unplaced()
    with st.lock:
        views = [v for v in st.views if v.jpeg and v.cam is None and v.n not in off]
    have, out = [v for v in views if v.n in known], []
    for v in views:
        if v.n not in known and not any(close(v, o) for o in have):
            out.append(v)
            have.append(v)
    return out


def tidy(got):
    """Some models give each thing its keys. Then they are put in a row, or it would be unknown which photo is meant."""
    if isinstance(got, dict) and isinstance(got.get("things"), list):
        rows = []
        for t in got["things"]:
            if isinstance(t, dict):
                box = t.get("box") if isinstance(t.get("box"), list) and len(t["box"]) == 4 else [t.get(k) for k in ("x1", "y1", "x2", "y2")]
                t = [t.get("photo", t.get("picture"))] + [t.get("name")] + box + [t.get("floor", 1), None, None, t.get("sure")]
            rows.append(t)
        return {"things": rows, "walls": []}
    return got


def requests(n):
    return (n + IN_ONE - 1) // IN_ONE


def sheets(views):
    return restitch.sheets(views)


def text(views):
    return "%d photos, numbered 1 to %d." % (len(views), len(views))
