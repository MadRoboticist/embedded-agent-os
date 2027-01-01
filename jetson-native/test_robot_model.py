#!/usr/bin/env python3
"""His model as a file: that it is the one on his page, that it is good glTF, and that another robot can have another one."""
import json
import math
import os
import re
import shutil
import struct
import subprocess
import tempfile

os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp()
import robot_model
import robot_service
import simulator

good = bad = 0


def check(name, ok, detail=""):
    global good, bad
    good, bad = good + bool(ok), bad + (not ok)
    print("PASS" if ok else "FAIL", name, "" if ok else detail)


HERE = os.path.dirname(os.path.abspath(__file__))
with open(os.path.join(HERE, "web_ui.html"), encoding="utf-8") as f:
    PAGE = f.read()


def page(size):
    """What simBuildRobot on his page makes of these sizes, and where simLimbs puts the arms."""
    cut = lambda a, b: PAGE[PAGE.index(a):PAGE.index(b, PAGE.index(a))]
    js = cut("// Small 4x4 matrices", "function simLook(") + cut("// Shapes. Each is convex", "// What stands around, the same way") + cut("var SIM_ARM_IN", "// One picture into a part")
    js += """var out = [], simGl = {}; function simDrawMesh(name, m) { out.push([name, m]); }
var size = %s; simGl.robot = simBuildRobot(size); simLimbs(simMove(0, 0, 0), {arms: {left: 30, right: 75}, roll: {left: 0, right: 0}}, size);
console.log(JSON.stringify({parts: simGl.robot, at: out}));""" % json.dumps(size)
    path = os.path.join(os.environ["AGENT_WEIGHTS_ROOT"], "page.js")
    with open(path, "w", encoding="utf-8") as f:
        f.write(js)
    return json.loads(subprocess.check_output(["node", path]).decode("utf-8"))


def read(file):
    magic, version, size = struct.unpack("<4sII", file[:12])
    n, kind = struct.unpack("<I4s", file[12:20])
    m, kind2 = struct.unpack("<I4s", file[20 + n:28 + n])
    ok = (magic, version, size, kind, kind2, m % 4, n % 4) == (b"glTF", 2, len(file), b"JSON", b"BIN\0", 0, 0) and len(file) == 28 + n + m
    return ok, json.loads(file[20:20 + n].decode("utf-8")), file[28 + n:]


def times(a, b):
    return [sum(a[k * 4 + r] * b[c * 4 + k] for k in range(4)) for c in range(4) for r in range(4)]


def placed(g, joints):
    """{node: its matrix}, with the joints turned as the app does it."""
    out = {}

    def go(i, above):
        n = g["nodes"][i]
        m = n.get("matrix") or [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0] + n.get("translation", [0, 0, 0]) + [1]
        x = n.get("extras", {})
        if "joint" in x:
            a = joints[x["joint"]] * x["times"]
            m = times(m, [1, 0, 0, 0, 0, math.cos(a), math.sin(a), 0, 0, -math.sin(a), math.cos(a), 0, 0, 0, 0, 1])
        out[n["name"]] = times(above, m)
        for c in n.get("children", []):
            go(c, out[n["name"]])
    go(0, [-1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1])      # back into his own frame
    return out


usual = robot_model._sizes()
odd = dict(usual, height=1.5, length=1.2, width=0.7, axle=0.4, wheel=0.4, back_side=0.05, back_off=0.4, tow=True)
if shutil.which("node"):
    for name, size in (("as he is", usual), ("with other sizes and the tow post", odd)):
        theirs, mine = page(size), robot_model.parts(size)
        off = [k for k in mine if len(mine[k]) * 11 != len(theirs["parts"][k]) or max(abs(a - b) for a, b in zip([x for c in mine[k] for x in c], theirs["parts"][k])) > 1e-6]
        check("the same model as on his page, %s" % name, len(mine) == 9 and not off, off)
        at, where = placed(read(robot_model.build(size))[1], {"left": math.radians(30), "right": math.radians(75)}), {}
        for n, (k, m) in enumerate(theirs["at"]):
            where[k if k != "wheel" else ("leftwheel", "rightwheel")[n > 4]] = m
        check("and his arms and wheels are where they are there, %s" % name, len(where) == 8 and all(abs(a - b) < 1e-6 for k in where for a, b in zip(where[k], at[k])), [k for k in where if max(abs(a - b) for a, b in zip(where[k], at[k])) > 1e-6])
else:
    print("SKIP the comparison with his page: there is no node here")

file = robot_model.model()
ok, g, data = read(file)
check("a proper file", ok and g["asset"]["version"] == "2.0" and g["buffers"][0]["byteLength"] == len(data) and "uri" not in json.dumps(g))
size = {5126: 4, 5125: 4, 5123: 2}
wide = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}
check("nothing in it points outside", all(v["byteOffset"] % 4 == 0 and v["byteOffset"] + v["byteLength"] <= len(data) for v in g["bufferViews"]) and
      all(a["count"] * size[a["componentType"]] * wide[a["type"]] == g["bufferViews"][a["bufferView"]]["byteLength"] for a in g["accessors"]))
ends = []
for m in g["meshes"]:
    for p in m["primitives"]:
        v = g["bufferViews"][g["accessors"][p["indices"]]["bufferView"]]
        ends.append(max(struct.unpack("<%dI" % (v["byteLength"] // 4), data[v["byteOffset"]:v["byteOffset"] + v["byteLength"]])) == g["accessors"][p["attributes"]["POSITION"]]["count"] - 1)
check("every triangle has its corners", ends and all(ends))
check("with the texts on him", len(g["materials"]) == 2 and data[g["bufferViews"][g["images"][0]["bufferView"]]["byteOffset"]:][:4] == b"\x89PNG")
check("not large, and built once", len(file) < 600000 and robot_model.model() is file, len(file))
v = robot_model.version()
simulator._get()._set["height"] = 60
ok, g, data = read(robot_model.model())
check("measured anew he gets a new one", robot_model.version() != v and abs(max(a["max"][2] for a in g["accessors"] if "max" in a) - 60 * 0.0254) < 0.01)
robot_service.SERVICE = type("Service", (), {"arms_at": {"left": 14.0, "right": 90.0}})
check("how his arms stand", robot_model.joints() == {"left": 0.244, "right": 1.571}, robot_model.joints())

# ---- a robot that isn't Twisty
with open(robot_model.MODEL, "wb") as f:
    f.write(b"glTF" + b"\2\0\0\0" + b"\x1c\0\0\0" + b"another robot..." )
check("another robot sends its own", robot_model.version().startswith("file-") and b"another robot" in robot_model.model() and robot_model.joints() is None)
with open(robot_model.MODEL, "wb") as f:
    f.truncate(robot_model.MOST + 1)
check("one that is far too large isn't sent", robot_model.version().startswith("twisty-"))
os.remove(robot_model.MODEL)
check("and without it he is Twisty again", robot_model.model()[:4] == b"glTF" and robot_model.version().startswith("twisty-"))
print("%d passed, %d failed" % (good, bad))
raise SystemExit(1 if bad else 0)
