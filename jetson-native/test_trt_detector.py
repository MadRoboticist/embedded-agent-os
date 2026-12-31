#!/usr/bin/env python3
"""Tests for the on-demand TensorRT YOLOv5n detector wrapper and agent hooks.

Python 3.6 compatible. Uses a fake tx1-detect executable; no GPU required.
"""
import ast
import json
import os
import stat
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="tx1_trt_test_")
CFG = tempfile.mkdtemp(prefix="tx1_trt_cfg_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
DET = os.path.join(TMP, "detector")
os.makedirs(DET)
os.environ["AGENT_DETECTOR_DIR"] = DET
os.environ.pop("AGENT_TRT_BIN", None)
os.environ.pop("AGENT_TRT_ENGINE", None)

import weight_index  # noqa: E402
import web_trainer  # noqa: E402
import agent_router  # noqa: E402
import local_agent  # noqa: E402
import agent_server  # noqa: E402
import zoom_crop  # noqa: E402
import trt_detector  # noqa: E402

PASS = 0
FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


for fn in ("trt_detector.py", "agent_server.py", "local_agent.py", "agent_router.py", "test_trt_detector.py"):
    src = open(os.path.join(HERE, fn)).read()
    tree = ast.parse(src)
    bad = []
    if hasattr(ast, "NamedExpr") and any(isinstance(n, ast.NamedExpr) for n in ast.walk(tree)):
        bad.append("walrus")
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names):
            bad.append("future annotations")
        if isinstance(n, ast.BinOp) and isinstance(n.op, ast.BitOr) and isinstance(n.left, (ast.Name, ast.Subscript)):
            bad.append("union")
        if hasattr(ast, "Match") and isinstance(n, ast.Match):
            bad.append("match")
        if isinstance(n, ast.Attribute) and n.attr in ("removeprefix", "removesuffix"):
            bad.append(n.attr)
        if isinstance(n, ast.keyword) and n.arg == "capture_output":
            bad.append("capture_output")
    check("py3.6 compat %s" % fn, not bad, bad)


def make_jpeg():
    from PIL import Image, ImageDraw
    import io
    im = Image.new("RGB", (640, 480), (60, 60, 60))
    d = ImageDraw.Draw(im)
    d.rectangle([80, 100, 240, 300], fill=(200, 40, 40))
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return buf.getvalue()


JPG = make_jpeg()

FAKE = os.path.join(TMP, "fake-tx1-detect")
LOG = os.path.join(TMP, "calls.log")
MODE = os.path.join(TMP, "mode.txt")

FAKE_SRC = r'''#!/usr/bin/env python3
import json, os, sys, time
args = sys.argv[1:]
if "--help" in args:
    print("fake")
    sys.exit(0)
mode = open(os.environ["FAKE_MODE"]).read().strip()
img = args[args.index("--image") + 1] if "--image" in args else ""
with open(os.environ["FAKE_LOG"], "a") as f:
    f.write("%s %s %s\n" % (time.time(), mode, os.path.exists(img)))
if mode == "sleep":
    time.sleep(5)
if mode == "badjson":
    print("{not json")
    sys.exit(0)
if mode == "crash":
    sys.stderr.write("boom\n")
    sys.exit(3)
if mode == "error":
    print(json.dumps({"ok": False, "error": "engine broke", "detections": []}))
    sys.exit(1)
if mode == "empty":
    print(json.dumps({"ok": True, "width": 640, "height": 480, "elapsed_ms": 12.0, "detections": []}))
    sys.exit(0)
dets = [
    {"label": "cup", "class_id": 41, "conf": 0.873, "box": [12.3, 34.5, 18.2, 22.1]},
    {"label": "laptop", "class_id": 63, "conf": 0.91, "box": [45.0, 20.0, 40.0, 35.0]},
    {"label": "cell phone", "class_id": 67, "conf": 0.66, "box": [70.0, 60.0, 8.0, 12.0]},
    {"label": "tv", "class_id": 62, "conf": 0.55, "box": [-5.0, 10.0, 120.0, 30.0]},
]
if mode == "cup_only":
    dets = dets[:1]
print(json.dumps({"ok": True, "width": 640, "height": 480, "elapsed_ms": 25.4, "detections": dets}))
'''
with open(FAKE, "w") as f:
    f.write(FAKE_SRC)
os.chmod(FAKE, os.stat(FAKE).st_mode | stat.S_IEXEC)
ENGINE = os.path.join(DET, "yolov5n.engine")
with open(ENGINE, "wb") as f:
    f.write(b"fake-engine")
os.environ["FAKE_LOG"] = LOG
os.environ["FAKE_MODE"] = MODE


def set_mode(m):
    with open(MODE, "w") as f:
        f.write(m)


def calls():
    if not os.path.exists(LOG):
        return []
    return [ln for ln in open(LOG).read().splitlines() if ln.strip()]


def enable():
    os.environ["AGENT_TRT_BIN"] = FAKE
    os.environ["AGENT_TRT_ENGINE"] = ENGINE


def disable():
    os.environ["AGENT_TRT_BIN"] = os.path.join(TMP, "missing-bin")
    os.environ["AGENT_TRT_ENGINE"] = os.path.join(TMP, "missing.engine")


# ---------------- status / discovery
disable()
st = trt_detector.status()
check("status unavailable when binary/engine missing", st["available"] is False and st["model"] == "yolov5n", st)
enable()
st = trt_detector.status()
check("status available with fake binary + engine", st["available"] is True and st["binary"] == FAKE and st["engine"] == ENGINE, st)
os.environ.pop("AGENT_TRT_ENGINE")
check("engine discovered in AGENT_DETECTOR_DIR", trt_detector.find_engine() == ENGINE, trt_detector.find_engine())
os.environ["AGENT_TRT_ENGINE"] = ENGINE

# ---------------- wrapper
set_mode("ok")
before = len(calls())
res = trt_detector.detect_jpeg(JPG)
check("valid JSON parsed", res.get("ok") is True and len(res["detections"]) == 4, res)
check("detections sorted by confidence", [d["label"] for d in res["detections"]][:2] == ["laptop", "cup"], res["detections"])
check("elapsed_ms from detector", res.get("elapsed_ms") == 25.4, res)
tv = [d for d in res["detections"] if d["label"] == "tv"][0]
check("boxes clamped to 0..100", tv["box"][0] == 0.0 and tv["box"][0] + tv["box"][2] <= 100.0, tv)
check("subprocess saw the temp image", calls()[-1].endswith("True"), calls()[-1])
leftovers = [n for n in os.listdir(tempfile.gettempdir()) if n.startswith("tx1_detect_")]
check("temp JPEG removed", not leftovers, leftovers)

set_mode("empty")
res = trt_detector.detect_jpeg(JPG)
check("empty detections ok", res.get("ok") is True and res["detections"] == [], res)

set_mode("badjson")
res = trt_detector.detect_jpeg(JPG)
check("malformed JSON -> ok False", res.get("ok") is False and res["detections"] == [] and "malformed" in res.get("error", ""), res)

set_mode("crash")
res = trt_detector.detect_jpeg(JPG)
check("non-zero exit -> ok False", res.get("ok") is False and res["detections"] == [], res)

set_mode("error")
res = trt_detector.detect_jpeg(JPG)
check("detector error JSON surfaced", res.get("ok") is False and res.get("error") == "engine broke", res)

set_mode("sleep")
t0 = time.time()
res = trt_detector.detect_jpeg(JPG, timeout=0.6)
check("timeout -> ok False", res.get("ok") is False and "timed out" in res.get("error", "") and time.time() - t0 < 4, res)

set_mode("ok")
disable()
before = len(calls())
res = trt_detector.detect_jpeg(JPG)
check("missing binary graceful fallback", res.get("ok") is False and res.get("available") is False and len(calls()) == before, res)
enable()
os.environ["AGENT_TRT_ENGINE"] = os.path.join(TMP, "nope.engine")
saved_engine = ENGINE + ".saved"
os.rename(ENGINE, saved_engine)
res = trt_detector.detect_jpeg(JPG)
check("missing engine graceful fallback", res.get("ok") is False and "engine" in res.get("error", ""), res)
os.rename(saved_engine, ENGINE)
os.environ["AGENT_TRT_ENGINE"] = ENGINE
res = trt_detector.detect_jpeg(b"")
check("no frame -> ok False", res.get("ok") is False, res)

# lock serialization
set_mode("ok")
active = [0]
max_active = [0]
orig_popen = trt_detector.subprocess.Popen


class TrackingPopen(orig_popen):
    def __init__(self, *a, **k):
        orig_popen.__init__(self, *a, **k)
        active[0] += 1
        max_active[0] = max(max_active[0], active[0])

    def communicate(self, *a, **k):
        time.sleep(0.15)
        try:
            return orig_popen.communicate(self, *a, **k)
        finally:
            active[0] -= 1


trt_detector.subprocess.Popen = TrackingPopen
threads = [threading.Thread(target=trt_detector.detect_jpeg, args=(JPG,)) for _ in range(4)]
for t in threads:
    t.start()
for t in threads:
    t.join()
trt_detector.subprocess.Popen = orig_popen
check("thread lock serializes detector runs", max_active[0] == 1, max_active[0])

# ---------------- matching
D = [
    {"label": "cup", "class_id": 41, "conf": 0.87, "box": [12.3, 34.5, 18.2, 22.1]},
    {"label": "laptop", "class_id": 63, "conf": 0.91, "box": [45.0, 20.0, 40.0, 35.0]},
    {"label": "cell phone", "class_id": 67, "conf": 0.66, "box": [70.0, 60.0, 8.0, 12.0]},
    {"label": "tv", "class_id": 62, "conf": 0.55, "box": [1.0, 1.0, 20.0, 20.0]},
    {"label": "dining table", "class_id": 60, "conf": 0.5, "box": [0.0, 70.0, 100.0, 30.0]},
    {"label": "person", "class_id": 0, "conf": 0.8, "box": [30.0, 10.0, 20.0, 80.0]},
]


def labels(q):
    return sorted(d["label"] for d in trt_detector.match_detections(D, q))


check("exact match cup", labels("where is the cup?") == ["cup"], labels("where is the cup?"))
check("plural cups", labels("how many cups") == ["cup"], labels("how many cups"))
check("synonym mug -> cup", labels("where is my mug?") == ["cup"], labels("where is my mug?"))
check("synonym coffee mug -> cup", labels("highlight the coffee mug") == ["cup"], labels("highlight the coffee mug"))
check("synonym phone -> cell phone", labels("find the phone") == ["cell phone"], labels("find the phone"))
check("synonym iphone -> cell phone", labels("where is my iphone") == ["cell phone"], labels("where is my iphone"))
check("synonym monitor -> tv", labels("point to the monitor") == ["tv"], labels("point to the monitor"))
check("synonym screen -> tv", labels("the screen") == ["tv"], labels("the screen"))
check("synonym computer -> laptop", labels("where is the computer") == ["laptop"], labels("where is the computer"))
check("synonym desk -> dining table", labels("what is on the desk?") == ["dining table"], labels("what is on the desk?"))
check("synonym man -> person", labels("where is the man") == ["person"], labels("where is the man"))
check("multi-object query", labels("draw a box around the laptop and phone") == ["cell phone", "laptop"],
      labels("draw a box around the laptop and phone"))
check("no match -> empty", labels("where is the bracket?") == [], labels("where is the bracket?"))
check("'show me' does not match person", "person" not in labels("show me where the laptop is"), labels("show me where the laptop is"))

# ---------------- overlays
ov = trt_detector.detections_to_overlays(D[:1])
check("overlay schema", ov and ov[0]["type"] == "box" and ov[0]["color"] == "#22d3ee", ov)
check("0..100 -> 0..1000", ov[0]["x"] == 123.0 and ov[0]["y"] == 345.0 and ov[0]["w"] == 182.0 and ov[0]["h"] == 221.0, ov)
check("confidence label", ov[0]["label"] == "cup 87%", ov)
ov2 = trt_detector.detections_to_overlays([D[3]])
check("overlay clamps", ov2[0]["x"] == 10.0 and ov2[0]["x"] + ov2[0]["w"] <= 1000.0, ov2)
ctx = trt_detector.format_detections_context(D[:2])
check("context summary", ctx.startswith("Detected objects (on-demand TensorRT):") and "cup 87%" in ctx and "laptop 91%" in ctx, ctx)
check("context none", "none" in trt_detector.format_detections_context([]))

# ---------------- intent
for s in ("draw a video overlay", "draw an overlay", "put a box on the cup", "highlight the laptop",
          "point to the dog", "where is my mug?", "show me where the phone is", "find the bottle",
          "detect objects", "what objects do you see"):
    check("overlay intent: %s" % s, trt_detector.wants_overlay(s))
for s in ("how many cups are there?", "what's on the table?", "where is my mug?"):
    check("spatial intent: %s" % s, trt_detector.wants_spatial(s))
for s in ("hello", "tell me a joke", "clear overlay", "clear the overlay", "what did you learn about coffee mugs"):
    check("no detector intent: %s" % s, not trt_detector.wants_detector(s))
check("keyword route draw a video overlay", agent_router.keyword_route("draw a video overlay")["index"] == "vision_overlay")
check("keyword route show me where", agent_router.keyword_route("show me where the mug is")["index"] == "vision_overlay")

# ---------------- chat routing
seen = []
orig_handle = agent_router.handle_chat


def fake_handle(text, **kw):
    seen.append({"text": text, "detections": kw.get("detections")})
    return {"reply": "Here you go.", "raw_reply": "Here you go.", "overlays": [
        {"type": "box", "x": 1, "y": 1, "w": 5, "h": 5, "label": "vlm", "color": "#38bdf8"}],
        "source": "local", "index": "vision_overlay"}


agent_router.handle_chat = fake_handle


def chat(msg):
    del seen[:]
    n = len(calls())
    res = local_agent.handle_local_chat(msg, image_jpeg=JPG,
                                        zoom_locate=lambda j: "draw_box(10, 10, 20, 20)",
                                        zoom_describe=lambda j: "A cup.")
    return res, len(calls()) - n


try:
    enable()
    set_mode("ok")
    res, n = chat("draw a video overlay")
    check("generic overlay runs TRT", n == 1, n)
    check("generic overlay draws all TRT boxes", res.get("trt_overlay") and len(res["overlays"]) == 4
          and all(o["color"] == "#22d3ee" for o in res["overlays"]), res.get("overlays"))

    res, n = chat("where is my mug?")
    check("where is my mug runs TRT", n == 1, n)
    check("mug overlay is the cup box", len(res["overlays"]) == 1 and res["overlays"][0]["label"] == "cup 87%"
          and res["overlays"][0]["x"] == 123.0, res.get("overlays"))
    det = seen[0]["detections"] if seen else {}
    check("SmolVLM gets TRT context", isinstance(det, dict) and "cup 87%" in (det.get("trt_context") or ""), det)

    res, n = chat("highlight the laptop")
    check("highlight laptop -> laptop box", n == 1 and len(res["overlays"]) == 1
          and res["overlays"][0]["label"].startswith("laptop"), res.get("overlays"))

    res, n = chat("draw a box around the laptop and phone")
    check("multi-object overlay", sorted(o["label"].split()[0] for o in res["overlays"]) == ["cell", "laptop"], res.get("overlays"))

    res, n = chat("what objects do you see")
    check("what objects do you see -> all boxes", res.get("trt_overlay") and len(res["overlays"]) == 4, res.get("overlays"))

    res, n = chat("highlight the bracket")
    check("unknown object falls back to SmolVLM overlay", n == 1 and not res.get("trt_overlay")
          and res["overlays"][0]["label"] == "vlm", res.get("overlays"))
    det = seen[0]["detections"] if seen else {}
    check("unknown object still gets TRT context", isinstance(det, dict) and det.get("trt_context"), det)

    res, n = chat("where is the bracket?")
    check("unmatched locate falls back to SmolVLM", not res.get("trt_overlay") and res["overlays"][0]["label"] == "vlm", res)

    res, n = chat("how many cups are there?")
    det = seen[0]["detections"] if seen else {}
    check("count question runs TRT and grounds SmolVLM", n == 1 and isinstance(det, dict) and det.get("trt_context"), (n, det))
    check("count question does not force TRT overlays", not res.get("trt_overlay"), res.get("overlays"))

    res, n = chat("hello")
    check("plain chat does not spin up TRT", n == 0 and "trt_detector" not in res, (n, res.get("trt_detector")))

    res, n = chat("clear overlay")
    check("clear overlay does not spin up TRT", n == 0, n)

    set_mode("empty")
    res, n = chat("where is my mug?")
    check("zero detections -> SmolVLM overlay kept", n == 1 and not res.get("trt_overlay")
          and res["overlays"][0]["label"] == "vlm", res.get("overlays"))

    set_mode("crash")
    res, n = chat("where is my mug?")
    check("detector crash -> graceful SmolVLM fallback", not res.get("trt_overlay") and res["overlays"][0]["label"] == "vlm"
          and res.get("trt_detector", {}).get("ok") is False, res)

    disable()
    set_mode("ok")
    res, n = chat("where is my mug?")
    check("TRT not built -> SmolVLM only, no subprocess", n == 0 and res["overlays"][0]["label"] == "vlm"
          and "trt_detector" not in res, (n, res))
finally:
    agent_router.handle_chat = orig_handle

# ---------------- chat zoom-in
enable()
set_mode("ok")
box = local_agent.trt_zoom_box("zoom in on the mug", JPG)
check("chat zoom uses matched TRT box", box and abs(box["x"] - 12.3) < 0.01 and box.get("label") == "cup", box)
box = local_agent.trt_zoom_box("what is that?", JPG)
check("what is that picks a TRT detection", box is not None and box.get("label") in ("laptop", "cup", "person"), box)
real_detect, garage = trt_detector.detect_jpeg, [{"label": "chair", "conf": 0.95, "box": [72.0, 8.0, 26.0, 90.0]}]
trt_detector.detect_jpeg = lambda j, **k: {"ok": True, "detections": garage}
try:
    check("asked about somebody, but nobody found: not the chair", local_agent.trt_zoom_box("who am I?", JPG) is None)
    garage.append({"label": "person", "conf": 0.6, "box": [51.0, 34.0, 12.0, 50.0]})
    for s in ("who am I?", "Who is that?", "can you see me", "look at me", "what am I holding?", "I\u2019m Dave"):
        box = local_agent.trt_zoom_box(s, JPG)
        check("%r looks at the person" % s, box is not None and box.get("label") == "person", box)
    box = local_agent.trt_zoom_box("tell me what that is", JPG)
    check("asked about a thing: the surest one", box is not None and box.get("label") == "chair", box)
finally:
    trt_detector.detect_jpeg = real_detect
box = local_agent.trt_zoom_box("zoom in on the bracket", JPG)
check("zoom on unknown named object -> fallback", box is None, box)

# Somebody holds up a bottle to be read, with the phone in the other hand, a TV on the bench and a chair behind
stage = [{"label": "person", "conf": 0.9, "box": [30.0, 0.0, 42.0, 100.0]}, {"label": "cell phone", "conf": 0.95, "box": [43.0, 25.0, 6.0, 9.0]},
         {"label": "bottle", "conf": 0.5, "box": [61.0, 41.0, 11.0, 28.0]}, {"label": "tv", "conf": 0.9, "box": [1.0, 25.0, 13.0, 18.0]}, {"label": "chair", "conf": 0.97, "box": [80.0, 60.0, 15.0, 30.0]}]
SHARP, crops, first = JPG, [], {"reply": "A man.", "raw_reply": "A man.", "overlays": [], "source": "local", "use_vision": True}
real_detect, trt_detector.detect_jpeg = trt_detector.detect_jpeg, lambda j, **k: {"ok": True, "detections": list(stage)}


def read(q="what does this label say", says="Peak motor oil."):
    del crops[:]
    return local_agent.maybe_zoom_inspect(q, dict(first), JPG, locate=lambda j: "draw_box(1, 1, 5, 5)", describe_zoom=lambda j: crops.append(j) or says, sharp_jpeg=SHARP)


try:
    res = read()
    check("he zooms in on the bottle in the hand", len(crops) == 1 and 55 < res["zoom_box"][0] < 61 and res["reply"] == "Peak motor oil.", res)
    check("named: that one", read("read the phone screen")["zoom_box"][0] < 44, res)
    check("too blurry: he says what helps", read(says="It is too blurry.")["reply"] == local_agent.HOLD_CLOSER)
    stage[2]["box"] = [20.0, 5.0, 45.0, 90.0]
    res = read()
    check("held close: the whole picture is good enough", not crops and res["reply"] == "A man." and not res["overlays"], res)
    del stage[1:]
    check("only the person found: he looks at the person", 25 < read()["zoom_box"][0] < 30.1, res)
    del stage[:]
    first["reply"] = first["raw_reply"] = "It is hard to see."
    res = read()
    check("nothing found: no guess", not crops and res["reply"] == local_agent.HOLD_CLOSER and not res["overlays"], res)
finally:
    trt_detector.detect_jpeg = real_detect

loc_calls = []


def loc_hook(j):
    loc_calls.append(1)
    return "draw_box(600, 100, 200, 300)"


agent_router.handle_chat = fake_handle
try:
    res = local_agent.handle_local_chat("zoom in on the mug", image_jpeg=JPG, zoom_locate=loc_hook,
                                        zoom_describe=lambda j: "A red cup.")
    check("zoom inspect uses TRT box, skips VLM locate", res.get("zoom_retry") and not loc_calls
          and res.get("zoom_box") and res["zoom_box"][0] <= 12.3 and res["zoom_box"][0] + res["zoom_box"][2] >= 30.5
          and res["zoom_box"][2] < 50.0, (res.get("zoom_box"), loc_calls))
    del loc_calls[:]
    disable()
    res = local_agent.handle_local_chat("zoom in on the mug", image_jpeg=JPG, zoom_locate=loc_hook,
                                        zoom_describe=lambda j: "A red cup.")
    check("zoom inspect falls back to existing SmolVLM path when TRT missing", res.get("zoom_retry")
          and res.get("zoom_box") and abs(res["zoom_box"][0] - 5.9) < 0.2, (res.get("zoom_box"), loc_calls))
    enable()
    set_mode("empty")
    del loc_calls[:]
    res = local_agent.handle_local_chat("zoom in on the mug", image_jpeg=JPG, zoom_locate=loc_hook,
                                        zoom_describe=lambda j: "A red cup.")
    check("zoom inspect falls back to existing SmolVLM path when TRT finds nothing", res.get("zoom_retry")
          and res.get("zoom_box") and abs(res["zoom_box"][0] - 5.9) < 0.2, (loc_calls, res.get("zoom_box")))
finally:
    agent_router.handle_chat = orig_handle

# ---------------- REST
set_mode("ok")
enable()
agent_server.VISION = None


class FakeVision(object):
    frame = JPG

    def get_latest_raw_jpeg(self, max_width=512, quality=80):
        return self.frame

    def get_latest_detections(self):
        return {"detections": [], "status": "ok", "detector_ok": False, "yolo_enabled": False,
                "camera_ok": True, "camera_fps": 15, "detect_fps": 0}


agent_server.VISION = FakeVision()
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
port = server.server_address[1]
th = threading.Thread(target=server.serve_forever)
th.daemon = True
th.start()


def jreq(method, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method)
    if data is not None:
        r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


try:
    st, s = jreq("GET", "/api/status")
    check("/api/status includes trt_detector available", st == 200 and s.get("trt_detector", {}).get("available") is True, s.get("trt_detector"))
    st, res = jreq("POST", "/api/detect", {})
    check("POST /api/detect returns detections + overlays", st == 200 and res.get("ok") and len(res.get("detections") or []) == 4
          and len(res.get("overlays") or []) == 4 and res.get("elapsed_ms") == 25.4, res)
    st, s = jreq("GET", "/api/status")
    check("POST /api/detect draws overlays on live video", len(s.get("overlays") or []) == 4, s.get("overlays"))
    agent_server.set_overlays([])

    set_mode("empty")
    st, res = jreq("POST", "/api/detect", {})
    check("POST /api/detect with no objects", res.get("ok") and res.get("detections") == [], res)

    FakeVision.frame = None
    st, res = jreq("POST", "/api/detect", {})
    check("POST /api/detect without camera frame", res.get("ok") is False and "camera" in res.get("error", "").lower(), res)
    FakeVision.frame = JPG

    disable()
    st, s = jreq("GET", "/api/status")
    check("/api/status trt_detector not built", s.get("trt_detector", {}).get("available") is False, s.get("trt_detector"))
    st, res = jreq("POST", "/api/detect", {})
    check("POST /api/detect explains setup when not built", st == 200 and res.get("ok") is False
          and "setup_detector.sh" in res.get("error", ""), res)

    page = urllib.request.urlopen("http://127.0.0.1:%d/" % port, timeout=20).read().decode("utf-8")
    check("UI has Detect button", 'id="detectBtn"' in page and "runDetect()" in page)
    check("UI has TRT pill", 'id="trtPill"' in page)
    i_clear = page.find('id="clearOvBtn"')
    i_pill = page.find('id="trtPill"')
    i_btn = page.find('id="detectBtn"')
    check("TRT pill and Detect sit beside Clear overlay", 0 < i_clear < i_pill < i_btn and i_btn - i_clear < 600, (i_clear, i_pill, i_btn))
finally:
    server.shutdown()


# ---- looking while he moves ("turn right until you see ..."): a slow start, and everybody who wants to pause it
import stat
import motion_priority as _mp
FAKE = tempfile.mkdtemp()
with open(os.path.join(FAKE, "tx1-detect"), "w") as f:
    f.write("""#!%s
import json, os, sys, time
if "--help" in sys.argv: print("as the real one, says nothing about staying running"); sys.exit()
open(%r, "a").write("x")
time.sleep(float(os.environ["FAKE_START"]))
if "--daemon" not in sys.argv: sys.exit(3)
print(json.dumps({"ready": True})); sys.stdout.flush()
for line in iter(sys.stdin.readline, ""):
    if line.startswith("QUIT"): break
    time.sleep(float(os.environ.get("FAKE_FIRST", 0))); os.environ["FAKE_FIRST"] = "0"
    if os.environ.get("FAKE_HANGS"): sys.stderr.write("out of GPU memory\\n"); sys.stderr.flush(); time.sleep(60)
    print(json.dumps({"ok": True, "detections": [{"label": "motorcycle", "conf": 0.9, "box": [40, 40, 20, 20]}]})); sys.stdout.flush()
""" % (sys.executable, os.path.join(FAKE, "starts")))
os.chmod(os.path.join(FAKE, "tx1-detect"), 0o755)
open(os.path.join(FAKE, "e.engine"), "w").close()
T = trt_detector
T.stop_daemon()
T.reset_daemon_support()
keep = T.find_binary, T.find_engine, T.mem_available_mb
T.find_binary, T.find_engine, T.mem_available_mb = lambda: os.path.join(FAKE, "tx1-detect"), lambda: os.path.join(FAKE, "e.engine"), lambda *a: 900.0
os.environ["FAKE_START"] = "7"
T.pause_daemon()
_mp._HELD.set()
end = threading.Event()


def _others():
    while not end.is_set():             # motion priority and perception, again and again
        T.pause_daemon()
        T.apply_trt_policy(True)
        time.sleep(0.05)


o = threading.Thread(target=_others)
o.daemon = True
got = []
w = threading.Thread(target=lambda: got.append(T.look_moving(b"jpeg")))
w.start()
time.sleep(0.5)
o.start()
w.join(30)
check("a start of 7 seconds is waited for", got and got[0][0] and got[0][0][0]["label"] == "motorcycle", got)
T.mem_available_mb = lambda *a: 100.0
check("nobody pauses it meanwhile, and its own memory doesn't count against it", T.look_moving(b"jpeg")[0] and len(open(os.path.join(FAKE, "starts")).read()) == 1)
T.need(0)
time.sleep(0.3)
check("afterwards it can be paused again", T.daemon_paused() and not T.running())
end.set()
o.join()
check("too little memory: he says so", T.look_moving(b"jpeg") == (None, "it needs 450 MB of free memory to start, and only 100 are free"), T.look_moving(b"jpeg"))
T.mem_available_mb = lambda *a: 900.0
T.START_S = 0.5
check("a start that takes too long: he says so", "didn't start" in T.look_moving(b"jpeg")[1])
T.need(0)
T.stop_daemon()
os.environ.update(FAKE_START="0", FAKE_FIRST="2")
T.START_S, T.FIRST_S = 40.0, 8.0
T.reset_daemon_support()
got = T.look_moving(b"jpeg", 1.0)
check("a slow first answer: he waits, and it stays running", got[0] and T.running() and not T.too_old(), got)
os.environ["FAKE_HANGS"] = "1"
T.stop_daemon()
T.FIRST_S, before = 1.0, len(open(os.path.join(FAKE, "starts")).read())
os.environ["FAKE_FIRST"] = "0"
got = T.look_moving(b"jpeg", 1.0)
check("no answer at all: he says what the detector said, and doesn't start a second one for it", got[0] is None and "within 1 seconds" in got[1] and "out of GPU memory" in got[1]
      and len(open(os.path.join(FAKE, "starts")).read()) == before + 1, got)
os.environ.pop("FAKE_HANGS")
T.FIRST_S = 8.0
T.look_moving(b"jpeg")
T.need(0)
T.IDLE_S = 0.4
T.stop_daemon()
T.look_moving(b"jpeg")
T.need(0)
time.sleep(1.5)
check("nobody asks any more: it ends and frees its memory, and isn't paused", not T.running() and not T.daemon_paused())
check("and starts again when it is asked", T.look_moving(b"jpeg")[0] and T.running())
T.stop_daemon()
T.IDLE_S = 90.0
src = open(os.path.join(os.path.dirname(os.path.abspath(T.__file__)), "detector", "tx1_detect.cpp")).read()
check("the real one has the word in it that he looks for", '"--daemon"' in src)

# An old build: he builds it again by himself
old, new = os.path.join(FAKE, "old"), os.path.join(FAKE, "tx1-detect")
with open(old, "w") as f:
    f.write("#!/bin/sh\nexit 1\n")
os.chmod(old, 0o755)
now_, T.SETUP = [old], os.path.join(FAKE, "setup.sh")
T.find_binary = lambda: now_[0]
T.reset_daemon_support()
with open(T.SETUP, "w") as f:
    f.write("sleep 1; echo No compiler found\n")
check("an old build is noticed", T.too_old())
check("he builds it again, once", "building it again" in T.rebuild() and "5 minutes" in T.rebuild(), T.rebuild())
T._BUILD[0].wait()
check("it fails: he says why", "No compiler found" in T.rebuild(), T.rebuild())
now_[0] = new
check("it works: he goes on", T.rebuild() == "" and not T.too_old())
T.need(0)
_mp._HELD.clear()
T.stop_daemon()
T.find_binary, T.find_engine, T.mem_available_mb = keep

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
