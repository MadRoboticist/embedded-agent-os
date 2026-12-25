#!/usr/bin/env python3
"""Tests for zoom-in crop + local SmolVLM retry (idle camera and chat).

Python 3.6 compatible. Runs with OpenCV or Pillow (whichever is installed).
"""
import ast
import io
import json
import os
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="tx1_zoom_test_")
CFG = tempfile.mkdtemp(prefix="tx1_zoom_cfg_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ.pop("AGENT_IDLE_LEARN", None)

import weight_index
import lora_trainer
import web_trainer
import agent_router
import local_agent
import agent_server
import zoom_crop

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


# ---------------- Python 3.6 compatibility
for fn in ("zoom_crop.py", "agent_server.py", "local_agent.py", "web_trainer.py",
           "agent_router.py", "test_zoom_retry.py"):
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


# ---------------- image helpers
def make_jpeg(w=640, h=480, backend=None):
    backend = backend or zoom_crop.backend()
    if backend == "cv2":
        import numpy as np
        import cv2
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[:, :] = (40, 40, 40)
        img[int(h * 0.2):int(h * 0.6), int(w * 0.1):int(w * 0.4)] = (0, 0, 220)
        ok, buf = cv2.imencode(".jpg", img)
        return buf.tobytes()
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), (40, 40, 40))
    ImageDraw.Draw(im).rectangle([int(w * 0.1), int(h * 0.2), int(w * 0.4), int(h * 0.6)], fill=(220, 0, 0))
    out = io.BytesIO()
    im.save(out, format="JPEG")
    return out.getvalue()


def size_of(jpg):
    return zoom_crop.image_size(jpg)


print("image backend:", zoom_crop.backend())
JPG = make_jpeg()

# ---------------- crop_jpeg_region
c, box = zoom_crop.crop_jpeg_region(JPG, 10, 20, 30, 40)
check("crop returns jpeg + box", c and c[:2] == b"\xff\xd8" and isinstance(box, dict), (box,))
check("crop box includes context padding", box["x"] < 10 and box["y"] < 20 and box["x"] + box["w"] > 40
      and box["y"] + box["h"] > 60, box)
cw, ch = size_of(c)
check("small crop upscaled so short side >= 320", min(cw, ch) >= 320, (cw, ch))

c, box = zoom_crop.crop_jpeg_region(JPG, -20, -30, 10, 10)
check("negative origin clamped to frame", box["x"] == 0.0 and box["y"] == 0.0, box)

c, box = zoom_crop.crop_jpeg_region(JPG, 95, 95, 40, 40)
check("overflow box clamped inside frame", box["x"] + box["w"] <= 100.01 and box["y"] + box["h"] <= 100.01
      and box["x"] >= 0 and box["y"] >= 0, box)

c, box = zoom_crop.crop_jpeg_region(JPG, 50, 50, 1, 1)
cw, ch = size_of(c)
px_w = box["w"] / 100.0 * 640
px_h = box["h"] / 100.0 * 480
check("tiny box grown to at least min_px (96)", px_w >= 95 and px_h >= 95, (box, px_w, px_h))
check("tiny box upscaled", min(cw, ch) >= 320, (cw, ch))
check("tiny box stays centered near request", abs((box["x"] + box["w"] / 2.0) - 50.5) < 3, box)

c, box = zoom_crop.crop_jpeg_region(JPG, 0, 0, 100, 100)
check("full-frame crop stays full frame", box == {"x": 0.0, "y": 0.0, "w": 100.0, "h": 100.0}, box)

c0, b0 = zoom_crop.crop_jpeg_region(JPG, 20, 20, 40, 40, pad_pct=0)
c1, b1 = zoom_crop.crop_jpeg_region(JPG, 20, 20, 40, 40, pad_pct=20)
check("larger pad_pct gives larger crop", b1["w"] > b0["w"] and b1["h"] > b0["h"], (b0, b1))

c, box = zoom_crop.crop_jpeg_region(JPG, 10, 10, 80, 80, upscale_min=320)
check("large crop not upscaled beyond source", size_of(c)[0] <= 640, size_of(c))

check("invalid bytes -> (None, None)", zoom_crop.crop_jpeg_region(b"jpeg", 10, 20, 30, 40) == (None, None))
check("empty bytes -> (None, None)", zoom_crop.crop_jpeg_region(b"", 10, 20, 30, 40) == (None, None))
check("None image -> (None, None)", zoom_crop.crop_jpeg_region(None, 10, 20, 30, 40) == (None, None))
check("bad coords -> (None, None)", zoom_crop.crop_jpeg_region(JPG, "a", 2, 3, 4) == (None, None))
check("None coords -> (None, None)", zoom_crop.crop_jpeg_region(JPG, None, 2, 3, 4) == (None, None))

small = make_jpeg(64, 48)
c, box = zoom_crop.crop_jpeg_region(small, 40, 40, 5, 5)
check("image smaller than min_px still crops", c is not None and box["w"] == 100.0, box)

# both backends, if both installed
saved = (zoom_crop.cv2, zoom_crop.np)
if zoom_crop.Image is not None:
    zoom_crop.cv2 = None
    zoom_crop.np = None
    try:
        c, box = zoom_crop.crop_jpeg_region(make_jpeg(backend="pil"), 10, 20, 30, 40)
        check("PIL fallback path crops and upscales", c is not None and min(size_of(c)) >= 320, box)
        check("PIL fallback invalid bytes", zoom_crop.crop_jpeg_region(b"nope", 1, 1, 1, 1) == (None, None))
    finally:
        zoom_crop.cv2, zoom_crop.np = saved
else:
    check("PIL available for fallback", False, "Pillow missing")
try:
    import cv2  # noqa
    import numpy  # noqa
    have_cv2 = True
except ImportError:
    have_cv2 = False
if have_cv2:
    c, box = zoom_crop.crop_jpeg_region(make_jpeg(backend="cv2"), 10, 20, 30, 40)
    check("OpenCV path crops and upscales", c is not None and min(size_of(c)) >= 320, box)
else:
    print("SKIP OpenCV path (cv2 not installed on this host; PIL fallback covered)")

# ---------------- box parser
def pct(b):
    return (b["x"], b["y"], b["w"], b["h"])

b = zoom_crop.parse_box_coords("draw_box(10, 20, 30, 40)")
check("parse draw_box percent", pct(b) == (10.0, 20.0, 30.0, 40.0) and not b["fallback"], b)
b = zoom_crop.parse_box_coords('draw_box(100, 200, 300, 400, "mug")')
check("parse draw_box 0..1000 overlay scale -> percent", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords('{"x": 10, "y": 20, "w": 30, "h": 40}')
check("parse JSON object", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords('{"bbox": 1, "x": 100, "y": 200, "width": 300, "height": 400}')
check("parse JSON width/height 0..1000", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords("[100, 200, 300, 400]")
check("parse JSON array", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords("The box is 10, 20, 30, 40.")
check("parse plain numbers", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords("x=10, y=20, w=30, h=40")
check("parse key=value numbers", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords("zoom_inspect(0.1, 0.2, 0.3, 0.4)")
check("parse fractional coords", pct(b) == (10.0, 20.0, 30.0, 40.0), b)
b = zoom_crop.parse_box_coords("draw_box(-50, -10, 300, 200)")
check("negative origin clamped", b["x"] == 0.0 and b["y"] == 0.0, b)
b = zoom_crop.parse_box_coords("draw_box(80, 80, 60, 60)")
check("overflow extent clamped", b["x"] + b["w"] <= 100.0 and b["y"] + b["h"] <= 100.0, b)
b = zoom_crop.parse_box_coords("draw_box(900, 900, 500, 500)")
check("0..1000 overflow clamped", b["x"] == 90.0 and b["x"] + b["w"] == 100.0, b)
for bad in ("", "I cannot see anything", None, "draw_box(10, 20)", "object at the left"):
    b = zoom_crop.parse_box_coords(bad)
    check("fallback center crop for %r" % (bad,), pct(b) == (25.0, 25.0, 50.0, 50.0) and b["fallback"], b)
check("fallback disabled returns None", zoom_crop.parse_box_coords("nope", fallback=False) is None)

ov = zoom_crop.box_pct_to_overlay({"x": 10, "y": 20, "w": 30, "h": 40})
check("overlay box uses 0..1000 dashed convention",
      (ov["x"], ov["y"], ov["w"], ov["h"]) == (100.0, 200.0, 300.0, 400.0) and ov["dashed"] is True, ov)
norm = agent_router._normalize_overlay_item(ov)
check("overlay normalization keeps dashed flag", norm is not None and norm.get("dashed") is True, norm)
check("normal boxes have no dashed flag", "dashed" not in agent_router._normalize_overlay_item(
    {"type": "box", "x": 1, "y": 1, "w": 5, "h": 5}))

# ---------------- cloud guards
cloud_calls = []
saved_cloud = {}


def fake_cloud(*a, **k):
    cloud_calls.append(a)
    raise AssertionError("cloud API called")


for name in ("call_external_provider", "ask_grok", "ask_claude", "call_provider", "ask_external"):
    if hasattr(agent_router, name):
        saved_cloud[name] = getattr(agent_router, name)
        setattr(agent_router, name, fake_cloud)

local_calls = []
orig_post = agent_router._post_json
LOCAL_ANSWERS = []


def fake_local_post(url, payload, headers=None, timeout=120):
    local_calls.append((url, payload))
    ans = LOCAL_ANSWERS.pop(0) if LOCAL_ANSWERS else ""
    return {"choices": [{"message": {"content": ans}}]}


agent_router._post_json = fake_local_post
LOCAL_ANSWERS[:] = ["draw_box(20, 20, 30, 30)"]
loc = web_trainer.locate_camera_object(JPG)
LOCAL_ANSWERS[:] = ["coffee mug"]
zm = web_trainer.describe_zoomed_crop(JPG)
agent_router._post_json = orig_post
check("locate + zoom prompts answered", loc == "draw_box(20, 20, 30, 30)" and zm == "coffee mug", (loc, zm))
check("zoom helpers call only local llama-server",
      len(local_calls) == 2 and all("/v1/chat/completions" in u for u, p in local_calls), local_calls)
check("zoom helpers send the image to local model",
      all(any(isinstance(p, dict) and p.get("type") == "image_url" for p in pl["messages"][-1]["content"])
          for u, pl in local_calls))
check("zoom prompt asks for exact object",
      web_trainer.ZOOM_NAME_PROMPT == "This is a zoomed-in close-up of one object. Name the exact object in 1 to 4 words.")

# ---------------- idle camera stage 1 -> stage 2
weight_index.ensure_index()
agent_router.set_idle_auto_learn(True)
started = []
orig_start = web_trainer.start_web_learn_job


def fake_start(topic, query=None, include_images=True, image_count=6, hparams=None, source="directed"):
    jid = "zoomjob%d" % (len(started) + 1)
    started.append({"topic": topic, "source": source, "job_id": jid})
    with lora_trainer.TRAIN_LOCK:
        lora_trainer._JOBS[jid] = {"job_id": jid, "kind": "web_learn", "source": source, "index": topic}
    return {"ok": True, "job_id": jid, "index": topic}


web_trainer.start_web_learn_job = fake_start


def reset_idle():
    agent_server.LAST_ACTIVITY_TS[0] = time.time() - 10000
    agent_server.IDLE_STATE["last_job_ts"] = 0.0
    agent_server.IDLE_STATE["last_zoom_retry"] = False


def run_idle(wide, locate_ans="draw_box(100, 200, 300, 400)", zoom_ans="coffee mug", jpg=None):
    calls = {"wide": 0, "locate": 0, "zoom": 0, "zoom_sizes": []}

    def d(j):
        calls["wide"] += 1
        return wide

    def loc(j):
        calls["locate"] += 1
        return locate_ans

    def dz(j):
        calls["zoom"] += 1
        calls["zoom_sizes"].append(size_of(j))
        calls["zoom_bytes"] = j
        return zoom_ans

    reset_idle()
    reason = agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: (jpg or JPG),
                                          describe=d, locate=loc, describe_zoom=dz)
    return reason, calls


try:
    # clear fresh stage 1 -> no stage 2
    n0 = len(started)
    reason, calls = run_idle("desk lamp, keyboard")
    check("clear stage 1 starts without zoom", reason == "started" and started[-1]["topic"] == "desk lamp", (reason, started[-1:]))
    check("clear stage 1 skips stage 2 local calls", calls["locate"] == 0 and calls["zoom"] == 0, calls)
    j = lora_trainer._JOBS.get(started[-1]["job_id"], {})
    check("non-zoom idle job has no zoom_retry flag", not j.get("zoom_retry"), j)

    # vague / filler stage 1 answers -> stage 2
    for i, wide in enumerate(("", "object", "thing", "item", "unknown", "unclear", "something", "room", "wall",
                              "table", "surface", "background", "image", "blurry", "wall, background")):
        want = "zoomtopic number%s" % "abcdefghijklmno"[i]
        reason, calls = run_idle(wide, zoom_ans=want)
        ok = (reason == "started_zoomed" and started[-1]["topic"] == want
              and started[-1]["source"] == "idle_camera" and calls["zoom"] == 1)
        check("vague stage 1 %r -> zoom retry learns %s" % (wide, want), ok,
              (reason, calls["locate"], calls["zoom"], started[-1:]))

    j = lora_trainer._JOBS.get(started[-1]["job_id"], {})
    check("zoom job metadata zoom_retry=True", j.get("zoom_retry") is True, j)
    cb = j.get("crop_box")
    check("zoom job metadata crop_box=(x, y, w, h)", isinstance(cb, list) and len(cb) == 4, cb)
    check("crop_box reflects located box (0..1000 -> pct) with padding",
          cb and cb[0] < 10 and cb[1] < 20 and cb[0] + cb[2] > 40, cb)
    check("idle note shows zoomed topic", agent_server.IDLE_STATE["last_note"] == "Idle camera (zoomed): zoomtopic numbero",
          agent_server.IDLE_STATE["last_note"])
    st = agent_server.idle_status_fields()
    check("status exposes idle_last_zoom", st.get("idle_last_zoom") is True, st)
    check("zoomed crop sent to stage 2 is upscaled", calls["zoom_sizes"] and min(calls["zoom_sizes"][0]) >= 320,
          calls["zoom_sizes"])
    check("stage 2 image differs from wide frame", calls.get("zoom_bytes") != JPG)

    # already learned in last 24h -> stage 2
    web_trainer.record_idle_learned("standing fan")
    reason, calls = run_idle("standing fan", zoom_ans="soldering iron")
    check("already-learned stage 1 -> zoom retry finds new topic",
          reason == "started_zoomed" and started[-1]["topic"] == "soldering iron" and calls["zoom"] == 1,
          (reason, started[-1:], calls))

    # stage 2 answer also already learned -> skip
    web_trainer.record_idle_learned("tape measure")
    n0 = len(started)
    reason, calls = run_idle("unknown", zoom_ans="tape measure")
    check("zoom answer learned in last 24h is not re-learned", reason == "no_topics" and len(started) == n0,
          (reason, len(started) - n0))

    # stage 2 vague -> skip
    n0 = len(started)
    reason, calls = run_idle("thing", zoom_ans="object")
    check("vague zoom answer skipped", reason == "no_topics" and len(started) == n0, reason)
    reason, calls = run_idle("standing fan", zoom_ans="")
    check("empty zoom answer after all-recent keeps all_recent", reason == "all_recent" and len(started) == n0, reason)

    # unparseable box -> center crop fallback still works
    reason, calls = run_idle("unclear", locate_ans="I see something", zoom_ans="garden hose")
    j = lora_trainer._JOBS.get(started[-1]["job_id"], {})
    cb = j.get("crop_box") or [0, 0, 0, 0]
    check("unparseable box falls back to center crop",
          reason == "started_zoomed" and started[-1]["topic"] == "garden hose"
          and cb[0] < 25 and cb[0] + cb[2] > 75, (reason, cb))

    # locate raises -> center fallback
    def bad_loc(j):
        raise RuntimeError("boom")
    reset_idle()
    reason = agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: JPG,
                                          describe=lambda j: "unknown", locate=bad_loc,
                                          describe_zoom=lambda j: "watering can")
    check("locate failure falls back to center crop", reason == "started_zoomed" and started[-1]["topic"] == "watering can",
          reason)

    # undecodable frame -> no crash, no job
    n0 = len(started)
    reason, calls = run_idle("unknown", jpg=b"jpeg")
    check("undecodable frame skips zoom cleanly", reason == "no_topics" and len(started) == n0 and calls["zoom"] == 0,
          (reason, calls))

    # existing-style call with only describe injected never reaches real model
    n0 = len(started)
    reset_idle()
    real_loc = web_trainer.locate_camera_object
    web_trainer.locate_camera_object = fake_cloud
    try:
        reason = agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: JPG,
                                              describe=lambda j: "unknown")
    finally:
        web_trainer.locate_camera_object = real_loc
    check("describe-only injection does not call real zoom model", reason == "no_topics" and len(started) == n0, reason)
finally:
    web_trainer.start_web_learn_job = orig_start

# ---------------- interactive chat zoom
chat_calls = []
orig_handle = agent_router.handle_chat
FIRST = {}


def fake_handle(text, **kw):
    chat_calls.append(text)
    return dict(FIRST)


loc_calls = []
zoom_calls = []


def loc_hook(j):
    loc_calls.append(j)
    return "draw_box(600, 100, 200, 300)"


def zoom_hook(j):
    zoom_calls.append(size_of(j))
    return "It is a blue stapler."


def chat(msg, img=JPG):
    del loc_calls[:]
    del zoom_calls[:]
    return local_agent.handle_local_chat(msg, image_jpeg=img, zoom_locate=loc_hook, zoom_describe=zoom_hook)


agent_router.handle_chat = fake_handle
try:
    FIRST.clear()
    FIRST.update({"reply": "That is a coffee mug.", "raw_reply": "That is a coffee mug.", "overlays": [],
                  "source": "local", "index": "general"})
    res = chat("what is on the desk?")
    check("confident normal answer: no extra zoom pass", not zoom_calls and not loc_calls and not res.get("zoom_retry"),
          (res, zoom_calls))
    check("confident normal answer unchanged", res["reply"] == "That is a coffee mug." and not res.get("overlays"), res)

    res = chat("look closer")
    check("'look closer' triggers zoom pass", len(zoom_calls) == 1 and res.get("zoom_retry") is True, (res, zoom_calls))
    check("zoom answer replaces reply", res["reply"] == "It is a blue stapler.", res.get("reply"))
    ov = [o for o in res.get("overlays") or [] if o.get("dashed")]
    check("dashed highlight box overlay attached", len(ov) == 1 and ov[0]["type"] == "box" and ov[0].get("label"), res.get("overlays"))
    check("overlay marks located region (0..1000)", ov and abs(ov[0]["x"] - 600) < 60 and abs(ov[0]["y"] - 100) < 60, ov)
    check("zoom_box metadata in percent", res.get("zoom_box") and 50 < res["zoom_box"][0] < 60, res.get("zoom_box"))
    check("zoom crop upscaled for local model", zoom_calls and min(zoom_calls[0]) >= 320, zoom_calls)
    check("dashed overlay survives server normalization", all(
        (agent_router._normalize_overlay_item(o) or {}).get("dashed") for o in ov))
    check("tool_used zoom_inspect", res.get("tool_used") == "zoom_inspect", res.get("tool_used"))

    for phrase in ("zoom in on that", "Zoom in", "look closely at the object", "what is that?", "what's that?",
                   "/zoom", "can you take a closer look?"):
        res = chat(phrase)
        check("explicit request %r zooms" % phrase, len(zoom_calls) == 1 and res.get("zoom_retry") is True, res)

    for phrase in ("what is the zoom level of this camera?",):
        pass

    FIRST.clear()
    FIRST.update({"reply": "It is too small to tell what it is.", "raw_reply": "It is too small to tell what it is.",
                  "overlays": [], "source": "local"})
    res = chat("describe the object on the left")
    check("uncertain answer triggers zoom retry", len(zoom_calls) == 1 and res.get("zoom_reason") == "uncertain", res)
    check("uncertain answer replaced by zoomed answer", res["reply"] == "It is a blue stapler.", res.get("reply"))

    for ans in ("Hard to tell from here.", "I can't make out the label.", "It's unclear.", "I'm not sure what that is."):
        FIRST["reply"] = ans
        FIRST["raw_reply"] = ans
        res = chat("what do you see?")
        check("uncertainty phrase %r zooms" % ans, len(zoom_calls) == 1, res)

    FIRST.clear()
    FIRST.update({"reply": "Looking.", "raw_reply": "Looking. zoom_inspect(100, 100, 300, 300)", "overlays": [],
                  "source": "local"})
    res = chat("tell me about the scene")
    check("model zoom_inspect call triggers zoom", len(zoom_calls) == 1 and res.get("zoom_reason") == "model", res)
    check("model zoom_inspect box used (no locate call)", not loc_calls and res["zoom_box"][0] < 10, (loc_calls, res.get("zoom_box")))

    FIRST.clear()
    FIRST.update({"reply": "Here.", "raw_reply": 'Here. draw_box(700, 500, 200, 200, "thing")',
                  "overlays": [{"type": "box", "x": 700, "y": 500, "w": 200, "h": 200, "label": "thing", "color": "#38bdf8"}],
                  "source": "local"})
    res = chat("zoom in")
    check("draw_box in reply used as zoom region", not loc_calls and 65 < res["zoom_box"][0] < 70.5, res.get("zoom_box"))
    check("existing overlay kept alongside dashed zoom box",
          len(res["overlays"]) == 2 and res["overlays"][-1].get("dashed") is True, res["overlays"])

    FIRST.clear()
    FIRST.update({"reply": "Ok.", "raw_reply": "Ok.", "overlays": [], "source": "local"})
    res = chat("zoom in on 10, 20, 30, 40")
    check("user-typed coordinates used", not loc_calls and res["zoom_box"][0] < 10 and res["zoom_box"][1] < 20,
          res.get("zoom_box"))

    res = chat("look closer", img=None)
    check("no camera frame: no zoom, note set", not zoom_calls and not res.get("zoom_retry")
          and "No camera" in (res.get("zoom_note") or ""), res)
    res = chat("look closer", img=b"jpeg")
    check("undecodable frame: no crash, reply kept", res["reply"] == "Ok." and not res.get("zoom_retry"), res)

    res = local_agent.handle_local_chat("/clear", image_jpeg=JPG, zoom_locate=loc_hook, zoom_describe=zoom_hook)
    check("direct local tools unaffected", res.get("tool_used") == "clear_overlay" and not res.get("zoom_retry"), res)
finally:
    agent_router.handle_chat = orig_handle

check("zero cloud API calls across all zoom paths", not cloud_calls, cloud_calls)

for name, fn in saved_cloud.items():
    setattr(agent_router, name, fn)

# UI markers
html = agent_server.PAGE if hasattr(agent_server, "PAGE") else open(os.path.join(HERE, "agent_server.py")).read()
check("UI shows (zoomed) for idle camera jobs", "Idle camera (zoomed)" in html)
check("UI renders dashed zoom box", "stroke-dasharray" in html)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
