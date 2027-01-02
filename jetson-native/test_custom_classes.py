#!/usr/bin/env python3
"""Tests for custom visual class prototypes (Review Queue crops + web photos -> YOLO relabeling).

Python 3.6 compatible. Uses a fake tx1-detect executable and a mock web fetcher;
no GPU, no network, no cloud API calls.
"""
import ast
import io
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

TMP = tempfile.mkdtemp(prefix="tx1_custom_test_")
CFG = tempfile.mkdtemp(prefix="tx1_custom_cfg_")
STORE = os.path.join(TMP, "custom_classes.json")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["AGENT_CUSTOM_CLASSES_PATH"] = STORE
os.environ["AGENT_REVIEW_QUEUE_DIR"] = os.path.join(TMP, "review_queue")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
for k in ("AGENT_CUSTOM_CLASSES_MAX", "AGENT_CUSTOM_PROTOS_PER_CLASS", "AGENT_CUSTOM_CLASS_THRESHOLD"):
    os.environ.pop(k, None)

import weight_index
import lora_trainer
import web_trainer
import agent_router
import local_agent
import agent_server
import zoom_crop
import review_queue
import trt_detector
import custom_classes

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


for fn in ("custom_classes.py", "trt_detector.py", "agent_server.py", "local_agent.py", "test_custom_classes.py"):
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

from PIL import Image, ImageDraw


def jpg(im, q=90):
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=q)
    return out.getvalue()


def motor(shift=0, w=200, h=200):
    im = Image.new("RGB", (w, h), (185, 185, 175))
    d = ImageDraw.Draw(im)
    d.rectangle([50 + shift, 30, 150 + shift, 170], fill=(45, 45, 50))
    d.rectangle([92 + shift, 0, 108 + shift, 30], fill=(210, 210, 210))
    for y in range(40, 170, 15):
        d.line([50 + shift, y, 150 + shift, y], fill=(15, 15, 15), width=3)
    for x in (62, 138):
        d.ellipse([x + shift - 6, 160, x + shift + 6, 172], fill=(150, 150, 150))
    return jpg(im)


def bracket(w=200, h=200):
    im = Image.new("RGB", (w, h), (40, 60, 160))
    d = ImageDraw.Draw(im)
    d.polygon([(20, 180), (20, 30), (70, 30), (70, 130), (180, 130), (180, 180)], fill=(230, 120, 20))
    d.ellipse([30, 40, 55, 65], fill=(10, 10, 10))
    return jpg(im)


def stripes(w=200, h=200):
    im = Image.new("RGB", (w, h), (20, 150, 40))
    d = ImageDraw.Draw(im)
    for x in range(0, w, 40):
        d.rectangle([x, 0, x + 18, h], fill=(240, 240, 60))
    return jpg(im)


def red_circle(w=200, h=200):
    im = Image.new("RGB", (w, h), (250, 250, 250))
    ImageDraw.Draw(im).ellipse([30, 30, 170, 170], fill=(210, 20, 20))
    return jpg(im)


MOTOR = motor()
MOTOR2 = motor(shift=3)
BRACKET = bracket()
STRIPES = stripes()
CIRCLE = red_circle()

# ---------------- embeddings
e1 = custom_classes.compute_embedding(MOTOR)
check("embedding kind vis_v1", e1 and e1.get("kind") == "vis_v1", e1 and e1.get("kind"))
check("embedding ~128 floats", e1 and 120 <= len(e1["vec"]) <= 136, e1 and len(e1["vec"]))
check("embedding L2 normalized", e1 and abs(sum(v * v for v in e1["vec"]) - 1.0) < 1e-3)
check("embedding deterministic", custom_classes.compute_embedding(MOTOR) == e1)
check("invalid bytes -> None", custom_classes.compute_embedding(b"not an image") is None)
check("None -> None", custom_classes.compute_embedding(None) is None)
check("empty -> None", custom_classes.compute_embedding(b"") is None)
sim_same = custom_classes.embedding_similarity(e1, custom_classes.compute_embedding(MOTOR))
sim_near = custom_classes.embedding_similarity(e1, custom_classes.compute_embedding(MOTOR2))
others = [custom_classes.embedding_similarity(e1, custom_classes.compute_embedding(x)) for x in (BRACKET, STRIPES, CIRCLE)]
check("identical images sim ~1.0", sim_same > 0.999, sim_same)
check("similar crop high sim", sim_near > 0.85, sim_near)
check("distinct images much lower sim", max(others) < 0.7 and max(others) < sim_near - 0.15, others)
check("different kind never compared", custom_classes.embedding_similarity(e1, {"kind": "clip", "vec": e1["vec"]}) == 0.0)

# ---------------- labels
cases = [
    ("This is a NEMA 23 stepper motor, mounted on the Z axis", "nema 23 stepper motor"),
    ("It is a stepper motor.", "stepper motor"),
    ("A red coffee mug", "red coffee mug"),
    ("the bracket", "bracket"),
    ("Stepper Motor", "stepper motor"),
    ("  timing   belt pulley on the left", "timing belt pulley on"),
    ("illegible", ""),
    ("", ""),
]
for raw, want in cases:
    got = custom_classes.normalize_class_label(raw)
    check("normalize %r -> %r" % (raw, want), got == want, got)
check("normalize caps at 40 chars", len(custom_classes.normalize_class_label("supercalifragilistic expialidocious " * 3)) <= 40)
check("normalize non-string", custom_classes.normalize_class_label(None) == "")

# ---------------- store CRUD
custom_classes.clear_all()
check("no classes initially", not custom_classes.has_classes() and custom_classes.list_classes() == [])
r = custom_classes.add_prototype("Stepper Motor", MOTOR, source="review_queue")
check("add prototype creates class", r.get("ok") and r.get("created") and r.get("label") == "stepper motor", r)
check("store file written", os.path.isfile(STORE))
check("no temp files left", not [n for n in os.listdir(TMP) if ".tmp." in n])
lst = custom_classes.list_classes()
check("list_classes fields", len(lst) == 1 and lst[0]["count"] == 1 and lst[0]["camera_count"] == 1
      and lst[0]["web_count"] == 0 and lst[0]["updated_at"], lst)
data = json.load(open(STORE))
p0 = data["classes"]["stepper motor"]["prototypes"][0]
check("prototype record fields", p0["source"] == "review_queue" and p0["weight"] == 1.0 and p0["kind"] == "vis_v1"
      and "ts" in p0 and len(p0["vec"]) == len(e1["vec"]), {k: p0.get(k) for k in ("source", "weight", "kind")})
r = custom_classes.add_prototype("stepper motor", MOTOR, source="review_queue")
check("duplicate crop not added twice", r.get("ok") and r.get("duplicate") and r.get("total_prototypes") == 1, r)
r = custom_classes.add_prototype("stepper motor", motor(shift=25), source="review_queue")
check("second distinct camera crop added", r.get("added") and r.get("total_prototypes") == 2, r)

# persistence across reload (fresh module import)
import importlib
cc2 = importlib.reload(custom_classes)
check("persists across reload", cc2.class_labels() == ["stepper motor"] and cc2.list_classes()[0]["count"] == 2)

# per-class caps: 8 camera + 4 web
custom_classes.clear_all()
for i in range(10):
    custom_classes.add_prototype("bracket", motor(shift=i * 4 + 1), source="review_queue", now=1000 + i)
c = custom_classes.list_classes()[0]
check("camera prototypes capped at 8", c["camera_count"] == 8 and c["count"] == 8, c)
for i in range(6):
    custom_classes.add_prototype("bracket", bracket() if i == 0 else stripes(), source="web", now=2000 + i)
    if i == 1:
        custom_classes.add_prototype("bracket", CIRCLE, source="web", now=2002)
c = custom_classes.list_classes()[0]
check("web prototypes capped at 4 and total <= 12", c["web_count"] <= 4 and c["count"] <= 12, c)
os.environ["AGENT_CUSTOM_PROTOS_PER_CLASS"] = "3"
custom_classes.clear_all()
for i in range(5):
    custom_classes.add_prototype("pulley", motor(shift=i * 5 + 2), source="review_queue", now=3000 + i)
c = custom_classes.list_classes()[0]
check("AGENT_CUSTOM_PROTOS_PER_CLASS respected", c["count"] <= 3, c)
os.environ.pop("AGENT_CUSTOM_PROTOS_PER_CLASS")

os.environ["AGENT_CUSTOM_CLASSES_MAX"] = "2"
custom_classes.clear_all()
custom_classes.add_prototype("alpha part", MOTOR)
custom_classes.add_prototype("beta part", BRACKET)
r = custom_classes.add_prototype("gamma part", STRIPES)
check("max classes cap refuses new class", not r.get("ok") and len(custom_classes.list_classes()) == 2, r)
r = custom_classes.add_prototype("alpha part", MOTOR2)
check("existing class still accepts prototypes at cap", r.get("ok"), r)
os.environ.pop("AGENT_CUSTOM_CLASSES_MAX")

check("delete class", custom_classes.delete_class("Beta Part") is True and "beta part" not in custom_classes.class_labels())
check("delete missing class -> False", custom_classes.delete_class("nope thing") is False)
check("clear all", custom_classes.clear_all() == 1 and not custom_classes.has_classes())

# ---------------- matching
custom_classes.clear_all()
check("match with no classes -> None", custom_classes.match_crop(MOTOR) is None)
custom_classes.add_prototype("stepper motor", MOTOR)
m = custom_classes.match_crop(MOTOR)
check("match identical crop", m and m["label"] == "stepper motor" and m["score"] > 0.99 and m["proto_count"] == 1, m)
m = custom_classes.match_crop(MOTOR2)
check("match similar crop", m and m["label"] == "stepper motor", m)
check("distinct crop below threshold -> None", custom_classes.match_crop(STRIPES) is None,
      custom_classes.match_crop(STRIPES))
check("min_score override", custom_classes.match_crop(MOTOR, min_score=1.01) is None)
os.environ["AGENT_CUSTOM_CLASS_THRESHOLD"] = "0.5"
check("threshold env read", abs(custom_classes.default_threshold() - 0.5) < 1e-9)
os.environ.pop("AGENT_CUSTOM_CLASS_THRESHOLD")
custom_classes.add_prototype("l bracket", BRACKET)
m = custom_classes.match_crop(BRACKET)
check("best of two classes", m and m["label"] == "l bracket", m)
check("invalid crop -> None", custom_classes.match_crop(b"junk") is None)

# weighting: same vector stored as camera (1.0) vs web (0.88)
custom_classes.clear_all()
custom_classes.add_prototype("cam part", MOTOR, source="review_queue")
cam_score = custom_classes.match_crop(MOTOR2, min_score=-1)["score"]
custom_classes.clear_all()
custom_classes.add_prototype("web part", MOTOR, source="web")
web_score = custom_classes.match_crop(MOTOR2, min_score=-1)["score"]
wp = json.load(open(STORE))["classes"]["web part"]["prototypes"][0]
check("web prototype weight 0.88", wp["weight"] == 0.88 and wp["source"] == "web", wp.get("weight"))
check("camera prototype scores higher than web", cam_score > web_score and abs(web_score / cam_score - 0.88) < 0.01,
      (cam_score, web_score))

# ---------------- relabel detections
def frame_with(obj_bytes, box_px, size=(640, 480), bg=(90, 90, 90)):
    im = Image.new("RGB", size, bg)
    ob = Image.open(io.BytesIO(obj_bytes)).convert("RGB").resize((box_px[2], box_px[3]))
    im.paste(ob, (box_px[0], box_px[1]))
    return jpg(im)


FRAME = frame_with(MOTOR, (64, 96, 192, 192))
# motor occupies x 10..40%, y 20..60%
DETS = [
    {"label": "laptop", "class_id": 63, "conf": 0.41, "box": [10.0, 20.0, 30.0, 40.0]},
    {"label": "cup", "class_id": 41, "conf": 0.8, "box": [60.0, 10.0, 30.0, 30.0]},
]
custom_classes.clear_all()
same = custom_classes.relabel_detections(FRAME, DETS)
check("relabel no-op when no custom classes", same == DETS and not any(d.get("custom_class") for d in same))
custom_classes.add_prototype("stepper motor", MOTOR)
orig = json.loads(json.dumps(DETS))
out = custom_classes.relabel_detections(FRAME, DETS)
check("caller detections not mutated", DETS == orig)
check("matching box upgraded to custom class", out[0].get("custom_class") is True and out[0]["label"] == "stepper motor"
      and out[0]["coco_label"] == "laptop" and out[0].get("custom_score", 0) >= 0.78, out[0])
check("conf = max(orig, custom score), det_conf preserved", out[0]["conf"] >= 0.78 and out[0].get("det_conf") == 0.41, out[0])
check("unmatched box left intact", out[1]["label"] == "cup" and not out[1].get("custom_class"), out[1])

# detect_jpeg integration with fake binary
FAKE = os.path.join(TMP, "fake-tx1-detect")
with open(FAKE, "w") as f:
    f.write("#!/usr/bin/env python3\nimport json, sys\nanswer = json.dumps({'ok': True, 'width': 640, 'height': 480,"
            " 'elapsed_ms': 20.0, 'detections': " + repr(DETS) + "})\n"
            "if '--daemon' in sys.argv:\n"
            "    print(json.dumps({'ready': True})); sys.stdout.flush()\n"
            "    for line in iter(sys.stdin.readline, ''):\n"
            "        if line.startswith('QUIT'): break\n"
            "        print(answer); sys.stdout.flush()\n"
            "else:\n"
            "    print(answer)\n")
os.chmod(FAKE, os.stat(FAKE).st_mode | stat.S_IEXEC)
ENGINE = os.path.join(TMP, "yolov5n.engine")
open(ENGINE, "wb").write(b"fake")
os.environ["AGENT_TRT_BIN"] = FAKE
os.environ["AGENT_TRT_ENGINE"] = ENGINE
trt_detector.start_daemon()
res = trt_detector.detect_jpeg(FRAME)
check("detect_jpeg applies custom classes", res.get("ok") and res["detections"][0]["label"] == "stepper motor"
      and res["detections"][0].get("custom_class"), res)
res = trt_detector.detect_jpeg(FRAME, apply_custom=False)
check("detect_jpeg apply_custom=False keeps COCO labels", res.get("ok") and
      sorted(d["label"] for d in res["detections"]) == ["cup", "laptop"], res)

# ---------------- match_detections + overlays
dets = trt_detector.detect_jpeg(FRAME)["detections"]
md = trt_detector.match_detections(dets, "where is the stepper motor?")
check("match_detections multi-word custom label", len(md) == 1 and md[0]["label"] == "stepper motor", md)
md = trt_detector.match_detections(dets, "where are the stepper motors?")
check("match_detections plural custom label", len(md) == 1, md)
md = trt_detector.match_detections(dets, "where is the laptop?")
check("match_detections still matches original COCO name", len(md) == 1 and md[0].get("coco_label") == "laptop", md)
md = trt_detector.match_detections(dets, "where is the cup?")
check("match_detections COCO unaffected", len(md) == 1 and md[0]["label"] == "cup", md)
md = trt_detector.match_detections(dets, "where is the banana?")
check("match_detections unrelated -> none", md == [], md)
check("query_custom_labels finds learned label", trt_detector.query_custom_labels("zoom in on the stepper motor") == ["stepper motor"])
check("custom label not treated as unknown zoom target", local_agent._names_unknown_target("zoom in on the stepper motor") is False)
check("unknown label still unknown", local_agent._names_unknown_target("zoom in on the sprocket") is True)
ov = trt_detector.detections_to_overlays(dets)
cust = [o for o in ov if "stepper motor" in o["label"]]
coco = [o for o in ov if o["label"].startswith("cup")]
check("custom overlay amber + star", cust and cust[0]["color"] == "#f59e0b" and "\u2605" in cust[0]["label"], cust)
check("COCO overlay default color", coco and coco[0]["color"] == "#22d3ee" and "\u2605" not in coco[0]["label"], coco)
norm = agent_router._normalize_overlay_item(cust[0]) if cust else None
check("custom overlay survives server normalization", norm and norm["color"] == "#f59e0b" and "\u2605" in norm["label"], norm)

# ---------------- web enrichment with mock fetcher
custom_classes.clear_all()
custom_classes.add_prototype("stepper motor", MOTOR)
calls = []


def mock_fetch(label, n):
    calls.append((label, n))
    return [motor(shift=6), motor(shift=9), BRACKET, STRIPES, CIRCLE][:n]


r = custom_classes.enrich_from_web("stepper motor", max_images=4, fetcher=mock_fetch)
check("enrich_from_web adds web prototypes", r.get("ok") and r.get("added") == 4 and r.get("label") == "stepper motor", r)
c = [x for x in custom_classes.list_classes() if x["label"] == "stepper motor"][0]
check("enrichment counts camera/web", c["camera_count"] == 1 and c["web_count"] == 4 and r["total_prototypes"] == 5, c)
check("fetcher called with label", calls and calls[0][0] == "stepper motor", calls)


def bad_fetch(label, n):
    raise RuntimeError("offline")


r = custom_classes.enrich_from_web("stepper motor", fetcher=bad_fetch)
check("enrich fetch error reported", not r.get("ok") and "offline" in r.get("error", ""), r)

# guard: default fetcher must not hit network in tests
net_calls = []
orig_fetch_images = web_trainer.fetch_images


def no_net(*a, **k):
    net_calls.append(a)
    return {"ok": False, "images": []}


web_trainer.fetch_images = no_net
r = custom_classes.enrich_from_web("stepper motor")
check("default fetcher uses web_trainer.fetch_images (mocked)", len(net_calls) == 1 and r.get("added") == 0, (net_calls, r))
web_trainer.fetch_images = orig_fetch_images

# ---------------- REST API
agent_server.CUSTOM_WEB_FETCHER = mock_fetch
submitted = []
orig_submit = lora_trainer.submit_job


def fake_submit(index_id, kind, runner, source=None):
    job = {"job_id": "j%d" % (len(submitted) + 1), "kind": kind}
    submitted.append(job)
    return job, True, 1


lora_trainer.submit_job = fake_submit
cloud_calls = []
orig_call = agent_router.call_provider


def fake_cloud(*a, **k):
    cloud_calls.append(a)
    raise RuntimeError("cloud call not allowed")


agent_router.call_provider = fake_cloud

server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
port = server.server_address[1]
th = threading.Thread(target=server.serve_forever)
th.daemon = True
th.start()


def jreq(method, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    rq = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method)
    if data is not None:
        rq.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(rq, timeout=20) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        try:
            return e.code, json.loads(e.read().decode("utf-8"))
        except ValueError:
            return e.code, {}


try:
    custom_classes.clear_all()
    review_queue.clear_all()
    st, res = jreq("GET", "/api/custom-classes")
    check("GET /api/custom-classes empty", st == 200 and res.get("ok") and res.get("classes") == []
          and res.get("count") == 0 and res.get("max_classes") == 100, (st, res))
    st, res = jreq("GET", "/api/status")
    check("/api/status custom_classes_count 0", res.get("custom_classes_count") == 0, res.get("custom_classes_count"))

    qid = review_queue.enqueue(MOTOR, local_guess="blurry", source="idle_camera")["id"]
    st, res = jreq("POST", "/api/review-queue/%s/label" % qid,
                   {"description": "This is a NEMA 23 stepper motor, mounted on the Z axis"})
    cc = res.get("custom_class") or {}
    check("label creates custom class immediately", st == 200 and res.get("ok") and cc.get("ok")
          and cc.get("label") == "nema 23 stepper motor", (st, res))
    check("custom class stored as camera prototype", custom_classes.list_classes()[0]["camera_count"] == 1)
    check("enrich_web default off", cc.get("web_enrichment") is None and custom_classes.list_classes()[0]["web_count"] == 0, cc)
    st, res = jreq("GET", "/api/custom-classes")
    check("GET lists new class", res.get("count") == 1 and res["classes"][0]["label"] == "nema 23 stepper motor", res)
    st, res = jreq("GET", "/api/status")
    check("/api/status custom_classes_count 1", res.get("custom_classes_count") == 1, res.get("custom_classes_count"))

    # explicit class name + enrich_web in background
    qid = review_queue.enqueue(BRACKET, source="chat")["id"]
    t0 = time.time()
    st, res = jreq("POST", "/api/review-queue/%s/label" % qid,
                   {"description": "An orange L shaped bracket.", "class_name": "L Bracket", "enrich_web": True})
    dt = time.time() - t0
    cc = res.get("custom_class") or {}
    check("explicit class_name used", cc.get("label") == "l bracket", cc)
    check("enrich_web starts in background", cc.get("web_enrichment") == "started", cc)
    for _ in range(50):
        lb = [x for x in custom_classes.list_classes() if x["label"] == "l bracket"]
        if lb and lb[0]["web_count"] > 0:
            break
        time.sleep(0.1)
    check("background web enrichment added photos", lb and lb[0]["web_count"] > 0, lb)

    # add_custom_class false
    qid = review_queue.enqueue(STRIPES, source="chat")["id"]
    st, res = jreq("POST", "/api/review-queue/%s/label" % qid, {"description": "green stripes", "add_custom_class": False})
    check("add_custom_class false skips", (res.get("custom_class") or {}).get("skipped") is True
          and "green stripes" not in custom_classes.class_labels(), res.get("custom_class"))

    # illegible never adds a class
    qid = review_queue.enqueue(CIRCLE, source="chat")["id"]
    before = len(custom_classes.list_classes())
    st, res = jreq("POST", "/api/review-queue/%s/illegible" % qid, {})
    check("illegible does not add custom class", st == 200 and len(custom_classes.list_classes()) == before
          and "custom_class" not in res, res)

    st, res = jreq("POST", "/api/custom-classes/nema%2023%20stepper%20motor/enrich", {})
    check("POST enrich endpoint", st == 200 and res.get("ok") and res.get("label") == "nema 23 stepper motor"
          and "added" in res and "total_prototypes" in res, (st, res))
    st, res = jreq("POST", "/api/custom-classes/missing%20thing/enrich", {})
    check("enrich missing class 404", st == 404, (st, res))
    st, res = jreq("DELETE", "/api/custom-classes/l%20bracket")
    check("DELETE custom class", st == 200 and res.get("ok") and res.get("deleted") == "l bracket"
          and res.get("count") == 1, (st, res))
    st, res = jreq("DELETE", "/api/custom-classes/l%20bracket")
    check("DELETE missing custom class 404", st == 404 and res.get("deleted") is False, (st, res))
    check("no cloud API calls", not cloud_calls, cloud_calls)

    # /api/detect relabels through the server path
    class FakeVision(object):
        def get_latest_raw_jpeg(self, max_width=512, quality=80):
            return FRAME

        def get_latest_detections(self):
            return {"detections": [], "status": "ok", "detector_ok": False, "yolo_enabled": False,
                    "camera_ok": True, "camera_fps": 15, "detect_fps": 0}

        def get_latest_jpeg(self):
            return FRAME

    agent_server.VISION = FakeVision()
    custom_classes.clear_all()
    custom_classes.add_prototype("stepper motor", MOTOR)
    st, res = jreq("POST", "/api/detect", {})
    labels = [d.get("label") for d in res.get("detections") or []]
    colors = [o.get("color") for o in res.get("overlays") or []]
    check("/api/detect returns custom class + amber overlay", st == 200 and "stepper motor" in labels
          and "#f59e0b" in colors, (st, labels, colors))
finally:
    server.shutdown()
    server.server_close()
    lora_trainer.submit_job = orig_submit
    agent_router.call_provider = orig_call

html = agent_server.HTML
for needle, name in (('id="customClassesSection"', "custom classes section"), ("+ Web photos", "+ Web photos button"),
                     ("rqclassname", "class name input"), ("Also enrich with web photos", "web enrich checkbox"),
                     ("Short detector label", "class name placeholder")):
    pass
check("UI has custom classes section", 'id="customClassesSection"' in html)
check("UI has + Web photos button", "+ Web photos" in html)
check("UI has class name input", "rqclassname" in html and "Class name (optional)" in html)
check("UI has web enrich checkbox", "Also enrich with web photos" in html)

print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
