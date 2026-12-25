#!/usr/bin/env python3
"""Tests for the active-learning review queue (bounded SSD queue, eviction, API, UI hooks).

Python 3.6 compatible. Runs with OpenCV or Pillow (whichever is installed).
"""
import ast
import io
import json
import os
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP = tempfile.mkdtemp(prefix="tx1_review_test_")
CFG = tempfile.mkdtemp(prefix="tx1_review_cfg_")
RQ = os.path.join(TMP, "review_queue")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
os.environ["AGENT_CONFIG_DIR"] = CFG
os.environ["AGENT_REVIEW_QUEUE_DIR"] = RQ
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
for k in ("AGENT_REVIEW_QUEUE_MAX", "AGENT_REVIEW_QUEUE_MAX_MB", "AGENT_REVIEW_QUEUE_MIN_FREE_MB"):
    os.environ.pop(k, None)

import weight_index
import lora_trainer
import web_trainer
import agent_router
import local_agent
import agent_server
import zoom_crop
import review_queue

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
for fn in ("review_queue.py", "agent_server.py", "local_agent.py", "test_review_queue.py"):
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


# ---------------- image generators (PIL; cv2 path tested via decode)
from PIL import Image, ImageDraw
import random


def jpg_from_pil(im, q=90):
    out = io.BytesIO()
    im.save(out, format="JPEG", quality=q)
    return out.getvalue()


def pattern(kind, seed=0, w=320, h=240):
    rnd = random.Random(seed)
    im = Image.new("RGB", (w, h), (30, 30, 30))
    d = ImageDraw.Draw(im)
    if kind == "red_circle":
        im.paste((200, 30, 30), [0, 0, w, h])
        d.ellipse([w * 0.25, h * 0.2, w * 0.75, h * 0.8], fill=(250, 230, 60))
    elif kind == "blue_stripes":
        im.paste((20, 40, 200), [0, 0, w, h])
        for x in range(0, w, 40):
            d.rectangle([x, 0, x + 18, h], fill=(230, 230, 255))
    elif kind == "green_gradient":
        for y in range(h):
            d.line([(0, y), (w, y)], fill=(10, int(255 * y / h), 40))
    elif kind == "checker":
        for y in range(0, h, 30):
            for x in range(0, w, 30):
                if (x // 30 + y // 30) % 2 == 0:
                    d.rectangle([x, y, x + 30, y + 30], fill=(240, 240, 240))
    elif kind == "noise":
        px = im.load()
        for y in range(h):
            for x in range(w):
                px[x, y] = (rnd.randint(0, 255), rnd.randint(0, 255), rnd.randint(0, 255))
    elif kind == "diag":
        im.paste((240, 240, 240), [0, 0, w, h])
        d.polygon([(0, 0), (w, h), (0, h)], fill=(10, 10, 10))
    elif kind == "text":
        im.paste((250, 250, 240), [0, 0, w, h])
        d.rectangle([20, 90, 300, 150], fill=(0, 0, 0))
        d.text((40, 110), "HELLO 12345", fill=(255, 255, 255))
    elif kind == "rings":
        im.paste((120, 60, 160), [0, 0, w, h])
        for r in range(10, 120, 15):
            d.ellipse([w / 2 - r, h / 2 - r, w / 2 + r, h / 2 + r], outline=(255, 200, 0), width=5)
    return jpg_from_pil(im)


def reset_queue():
    review_queue.clear_all()
    with review_queue.LOCK:
        data = review_queue._load()
        data["illegible"] = []
        review_queue._save(data)
    for k in ("AGENT_REVIEW_QUEUE_MAX", "AGENT_REVIEW_QUEUE_MAX_MB", "AGENT_REVIEW_QUEUE_MIN_FREE_MB"):
        os.environ.pop(k, None)


print("image backend:", review_queue.backend())

# ---------------- fingerprints
A = pattern("red_circle")
B = pattern("blue_stripes")
fpA = review_queue.compute_fingerprint(A)
fpB = review_queue.compute_fingerprint(B)
check("fingerprint has dhash hex + 64-bin hist", fpA and len(fpA["dhash"]) == 16 and len(fpA["hist"]) == 64, fpA)
check("fingerprint JSON serializable", bool(json.dumps(fpA)))
check("identical images distance ~0", review_queue.fingerprint_distance(fpA, review_queue.compute_fingerprint(A)) < 1e-6)
A_req = jpg_from_pil(Image.open(io.BytesIO(A)), q=60)
d_re = review_queue.fingerprint_distance(fpA, review_queue.compute_fingerprint(A_req))
check("recompressed same image is near-duplicate", d_re < review_queue.DUP_THRESHOLD, d_re)
d_ab = review_queue.fingerprint_distance(fpA, fpB)
check("distinct images have high distance", d_ab > 0.25, d_ab)
check("distance bounded [0,1]", 0.0 <= d_ab <= 1.0 and review_queue.fingerprint_distance(None, fpA) == 1.0)
check("undecodable -> fingerprint None", review_queue.compute_fingerprint(b"not an image") is None)

if review_queue.cv2 is not None:
    fpA_pil = review_queue.compute_fingerprint(A, force_pil=True)
    check("cv2 and PIL fingerprints agree", review_queue.fingerprint_distance(fpA, fpA_pil) < 0.08,
          review_queue.fingerprint_distance(fpA, fpA_pil))
elif review_queue.Image is not None:
    fpA_pil = review_queue.compute_fingerprint(A, force_pil=True)
    check("PIL fingerprint path works", fpA_pil is not None and
          review_queue.fingerprint_distance(fpA, fpA_pil) < 1e-9)
    saved = (review_queue.cv2, review_queue.np)
    try:
        import cv2  # noqa
        import numpy  # noqa
        have_cv2 = True
    except Exception:
        have_cv2 = False
    if have_cv2:
        review_queue.cv2, review_queue.np = cv2, numpy
        fpA_cv = review_queue.compute_fingerprint(A)
        fpB_cv = review_queue.compute_fingerprint(B)
        review_queue.cv2, review_queue.np = saved
        dd = review_queue.fingerprint_distance(fpA, fpA_cv)
        check("cv2 and PIL fingerprints agree", dd < 0.08, dd)
        check("cv2 distinct distance high", review_queue.fingerprint_distance(fpA_cv, fpB_cv) > 0.25)

# ---------------- compression
big = pattern("noise", seed=3, w=1024, h=768)
small = review_queue.compress_crop(big)
sw, sh = zoom_crop.image_size(small)
check("compress limits long side to 512", max(sw, sh) <= 512, (sw, sh))
check("compressed noisy crop stays small-ish", len(small) < len(big), (len(small), len(big)))

# ---------------- enqueue / persistence / accounting
reset_queue()
r1 = review_queue.enqueue(A, local_guess="blurry", crop_box={"x": 1, "y": 2, "w": 3, "h": 4},
                          source="idle_camera", reason="uncertain_after_zoom", wide_guess="thing")
check("enqueue returns queued id", r1.get("queued") and r1.get("id"), r1)
check("jpeg stored on disk", os.path.isfile(os.path.join(RQ, r1["id"] + ".jpg")))
check("queue.json written", os.path.isfile(os.path.join(RQ, "queue.json")))
check("no temp files left", not [n for n in os.listdir(RQ) if ".tmp" in n], os.listdir(RQ))
r2 = review_queue.enqueue(B, source="chat")
lst = review_queue.list_items()
check("list count 2", lst["count"] == 2 and len(lst["items"]) == 2, lst)
check("list newest first", lst["items"][0]["id"] == r2["id"], [i["id"] for i in lst["items"]])
check("list hides fingerprint", all("fingerprint" not in i for i in lst["items"]))
disk = sum(os.path.getsize(os.path.join(RQ, n)) for n in os.listdir(RQ) if n.endswith(".jpg"))
check("disk byte accounting matches files", lst["total_bytes"] == disk, (lst["total_bytes"], disk))
check("defaults: max 20 items / 10 MB", lst["max_items"] == 20 and lst["max_bytes"] == 10 * 1024 * 1024, lst)
meta = json.load(open(os.path.join(RQ, "queue.json")))
check("metadata keeps guess + crop box", meta["items"][0]["local_guess"] == "blurry"
      and meta["items"][0]["crop_box"]["w"] == 3 and meta["items"][0]["wide_guess"] == "thing", meta["items"][0])

# reload "across restarts": fresh module state reads the same file
import importlib
rq2 = importlib.reload(review_queue)
check("queue persists across reload", rq2.count() == 2 and rq2.get_item(r1["id"]) is not None)
review_queue = rq2
check("get_image_bytes returns jpeg", (review_queue.get_image_bytes(r1["id"]) or b"")[:2] == b"\xff\xd8")
check("path traversal id rejected", review_queue.get_image_bytes("../../etc/passwd") is None
      and review_queue.image_path("../x") is None)

# invalid image
check("invalid image not queued", review_queue.enqueue(b"junk").get("reason") == "invalid_image")

# min free guard
os.environ["AGENT_REVIEW_QUEUE_MIN_FREE_MB"] = "100000000"
r = review_queue.enqueue(pattern("checker"))
check("min_free_mb guard refuses when disk low", r.get("queued") is False and r.get("reason") == "low_disk", r)
os.environ.pop("AGENT_REVIEW_QUEUE_MIN_FREE_MB", None)
check("guard refusal leaves queue unchanged", review_queue.count() == 2)

# ---------------- duplicates + illegible suppression
reset_queue()
review_queue.enqueue(A)
r = review_queue.enqueue(A_req)
check("near-duplicate skipped", r.get("queued") is False and r.get("reason") == "duplicate", r)
r = review_queue.enqueue(B)
check("distinct image queued", r.get("queued") is True, r)
bid = r["id"]
bfp = review_queue.get_item(bid, include_fingerprint=True)["fingerprint"]
review_queue.delete_item(bid)
review_queue.record_illegible_fingerprint(bfp)
r = review_queue.enqueue(B)
check("recently illegible image suppressed", r.get("queued") is False and r.get("reason") == "recently_illegible", r)
r = review_queue.enqueue(B, now=time.time() + 25 * 3600)
check("illegible suppression expires after 24h", r.get("queued") is True, r)

# bounded ring of 50
reset_queue()
for i in range(60):
    review_queue.record_illegible_fingerprint({"dhash": "%016x" % i, "hist": [0.0] * 64})
ill = json.load(open(os.path.join(RQ, "queue.json")))["illegible"]
check("illegible ring bounded to 50", len(ill) == 50, len(ill))

# ---------------- least-unique eviction (max items)
reset_queue()
os.environ["AGENT_REVIEW_QUEUE_MAX"] = "4"
kinds = ["red_circle", "blue_stripes", "green_gradient", "checker"]
ids = {}
for k in kinds:
    rr = review_queue.enqueue(pattern(k))
    ids[k] = rr.get("id")
    check("fill queue with %s" % k, rr.get("queued"), rr)
# Add a near-copy of checker but different enough? Use a slightly modified checker: shift brightness a bit
im = Image.open(io.BytesIO(pattern("checker"))).convert("RGB")
im2 = im.point(lambda v: min(255, int(v * 0.92) + 8))
checker_variant = jpg_from_pil(im2)
dvar = review_queue.fingerprint_distance(review_queue.compute_fingerprint(pattern("checker")),
                                         review_queue.compute_fingerprint(checker_variant))
print("checker variant distance", dvar)
# Make the redundant pair explicit: replace green_gradient with a second checker-like? Instead
# compute expected victim from scores.
new_img = pattern("diag")
before = review_queue.list_items()
items_fp = dict((it["id"], review_queue.get_item(it["id"], include_fingerprint=True)["fingerprint"])
                for it in before["items"])
newfp = review_queue.compute_fingerprint(review_queue.compress_crop(new_img))
pool = list(items_fp.values()) + [newfp]
scores = review_queue.uniqueness_scores(pool)
victim_idx = min(range(len(items_fp)), key=lambda i: (scores[i], i))
expected_victim = list(items_fp.keys())[victim_idx]
r = review_queue.enqueue(new_img)
after = review_queue.list_items()
after_ids = [it["id"] for it in after["items"]]
check("full queue evicts one and inserts new", r.get("queued") and len(r.get("evicted") or []) == 1
      and after["count"] == 4 and r["id"] in after_ids, (r, after_ids))
check("evicted item is the least unique", r.get("evicted") == [expected_victim], (r.get("evicted"), expected_victim, scores))
check("evicted JPEG deleted from disk", not os.path.isfile(os.path.join(RQ, expected_victim + ".jpg")))

# Redundant pair: queue with two similar (but not duplicate) items -> one of them goes.
reset_queue()
os.environ["AGENT_REVIEW_QUEUE_MAX"] = "4"
base = Image.open(io.BytesIO(pattern("rings"))).convert("RGB")
variants = [pattern("rings")]
for k, f in enumerate((0.9, 0.8)):
    variants.append(jpg_from_pil(base.point(lambda v, f=f: int(v * f))))
dists = [review_queue.fingerprint_distance(review_queue.compute_fingerprint(variants[0]),
                                           review_queue.compute_fingerprint(v)) for v in variants[1:]]
print("ring variant distances", dists)
sim_ids = []
for v in variants[:2]:
    rr = review_queue.enqueue(v)
    sim_ids.append(rr.get("id"))
check("similar ring variants both queued (not duplicates)", all(sim_ids), sim_ids)
others = []
for k in ("blue_stripes", "text"):
    others.append(review_queue.enqueue(pattern(k)).get("id"))
r = review_queue.enqueue(pattern("diag"))
check("redundant pair member evicted, diverse items kept",
      r.get("queued") and r["evicted"][0] in sim_ids and all(o in [i["id"] for i in review_queue.list_items()["items"]] for o in others),
      (r, sim_ids, others))

# tie-breaker older: all items equally far? Use max 1: single item, new distinct -> evict the only (oldest) one.
reset_queue()
os.environ["AGENT_REVIEW_QUEUE_MAX"] = "1"
a_id = review_queue.enqueue(A)["id"]
r = review_queue.enqueue(B)
check("max 1 queue replaces the single older item", r.get("queued") and r.get("evicted") == [a_id]
      and review_queue.count() == 1, r)

# ---------------- max bytes eviction
reset_queue()
os.environ["AGENT_REVIEW_QUEUE_MAX"] = "50"
sizes = []
for k in ("noise", "red_circle", "blue_stripes"):
    rr = review_queue.enqueue(pattern(k, seed=5))
    sizes.append(review_queue.get_item(rr["id"])["bytes"])
tot = review_queue.list_items()["total_bytes"]
newb = len(review_queue.compress_crop(pattern("checker")))
os.environ["AGENT_REVIEW_QUEUE_MAX_MB"] = str((tot + newb - 1) / (1024.0 * 1024.0))
r = review_queue.enqueue(pattern("checker"))
lst = review_queue.list_items()
check("max_bytes cap evicts until new item fits", r.get("queued") and r.get("evicted")
      and lst["total_bytes"] <= lst["max_bytes"], (r, lst["total_bytes"], lst["max_bytes"]))
check("bytes cap keeps count within limits", lst["count"] == 4 - len(r.get("evicted") or []), lst["count"])
for fn in os.listdir(RQ):
    pass
disk_ids = set(n[:-4] for n in os.listdir(RQ) if n.endswith(".jpg"))
check("disk JPEGs match metadata after byte eviction", disk_ids == set(i["id"] for i in lst["items"]), (disk_ids, lst["items"]))

# ---------------- delete / clear
reset_queue()
x = review_queue.enqueue(A)["id"]
y = review_queue.enqueue(B)["id"]
check("delete_item removes metadata + jpeg", review_queue.delete_item(x) and review_queue.get_item(x) is None
      and not os.path.exists(os.path.join(RQ, x + ".jpg")))
check("delete missing returns False", review_queue.delete_item("nope") is False)
n = review_queue.clear_all()
check("clear_all removes everything", n == 1 and review_queue.count() == 0
      and not os.path.exists(os.path.join(RQ, y + ".jpg")), n)

# thread safety: concurrent enqueues keep json valid
reset_queue()
errs = []


def worker(k):
    try:
        review_queue.enqueue(pattern("noise", seed=100 + k))
    except Exception as e:
        errs.append(e)


ths = [threading.Thread(target=worker, args=(k,)) for k in range(6)]
for t in ths:
    t.start()
for t in ths:
    t.join()
try:
    json.load(open(os.path.join(RQ, "queue.json")))
    ok_json = True
except Exception:
    ok_json = False
check("concurrent enqueue keeps queue.json valid", ok_json and not errs, errs)

# ---------------- cloud call guard
cloud_calls = []


def fake_cloud(*a, **k):
    cloud_calls.append(a)
    raise AssertionError("cloud API called")


for name in ("call_external_provider", "ask_grok", "ask_claude"):
    if hasattr(agent_router, name):
        setattr(agent_router, name, fake_cloud)
orig_call_provider = agent_router.call_provider
agent_router.call_provider = fake_cloud

# ---------------- idle camera -> review queue
weight_index.ensure_index()
agent_router.set_idle_auto_learn(True)
started = []
orig_start = web_trainer.start_web_learn_job


def fake_start(topic, query=None, include_images=True, image_count=6, hparams=None, source="directed"):
    jid = "rqjob%d" % (len(started) + 1)
    started.append({"topic": topic, "source": source, "job_id": jid})
    with lora_trainer.TRAIN_LOCK:
        lora_trainer._JOBS[jid] = {"job_id": jid, "kind": "web_learn", "source": source, "index": topic}
    return {"ok": True, "job_id": jid, "index": topic}


web_trainer.start_web_learn_job = fake_start
FRAME = pattern("noise", seed=9, w=640, h=480)


def reset_idle():
    agent_server.LAST_ACTIVITY_TS[0] = time.time() - 10000
    agent_server.IDLE_STATE["last_job_ts"] = 0.0
    agent_server.IDLE_STATE["last_zoom_retry"] = False


def run_idle(wide, zoom_ans, frame=None):
    reset_idle()
    return agent_server.idle_learn_tick(llama_ok=lambda: True, grab_frame=lambda: (frame or FRAME),
                                        describe=lambda j: wide,
                                        locate=lambda j: "draw_box(10, 20, 30, 40)",
                                        describe_zoom=lambda j: zoom_ans)


reset_queue()
reason = run_idle("thing", "object")
lst = review_queue.list_items()
check("idle vague stage1 + vague zoom -> queued for review", lst["count"] == 1, (reason, lst["count"]))
if lst["items"]:
    it = lst["items"][0]
    check("queued idle item metadata", it["source"] == "idle_camera" and it["reason"] == "uncertain_after_zoom"
          and it["local_guess"] == "object" and it.get("crop_box"), it)
check("idle uncertain returns original miss reason", reason == "no_topics", reason)
n = review_queue.count()
run_idle("thing", "object")
check("same uncertain crop not queued twice (duplicate)", review_queue.count() == n, review_queue.count())

reset_queue()
run_idle("unknown", "")
check("idle empty zoom answer -> queued", review_queue.count() == 1, review_queue.count())
reset_queue()
run_idle("unclear", "I can't tell what it is, too blurry")
check("idle uncertain zoom phrase -> queued", review_queue.count() == 1, review_queue.count())

reset_queue()
reason = run_idle("thing", "coffee mug")
check("idle zoom finds fresh topic -> learns, not queued", reason == "started_zoomed" and review_queue.count() == 0,
      (reason, review_queue.count()))
reset_queue()
reason = run_idle("desk lamp", "coffee mug")
check("idle clear stage 1 -> not queued", reason == "started" and review_queue.count() == 0, reason)

# stage 2 answer clear but already learned in last 24h -> not queued
reset_queue()
web_trainer.record_idle_learned("tape measure")
reason = run_idle("unknown", "tape measure")
check("zoom answer already learned recently -> not queued", review_queue.count() == 0, (reason, review_queue.count()))

# stage 1 all recent, stage 2 vague -> uncertain -> queued
reset_queue()
web_trainer.record_idle_learned("standing fan")
reason = run_idle("standing fan", "blurry")
check("all-recent stage1 + vague zoom -> queued", review_queue.count() == 1, (reason, review_queue.count()))
reset_queue()
web_trainer.record_idle_learned("soldering iron")
reason = run_idle("standing fan", "soldering iron")
check("all-recent stage1 + recent zoom answer -> not queued", review_queue.count() == 0, (reason, review_queue.count()))

# ---------------- chat zoom -> review queue
reset_queue()
FIRST = {}
orig_handle = agent_router.handle_chat


def fake_handle(text, **kw):
    return dict(FIRST)


agent_router.handle_chat = fake_handle


def chat(msg, zoom_ans):
    return local_agent.handle_local_chat(msg, image_jpeg=FRAME, zoom_locate=lambda j: "draw_box(20, 20, 30, 30)",
                                         zoom_describe=lambda j: zoom_ans)


FIRST.update({"reply": "It is hard to tell what that is.", "raw_reply": "It is hard to tell what that is.",
              "overlays": [], "index": "vision_scene"})
res = chat("what is on camera?", "It is still too blurry to tell.")
check("chat uncertain after zoom -> review_queued True", res.get("review_queued") is True
      and review_queue.count() == 1, (res.get("review_queued"), res.get("review_queue_note")))
it = review_queue.list_items()["items"][0] if review_queue.count() else {}
check("chat queued item source=chat", it.get("source") == "chat", it)

reset_queue()
res = chat("look closer", "It is a blue stapler.")
check("chat confident zoom answer -> not queued", not res.get("review_queued") and review_queue.count() == 0,
      (res.get("review_queued"), review_queue.count()))
reset_queue()
FIRST.update({"reply": "It is a red mug.", "raw_reply": "It is a red mug."})
res = chat("what is on camera?", "blurry")
check("chat confident first answer -> no zoom, not queued", review_queue.count() == 0 and not res.get("zoom_retry"))
agent_router.handle_chat = orig_handle
check("zero cloud API calls while queueing", not cloud_calls, cloud_calls)

# ---------------- REST API
agent_router.call_provider = orig_call_provider
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
port = server.server_address[1]
th = threading.Thread(target=server.serve_forever)
th.daemon = True
th.start()


def req(method, path, body=None):
    data = None if body is None else json.dumps(body).encode("utf-8")
    r = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=data, method=method)
    if data is not None:
        r.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(r, timeout=20) as resp:
            return resp.status, resp.headers, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()


def jreq(method, path, body=None):
    st, hd, raw = req(method, path, body)
    try:
        return st, json.loads(raw.decode("utf-8"))
    except ValueError:
        return st, {}


try:
    reset_queue()
    a_id = review_queue.enqueue(A, local_guess="blurry", source="idle_camera")["id"]
    b_id = review_queue.enqueue(B, source="chat")["id"]
    st, res = jreq("GET", "/api/review-queue")
    check("GET /api/review-queue", st == 200 and res.get("ok") and res.get("count") == 2
          and all(k in res for k in ("items", "max_items", "total_bytes", "max_bytes")), (st, res))
    st, hd, raw = req("GET", "/api/review-queue/%s/image" % a_id)
    check("GET image serves jpeg no-store", st == 200 and hd.get("Content-Type") == "image/jpeg"
          and "no-store" in (hd.get("Cache-Control") or "") and raw[:2] == b"\xff\xd8", (st, hd.get("Content-Type")))
    st, res = jreq("GET", "/api/review-queue/missing123/image")
    check("GET missing image 404", st == 404, st)
    st, res = jreq("GET", "/api/status")
    check("/api/status has review_queue_count/max", res.get("review_queue_count") == 2 and res.get("review_queue_max") == 20,
          (res.get("review_queue_count"), res.get("review_queue_max")))

    # autofill (mocked provider) leaves item in queue
    api_calls = []

    def fake_provider(provider, system, user_text, image_jpeg=None, max_tokens=900, model=None, json_mode=False):
        api_calls.append({"provider": provider, "prompt": user_text, "image": image_jpeg, "model": model})
        return "A red coffee mug with a yellow circle pattern."

    agent_router.call_provider = fake_provider
    check("no API call before explicit autofill", not api_calls)
    st, res = jreq("POST", "/api/review-queue/%s/autofill" % a_id, {})
    check("POST autofill returns description", st == 200 and res.get("ok") and "coffee mug" in res.get("description", "")
          and res.get("provider") and "model" in res, (st, res))
    check("autofill sends the crop image + spec prompt", api_calls and api_calls[-1]["image"]
          and api_calls[-1]["prompt"] == agent_server.REVIEW_AUTOFILL_PROMPT, api_calls[-1:] and api_calls[-1]["prompt"])
    check("autofill leaves item in queue", review_queue.get_item(a_id) is not None and review_queue.count() == 2)
    st, res = jreq("POST", "/api/review-queue/%s/autofill" % a_id, {"provider": "notaprovider"})
    check("autofill invalid provider 400", st == 400, (st, res))
    st, res = jreq("POST", "/api/review-queue/missing123/autofill", {})
    check("autofill missing item 404", st == 404, st)

    def bad_provider(*a, **k):
        raise RuntimeError("no key")

    agent_router.call_provider = bad_provider
    st, res = jreq("POST", "/api/review-queue/%s/autofill" % a_id, {})
    check("autofill provider error reported, item kept", st == 502 and not res.get("ok")
          and review_queue.get_item(a_id) is not None, (st, res))
    agent_router.call_provider = fake_cloud

    # label
    submitted = []
    orig_submit = lora_trainer.submit_job

    def fake_submit(index_id, kind, runner, source=None):
        job = {"job_id": "fixjob%d" % (len(submitted) + 1), "kind": kind, "index": index_id}
        submitted.append({"index": index_id, "kind": kind, "runner": runner, "job": job,
                          "level": lora_trainer.priority_level_for(kind, source)})
        return job, True, 1

    lora_trainer.submit_job = fake_submit
    st, res = jreq("POST", "/api/review-queue/%s/label" % a_id, {"description": "   "})
    check("label empty description rejected", st == 400 and review_queue.get_item(a_id) is not None, (st, res))
    st, res = jreq("POST", "/api/review-queue/%s/label" % a_id, {"description": "A red mug with a yellow circle."})
    check("POST label ok", st == 200 and res.get("ok") and res.get("job_id") and res.get("index"), (st, res))
    check("label returns queued_count", res.get("queued_count") == 1, res)
    check("label removes item + jpeg", review_queue.get_item(a_id) is None
          and not os.path.exists(os.path.join(RQ, a_id + ".jpg")))
    check("label queues high-priority fix_model job", submitted and submitted[-1]["kind"] == "fix_model"
          and submitted[-1]["level"] == 0, submitted[-1:] and (submitted[-1]["kind"], submitted[-1]["level"]))
    idx = res.get("index")
    ex = weight_index.load_examples(idx)
    lab = [e for e in ex if e.get("source") == "review_label" and e.get("review_item") == a_id]
    check("label saved supervised examples", len(lab) >= 2 and all(e["type"] == "fix_model_example" for e in lab)
          and any(e["ideal_reply"] == "A red mug with a yellow circle." for e in lab), lab)
    pairs = lora_trainer.training_pairs(idx, limit=1000)
    check("label examples become training pairs", any(p["reply"] == "A red mug with a yellow circle." for p in pairs))
    check("labeled crop kept durably for visual training",
          os.path.isfile(os.path.join(TMP, "review_labels", a_id + ".jpg")))
    check("label made no API calls", not cloud_calls)
    st, res = jreq("POST", "/api/review-queue/%s/label" % a_id, {"description": "again"})
    check("label missing item 404", st == 404, st)

    # illegible
    bfp = review_queue.get_item(b_id, include_fingerprint=True)["fingerprint"]
    st, res = jreq("POST", "/api/review-queue/%s/illegible" % b_id, {})
    check("POST illegible ok", st == 200 and res.get("ok") and res.get("job_id") and res.get("queued_count") == 0, (st, res))
    check("illegible removes item + jpeg", review_queue.get_item(b_id) is None
          and not os.path.exists(os.path.join(RQ, b_id + ".jpg")))
    ex = weight_index.load_examples(res.get("index"))
    ill = [e for e in ex if e.get("source") == "review_illegible" and e.get("review_item") == b_id]
    check("illegible saved training example", ill and "cannot read or recognize" in ill[0]["ideal_reply"], ill)
    check("illegible queues high-priority job", submitted[-1]["kind"] == "fix_model" and submitted[-1]["level"] == 0)
    r = review_queue.enqueue(B)
    check("illegible fingerprint suppresses re-queue", r.get("reason") == "recently_illegible", r)

    # run the label worker with training mocked to confirm it trains and logs
    trained = []
    orig_run = lora_trainer.run_training

    def fake_run(index_id, pairs=None, hparams=None, job=None, reason=""):
        trained.append({"index": index_id, "pairs": pairs, "reason": reason})
        return {"ok": True}

    lora_trainer.run_training = fake_run
    try:
        submitted[-2]["runner"](submitted[-2]["job"])
    finally:
        lora_trainer.run_training = orig_run
    check("review training worker runs LoRA training as fix model", trained and "fix model" in trained[0]["reason"], trained)

    # delete one
    c_id = review_queue.enqueue(pattern("checker"))["id"]
    d_id = review_queue.enqueue(pattern("diag"))["id"]
    st, res = jreq("DELETE", "/api/review-queue/%s" % c_id)
    check("DELETE one item", st == 200 and res.get("ok") and res.get("deleted") == c_id and res.get("count") == 1
          and not os.path.exists(os.path.join(RQ, c_id + ".jpg")), (st, res))
    st, res = jreq("DELETE", "/api/review-queue/%s" % c_id)
    check("DELETE missing item 404", st == 404, st)
    st, res = jreq("DELETE", "/api/review-queue")
    check("DELETE clear all", st == 200 and res.get("deleted_count") == 1 and res.get("count") == 0
          and not os.path.exists(os.path.join(RQ, d_id + ".jpg")), (st, res))
    st, res = jreq("GET", "/api/status")
    check("status count 0 after clear", res.get("review_queue_count") == 0, res.get("review_queue_count"))
    lora_trainer.submit_job = orig_submit
finally:
    server.shutdown()
    server.server_close()
    web_trainer.start_web_learn_job = orig_start

# ---------------- UI hooks
html = agent_server.HTML
for needle, name in (('id="reviewBtn"', "Review button"), ('id="reviewPanel"', "review drawer"),
                     ("Save & Train", "Save & Train button"), ("Mark illegible", "Mark illegible button"),
                     ("Auto-fill with ", "Auto-fill button"), ("Clear all", "Clear all button"),
                     ("No uncertain crops waiting", "empty state")):
    check("UI has " + name, needle in html)

print("%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
