#!/usr/bin/env python3
"""Comprehensive tests for all three TX1 intelligence upgrades:
  1. Blind vision routing fixes, consolidated vision_scene learning, real visual
     grounding (camera crop, Review Queue, Fix output/model, negative web pairs,
     caption cleaning), helper base-weight reset, empty locator, custom classes.
  2. Persistent tx1-detect --daemon + fallback + pause-during-training,
     CPU System 1 tracker + motion detector + ground-plane free space +
     temporal scene graph + /api/scene_graph + SmolVLM prompt injection.
  3. Cleaner LoRA training: safe truncation preserving system prompt & image_pos,
     replay buffer, --accum 4, --shuffle, redundant restart guard, rebuild script.
"""
import ast
import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request

TMP = tempfile.mkdtemp(prefix="tx1_intel_")
HOME = os.path.join(TMP, "home")
ROOT = os.path.join(TMP, "weights")
DET = os.path.join(TMP, "detector")
os.makedirs(os.path.join(HOME, ".config", "agent"))
os.makedirs(ROOT)
os.makedirs(DET)

os.environ["HOME"] = HOME
os.environ["AGENT_WEIGHTS_ROOT"] = ROOT
os.environ["AGENT_DETECTOR_DIR"] = DET
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ["AGENT_PERCEPTION_ENABLED"] = "0"

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import weight_index  # noqa: E402
import lora_trainer  # noqa: E402
import web_trainer  # noqa: E402
import agent_router  # noqa: E402
import custom_classes  # noqa: E402
import trt_detector  # noqa: E402
import scene_graph  # noqa: E402
import review_queue  # noqa: E402
import agent_server  # noqa: E402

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


def make_jpeg(w=160, h=120, color=(40, 80, 120), rect=None):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (w, h), color)
    if rect is not None:
        d = ImageDraw.Draw(im)
        d.rectangle(rect[0], fill=rect[1])
    buf = io.BytesIO()
    im.save(buf, "JPEG")
    return buf.getvalue()


# ------------------------------------------------------------ 0. Python 3.6.9 AST check
for fn in (
    "agent_router.py", "web_trainer.py", "custom_classes.py", "trt_detector.py",
    "scene_graph.py", "lora_trainer.py", "agent_server.py", "test_intelligence_upgrades.py",
):
    src = open(os.path.join(HERE, fn)).read()
    tree = ast.parse(src)
    bad = []
    if hasattr(ast, "NamedExpr") and any(isinstance(n, ast.NamedExpr) for n in ast.walk(tree)):
        bad.append("walrus")
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module == "__future__" and any(a.name == "annotations" for a in n.names):
            bad.append("future_annotations")
        if isinstance(n, ast.Attribute) and n.attr in ("removeprefix", "removesuffix"):
            bad.append(n.attr)
        if isinstance(n, ast.keyword) and n.arg == "capture_output":
            bad.append("capture_output")
    check("py3.6 compat %s" % fn, not bad, bad)


# ------------------------------------------------------------ 1. Vision routing & auto-index guard
weight_index.ensure_index()
# Set active index to a non-visual index to verify visual questions are NOT hijacked as text-only follow-ups
weight_index.set_active("robot_control")

SCENE_PHRASES = [
    "what is that?",
    "zoom in",
    "is the path ahead clear?",
    "how far is the chair?",
    "is there an obstacle?",
    "anything blocking the way?",
    "did anything move?",
    "what is on the left?",
    "what moved?",
    "what do you see?",
]
for phrase in SCENE_PHRASES:
    kw = agent_router.keyword_route(phrase)
    check("keyword_route visual '%s'" % phrase,
          kw["use_vision"] is True and kw["index"] in ("vision_scene", "vision_overlay"), kw)
    dec = agent_router.apply_auto_index(phrase, dict(kw))
    check("apply_auto_index visual no-auto '%s'" % phrase,
          dec["use_vision"] is True and not dec.get("auto_created_index")
          and dec["index"] in ("vision_scene", "vision_overlay"), dec)

for cmd_phrase, expect_vis in [
    ("drive forward", False),
    ("turn left", False),
    ("stop the robot", False),
    ("drive forward if the path is clear", True),
]:
    kw = agent_router.keyword_route(cmd_phrase)
    check("robot command '%s'" % cmd_phrase,
          kw["index"] == "robot_control" and kw["use_vision"] is expect_vis, kw)


# ------------------------------------------------------------ 2. Empty locator / DRAWING_GBNF none()
check("DRAWING_GBNF allows none()", "none-call" in agent_router.DRAWING_GBNF and "not_found(" in agent_router.DRAWING_GBNF)
clean_n, ovs_n, clr_n = agent_router.parse_overlays_ex("none()")
check("parse_overlays_ex none() -> 0 overlays", ovs_n == [] and not clr_n and "don't see" in clean_n.lower(), (clean_n, ovs_n, clr_n))
clean_nf, ovs_nf, clr_nf = agent_router.parse_overlays_ex("not_found()")
check("parse_overlays_ex not_found() -> 0 overlays", ovs_nf == [] and not clr_nf and bool(clean_nf), (clean_nf, ovs_nf))


# ------------------------------------------------------------ 3. Consolidated vision_scene & real visual training
# 3a. Caption cleaning
check("clean_web_caption strips camera/date/ext",
      web_trainer.clean_web_caption("File:IMG_2048_2024-05-12_1920x1080_red_toolbox.jpg", "toolbox") == "red toolbox",
      web_trainer.clean_web_caption("File:IMG_2048_2024-05-12_1920x1080_red_toolbox.jpg", "toolbox"))
check("clean_web_caption falls back to topic on pure noise",
      web_trainer.clean_web_caption("DSC_0042.JPG", "stepper motor") == "stepper motor",
      web_trainer.clean_web_caption("DSC_0042.JPG", "stepper motor"))

# 3b. build_web_training_pairs: negative pairs & visual-first under 16-pair cap
fake_emb1 = os.path.join(TMP, "cam.emb.bin")
fake_emb2 = os.path.join(TMP, "web.emb.bin")
open(fake_emb1, "wb").write(bytes(128))
open(fake_emb2, "wb").write(bytes(128))
search_res = [
    {"title": "T%d" % i, "snippet": "Detailed snippet %d about stepper motors." % i} for i in range(4)
]
enc_imgs = [
    {"emb_path": fake_emb2, "caption": "DSC_9999_nema17_stepper.jpg", "source": "web_image"},
    {"emb_path": fake_emb1, "caption": "stepper motor", "source": "camera_crop"},
]
wpairs = web_trainer.build_web_training_pairs("stepper motor", search_res, encoded_images=enc_imgs)
check("web pairs capped at <= 16", len(wpairs) <= 16, len(wpairs))
check("camera_crop pair comes first", wpairs[0].get("source") == "camera_crop" and wpairs[0].get("image_emb") == fake_emb1, wpairs[0])
check("all visual pairs preserved (6 visual pairs for 2 images)",
      sum(1 for p in wpairs if p.get("image_emb")) == 6,
      sum(1 for p in wpairs if p.get("image_emb")))
check("balanced negative visual pairs present",
      any(p.get("source", "").endswith("_neg") and p["reply"].startswith("No,") for p in wpairs), wpairs[:6])

# 3c. Idle camera start_web_learn_job targets vision_scene & delayed 24h idle_learned marking
orig_submit = lora_trainer.submit_job
submitted_jobs = []


def _fake_submit(index_id, kind, runner, source=None):
    j = lora_trainer.new_job(index_id, kind, source=source)
    submitted_jobs.append((index_id, kind, source, j))
    return j, False, 0


lora_trainer.submit_job = _fake_submit
try:
    jres = web_trainer.start_web_learn_job("coffee mug", source="idle_camera", camera_jpeg=make_jpeg())
    check("idle_camera targets vision_scene", jres.get("ok") and jres.get("index") == "vision_scene", jres)
    check("camera_image_path saved on job", bool(submitted_jobs[-1][3].get("camera_image_path"))
          and os.path.isfile(submitted_jobs[-1][3]["camera_image_path"]))
finally:
    lora_trainer.submit_job = orig_submit

# Delayed 24h marking: failed run must NOT mark learned; successful run MUST mark learned
orig_ws = web_trainer.web_search
orig_fi = web_trainer.fetch_images
orig_rt = lora_trainer.run_training
try:
    web_trainer.web_search = lambda q, max_results=4: [{"title": q, "snippet": "Info about %s." % q}]
    web_trainer.fetch_images = lambda q, count=6, slug=None: {"images": []}
    lora_trainer.run_training = lambda idx, pairs=None, hparams=None, job=None, reason="": {"ok": False, "error": "boom"}
    web_trainer.run_web_learn("oscilloscope", target_index="vision_scene", mark_idle_learned=True)
    check("failed idle run does NOT mark idle_learned", "oscilloscope" not in web_trainer.load_idle_learned())

    lora_trainer.run_training = lambda idx, pairs=None, hparams=None, job=None, reason="": {"ok": True}
    web_trainer.run_web_learn("oscilloscope", target_index="vision_scene", mark_idle_learned=True)
    check("successful idle run DOES mark idle_learned", "oscilloscope" in web_trainer.load_idle_learned())
finally:
    web_trainer.web_search = orig_ws
    web_trainer.fetch_images = orig_fi
    lora_trainer.run_training = orig_rt

# 3d. Helper VLM calls pass base-weight lora request (scales 0)
seen_helper_loras = []
orig_lchat = agent_router.llama_chat
orig_lora_req = weight_index.lora_request_for
weight_index.lora_request_for = lambda idx: ([{"id": 0, "scale": 0.0}], None)
agent_router.llama_chat = lambda msgs, lora=None, **kw: (seen_helper_loras.append(lora) or "mug")
try:
    jpg = make_jpeg()
    web_trainer.describe_camera_objects(jpg)
    web_trainer.locate_camera_object(jpg)
    web_trainer.describe_zoomed_crop(jpg)
    check("all 3 helper calls pass base lora scales=0",
          len(seen_helper_loras) == 3 and all(x == [{"id": 0, "scale": 0.0}] for x in seen_helper_loras),
          seen_helper_loras)
finally:
    agent_router.llama_chat = orig_lchat
    weight_index.lora_request_for = orig_lora_req

# 3e. Review Queue attaches image_emb to EVERY saved visual pair
orig_emb_bin = lora_trainer.img_embed_binary
orig_mmproj = lora_trainer.mmproj_path
orig_enc = web_trainer.encode_image_embedding
orig_submit2 = lora_trainer.submit_job
lora_trainer.img_embed_binary = lambda: "/bin/true"
lora_trainer.mmproj_path = lambda: "/tmp/mmproj.gguf"
lora_trainer.submit_job = _fake_submit


def _fake_enc(path, out_path=None, timeout=120, job=None):
    out = path + ".emb.bin"
    open(out, "wb").write(bytes(64))
    return {"ok": True, "out": out, "n_tokens": 4, "n_embd": 4}


web_trainer.encode_image_embedding = _fake_enc
try:
    qres = review_queue.enqueue(make_jpeg(), local_guess="unknown")
    item = review_queue.get_item(qres["id"])
    rres, rcode = agent_server.review_train(item, "red caliper", illegible=False)
    check("review_train ok", rcode == 200 and rres.get("ok"), (rcode, rres))
    recs = weight_index.load_examples("vision_scene")
    rev_recs = [r for r in recs if r.get("review_item") == item["id"]]
    check("review_train attaches image_emb to ALL 3 pairs",
          len(rev_recs) == 3 and all(r.get("image_emb") and os.path.isfile(r["image_emb"]) for r in rev_recs),
          rev_recs)

    # 3f. Fix output attaches image_emb when image_jpeg is provided
    orig_cfp = agent_router._call_fix_provider
    orig_mat = lora_trainer.maybe_auto_train
    agent_router._call_fix_provider = lambda *a, **k: "That is a digital caliper."
    lora_trainer.maybe_auto_train = lambda idx: None
    try:
        fo = agent_router.fix_output("grok", "what is this?", "bad", index_id="vision_scene", image_jpeg=make_jpeg())
        check("fix_output ok", fo.get("ok"), fo)
        recs2 = weight_index.load_examples("vision_scene")
        fo_recs = [r for r in recs2 if r.get("source") == "grok_fix_output"]
        check("fix_output saved image_emb", bool(fo_recs) and bool(fo_recs[-1].get("image_emb")), fo_recs[-1:])
    finally:
        agent_router._call_fix_provider = orig_cfp
        lora_trainer.maybe_auto_train = orig_mat
finally:
    lora_trainer.img_embed_binary = orig_emb_bin
    lora_trainer.mmproj_path = orig_mmproj
    web_trainer.encode_image_embedding = orig_enc
    lora_trainer.submit_job = orig_submit2

# 3g. Custom classes: aspect ratio letterbox + high-confidence COCO guard
wide_jpg = make_jpeg(w=320, h=80, color=(20, 200, 20))
rows, sz = custom_classes._decode_rgb(wide_jpg)
check("custom_classes letterbox preserves gray top/bottom bars",
      rows is not None and rows[0][16] == (128, 128, 128) and rows[16][16][1] > 150,
      (rows[0][16] if rows else None, rows[16][16] if rows else None))

custom_classes.add_prototype("my_widget", make_jpeg(100, 100, (180, 40, 40)))
# Slightly different image so score is moderate (~0.80), shouldn't overwrite high-conf COCO 0.88
frame_jpg = make_jpeg(200, 200, (160, 60, 60))
orig_match = custom_classes.match_embedding
custom_classes.match_embedding = lambda emb, min_score=None, classes=None: {"label": "my_widget", "score": 0.82, "proto_count": 1}
try:
    relabeled = custom_classes.relabel_detections(frame_jpg, [
        {"label": "cup", "conf": 0.88, "box": [10, 10, 40, 40]},
        {"label": "bottle", "conf": 0.45, "box": [10, 10, 40, 40]},
    ])
    check("high-conf COCO (0.88) NOT overwritten by low-margin custom (0.82)",
          relabeled[0]["label"] == "cup" and not relabeled[0].get("custom_class"), relabeled[0])
    check("low-conf COCO (0.45) IS relabeled by custom (0.82)",
          relabeled[1]["label"] == "my_widget" and relabeled[1].get("custom_class"), relabeled[1])
finally:
    custom_classes.match_embedding = orig_match


# ------------------------------------------------------------ 4. System 1 SceneGraph & Persistent TRT Daemon
# 4a. SceneGraph tracker, velocity, approaching, events, free-space, motion, prompt_summary
sg = scene_graph.SceneGraph(max_missed=2)
t0 = 1000.0
sg.update([{"label": "chair", "conf": 0.85, "box": [40.0, 40.0, 15.0, 20.0]}], frame_jpeg=make_jpeg(160, 120, (30, 30, 30)), now=t0)
snap1 = sg.snapshot(now=t0)
check("SG frame 1 creates Track #1 + appeared event",
      snap1["track_count"] == 1 and snap1["tracks"][0]["track_id"] == 1
      and any(e["kind"] == "appeared" for e in snap1["recent_events"]), snap1)
check("SG ground-plane distance estimated", snap1["tracks"][0]["distance_m"] is not None, snap1["tracks"][0])

# Frame 2: chair grows larger & moves closer (approaching) + bright flash on left for motion detector
sg.update([{"label": "chair", "conf": 0.88, "box": [36.0, 44.0, 24.0, 38.0]}],
          frame_jpeg=make_jpeg(160, 120, (30, 30, 30), rect=([0, 0, 50, 120], (240, 240, 240))), now=t0 + 0.5)
snap2 = sg.snapshot(now=t0 + 0.5)
check("SG frame 2 keeps Track #1 ID", snap2["tracks"][0]["track_id"] == 1, snap2["tracks"])
check("SG detects approaching motion", snap2["tracks"][0]["motion_state"] == "approaching", snap2["tracks"][0])
check("SG detects left frame motion", snap2["motion"]["moving"] is True and "left" in snap2["motion"]["regions"], snap2["motion"])
check("SG corridor blocked when close obstacle in center",
      snap2["free_space"]["status"] in ("blocked", "caution"), snap2["free_space"])

# Prompt summary concise 3-8 lines
ps = sg.prompt_summary(now=t0 + 0.5)
check("SG prompt_summary concise & informative",
      "Track #1: chair" in ps and "Floor ahead:" in ps and 3 <= len(ps.splitlines()) <= 8, ps)

# Track disappears after max_missed frames
for k in range(4):
    sg.update([], now=t0 + 1.0 + k * 0.5)
snap_gone = sg.snapshot(now=t0 + 3.0)
check("SG emits disappeared event after misses",
      snap_gone["track_count"] == 0 and any(e["kind"] == "disappeared" for e in snap_gone["recent_events"]),
      snap_gone)

# 4b. Persistent tx1-detect --daemon protocol + pause + resume + fallback
ENG = os.path.join(DET, "yolov5n.engine")
open(ENG, "wb").write(b"ENGINE")
DAEMON_BIN = os.path.join(TMP, "fake-daemon-tx1-detect")
DLOG = os.path.join(TMP, "daemon_starts.log")
DAEMON_SRC = "\n".join([
    "#!/usr/bin/env python3",
    "import json, os, sys",
    "args = sys.argv[1:]",
    "if '--help' in args:",
    "    print('usage: tx1-detect --engine PATH (--image PATH | --daemon)')",
    "    sys.exit(0)",
    "with open(os.environ['DLOG'], 'a') as f:",
    "    f.write('start ' + ('daemon' if '--daemon' in args else 'oneshot') + '\\n')",
    "if '--daemon' in args:",
    "    sys.stdout.write(json.dumps({'ready': True}) + '\\n')",
    "    sys.stdout.flush()",
    "    for line in sys.stdin:",
    "        line = line.strip()",
    "        if not line: continue",
    "        if line == 'QUIT': break",
    "        sys.stdout.write(json.dumps({",
    "            'ok': True, 'width': 160, 'height': 120, 'elapsed_ms': 12.5,",
    "            'detections': [{'label': 'chair', 'class_id': 56, 'conf': 0.9, 'box': [35.0, 40.0, 20.0, 30.0]}],",
    "        }) + '\\n')",
    "        sys.stdout.flush()",
    "    sys.exit(0)",
    "print(json.dumps({'ok': True, 'width': 160, 'height': 120, 'elapsed_ms': 50.0, 'detections': []}))",
]) + "\n"
open(DAEMON_BIN, "w").write(DAEMON_SRC)
os.chmod(DAEMON_BIN, os.stat(DAEMON_BIN).st_mode | stat.S_IEXEC)
os.environ["DLOG"] = DLOG
os.environ["AGENT_TRT_BIN"] = DAEMON_BIN
os.environ["AGENT_TRT_ENGINE"] = ENG
trt_detector.reset_daemon_support()
trt_detector.stop_daemon()
try:
    r1 = trt_detector.detect_jpeg(make_jpeg())
    r2 = trt_detector.detect_jpeg(make_jpeg())
    starts = open(DLOG).read().splitlines()
    check("daemon serves 2 frames with only 1 process start",
          r1.get("ok") and r2.get("ok") and r1.get("daemon") and r2.get("daemon") and len(starts) == 1,
          (r1, r2, starts))
    check("daemon_status mode == daemon", trt_detector.daemon_status()["mode"] == "daemon", trt_detector.daemon_status())
    trt_detector.pause_daemon()
    check("pause_daemon stops process and sets mode == paused",
          trt_detector.daemon_status()["mode"] == "paused" and not trt_detector.daemon_status()["running"],
          trt_detector.daemon_status())
    trt_detector.resume_daemon()
    trt_detector.stop_daemon()
finally:
    trt_detector.stop_daemon()

# 4c. perception_tick pauses when training_busy()
orig_tb = lora_trainer.training_busy
lora_trainer.training_busy = lambda: True
try:
    check("perception_tick pauses during training",
          agent_server.perception_tick(grab_frame=lambda: make_jpeg()) == "training_paused")
finally:
    lora_trainer.training_busy = orig_tb

# 4d. GET /api/scene_graph returns live JSON
srv = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
port = srv.server_address[1]
th = threading.Thread(target=srv.serve_forever)
th.daemon = True
th.start()
try:
    agent_server.SCENE_GRAPH.update([{"label": "cup", "conf": 0.9, "box": [45, 50, 10, 15]}])
    sg_resp = json.loads(urllib.request.urlopen("http://127.0.0.1:%d/api/scene_graph" % port, timeout=5).read().decode("utf-8"))
    check("GET /api/scene_graph returns tracks & daemon",
          sg_resp.get("ok") and sg_resp.get("track_count") == 1 and "daemon" in sg_resp, sg_resp)
finally:
    srv.shutdown()
    srv.server_close()


# ------------------------------------------------------------ 5. Cleaner LoRA Training (Upgrade 3)
# 5a. Safe truncation preserves system prompt (sys_len) and image_pos
orig_tok = lora_trainer.tokenize
# Simple deterministic word tokenizer: 1 token per word
lora_trainer.tokenize = lambda text, base_url=None, timeout=30: [i + 10 for i in range(max(1, len(text.split())))]
try:
    # Make a long user prompt so len(ft) > max_tokens (40)
    long_prompt = " ".join(["word%d" % i for i in range(60)])
    sm_list = lora_trainer.build_samples("vision_scene", [
        {"prompt": long_prompt, "reply": "This is a concise answer about the camera view.", "image_emb": fake_emb1}
    ], max_tokens=110)
    check("build_samples safe truncation produces sample", len(sm_list) == 1, sm_list)
    sm = sm_list[0]
    check("safe truncation preserves system prompt prefix [0..sys_len)",
          sm["tokens"][:sm["sys_len"]] == [i + 10 for i in range(sm["sys_len"])],
          (sm["sys_len"], sm["tokens"][:10]))
    check("safe truncation keeps image_pos == sys_len", sm["image_pos"] == sm["sys_len"], sm)
    check("safe truncation keeps len(tokens) <= 110", len(sm["tokens"]) <= 110, len(sm["tokens"]))
finally:
    lora_trainer.tokenize = orig_tok

# 5b. Replay buffer mixes diverse older examples without duplicates
for i in range(6):
    weight_index.log_example("vision_scene", {
        "type": "web_learn_example",
        "prompt": "old_q_%d" % i,
        "ideal_reply": "old_a_%d" % i,
    })
new_p = [{"prompt": "new_q", "reply": "new_a"}]
mixed = lora_trainer.mix_replay_pairs("vision_scene", new_p, replay_max=4)
check("mix_replay_pairs adds up to 4 older examples",
      len(mixed) == 5 and mixed[0]["prompt"] == "new_q", [m["prompt"] for m in mixed])

# 5c. ensure_lora_loaded skips restart when already loaded & weights_changed=False
restarts = [0]
orig_rl = lora_trainer.restart_llama_server
orig_lp = lora_trainer._loaded_paths
dummy_lora = os.path.join(TMP, "vision_scene.gguf")
open(dummy_lora, "wb").write(b"GGUF")
lora_trainer.restart_llama_server = lambda timeout=240: (restarts.__setitem__(0, restarts[0] + 1) or {"ok": True, "restarted": True})
lora_trainer._loaded_paths = lambda: [dummy_lora]
try:
    r_skip = lora_trainer.ensure_lora_loaded(dummy_lora, weights_changed=False)
    check("ensure_lora_loaded skips restart when weights_changed=False",
          r_skip.get("ok") and r_skip.get("restarted") is False and restarts[0] == 0, (r_skip, restarts))
    r_chg = lora_trainer.ensure_lora_loaded(dummy_lora, weights_changed=True)
    check("ensure_lora_loaded restarts when weights_changed=True",
          r_chg.get("ok") and r_chg.get("restarted") is True and restarts[0] == 1, (r_chg, restarts))
    # Subsequent call with same mtime and weights_changed=None also skips
    r_same = lora_trainer.ensure_lora_loaded(dummy_lora)
    check("ensure_lora_loaded skips restart when mtime unchanged",
          r_same.get("ok") and r_same.get("restarted") is False and restarts[0] == 1, (r_same, restarts))
finally:
    lora_trainer.restart_llama_server = orig_rl
    lora_trainer._loaded_paths = orig_lp

# 5d. Compiled tx1-lora-train supports --accum (default 4) and --shuffle
local_trainer = os.path.join(HERE, "lora", "tx1-lora-train")
if os.path.isfile(local_trainer):
    p = subprocess.Popen([local_trainer, "--help"], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    out_h, err_h = p.communicate(timeout=5)
    htxt = ((out_h or b"") + b"\n" + (err_h or b"")).decode("utf-8", "replace")
    check("tx1-lora-train --help shows default accum 4 and --shuffle",
          "(default 4)" in htxt and "--shuffle" in htxt and "--no-shuffle" in htxt, htxt[:300])

# 5e. rebuild_native.sh syntax check
p_sh = subprocess.Popen(["bash", "-n", os.path.join(HERE, "rebuild_native.sh")],
                        stdout=subprocess.PIPE, stderr=subprocess.PIPE)
p_sh.communicate(timeout=5)
check("bash -n rebuild_native.sh", p_sh.returncode == 0)

print("\n%d passed, %d failed" % (PASS, FAIL))
sys.exit(1 if FAIL else 0)
