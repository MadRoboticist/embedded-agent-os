#!/usr/bin/env python3
"""Idle learning: a guess picks the subject, captions give the labels, a local test decides."""
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="idle_learning_")

import agent_router
import camera_set
import idle_learning as il
import lora_trainer
import training_sets
import web_trainer
import weight_index

RESULTS = [0, 0]


def check(name, ok, detail=""):
    RESULTS[0 if ok else 1] += 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


weight_index.ensure_index()
check("names", il.names("I see: a coffee mug, the wall, standing fans and a person.") == ["coffee mug", "standing fans"], il.names("I see: a coffee mug, the wall, standing fans and a person."))
check("no names when unsure", not il.names("I'm not sure") and not il.names("a blurry image") and not il.names(""))

# ---- the guess is local
CAMERA = b"THE CAMERA PICTURE"
looks, cloud = [], []
agent_router.llama_chat = lambda messages, **k: looks.append(k) or "coffee mug, helmet"
agent_router._call_fix_provider = lambda *a, **k: cloud.append(a) or "{}"
il.trt_detector.available = lambda: False
check("guess", il.guess(CAMERA) == "coffee mug" and len(looks) == 1)
il._write(studied={"coffee mug": time.time()})
check("not the same thing again", il.guess(CAMERA) == "helmet")
il._write(studied={"coffee mug": time.time(), "helmet": time.time()})
check("or nothing", il.guess(CAMERA) is None)
il._write(studied={})

# ---- first what he doesn't recognize
il.trt_detector.available = lambda: True
il.trt_detector.detect_jpeg = lambda j: {"detections": [{"label": "chair", "conf": 0.9, "box": [0, 0, 20, 20]}, {"label": "vase", "conf": 0.3, "box": [40, 40, 10, 10]}]}
il.zoom_crop.crop_jpeg_region = lambda j, x, y, w, h: (b"CROP %d" % x, None)
seen, says = [], {b"CROP 40": "oil lamp", CAMERA: "chairs, toolbox", b"CROP 25": "chair", b"DRIVE": "mailbox"}
real_look, il._look = il._look, lambda jpeg: seen.append(jpeg) or says[jpeg]
check("what the detector is unsure of comes first", il.guess(CAMERA) == "oil lamp" and seen == [b"CROP 40"], seen)
il._write(studied={"oil lamp": time.time()})
check("then what else he sees, without what it is sure of", il.guess(CAMERA) == "toolbox")
il._write(studied={"oil lamp": time.time(), "toolbox": time.time()})
check("then what he saw on his drives", il.guess(CAMERA, lambda: b"DRIVE") == "mailbox")
check("and last what the detector knows", il.guess(CAMERA, lambda: None) == "chair")
check("he stops looking when he is needed", il.guess(CAMERA, None, lambda: True) is None)
il._look = real_look
il.trt_detector.available = lambda: False
il._write(studied={})

# ---- pictures with captions
pages = {}
for n in range(9):
    pages[str(n)] = {"title": "File:Coffee mug %d.jpg" % n, "imageinfo": [{"mime": "image/jpeg", "thumburl": "http://x/mug%d.jpg" % n, "extmetadata": {}}]}
pages["9"] = {"title": "File:Kitchen.jpg", "imageinfo": [{"mime": "image/jpeg", "thumburl": "http://x/kitchen.jpg", "extmetadata": {"ImageDescription": {"value": "A kitchen"}}}]}
web = lambda url, **k: json.dumps({"query": {"pages": pages}}).encode() if "api.php" in url else url.encode() * 40
web_trainer._http_get = web
a = web_trainer.fetch_images("one", count=2, slug="same")["images"]
pages_kept, pages = pages, {"1": pages["9"]}
web_trainer.fetch_images("two", count=2, slug="same")
pages = pages_kept
check("another search keeps earlier pictures as they were", all(open(p["path"], "rb").read() == p["url"].encode() * 40 for p in a))
check("a caption that mentions it rules out that 'no' answer", web_trainer._pick_distractor("An elephant and airplanes", 0) == "giraffe")

camera_set.start(lambda: CAMERA)
batches, knows = [], [False]
LORA = lora_trainer.lora_path_for(il.INDEX)
os.makedirs(os.path.dirname(LORA), exist_ok=True)


def train(index, pairs=None, job=None, reason="", check=None):
    batches.append(pairs)
    why = check("new") if check else ""
    if why:
        return {"ok": False, "rejected": True, "error": "new LoRA rejected: %s" % why, "undecided": isinstance(why, judge.Undecided)}
    if os.path.exists(LORA):
        os.replace(LORA, LORA + ".bak")
    with open(LORA, "w") as f:
        f.write("round %d" % len(batches))
    os.utime(LORA, (1000 + len(batches),) * 2)
    return {"ok": True}


import judge
SURE = {"now": .4, "new": .4}
judge.plan = lambda index, tests: {"tests": tests}
judge.odds = lambda p, adapter, job=None: [dict((c, s if c == t["right"] else (1 - s) / (len(t["choices"]) - 1)) for c in t["choices"]) for t in p["tests"] for s in [SURE["new" if adapter == "new" else "now"]]]
lora_trainer.embed_pictures = lambda pairs, job=None: [dict(p, image_emb=p["image_path"]) for p in pairs]
lora_trainer.rebuild_if_changed = lambda job: None
lora_trainer.run_training = train
lora_trainer.ensure_lora_loaded = lambda *a, **k: {"ok": True}


def go(subject, better):
    SURE["new"] = .9 if better else .2
    job = il.start(subject)
    end = time.time() + 10
    while job.get("state") not in ("done", "failed", "canceled") and time.time() < end:
        time.sleep(0.02)
    return job


job = go("coffee mug", True)
check("learned and kept", job["state"] == "done" and "in use" in job["message"] and open(LORA).read() == "round 1", job)
rows = weight_index.load_examples(il.INDEX)
used = set(p["image_path"] for p in batches[0])
check("only from captioned pictures", len(used) == 7 and all("mug" in open(p, "rb").read().decode() for p in used), used)
check("never from his camera", not [1 for d, _, fs in os.walk(ROOT) for f in fs if CAMERA in open(os.path.join(d, f), "rb").read()])
tests = il._read()["tests"]
check("test pictures are not trained on", len(tests) == 2 and not set(t["path"] for t in tests) & used)
check("the lessons are recorded for later training", len([r for r in rows if r.get("source") == "web_caption"]) == 21 and len(lora_trainer.training_pairs(il.INDEX)) >= 21)
check("no tokens", not cloud)
job = go("coffee mug", False)
check("worse, so not kept", "not kept" in job["message"] and open(LORA).read() == "round 1", (job["message"], open(LORA).read()))
check("nothing is recorded twice", len(weight_index.load_examples(il.INDEX)) == len(rows))
job = go("helmet", True)
check("too few labeled pictures: no training", job["state"] == "failed" and len(batches) == 2 and "too few" in il.last()["text"], job)
check("not looked for again soon", "helmet" in il._read()["studied"])
SURE["now"] = .95
job = il.start("coffee mug")
end = time.time() + 10
while job.get("state") not in ("done", "failed", "canceled") and time.time() < end:
    time.sleep(0.02)
check("what he knows already is not trained on", job["state"] == "done" and "right already" in job["message"] and len(batches) == 2, job)
SURE["now"] = .4

# a folder that an earlier version made as root doesn't stop him
makedirs = os.makedirs


def refuse(path, *a, **k):
    if "/web_images/" in path:
        raise PermissionError(13, "Permission denied", path)
    return makedirs(path, *a, **k)


web_trainer.os.makedirs = refuse
got = web_trainer.fetch_images("one", count=2, slug="other")
web_trainer.os.makedirs = makedirs
check("a folder he may not write to is replaced", got["ok"] and "/web_images_2/other/" in got["images"][0]["path"], got)

il._write(testing={"had": os.path.getmtime(LORA)})
train(il.INDEX, [])
il.undo_untested()
check("power lost during the test: back to the tested one", open(LORA).read() == "round 1")
il._write(testing={"had": os.path.getmtime(LORA)})
il.undo_untested()
check("power lost before it was replaced: nothing changes", open(LORA).read() == "round 1")
print("RESULT %d passed, %d failed" % tuple(RESULTS))
sys.exit(1 if RESULTS[1] else 0)
