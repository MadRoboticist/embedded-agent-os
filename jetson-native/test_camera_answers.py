#!/usr/bin/env python3
"""Camera answers come from the picture: old answers are not sent along, and training keeps each
answer together with the picture it was about."""
import json
import os
import sys
import tempfile
import threading
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.environ["AGENT_WEIGHTS_ROOT"] = tempfile.mkdtemp(prefix="camera_answers_")
os.environ["AGENT_TEST_NO_EXIT"] = "1"
os.environ["LLAMA_CTX"] = "4096"

import weight_index
import agent_router
import agent_server
import lora_trainer
import web_trainer

RESULTS = [0, 0]


def check(name, ok, detail=""):
    RESULTS[0 if ok else 1] += 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


weight_index.ensure_index()
SENT = []
agent_router.llama_chat = lambda messages, **kw: SENT.append(messages) or "A helmet on a table."
OLD = [{"role": r, "text": t} for _ in range(60) for r, t in (("user", "What do you see"), ("assistant", "A computer screen and two speakers."))]
JPEG = b"\xff\xd8\xffLIVE"


def ask(text, index="vision_scene", vision=True):
    agent_router.execute(text, index, vision, history=OLD, image_jpeg=JPEG, vlm_mode=True)
    return json.dumps(SENT[-1])


weight_index.record_example("vision_scene", {"type": "correction", "prompt": "What do you see", "correction": "A red speaker."})
weight_index.record_example("vision_overlay", {"type": "correction", "prompt": "box the cup", "correction": "draw_box(1, 2, 3, 4)"})
got = ask("What do you see")
check("only the picture and the question", len(SENT[-1]) == 2 and "speaker" not in got and "image_url" in got, got[:300])
ask("what color is it?")
check("a follow-up gets the exchange before it", len(SENT[-1]) == 4)
check("drawing keeps its examples", "draw_box(1, 2, 3, 4)" in ask("draw a box around the cup", "vision_overlay"))
ask("tell me a joke", "general", False)
check("ordinary chat gets the last two exchanges", 5 <= len(SENT[-1]) <= 6 + 6, len(SENT[-1]))


class Vision(object):
    def __init__(self):
        self.img = b"\xff\xd8\xffHELMET"

    def get_latest_detections(self):
        return {"detections": [], "status": "ok"}

    def get_latest_raw_jpeg(self, max_width=0, quality=0):
        return self.img


agent_server.VISION = vision = Vision()
agent_router.VLM_MODE = True
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()


def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (server.server_address[1], path), json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return json.loads(r.read().decode())


pairs = lambda: lora_trainer.training_pairs("vision_scene")
check("a description without its picture is not trained on", pairs() == [], pairs())
res = post("/api/chat", {"message": "What do you see"})
mid = res["assistant_message_id"]
vision.img = b"\xff\xd8\xffKITCHEN"        # he has moved on
about = {"prompt": "What do you see", "response": res["reply"], "index": "vision_scene", "message_id": mid, "conversation_id": res["conversation_id"]}
post("/api/feedback", dict(about, type="good"))
p = pairs()
check("Good trains on the picture he answered about", len(p) == 1 and open(p[0]["image_path"], "rb").read() == b"\xff\xd8\xffHELMET", p)

seen = []
agent_router.supervised_fix = lambda *a, **kw: seen.append(kw["image_jpeg"]) or {"ok": True, "reply": "x"}
post("/api/fix", dict(about, mode="output", provider="grok"))
check("Fix looks at that picture too", seen == [b"\xff\xd8\xffHELMET"], seen)
r = post("/api/fix", dict(about, mode="output", provider="grok", message_id="../../etc/passwd"))
check("without its picture nothing is sent, least of all the picture of now", len(seen) == 1, seen)

check("without the encoder nothing changes", lora_trainer.embed_pictures(p) == p)
lora_trainer.img_embed_binary = lora_trainer.mmproj_path = lambda: "x"
runs = []


def encode(path, out_path=None, timeout=0, job=None):
    runs.append(path)
    if "bad" in path:
        return {"ok": False, "error": "no"}
    with open(out_path, "wb") as f:
        f.write(b"1234")
    return {"ok": True, "out": out_path}


web_trainer.encode_image_embedding = encode
done = lora_trainer.embed_pictures(p + p + [{"prompt": "a", "reply": "b", "image_path": "/bad.jpg"}, {"prompt": "t", "reply": "u"}])
check("pictures are encoded once, failures left out, text kept", len(runs) == 2 and [bool(d.get("image_emb")) for d in done] == [True, True, False], (runs, done))
check("and found again next time", pairs()[0].get("image_emb") == done[0]["image_emb"])

for i in range(agent_server.FRAMES_MAX + 5):
    agent_server.keep_frame("m%d" % i, b"x")
check("old pictures are cleared", len(os.listdir(agent_server.FRAMES_DIR)) == agent_server.FRAMES_MAX)
print("RESULT %d passed, %d failed" % tuple(RESULTS))
os._exit(1 if RESULTS[1] else 0)
