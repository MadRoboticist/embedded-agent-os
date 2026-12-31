#!/usr/bin/env python3
"""Train now and Queue for training under an answer in the chat."""
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import urllib.request

TMP = tempfile.mkdtemp(prefix="chattrain_")
os.environ.update(HOME=TMP, AGENT_WEIGHTS_ROOT=os.path.join(TMP, "weights"), LLAMA_URL="http://127.0.0.1:9")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import agent_router
import agent_server
import conversation_store
import motion_priority
import practice
import lookups
import lora_trainer
import weight_index

FAILS = []


def check(name, cond, detail=""):
    print("ok   " if cond else "FAIL ", name, "" if cond else detail)
    if not cond:
        FAILS.append(name)


SAYS, READ = ["Apple."], []


def chat(messages, **how):
    READ[:] = messages
    if isinstance(SAYS[0], Exception):
        raise SAYS[0]
    return SAYS[0]


agent_router.llama_chat = chat
agent_router.llama_context_size = lambda: 4096
weight_index.apply_index_weights = lambda i: {}
weight_index.lora_request_for = lambda i: ([], "")
weight_index.llama_state = lambda *a: None
lookups._load()["web"] = False
agent_server.VISION = None
motion_priority.USE_S = 0             # the last part is about that
server = agent_server.ThreadingHTTPServer(("127.0.0.1", 0), agent_server.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()


def post(path, **body):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (server.server_address[1], path), json.dumps(body).encode("utf-8"), {"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=20).read().decode("utf-8"))


def ask(q, says):
    SAYS[0] = says
    return post("/api/chat", message=q)


def read():
    """What stood before the question, without the system prompt and the examples."""
    return [m["content"] for m in READ[1:-1]]



# ---- a stand-in for the trainer: how badly he knows each question, and what a training does to it
know, trained, better, step = {}, [], [3.0], threading.Event()
step.set()


def measure(index, pairs, adapter, job=None):
    return [know.get(p["prompt"], 3.0) - (better[0] if adapter == "new" and p["prompt"] in trained[-1] else 0) for p in pairs]


def run_training(index, pairs=None, job=None, reason="", check=None, **kw):
    trained.append([p["prompt"] for p in pairs])
    while not step.wait(0.05):
        if lora_trainer.stop_requested(job):
            return lora_trainer._canceled_result(index)
    why = check("new")
    if why:
        return {"ok": False, "rejected": True, "error": "new LoRA rejected: %s" % why}
    for p in trained[-1]:
        know[p] = know.get(p, 3.0) - better[0]
    return {"ok": True, "index": index, "lora_path": "/new.gguf"}


lora_trainer.measure, lora_trainer.run_training = measure, run_training
lora_trainer.rebuild_if_changed = lambda *a, **k: None
lora_trainer.embed_pictures = lambda pairs, job=None: pairs
lora_trainer.trainer_binary = lambda: "/bin/true"


def wait(test, s=8):
    end = time.time() + s
    while time.time() < end:
        if test():
            return True
        time.sleep(0.05)
    return False


def corrected(q, wrong, right):
    r = ask(q, wrong)
    post("/api/feedback", type="correction", correction=right, prompt=q, response=wrong, index=r["index"], message_id=r["assistant_message_id"], conversation_id=r["conversation_id"])
    return r["assistant_message_id"]


train = lambda mid, now=False: post("/api/train/lesson", message_id=mid, conversation_id=conversation_store.active_id(), now=now)
result = lambda mid: next(m for m in conversation_store.get()["messages"] if m["id"] == mid).get("trained") or {}

a = corrected("What color is an apple", "Apple.", "Red.")
r = train(a, True)
check("Train now trains on this lesson", r["ok"] and wait(lambda: result(a)) and trained == [["What color is an apple"]], (r, trained))
check("and the chat says that the weights were kept, and that he knows it", result(a)["known"] and "were kept and are in use. He knows this answer now" in result(a)["text"], result(a))
trained[:] = []
train(a, True)
check("what he knows isn't trained again, and it says so", wait(lambda: "knows this already" in result(a).get("text", "")) and not trained, result(a))

better[0] = -1.0
b = corrected("What color is snow", "Snow.", "White.")
train(b)
check("a training that made it worse: not kept, and why", wait(lambda: result(b)) and "were not kept: he did not get better" in result(b)["text"] and not result(b)["known"], result(b))
better[0] = 1.0
c = corrected("What color is coal", "Coal.", "Black.")
train(c)
check("better, but not sure yet", wait(lambda: result(c)) and "isn't sure of this answer yet" in result(c)["text"], result(c))

# ---- the order
better[0] = 3.0
motion_priority._HELD.set()
d, e, f = [corrected("What color is %s" % w, w, "Blue.") for w in ("the sea", "ice", "a plum")]
for mid in (d, e):
    train(mid)
train(d)
queue = lambda: [j.get("message_id") for j in lora_trainer.scheduler_snapshot()[1]]
check("while he drives it waits, each one once", queue() == [d, e] and not lora_trainer.scheduler_snapshot()[0], queue())
check("the chat says so", "neither drives" in practice.waiting()[d] and "1 before it" in practice.waiting()[e], practice.waiting())
train(f, True)
check("Train now goes first", queue() == [f, d, e], queue())
train(e, True)
check("also one that was queued already", queue() == [e, f, d], queue())
specs = [s for s in lora_trainer._pending_specs_locked() if s["kind"] == "lesson"]
check("they survive a restart", sorted(s["message_id"] for s in specs) == sorted([d, e, f]), specs)
check("with their lesson", all(s["prompt"] and s["reply"] and s["conversation_id"] and lora_trainer.rebuild_persisted_job(s) for s in specs), specs)
trained[:] = []
step.clear()
motion_priority._HELD.clear()
check("he starts with it when he stands", wait(lambda: trained and practice.waiting().get(e, "").startswith("Training on this now")), practice.waiting())
g = corrected("What color is a frog", "Frog.", "Green.")
train(g, True)
check("Train now doesn't stop one that runs", queue()[0] == g and len(trained) == 1, queue())
job, _, _ = lora_trainer.submit_job("general", "fix_model", lambda j: lora_trainer.update_job(j, state="done"), source="t")
check("a training set of an API goes first, and the lesson goes on after it", wait(lambda: job["state"] == "done") and wait(lambda: e in queue() or len(trained) > 1), queue())
step.set()
check("then all are done", wait(lambda: all(result(m) for m in (d, e, f, g))) and not practice.waiting(), practice.waiting())

# ---- what can't be trained
h = ask("What color is a lemon", "Lemon.")["assistant_message_id"]
check("an answer that nobody rated", not train(h)["ok"] and "Rate it Good" in train(h)["error"], train(h))
post("/api/feedback", type="good", prompt="What color is a lemon", response="Lemon.", index="general", message_id=h, conversation_id=conversation_store.active_id())
check("rated Good it can be", train(h)["ok"] and wait(lambda: result(h)))
step.clear()
k = corrected("What color is a crow", "Crow.", "Black.")
train(k)
wait(lambda: "now" in practice.waiting().get(k, ""))
post("/api/train/cancel")
check("canceled: the chat says that nothing changed", wait(lambda: result(k)) and "was stopped" in result(k)["text"], result(k))
post("/api/feedback", type="correction", correction="Dark.", prompt="What color is a crow", response="Crow.", index="general", message_id=k, conversation_id=conversation_store.active_id())
check("a new right answer starts anew", not result(k), result(k))
step.set()

# ---- while a person uses him, and paused
motion_priority.USE_S = 90.0
m = corrected("What color is a rose", "Rose.", "Red.")
ask("What color is a pea", "Pea.")
trained[:] = []
train(m)
time.sleep(1.3)
check("just used: what is queued waits, and the chat says why", not trained and "haven't used him" in practice.waiting().get(m, ""), practice.waiting())
train(m, True)
check("Train now doesn't wait", wait(lambda: result(m)) and trained, practice.waiting())
post("/api/train/pause", on=True)
n = corrected("What color is a brick", "Brick.", "Brown.")
trained[:] = []
train(n, True)
time.sleep(1.3)
check("paused: Train now waits, too, and the chat says for what", not trained and "paused" in practice.waiting().get(n, "") and "Resume training" in practice.waiting()[n], practice.waiting())
post("/api/train/pause", on=False)
check("Resume starts it", wait(lambda: result(n)) and trained, practice.waiting())
lora_trainer.trainer_binary = lambda: None
check("without the trainer it says what to do", "setup_lora_trainer" in train(k)["error"])

server.shutdown()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d failed" % len(FAILS))
os._exit(1 if FAILS else 0)
