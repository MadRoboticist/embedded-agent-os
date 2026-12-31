#!/usr/bin/env python3
"""Pause and Resume, and training that waits while a person uses him.

Builds the real tx1-lora-train and trains a tiny random model with it. Needs g++, no GPU.
"""
import hashlib
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import time

AGAIN = len(sys.argv) > 2         # this file started itself, see below
TMP = sys.argv[2] if AGAIN else tempfile.mkdtemp(prefix="pause-")
os.environ.update(AGENT_WEIGHTS_ROOT=TMP, AGENT_TRAIN_THREADS="1")        # several add up in another order each time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PASS = FAIL = 0


def check(name, cond, detail=""):
    global PASS, FAIL
    if cond:
        PASS += 1
        print("PASS", name)
    else:
        FAIL += 1
        print("FAIL", name, detail)


def wait(test, timeout):
    end = time.time() + timeout
    while time.time() < end:
        if test():
            return True
        time.sleep(0.01)
    return False


def write_model(path, embd=128, ff=256, heads=4, layers=4, vocab=512):
    def s(t):
        return struct.pack("<Q", len(t)) + t.encode()
    kv = s("general.architecture") + struct.pack("<I", 8) + s("llama")
    ints = (("block_count", layers), ("embedding_length", embd), ("feed_forward_length", ff),
            ("attention.head_count", heads), ("attention.head_count_kv", heads))
    for k, v in ints:
        kv += s("llama." + k) + struct.pack("<II", 4, v)
    t = [("token_embd.weight", (embd, vocab)), ("output_norm.weight", (embd,))]
    for i in range(layers):
        for n, d in (("attn_norm", (embd,)), ("ffn_norm", (embd,)), ("attn_q", (embd, embd)), ("attn_k", (embd, embd)),
                     ("attn_v", (embd, embd)), ("attn_output", (embd, embd)), ("ffn_gate", (embd, ff)),
                     ("ffn_up", (embd, ff)), ("ffn_down", (ff, embd))):
            t.append(("blk.%d.%s.weight" % (i, n), d))
    rnd = random.Random(1)
    info, data = b"", b""
    for name, dims in t:
        n = 1
        for d in dims:
            n *= d
        info += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        info += struct.pack("<IQ", 0, len(data))
        data += struct.pack("<%df" % n, *([1.0] * n if len(dims) == 1 else [rnd.gauss(0, 0.05) for _ in range(n)]))
        data += b"\0" * (-len(data) % 32)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(t), 1 + len(ints)) + kv + info
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


# Not named tx1-lora-train: other tests stop every process with that name.
BIN = os.path.join(TMP, "trainer-under-test")
if not AGAIN:
    subprocess.check_call(["g++", "-O3", "-std=c++11", "-fopenmp", "-pthread", "-o", BIN,
                           os.path.join(HERE, "lora", "tx1_lora_train.cpp")])
MODEL = os.path.join(TMP, "m.gguf")
if not AGAIN:
    write_model(MODEL)
rnd = random.Random(2)
SAMPLE_LIST = [{"tokens": [rnd.randrange(512) for _ in range(48)], "loss_from": 8} for _ in range(10)]


def step_of(out):
    try:
        with open(out + ".json") as f:
            return json.load(f)["step"]
    except (OSError, IOError, ValueError):
        return 0


# ---- through the agent
import lora_trainer
import motion_priority

TRAIN = os.path.join(TMP, "training")
STEPS = 200
lora_trainer.trainer_binary = lambda: BIN
lora_trainer.base_model_path = lambda: MODEL
lora_trainer.build_samples = lambda *a, **k: SAMPLE_LIST
lora_trainer.ensure_lora_loaded = lambda path: {"ok": True}
lora_trainer._loaded_paths = lambda: []
lora_trainer.scale_optimizer_steps = lambda raw, n, a, **k: STEPS
real_popen, started = subprocess.Popen, []


def popen(cmd, **kw):
    proc = real_popen(cmd, **kw)
    if "--steps" in cmd:
        started.append(proc)
    return proc


lora_trainer.subprocess.Popen = popen
result = {}


def runner(job):
    res = lora_trainer.run_training("general", pairs=[{"prompt": "a", "reply": "b"}], hparams={"steps": STEPS}, job=job)
    result.clear()
    result.update(res)
    if not res.get("canceled"):
        lora_trainer._finish_train_result(job, res, "done", "failed")


prog = os.path.join(TRAIN, "general_progress")
progress = lambda: step_of(prog)
gone = lambda: started and started[-1].poll() is not None
states = lambda: [n for n in os.listdir(TRAIN) if n.endswith("_state.bin")]
busy = lambda: lora_trainer._RUNNING_JOB[0]


if AGAIN and sys.argv[1] == "first":         # he is paused in the middle, then the agent ends, as for an update
    lora_trainer.submit_job("general", "fix_model", runner)
    wait(lambda: progress() >= 30, 30)
    lora_trainer.pause_training()
    wait(gone, 5)
    wait(lambda: lora_trainer.job_status().get("step") == progress(), 3)
    lora_trainer.prepare_shutdown_persist()
    lora_trainer.cancel_all_processes()
    wait(lambda: busy() is None, 5)
    print(progress())
    sys.stdout.flush()
    os._exit(0)
if AGAIN:                                   # and he starts again
    lora_trainer.register_job_rebuilder("fix_model", lambda spec: runner)
    lora_trainer.restore_persisted_queue()
    lora_trainer.resume_pending_queue()
    time.sleep(1.5)
    j = lora_trainer.job_status()
    print(json.dumps([lora_trainer.paused(), len(started), j.get("step"), j.get("was_running")]))
    os.path.exists(prog + ".json") and os.remove(prog + ".json")
    lora_trainer.resume_training()
    first = wait(progress, 20) and progress()
    wait(lambda: result, 60)
    print(json.dumps([first, result.get("steps"), hashlib.md5(open(lora_trainer.current_lora("general"), "rb").read()).hexdigest()]))
    sys.stdout.flush()
    os._exit(0)

lora_trainer.pause_training()
job, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
time.sleep(1.2)
check("paused with nothing to do: what is queued later waits, too", lora_trainer.paused() and job["state"] == "queued" and not started)
lora_trainer.remove_job(job["job_id"])
lora_trainer.resume_training()

# ---- a person pauses
job, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
check("training runs", wait(lambda: progress() >= 30, 30))
t0 = time.time()
check("it pauses", lora_trainer.pause_training()["ok"])
check("the process is gone at once", wait(gone, 1) and time.time() - t0 < 4, time.time() - t0)
at = progress()
later, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
time.sleep(1.5)
check("nothing trains", len(started) == 1 and progress() == at and job["state"] == "running" and later["state"] == "queued", (job["state"], later["state"]))
check("he says where he stopped", "after step" in job["message"], job["message"])
a = lora_trainer.job_status()["elapsed_s"]
check("a pause is no training that needs the TX1", lora_trainer.training_busy() and not lora_trainer.working())
time.sleep(1.2)
check("the time stands still", lora_trainer.job_status()["elapsed_s"] == a)
motion_priority.use_over()
time.sleep(0.5)
check("only a person ends it", lora_trainer.paused() and len(started) == 1)
lora_trainer.resume_training()
check("it goes on", wait(lambda: len(started) == 2, 3))
check("after the last step", wait(lambda: progress() > at, 20) and "Paused" not in job["message"], (at, progress()))
lora_trainer.remove_job(later["job_id"])
check("and finishes", wait(lambda: job["state"] == "done", 60) and result.get("steps") == STEPS, result)
whole = open(lora_trainer.current_lora("general"), "rb").read()
check("nothing is left behind", not states(), states())

# ---- canceling while paused
n = len(started)
job, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
wait(lambda: len(started) == n + 1, 10)
lora_trainer.pause_training()
lora_trainer.cancel_active_training()
check("canceled while paused", wait(lambda: busy() is None and job["state"] == "canceled", 5) and not states(), (job["state"], states()))
check("he stays paused", lora_trainer.paused() and os.path.exists(lora_trainer.PAUSE_FILE))
lora_trainer.resume_training()
check("until Resume", not lora_trainer.paused() and not os.path.exists(lora_trainer.PAUSE_FILE))

# ---- a person uses him
motion_priority.USE_S = 1.0
n = len(started)
motion_priority.start(lambda: False, lambda: False)
job, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
wait(lambda: len(started) == n + 1 and progress() > 5, 10)
motion_priority.note_use()
check("training stops when he is used", wait(gone, 1.5))
at = progress()
check("and says so", wait(lambda: job["message"] == motion_priority.USE_MESSAGE, 1), job["message"])
check("it goes on by itself, after the last step", wait(lambda: len(started) == n + 2 and progress() > at, 6), (at, progress()))
motion_priority.USE_S = 60.0
motion_priority.note_use()
wait(gone, 2)
lora_trainer.pause_training()
lora_trainer.resume_training()
check("a person can end the wait", wait(lambda: len(started) == n + 3, 3))
motion_priority.ANSWERS[0] = lambda: True
check("a long answer counts, too", wait(gone, 2))
motion_priority.ANSWERS[0] = lambda: False
lora_trainer.cancel_active_training()
wait(lambda: busy() is None, 5)
motion_priority.stop()

# ---- paused, then he is restarted, as for an update
root = os.path.join(TMP, "second")
os.makedirs(root)
for n in (BIN, MODEL):
    shutil.copy2(n, root)
run = lambda what: subprocess.check_output([sys.executable, os.path.abspath(__file__), what, root]).decode().strip().split("\n")
at = int(run("first")[-1])
check("he ended in the middle", 30 <= at < STEPS, at)
said = run("again")
check("he is still paused after it, and knows the step", json.loads(said[-2]) == [True, 0, at, True], said)
first, steps, md5 = json.loads(said[-1])
check("Resume goes on after that step", first and first > at and steps == STEPS, said)
check("and the result is the same as without a break", md5 == hashlib.md5(whole).hexdigest())
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
