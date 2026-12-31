#!/usr/bin/env python3
"""Training that is stopped for motion must free everything and continue exactly where it was.

Builds the real tx1-lora-train and trains a tiny random model with it. Needs g++, no GPU.
"""
import json
import os
import random
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

TMP = tempfile.mkdtemp(prefix="trainer-stop-")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP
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
subprocess.check_call(["g++", "-O3", "-std=c++11", "-fopenmp", "-pthread", "-o", BIN,
                       os.path.join(HERE, "lora", "tx1_lora_train.cpp")])
MODEL, SAMPLES, STATE = (os.path.join(TMP, n) for n in ("m.gguf", "s.json", "state.bin"))
write_model(MODEL)
rnd = random.Random(2)
SAMPLE_LIST = [{"tokens": [rnd.randrange(512) for _ in range(48)], "loss_from": 8} for _ in range(10)]
with open(SAMPLES, "w") as f:
    json.dump({"samples": SAMPLE_LIST}, f)


def start(out, steps=60, **kw):
    cmd = [BIN, "--model", MODEL, "--samples", SAMPLES, "--out", out, "--steps", str(steps), "--threads", "1",
           "--accum", "4", "--lr", "0.001", "--progress", out + ".json"]
    for k, v in kw.items():
        cmd += ["--" + k, str(v)]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def step_of(out):
    try:
        with open(out + ".json") as f:
            return json.load(f)["step"]
    except (OSError, IOError, ValueError):
        return 0


# ---- the trainer alone
whole, parts = os.path.join(TMP, "whole.gguf"), os.path.join(TMP, "parts.gguf")
t0 = time.time()
p = start(whole)
ref = json.loads(p.communicate()[0].decode())
full_s = time.time() - t0
stops, slowest = [], 0.0
while True:
    target = step_of(parts) + 13
    p = start(parts, state=STATE)
    if not wait(lambda: step_of(parts) >= target or p.poll() is not None, 60) or p.poll() is not None:
        break
    t0 = time.time()
    p.terminate()
    p.wait()
    slowest = max(slowest, time.time() - t0)
    stops.append((p.returncode, step_of(parts)))
got = json.loads(p.communicate()[0].decode())
check("stops several times and saves", len(stops) >= 3 and all(c == 75 for c, _ in stops), stops)
check("stops fast", slowest < 0.5, slowest)
check("result is identical to an uninterrupted run", open(whole, "rb").read() == open(parts, "rb").read())
check("losses are too", (got["loss_start"], got["loss_end"]) == (ref["loss_start"], ref["loss_end"]), (got, ref))
check("the model learned something", got["loss_end"] < got["loss_start"], got)
out = os.path.join(TMP, "x.gguf")
p = start(out, state=STATE, seed=5, lr=0.002)
p.communicate()
check("a state from other settings is ignored", p.returncode == 0 and step_of(out) == 60)
with open(STATE, "r+b") as f:
    f.truncate(5000)
os.remove(parts)
p = start(parts, state=STATE)
p.communicate()
check("a damaged state is ignored", p.returncode == 0 and open(whole, "rb").read() == open(parts, "rb").read())

# ---- through the agent
import lora_trainer
import motion_priority

lora_trainer.trainer_binary = lambda: BIN
lora_trainer.base_model_path = lambda: MODEL
lora_trainer.build_samples = lambda *a, **k: SAMPLE_LIST
lora_trainer.ensure_lora_loaded = lambda path: {"ok": True}
lora_trainer._loaded_paths = lambda: []
real_popen, started = subprocess.Popen, []


def popen(cmd, **kw):
    proc = real_popen(cmd, **kw)
    if "--steps" in cmd:
        started.append(proc)
    return proc


lora_trainer.subprocess.Popen = popen
moving = [False]
motion_priority.HOLD_S = motion_priority.USE_S = 0.5
motion_priority.start(lambda: moving[0])
STEPS = max(100, min(1000, int(60 * 6 / full_s)))      # about 6 s of training
result = {}


def runner(job):
    res = lora_trainer.run_training("general", pairs=[{"prompt": "a", "reply": "b"}], hparams={"steps": STEPS}, job=job)
    result.update(res)
    lora_trainer._finish_train_result(job, res, "done", "failed")


lora_trainer.scale_optimizer_steps = lambda raw, n, a, **k: STEPS
prog = os.path.join(TMP, "training", "general_progress")
progress = lambda: step_of(prog)
job, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
at = []
for n in (1, 2):
    check("training runs (%d)" % n, wait(lambda: len(started) == n and progress() >= 20 * n, 30), (len(started), progress()))
    t0 = time.time()
    moving[0] = True
    check("motion ends the process (%d)" % n, wait(lambda: started[-1].poll() is not None, 1.0), time.time() - t0)
    check("its memory is gone (%d)" % n, not os.path.exists("/proc/%d" % started[-1].pid))
    at.append(progress())
    time.sleep(1.5)
    check("nothing trains during motion (%d)" % n, len(started) == n and progress() == at[-1])
    check("the job says why (%d)" % n, job["state"] == "running" and job["message"] == motion_priority.MESSAGE, job["message"])
    moving[0] = False
check("training starts again", wait(lambda: len(started) == 3, 4))
check("it did not start over", wait(lambda: progress() != at[-1], 10) and progress() > at[-1], (at, progress()))
check("the job finishes", wait(lambda: job["state"] == "done", 60) and result.get("ok"), result)
check("all steps ran", result.get("steps") == STEPS and progress() == STEPS, (result.get("steps"), progress()))
check("no state is left behind", not [n for n in os.listdir(os.path.join(TMP, "training")) if n.endswith("_state.bin")])

n = len(started)
job, _, _ = lora_trainer.submit_job("general", "fix_model", runner)
wait(lambda: len(started) == n + 1, 10)
moving[0] = True
wait(lambda: started[-1].poll() is not None, 2)
lora_trainer.cancel_active_training()
check("canceling during motion ends the job", wait(lambda: job["state"] == "canceled" and lora_trainer._RUNNING_JOB[0] is None, 2),
      job["state"])
moving[0] = False
time.sleep(1.2)
check("a canceled job does not come back", len(started) == n + 1)
motion_priority.stop()
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % (PASS, FAIL))
sys.stdout.flush()
os._exit(1 if FAIL else 0)
