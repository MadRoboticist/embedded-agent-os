#!/usr/bin/env python3
"""Several pictures in one training sample: compiles tx1-lora-train and trains a tiny made-up model."""
import json
import os
import random
import re
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = tempfile.mkdtemp(prefix="trainer_pictures_")
RESULTS = [0, 0]
E, FF, HEADS, LAYERS, VOCAB = 32, 64, 4, 2, 50
rnd = random.Random(1)


def check(name, ok, detail=""):
    RESULTS[0 if ok else 1] += 1
    print("%s %s %s" % ("PASS" if ok else "FAIL", name, "" if ok else detail))


def write_model(path):
    """A GGUF file with random weights."""
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    kv = [("general.architecture", 8, s("llama"))]
    for k, v in (("block_count", LAYERS), ("embedding_length", E), ("feed_forward_length", FF), ("attention.head_count", HEADS), ("attention.head_count_kv", HEADS)):
        kv.append(("llama." + k, 4, struct.pack("<I", v)))
    kv += [("llama.attention.layer_norm_rms_epsilon", 6, struct.pack("<f", 1e-5)), ("llama.rope.freq_base", 6, struct.pack("<f", 10000.0))]
    tensors = [("token_embd.weight", (E, VOCAB)), ("output_norm.weight", (E,))]
    for i in range(LAYERS):
        b = "blk.%d." % i
        tensors += [(b + "attn_norm.weight", (E,)), (b + "ffn_norm.weight", (E,)), (b + "ffn_gate.weight", (E, FF)), (b + "ffn_up.weight", (E, FF)), (b + "ffn_down.weight", (FF, E))]
        tensors += [(b + "attn_%s.weight" % n, (E, E)) for n in ("q", "k", "v", "output")]
    head, data = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)), b""
    for k, t, v in kv:
        head += s(k) + struct.pack("<I", t) + v
    for name, dims in tensors:
        n = 1
        for d in dims:
            n *= d
        head += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims) + struct.pack("<IQ", 0, len(data))
        data += struct.pack("<%df" % n, *[1.0 if "norm" in name else rnd.gauss(0, 0.3) for _ in range(n)])
        data += b"\0" * (-len(data) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


def picture(name, rows):
    path = os.path.join(TMP, name)
    with open(path, "wb") as f:
        f.write(struct.pack("<%df" % (rows * E), *[rnd.gauss(0, 1) for _ in range(rows * E)]))
    return path


def run(sample, *extra):
    with open(os.path.join(TMP, "s.json"), "w") as f:
        json.dump({"samples": [sample]}, f)
    p = subprocess.Popen([TRAINER, "--model", MODEL, "--samples", os.path.join(TMP, "s.json"), "--threads", "1"] + list(extra), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    out = p.communicate(timeout=60)[0].decode()
    return p.returncode, out


def loss(sample):
    code, out = run(sample, "--eval-only")
    m = re.search(r'loss[a-z_"]*[ :=]+([0-9.]+)', out)
    return float(m.group(1)) if code == 0 and m else out


TRAINER, MODEL = os.path.join(TMP, "trainer"), os.path.join(TMP, "model.gguf")
subprocess.check_call(["g++", "-O2", "-fopenmp", "-std=c++11", "-w", os.path.join(HERE, "lora", "tx1_lora_train.cpp"), "-o", TRAINER, "-lpthread"])
write_model(MODEL)
a, b = picture("a.emb", 3), picture("b.emb", 3)
one = loss({"tokens": [1, 2, 3, 4, 5, 6, 7], "loss_from": 5, "image_emb": a, "image_pos": 2})
check("one picture, both ways the same", isinstance(one, float) and one == loss({"tokens": [1, 2, -1, -1, -1, 3, 4, 5, 6, 7], "loss_from": 8, "image_emb": a}), one)
two = {"tokens": [1, 2, -1, -1, -1, 3, 4, -1, -1, -1, 5, 6, 7], "loss_from": 11, "image_emb": a + "\n" + b}
first, swapped = loss(two), loss(dict(two, image_emb=b + "\n" + a))
check("the order of pictures matters", isinstance(first, float) and isinstance(swapped, float) and abs(first - swapped) > 1e-4, (first, swapped))
code, out = run(two, "--out", os.path.join(TMP, "l.gguf"), "--steps", "40", "--lr", "0.01", "--accum", "1")
m = re.search(r'"loss_start": *([0-9.]+).*"loss_end": *([0-9.]+)', out)
check("it learns from several pictures", code == 0 and m and float(m.group(2)) < float(m.group(1)) / 2, out[-400:])
code, out = run(dict(two, image_emb=a), "--eval-only")
check("a missing picture is an error, not a guess", code != 0 and "do not match" in out, out[-200:])
code, out = run(two, "--eval-only", "--max-tokens", "12")
check("pictures are never cut", code != 0 and "longer than" in out, out[-200:])
shutil.rmtree(TMP, ignore_errors=True)
print("RESULT %d passed, %d failed" % tuple(RESULTS))
sys.exit(1 if RESULTS[1] else 0)
