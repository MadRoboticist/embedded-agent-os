#!/usr/bin/env python3
"""Trains a weight set of his on a GPU in the cloud. cloud_train.py sends this file to Kaggle, with the lessons in PACK.

The counterpart of tx1_lora_train.cpp: it reads the same base model (the quantized GGUF that he runs, not the original one),
computes the same loss for the same tokens, and writes the same LoRA file. test_cloud_train.py compares the two.
It starts from nothing, not from the weights he has. Lessons in "watch" are never trained on: the weights from the pass
that did best on them are the ones that are kept, and training ends when more passes don't help.
Not for the TX1: needs Python 3.8 or newer, torch and numpy, which Kaggle has.

By hand: gpu_lora_train.py pack.json base.gguf folder"""
import base64
import gzip
import hashlib
import json
import math
import os
import random
import struct
import sys
import time
import urllib.request

import numpy as np
import torch
import torch.nn.functional as F

PACK = ""
SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
PART = {"q": "attn_q", "k": "attn_k", "v": "attn_v", "o": "attn_output"}


def read_gguf(path):
    """(numbers and texts, {name: array}). Rows come first in the arrays, as in torch."""
    raw = np.memmap(path, dtype=np.uint8, mode="r")
    at = [4]

    def num(kind):
        v = struct.unpack_from("<" + kind, raw, at[0])[0]
        at[0] += struct.calcsize("<" + kind)
        return v

    def text():
        n = num("Q")
        at[0] += n
        return bytes(raw[at[0] - n:at[0]]).decode("utf-8", "replace")

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            kind, n = num("I"), num("Q")
            for _ in range(n):
                value(kind)
            return None
        return num(SCALAR[t])

    if bytes(raw[:4]) != b"GGUF" or num("I") not in (2, 3):
        raise ValueError("%s is not a GGUF file" % path)
    tensors, n_kv, kv, infos, out = num("Q"), num("Q"), {}, [], {}
    for _ in range(n_kv):
        k = text()
        kv[k] = value(num("I"))
    for _ in range(tensors):
        name = text()
        dims = [num("Q") for _ in range(num("I"))]
        infos.append((name, dims, num("I"), num("Q")))
    pad = kv.get("general.alignment") or 32
    start = (at[0] + pad - 1) // pad * pad
    for name, dims, kind, off in infos:
        n, p = int(np.prod(dims)), start + off
        if kind == 0:
            a = np.frombuffer(raw[p:p + 4 * n].tobytes(), "<f4")
        elif kind == 1:
            a = np.frombuffer(raw[p:p + 2 * n].tobytes(), "<f2").astype(np.float32)
        elif kind == 8:
            b = np.asarray(raw[p:p + n // 32 * 34]).reshape(-1, 34)
            a = (b[:, 2:].view(np.int8) * b[:, :2].copy().view("<f2").astype(np.float32)).reshape(-1)
        else:
            raise ValueError("%s is stored in a way this trainer can't read (%d)" % (name, kind))
        out[name] = a.reshape(dims[::-1])
    return kv, out


def write_lora(path, arch, alpha, loras):
    """The same file as write_lora() in tx1_lora_train.cpp makes."""
    s = lambda t: struct.pack("<Q", len(t)) + t.encode()
    head = b"GGUF" + struct.pack("<IQQ", 3, 2 * len(loras), 4)
    for k, v in (("general.type", "adapter"), ("general.architecture", arch), ("adapter.type", "lora")):
        head += s(k) + struct.pack("<I", 8) + s(v)
    head += s("adapter.lora.alpha") + struct.pack("<If", 6, alpha)
    data = b""
    for name, a, b in loras:
        for end, m in ((".lora_a", a), (".lora_b", b)):
            m = m.detach().float().cpu().numpy()
            head += s(name + end) + struct.pack("<IQQIQ", 2, m.shape[1], m.shape[0], 0, len(data))
            data += m.astype("<f4").tobytes()
            data += b"\0" * (-len(data) % 32)
    with open(path, "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32) + data)


class Model(object):
    def __init__(self, path, device):
        kv, t = read_gguf(path)
        self.arch = kv.get("general.architecture")
        if self.arch != "llama" or kv.get("llama.rope.scaling.type"):
            raise ValueError("this trainer only knows his usual base model")
        g = lambda k, d=None: kv.get("llama." + k, d)
        self.layers, self.heads = g("block_count"), g("attention.head_count")
        self.kv_heads = g("attention.head_count_kv", self.heads)
        self.eps, self.base = g("attention.layer_norm_rms_epsilon", 1e-5), g("rope.freq_base", 10000.0)
        self.w = dict((k, torch.tensor(v, device=device)) for k, v in t.items())
        self.embd, self.device = self.w["token_embd.weight"], device
        self.out = self.w.get("output.weight", self.embd)
        self.size = self.embd.shape[1] // self.heads
        self.lora, self.scale, self.first = {}, 1.0, self.layers

    def add_lora(self, rank, alpha, layers, targets, seed):
        gen = torch.Generator().manual_seed(seed)
        self.scale, self.first = alpha / rank, max(0, self.layers - layers) if layers else 0
        for i in range(self.first, self.layers):
            for k in targets:
                name = "blk.%d.%s.weight" % (i, PART[k])
                out, inp = self.w[name].shape
                a = ((torch.rand(rank, inp, generator=gen) * 2 - 1) / math.sqrt(inp)).to(self.device).requires_grad_()
                self.lora[name] = (a, torch.zeros(out, rank, device=self.device, requires_grad=True))

    def _lin(self, name, x):
        y = x @ self.w[name].T
        if name in self.lora:
            a, b = self.lora[name]
            y = y + (x @ a.T) @ b.T * self.scale
        return y

    def _norm(self, name, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.w[name]

    def _turn(self, x, cos, sin):
        a, b = x[..., 0::2], x[..., 1::2]
        return torch.stack((a * cos - b * sin, a * sin + b * cos), -1).flatten(-2)

    def _layer(self, i, x, cos, sin):
        B, T, _ = x.shape
        p = "blk.%d." % i
        h = self._norm(p + "attn_norm.weight", x)
        q = self._lin(p + "attn_q.weight", h).view(B, T, self.heads, self.size).transpose(1, 2)
        k = self._lin(p + "attn_k.weight", h).view(B, T, self.kv_heads, self.size).transpose(1, 2)
        v = self._lin(p + "attn_v.weight", h).view(B, T, self.kv_heads, self.size).transpose(1, 2)
        n = self.heads // self.kv_heads
        q, k = self._turn(q, cos, sin), self._turn(k, cos, sin).repeat_interleave(n, 1)
        h = F.scaled_dot_product_attention(q, k, v.repeat_interleave(n, 1), is_causal=True)
        x = x + self._lin(p + "attn_output.weight", h.transpose(1, 2).reshape(B, T, -1))
        h = self._norm(p + "ffn_norm.weight", x)
        return x + self._lin(p + "ffn_down.weight", F.silu(self._lin(p + "ffn_gate.weight", h)) * self._lin(p + "ffn_up.weight", h))

    def _below(self, toks, cos, sin):
        with torch.no_grad():
            x = self.embd[toks]
            for i in range(self.first):
                x = self._layer(i, x, cos, sin)
        return x

    def prepare(self, samples, batch):
        """What comes out of the layers that are not trained. It is the same in every pass, so once is enough."""
        for i in range(0, len(samples), batch):
            part = samples[i:i + batch]
            T = max(len(s["tokens"]) for s in part)
            x = self._below(torch.tensor([s["tokens"] + [0] * (T - len(s["tokens"])) for s in part], device=self.device), *self._angles(T))
            for n, s in enumerate(part):
                s["below"] = x[n, :len(s["tokens"])].cpu()

    def _angles(self, T):
        turn = torch.arange(T, device=self.device, dtype=torch.float32)[:, None] * self.base ** (-torch.arange(0, self.size, 2, device=self.device, dtype=torch.float32) / self.size)
        return turn.cos(), turn.sin()

    def losses(self, samples):
        """The mean loss of each sample's answer, as the trainer on the robot counts it. Shorter ones are filled up at the end, where nothing looks."""
        T = max(len(s["tokens"]) for s in samples)
        toks = torch.tensor([s["tokens"] + [0] * (T - len(s["tokens"])) for s in samples], device=self.device)
        cos, sin = self._angles(T)
        if all("below" in s for s in samples):
            x = torch.zeros(len(samples), T, self.embd.shape[1], device=self.device)
            for n, s in enumerate(samples):
                x[n, :len(s["tokens"])] = s["below"]
        else:
            x = self._below(toks, cos, sin)
        for i in range(self.first, self.layers):
            x = self._layer(i, x, cos, sin)
        row, col = [], []
        for n, s in enumerate(samples):
            at = range(max(1, s["loss_from"]), len(s["tokens"]))
            row += [n] * len(at)
            col += list(at)
        row, col = torch.tensor(row, device=self.device), torch.tensor(col, device=self.device)
        each = F.cross_entropy(self._norm("output_norm.weight", x[row, col - 1]) @ self.out.T, toks[row, col], reduction="none")
        count = torch.zeros(len(samples), device=self.device).index_add(0, row, torch.ones_like(each))
        return torch.zeros(len(samples), device=self.device).index_add(0, row, each) / count.clamp(min=1)


def measure(model, samples, batch):
    with torch.no_grad():
        return [v for i in range(0, len(samples), batch) for v in model.losses(samples[i:i + batch]).tolist()]


def train(pack, path, folder):
    began = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    rnd, batch = random.Random(pack["seed"]), pack["batch"]
    model = Model(path, device)
    model.add_lora(pack["rank"], pack["alpha"], pack["layers"], pack["targets"], pack["seed"])
    names = list(model.lora)
    params = [p for n in names for p in model.lora[n]]
    opt = torch.optim.AdamW(params, lr=pack["lr"], weight_decay=0.0)
    learn, watch = list(pack["samples"]), pack["watch"]
    mean = lambda v: sum(v) / len(v) if v else None
    for part in (learn, watch):
        model.prepare(part, batch)
    before, watch0 = mean(measure(model, learn, batch)), mean(measure(model, watch, batch))
    best, kept, waited, history, now = watch0, None, 0, [], before
    out = os.path.join(folder, "weights.gguf")
    save = lambda: write_lora(out, model.arch, pack["alpha"], [(n,) + model.lora[n] for n in names])
    print("%s, %d lessons, %d to watch, loss %.3f" % (device, len(learn), len(watch), before), flush=True)
    for n in range(1, pack["passes"] + 1):
        rnd.shuffle(learn)
        seen = []
        for i in range(0, len(learn), batch):
            loss = model.losses(learn[i:i + batch])
            loss.mean().backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            seen += loss.tolist()
        now = mean(seen)
        if not math.isfinite(now):
            break
        w = mean(measure(model, watch, batch))
        history.append([round(now, 4), None if w is None else round(w, 4)])
        print("pass %d: loss %.3f%s, %d s" % (n, now, "" if w is None else ", watched %.3f" % w, time.time() - began), flush=True)
        if w is None or w < best:
            best, kept, waited = w, n, 0
            save()
        else:
            waited += 1
        if waited >= pack["patience"] or now <= pack["enough"] or time.time() - began > pack["seconds"]:
            break
    return {"ok": kept is not None, "error": "" if kept else "no pass made him better at the lessons that he was watched with", "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "loss_start": before, "loss_end": history[kept - 1][0] if kept else now, "watch_start": watch0, "watch_end": best, "kept_pass": kept, "passes": len(history), "history": history,
            "lessons": len(learn), "seconds": round(time.time() - began, 1)}


def fetch(base, path):
    """The model that he runs, and no other: the weights only fit that one."""
    urllib.request.urlretrieve(base["url"], path)
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 22), b""):
            h.update(part)
    if h.hexdigest() != base["sha256"]:
        raise ValueError("the base model on the web is not the one that he runs")
    return path


def main():
    if PACK:
        pack, path, folder = json.loads(gzip.decompress(base64.b64decode(PACK)).decode("utf-8")), None, "."
    else:
        with open(sys.argv[1]) as f:
            pack = json.load(f)
        path, folder = sys.argv[2], sys.argv[3]
    try:
        res = train(pack, path or fetch(pack["base"], "/tmp/base.gguf"), folder)
    except Exception as e:
        res = {"ok": False, "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
    res["id"] = pack.get("id")
    with open(os.path.join(folder, "result.json"), "w") as f:
        json.dump(res, f)
    print(json.dumps(res), flush=True)


if __name__ == "__main__":
    main()
