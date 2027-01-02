#!/usr/bin/env python3
"""Trains a weight set of his on the PC of his owner. trainer.py starts it beside itself, so the memory is free again afterwards.

The counterpart of tx1_lora_train.cpp: it reads the same base model (the quantized GGUF that he runs), computes the same loss for the
same tokens, and writes the same LoRA file. test_pc_train.py compares the two. It starts from nothing, not from the weights he has.
Lessons in "watch" are never trained on: the weights from the pass that did best on them are kept, and training ends when more
passes don't help. No graphics card is needed: the layers that are not trained are worked out only once for each lesson.

How far it is goes into saved.npz every minute, also when a file "pause" shows up, which ends it. Begun again with that file there, it
goes on where it was, on any PC, with or without a graphics card. While there is a file "hold" it waits.

Needs torch and numpy. lora_train.py job.json base.gguf folder writes weights.gguf and result.json there, and prints a line of JSON
for every step."""
import ctypes
import json
import math
import os
import random
import struct
import sys
import time

if os.name == "nt":             # torch needs this one from Microsoft, which not every PC has. The installer puts it beside Python
    for _d in (os.path.join(sys.prefix, d, "msvcp140.dll") for d in ("", "Scripts", "Lib\\site-packages")):
        if os.path.isfile(_d):
            ctypes.WinDLL(_d)
            break

import numpy as np
import torch
import torch.nn.functional as F

SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
NOT_OURS, NEEDS = 0.7, 2.0        # GB on a graphics card
HEAT_S = 3.0
NVML = "nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1"       # comes with the driver of the card
DRIVER = 528                    # the oldest that CUDA 12.6 runs with on Windows
SLOW, HOT, COOL = 78, 85, 78       # degrees of the graphics card: more rest from here, a break from here, and on again from here
OTHERS, LOOK_S = 15, 30.0         # percent of the card that other programs use, from which it holds back, and how often that is looked up
HEAT, TOLD = {"at": 0.0, "now": None, "lib": None, "rested": 0.0, "alone": False, "looked": 0.0, "folder": None, "busy": False}, {}
SAVE_S, PAUSED = 60.0, 7         # how often it is saved, and how the program ends after a pause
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
            got = [value(kind) for _ in range(n)]
            return got if n <= 64 else None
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


class Eyes(object):
    """What tx1_img_embed.cpp does with llama.cpp: a picture becomes 64 rows that take the place of words. From his own file for that."""
    def __init__(self, path, device):
        kv, t = read_gguf(path)
        g = lambda k: kv["clip.vision." + k]
        if kv.get("clip.projector_type") != "idefics3" or kv.get("clip.use_silu") or "v.blk.0.ln1.weight" not in t or any(k.endswith(("_norm.weight", ".ls1.weight", "ffn_gate.weight")) or k.startswith(("v.pre_ln", "v.class_embd")) for k in t):
            raise ValueError("this trainer doesn't know how he looks at pictures")
        self.size, self.patch, self.heads, self.layers, self.eps = g("image_size"), g("patch_size"), g("attention.head_count"), g("block_count"), g("attention.layer_norm_epsilon")
        self.fold, self.mean, self.std, self.exact = g("projector.scale_factor"), g("image_mean"), g("image_std"), kv.get("clip.use_gelu")
        self.device, self.w = device, dict((k, torch.tensor(v).to(device)) for k, v in t.items())
        for i in range(self.layers):            # older files have these two the wrong way round, and llama.cpp goes by their shape
            up, down = ("v.blk.%d.ffn_%s." % (i, k) for k in ("up", "down"))
            if self.w[down + "weight"].shape[1] == g("embedding_length"):
                for k in ("weight", "bias"):
                    self.w[up + k], self.w[down + k] = self.w[down + k], self.w[up + k]

    def _fit(self, a):
        """Resized and put in the middle of a black square. The same numbers as resize_and_pad_image() in clip.cpp of llama.cpp."""
        ny, nx = a.shape[:2]
        sw, sh = np.float32(self.size) / np.float32(nx), np.float32(self.size) / np.float32(ny)
        w, h = (self.size, min(int(math.ceil(np.float32(ny) * sw)), self.size)) if sw < sh else (min(int(math.ceil(np.float32(nx) * sh)), self.size), self.size)

        def along(a, n, to):
            """Cubic between four neighbours, along the first axis."""
            at = np.float32(n) / np.float32(to) * np.arange(to, dtype=np.float32)
            i = at.astype(int)
            d = (at - i).reshape((-1,) + (1,) * (a.ndim - 1)).astype(np.float64)
            p = [a[np.clip(i + k, 0, n - 1)].astype(np.float64) for k in (-1, 0, 1, 2)]
            d0, d2, d3 = p[0] - p[1], p[2] - p[1], p[3] - p[1]
            return p[1] + (-d0 / 3 + d2 - d3 / 6) * d + (d0 / 2 + d2 / 2) * d * d + (-d0 / 6 - d2 / 2 + d3 / 6) * d * d * d
        wide = along(a.transpose(1, 0, 2), nx, w).transpose(1, 0, 2)
        got = np.clip(np.floor(along(wide, ny, h) + 0.5), 0, 255)
        out, x, y = np.zeros((self.size, self.size, 3)), (self.size - w) // 2, (self.size - h) // 2
        out[y:y + h, x:x + w] = got
        return out

    def _lin(self, name, x):
        return x @ self.w[name + ".weight"].T + self.w[name + ".bias"]

    def _norm(self, name, x):
        return F.layer_norm(x, x.shape[-1:], self.w[name + ".weight"], self.w[name + ".bias"], self.eps)

    def look(self, file):
        from PIL import Image
        with Image.open(file) as im:
            a = (self._fit(np.asarray(im.convert("RGB"))) / 255 - self.mean) / self.std
        with torch.no_grad():
            x = F.conv2d(torch.tensor(a.transpose(2, 0, 1)[None], dtype=torch.float32, device=self.device), self.w["v.patch_embd.weight"], self.w["v.patch_embd.bias"], stride=self.patch)
            x = x[0].flatten(1).T + self.w["v.position_embd.weight"]
            n, e = x.shape
            for i in range(self.layers):
                p = "v.blk.%d." % i
                h = self._norm(p + "ln1", x)
                q, k, v = (self._lin(p + "attn_" + c, h).view(1, n, self.heads, e // self.heads).transpose(1, 2) for c in "qkv")
                x = x + self._lin(p + "attn_out", F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(n, e))
                h = self._lin(p + "ffn_up", self._norm(p + "ln2", x))
                x = x + self._lin(p + "ffn_down", F.gelu(h, approximate="tanh") if self.exact else h * torch.sigmoid(1.702 * h))
            x, s, f = self._norm("v.post_ln", x), self.size // self.patch, self.fold
            x = x.view(s, s // f, e * f).transpose(0, 1).reshape(s // f, s // f, e * f * f).transpose(0, 1).reshape(-1, e * f * f)
            return (x @ self.w["mm.model.fc.weight"].T).cpu().numpy().astype("<f4")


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
        self.w, self.device = dict((k, torch.tensor(v)) for k, v in t.items()), device
        self._bring([k for k in self.w if not k.startswith("blk.")])
        self.embd = self.w["token_embd.weight"]
        self.out = self.w.get("output.weight", self.embd)
        self.size = self.embd.shape[1] // self.heads
        self.lora, self.scale, self.first = {}, 1.0, self.layers

    def _bring(self, names, device=None):
        for k in names:
            self.w[k] = self.w[k].to(device or self.device)

    def _block(self, i):
        return [k for k in self.w if k.startswith("blk.%d." % i)]

    def add_lora(self, rank, alpha, layers, targets, seed):
        gen = torch.Generator().manual_seed(seed)
        self.scale, self.first = alpha / rank, max(0, self.layers - layers) if layers else 0
        for i in range(self.first, self.layers):
            self._bring(self._block(i))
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

    def prepare(self, samples, batch, step=None):
        """Works out once for each lesson what comes out of the layers that are not trained. It is the same in every pass, so then
        they are forgotten. Only one of them at a time is on the graphics card."""
        parts = []
        for i in range(0, len(samples), batch):
            part = samples[i:i + batch]
            T = max(len(s["tokens"]) for s in part)
            x = self.embd[torch.tensor([[max(0, t) for t in s["tokens"]] + [0] * (T - len(s["tokens"])) for s in part], device=self.device)].cpu()
            for n, s in enumerate(part):        # the rows of its pictures take the places of the tokens below 0
                if s.get("pictures"):
                    at = [k for k, t in enumerate(s["tokens"]) if t < 0]
                    x[n, at] = torch.tensor(np.concatenate([np.fromfile(f, "<f4").reshape(-1, x.shape[2]) for f in s["pictures"]]))
            parts.append((part, x, self._angles(T)))
        with torch.no_grad():
            for i in range(self.first):
                self._bring(self._block(i))
                for n, (part, x, turn) in enumerate(parts):
                    began = time.time()
                    parts[n] = (part, self._layer(i, x.to(self.device), *turn).cpu(), turn)
                    self.rest(began)
                for k in self._block(i):
                    del self.w[k]
                if step:
                    step((i + 1) / self.first)
        for part, x, _t in parts:
            for n, s in enumerate(part):
                s["below"] = x[n, :len(s["tokens"])].clone()

    def rest(self, began):
        """While something else uses the graphics card it works half of the time at most, in short bursts, so that a game goes on.
        When the card gets warm it rests longer, and when it is hot it waits, also if it works on the processor: in a laptop both
        share the cooling."""
        if self.device == "cuda":
            torch.cuda.synchronize()
        if HEAT["folder"] and not HEAT["busy"]:
            if os.path.exists(os.path.join(HEAT["folder"], "pause")):
                raise Pause()
            since = time.time()
            while os.path.exists(os.path.join(HEAT["folder"], "hold")) and not os.path.exists(os.path.join(HEAT["folder"], "pause")):
                tell(**dict(TOLD, phase="held"))
                time.sleep(HEAT_S)
            HEAT["rested"] += time.time() - since
        worked, warm = time.time() - began, degrees()
        if warm is not None and warm >= HOT:
            since = time.time()
            while warm is not None and warm > COOL:
                tell(**dict(TOLD, phase="cooling"))
                time.sleep(HEAT_S)
                warm = degrees()
            HEAT["rested"] += time.time() - since
        elif warm is not None and warm >= SLOW:
            time.sleep(min(5.0, worked * max((1 + warm - SLOW) / 2, 0 if HEAT["alone"] or self.device == "cpu" else 1)))
        elif self.device == "cuda" and not HEAT["alone"]:
            time.sleep(min(1.0, worked))
        if self.device == "cuda" and time.time() - HEAT["looked"] > LOOK_S:
            time.sleep(1.2)         # its own work is out of the number by then
            use = others()
            HEAT.update(alone=use is not None and use < OTHERS, looked=time.time())

    def _angles(self, T):
        turn = torch.arange(T, device=self.device, dtype=torch.float32)[:, None] * self.base ** (-torch.arange(0, self.size, 2, device=self.device, dtype=torch.float32) / self.size)
        return turn.cos(), turn.sin()

    def losses(self, samples):
        """The mean loss of each sample's answer, as the trainer on the robot counts it. Shorter ones are filled up at the end, where nothing looks."""
        T = max(len(s["tokens"]) for s in samples)
        toks = torch.tensor([[max(0, t) for t in s["tokens"]] + [0] * (T - len(s["tokens"])) for s in samples], device=self.device)
        cos, sin = self._angles(T)
        x = torch.zeros(len(samples), T, self.embd.shape[1], device=self.device)
        for n, s in enumerate(samples):
            x[n, :len(s["tokens"])] = s["below"]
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
    out = []
    with torch.no_grad():
        for i in range(0, len(samples), batch):
            began = time.time()
            out += model.losses(samples[i:i + batch]).tolist()
            model.rest(began)
    return out


def tell(**what):
    """What goes on, and how warm the card is. What was told last is told again during a break."""
    if what.get("phase") not in ("cooling", "held"):
        TOLD.clear()
        TOLD.update(what)
    print(json.dumps(dict(what, warm=degrees())), flush=True)


def degrees():
    """How warm the NVIDIA card is, from the library that comes with its driver, or None. Asked every few seconds at most."""
    if time.time() - HEAT["at"] >= HEAT_S:
        HEAT["at"] = time.time()
        try:
            if HEAT["lib"] is None:
                lib, card = ctypes.CDLL(NVML), ctypes.c_void_p()
                if lib.nvmlInit_v2() or lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(card)):
                    raise OSError("no card")
                HEAT["lib"] = lib, card
            lib, card = HEAT["lib"]
            got = ctypes.c_uint()
            HEAT["now"] = None if lib.nvmlDeviceGetTemperature(card, 0, ctypes.byref(got)) else got.value
        except (OSError, AttributeError):
            HEAT.update(now=None, lib=None)
    return HEAT["now"]


def others():
    """How many percent of the time the card was at work in the last second, or None. Asked while this program does nothing."""
    got = (ctypes.c_uint * 2)()
    try:
        degrees()
        return None if HEAT["lib"] is None or HEAT["lib"][0].nvmlDeviceGetUtilizationRates(HEAT["lib"][1], got) else got[0]
    except (OSError, AttributeError):
        return None


def driver():
    """Version of the NVIDIA driver, such as "546.33", or None if there is none that works."""
    try:
        lib, text = ctypes.CDLL(NVML), ctypes.create_string_buffer(96)
        return None if lib.nvmlInit_v2() or lib.nvmlSystemGetDriverVersion(text, 96) else text.value.decode("ascii", "replace")
    except (OSError, AttributeError):
        return None


def gpu():
    """(name of an NVIDIA card that really works with this torch, "") or (None, why not)"""
    try:
        if os.environ.get("TRAINER_CPU"):
            return None, "it is turned off for this"
        if not torch.version.cuda:
            return None, "the setup did not see it. Open the setup file again"
        if not torch.cuda.is_available():
            has = driver()
            if not has:
                return None, "its NVIDIA driver is missing or does not run. Install the newest one and restart the PC"
            if int(has.split(".")[0]) < DRIVER:
                return None, "its NVIDIA driver %s is too old. Install the newest one and restart the PC" % has
            try:
                torch.cuda.init()
                why = "no card answers"
            except Exception as e:
                why = str(e).splitlines()[0][:120]
            return None, "it does not start (driver %s): %s" % (has, why)
        have = torch.cuda.get_device_properties(0).total_memory / (1 << 30)
        if have < 2.5:
            return None, "it has only %.1f GB of memory" % have
        x = torch.randn(256, 256)
        y = x.to("cuda")
        return (torch.cuda.get_device_name(0), "") if torch.allclose((y @ y.T).cpu(), x @ x.T, atol=1e-2) else (None, "it computes wrong numbers")
    except Exception as e:
        return None, "it does not work: %s" % (str(e).splitlines() or [type(e).__name__])[0][:120]


def spare():
    """GB on the card that may be used, so that NOT_OURS stays free for what else is on it, such as a game."""
    free, total = torch.cuda.mem_get_info()
    return (free + torch.cuda.memory_reserved()) / (1 << 30) - NOT_OURS, total / (1 << 30)


def agrees(pack, path):
    """Whether the card computes the same as the processor, on his real model. GTX 16 cards are known for wrong numbers, though only
    with half precision, which is never used here."""
    got = []
    for device in ("cpu", "cuda"):
        two = [dict(s) for s in pack["samples"][:2]]
        model = Model(path, device)
        model.add_lora(pack["rank"], pack["alpha"], pack["layers"], pack["targets"], pack["seed"])
        model.prepare(two, 2)
        got.append(measure(model, two, 2))
        del model
        torch.cuda.empty_cache()
    return all(math.isfinite(b) and abs(a - b) < 0.01 for a, b in zip(*got))


class Pause(Exception):
    """Somebody wants it to stop here and go on later."""


class Wrong(Exception):
    """The card gave numbers that are none."""


class Strange(Exception):
    """This PC sees pictures in another way than he does."""


def see(pack, folder, device):
    """Makes the rows of every picture that came as a photo, beside it, so that he doesn't have to. Some come both ways, to compare."""
    where = lambda n: os.path.join(folder, "pictures", str(n))
    todo = [n for n, p in enumerate(pack.get("pictures") or []) if p["photo"] and os.path.isfile(where(n) + ".jpg") and (p["both"] or not os.path.isfile(where(n) + ".emb"))]
    if todo:
        eyes, width = Eyes(os.path.join(folder, "..", "..", "eyes.gguf"), device), 0
        for k, n in enumerate(sorted(todo, key=lambda n: not pack["pictures"][n]["both"])):
            began = time.time()
            try:
                got = eyes.look(where(n) + ".jpg")
            except (OSError, ValueError):       # a damaged photo: only its lessons are left out
                continue
            if pack["pictures"][n]["both"]:
                his = np.fromfile(where(n) + ".emb", "<f4").reshape(got.shape)
                same = float(((got * his).sum(1) / np.linalg.norm(got, axis=1) / np.linalg.norm(his, axis=1)).mean())
                if not same > 0.98:
                    raise Strange("it sees pictures in another way than he does (%.3f)" % same)
            elif np.isfinite(got).all():
                got.tofile(where(n) + ".new")
                os.replace(where(n) + ".new", where(n) + ".emb")
            Model.rest(eyes, began)
            tell(phase="looking", done=round((k + 1) / len(todo), 3))
    for rows in ("samples", "watch"):
        pack[rows] = [dict(s, pictures=[where(n) + ".emb" for n in s["pictures"]]) if s.get("pictures") else s for s in pack[rows]]
        pack[rows] = [s for s in pack[rows] if all(os.path.isfile(f) for f in s.get("pictures") or ())]
    if len(pack["samples"]) < 8:
        raise ValueError("too few of the pictures arrived")




def train_drive_head(device, spec, folder):
    """Train the continuous (10 x 5) driving & arm MLP head on pooled picture embeddings + 16-dim context.
    Writes drive_head.npz into folder (no pickle, identical schema to jetson-native/drive_head.py)."""
    if not spec or not spec.get("samples"):
        return None
    emb_dim = int(spec.get("emb_dim") or 0)
    where = lambda n: os.path.join(folder, "pictures", "%d.emb" % n)

    def load_split(rows):
        embs, ctxs, targets, kinds = [], [], [], []
        for s in rows:
            mats = []
            for n in s.get("pictures") or ():
                p = where(n)
                if not os.path.isfile(p):
                    continue
                arr = np.fromfile(p, "<f4")
                if arr.size == 0 or (emb_dim and arr.size % emb_dim != 0):
                    continue
                d = emb_dim or arr.size
                mat = arr.reshape(-1, d)
                if np.isfinite(mat).all():
                    mats.append(mat.mean(axis=0))
            if not mats:
                continue
            embs.append(np.mean(mats, axis=0).astype(np.float32))
            ctxs.append(np.asarray(s["ctx"], dtype=np.float32))
            targets.append(np.asarray(s["target"], dtype=np.float32))
            kinds.append(str(s.get("kind") or "drive"))
        if not embs:
            return None
        return np.stack(embs), np.stack(ctxs), np.stack(targets), kinds

    tr = load_split(spec["samples"])
    if tr is None or len(tr[0]) < 4:
        return {"ok": False, "error": "too few drive head samples with embeddings"}
    wa = load_split(spec.get("watch") or [])
    tr_e, tr_c, tr_t, tr_k = tr
    emb_dim = int(tr_e.shape[1])
    ctx_dim = int(tr_c.shape[1])
    steps, channels = int(tr_t.shape[1]), int(tr_t.shape[2])
    in_dim, out_dim = emb_dim + ctx_dim, steps * channels

    x_raw = np.concatenate([tr_e, tr_c], axis=1)
    x_mean = x_raw.mean(axis=0).astype(np.float32)
    x_std = np.maximum(x_raw.std(axis=0), 1e-3).astype(np.float32)
    x_tr = torch.tensor((x_raw - x_mean) / x_std, dtype=torch.float32, device=device)
    y_tr = torch.tensor(tr_t, dtype=torch.float32, device=device)

    def make_weights(kinds):
        n = len(kinds)
        cw = np.zeros((n, 1, channels), dtype=np.float32)
        cw[:, :, 0] = 1.0
        cw[:, :, 1] = 1.0
        counts = {}
        for i, k in enumerate(kinds):
            counts[k] = counts.get(k, 0) + 1
            if k in ("drive", "drive_arm"):
                cw[i, 0, 2] = 0.5
            if k in ("arm", "drive_arm"):
                cw[i, 0, 3] = 1.0
                cw[i, 0, 4] = 1.0
            else:
                cw[i, 0, 3] = 0.5
                cw[i, 0, 4] = 0.5
        mean_c = float(n) / float(max(1, len(counts)))
        sw = np.array([min(4.0, mean_c / float(counts[k])) for k in kinds], dtype=np.float32)
        sw = (sw / max(float(sw.mean()), 1e-6)).reshape(n, 1, 1)
        return torch.tensor(sw * cw, dtype=torch.float32, device=device)

    w_tr = make_weights(tr_k)
    if wa is not None:
        wa_raw = np.concatenate([wa[0], wa[1]], axis=1)
        x_wa = torch.tensor((wa_raw - x_mean) / x_std, dtype=torch.float32, device=device)
        y_wa = torch.tensor(wa[2], dtype=torch.float32, device=device)
        w_wa = make_weights(wa[3])
    else:
        x_wa = y_wa = w_wa = None

    torch.manual_seed(7)
    fc1 = torch.nn.Linear(in_dim, 128).to(device)
    fc2 = torch.nn.Linear(128, 64).to(device)
    fc3 = torch.nn.Linear(64, out_dim).to(device)
    params = list(fc1.parameters()) + list(fc2.parameters()) + list(fc3.parameters())
    opt = torch.optim.AdamW(params, lr=3e-3, weight_decay=1e-4)

    def forward(x_in):
        h = F.relu(fc1(x_in))
        h = F.relu(fc2(h))
        raw = fc3(h).view(-1, steps, channels)
        s0 = torch.tanh(raw[:, :, 0:2])
        s2 = torch.sigmoid(raw[:, :, 2:3])
        s3 = torch.tanh(raw[:, :, 3:5])
        return torch.cat([s0, s2, s3], dim=2)

    def head_loss(pred, target, weight):
        main = (weight * F.smooth_l1_loss(pred, target, beta=0.10, reduction="none")).mean()
        dp = pred[:, 1:, :] - pred[:, :-1, :]
        dt = target[:, 1:, :] - target[:, :-1, :]
        smooth = (weight * F.smooth_l1_loss(dp, dt, beta=0.10, reduction="none")).mean()
        jerk = ((pred[:, 2:, :] - 2.0 * pred[:, 1:-1, :] + pred[:, :-2, :]) ** 2).mean() if steps >= 3 else 0.0
        return main + 0.25 * smooth + 0.02 * jerk

    best_loss, best_state, loss_start, loss_end = float("inf"), None, None, None
    for ep in range(1, 161):
        opt.zero_grad()
        x_in = x_tr
        if emb_dim > 0 and x_tr.shape[0] >= 4:
            drop = torch.rand(x_tr.shape[0], device=device) < 0.10
            if drop.any():
                x_in = x_tr.clone()
                x_in[drop, :emb_dim] = 0.0
        pred = forward(x_in)
        loss = head_loss(pred, y_tr, w_tr)
        loss.backward()
        opt.step()
        lv = float(loss.detach().cpu())
        if loss_start is None:
            loss_start = lv
        loss_end = lv
        if ep == 1 or ep == 160 or ep % 10 == 0:
            with torch.no_grad():
                score = float(head_loss(forward(x_wa), y_wa, w_wa).cpu()) if x_wa is not None else lv
            if score < best_loss:
                best_loss = score
                best_state = [p.detach().cpu().numpy().copy() for p in params]

    chosen = best_state or [p.detach().cpu().numpy().copy() for p in params]
    # PyTorch Linear weights are (out, in); numpy drive_head expects (in, out)
    payload = {
        "x_mean": x_mean,
        "x_std": x_std,
        "w1": chosen[0].T.astype(np.float32),
        "b1": chosen[1].astype(np.float32),
        "w2": chosen[2].T.astype(np.float32),
        "b2": chosen[3].astype(np.float32),
        "w3": chosen[4].T.astype(np.float32),
        "b3": chosen[5].astype(np.float32),
        "meta": np.array(json.dumps({
            "version": 1,
            "emb_dim": emb_dim,
            "ctx_dim": ctx_dim,
            "steps": steps,
            "channels": channels,
            "trained_at": time.time(),
            "source": "pc-" + str(device),
            "lessons": int(tr_e.shape[0]),
        }, sort_keys=True)),
    }
    out_path = os.path.join(folder, "drive_head.npz")
    with open(out_path + ".tmp", "wb") as f:
        np.savez(f, **payload)
    os.replace(out_path + ".tmp", out_path)
    return {"ok": True, "loss_start": round(loss_start, 5), "loss_end": round(loss_end, 5), "watch_loss": round(best_loss, 5), "lessons": int(tr_e.shape[0])}


def train(pack, path, folder):
    """On the graphics card if there is one that computes right, else on the processor."""
    names = dict((rows, pack[rows]) for rows in ("samples", "watch"))
    if gpu()[0]:
        try:
            tell(phase="preparing", done=0.0)
            have, total = spare()
            if have < NEEDS:
                raise Wrong("a game or another program needs its memory")
            torch.cuda.set_per_process_memory_fraction(min(1.0, have / total))      # if it gets short, this ends and not the game
            see(pack, folder, "cuda")
            torch.cuda.empty_cache()
            if agrees(pack, path):
                res = train_on("cuda", pack, path, folder)
                if res.get("ok") and pack.get("drive_head"):
                    res["drive_head"] = train_drive_head("cuda", pack["drive_head"], folder)
                return res
            why = "its numbers differ from those of the processor"
        except (Wrong, Strange, RuntimeError) as e:          # out of memory, for example because of a game
            why = str(e).splitlines()[0][:200]
        torch.cuda.empty_cache()
        pack.update(names)
        see(pack, folder, "cpu")
        res = train_on("cpu", pack, path, folder)
        if res.get("ok") and pack.get("drive_head"):
            res["drive_head"] = train_drive_head("cpu", pack["drive_head"], folder)
        res["device"] = "cpu, because the graphics card could not be used: " + why
        return res
    tell(phase="preparing", done=0.0)
    see(pack, folder, "cpu")
    res = train_on("cpu", pack, path, folder)
    if res.get("ok") and pack.get("drive_head"):
        res["drive_head"] = train_drive_head("cpu", pack["drive_head"], folder)
    return res


def one_pass(learn, rnd):
    """The lessons of one pass. With groups, every group gets about the same share: else he only learns to name the biggest."""
    groups = {}
    for s in learn:
        groups.setdefault(s.get("group"), []).append(s)
    if len(groups) < 2:
        out = list(learn)
    else:
        size = min(48, max(len(g) for g in groups.values()))
        out = [s for g in groups.values() for s in (rnd.sample(g, size) if len(g) >= size else g * min(6, size // len(g)) + rnd.sample(g, size % len(g) if size // len(g) < 6 else 0))]
    rnd.shuffle(out)
    return out


def fair_mean(samples, losses):
    """The mean of the groups, or of all if there are none."""
    groups = {}
    for s, v in zip(samples, losses):
        groups.setdefault(s.get("group"), []).append(v)
    return sum(sum(g) / len(g) for g in groups.values()) / len(groups) if groups else None


class Saved(object):
    """How far a training is, in one file without anything in it that could be run."""
    def __init__(self, folder, pack, names, params, opt):
        self.file, self.id, self.names, self.params, self.opt, self.at = os.path.join(folder, "saved.npz"), pack.get("id"), names, params, opt, time.time()

    def write(self, weights, **what):
        """weights: the best ones so far, or None"""
        got = {"about": np.array(json.dumps(dict(what, id=self.id, names=self.names)))}
        for i, p in enumerate(self.params):
            got["p%d" % i] = p.detach().cpu().numpy()
            if not np.isfinite(got["p%d" % i]).all():
                return
            s = self.opt.state.get(p)
            if s:
                got.update({"m%d" % i: s["exp_avg"].cpu().numpy(), "v%d" % i: s["exp_avg_sq"].cpu().numpy(), "s%d" % i: np.array(float(s["step"]))})
            if weights:
                got["b%d" % i] = weights[i].numpy()
        with open(self.file + ".new", "wb") as f:
            np.savez(f, **got)
        os.replace(self.file + ".new", self.file)
        with open(self.file + ".json.new", "w", encoding="utf-8") as f:
            json.dump({"spent": what["spent"], "done": what["done"]}, f)
        os.replace(self.file + ".json.new", self.file + ".json")
        self.at = time.time()

    def read(self):
        """(what was given to write(), the best weights), or (None, None) if there is nothing that fits"""
        try:
            with np.load(self.file, allow_pickle=False) as got:
                what = json.loads(str(got["about"]))
                if what["id"] != self.id or what["names"] != self.names or any(got["p%d" % i].shape != tuple(p.shape) for i, p in enumerate(self.params)):
                    return None, None
                with torch.no_grad():
                    for i, p in enumerate(self.params):
                        p.copy_(torch.tensor(got["p%d" % i]))
                        if "m%d" % i in got:
                            self.opt.state[p] = {"step": torch.tensor(float(got["s%d" % i])), "exp_avg": torch.tensor(got["m%d" % i]).to(p.device), "exp_avg_sq": torch.tensor(got["v%d" % i]).to(p.device)}
                return what, [torch.tensor(got["b%d" % i]) for i in range(len(self.params))] if "b0" in got else None
        except Exception as e:          # none yet, or damaged
            if os.path.exists(self.file):
                print("not gone on with: %r" % e, file=sys.stderr)
            return None, None


def train_on(device, pack, path, folder):
    began, HEAT["busy"] = time.time(), False
    tell(phase="preparing", done=0.0)
    rnd, batch, part = random.Random(pack["seed"]), pack["batch"], 2 if device == "cuda" else pack["batch"]       # part: so many at once
    model = Model(path, device)
    model.add_lora(pack["rank"], pack["alpha"], pack["layers"], pack["targets"], pack["seed"])
    names = list(model.lora)
    params = [p for n in names for p in model.lora[n]]
    opt = torch.optim.AdamW(params, lr=pack["lr"], weight_decay=0.0)
    everything, watch = list(pack["samples"]), pack["watch"]
    mean = lambda v: sum(v) / len(v) if v else None
    rows = everything + watch
    rows.sort(key=lambda s: len(s["tokens"]))           # of one length, so that little is filled up
    model.prepare(rows, part, lambda done: tell(phase="preparing", done=round(done, 3)))
    saved = Saved(folder, pack, names, params, opt)
    had, best_w = saved.read()
    if had:
        before, watch0, best, kept, waited, history, now, w, spent, first, skip, seen = (had[k] for k in ("before", "watch0", "best", "kept", "waited", "history", "now", "w", "spent", "n", "i", "seen"))
        rnd.setstate((had["dice"][0], tuple(had["dice"][1]), had["dice"][2]))
    else:
        before, watch0 = mean(measure(model, everything, part)), fair_mean(watch, measure(model, watch, part))
        best, kept, waited, history, now, w, spent, first, skip, seen = watch0, None, 0, [], before, watch0, 0.0, 1, 0, []
    out = os.path.join(folder, "weights.gguf")
    prepared, clock, HEAT["rested"] = time.time() - began, time.time(), 0.0

    def tick():
        """Time that it trained. Breaks don't count, nor when the PC slept."""
        nonlocal spent, clock
        spent += max(0.0, min(300.0, time.time() - clock - HEAT["rested"]))
        clock, HEAT["rested"] = time.time(), 0.0

    def store(n, i, done, seen):
        saved.write(best_w, before=before, watch0=watch0, best=best, kept=kept, waited=waited, history=history, now=now, w=w, spent=spent, n=n, i=i, seen=seen, dice=dice, done=done)
    done = had["done"] if had else 0.0
    tell(phase="training", done=done, watched=w, best=best, **({"went_on": done} if had else {}))
    for n in range(first, pack["passes"] + 1):
        dice = rnd.getstate()
        learn = one_pass(everything, rnd)
        if n != first or not skip:
            seen, skip = [], 0
        for i in range(skip, len(learn), batch):
            some = learn[i:i + batch]
            k, HEAT["busy"] = 0, True
            while k < len(some):
                at, size = time.time(), part * 2 if device == "cuda" and HEAT["alone"] else part
                loss = model.losses(some[k:k + size])
                (loss.sum() / len(some)).backward()
                seen += loss.tolist()
                k += size
                model.rest(at)
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            opt.zero_grad()
            HEAT["busy"] = False
            tick()
            # At most so long: it usually ends earlier, when more passes don't help
            full = n - 1 + len(seen) / len(learn)
            total = max(1e-3, min(pack["seconds"], spent / full * min(pack["passes"], n + pack["patience"] * 2)))
            done = round(min(0.99, spent / total), 3)
            tell(phase="training", n=n, done=done, left=int(max(1, total - spent)), watched=w, best=best)
            if time.time() - saved.at > SAVE_S or os.path.exists(os.path.join(folder, "pause")):
                store(n, i + batch, done, seen)
            model.rest(time.time())
        now = mean(seen)
        w = fair_mean(watch, measure(model, watch, part))
        if not math.isfinite(now) or w is not None and not math.isfinite(w):
            if device == "cuda":
                raise Wrong("it gave numbers that are none")
            break
        history.append([round(now, 4), None if w is None else round(w, 4)])
        if w is None or w < best:
            best, kept, waited = w, n, 0
            best_w = [p.detach().cpu().clone() for p in params]
        else:
            waited += 1
        tick()
        if waited >= pack["patience"] or now <= pack["enough"] or spent > pack["seconds"]:
            break
        dice = rnd.getstate()
        store(n + 1, 0, done, [])
        if device == "cuda" and spare()[0] < 0:
            raise Wrong("a game or another program needs its memory")
    if kept is not None:
        write_lora(out, model.arch, pack["alpha"], [(n, best_w[2 * i], best_w[2 * i + 1]) for i, n in enumerate(names)])
    return {"ok": kept is not None, "error": "" if kept else "no pass made him better at the lessons that he was watched with", "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "loss_start": before, "loss_end": history[kept - 1][0] if kept else now, "watch_start": watch0, "watch_end": best, "kept_pass": kept, "passes": len(history), "history": history,
            "lessons": len(everything), "seconds": round(prepared + spent, 1)}


def main():
    if sys.argv[1:] == ["--check"]:
        torch.ones(2, 2, requires_grad=True).sum().backward()
        print(json.dumps(dict(zip(("gpu", "why"), gpu()))))
        return
    with open(sys.argv[1], encoding="utf-8") as f:
        pack = json.load(f)
    try:
        torch.set_num_threads(max(1, int(os.environ.get("TRAINER_THREADS") or (os.cpu_count() or 2) // 2)))      # the other half is for its owner
        HEAT["folder"] = sys.argv[3]
        res = train(pack, sys.argv[2], sys.argv[3])
    except Pause:
        sys.exit(PAUSED)
    except Exception as e:
        res = {"ok": False, "strange": isinstance(e, Strange), "error": "%s: %s" % (type(e).__name__, str(e)[:300])}
    res["id"] = pack.get("id")
    with open(os.path.join(sys.argv[3], "result.json"), "w", encoding="utf-8") as f:
        json.dump(res, f)


if __name__ == "__main__":
    main()
