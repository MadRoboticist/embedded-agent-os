#!/usr/bin/env python3
"""
The second, better ear: it writes down what was said once a sentence is over (hear.c, sherpa-onnx with a Zipformer model, all offline).

speech.py listens all the time with Vosk, for his name, for commands and for a stop. With this ear on him, Vosk only
listens for those words, which is much less work, and the words of the sentence come from here. In test sentences from
across a noisy room this one got 11% of the words wrong, Vosk's small model 20%, and 19% against 66% with loud noise.

Installed from the page, without a password: the program, its model and the C header are downloaded, checked against
their checksums, and hear.c is built with the compiler that Vosk's setup needed too.

Python 3.6 compatible.
"""
import json
import os
import platform
import queue
import re
import shutil
import struct
import subprocess
import tempfile
import threading

import weight_index

DIR = os.path.join(weight_index.INDEX_ROOT, "models", "hearing")
HERE = os.path.dirname(os.path.abspath(__file__))
_REL = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
PROGRAM = {
    "aarch64": (_REL + "v1.12.33/sherpa-onnx-v1.12.33-linux-aarch64-shared-cpu.tar.bz2", "4aa4b5e7fd1aa4f9d34fcbd08ec84519285afd3550154e7a5cab1958d373e41b"),
    "x86_64": (_REL + "v1.12.33/sherpa-onnx-v1.12.33-linux-x64-shared.tar.bz2", "3243a69e7f05eb57358403aeea8f029f91b98a1a6e07003fd5217fc0d4f08a7a"),
}
HEADER = ("https://raw.githubusercontent.com/k2-fsa/sherpa-onnx/v1.12.33/sherpa-onnx/c-api/c-api.h", "3ca64ce5af66d965fb2cd7cabbfc187d88808f4b65015c1439b47014825def25")
MODEL = (_REL + "asr-models/sherpa-onnx-zipformer-gigaspeech-2023-12-12.tar.bz2", "23be7debbb52e8b0268e70ef92574c29544ac51d7438dea977d16b4ce446bf6b")
FILES = {"encoder-epoch-30-avg-1.int8.onnx": "encoder.onnx", "decoder-epoch-30-avg-1.onnx": "decoder.onnx",
         "joiner-epoch-30-avg-1.int8.onnx": "joiner.onnx", "tokens.txt": "tokens.txt", "bpe.model": "bpe.model"}
MACHINE = platform.machine()
LOAD_S = 90.0
WAIT_S = 20.0           # for one sentence, while he trains
RATE = 16000


class Problem(Exception):
    """Said to the user as it is."""


def installed():
    return os.path.isfile(os.path.join(DIR, "hear")) and os.path.isfile(os.path.join(DIR, "bpe.vocab"))


def _number(b, i):
    n = shift = 0
    while True:
        c = b[i] if i < len(b) else 0
        i += 1
        n |= (c & 127) << shift
        shift += 7
        if c < 128:
            return n, i


def vocabulary(b):
    """[(piece, score)] of a SentencePiece model: which bits of words the model writes with. Needed to tell it a name."""
    out, i = [], 0
    while i < len(b):
        key, i = _number(b, i)
        if key & 7 != 2:
            break                       # the pieces come first
        n, i = _number(b, i)
        m, i = b[i:i + n], i + n
        if key >> 3 != 1:
            continue
        j, piece, score = 0, "", 0.0
        while j < len(m):
            k, j = _number(m, j)
            if k & 7 == 2:
                n, j = _number(m, j)
                piece, j = m[j:j + n].decode("utf-8", "replace"), j + n
            elif k & 7 == 5:
                score, j = struct.unpack("<f", m[j:j + 4])[0], j + 4
            else:
                _, j = _number(m, j)
        out.append((piece, score))
    return out


def install(told=lambda text: None, fetch=None, unpack=None):
    """Download and build it. Nothing half done stays behind. Raises Problem."""
    import voice
    fetch, unpack = fetch or voice.fetch, unpack or voice._unpack
    if MACHINE not in PROGRAM:
        raise Problem("There is no better hearing for this kind of computer (%s)." % MACHINE)
    cc = shutil.which("gcc") or shutil.which("cc")
    if cc is None:
        raise Problem("The compiler is missing on him.")
    parent = os.path.dirname(DIR)
    tmp = None
    try:
        if not os.path.isdir(parent):
            os.makedirs(parent)
        tmp = tempfile.mkdtemp(prefix=".hearing-", dir=parent)
        got, new = os.path.join(tmp, "a"), os.path.join(tmp, "new")
        os.mkdir(new)
        fetch(PROGRAM[MACHINE][0], PROGRAM[MACHINE][1], got, lambda n: told("Program, %d MB" % (n >> 20)))
        unpack(got, new, lambda n: os.path.basename(n) if re.search(r"/lib/lib(?:onnxruntime|sherpa-onnx-c-api)\.so$", n) else None)
        fetch(HEADER[0], HEADER[1], os.path.join(tmp, "c-api.h"), lambda n: None)
        told("Building")
        p = subprocess.run([cc, "-O2", "-I", tmp, "-o", os.path.join(new, "hear"), os.path.join(HERE, "hear.c"), "-L", new, "-lsherpa-onnx-c-api", "-lonnxruntime",
                            "-Wl,-rpath,$ORIGIN", "-Wl,--allow-shlib-undefined"], stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=120)
        if p.returncode:
            raise Problem("It could not be built: %s" % p.stdout.decode("utf-8", "replace").strip()[-150:])
        fetch(MODEL[0], MODEL[1], got, lambda n: told("Model, %d of 296 MB" % (n >> 20)))
        told("Unpacking, a few minutes")
        unpack(got, new, lambda n: FILES.get(os.path.basename(n)))
        missing = [f for f in list(FILES.values()) + ["hear"] if not os.path.isfile(os.path.join(new, f))]
        if missing:
            raise Problem("The download is not complete: %s is missing." % missing[0])
        with open(os.path.join(new, "bpe.model"), "rb") as f:
            pieces = vocabulary(f.read())
        with open(os.path.join(new, "bpe.vocab"), "w", encoding="utf-8") as f:
            f.write("".join("%s\t%g\n" % p for p in pieces))
        told("Trying it")
        ear = Ear("twisty", new)
        try:
            ear.words(b"\0\0" * RATE)
        finally:
            ear.close()
        shutil.rmtree(DIR, ignore_errors=True)
        os.rename(new, DIR)
    except voice.Problem as e:
        raise Problem(str(e))
    except (OSError, IOError, EOFError, subprocess.SubprocessError, voice.tarfile.TarError) as e:
        raise Problem("There is no room for it on the SSD." if getattr(e, "errno", None) == 28 else "Could not install it: %s" % str(e)[:120])
    finally:
        if tmp:
            shutil.rmtree(tmp, ignore_errors=True)


class Ear(object):
    """The program, kept loaded."""

    def __init__(self, wake, folder=None, command=None):
        folder = folder or DIR
        self._hot = tempfile.NamedTemporaryFile("w", suffix=".txt", prefix="names-")
        self._hot.write(wake.upper() + "\n")
        self._hot.flush()
        cmd = command or [os.path.join(folder, "hear"), folder, self._hot.name, "2"]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self._lines = queue.Queue()
        t = threading.Thread(target=self._read, name="hearing")
        t.daemon = True
        t.start()
        try:
            self._line(LOAD_S)
        except Problem:
            self.close()
            raise

    def _read(self):
        for line in iter(self.proc.stdout.readline, b""):
            self._lines.put(line)
        self._lines.put(None)

    def _line(self, wait_s):
        try:
            line = self._lines.get(timeout=wait_s)
        except queue.Empty:
            raise Problem("His better hearing doesn't answer.")
        if line is None:
            raise Problem("His better hearing stopped (%s)." % self.proc.poll())
        try:
            return json.loads(line.decode("utf-8", "replace"))
        except ValueError:
            return {}

    def words(self, audio):
        """[(word in small letters, second in the sound at which it begins)] of 16 bit samples at 16 kHz."""
        audio = audio[-39 * RATE * 2:]
        try:
            self.proc.stdin.write(struct.pack("<i", len(audio) // 2) + audio[:len(audio) // 2 * 2])
            self.proc.stdin.flush()
        except (OSError, IOError, ValueError):
            raise Problem("His better hearing stopped.")
        got = self._line(WAIT_S)
        out = []
        for i, piece in enumerate(got.get("tokens") or []):
            at = (got.get("timestamps") or [0.0] * (i + 1))[i]
            if piece[:1] in (u"\u2581", " ") or not out:
                out.append([piece.lstrip(u"\u2581 "), at])
            else:
                out[-1][0] += piece
        return [(w.lower(), at) for w, at in out if w.strip()]

    def close(self):
        try:
            self.proc.kill()
        except OSError:
            pass
        self.proc.wait()
        for f in (self.proc.stdin, self._hot):
            try:
                f.close()
            except (OSError, IOError):
                pass
