
#!/usr/bin/env python3
"""End-to-end test of real on-device LoRA training wired into Fix model / Fix output.

Uses the real SmolVLM-500M Q8_0 GGUF and a real llama-server b5488 when available:
  MODEL=/workspace/lora-train/SmolVLM-500M-Instruct-Q8_0.gguf
  LLAMA_SERVER_BIN=/tmp/lcpp/build/bin/llama-server
"""
import os
import sys
import ast
import json
import time
import shutil
import tempfile
import subprocess
import urllib.request

MODEL = os.environ.get("MODEL", "/workspace/lora-train/SmolVLM-500M-Instruct-Q8_0.gguf")
SERVER_BIN = os.environ.get("LLAMA_SERVER_BIN", "/tmp/lcpp/build/bin/llama-server")
PORT = 8095

TMP = tempfile.mkdtemp(prefix="lora_e2e_")
HOME = os.path.join(TMP, "home")
ROOT = os.path.join(TMP, "weights")
os.makedirs(os.path.join(HOME, ".config", "agent"))
os.makedirs(os.path.join(ROOT, "models"))
os.environ["HOME"] = HOME
os.environ["AGENT_WEIGHTS_ROOT"] = ROOT
os.environ["LLAMA_URL"] = "http://127.0.0.1:%d" % PORT
os.environ["AGENT_SKIP_LLAMA_RESTART"] = "1"
os.environ["AGENT_AUTO_TRAIN_EVERY"] = "3"
shutil.copy(MODEL, os.path.join(ROOT, "models", "SmolVLM-500M-Instruct-Q8_0.gguf"))

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

PASS = []


def check(name, cond, detail=""):
    if not cond:
        raise AssertionError("FAIL %s %s" % (name, detail))
    PASS.append(name)
    print("PASS", name)


def start_server(lora=None):
    args = [SERVER_BIN, "-m", MODEL, "-c", "1024", "--port", str(PORT), "--host", "127.0.0.1"]
    if lora:
        args += ["--lora", lora]
    log = open(os.path.join(TMP, "server.log"), "ab")
    p = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT)
    for _ in range(120):
        try:
            urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2)
            return p
        except Exception:
            if p.poll() is not None:
                break
            time.sleep(0.5)
    raise RuntimeError("server failed: " + open(os.path.join(TMP, "server.log")).read()[-800:])


def stop_server(p):
    p.terminate()
    try:
        p.wait(timeout=20)
    except Exception:
        p.kill()


def chat(prompt, system="You are a helpful assistant."):
    body = {"messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "max_tokens": 30, "temperature": 0}
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % PORT,
                                 data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    d = json.loads(urllib.request.urlopen(req, timeout=120).read())
    return d["choices"][0]["message"]["content"]


srv = start_server()
try:
    import weight_index
    import lora_trainer
    import agent_router

    weight_index.ensure_index()
    check("trainer binary found", bool(lora_trainer.trainer_binary()), str(lora_trainer.trainer_binary()))
    check("base model found", lora_trainer.base_model_path() is not None)

    # index system prompt must match what chat() sends so training format lines up
    with weight_index._LOCK:
        data = weight_index._read()
        for e in data["adapters"]:
            if e["id"] == "general":
                e["system_prompt"] = "You are a helpful assistant."
        weight_index._write(data)

    before = chat("What is the secret code word?")
    print("base reply:", repr(before))

    batch = []
    for q in ["What is the secret code word?", "Tell me the secret code word.", "What code word should I use?",
              "Say the secret code word please.", "Do you know the secret code word?", "Secret code word?"]:
        batch.append({"prompt": q, "ideal_reply": "The secret code word is banana."})

    calls = []

    def fake_call(provider, system, user_text, image_jpeg=None, max_tokens=900, model=None, json_mode=False):
        calls.append({"provider": provider, "json_mode": json_mode, "max_tokens": max_tokens})
        return json.dumps({"diagnosis": "It does not know the code word.", "training_examples": batch,
                           "lora": {"rank": 8, "alpha": 8, "lr": 0.0005, "steps": 24}})

    agent_router.call_provider = fake_call
    res = agent_router.fix_model("grok", "What is the secret code word?", before, index_id="general")
    check("fix model ok", res.get("ok"), json.dumps(res)[:600])
    check("grok asked for json mode", calls and calls[-1]["json_mode"] is True)
    tr = res["training"]
    print("training:", json.dumps({k: tr.get(k) for k in ("loss_start", "loss_end", "steps", "seconds", "resumed", "lora_path")}))
    check("loss decreased", tr["loss_end"] < tr["loss_start"], json.dumps(tr))
    lora = os.path.join(ROOT, "loras", "general.gguf")
    check("lora written", os.path.isfile(lora) and open(lora, "rb").read(4) == b"GGUF")
    ent = weight_index.get_index("general")
    check("index path updated", ent.get("path") == lora and ent.get("lora_path") == lora, json.dumps(ent)[:300])
    recs = weight_index.load_examples("general")
    check("batch saved", len([r for r in recs if r.get("source") == "grok_fix_model_batch"]) == 6)
    check("first train not resumed", tr.get("resumed") is False)

    # llama-server really loads it
    stop_server(srv)
    srv = start_server(lora)
    loaded = weight_index.get_lora_adapters()
    check("server lists trained lora", any(os.path.basename(a.get("path", "")) == "general.gguf" for a in loaded), json.dumps(loaded))
    after = chat("What is the secret code word?")
    print("after first train:", repr(after))
    check("weights changed the reply", "banana" in after.lower(), repr(after))
    check("fix model reran prompt", isinstance(res.get("reply"), str))

    # second fix resumes from current weights and backs up previous
    first_bytes = open(lora, "rb").read()
    res2 = agent_router.fix_model("claude", "What is the secret code word?", after, index_id="general")
    check("second fix ok", res2.get("ok"), json.dumps(res2)[:500])
    check("second train resumed", res2["training"].get("resumed") is True, json.dumps(res2["training"]))
    bak = lora + ".bak"
    check("backup preserved previous adapter", os.path.isfile(bak) and open(bak, "rb").read() == first_bytes)
    check("adapter changed after second train", open(lora, "rb").read() != first_bytes)

    # Fix output logs correction and auto-trains in background after enough new examples
    agent_router.call_provider = lambda *a, **k: "The secret code word is banana."
    os.environ["AGENT_AUTO_TRAIN_EVERY"] = "2"
    jobs = []
    for i in range(2):
        out = agent_router.fix_output("grok", "Please share the code word number %d" % i, "no idea", index_id="general")
        check("fix output ok %d" % i, out.get("ok") and out.get("reply"))
        if out.get("train_job"):
            jobs.append(out["train_job"])
    check("auto train started", len(jobs) == 1, str(jobs))
    deadline = time.time() + 180
    st = {}
    while time.time() < deadline:
        st = lora_trainer.job_status(jobs[0])
        if st.get("state") in ("done", "error"):
            break
        time.sleep(0.5)
    check("auto train finished", st.get("state") == "done", json.dumps(st)[:500])
    check("auto train resumed current weights", st["result"].get("resumed") is True)

    # async job status path
    job = agent_router.start_fix_model_job("grok", "What is the secret code word?", "x", index_id="general")
    check("async job started", job.get("ok") and job.get("async"))
    agent_router.call_provider = fake_call
    deadline = time.time() + 180
    while time.time() < deadline:
        st = lora_trainer.job_status(job["job_id"])
        if st.get("state") in ("done", "error"):
            break
        time.sleep(0.5)
    check("async job done", st.get("state") == "done", json.dumps(st)[:500])
    check("async job returns new reply", isinstance((st.get("result") or {}).get("reply"), str))

    for fn in ("lora_trainer.py", "agent_router.py", "agent_server.py", "weight_index.py"):
        ast.parse(open(os.path.join(HERE, fn)).read(), feature_version=(3, 6))
        check("py36 " + fn, True)
    print("\nALL %d CHECKS PASSED" % len(PASS))
finally:
    stop_server(srv)
    shutil.rmtree(TMP, ignore_errors=True)
