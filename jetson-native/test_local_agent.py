#!/usr/bin/env python3
"""
Tests for simple drawing functions, grammar fallback, vision_overlay routing,
local agent tool loop, web_trainer, and multimodal image_emb LoRA training.

Python 3.6 compatible. Stdlib only.
"""
import ast
import json
import math
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

TMP_ROOT = tempfile.mkdtemp(prefix="tx1_local_agent_test_")
os.environ["AGENT_WEIGHTS_ROOT"] = TMP_ROOT

import weight_index
import lora_trainer
import agent_router
import web_trainer
import local_agent

PASSED = 0
FAILED = 0


def check(name, cond, detail=""):
    global PASSED, FAILED
    if cond:
        PASSED += 1
        print("PASS %s" % name)
    else:
        FAILED += 1
        print("FAIL %s%s" % (name, (": " + str(detail)) if detail else ""))


def py36_ast_check(path):
    with open(path, "r") as f:
        src = f.read()
    tree = ast.parse(src, filename=path)
    for node in ast.walk(tree):
        if type(node).__name__ == "NamedExpr":
            return False, "NamedExpr (:=) not in Python 3.6"
        if isinstance(node, ast.arguments) and getattr(node, "posonlyargs", None):
            return False, "posonlyargs not in Python 3.6"
        if type(node).__name__ == "Match":
            return False, "match statement not in Python 3.6"
    return True, "ok"


def main():
    try:
        weight_index.ensure_index()

        # 1. Drawing function parser tests
        c, ov, clr = agent_router.parse_overlays_ex(
            'There is the fireplace.\ndraw_circle(480, 520, 75, "fireplace", "red")'
        )
        check("draw_circle parsed", len(ov) == 1 and ov[0]["type"] == "circle" and ov[0]["x"] == 480.0 and ov[0]["r"] == 75.0 and ov[0]["label"] == "fireplace" and ov[0]["color"] == "#ef4444", ov)
        check("draw_circle stripped from prose", "draw_circle" not in c and "fireplace" in c and not clr, c)

        c, ov, clr = agent_router.parse_overlays_ex(
            'draw_circle(cx=300, cy=400, r=50, label="cup", color="green")\n'
            'draw_box(100, 200, 150, 120, "box", "#38bdf8")\n'
            'draw_line(10, 20, 300, 400, "edge", "yellow")\n'
            'draw_label(500, 100, "top", "white")'
        )
        types = [x["type"] for x in ov]
        check("all draw_* shapes parsed", types == ["circle", "box", "line", "label"], types)
        check("named colors mapped", ov[0]["color"] == "#22c55e" and ov[2]["color"] == "#facc15", ov)

        c, ov, clr = agent_router.parse_overlays_ex("Clearing it now.\nclear_overlay()")
        check("clear_overlay flag set", clr is True and len(ov) == 0 and "clear_overlay" not in c, (c, ov, clr))

        # 0..1 fractional coordinates auto-scaled to 0..1000
        _, ov, _ = agent_router.parse_overlays_ex('draw_circle(0.5, 0.4, 0.1, "mid")')
        check("fractional 0..1 coords scaled", len(ov) == 1 and ov[0]["x"] == 500.0 and ov[0]["y"] == 400.0 and ov[0]["r"] == 100.0, ov)

        # Raw JSON fallback (object & array, no OVERLAY: prefix)
        c, ov, _ = agent_router.parse_overlays_ex(
            'Sure, here is the box: {"type": "box", "x": 250, "y": 300, "w": 200, "h": 150, "label": "item", "color": "#38bdf8"}'
        )
        check("raw JSON object fallback", len(ov) == 1 and ov[0]["type"] == "box" and ov[0]["x"] == 250.0, ov)
        check("raw JSON object stripped from prose", "{" not in c and "Sure, here is the box:" in c, c)

        c, ov, _ = agent_router.parse_overlays_ex('```json\n[{"type":"circle","x":400,"y":500,"r":60,"label":"mug"}]\n```')
        check("raw JSON fenced array fallback", len(ov) == 1 and ov[0]["type"] == "circle" and ov[0]["label"] == "mug", ov)
        check("raw JSON fenced array stripped", "{" not in c and "```" not in c, c)

        # <overlay> XML tag compatibility
        c, ov, _ = agent_router.parse_overlays_ex(
            'Look here. <overlay>[{"type":"box","x":10,"y":20,"w":30,"h":40,"label":"tag"}]</overlay>'
        )
        check("XML <overlay> JSON compatibility", len(ov) == 1 and ov[0]["label"] == "tag" and "<overlay>" not in c, (c, ov))

        # Classic OVERLAY: [...] compatibility
        c, ov = agent_router.parse_overlays(
            'Found it.\nOVERLAY: [{"type":"arrow","x1":100,"y1":100,"x2":200,"y2":200,"label":"here"}]'
        )
        check("classic OVERLAY: compatibility", len(ov) == 1 and ov[0]["type"] == "arrow" and "OVERLAY" not in c, (c, ov))

        # 2. Routing fix: fireplace drawing prompt -> vision_overlay, no bogus auto-index
        prompt = "do you know how to produce the JSON to draw on the video? If so, draw a small circle near the fireplace"
        kw = agent_router.keyword_route(prompt)
        dec = agent_router.apply_auto_index(prompt, kw)
        check("fireplace prompt routes to vision_overlay", dec["index"] == "vision_overlay" and dec["use_vision"] is True, dec)
        check("fireplace prompt does not mint bogus index", dec["auto_created_index"] is False and weight_index.get_index("produce_json_small") is None, dec)

        # 3. Grammar-constrained llama_chat + graceful fallback
        calls = []
        orig_post = agent_router._post_json
        def fake_post(url, payload, headers=None, timeout=120):
            calls.append(dict(payload))
            if "grammar" in payload:
                raise RuntimeError("HTTP 400 grammar unsupported on multimodal")
            return {"choices": [{"message": {"content": 'draw_circle(500, 500, 60, "test", "red")'}}]}
        agent_router._post_json = fake_post
        try:
            rep = agent_router.llama_chat([{"role": "user", "content": "draw"}], grammar=agent_router.DRAWING_GBNF)
            check("llama_chat grammar fallback retries cleanly", len(calls) == 2 and "grammar" in calls[0] and "grammar" not in calls[1] and "draw_circle" in rep, (calls, rep))
        finally:
            agent_router._post_json = orig_post

        # 4. Local agent direct command detection & tool parsing
        d1 = local_agent.detect_direct_command("/learn CNC endmills")
        check("detect /learn", d1 and d1["tool"] == "learn_index" and d1["args"]["topic"] == "CNC endmills" and d1["args"]["include_images"] is True, d1)
        d2 = local_agent.detect_direct_command("learn about brushless gimbals from the web")
        check("detect NL learn from web", d2 and d2["tool"] == "learn_index" and d2["args"]["topic"] == "brushless gimbals", d2)
        d3 = local_agent.detect_direct_command("train a new index for soldering joints")
        check("detect NL train new index", d3 and d3["tool"] == "learn_index" and d3["args"]["topic"] == "soldering joints", d3)
        d4 = local_agent.detect_direct_command("/learn harmonic drives --no-images")
        check("detect /learn --no-images", d4 and d4["args"]["include_images"] is False and d4["args"]["topic"] == "harmonic drives", d4)
        d5 = local_agent.detect_direct_command("clear overlay")
        check("detect clear overlay", d5 and d5["tool"] == "clear_overlay", d5)

        tc = local_agent.parse_tool_calls('Let me check. web_search("stepper motor microstepping")')
        check("parse web_search tool call", len(tc) == 1 and tc[0]["tool"] == "web_search" and tc[0]["args"]["query"] == "stepper motor microstepping", tc)
        tc2 = local_agent.parse_tool_calls('learn_index("red fox", "red fox animal", true)')
        check("parse learn_index tool call", len(tc2) == 1 and tc2[0]["tool"] == "learn_index" and tc2[0]["args"]["topic"] == "red fox", tc2)

        # Bounded 2-step local agent loop with mocked web_search & llama_chat
        orig_ws = web_trainer.web_search
        orig_exec = agent_router.execute
        orig_handle = agent_router.handle_chat
        exec_calls = []
        web_trainer.web_search = lambda q, max_results=4: [{"title": "Stepper Motor", "snippet": "A brushless DC motor dividing a full rotation into equal steps.", "url": "https://example.org"}]
        agent_router.handle_chat = lambda text, **kw: {
            "reply": 'web_search("stepper motor")',
            "raw_reply": 'web_search("stepper motor")',
            "overlays": [],
            "source": "local",
            "index": "general",
            "error": None,
        }
        def fake_exec(prompt, idx, uv, **kw):
            exec_calls.append(prompt)
            return ("A stepper motor divides a full rotation into equal steps.", {"detail": "base"}, [])
        agent_router.execute = fake_exec
        try:
            res = local_agent.handle_local_chat("what is a stepper motor?")
            check("2-step local tool loop executes and summarizes", res["tool_used"] == "web_search" and "equal steps" in res["reply"] and len(exec_calls) == 1, res)
        finally:
            web_trainer.web_search = orig_ws
            agent_router.execute = orig_exec
            agent_router.handle_chat = orig_handle

        # Direct /learn trigger starts background job via web_trainer
        orig_start = web_trainer.start_web_learn_job
        web_trainer.start_web_learn_job = lambda topic, query=None, include_images=True: {
            "ok": True, "job_id": "job_test_1", "index": "red_fox", "created_index": True, "topic": topic
        }
        try:
            res = local_agent.handle_local_chat("/learn red fox")
            check("/learn triggers web_trainer job locally", res.get("train_job_id") == "job_test_1" and res.get("source") == "local" and res.get("index") == "red_fox", res)
        finally:
            web_trainer.start_web_learn_job = orig_start

        # 5. lora_trainer.training_pairs + build_samples with image_emb
        emb_file = os.path.join(TMP_ROOT, "sample_vis.emb.bin")
        with open(emb_file, "wb") as f:
            vals = [0.04 * math.sin(i * 0.11) for i in range(8 * 960)]
            f.write(struct.pack("<%df" % len(vals), *vals))
        weight_index.log_example("general", {
            "type": "web_learn_example",
            "prompt": "What do you see in this image?",
            "ideal_reply": "This is a red fox.",
            "image_emb": emb_file,
        })
        pairs = lora_trainer.training_pairs("general")
        check("training_pairs preserves web_learn_example image_emb", any(p.get("image_emb") == emb_file for p in pairs), pairs)

        orig_tok = lora_trainer.tokenize
        lora_trainer.tokenize = lambda txt, base_url=None, timeout=30: [1] + [10 + (i % 50) for i in range(max(2, len(txt) // 6))]
        try:
            samples = lora_trainer.build_samples("general", [p for p in pairs if p.get("image_emb") == emb_file])
            check("build_samples attaches image_emb & image_pos", len(samples) == 1 and samples[0].get("image_emb") == emb_file and isinstance(samples[0].get("image_pos"), int), samples)
        finally:
            lora_trainer.tokenize = orig_tok

        # 6. Real tx1-lora-train run with image_emb binary on SmolVLM-500M (if model present)
        model_path = "/workspace/lora-train/SmolVLM-500M-Instruct-Q8_0.gguf"
        trainer_bin = os.path.join(HERE, "lora", "tx1-lora-train")
        if os.path.isfile(model_path) and os.path.isfile(trainer_bin):
            spath = os.path.join(TMP_ROOT, "vis_samples.json")
            out_gguf = os.path.join(TMP_ROOT, "vis_out.gguf")
            with open(spath, "w") as f:
                json.dump({"samples": [{"tokens": [1, 42, 100, 200, 300, 400, 500, 600], "loss_from": 4, "image_emb": emb_file, "image_pos": 2}]}, f)
            proc = subprocess.run(
                [trainer_bin, "--model", model_path, "--samples", spath, "--out", out_gguf,
                 "--rank", "4", "--alpha", "4", "--lr", "5e-4", "--steps", "3",
                 "--threads", "4", "--lora-layers", "4", "--targets", "q,v"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True,
            )
            ok_train = False
            detail = proc.stderr[-300:]
            if proc.returncode == 0 and os.path.isfile(out_gguf):
                jlines = [l for l in proc.stdout.splitlines() if l.strip().startswith("{")]
                if jlines:
                    summ = json.loads(jlines[-1])
                    ok_train = summ.get("ok") and summ.get("loss_end", 999) < summ.get("loss_start", 0)
                    detail = "%.4f -> %.4f" % (summ.get("loss_start", 0), summ.get("loss_end", 0))
            check("tx1-lora-train multimodal image_emb loss drops", ok_train, detail)

        # 7. Python 3.6 AST checks on all modified/added .py files
        for fname in (
            "agent_router.py", "weight_index.py", "lora_trainer.py",
            "agent_server.py", "local_agent.py", "web_trainer.py", "test_local_agent.py"
        ):
            ok_ast, msg = py36_ast_check(os.path.join(HERE, fname))
            check("py36 ast " + fname, ok_ast, msg)

        # 8. bash -n on setup_lora_trainer.sh
        bp = subprocess.run(["bash", "-n", os.path.join(HERE, "setup_lora_trainer.sh")],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, universal_newlines=True)
        check("bash -n setup_lora_trainer.sh", bp.returncode == 0, bp.stderr)

    finally:
        shutil.rmtree(TMP_ROOT, ignore_errors=True)

    print("")
    if FAILED:
        print("FAILED %d, PASSED %d" % (FAILED, PASSED))
        sys.exit(1)
    print("ALL %d CHECKS PASSED" % PASSED)


if __name__ == "__main__":
    main()
