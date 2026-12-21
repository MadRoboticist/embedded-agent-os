#!/usr/bin/env python3
"""
Agent OS main entry point for Jetson TX1 (and compatible boards).
The agent IS the OS: it boots, introduces itself to the world and its local brain,
monitors hardware, accepts direction, and runs agentically.
Uses open-weights TinyLLM (from embedded-adaptive-llm-bot) when available;
falls back to Grok only on low confidence or when local model unavailable.
Starting with keyboard + monitor; expandable to sensors/actuators.
"""
import os
import sys
import time
import json
import subprocess
from pathlib import Path

# Prefer the bot code if present in the same directory or /opt/agent-os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, "/opt/agent-os")
sys.path.insert(0, "/opt/agent")

def say(msg):
    print(f"agent> {msg}")
    sys.stdout.flush()

def get_key():
    k = os.environ.get("XAI_API_KEY", "").strip()
    if k:
        return k
    p = Path.home() / ".xai_key"
    return p.read_text().strip() if p.exists() else ""

def probe_world():
    """Simple hardware/world discovery for introduction."""
    info = {
        "hostname": subprocess.getoutput("hostname").strip() or "unknown",
        "user": os.environ.get("USER", "root"),
        "has_display": bool(os.environ.get("DISPLAY") or Path("/dev/fb0").exists()),
        "has_keyboard": True,  # assumed for now
        "i2c": Path("/dev/i2c-0").exists() or Path("/dev/i2c-1").exists(),
        "serial": any(Path("/dev").glob("ttyUSB*")) or Path("/dev/ttyAMA0").exists(),
        "camera": Path("/dev/video0").exists(),
        "pwm": Path("/sys/class/pwm").exists(),
        "online": subprocess.call("ping -c 1 -W 2 8.8.8.8 >/dev/null 2>&1", shell=True) == 0,
        "cpu_temp": "?",
        "gpu": "none"
    }
    try:
        t = Path("/sys/class/thermal/thermal_zone0/temp").read_text().strip()
        info["cpu_temp"] = f"{int(t)//1000}C"
    except Exception:
        pass
    try:
        import torch
        info["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu-only"
        info["torch"] = True
    except Exception:
        info["torch"] = False
    return info

def introduce(info, bot_ready=False):
    say("=== Agent OS waking up on Jetson TX1 ===")
    say(f"Hello. I am the embedded agent OS running on {info['hostname']}.")
    say("I am the primary system. Keyboard and monitor are my current interface to the world.")
    say(f"Hardware snapshot: display={info['has_display']}, i2c={info['i2c']}, camera={info['camera']}, online={info['online']}, temp={info['cpu_temp']}")
    if info.get("torch"):
        say(f"Local brain: open-weights TinyLLM ready on {info['gpu']}.")
        say("I will use my local model first and only query Grok when confidence is low.")
    else:
        say("Local open-weights model not loaded (torch missing). Using Grok or simple responses until installed.")
        say("Tip: on TX2 or with CUDA, install torch and place models/tiny_llm.pt for full local brain.")
    if get_key():
        say("Grok fallback available (XAI_API_KEY set).")
    else:
        say("No Grok key yet. Set XAI_API_KEY or ~/.xai_key for fallback.")
    say("I can observe, plan, act, self-improve, and accept goals or direction.")
    say("Type 'help' for monitoring and control options. Starting interactive loop...")
    say("")

def try_load_bot():
    try:
        from agent import AdaptiveBot
        bot = AdaptiveBot(conf_threshold=-1.5)
        return bot
    except Exception as e:
        say(f"Could not load full AdaptiveBot: {e}")
        return None

def simple_respond(query, info):
    """Fallback when no local model."""
    q = query.lower()
    if "status" in q or "hello" in q:
        return "I am the Agent OS. Keyboard/monitor active. Local model pending torch. Ready for goals."
    if "goal" in q:
        return "Tell me a goal with 'goal <text>' or just describe what you want me to do."
    return "Local brain offline. Install torch for open-weights model, or set Grok key. I can still monitor hardware."

def main():
    info = probe_world()
    introduce(info)
    bot = try_load_bot()
    mission_file = Path("/opt/agent-os/mission.json")
    if not mission_file.exists():
        mission_file = Path("/opt/agent/mission.json")
    goal = ""
    if mission_file.exists():
        try:
            goal = json.loads(mission_file.read_text()).get("goal", "")
            if goal:
                say(f"Loaded existing goal: {goal}")
        except Exception:
            pass

    say("Monitoring loop active. Available: status | observe | goal <text> | agent <goal> | chat <query> | quit")
    while True:
        try:
            line = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            say("Shutting down agent OS.")
            break
        if not line:
            continue
        low = line.lower()
        if low in ("quit", "exit", "bye"):
            say("Goodbye. The OS remains ready for next boot.")
            break
        if low == "help":
            say("Commands:")
            say("  status     - show hardware, model, goal")
            say("  observe    - current sensor snapshot")
            say("  goal <t>   - set high-level goal")
            say("  agent <g>  - run agentic plan/act cycle on goal")
            say("  chat <q>   - ask local model (Grok on low conf)")
            say("  quit")
            continue
        if low == "status":
            say(f"Goal: {goal or 'none'}")
            say(f"World: {json.dumps({k: info[k] for k in info if k in ('has_display','camera','online','cpu_temp','gpu')})}")
            say(f"Local model: {'yes' if bot else 'no (torch or import failed)'}")
            say(f"Grok: {'yes' if get_key() else 'no'}")
            continue
        if low == "observe":
            if bot and hasattr(bot, 'hardware'):
                obs = bot.hardware.observe()
                say(f"Observation: {json.dumps(obs, default=str)[:300]}")
            else:
                say(f"Basic probe: {json.dumps(info)}")
            continue
        if low.startswith("goal "):
            goal = line[5:].strip()
            try:
                mission_file.parent.mkdir(parents=True, exist_ok=True)
                mission_file.write_text(json.dumps({"goal": goal, "mode": "os", "updated": time.time()}, indent=2))
                say(f"Goal set: {goal}")
            except Exception as e:
                say(f"Could not save goal: {e}")
            continue
        if low.startswith("agent "):
            g = line[6:].strip() or goal
            if not g:
                say("No goal set. Use 'goal <text>' first.")
                continue
            if bot and hasattr(bot, 'agentic'):
                say(f"Running agentic cycle for: {g}")
                bot.agentic.run(g, max_steps=4)
            else:
                say("Full agentic layer needs the AdaptiveBot. Install torch and ensure bot code is present.")
            continue
        if low.startswith("chat ") or (bot and not low.startswith("agent")):
            q = line[5:].strip() if low.startswith("chat ") else line
            if bot:
                ans = bot.answer(q)
                say(ans)
            else:
                say(simple_respond(q, info))
            continue
        say("Unknown. Type 'help'.")

if __name__ == "__main__":
    main()
