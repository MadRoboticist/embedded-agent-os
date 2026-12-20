"""
Internet-aware updater for the agentic OS.
When online, fetches:
- Latest agent code / drivers from GitHub
- Optional model weights
- Additional Python packages or driver modules
Safe and optional — never blocks boot if offline.
"""
import os
import sys
import json
import urllib.request
import urllib.error
import subprocess
import shutil
from pathlib import Path

AGENT_DIR = Path("/opt/agent")
UPDATE_MARKER = Path("/var/lib/agent/last_update")
GITHUB_RAW = "https://raw.githubusercontent.com/MadRoboticist/embedded-adaptive-llm-bot/main"
OS_RAW = "https://raw.githubusercontent.com/MadRoboticist/embedded-agent-os/main"

def is_online(timeout=3) -> bool:
    try:
        urllib.request.urlopen("https://github.com", timeout=timeout)
        return True
    except Exception:
        return False

def fetch_url(url: str, dest: Path) -> bool:
    try:
        dest.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, dest)
        return True
    except Exception as e:
        print(f"[updater] Failed {url}: {e}")
        return False

def update_drivers():
    """Pull latest hardware drivers and interface from the OS repo overlay."""
    files = [
        "external/overlay/opt/agent/hardware/drivers.py",
        "external/overlay/opt/agent/hardware/interface.py",
    ]
    updated = 0
    for f in files:
        url = f"{OS_RAW}/{f}"
        dest = AGENT_DIR / "hardware" / Path(f).name
        if fetch_url(url, dest):
            updated += 1
    return updated

def update_core_files():
    """Optionally refresh key Python files from the bot repo."""
    files = ["agent.py", "agentic.py", "model.py", "trainer.py"]
    updated = 0
    for f in files:
        url = f"{GITHUB_RAW}/{f}"
        dest = AGENT_DIR / f
        if fetch_url(url, dest):
            updated += 1
    return updated

def pip_install_if_needed(packages):
    """Install extra Python packages when online (best-effort)."""
    for pkg in packages:
        try:
            subprocess.run(
                [sys.executable, "-m", "pip", "install", "--user", pkg],
                capture_output=True, timeout=60
            )
        except Exception:
            pass

def run_update(force=False):
    if not is_online():
        print("[updater] Offline — skipping update")
        return False

    print("[updater] Online — checking for updates...")
    UPDATE_MARKER.parent.mkdir(parents=True, exist_ok=True)

    drivers = update_drivers()
    core = update_core_files()

    with open(UPDATE_MARKER, "w") as f:
        json.dump({"drivers": drivers, "core": core}, f)

    print(f"[updater] Done (drivers={drivers}, core={core})")
    return True

if __name__ == "__main__":
    run_update()
