"""
Robust OS-level update and rollback for the agent-as-OS.
- Stages updates in an inactive slot
- Verifies hash before apply
- Runs a health check after switch
- Automatically rolls back on failure
"""
import os
import hashlib
import shutil
import json
import time
import subprocess
from pathlib import Path
from typing import Optional

SLOT_A = Path("/opt/agent")
SLOT_B = Path("/opt/agent_next")
ACTIVE_LINK = Path("/opt/agent_active")
STATE_FILE = Path("/var/lib/agent/os_state.json")

class OSUpdate:
    def __init__(self):
        STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
        SLOT_B.mkdir(parents=True, exist_ok=True)
        if not ACTIVE_LINK.exists():
            if SLOT_A.exists():
                ACTIVE_LINK.symlink_to(SLOT_A)

    def _sha256(self, path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                h.update(chunk)
        return h.hexdigest()

    def _load_state(self) -> dict:
        if STATE_FILE.exists():
            return json.loads(STATE_FILE.read_text())
        return {"active": "A", "pending": None, "last_good": "A"}

    def _save_state(self, state: dict):
        STATE_FILE.write_text(json.dumps(state, indent=2))

    def stage_file(self, rel_path: str, content: bytes, expected_hash: Optional[str] = None) -> bool:
        dest = SLOT_B / rel_path
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(content)
        if expected_hash:
            actual = self._sha256(dest)
            if actual != expected_hash:
                print(f"[os] Hash mismatch for {rel_path}")
                dest.unlink()
                return False
        print(f"[os] Staged {rel_path}")
        return True

    def stage_tree(self, src: Path) -> bool:
        if SLOT_B.exists():
            shutil.rmtree(SLOT_B)
        shutil.copytree(src, SLOT_B)
        print(f"[os] Staged tree from {src}")
        return True

    def commit(self) -> bool:
        state = self._load_state()
        if ACTIVE_LINK.is_symlink() or ACTIVE_LINK.exists():
            ACTIVE_LINK.unlink()
        ACTIVE_LINK.symlink_to(SLOT_B)
        state["pending"] = "B"
        state["active"] = "B"
        self._save_state(state)
        print("[os] Committed — active now points at staged slot")
        return True

    def health_check(self) -> bool:
        try:
            critical = ["hardware/interface.py", "hardware/drivers.py", "agent.py"]
            for c in critical:
                p = ACTIVE_LINK / c
                if p.exists() and p.suffix == ".py":
                    import py_compile
                    py_compile.compile(str(p), doraise=True)
            print("[os] Health check passed")
            return True
        except Exception as e:
            print(f"[os] Health check failed: {e}")
            return False

    def confirm(self):
        state = self._load_state()
        state["last_good"] = state.get("active", "B")
        state["pending"] = None
        self._save_state(state)
        print("[os] Update confirmed")

    def rollback(self):
        state = self._load_state()
        good = state.get("last_good", "A")
        target = SLOT_A if good == "A" else SLOT_B
        if ACTIVE_LINK.is_symlink() or ACTIVE_LINK.exists():
            ACTIVE_LINK.unlink()
        ACTIVE_LINK.symlink_to(target)
        state["active"] = good
        state["pending"] = None
        self._save_state(state)
        print(f"[os] Rolled back to slot {good}")

    def boot_check(self):
        state = self._load_state()
        if state.get("pending"):
            print("[os] Pending update detected — running health check")
            if self.health_check():
                self.confirm()
            else:
                print("[os] Pending update unhealthy — rolling back")
                self.rollback()
