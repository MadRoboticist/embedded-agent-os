"""
Self-improvement for the agent-as-OS.
Can modify its own code, drivers, and service scripts with backup + rollback.
Uses Grok when confidence is low, stores outcomes in knowledge base.
"""
import os
import shutil
import time
import json
from pathlib import Path
from typing import Optional, List

AGENT_DIR = Path("/opt/agent")
BACKUP_DIR = Path("/var/lib/agent/backups")
LOG_FILE = Path("/var/lib/agent/self_mod.log")

class SelfOS:
    def __init__(self, grok_client=None, knowledge=None):
        self.grok = grok_client
        self.kb = knowledge
        BACKUP_DIR.mkdir(parents=True, exist_ok=True)
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)

    def _log(self, entry: dict):
        entry["ts"] = time.time()
        with open(LOG_FILE, "a") as f:
            f.write(json.dumps(entry) + "\n")
        if self.kb:
            self.kb.add(
                f"self-mod: {entry.get('file','')}",
                json.dumps(entry),
                source="self_os"
            )

    def backup(self, path: Path) -> Optional[Path]:
        if not path.exists():
            return None
        stamp = time.strftime("%Y%m%d_%H%M%S")
        dest = BACKUP_DIR / f"{path.name}.{stamp}.bak"
        shutil.copy2(path, dest)
        backups = sorted(BACKUP_DIR.glob(f"{path.name}.*.bak"))
        for old in backups[:-5]:
            old.unlink()
        return dest

    def apply_change(self, rel_path: str, new_content: str, reason: str = "") -> bool:
        target = AGENT_DIR / rel_path
        if not str(target.resolve()).startswith(str(AGENT_DIR.resolve())):
            print("[self] Refusing path outside agent dir")
            return False

        backup_path = self.backup(target)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(new_content)
            if target.suffix == ".py":
                import py_compile
                py_compile.compile(str(target), doraise=True)
            self._log({
                "action": "apply",
                "file": rel_path,
                "reason": reason,
                "backup": str(backup_path) if backup_path else None,
                "success": True
            })
            print(f"[self] Applied change to {rel_path}")
            return True
        except Exception as e:
            print(f"[self] Apply failed: {e}")
            if backup_path and backup_path.exists():
                shutil.copy2(backup_path, target)
                print("[self] Rolled back")
            self._log({
                "action": "apply",
                "file": rel_path,
                "reason": reason,
                "error": str(e),
                "success": False
            })
            return False

    def request_improvement(self, file_rel: str, goal: str) -> bool:
        target = AGENT_DIR / file_rel
        if not target.exists():
            print(f"[self] {file_rel} not found")
            return False
        current = target.read_text()
        prompt = (
            f"Improve the following Python file for an embedded agentic OS.\n"
            f"Goal: {goal}\n"
            f"Keep it compatible with the existing interfaces.\n"
            f"Return ONLY the complete new file content.\n\n"
            f"--- CURRENT FILE ---\n{current[:4000]}\n"
        )
        new_content = None
        if self.grok and self.grok.available():
            new_content = self.grok.query(prompt)
        if not new_content:
            print("[self] No improvement generated")
            return False
        if "```" in new_content:
            lines = new_content.splitlines()
            cleaned = []
            inside = False
            for line in lines:
                if line.strip().startswith("```"):
                    inside = not inside
                    continue
                if inside or not line.strip().startswith("```"):
                    cleaned.append(line)
            new_content = "\n".join(cleaned)
        return self.apply_change(file_rel, new_content, reason=goal)

    def rollback_last(self, file_rel: str) -> bool:
        target = AGENT_DIR / file_rel
        backups = sorted(BACKUP_DIR.glob(f"{target.name}.*.bak"))
        if not backups:
            print("[self] No backup found")
            return False
        latest = backups[-1]
        shutil.copy2(latest, target)
        self._log({"action": "rollback", "file": file_rel, "from": str(latest)})
        print(f"[self] Rolled back {file_rel}")
        return True

    def list_recent(self, n: int = 10) -> List[dict]:
        if not LOG_FILE.exists():
            return []
        lines = LOG_FILE.read_text().splitlines()
        return [json.loads(l) for l in lines[-n:]]
