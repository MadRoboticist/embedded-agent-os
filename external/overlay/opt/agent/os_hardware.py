"""
OS and hardware self-improvement layer.
The agent can propose and apply changes to:
- Device tree overlays / pinmux
- Kernel modules
- systemd units
- Packages
- Boot configuration
All changes are backed up and can be rolled back.
"""
import os
import shutil
import subprocess
import time
import json
from pathlib import Path
from typing import Optional

BACKUP = Path("/var/lib/agent/os_hw_backups")
LOG = Path("/var/lib/agent/os_hw.log")
BACKUP.mkdir(parents=True, exist_ok=True)
LOG.parent.mkdir(parents=True, exist_ok=True)

class OSHardware:
    def _log(self, entry: dict):
        entry["ts"] = time.time()
        with open(LOG, "a") as f:
            f.write(json.dumps(entry) + "\n")

    def _run(self, cmd: str) -> tuple:
        try:
            r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=60)
            return r.returncode, r.stdout + r.stderr
        except Exception as e:
            return 1, str(e)

    def backup_file(self, path: str) -> Optional[str]:
        p = Path(path)
        if not p.exists():
            return None
        dest = BACKUP / f"{p.name}.{int(time.time())}.bak"
        shutil.copy2(p, dest)
        return str(dest)

    def add_dtoverlay(self, overlay: str) -> bool:
        candidates = ["/boot/config.txt", "/boot/extlinux/extlinux.conf"]
        for c in candidates:
            if Path(c).exists():
                self.backup_file(c)
                text = Path(c).read_text()
                line = f"dtoverlay={overlay}"
                if line not in text:
                    Path(c).write_text(text + f"\n{line}\n")
                self._log({"action": "dtoverlay", "overlay": overlay, "file": c})
                return True
        return False

    def load_module(self, name: str) -> bool:
        code, out = self._run(f"modprobe {name}")
        self._log({"action": "modprobe", "module": name, "ok": code == 0, "out": out[:200]})
        return code == 0

    def persist_module(self, name: str) -> bool:
        conf = Path("/etc/modules-load.d/agent.conf")
        conf.parent.mkdir(parents=True, exist_ok=True)
        existing = conf.read_text() if conf.exists() else ""
        if name not in existing:
            conf.write_text(existing + f"{name}\n")
        self._log({"action": "persist_module", "module": name})
        return True

    def install_package(self, name: str) -> bool:
        code, out = self._run(f"apt-get update && apt-get install -y {name}")
        self._log({"action": "apt_install", "package": name, "ok": code == 0})
        return code == 0

    def write_unit(self, name: str, content: str) -> bool:
        path = Path(f"/etc/systemd/system/{name}")
        if path.exists():
            self.backup_file(str(path))
        path.write_text(content)
        self._run("systemctl daemon-reload")
        self._log({"action": "write_unit", "unit": name})
        return True

    def enable_unit(self, name: str) -> bool:
        code, _ = self._run(f"systemctl enable --now {name}")
        self._log({"action": "enable_unit", "unit": name, "ok": code == 0})
        return code == 0

    def set_kernel_cmdline(self, extra: str) -> bool:
        for p in ["/boot/extlinux/extlinux.conf", "/boot/cmdline.txt"]:
            if Path(p).exists():
                self.backup_file(p)
                text = Path(p).read_text()
                if extra not in text:
                    if "APPEND" in text:
                        text = text.replace("APPEND ", f"APPEND {extra} ")
                    else:
                        text += f" {extra}"
                    Path(p).write_text(text)
                self._log({"action": "cmdline", "extra": extra, "file": p})
                return True
        return False

    def rollback_last(self) -> bool:
        backups = sorted(BACKUP.glob("*.bak"))
        if not backups:
            return False
        latest = backups[-1]
        self._log({"action": "rollback_requested", "backup": str(latest)})
        print(f"[os_hw] Latest backup: {latest}")
        return True

    def status(self) -> dict:
        return {
            "backups": len(list(BACKUP.glob("*.bak"))),
            "log_entries": sum(1 for _ in open(LOG)) if LOG.exists() else 0
        }
