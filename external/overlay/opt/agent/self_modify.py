"""Actually rewrite own source and signal reload."""
import os
import shutil
import time

AGENT_DIR = "/opt/agent-os"
BACKUP = "/var/lib/agent/backups"

def backup(path):
    os.makedirs(BACKUP, exist_ok=True)
    if os.path.exists(path):
        dest = os.path.join(BACKUP, os.path.basename(path) + "." + str(int(time.time())))
        shutil.copy2(path, dest)
        return dest
    return None

def rewrite(path, new_content):
    try:
        backup(path)
        with open(path, "w") as f:
            f.write(new_content)
        return True
    except Exception:
        return False

def append_log(path, line):
    try:
        with open(path, "a") as f:
            f.write(line + "\n")
        return True
    except Exception:
        return False
