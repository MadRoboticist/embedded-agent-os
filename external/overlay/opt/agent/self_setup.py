"""Agent tries to fix its own environment."""
import subprocess

def run(cmd):
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=180)
        return r.returncode == 0, (r.stdout + r.stderr)[-400:]
    except Exception as e:
        return False, str(e)

def ensure_pip():
    ok, out = run("python3 -m pip --version")
    if ok and "SyntaxError" not in out:
        return True, "pip ok"
    run("apt-get update")
    ok, _ = run("apt-get install -y python3-pip wget")
    if ok:
        # Downgrade if needed
        run("python3 -m pip install --user 'pip<21'")
        return True, "pip via apt"
    ok, _ = run("wget -q https://bootstrap.pypa.io/pip/3.5/get-pip.py -O /tmp/get-pip.py")
    if ok:
        ok2, _ = run("python3 /tmp/get-pip.py --user")
        if ok2:
            return True, "pip via get-pip"
    return False, "could not fix pip"

def ensure_torch():
    ok, _ = run("python3 -c 'import torch'")
    if ok:
        return True, "torch present"
    ok, out = run("python3 -m pip install --user torch==1.7.1")
    if ok:
        return True, "torch 1.7.1 installed"
    return False, "torch install failed"

def setup():
    results = []
    ok, msg = ensure_pip()
    results.append("pip: " + msg)
    if ok:
        ok2, msg2 = ensure_torch()
        results.append("torch: " + msg2)
    return results
