#!/usr/bin/env python3
"""
Single-file agent. Python 3.5+. No dependencies.
Does real local work and shows it.
"""
from __future__ import print_function
import os
import sys
import time
import subprocess

def sh(cmd):
    try:
        p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out, err = p.communicate()
        return p.returncode == 0, (out + err).decode("utf-8", "ignore").strip()
    except Exception as e:
        return False, str(e)

def log(msg):
    line = time.strftime("%H:%M:%S") + " " + msg
    print(line)
    try:
        open("/tmp/agent.log", "a").write(line + "\n")
    except Exception:
        pass

def hardware():
    info = []
    try:
        t = open("/sys/class/thermal/thermal_zone0/temp").read().strip()
        info.append("temp=" + str(int(t)//1000) + "C")
    except Exception:
        info.append("temp=?")
    ok, host = sh("hostname")
    if ok:
        info.append("host=" + host.split()[0])
    ok, ip = sh("hostname -I")
    if ok and ip:
        info.append("ip=" + ip.split()[0])
    ok, vids = sh("ls /dev/video* 2>/dev/null")
    if ok and vids:
        info.append("video=" + vids.replace("\n", ","))
    return " ".join(info)

def main():
    log("Simple agent started")
    log("Python " + sys.version.split()[0])
    try:
        os.makedirs("/opt/agent-os")
    except Exception:
        pass
    try:
        open("/opt/agent-os/alive", "w").write(time.ctime() + "\n")
        log("Wrote /opt/agent-os/alive")
    except Exception as e:
        log("Could not write marker: " + str(e))
    for i in range(5):
        hw = hardware()
        log("hw: " + hw)
        time.sleep(2)
    log("Done. Check /opt/agent-os/alive and /tmp/agent.log")

if __name__ == "__main__":
    main()
