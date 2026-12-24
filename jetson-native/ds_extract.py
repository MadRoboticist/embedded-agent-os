#!/usr/bin/env python3
"""
Run DeepStream and extract class names from its output.
Uses the test1 app that already worked.
"""
import os
import subprocess
import time
import json
import re

OUT = "/tmp/ds_dets.json"
APP = "/opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/deepstream-test1/deepstream-test1-app"
CONFIG = "/opt/nvidia/deepstream/deepstream-6.0/sources/apps/sample_apps/deepstream-test1/dstest1_config.yml"

def run_and_extract():
    if not os.path.exists(APP):
        return ["no-app"]
    # Run for a few seconds and capture output
    cmd = [APP, CONFIG] if os.path.exists(CONFIG) else [APP]
    try:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        time.sleep(8)
        p.terminate()
        try:
            out, _ = p.communicate(timeout=3)
        except Exception:
            p.kill()
            out = b""
        text = out.decode(errors="ignore")
        # DeepStream prints lines like "Frame Number = X Number of objects = Y"
        # and object details
        names = re.findall(r"(person|car|chair|tvmonitor|laptop|bottle|cup|book|keyboard|mouse)", text, re.I)
        counts = re.findall(r"Number of objects = (\d+)", text)
        found = list(set(names))
        if counts and not found:
            found = ["objects:" + counts[-1]]
        return found if found else ["ds-ran"]
    except Exception as e:
        return ["err:" + str(e)[:50]]

def loop():
    while True:
        dets = run_and_extract()
        with open(OUT, "w") as f:
            json.dump({"detections": dets, "t": time.time()}, f)
        print(dets)
        time.sleep(2)

if __name__ == "__main__":
    print("DS extract ->", OUT)
    loop()
