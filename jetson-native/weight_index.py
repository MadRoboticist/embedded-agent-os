#!/usr/bin/env python3
"""
Weight index for a tiny local model on Jetson TX1.

Idea: keep a small base model resident, store many small adapters
(or weight deltas) on the SSD, and switch between them by context.
Grok can be asked to produce a new adapter when needed.
"""
import os
import json
import time

INDEX_ROOT = os.path.expanduser("~/ssd-weights")  # or /mnt/ssd/weights
INDEX_FILE = os.path.join(INDEX_ROOT, "index.json")

def ensure_index():
    os.makedirs(INDEX_ROOT, exist_ok=True)
    if not os.path.exists(INDEX_FILE):
        with open(INDEX_FILE, "w") as f:
            json.dump({"adapters": [], "active": None}, f, indent=2)

def list_adapters():
    ensure_index()
    with open(INDEX_FILE) as f:
        return json.load(f)

def add_adapter(name, path, description=""):
    ensure_index()
    data = list_adapters()
    data["adapters"].append({
        "name": name,
        "path": path,
        "description": description,
        "added": time.time()
    })
    with open(INDEX_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print("Added adapter:", name)

def set_active(name):
    data = list_adapters()
    data["active"] = name
    with open(INDEX_FILE, "w") as f:
        json.dump(data, f, indent=2)
    print("Active adapter:", name)

if __name__ == "__main__":
    ensure_index()
    print("Weight index root:", INDEX_ROOT)
    print(json.dumps(list_adapters(), indent=2))
