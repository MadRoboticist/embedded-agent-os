#!/usr/bin/env python3
"""
Basic graphical UI for HDMI / framebuffer.
Draws directly to /dev/fb0. Keyboard and mouse via /dev/input.
The agent owns this file and can rewrite it.
"""
import os
import sys
import mmap
import struct
import select
import time
from pathlib import Path

FB_PATH = "/dev/fb0"
INPUT_DIR = Path("/dev/input")

class Framebuffer:
    def __init__(self):
        self.fd = os.open(FB_PATH, os.O_RDWR)
        try:
            vs = Path("/sys/class/graphics/fb0/virtual_size").read_text().strip().split(",")
            self.w = int(vs[0])
            self.h = int(vs[1])
        except Exception:
            self.w, self.h = 1280, 720
        self.bpp = 4
        self.size = self.w * self.h * self.bpp
        self.map = mmap.mmap(self.fd, self.size, mmap.MAP_SHARED, mmap.PROT_WRITE | mmap.PROT_READ)

    def pixel(self, x, y, r, g, b):
        if 0 <= x < self.w and 0 <= y < self.h:
            offset = (y * self.w + x) * 4
            self.map[offset:offset+4] = struct.pack("BBBB", b, g, r, 0)

    def rect(self, x, y, w, h, r, g, b):
        for yy in range(max(0, y), min(y+h, self.h)):
            for xx in range(max(0, x), min(x+w, self.w)):
                self.pixel(xx, yy, r, g, b)

    def clear(self, r=0, g=0, b=0):
        self.rect(0, 0, self.w, self.h, r, g, b)

    def text(self, x, y, msg, r=255, g=255, b=255):
        for i, ch in enumerate(msg[:60]):
            self.rect(x + i*10, y, 8, 12, r, g, b)

class Input:
    def __init__(self):
        self.fds = []
        self.mouse_x = 100
        self.mouse_y = 100
        for ev in INPUT_DIR.glob("event*"):
            try:
                fd = os.open(str(ev), os.O_RDONLY | os.O_NONBLOCK)
                self.fds.append(fd)
            except Exception:
                pass

    def poll(self):
        events = []
        if not self.fds:
            return events
        r, _, _ = select.select(self.fds, [], [], 0.05)
        for fd in r:
            try:
                data = os.read(fd, 24)
                if len(data) == 24:
                    _, _, typ, code, val = struct.unpack("llHHi", data)
                    if typ == 1 and val == 1:
                        events.append(("key", code))
                    elif typ == 2:
                        if code == 0:
                            self.mouse_x = max(0, self.mouse_x + val)
                        elif code == 1:
                            self.mouse_y = max(0, self.mouse_y + val)
                        events.append(("mouse", self.mouse_x, self.mouse_y))
            except Exception:
                pass
        return events

def main():
    print("[fb] Starting framebuffer UI")
    try:
        fb = Framebuffer()
    except Exception as e:
        print("[fb] No framebuffer:", e)
        return
    inp = Input()
    goal_text = "Agent OS — ready"
    while True:
        fb.clear(10, 10, 30)
        fb.rect(50, 50, 500, 80, 0, 80, 160)
        fb.text(60, 75, goal_text, 255, 255, 255)
        fb.rect(inp.mouse_x, inp.mouse_y, 10, 10, 255, 50, 50)
        for ev in inp.poll():
            if ev[0] == "key":
                goal_text = f"Key {ev[1]}"
        time.sleep(0.03)

if __name__ == "__main__":
    main()
