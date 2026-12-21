#!/usr/bin/env python3
"""
Basic graphical UI for HDMI / framebuffer.
Safe if no display or input devices are present.
"""
import os
import mmap
import struct
import select
import time
from pathlib import Path

FB_PATH = "/dev/fb0"

class Framebuffer:
    def __init__(self):
        if not os.path.exists(FB_PATH):
            raise RuntimeError("no framebuffer")
        self.fd = os.open(FB_PATH, os.O_RDWR)
        try:
            vs = Path("/sys/class/graphics/fb0/virtual_size").read_text().strip().split(",")
            self.w = int(vs[0])
            self.h = int(vs[1])
        except Exception:
            self.w, self.h = 800, 480
        self.bpp = 4
        self.size = self.w * self.h * self.bpp
        self.map = mmap.mmap(self.fd, self.size, mmap.MAP_SHARED, mmap.PROT_WRITE | mmap.PROT_READ)

    def pixel(self, x, y, r, g, b):
        if 0 <= x < self.w and 0 <= y < self.h:
            off = (y * self.w + x) * 4
            try:
                self.map[off:off+4] = struct.pack("BBBB", b, g, r, 0)
            except Exception:
                pass

    def rect(self, x, y, w, h, r, g, b):
        for yy in range(max(0, y), min(y + h, self.h)):
            for xx in range(max(0, x), min(x + w, self.w)):
                self.pixel(xx, yy, r, g, b)

    def clear(self, r=0, g=0, b=0):
        self.rect(0, 0, self.w, self.h, r, g, b)

    def text(self, x, y, msg, r=255, g=255, b=255):
        for i, _ in enumerate(str(msg)[:50]):
            self.rect(x + i * 10, y, 8, 12, r, g, b)

class Input:
    def __init__(self):
        self.fds = []
        self.mouse_x, self.mouse_y = 100, 100
        for ev in Path("/dev/input").glob("event*"):
            try:
                self.fds.append(os.open(str(ev), os.O_RDONLY | os.O_NONBLOCK))
            except Exception:
                pass

    def poll(self):
        events = []
        if not self.fds:
            return events
        try:
            r, _, _ = select.select(self.fds, [], [], 0.02)
        except Exception:
            return events
        for fd in r:
            try:
                data = os.read(fd, 24)
                if len(data) < 24:
                    continue
                _, _, typ, code, val = struct.unpack("llHHi", data[:24])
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
        print("[fb] Framebuffer unavailable:", e)
        return
    inp = Input()
    msg = "Agent OS ready"
    while True:
        try:
            fb.clear(10, 10, 30)
            fb.rect(40, 40, 420, 70, 0, 70, 140)
            fb.text(50, 60, msg)
            fb.rect(min(inp.mouse_x, fb.w-10), min(inp.mouse_y, fb.h-10), 8, 8, 255, 40, 40)
            for ev in inp.poll():
                if ev[0] == "key":
                    msg = f"key {ev[1]}"
        except Exception as e:
            print("[fb] draw error:", e)
        time.sleep(0.05)

if __name__ == "__main__":
    main()
