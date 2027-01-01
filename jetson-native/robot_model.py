#!/usr/bin/env python3
"""His 3D model as a file, for whoever draws him, like the map in Robolink. They need to know nothing of him: a robot sends the model that
is right for it, and how its joints stand.

The file is glTF 2.0 in one piece (.glb), which every 3D program reads: metres, y up, he looks along +z, and 0 is the spot on the floor
that his place on the map means. Two things are marked in the "extras" of a node:
  {"joint": "left", "times": 1}       it turns around its x axis by that joint, see joints(). -1 is the other way round
  {"wheel": 0.165, "side": 0.27}      it rolls around its x axis, which points to his right, as he drives: the radius, and how far to his right it is
A robot that isn't Twisty: put its model at MODEL (model.glb beside simulator.json), and that one is sent instead.

Twisty himself is built here in his measured sizes, the same way as on his page (simBuildRobot in web_ui.html). test_robot_model.py compares
the two, so what is changed in one has to be changed in the other. Python 3.6, standard library only.
"""
import hashlib
import json
import math
import os
import struct
import threading

import robot_service
import simulator

MODEL = os.path.join(simulator.ROOT, "model.glb")
MOST = 20 * 1024 * 1024         # a larger file isn't sent
SIGNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "twisty_signs.png")        # the texts on him, one below the other in four rows
SIZES = ("height", "length", "width", "axle", "wheel", "back_camera", "back_off", "back_side", "tow_out", "tow_up")

STEEL, GREEN, CYAN, BLUE, BLACK, BASKET = (0.50, 0.49, 0.47), (0.20, 0.80, 0.16), (0.05, 0.62, 0.78), (0.10, 0.17, 0.42), (0.09, 0.09, 0.10), (0.05, 0.36, 0.24)
TOP, BAR, GAP, LEAN = (0.04, 0.92), 0.40, 0.18, (math.sin(0.35), math.cos(0.35))        # where the bars of an arm hinge, see SIM_ARM
IN_LEAN, IN_TOE = math.radians(12), math.radians(10)                                    # see SIM_ARM_IN


def _norm(a):
    n = math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]) or 1.0
    return a[0] / n, a[1] / n, a[2] / n


def _cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


class Mesh(object):
    """Corners, three for a triangle: x to his right, y ahead, z up, normal, color, place in the picture with the texts or -1."""
    def __init__(self):
        self.v = []

    def solid(self, sides, color, uv=None):
        """Convex, so a side faces away from the middle."""
        n = float(sum(len(p) for p in sides))
        m = [sum(q[k] for p in sides for q in p) / n for k in range(3)]
        for p in sides:
            a, b, c = p[:3]
            nn = _norm(_cross([b[k] - a[k] for k in range(3)], [c[k] - a[k] for k in range(3)]))
            turned = len(sides) > 1 and sum(nn[k] * (a[k] - m[k]) for k in range(3)) < 0
            if turned:
                nn = -nn[0], -nn[1], -nn[2]
            for i in range(1, len(p) - 1):
                for k in (0, i, i + 1):
                    self.v.append(tuple(p[k]) + nn + tuple(color) + (tuple(uv[k]) if uv else (-1, -1)))

    def slab(self, p, d, color):
        q = [(a[0] + d[0], a[1] + d[1], a[2] + d[2]) for a in p]
        self.solid([p, q] + [[p[i], p[(i + 1) % len(p)], q[(i + 1) % len(p)], q[i]] for i in range(len(p))], color)

    def box(self, x, y, z, w, l, h, color):
        """x, y, z: the middle of the bottom."""
        self.slab([(x - w / 2, y - l / 2, z), (x + w / 2, y - l / 2, z), (x + w / 2, y + l / 2, z), (x - w / 2, y + l / 2, z)], (0, 0, h), color)

    def disc(self, x, y, z, r, wide, color):
        self.slab([(x - wide / 2, y + r * math.cos(i * math.pi / 10), z + r * math.sin(i * math.pi / 10)) for i in range(20)], (wide, 0, 0), color)

    def tube(self, points, r, color):
        for a, b in zip(points, points[1:]):
            d = b[0] - a[0], b[1] - a[1], b[2] - a[2]
            n = _norm(d)
            s = _norm(_cross(n, (1, 0, 0) if abs(n[2]) > 0.9 else (0, 0, 1)))
            u = _cross(s, n)
            ring = [(r * math.cos(i * math.pi / 4), r * math.sin(i * math.pi / 4)) for i in range(8)]
            self.slab([tuple(a[k] + s[k] * c + u[k] * t for k in range(3)) for c, t in ring], d, color)

    def plate(self, x, a, b, wide, thick, color, slots):
        """A slotted metal plate that stands upright along his length: from a to b as (y, z), x is its middle."""
        dy, dz = b[0] - a[0], b[1] - a[1]
        n, h = math.sqrt(dy * dy + dz * dz), wide / 2.0

        def outline(u0, u1, h, x):
            return [(x, a[0] + dy / n * u - dz / n * v, a[1] + dz / n * u + dy / n * v) for u, v in
                    ((u0, 0), (u0 + h * 0.8, h), (u1 - h * 0.8, h), (u1, 0), (u1 - h * 0.8, -h), (u0 + h * 0.8, -h))]
        self.slab(outline(-h * 0.7, n + h * 0.7, h, x - thick / 2), (thick, 0, 0), color)
        for i in range(slots):
            step = n / slots
            u = (i + 0.5) * step
            self.slab(outline(u - step * 0.4, u + step * 0.4, wide * 0.13, x - thick / 2 - 0.001), (thick + 0.002, 0, 0), (0.07, 0.08, 0.09))

    def sign(self, p, row):
        """Four corners from the lower left; row of the picture with the texts."""
        self.solid([p], (1, 1, 1), ((0, (row + 1) / 4.0), (1, (row + 1) / 4.0), (1, row / 4.0), (0, row / 4.0)))


def _body(body):
    # base: blue shell, seat post, three wheels on each side
    body.box(0, -0.12, 0.17, 0.36, 0.66, 0.15, BLACK)
    body.slab([(-0.2, 0.18, 0.3), (-0.2, -0.36, 0.3), (-0.2, -0.46, 0.34), (-0.2, -0.44, 0.40), (-0.2, -0.1, 0.46), (-0.2, 0.2, 0.44)], (0.4, 0, 0), BLUE)
    for s in (-1, 1):
        x = s * 0.27
        body.slab([(x - 0.055, 0.17, 0.33), (x - 0.055, 0.08, 0.40), (x - 0.055, -0.1, 0.40), (x - 0.055, -0.19, 0.31), (x - 0.055, -0.1, 0.36), (x - 0.055, 0.08, 0.36)], (0.11, 0, 0), BLUE)
        body.tube([(s * 0.2, 0.1, 0.27), (x, 0.36, 0.22)], 0.025, BLACK)
        body.box(x, 0.36, 0.12, 0.06, 0.08, 0.13, BLUE)
        body.disc(x, 0.37, 0.075, 0.075, 0.045, BLACK)
        body.disc(x, 0.37, 0.075, 0.035, 0.05, STEEL)
        body.tube([(s * 0.18, -0.38, 0.32), (x, -0.44, 0.30)], 0.022, BLACK)
        body.box(x, -0.45, 0.17, 0.07, 0.06, 0.14, BLACK)
        body.disc(x, -0.46, 0.09, 0.09, 0.05, BLACK)
        body.disc(x, -0.46, 0.09, 0.055, 0.054, STEEL)
    # basket with slits, wider at the top
    for a, b in ((0.5, -0.05), (0.12, 0.03)):
        body.slab([(-0.24, a, 0.5), (0.24, a, 0.5), (0.2, a + b, 0.29), (-0.2, a + b, 0.29)], (0, 0.012 * (1 if b > 0 else -1), 0), BASKET)
    for s in (-1, 1):
        body.slab([(s * 0.24, 0.12, 0.5), (s * 0.24, 0.5, 0.5), (s * 0.2, 0.45, 0.29), (s * 0.2, 0.15, 0.29)], (-s * 0.012, 0, 0), BASKET)
        for i in range(9):
            body.slab([(s * 0.243, 0.16 + i * 0.036, 0.47), (s * 0.243, 0.175 + i * 0.036, 0.47), (s * 0.212, 0.182 + i * 0.032, 0.33), (s * 0.212, 0.17 + i * 0.032, 0.33)], (s * 0.004, 0, 0), (0.02, 0.10, 0.07))
    for i in range(9):
        body.box(-0.18 + i * 0.045, 0.49, 0.36, 0.016, 0.012, 0.1, (0.02, 0.10, 0.07))
    body.box(0, 0.31, 0.27, 0.4, 0.3, 0.02, BASKET)
    body.tube([(-0.25, 0.11, 0.5), (-0.25, 0.51, 0.5), (0.25, 0.51, 0.5), (0.25, 0.11, 0.5), (-0.25, 0.11, 0.5)], 0.012, BLACK)
    # the plate on the seat post, the tube around the basket, torso and neck
    body.tube([(0, -0.1, 0.38), (0, -0.1, 0.475)], 0.03, STEEL)
    body.box(0, -0.1, 0.47, 0.32, 0.3, 0.012, BLACK)
    body.tube([(-0.13, 0.03, 0.455), (-0.23, 0.05, 0.45), (-0.265, 0.12, 0.445), (-0.265, 0.45, 0.43)], 0.017, BLACK)
    body.tube([(0.13, 0.03, 0.455), (0.23, 0.05, 0.45), (0.265, 0.12, 0.445), (0.265, 0.45, 0.43)], 0.017, BLACK)
    body.box(0, -0.06, 0.48, 0.08, 0.07, 0.42, BLACK)
    body.slab([(-0.06, -0.1, 0.80), (0.06, -0.1, 0.80), (0, -0.1, 0.71)], (0, -0.03, 0), (0.80, 0.10, 0.13))
    body.tube([(0, -0.08, 0.9), (0, -0.05, 1.12)], 0.02, BLACK)
    dark = (0.03, 0.12, 0.17)
    for s in (-1, 1):
        # half of the blue chest plate, around the hole in its middle
        rim = ((0, 0.88), (0.035, 0.88), (0.055, 0.92), (0.10, 0.92), (0.145, 0.85), (0.145, 0.71), (0.085, 0.64), (0, 0.64))
        hole = ((0, 0.83), (0.025, 0.83), (0.03, 0.83), (0.04, 0.83), (0.055, 0.78), (0.055, 0.76), (0.035, 0.71), (0, 0.71))
        for k in range(1, len(rim)):
            body.slab([(s * p[0], 0.01, p[1]) for p in (rim[k - 1], rim[k], hole[k], hole[k - 1])], (0, 0.01, 0), CYAN)
        for k in range(3):
            body.slab([(s * 0.07, 0.021, 0.865 - k * 0.03), (s * 0.115, 0.021, 0.885 - k * 0.03), (s * 0.115, 0.021, 0.873 - k * 0.03), (s * 0.07, 0.021, 0.853 - k * 0.03)], (0, 0.001, 0), dark)
            body.slab([(s * 0.06, 0.021, 0.725 - k * 0.022), (s * 0.105, 0.021, 0.745 - k * 0.022), (s * 0.105, 0.021, 0.736 - k * 0.022), (s * 0.06, 0.021, 0.716 - k * 0.022)], (0, 0.001, 0), dark)
        body.box(s * 0.115, 0.04, 0.72, 0.06, 0.035, 0.1, (0.12, 0.16, 0.50))               # work lights
        body.box(s * 0.115, 0.058, 0.735, 0.014, 0.004, 0.06, (0.95, 0.90, 0.15))
        body.tube([(s * 0.09, -0.12, 0.64), (s * 0.09, -0.12, 0.73)], 0.032, (0.75, 0.75, 0.74))    # shoulder motors
        body.box(s * 0.09, -0.12, 0.73, 0.07, 0.07, 0.015, BLACK)
        body.tube([(s * 0.09, -0.12, 0.74), (s * 0.11, -0.10, 0.96)], 0.014, (0.36, 0.30, 0.27))
        body.plate(s * 0.15, (-0.09, 0.56), (-0.05, 0.78), 0.16, 0.012, STEEL, 2)
        body.slab([(s * 0.165, 0.05, 0.80), (s * 0.165, 0.06, 0.94), (s * 0.165, -0.02, 1.0), (s * 0.165, -0.15, 0.98), (s * 0.165, -0.13, 0.78), (s * 0.165, -0.04, 0.74)], (s * 0.012, 0, 0), (0.24, 0.24, 0.25) if s > 0 else STEEL)
        body.box(s * 0.09, -0.06, 0.97, 0.16, 0.12, 0.012, STEEL)
    body.sign([(-0.179, 0.05, 0.93), (-0.179, -0.11, 0.93), (-0.179, -0.11, 0.965), (-0.179, 0.05, 0.965)], 0)
    body.sign([(0.075, 0.035, 0.52), (-0.075, 0.035, 0.52), (-0.075, 0.035, 0.60), (0.075, 0.035, 0.60)], 1)
    body.sign([(-0.12, -0.36, 0.424), (0.12, -0.36, 0.424), (0.12, -0.27, 0.440), (-0.12, -0.27, 0.440)], 2)
    body.box(-0.1, -0.02, 0.47, 0.08, 0.06, 0.04, (0.05, 0.25, 0.5))
    body.tube([(-0.1, -0.02, 0.5), (-0.14, 0.03, 0.56), (-0.1, 0.1, 0.52)], 0.006, (0.75, 0.1, 0.1))
    body.tube([(-0.08, -0.04, 0.5), (-0.15, -0.06, 0.55), (-0.13, 0.08, 0.5)], 0.006, (0.85, 0.65, 0.1))
    # neck plate
    body.slab([(-0.045, -0.02, 0.99), (0, -0.02, 0.95), (0.045, -0.02, 0.99), (0.05, -0.01, 1.14), (-0.05, -0.01, 1.14)], (0, 0.012, 0), GREEN)
    for s in (-1, 0, 1):
        body.box(s * 0.024, -0.007, 1.03, 0.01, 0.02, 0.08, (0.04, 0.2, 0.04))
    for s in (-1, 1):           # the two goosenecks hold the brim
        body.tube([(s * 0.13, -0.05, 0.98), (s * 0.15, -0.05, 1.07), (s * 0.18, 0.0, 1.13), (s * 0.15, 0.07, 1.17), (s * 0.075, 0.12, 1.195)], 0.008, BLACK)
        body.box(s * 0.13, -0.05, 0.975, 0.03, 0.03, 0.035, BLACK)


def _head(head):
    head.box(0, -0.02, 1.12, 0.09, 0.09, 0.07, BLACK)
    rings = ((0.095, 1.18), (0.1, 1.24), (0.085, 1.30), (0.05, 1.34), (0.004, 1.35))
    for k in range(1, len(rings)):
        for i in range(12):
            q = [(rings[n][0] * 0.9 * math.cos(a * math.pi / 6), -0.03 + rings[n][0] * 1.15 * math.sin(a * math.pi / 6), rings[n][1]) for n, a in ((k - 1, i), (k - 1, i + 1), (k, i + 1), (k, i))]
            head.solid([q, [(0, -0.03, 1.2), q[0], q[1]], [(0, -0.03, 1.2), q[2], q[3]]], (0.11, 0.11, 0.12))
    head.slab([(-0.085, 0.05, 1.2), (-0.075, 0.15, 1.185), (0, 0.18, 1.18), (0.075, 0.15, 1.185), (0.085, 0.05, 1.2)], (0, 0, 0.008), BLACK)
    head.box(0, 0.035, 1.135, 0.095, 0.03, 0.035, (0.13, 0.14, 0.17))      # his camera
    head.disc(0, 0.045, 1.152, 0.012, 0.02, (0.02, 0.02, 0.02))
    head.slab([(0, 0.088, 1.29), (0.03, 0.094, 1.265), (0, 0.1, 1.235), (-0.03, 0.094, 1.265)], (0, 0.004, 0), (0.9, 0.25, 0.08))


def _arm(s, up, low, m):
    """The upper bar, the lower one and the forearm, as they hang."""
    def lean(u):
        return LEAN[0] * u, LEAN[1] * u
    up.plate(s * 0.185, (0, 0), (0, -BAR), 0.045, 0.01, STEEL, 0)
    up.disc(s * 0.187, 0, 0, 0.017, 0.03, (0.7, 0.7, 0.7))
    low.plate(s * 0.195, (0, 0.01), (0, -0.17), 0.11, 0.01, (0.40, 0.33, 0.29), 2)
    low.plate(s * 0.197, (0, -0.15), (0, -BAR), 0.06, 0.01, BLACK, 0)
    low.box(s * 0.21, 0.0, -0.32, 0.012, 0.07, 0.14, (0.06, 0.25, 0.5))
    low.disc(s * 0.23, 0, -BAR, 0.05, 0.05, (0.45, 0.46, 0.47))
    low.tube([(s * 0.24, -0.03, -BAR + 0.02), (s * 0.24, -0.15, -BAR + 0.09)], 0.036, BLACK)
    # forearm: from the motor past the end of the upper bar, which is at 0, 0
    m.plate(s * 0.207, lean(-GAP), lean(-0.05), 0.05, 0.012, BLACK, 0)
    m.plate(s * 0.209, lean(-0.06), lean(0.12), 0.085, 0.01, GREEN, 1)
    m.plate(s * 0.209, lean(0.11), lean(0.35), 0.045, 0.01, GREEN, 2)
    m.plate(s * 0.22, lean(0.35), (lean(0.35)[0] + 0.16, lean(0.35)[1] + 0.005), 0.06, 0.012, STEEL if s < 0 else (0.24, 0.24, 0.25), 2)
    for u in (0, 0.35):
        m.disc(s * 0.212, lean(u)[0], lean(u)[1], 0.014, 0.05, (0.7, 0.7, 0.7))


def _mount(size):
    """What holds the TX1, in real measures and placed by the camera on its board."""
    m = Mesh()
    y, z, x, seat = 0.085 - size["back_off"], size["back_camera"] - 0.03, size["back_side"], -0.1
    tube, low = y - 0.05, z - 0.2
    for s in (-1, 1):
        m.box(s * 0.045, (seat + tube) / 2, low, 0.008, max(0.05, seat - tube) + 0.06, 0.05, STEEL)
    m.box(0, (seat + tube) / 2, low, 0.045, max(0.05, seat - tube) + 0.05, 0.04, BLACK)
    m.box(x, tube, low - 0.02, 0.045, 0.045, z - 0.045 - low + 0.02, BLACK)
    for h in (0.05, 0.075, 0.1):
        m.box(x, tube, low + h, 0.075, 0.075, 0.014, (0.13, 0.13, 0.14))
    m.box(x, y, z - 0.045, 0.24, 0.2, 0.008, BLACK)
    for s in (-1, 1):
        m.box(x, y + s * 0.096, z - 0.045, 0.24, 0.008, 0.035, BLACK)
    m.box(x, y, z - 0.008, 0.17, 0.17, 0.006, (0.10, 0.13, 0.12))
    m.box(x + 0.02, y + 0.03, z - 0.002, 0.08, 0.06, 0.03, (0.72, 0.73, 0.74))
    m.box(x + 0.02, y + 0.03, z + 0.028, 0.04, 0.04, 0.01, BLACK)
    m.box(x - 0.108, y, z - 0.008, 0.04, 0.19, 0.024, (0.62, 0.64, 0.62))
    for d in (0.02, 0.05):
        m.tube([(x + 0.09, y - d, z + 0.01), (x + 0.095, y - d * 1.2, z + 0.18)], 0.006, BLACK)
    m.box(x - 0.01, y - 0.08, z - 0.002, 0.012, 0.01, 0.036, (0.02, 0.02, 0.02))
    m.box(x - 0.04, y - 0.01, z - 0.001, 0.006, 0.006, 0.004, (1, 0.15, 0.15))
    return m.v


def _tow_post(size):
    m = Mesh()
    b, up = size["axle"] - size["length"], size["tow_up"]
    out = b - size["tow_out"]
    m.box(0, b + 0.13, 0.1, 0.03, 0.2, 0.03, STEEL)
    m.slab([(-0.016, b + 0.03, 0.1), (0.016, b + 0.03, 0.1), (0.016, b + 0.062, 0.1), (-0.016, b + 0.062, 0.1)], (0, out + 0.1 - b, up - 0.13), (0.30, 0.28, 0.27))
    m.box(0.04, b + 0.01, up * 0.4, 0.05, 0.05, 0.035, STEEL)
    m.box(0, out + 0.06, up - 0.04, 0.035, 0.12, 0.035, BLACK)
    return m.v


def parts(size):
    """{name: corners} in his own frame, stretched from 1.35 high, 1.05 long and 0.64 wide to his measures. The names are those of simBuildRobot."""
    body, head, wheel, r = Mesh(), Mesh(), Mesh(), size["wheel"] / 2.0
    _body(body)
    _head(head)
    sx, sz, front, back = size["width"] / 0.64, size["height"] / 1.35, size["axle"] / 0.52, (size["length"] - size["axle"]) / 0.55

    def fit(v, sy=None):
        return [(c[0] * sx, c[1] * (sy or (front if c[1] > 0 else back)), c[2] * sz) + c[3:] for c in v]
    out = {"body": fit(body.v) + _mount(size) + (_tow_post(size) if size["tow"] else []), "head": fit(head.v)}
    for s, side in ((-1, "left"), (1, "right")):
        up, low, fore = Mesh(), Mesh(), Mesh()
        _arm(s, up, low, fore)
        out[side + "bar"], out[side + "link"], out[side] = [fit(m.v, sz) for m in (up, low, fore)]      # they turn, so they are stretched the same way in both directions
    wheel.disc(0, 0, 0, r, 0.075, (0.13, 0.13, 0.14))
    wheel.disc(0, 0, 0, r * 0.68, 0.08, (0.62, 0.62, 0.63))
    for i in range(5):
        a = i * math.pi * 0.4
        wheel.disc(0, r * 0.4 * math.cos(a), r * 0.4 * math.sin(a), r * 0.13, 0.084, (0.25, 0.25, 0.26))
    wheel.disc(0, 0, 0, r * 0.14, 0.088, (0.3, 0.3, 0.3))
    out["wheel"] = wheel.v
    return out


# ----------------------------------------------------------------- the file

class File(object):
    def __init__(self):
        self.bin = b""
        self.g = {"asset": {"version": "2.0", "generator": "robot_model.py"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [], "meshes": [], "accessors": [], "bufferViews": [], "buffers": [],
                  "materials": [{"name": "paint", "pbrMetallicRoughness": {"metallicFactor": 0, "roughnessFactor": 1}, "doubleSided": True}]}

    def _view(self, data, **more):
        self.g["bufferViews"].append(dict(more, buffer=0, byteOffset=len(self.bin), byteLength=len(data)))
        self.bin += data + b"\0" * (-len(data) % 4)
        return len(self.g["bufferViews"]) - 1

    def _list(self, data, count, kind, shape, **more):
        self.g["accessors"].append(dict(more, bufferView=self._view(data, target=34963 if shape == "SCALAR" else 34962), componentType=kind, count=count, type=shape))
        return len(self.g["accessors"]) - 1

    def picture(self, png):
        self.g["images"] = [{"bufferView": self._view(png), "mimeType": "image/png"}]
        self.g["samplers"] = [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}]
        self.g["textures"] = [{"source": 0, "sampler": 0}]
        self.g["materials"].append({"name": "signs", "pbrMetallicRoughness": {"baseColorTexture": {"index": 0}, "metallicFactor": 0, "roughnessFactor": 1}, "doubleSided": True})

    def mesh(self, name, corners):
        some = []
        for signs in (False, True):
            index, seen = [], {}
            for c in corners:
                if (c[9] >= 0) == signs:
                    index.append(seen.setdefault(c, len(seen)))
            if not index:
                continue
            at = sorted(seen, key=seen.get)
            flat = lambda some: [x for c in some for x in c]
            pos = [c[:3] for c in at]
            p = {"material": 0, "attributes": {
                "POSITION": self._list(struct.pack("<%df" % (3 * len(at)), *flat(pos)), len(at), 5126, "VEC3", min=[min(q[k] for q in pos) for k in range(3)], max=[max(q[k] for q in pos) for k in range(3)]),
                "NORMAL": self._list(struct.pack("<%df" % (3 * len(at)), *flat(c[3:6] for c in at)), len(at), 5126, "VEC3")}}
            if signs and "images" in self.g:
                p["material"], p["attributes"]["TEXCOORD_0"] = 1, self._list(struct.pack("<%df" % (2 * len(at)), *flat(c[9:11] for c in at)), len(at), 5126, "VEC2")
            # glTF wants the amount of light, not what a screen is told
            p["attributes"]["COLOR_0"] = self._list(struct.pack("<%dH" % (4 * len(at)), *flat([int(round(65535 * (x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4))) for x in c[6:9]] + [65535] for c in at)), len(at), 5123, "VEC4", normalized=True)
            p["indices"] = self._list(struct.pack("<%dI" % len(index), *index), len(index), 5125, "SCALAR")
            some.append(p)
        self.g["meshes"].append({"name": name, "primitives": some})
        return len(self.g["meshes"]) - 1

    def node(self, name, parent=None, **more):
        self.g["nodes"].append(dict(more, name=name))
        n = len(self.g["nodes"]) - 1
        if parent is not None:
            self.g["nodes"][parent].setdefault("children", []).append(n)
        return n

    def done(self):
        self.g["buffers"] = [{"byteLength": len(self.bin)}]
        text = json.dumps(self.g, separators=(",", ":")).encode("utf-8")
        text += b" " * (-len(text) % 4)
        return struct.pack("<4sII", b"glTF", 2, 28 + len(text) + len(self.bin)) + struct.pack("<I4s", len(text), b"JSON") + text + struct.pack("<I4s", len(self.bin), b"BIN\0") + self.bin


def build(size):
    """Twisty in these sizes, as the file."""
    f, p = File(), parts(size)
    try:
        with open(SIGNS, "rb") as png:
            f.picture(png.read())
    except (OSError, IOError):
        pass                                    # without the texts, then
    me = f.node("Twisty", matrix=[-1, 0, 0, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0, 1])      # from his frame to the one of glTF
    for name in ("body", "head"):
        f.node(name, me, mesh=f.mesh(name, p[name]))
    front, sz, wheel = size["axle"] / 0.52, size["height"] / 1.35, f.mesh("wheel", p["wheel"])
    y, z, bar, gap, shoulder, wide = TOP[0] * front, TOP[1] * sz, BAR * sz, GAP * sz, 0.195 * size["width"] / 0.64, size["width"] / 2 - 0.045
    a, b, c, d = math.sin(IN_TOE), math.cos(IN_TOE), math.sin(IN_LEAN), math.cos(IN_LEAN)
    for s, side in ((-1, "left"), (1, "right")):
        joint = {"joint": side, "times": 1}
        # his arms lean in towards the top and come together as they go forward, see simArmPlane. All below turns in that plane
        x = s * shoulder
        plane = (b * d, s * a * d, s * b * c), (-s * a, b, 0), (-s * c, 0, d)
        at = [x + plane[0][0] * -x + plane[1][0] * -y + plane[2][0] * -z, y + plane[0][1] * -x + plane[1][1] * -y + plane[2][1] * -z, z + plane[0][2] * -x + plane[1][2] * -y + plane[2][2] * -z]
        arm = f.node(side + "arm", me, matrix=list(plane[0]) + [0] + list(plane[1]) + [0] + list(plane[2]) + [0] + at + [1])
        up = f.node(side + "bar", arm, mesh=f.mesh(side + "bar", p[side + "bar"]), translation=[0, y, z], extras=joint)
        f.node(side + "link", arm, mesh=f.mesh(side + "link", p[side + "link"]), translation=[0, y - gap * LEAN[0], z - gap * LEAN[1]], extras=joint)
        f.node(side, up, mesh=f.mesh(side, p[side]), translation=[0, 0, -bar], extras={"joint": side, "times": -1})        # it never tips
        f.node(side + "wheel", me, mesh=wheel, translation=[s * wide, 0, size["wheel"] / 2.0], extras={"wheel": size["wheel"] / 2.0, "side": s * wide})
    return f.done()


_lock, _made = threading.Lock(), (None, b"")


def _own():
    """Which file somebody put there for this robot, or None."""
    try:
        s = os.stat(MODEL)
        return "file-%d-%d" % (int(s.st_mtime * 1000), s.st_size) if 20 <= s.st_size <= MOST else None
    except OSError:
        return None


def _sizes():
    all_ = simulator.sizes()
    return dict(((k, round(float(all_[k]), 4)) for k in SIZES), tow=bool(all_["tow"]))


def version():
    """Changes when the model does. Quick: nothing is built for it."""
    return _own() or "twisty-" + hashlib.sha1(json.dumps([_CODE, _sizes()], sort_keys=True).encode("utf-8")).hexdigest()[:12]


def model():
    """The file. Built once, and again when he is measured anew."""
    global _made
    with _lock:
        v = version()
        if _made[0] != v:
            if v.startswith("file-"):
                with open(MODEL, "rb") as f:
                    got = f.read()
            else:
                got = build(_sizes())
            _made = v, got
        return _made[1]


def joints():
    """How far each joint of the model is turned, in radians. None for a robot with a model of its own: nobody knows its joints."""
    if _own() or robot_service.SERVICE is None:
        return None
    return dict((k, round(math.radians(v), 3)) for k, v in robot_service.SERVICE.arms_at.items())


try:
    with open(os.path.abspath(__file__), "rb") as _f:
        _CODE = hashlib.sha1(_f.read()).hexdigest()
except (OSError, IOError):
    _CODE = ""
