"""
Simple occupancy grid built from LiDAR.
Can be stored on the hard-drive memory layer.
"""
import math
import json
from pathlib import Path
from typing import List, Tuple, Optional

class OccupancyGrid:
    def __init__(self, width_m: float = 10.0, height_m: float = 10.0, resolution: float = 0.1):
        self.res = resolution
        self.w = int(width_m / resolution)
        self.h = int(height_m / resolution)
        self.origin_x = -width_m / 2
        self.origin_y = -height_m / 2
        self.grid = [[-1 for _ in range(self.w)] for _ in range(self.h)]

    def world_to_grid(self, x: float, y: float) -> Tuple[int, int]:
        gx = int((x - self.origin_x) / self.res)
        gy = int((y - self.origin_y) / self.res)
        return gx, gy

    def update_from_lidar(self, pose: dict, ranges: List[float], angle_min: float = 0.0, angle_inc: float = None):
        if angle_inc is None:
            angle_inc = 2 * math.pi / max(len(ranges), 1)
        px, py, pth = pose.get("x", 0), pose.get("y", 0), pose.get("theta", 0)
        for i, r in enumerate(ranges):
            if r <= 0.05 or r > 8.0:
                continue
            ang = pth + angle_min + i * angle_inc
            steps = int(r / self.res)
            for s in range(steps):
                fx = px + (s * self.res) * math.cos(ang)
                fy = py + (s * self.res) * math.sin(ang)
                gx, gy = self.world_to_grid(fx, fy)
                if 0 <= gx < self.w and 0 <= gy < self.h and self.grid[gy][gx] != 1:
                    self.grid[gy][gx] = 0
            ex = px + r * math.cos(ang)
            ey = py + r * math.sin(ang)
            gx, gy = self.world_to_grid(ex, ey)
            if 0 <= gx < self.w and 0 <= gy < self.h:
                self.grid[gy][gx] = 1

    def is_occupied(self, x: float, y: float) -> bool:
        gx, gy = self.world_to_grid(x, y)
        if not (0 <= gx < self.w and 0 <= gy < self.h):
            return True
        return self.grid[gy][gx] == 1

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "res": self.res, "w": self.w, "h": self.h,
            "origin_x": self.origin_x, "origin_y": self.origin_y,
            "grid": self.grid
        }
        path.write_text(json.dumps(data))

    @classmethod
    def load(cls, path: Path) -> Optional["OccupancyGrid"]:
        if not path.exists():
            return None
        data = json.loads(path.read_text())
        g = cls(data["w"] * data["res"], data["h"] * data["res"], data["res"])
        g.grid = data["grid"]
        g.origin_x = data["origin_x"]
        g.origin_y = data["origin_y"]
        return g
