"""
Simple A* planner on the occupancy grid.
Falls back to straight-line if no path found.
"""
import math
import heapq
from typing import List, Tuple, Optional
from .occupancy import OccupancyGrid

class GridPlanner:
    def __init__(self, grid: OccupancyGrid):
        self.grid = grid

    def plan(self, start: Tuple[float, float], goal: Tuple[float, float]) -> List[Tuple[float, float]]:
        sg = self.grid.world_to_grid(*start)
        gg = self.grid.world_to_grid(*goal)
        path_g = self._astar(sg, gg)
        if not path_g:
            return [start, goal]
        world = []
        for gx, gy in path_g:
            wx = self.grid.origin_x + (gx + 0.5) * self.grid.res
            wy = self.grid.origin_y + (gy + 0.5) * self.grid.res
            world.append((wx, wy))
        return self._simplify(world)

    def _astar(self, start, goal):
        def h(a, b):
            return math.hypot(a[0]-b[0], a[1]-b[1])
        open_set = [(0, start)]
        came = {}
        gscore = {start: 0}
        while open_set:
            _, cur = heapq.heappop(open_set)
            if cur == goal:
                path = [cur]
                while cur in came:
                    cur = came[cur]
                    path.append(cur)
                return path[::-1]
            for dx, dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                nb = (cur[0]+dx, cur[1]+dy)
                if not (0 <= nb[0] < self.grid.w and 0 <= nb[1] < self.grid.h):
                    continue
                if self.grid.grid[nb[1]][nb[0]] == 1:
                    continue
                tent = gscore[cur] + math.hypot(dx, dy)
                if tent < gscore.get(nb, 1e9):
                    came[nb] = cur
                    gscore[nb] = tent
                    heapq.heappush(open_set, (tent + h(nb, goal), nb))
        return None

    def _simplify(self, path, step=3):
        if len(path) <= 2:
            return path
        return path[::step] + [path[-1]]
