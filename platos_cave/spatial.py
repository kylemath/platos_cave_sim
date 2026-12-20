"""Low-level 2D Spatial Hash Grid & dense occupancy grid for O(k) queries and O(1) crowd counts."""

from __future__ import annotations

from typing import Dict, Iterable, List, Tuple, TypeVar
import numpy as np

T = TypeVar("T")


class SpatialIndex:
    """Uniform spatial hash grid + uint16 occupancy map for fast neighbor & crowd queries."""

    __slots__ = ("width", "height", "cell_size", "cols", "rows", "_buckets", "occupancy")

    def __init__(self, width: int, height: int, cell_size: int = 8) -> None:
        self.width = width
        self.height = height
        self.cell_size = cell_size
        self.cols = (width + cell_size - 1) // cell_size
        self.rows = (height + cell_size - 1) // cell_size
        self._buckets: Dict[int, List] = {}
        self.occupancy: np.ndarray = np.zeros((height, width), dtype=np.uint16)

    def rebuild(self, agents: Iterable) -> None:
        """Rebuild spatial buckets and occupancy grid in O(N) once per tick."""
        self._buckets.clear()
        self.occupancy.fill(0)
        cs = self.cell_size
        cols = self.cols
        occ = self.occupancy
        buckets = self._buckets
        for a in agents:
            x, y = a.pos
            occ[y, x] += 1
            key = (y // cs) * cols + (x // cs)
            b = buckets.get(key)
            if b is None:
                buckets[key] = [a]
            else:
                b.append(a)

    def move(self, agent, old_pos: Tuple[int, int], new_pos: Tuple[int, int]) -> None:
        """Incrementally update occupancy & bucket when an agent moves."""
        if old_pos == new_pos:
            return
        ox, oy = old_pos
        nx, ny = new_pos
        if self.occupancy[oy, ox] > 0:
            self.occupancy[oy, ox] -= 1
        self.occupancy[ny, nx] += 1
        cs = self.cell_size
        cols = self.cols
        old_key = (oy // cs) * cols + (ox // cs)
        new_key = (ny // cs) * cols + (nx // cs)
        if old_key != new_key:
            old_b = self._buckets.get(old_key)
            if old_b is not None:
                try:
                    old_b.remove(agent)
                except ValueError:
                    pass
            new_b = self._buckets.get(new_key)
            if new_b is None:
                self._buckets[new_key] = [agent]
            else:
                new_b.append(agent)

    def query_radius(self, pos: Tuple[int, int], radius: float) -> List:
        """Return candidate agents within buckets intersecting `radius` around `pos`."""
        x, y = pos
        cs = self.cell_size
        r_int = int(radius) + 1
        bx0 = max(0, (x - r_int) // cs)
        bx1 = min(self.cols - 1, (x + r_int) // cs)
        by0 = max(0, (y - r_int) // cs)
        by1 = min(self.rows - 1, (y + r_int) // cs)
        cols = self.cols
        buckets = self._buckets
        out: List = []
        for by in range(by0, by1 + 1):
            row_off = by * cols
            for bx in range(bx0, bx1 + 1):
                b = buckets.get(row_off + bx)
                if b:
                    out.extend(b)
        return out

    def crowd_count(self, pos: Tuple[int, int], radius: int, exclude_self: bool = False) -> int:
        """O(1) local crowd count via dense uint16 occupancy slice sum."""
        x, y = pos
        x0 = 0 if x - radius < 0 else x - radius
        x1 = self.width if x + radius + 1 > self.width else x + radius + 1
        y0 = 0 if y - radius < 0 else y - radius
        y1 = self.height if y + radius + 1 > self.height else y + radius + 1
        cnt = int(self.occupancy[y0:y1, x0:x1].sum())
        if exclude_self and cnt > 0:
            cnt -= 1
        return cnt
