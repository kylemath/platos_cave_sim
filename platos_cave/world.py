"""Multi-level reductive simulated world with low-level memory-efficient NumPy buffers.

Optimizations:
- Compact dtypes: float32 for continuous fields, uint8 for terrain/explored, int16 for island IDs.
- Zero-allocation `step()`: reuses pre-allocated scratch buffers and in-place NumPy kernels.
- Cached biome/terrain masks & macro-law vector (invalidated only on geology/regime shifts).
- Fast integer line-of-sight barrier checks and flat-array BFS island labeling.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .config import RealityConfig
from .instruments import Instrument


# Terrain / biome codes (uint8)
TERRAIN_DEEP_SEA = 0
TERRAIN_SHALLOWS = 1
TERRAIN_PLAINS = 2
TERRAIN_HIGHLAND = 3
TERRAIN_BARREN = 4
TERRAIN_FERTILE = 5   # Lush river valley / coastal oasis (highest carrying capacity)
TERRAIN_MOUNTAIN = 6  # Impassable alpine barrier ridge (blocks movement & isolates valleys)

TERRAIN_NAMES = {
    TERRAIN_DEEP_SEA: "deep_sea",
    TERRAIN_SHALLOWS: "shallows",
    TERRAIN_PLAINS: "plains",
    TERRAIN_HIGHLAND: "highland",
    TERRAIN_BARREN: "barren",
    TERRAIN_FERTILE: "fertile_valley",
    TERRAIN_MOUNTAIN: "mountain_barrier",
}

MACRO_DIMS = 16
STRATUM_A_SLICE = slice(0, 5)
STRATUM_B_SLICE = slice(5, 11)
STRATUM_C_SLICE = slice(11, 16)

# Precomputed lookup table for walkable land codes (uint8 -> bool)
_WALKABLE_LUT = np.array([False, False, True, True, True, True, False], dtype=np.bool_)


@dataclass(slots=True)
class ProbeResult:
    """Result of an agent observing or actively pinging the world."""

    shadow: np.ndarray
    extended_signal: np.ndarray
    impulse_response: float
    local_resource: float
    noise_level: float
    reach_used: float
    terrain: int
    island_id: int
    biome_visibility_mask: np.ndarray


class ReductiveWorld:
    """Quantitative multi-level reality with compact memory layout and zero-alloc dynamics."""

    def __init__(self, config: RealityConfig, rng: np.random.Generator) -> None:
        self.config = config
        self.rng = rng
        self.tick: int = 0
        self.width: int = config.grid_width
        self.height: int = config.grid_height
        d = config.latent_dims

        # 1. Compact geographic grids (float32 / uint8 / int16)
        self.elevation: np.ndarray = np.zeros((self.height, self.width), dtype=np.float32)
        self.terrain: np.ndarray = np.zeros((self.height, self.width), dtype=np.uint8)
        self.island_id: np.ndarray = np.full((self.height, self.width), -1, dtype=np.int16)
        self.island_centers: Dict[int, Tuple[int, int]] = {}
        self.island_cells: Dict[int, List[Tuple[int, int]]] = {}
        self.explored: np.ndarray = np.zeros((self.height, self.width), dtype=np.bool_)

        # Cached terrain-derived fields (rebuilt only when geography changes)
        self._habitable_mask: np.ndarray = np.zeros((self.height, self.width), dtype=np.bool_)
        self._habitable_count: int = 0
        self._total_fertility: float = 0.0
        self._local_nonlin: np.ndarray = np.zeros((self.height, self.width, 1), dtype=np.float32)
        self._one_minus_diss: np.ndarray = np.ones((self.height, self.width, 1), dtype=np.float32)

        self._generate_geography()

        # 2. Level 0: Substrate latent state tensor (height, width, latent_dims) in float32
        self.state: np.ndarray = rng.normal(0.0, 0.25, size=(self.height, self.width, d)).astype(np.float32)

        # Resource fields (float32)
        self.resource_cap: np.ndarray = np.zeros((self.height, self.width), dtype=np.float32)
        self._init_resources()
        self.resources: np.ndarray = self.resource_cap.copy()

        # Coupling matrix A (d x d, float32)
        raw_a = rng.normal(0.0, 0.4, size=(d, d))
        for i in range(d):
            raw_a[(i + 1) % d, i] += 0.55
            raw_a[i, i] = 0.45
        eigvals = np.linalg.eigvals(raw_a)
        max_eig = float(np.max(np.abs(eigvals))) + 1e-8
        self.coupling_matrix: np.ndarray = (raw_a * (0.85 / max_eig)).astype(np.float32)
        self._coupling_T: np.ndarray = np.ascontiguousarray(self.coupling_matrix.T)

        # Shadow projection matrix P (shadow_dims x latent_dims, float32)
        proj = rng.normal(0.0, 0.6, size=(config.shadow_dims, d)).astype(np.float32)
        norms = np.linalg.norm(proj, axis=1, keepdims=True) + np.float32(1e-8)
        self.shadow_projection: np.ndarray = proj / norms

        # Level 2: Hidden 16D macro-level & deep-substrate parameters
        self.true_frequency: float = config.hidden_frequency
        self.true_threshold: float = config.hidden_threshold
        self.highland_resonance: float = float(np.clip(0.55 + rng.normal(0.0, 0.14), 0.25, 0.95))
        self.coastal_damping: float = float(np.clip(0.35 + rng.normal(0.0, 0.12), 0.15, 0.85))
        self.desert_dissipation: float = float(np.clip(0.68 + rng.normal(0.0, 0.12), 0.30, 0.95))
        self.valley_flux_gain: float = float(np.clip(0.62 + rng.normal(0.0, 0.12), 0.25, 0.95))
        self.alpine_reflection: float = float(np.clip(0.78 + rng.normal(0.0, 0.10), 0.40, 0.98))
        self.deep_substrate_laws: np.ndarray = rng.uniform(0.35, 1.35, size=5).astype(np.float32)
        self.regime_shifted: bool = False

        # Pending emissions & pre-allocated reusable scratch buffers for zero-alloc `step()`
        self._pending_emissions: np.ndarray = np.zeros_like(self.state)
        self._buf_mixed: np.ndarray = np.empty_like(self.state)
        self._buf_neigh: np.ndarray = np.empty_like(self.state)
        self._buf_mag: np.ndarray = np.empty((self.height, self.width), dtype=np.float32)
        self._buf_stab: np.ndarray = np.empty((self.height, self.width), dtype=np.float32)
        self._cached_macro: Optional[np.ndarray] = None

        self._rebuild_terrain_caches()

    def _rebuild_terrain_caches(self) -> None:
        """Recompute cached biome masks, fertility totals, and physics coefficients."""
        self._habitable_mask = _WALKABLE_LUT[self.terrain]
        self._habitable_count = int(np.count_nonzero(self._habitable_mask))
        self._total_fertility = float(np.sum(self.resource_cap[self._habitable_mask]))

        highland = (self.terrain == TERRAIN_HIGHLAND).astype(np.float32)[:, :, None]
        water = (self.terrain <= TERRAIN_SHALLOWS).astype(np.float32)[:, :, None]
        self._local_nonlin = np.float32(self.config.nonlinearity) * (
            np.float32(1.0) + np.float32(self.highland_resonance) * highland
        )
        local_diss = np.float32(self.config.dissipation) * (
            np.float32(1.0) + np.float32(self.coastal_damping) * water
        )
        self._one_minus_diss = np.float32(1.0) - local_diss

    def _generate_geography(self) -> None:
        """Build a realistic continental-archipelago map using vectorized float32 kernels."""
        h, w = self.height, self.width
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        elev = np.zeros((h, w), dtype=np.float32)

        cx, cy = np.float32(w * 0.48), np.float32(h * 0.50)
        d1 = np.hypot((xx - (cx - w * 0.08)) / max(w * 0.16, 3.5), (yy - (cy - h * 0.06)) / max(h * 0.28, 2.5))
        d2 = np.hypot((xx - (cx + w * 0.09)) / max(w * 0.15, 3.2), (yy - (cy + h * 0.08)) / max(h * 0.25, 2.2))
        np.maximum(elev, np.float32(0.94) * np.exp(np.float32(-0.90) * d1 * d1), out=elev)
        np.maximum(elev, np.float32(0.88) * np.exp(np.float32(-0.95) * d2 * d2), out=elev)

        n_outer = max(5, self.config.island_count)
        angles = np.linspace(0, 2 * np.pi, n_outer, endpoint=False) + self.rng.uniform(0.1, 0.55)
        for i, ang in enumerate(angles):
            dist_scale = 0.34 if i % 2 == 0 else 0.43
            rx = w * self.rng.uniform(dist_scale - 0.03, dist_scale + 0.04)
            ry = h * self.rng.uniform(dist_scale - 0.04, dist_scale + 0.04)
            ix = np.float32(np.clip(cx + rx * np.cos(ang), w * 0.08, w * 0.92))
            iy = np.float32(np.clip(cy + ry * np.sin(ang), h * 0.10, h * 0.90))
            rad_x = np.float32(w * (self.rng.uniform(0.09, 0.14) if i % 2 == 0 else self.rng.uniform(0.06, 0.10)))
            rad_y = np.float32(h * (self.rng.uniform(0.11, 0.17) if i % 2 == 0 else self.rng.uniform(0.08, 0.13)))
            d_isl = np.hypot((xx - ix) / max(float(rad_x), 2.5), (yy - iy) / max(float(rad_y), 2.0))
            peak = np.float32(self.rng.uniform(0.80, 1.06))
            np.maximum(elev, peak * np.exp(np.float32(-0.88) * d_isl * d_isl), out=elev)

        noise = self.rng.normal(0.0, 0.11, size=(h, w)).astype(np.float32)
        for _ in range(4):
            noise = (
                noise
                + np.roll(noise, 1, axis=0)
                + np.roll(noise, -1, axis=0)
                + np.roll(noise, 1, axis=1)
                + np.roll(noise, -1, axis=1)
            ) * np.float32(0.2)
        np.clip(elev + noise, 0.0, 1.2, out=elev)
        self.elevation = elev

        sea = np.float32(self.config.sea_level)
        moisture = self.rng.uniform(0.0, 1.0, size=(h, w)).astype(np.float32)
        for _ in range(5):
            moisture = (
                moisture
                + np.roll(moisture, 1, axis=0)
                + np.roll(moisture, -1, axis=0)
                + np.roll(moisture, 1, axis=1)
                + np.roll(moisture, -1, axis=1)
            ) * np.float32(0.2)

        self.terrain.fill(TERRAIN_PLAINS)
        self.terrain[elev < sea] = TERRAIN_SHALLOWS
        self.terrain[elev < sea - np.float32(0.13)] = TERRAIN_DEEP_SEA
        self.terrain[(elev >= sea) & (elev > sea + np.float32(0.34))] = TERRAIN_HIGHLAND
        self.terrain[(elev >= sea) & (elev > sea + np.float32(0.48))] = TERRAIN_MOUNTAIN
        barren_mask = (self.terrain == TERRAIN_PLAINS) & (moisture < 0.44) & (elev > sea + np.float32(0.05))
        fertile_mask = (self.terrain == TERRAIN_PLAINS) & (moisture > 0.54) & (elev < sea + np.float32(0.24))
        self.terrain[barren_mask] = TERRAIN_BARREN
        self.terrain[fertile_mask] = TERRAIN_FERTILE

        self._label_islands()

    def _label_islands(self) -> None:
        """Assign contiguous walkable land regions integer island IDs via flat-index BFS."""
        h, w = self.height, self.width
        self.island_id.fill(-1)
        self.island_cells.clear()
        self.island_centers.clear()

        walkable = _WALKABLE_LUT[self.terrain].ravel()
        visited = np.zeros(h * w, dtype=np.bool_)
        raw_components: List[List[Tuple[int, int]]] = []
        raw_centroids: List[Tuple[float, float]] = []

        land_indices = np.flatnonzero(walkable)
        for start in land_indices:
            s = int(start)
            if visited[s]:
                continue
            visited[s] = True
            q = deque([s])
            comp: List[Tuple[int, int]] = []
            sum_x = 0
            sum_y = 0
            while q:
                idx = q.popleft()
                cy, cx = divmod(idx, w)
                comp.append((cx, cy))
                sum_x += cx
                sum_y += cy
                # 4 neighbors using flat offsets
                if cx + 1 < w:
                    ni = idx + 1
                    if walkable[ni] and not visited[ni]:
                        visited[ni] = True
                        q.append(ni)
                if cx > 0:
                    ni = idx - 1
                    if walkable[ni] and not visited[ni]:
                        visited[ni] = True
                        q.append(ni)
                if cy + 1 < h:
                    ni = idx + w
                    if walkable[ni] and not visited[ni]:
                        visited[ni] = True
                        q.append(ni)
                if cy > 0:
                    ni = idx - w
                    if walkable[ni] and not visited[ni]:
                        visited[ni] = True
                        q.append(ni)
            n = len(comp)
            raw_components.append(comp)
            raw_centroids.append((sum_x / n, sum_y / n))

        mid_x, mid_y = w * 0.5, h * 0.5
        order = sorted(
            range(len(raw_components)),
            key=lambda i: (raw_centroids[i][0] - mid_x) ** 2 + (raw_centroids[i][1] - mid_y) ** 2,
        )
        for new_idx, old_idx in enumerate(order):
            comp = raw_components[old_idx]
            mx, my = raw_centroids[old_idx]
            self.island_cells[new_idx] = comp
            for x, y in comp:
                self.island_id[y, x] = new_idx
            self.island_centers[new_idx] = min(comp, key=lambda c: (c[0] - mx) ** 2 + (c[1] - my) ** 2)

    @staticmethod
    def _is_walkable_land_code(code: int) -> bool:
        return bool(_WALKABLE_LUT[code]) if 0 <= code < 7 else False

    def _init_resources(self) -> None:
        h, w = self.height, self.width
        cap = np.full((h, w), 0.06, dtype=np.float32)
        t = self.terrain
        for code, mean, std, lo, hi in (
            (TERRAIN_FERTILE, 0.92, 0.07, 0.72, 1.0),
            (TERRAIN_PLAINS, 0.62, 0.10, 0.40, 0.82),
            (TERRAIN_HIGHLAND, 0.42, 0.10, 0.22, 0.65),
            (TERRAIN_BARREN, 0.14, 0.05, 0.05, 0.25),
            (TERRAIN_SHALLOWS, 0.28, 0.08, 0.12, 0.45),
        ):
            m = t == code
            cnt = int(np.count_nonzero(m))
            if cnt:
                cap[m] = np.clip(self.rng.normal(mean, std, size=cnt), lo, hi).astype(np.float32)
        cap[t == TERRAIN_MOUNTAIN] = np.float32(0.05)
        self.resource_cap = cap

    def apply_geological_event(self, kind: Optional[str] = None) -> str:
        """Apply a dynamic geological/climate change that isolates populations."""
        choices = ("sea_level_rise", "mountain_uplift", "aridification")
        ev = kind if kind in choices else str(self.rng.choice(choices))
        prev_islands = self.num_islands

        if ev == "sea_level_rise":
            self.config.sea_level = float(min(0.56, self.config.sea_level + 0.045))
            sea = np.float32(self.config.sea_level)
            low_land = (
                (self.terrain == TERRAIN_PLAINS)
                | (self.terrain == TERRAIN_FERTILE)
                | (self.terrain == TERRAIN_BARREN)
            ) & (self.elevation < sea)
            deep = low_land & (self.elevation < sea - np.float32(0.10))
            shal = low_land & ~deep
            flooded = int(np.count_nonzero(low_land))
            self.terrain[deep] = TERRAIN_DEEP_SEA
            self.terrain[shal] = TERRAIN_SHALLOWS
            self.resource_cap[deep] = np.float32(0.06)
            self.resource_cap[shal] = np.float32(0.18)
            np.minimum(self.resources, self.resource_cap, out=self.resources)
            self._label_islands()
            self._rebuild_terrain_caches()
            return (
                f"GEOLOGY: Sea-Level Rise flooded {flooded} coastal tiles "
                f"(landmasses {prev_islands}->{self.num_islands})"
            )

        if ev == "mountain_uplift":
            if self.island_cells:
                largest_isl = max(self.island_cells, key=lambda k: len(self.island_cells[k]))
                cx, cy = self.island_centers[largest_isl]
            else:
                cx, cy = self.width // 2, self.height // 2
            uplifted = 0
            vertical = bool(self.rng.random() < 0.65)
            span = int(self.rng.integers(max(8, self.height // 4), max(14, self.height // 2)))
            thickness = max(1, self.width // 90)
            for k in range(-span // 2, span // 2 + 1):
                for off in range(-thickness, thickness + 1):
                    if vertical:
                        mx = int(np.clip(cx + int(round(0.35 * k)) + off, 1, self.width - 2))
                        my = int(np.clip(cy + k, 1, self.height - 2))
                    else:
                        mx = int(np.clip(cx + k, 1, self.width - 2))
                        my = int(np.clip(cy + int(round(0.35 * k)) + off, 1, self.height - 2))
                    if _WALKABLE_LUT[self.terrain[my, mx]]:
                        self.terrain[my, mx] = TERRAIN_MOUNTAIN
                        self.elevation[my, mx] = np.float32(1.15)
                        self.resource_cap[my, mx] = np.float32(0.05)
                        self.resources[my, mx] = np.float32(0.05)
                        uplifted += 1
            self._label_islands()
            self._rebuild_terrain_caches()
            return (
                f"GEOLOGY: Tectonic Mountain Uplift raised {uplifted} peaks "
                f"(regions {prev_islands}->{self.num_islands})"
            )

        band_y = int(self.rng.integers(max(4, self.height // 4), min(self.height - 4, (3 * self.height) // 4)))
        half_w = max(2, self.height // 18)
        y_lo, y_hi = max(0, band_y - half_w), min(self.height, band_y + half_w + 1)
        sub = self.terrain[y_lo:y_hi, :]
        candidates = (sub == TERRAIN_FERTILE) | (sub == TERRAIN_PLAINS)
        mask = candidates & (self.rng.random(sub.shape) < 0.62)
        dried = int(np.count_nonzero(mask))
        sub[mask] = TERRAIN_BARREN
        self.resource_cap[y_lo:y_hi, :][mask] = np.float32(0.14)
        np.minimum(self.resources[y_lo:y_hi, :], self.resource_cap[y_lo:y_hi, :], out=self.resources[y_lo:y_hi, :])
        self._rebuild_terrain_caches()
        return f"GEOLOGY: Regional Aridification turned {dried} fertile tiles into desert barrier"

    def estimated_carrying_capacity(self, tech_factor: float = 0.0) -> float:
        """O(1) cached ecological carrying capacity scaled for 10x individual population on 2x land.

        On a 256x100 map (~9,500 habitable tiles), early forager populations hover ~220-300
        individuals and expand smoothly toward ~550-700 as agrarian/scientific tech matures.
        """
        area_scale = float(np.sqrt(max(self._total_fertility, 1.0) / 1000.0))
        return 190.0 * area_scale * (0.45 + 0.75 * float(np.clip(tech_factor, 0.0, 1.2)))

    @property
    def num_islands(self) -> int:
        return len(self.island_cells)

    @property
    def habitable_cell_count(self) -> int:
        return self._habitable_count

    def exploration_coverage(self) -> float:
        """Fraction of habitable land cells explored by the civilization."""
        if self._habitable_count == 0:
            return 0.0
        return float(np.count_nonzero(self.explored & self._habitable_mask) / self._habitable_count)

    def mark_explored(self, pos: Tuple[int, int], radius: int = 1) -> None:
        x0, y0 = pos
        w, h = self.width, self.height
        y_lo = max(0, y0 - radius)
        y_hi = min(h, y0 + radius + 1)
        x_lo = max(0, x0 - radius)
        x_hi = min(w, x0 + radius + 1)
        if radius <= 1:
            self.explored[y_lo:y_hi, x_lo:x_hi] = True
            return
        # Fast Manhattan diamond slice
        for ny in range(y_lo, y_hi):
            rem = radius - abs(ny - y0)
            xl = max(0, x0 - rem)
            xh = min(w, x0 + rem + 1)
            self.explored[ny, xl:xh] = True

    def is_land(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return 0 <= x < self.width and 0 <= y < self.height and bool(_WALKABLE_LUT[self.terrain[y, x]])

    def terrain_at(self, pos: Tuple[int, int]) -> int:
        x = pos[0]
        y = pos[1]
        if x < 0:
            x = 0
        elif x >= self.width:
            x = self.width - 1
        if y < 0:
            y = 0
        elif y >= self.height:
            y = self.height - 1
        return int(self.terrain[y, x])

    def island_at(self, pos: Tuple[int, int]) -> int:
        x = pos[0]
        y = pos[1]
        if x < 0:
            x = 0
        elif x >= self.width:
            x = self.width - 1
        if y < 0:
            y = 0
        elif y >= self.height:
            y = self.height - 1
        return int(self.island_id[y, x])

    def movement_cost(self, target_pos: Tuple[int, int], seafaring_tier: int = 0) -> Tuple[float, bool]:
        """Return (energy_cost, passable) for moving onto target_pos given seafaring_tier."""
        t = int(self.terrain[target_pos[1], target_pos[0]])
        if t == TERRAIN_PLAINS:
            return 0.025, True
        if t == TERRAIN_FERTILE:
            return 0.015, True
        if t == TERRAIN_HIGHLAND:
            return 0.075, True
        if t == TERRAIN_BARREN:
            return 0.10, True
        if t == TERRAIN_MOUNTAIN:
            return (0.34, True) if seafaring_tier >= 3 else (99.0, False)
        if t == TERRAIN_SHALLOWS:
            return (0.055, True) if seafaring_tier >= 1 else (0.18, True)
        # Deep sea
        if seafaring_tier == 0:
            return 99.0, False
        if seafaring_tier == 1:
            return self.config.sea_crossing_cost, True
        if seafaring_tier == 2:
            return self.config.sea_crossing_cost * 0.45, True
        return self.config.sea_crossing_cost * 0.25, True

    def water_between(self, pos_a: Tuple[int, int], pos_b: Tuple[int, int]) -> bool:
        """Fast integer-stepped check if a straight line crosses water or alpine mountains."""
        x0, y0 = pos_a
        x1, y1 = pos_b
        dx = x1 - x0
        dy = y1 - y0
        steps = max(abs(dx), abs(dy))
        if steps <= 1:
            return False
        terrain = self.terrain
        inv = 1.0 / steps
        for s in range(1, steps):
            t = s * inv
            ix = int(x0 + dx * t + 0.5)
            iy = int(y0 + dy * t + 0.5)
            code = int(terrain[iy, ix])
            if code <= TERRAIN_SHALLOWS or code == TERRAIN_MOUNTAIN:
                return True
        return False

    def biome_visibility_mask(
        self, pos: Tuple[int, int], reach: float = 1.0, extra_channels: int = 0, paradigm_level: int = 0
    ) -> np.ndarray:
        """Which dimensions of the 16D reality vector are observable from `pos` given tech & paradigm."""
        t = self.terrain_at(pos)
        isl = self.island_at(pos)
        mask = np.zeros(MACRO_DIMS, dtype=np.float32)

        # Stratum A: Local mechanics
        if reach > 1.5:
            mask[0], mask[1], mask[2], mask[3], mask[4] = 0.73, 0.58, 0.78, 0.56, 0.73
        else:
            mask[0], mask[1], mask[2], mask[3], mask[4] = 0.45, 0.30, 0.50, 0.28, 0.45

        # Stratum B: Biome-specific & distal laws
        mask[5] = min(0.80, 0.25 + 0.12 * reach)
        if t == TERRAIN_HIGHLAND:
            if mask[1] < 0.85:
                mask[1] = 0.85
            if mask[3] < 0.88:
                mask[3] = 0.88
            mask[6] = 0.95
            mask[10] = 0.72
        elif t <= TERRAIN_SHALLOWS:
            if mask[0] < 0.88:
                mask[0] = 0.88
            mask[7] = 0.95
        elif t == TERRAIN_BARREN:
            mask[8] = 0.95
            if mask[4] < 0.82:
                mask[4] = 0.82
        elif t == TERRAIN_FERTILE:
            mask[9] = 0.95
            if mask[2] < 0.78:
                mask[2] = 0.78
        elif t == TERRAIN_PLAINS:
            if mask[5] < 0.45:
                mask[5] = 0.45
            mask[9] = 0.35

        if isl > 0:
            b_idx = 5 + (isl % 6)
            if mask[b_idx] < 0.80:
                mask[b_idx] = 0.80

        if reach >= 3.0:
            lift = min(0.55, 0.12 * (reach - 1.5))
            np.maximum(mask[5:11], lift, out=mask[5:11])

        if extra_channels >= 2 and paradigm_level >= 1:
            deep_access = min(
                0.95,
                0.18 * (extra_channels - 1) + 0.18 * paradigm_level + (0.15 if t == TERRAIN_HIGHLAND else 0.0),
            )
            n_deep = min(5, max(1, extra_channels + paradigm_level - 1))
            mask[11 : 11 + n_deep] = deep_access

        return mask

    def true_macro_vector(self) -> np.ndarray:
        """Cached 16D float32 ground-truth representation of Level 2 + Deep Substrate laws."""
        if self._cached_macro is None:
            diag_mean = float(np.mean(np.diag(self.coupling_matrix)))
            offdiag = self.coupling_matrix - np.diag(np.diag(self.coupling_matrix))
            offdiag_mean = float(np.mean(np.abs(offdiag)))
            self._cached_macro = np.array(
                [
                    self.config.coupling_strength * 2.0,
                    self.config.nonlinearity * 1.5,
                    self.true_frequency * 2.0,
                    self.true_threshold * 1.4,
                    diag_mean * 2.0,
                    offdiag_mean * 3.0,
                    self.highland_resonance * 1.4,
                    self.coastal_damping * 1.8,
                    self.desert_dissipation * 1.4,
                    self.valley_flux_gain * 1.5,
                    self.alpine_reflection * 1.3,
                    float(self.deep_substrate_laws[0]),
                    float(self.deep_substrate_laws[1]),
                    float(self.deep_substrate_laws[2]),
                    float(self.deep_substrate_laws[3]),
                    float(self.deep_substrate_laws[4]),
                ],
                dtype=np.float32,
            )
        return self._cached_macro

    def step(self) -> None:
        """Zero-allocation in-place float32 update of Level 0 substrate & resource dynamics."""
        self.tick += 1
        cfg = self.config

        shift_now = (cfg.regime_shift_tick > 0 and self.tick == cfg.regime_shift_tick) or (
            cfg.recurring_physics_shift_interval > 0 and self.tick % cfg.recurring_physics_shift_interval == 0
        )
        if shift_now:
            self.true_frequency = float(np.clip(self.true_frequency * self.rng.uniform(0.65, 1.55), 0.05, 0.95))
            self.true_threshold = float(np.clip(self.true_threshold * self.rng.uniform(0.70, 1.35), 0.2, 0.9))
            self.highland_resonance = float(np.clip(1.1 - self.highland_resonance, 0.2, 0.95))
            self.deep_substrate_laws = np.clip(
                self.deep_substrate_laws + self.rng.normal(0.0, 0.22, size=5), 0.25, 1.45
            ).astype(np.float32)
            self.coupling_matrix = np.roll(self.coupling_matrix, shift=1, axis=0)
            self._coupling_T = np.ascontiguousarray(self.coupling_matrix.T)
            self.regime_shifted = True
            self._cached_macro = None
            self._rebuild_terrain_caches()

        state = self.state
        mixed = self._buf_mixed
        neigh = self._buf_neigh

        # 1. Local channel mixing: mixed = state @ A^T (in-place matmul)
        np.matmul(state, self._coupling_T, out=mixed)

        # 2. 4-neighbor spatial average without np.pad allocation (clamped edge slices)
        neigh.fill(0.0)
        neigh[1:, :, :] += state[:-1, :, :]
        neigh[0, :, :] += state[0, :, :]
        neigh[:-1, :, :] += state[1:, :, :]
        neigh[-1, :, :] += state[-1, :, :]
        neigh[:, 1:, :] += state[:, :-1, :]
        neigh[:, 0, :] += state[:, 0, :]
        neigh[:, :-1, :] += state[:, 1:, :]
        neigh[:, -1, :] += state[:, -1, :]
        neigh *= np.float32(0.25)

        # diffused -> stored in-place in `mixed`
        cs = np.float32(cfg.coupling_strength)
        mixed *= np.float32(1.0) - cs
        neigh *= cs
        mixed += neigh

        # 3. Nonlinear "pinball bumper" kick (reusing `neigh` as scratch for tanh kick)
        np.einsum("ijk,ijk->ij", mixed, mixed, out=self._buf_mag)
        np.sqrt(self._buf_mag, out=self._buf_mag)
        trigger = (self._buf_mag > np.float32(self.true_threshold))[:, :, None]
        np.multiply(mixed, np.float32(2.0), out=neigh)
        np.tanh(neigh, out=neigh)
        neigh *= self._local_nonlin
        neigh *= trigger
        mixed += neigh

        # 4. Dissipation + macro oscillatory drive + agent emissions + process noise
        mixed *= self._one_minus_diss
        phase_arg = 2.0 * np.pi * self.true_frequency * self.tick
        mixed[:, :, 0] += np.float32(0.18 * np.sin(phase_arg))
        if cfg.latent_dims > 1:
            mixed[:, :, 1] += np.float32(0.12 * np.cos(phase_arg))
        mixed += self._pending_emissions
        self._pending_emissions.fill(0.0)

        if cfg.process_noise > 0.0:
            # Fast float32 standard_normal directly into `neigh` buffer
            self.rng.standard_normal(size=state.shape, dtype=np.float32, out=neigh)
            neigh *= np.float32(cfg.process_noise)
            mixed += neigh

        np.clip(mixed, np.float32(-3.0), np.float32(3.0), out=state)

        # 5. In-place resource regeneration toward biome-specific carrying capacity
        np.einsum("ijk,ijk->ij", state, state, out=self._buf_mag)
        np.sqrt(self._buf_mag, out=self._buf_mag)
        np.multiply(self._buf_mag, np.float32(-0.30), out=self._buf_stab)
        np.exp(self._buf_stab, out=self._buf_stab)
        self._buf_stab *= np.float32(0.6)
        self._buf_stab += np.float32(0.4)
        self._buf_stab *= np.float32(cfg.resource_regen)
        # resources += stab * (resource_cap - resources)
        np.subtract(self.resource_cap, self.resources, out=self._buf_mag)
        self._buf_mag *= self._buf_stab
        self.resources += self._buf_mag
        np.clip(self.resources, np.float32(0.0), self.resource_cap, out=self.resources)

    def harvest_resource(self, pos: Tuple[int, int], amount: float) -> float:
        """Agent consumes local resource and leaves a physical footprint in the substrate."""
        x, y = pos
        available = float(self.resources[y, x])
        taken = available if amount > available else (0.0 if amount < 0.0 else amount)
        self.resources[y, x] = np.float32(available - taken)
        self._pending_emissions[y, x, 0] -= np.float32(0.14 * taken)
        return taken

    def emit_perturbation(self, pos: Tuple[int, int], signal: np.ndarray, radius: int = 1) -> None:
        """Agent emits an output into the local environment, affecting nearby cells & agents."""
        d = self.config.latent_dims
        n = min(d, len(signal))
        x0, y0 = pos
        w, h = self.width, self.height
        em = self._pending_emissions
        for dy in range(-radius, radius + 1):
            ny = y0 + dy
            if ny < 0 or ny >= h:
                continue
            ady = abs(dy)
            for dx in range(-radius, radius + 1):
                nx = x0 + dx
                if nx < 0 or nx >= w:
                    continue
                dist = abs(dx) + ady
                if dist <= radius:
                    wt = np.float32(1.0 / (1.0 + dist))
                    for c in range(n):
                        em[ny, nx, c] += wt * np.float32(signal[c])

    def observe_and_ping(
        self,
        pos: Tuple[int, int],
        instrument: Optional[Instrument] = None,
        active_ping: bool = False,
        paradigm_level: int = 0,
    ) -> ProbeResult:
        """Observe proximal shadows (Level 1) and optionally probe latent/distal structure."""
        x, y = pos
        local_latent = self.state[y, x]

        noise_mult = instrument.noise_multiplier if instrument else 1.0
        eff_noise = self.config.sensor_noise * noise_mult
        reach = instrument.reach if instrument else 1.0

        # Level 1 shadow observation
        shadow = (self.shadow_projection @ local_latent) + self.rng.normal(
            0.0, eff_noise, size=self.config.shadow_dims
        ).astype(np.float32)

        extended = np.zeros(self.config.latent_dims, dtype=np.float32)
        if active_ping and instrument is not None:
            revealed = min(self.config.latent_dims, 1 + instrument.extra_channels)
            if reach >= 2.0:
                nx_hi = min(self.width - 1, x + 1)
                nx_lo = max(0, x - 1)
                ny_hi = min(self.height - 1, y + 1)
                ny_lo = max(0, y - 1)
                ring = (
                    self.state[y, nx_hi]
                    + self.state[y, nx_lo]
                    + self.state[ny_hi, x]
                    + self.state[ny_lo, x]
                ) * np.float32(0.25)
                signal_src = np.float32(0.65) * local_latent + np.float32(0.35) * ring
            else:
                signal_src = local_latent
            extended[:revealed] = signal_src[:revealed] + self.rng.normal(
                0.0, eff_noise * 0.7, size=revealed
            ).astype(np.float32)

        impulse_resp = 0.0
        if active_ping:
            power = instrument.perturbation_power if instrument else 0.15
            impulse = np.zeros(self.config.latent_dims, dtype=np.float32)
            impulse[0] = np.float32(power)
            next_local = self.coupling_matrix @ (local_latent + impulse)
            mag = float(np.linalg.norm(next_local))
            if mag > self.true_threshold:
                nonlin = self.config.nonlinearity * (
                    1.0 + (self.highland_resonance if self.terrain[y, x] == TERRAIN_HIGHLAND else 0.0)
                )
                next_local = next_local + np.float32(nonlin) * np.tanh(next_local * np.float32(2.0))
            baseline = self.coupling_matrix @ local_latent
            impulse_resp = float(np.linalg.norm(next_local - baseline)) + float(
                self.rng.normal(0.0, eff_noise * 0.5)
            )
            self.emit_perturbation(pos, impulse * np.float32(0.4), radius=1)

        vis = (
            self.biome_visibility_mask(
                pos,
                reach=reach,
                extra_channels=(instrument.extra_channels if instrument else 0),
                paradigm_level=paradigm_level,
            )
            if active_ping
            else np.empty(0, dtype=np.float32)
        )

        return ProbeResult(
            shadow=shadow,
            extended_signal=extended,
            impulse_response=impulse_resp,
            local_resource=float(self.resources[y, x]),
            noise_level=eff_noise,
            reach_used=reach,
            terrain=int(self.terrain[y, x]),
            island_id=int(self.island_id[y, x]),
            biome_visibility_mask=vis,
        )
