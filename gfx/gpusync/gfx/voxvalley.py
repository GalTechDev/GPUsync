"""Seas of cloud in the valleys of a voxel landscape: a flat-topped layer of low cloud (an inversion, its top between
900 and 1500 m) lying in great banks on the valleys, plains and lower slopes below it, the ranges rising out of it;
billowing and drifting (`kernels/kvalley.py`).

    valleys = ValleyClouds(world)                          # the detailed world (its land, its floor)
    rgb = valleys.apply(rgb, dist, cam, light, amount)     # after the land and the water, before the haze of the air

`amount` (0 to about 1.2): how much cloud the valleys hold (humid air, the morning: more)."""

from __future__ import annotations

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kvalley import valley_clouds


def _box(a: np.ndarray, k: int) -> np.ndarray:
    """Mean over squares of 2k + 1 cells (edges repeated)."""
    p = np.pad(a, k, mode="edge")
    c = np.pad(np.cumsum(np.cumsum(p, 0), 1), ((1, 0), (1, 0)))
    w = 2 * k + 1
    return (c[w:, w:] - c[:-w, w:] - c[w:, :-w] + c[:-w, :-w]) / (w * w)


def _vnoise(xs: np.ndarray, ys: np.ndarray, scale: float, seed: int) -> np.ndarray:
    """Value noise (0 to 1, smooth) over the grid `ys` × `xs` (m of the land): the same wherever asked."""
    u = xs / scale
    v = ys / scale
    iu, iv = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)
    fu, fv = u - iu, v - iv
    fu, fv = fu * fu * (3 - 2 * fu), fv * fv * (3 - 2 * fv)

    def h(i, j):
        k = (i[None, :] * 73856093) ^ (j[:, None] * 19349663) ^ (seed * 83492791)
        k = ((k ^ (k >> 13)) * 1274126177) & 0xFFFFFFFF
        return ((k >> 8) & 1023) / 1023.0

    a, b, c, d = h(iu, iv), h(iu + 1, iv), h(iu, iv + 1), h(iu + 1, iv + 1)
    return (a * (1 - fu[None, :]) + b * fu[None, :]) * (1 - fv[:, None]) + (c * (1 - fu[None, :]) + d * fu[None, :]) * fv[:, None]


def _min(a: np.ndarray, k: int) -> np.ndarray:
    """Minimum over squares of 2k + 1 cells."""
    out = a.copy()
    p = np.pad(a, k, mode="edge")
    n0, n1 = a.shape
    for dy in range(2 * k + 1):
        for dx in range(2 * k + 1):
            out = np.minimum(out, p[dy : dy + n0, dx : dx + n1])
    return out


class ValleyClouds:
    """A map of the valleys around the camera (`cells` × `cells` of `cell` m, made again as it moves away) and the
    clouds lying in them."""

    def __init__(self, world, *, cells: int = 256, cell: float = 100.0, thickness: float = 380.0, density: float = 0.018,
                 noise: float = 280.0, fade: float = 80.0, steps: int = 24, far: float = 12000.0) -> None:  # fmt: skip
        self.world, self.device = world, world.device
        self.cells, self.cell, self.thickness = cells, cell, thickness
        self.low, self.high = 900.0, 1500.0  # the top of the layer (m), from place to place
        self.density, self.noise, self.fade, self.steps, self.far = density, noise, fade, steps, far
        self.time = 0.0
        self.drift = np.zeros(2)
        self.frame = 0
        self._map = None  # (gpu map in the land, its corner (land m), centre, highest top, lowest ground)

    def _build(self, centre: np.ndarray) -> None:
        w = self.world
        cfg = w.config
        n, cell = self.cells, self.cell
        h, _, _, _, corner = w._far_map(centre, n, cell)
        h = h.astype(np.float64) + cfg.floor  # (altitude in the land)
        sea = cfg.sea_level
        # The layer's top: an inversion between `low` and `high` m, waving over some 12 km; it lies on all the land
        # below it (valleys, plains, the lower slopes) in great banks (a noise of 6 km: here a sea of cloud, there
        # clear valleys), deeper in valleys; over the sea, thinner
        xs = corner[0] + (np.arange(n) + 0.5) * cell
        ys = corner[1] + (np.arange(n) + 0.5) * cell
        top = self.low + (self.high - self.low) * _vnoise(xs, ys, 12000.0, 7)
        banks = np.clip((_vnoise(xs, ys, 6000.0, 13) * 0.7 + _vnoise(xs, ys, 2500.0, 21) * 0.3 - 0.38) * 3.0, 0.0, 1.0)
        valley = np.clip((_box(h, max(int(round(1200.0 / cell)), 1)) - h) / 400.0, 0.0, 1.0)
        under = np.clip((top - np.maximum(h, sea)) / 150.0, 0.0, 1.0)
        share = under * np.clip(banks + valley * 0.6, 0.0, 1.0) * np.where(h > sea + 2.0, 1.0, 0.45)
        share = _box(share, 1)
        both = np.stack([top, share], -1).astype(np.float32)
        hi = float(top[share > 0.01].max()) if (share > 0.01).any() else -1e9
        self._map = (upload_f32(both, device=self.device), np.asarray(corner, float), np.asarray(centre, float), hi, float(h.min()))

    def apply(self, rgb, dist, cam, light: dict, amount: float = 0.8, dt: float = 1.0 / 60.0, wind=(6.0, 2.0)):
        if amount <= 0.01:
            return rgb
        w = self.world
        cfg = w.config
        land = np.array([cfg.origin[0], cfg.origin[1], cfg.floor])
        eye = np.asarray(cam, float)[:3] + land
        if self._map is None or np.abs(eye[:2] - self._map[2]).max() > self.cells * self.cell / 5:
            self._build(eye[:2])
        gpu, corner, _, hi, lo = self._map
        if hi < -1e8:
            return rgb
        self.time += dt
        self.drift += np.asarray(wind, float) * 0.3 * dt
        self.frame += 1
        prm = np.zeros(32, np.float32)
        prm[0:3], prm[3:6], prm[6:9] = light["dir"], light["irradiance"], light["down"]
        prm[9] = self.density * min(amount, 1.5)
        prm[10] = hi + self.fade - cfg.floor
        prm[11], prm[12:14], prm[14], prm[15] = self.frame % 4096, -self.drift, self.steps, self.far
        prm[16:18] = corner - land[:2]
        prm[18], prm[19], prm[20], prm[21], prm[22] = self.cell, self.noise, lo - cfg.floor - 5.0, self.time, self.fade
        prm[23], prm[24] = cfg.floor, self.thickness
        r, g, b = rgb
        cam_gpu = upload_f32(np.asarray(cam, np.float32), device=self.device)
        return valley_clouds(r, g, b, dist, gpu, cam_gpu, prm, device=self.device)

    def shift(self, dx: float, dy: float, dz: float = 0.0) -> None:
        """Nothing to move: the map is in the coordinates of the land."""
