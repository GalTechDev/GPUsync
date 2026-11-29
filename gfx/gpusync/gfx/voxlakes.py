"""Mountain lakes of the endless land: tarns of 80 to 220 m lying flat in the hollows of the high ground, their water
the same whatever map shows them (the detailed world, its coarse ring, the far relief).

Candidates on a grid of `GRID` m of the land, a few of them kept (by a hash of their cell): where the ground at the
centre lies between `LOW` and `HIGH` m and the ground around (at 1.4 radius) can hold water near it (the
level: the lowest of the rim, at most `DEEPEST` m above or under the centre: dug into the ground), the lake is dug: a bowl under the level within
its radius, banks easing up to the land beyond. All from the noise of the land (`vox_columns`): a pure function of the
position, computed once per cell and kept.

    lakes = lakes_over(config, x0, y0, x1, y1)              # (cx, cy, radius, level) in m of the land
    dig(config, height_m, corner, cell, biome, water)       # into a map of the land (in place)"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

GRID = 400.0  # m between candidates
SHARE = 0.7  # of the candidates that may hold a lake (few places can: the flatter hollows)
LOW, HIGH = 450.0, 2300.0  # altitude of the lakes (m)
DEEPEST = 22.0  # how far the level may lie from the ground at the centre (m)
BIOME = 10  # a lake (the far relief draws water there; a coarse world, its surface)

_CACHE: dict = {}
_PROBE: dict = {}


def _hash(gi: np.ndarray, gj: np.ndarray, seed: int, salt: int) -> np.ndarray:
    k = (gi.astype(np.int64) * 73856093) ^ (gj.astype(np.int64) * 19349663) ^ (seed * 83492791 + salt * 2654435761)
    k = ((k ^ (k >> 13)) * 1274126177) & 0xFFFFFFFF
    return ((k >> 8) & 0xFFFF) / 65535.0


def _heights(cfg, xs: float, ys: float, nx: int, ny: int, step: float) -> np.ndarray:
    """Altitude (m of the land) of the ground on a grid of `nx` × `ny` points `step` m apart from (xs, ys) (its first
    point), from the same noise as every world."""
    from .kernels.kvoxgen import vox_columns
    from .voxels import VoxelWorld

    key = (cfg.seed, cfg.sea_level, cfg.base_height, cfg.hills, cfg.mountains, cfg.scale, cfg.range_size, cfg.mountain_size,
           cfg.continents, cfg.moisture_scale, cfg.climate, cfg.river_size, cfg.snow_line)  # fmt: skip
    probe = _PROBE.get(key)
    if probe is None:
        probe = _PROBE[key] = VoxelWorld(replace(cfg, nx=8, ny=8, nz=8, voxel=1.0, floor=0.0, origin=(0.0, 0.0)), generate=False)
    prm = probe._gen_params()
    prm[16], prm[17], prm[18] = xs - 0.5 * step, ys - 0.5 * step, step
    h = vox_columns(np.zeros((ny, nx), np.float32), prm, device=probe.device)[0].numpy()
    return h.astype(np.float64)


def lakes_over(cfg, x0: float, y0: float, x1: float, y1: float, margin: float = 400.0) -> list:
    """The lakes whose water reaches into the rectangle (m of the land): (cx, cy, radius, level)."""
    gi0, gi1 = int(math.floor((x0 - margin) / GRID)), int(math.floor((x1 + margin) / GRID))
    gj0, gj1 = int(math.floor((y0 - margin) / GRID)), int(math.floor((y1 + margin) / GRID))
    seed = cfg.seed
    ks = (cfg.seed, cfg.mountains, cfg.mountain_size, cfg.range_size)
    missing = [(i, j) for j in range(gj0, gj1 + 1) for i in range(gi0, gi1 + 1) if (ks, i, j) not in _CACHE]
    if missing:
        # The missing cells at once: the centre and eight points of the rim, each on the grid of the cells
        mi = np.array([m[0] for m in missing])
        mj = np.array([m[1] for m in missing])
        ia, ib, ja, jb = mi.min(), mi.max(), mj.min(), mj.max()
        nx, ny = ib - ia + 1, jb - ja + 1
        gi, gj = np.meshgrid(np.arange(ia, ib + 1), np.arange(ja, jb + 1))
        keep = _hash(gi, gj, seed, 1) < SHARE
        radius = 60.0 + 120.0 * _hash(gi, gj, seed, 2)
        cx = (gi + 0.5) * GRID
        cy = (gj + 0.5) * GRID
        if keep.any():
            centre = _heights(cfg, ia * GRID + 0.5 * GRID, ja * GRID + 0.5 * GRID, nx, ny, GRID)
            rim = np.full(centre.shape, 1e9)
            for a in range(8):
                ang = a * math.pi / 4.0
                # (the rim at 1.4 of a mean radius: one probe for all; a lake whose own rim is nearer is a little safer)
                ox, oy = math.cos(ang) * 170.0, math.sin(ang) * 170.0
                rim = np.minimum(rim, _heights(cfg, ia * GRID + 0.5 * GRID + ox, ja * GRID + 0.5 * GRID + oy, nx, ny, GRID))
            level = np.round(np.minimum(rim - 0.6, centre + DEEPEST) * 10.0) / 10.0  # (to 10 cm: the same whatever grid asked)
            ok = keep & (centre > LOW) & (centre < HIGH) & (level > centre - DEEPEST) & (level > cfg.sea_level + 5.0)
        else:
            ok, level = keep, np.zeros(keep.shape)
        for j in range(ny):
            for i in range(nx):
                k = (ks, int(ia + i), int(ja + j))
                if k in _CACHE:
                    continue
                _CACHE[k] = (float(cx[j, i]), float(cy[j, i]), float(radius[j, i]), float(level[j, i])) if ok[j, i] else None
        if len(_CACHE) > 400000:
            _CACHE.clear()
    out = []
    for j in range(gj0, gj1 + 1):
        for i in range(gi0, gi1 + 1):
            lk = _CACHE.get((ks, i, j))
            if lk is not None:
                cx_, cy_, r_, _ = lk
                if cx_ + r_ * 1.6 > x0 and cx_ - r_ * 1.6 < x1 and cy_ + r_ * 1.6 > y0 and cy_ - r_ * 1.6 < y1:
                    out.append(lk)
    return out


def dig(cfg, height: np.ndarray, corner, cell: float, biome: np.ndarray | None = None, water: np.ndarray | None = None,
        *, flat: bool = False) -> None:  # fmt: skip
    """The lakes into a map of altitudes `height` (m of the land, `(ny, nx)`, cells of `cell` m from `corner`): the
    bowl under the level within the radius, banks easing up beyond; `biome` set to `BIOME` (or 6, the bed of water, if
    `water` is given: the map's own water there, its level); `flat`: the surface at the level instead of a bowl (a map
    drawing the water itself). Where the land falls away from the shore, a moraine holds the water."""
    ny, nx = height.shape
    x0, y0 = corner
    lakes = lakes_over(cfg, x0, y0, x0 + nx * cell, y0 + ny * cell)
    for cx, cy, r, level in lakes:
        i0 = max(int((cx - 1.6 * r - x0) / cell), 0)
        i1 = min(int((cx + 1.6 * r - x0) / cell) + 2, nx)
        j0 = max(int((cy - 1.6 * r - y0) / cell), 0)
        j1 = min(int((cy + 1.6 * r - y0) / cell) + 2, ny)
        if i1 <= i0 or j1 <= j0:
            continue
        xs = x0 + (np.arange(i0, i1) + 0.5) * cell
        ys = y0 + (np.arange(j0, j1) + 0.5) * cell
        # A shore a little wavy (not a circle)
        ang = np.arctan2(ys[:, None] - cy, xs[None, :] - cx)
        rr = np.hypot(xs[None, :] - cx, ys[:, None] - cy) / (r * (1.0 + 0.14 * np.sin(3.0 * ang + cx * 0.01) + 0.08 * np.sin(5.0 * ang + cy * 0.013)))
        sub = height[j0:j1, i0:i1]
        inside = rr < 1.0
        depth = 1.0 + min(r * 0.08, 14.0) * (1.0 - rr * rr)
        bed = level - depth
        # Banks: from just above the level at the shore, rising at about 30° beyond (the land above cut down to them),
        # and where the land falls away, a moraine holding the water (sloping down outward)
        out = np.maximum(rr - 1.0, 0.0) * r
        bank = level + 0.4 + out * 0.55
        moraine = level + 0.6 - np.maximum(out - max(8.0, 1.5 * cell), 0.0) * 0.9  # (its crest a few metres wide)
        outside = np.minimum(np.maximum(sub, moraine), bank)
        new = np.where(inside, np.full_like(sub, level) if flat else np.minimum(sub, bed), outside)
        height[j0:j1, i0:i1] = new
        if biome is not None:
            biome[j0:j1, i0:i1] = np.where(inside, 6 if water is not None else BIOME, biome[j0:j1, i0:i1])
        if water is not None:
            water[j0:j1, i0:i1] = np.where(inside, level, water[j0:j1, i0:i1])
