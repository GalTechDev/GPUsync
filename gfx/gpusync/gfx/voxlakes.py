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
        # Banks: from just above the level at the shore, rising at about 30° (the land above cut down to them), and where
        # the land falls away, a moraine holding the water (sloping down outward); back to the land itself, smoothly, by
        # the edge of the lake's square (no wall there where the land stands higher than the banks or lower than the
        # moraine)
        out = np.maximum(rr - 1.0, 0.0) * r
        bank = level + 0.4 + out * 0.55
        crest = max(8.0, 1.5 * cell)
        moraine = level + 0.6 - np.maximum(out - crest, 0.0) * 0.9  # (its crest a few metres wide)
        outside = np.minimum(np.maximum(sub, moraine), bank)
        edge = np.minimum(np.minimum(xs[None, :] - (cx - 1.6 * r), (cx + 1.6 * r) - xs[None, :]),
                          np.minimum(ys[:, None] - (cy - 1.6 * r), (cy + 1.6 * r) - ys[:, None]))  # fmt: skip
        past = np.maximum(out - crest, 0.0)  # (the shore and the crest kept: the water held)
        back = np.clip(past / np.maximum(past + np.maximum(edge, 0.0), 1e-6), 0.0, 1.0)
        outside = outside + (sub - outside) * back * back * (3.0 - 2.0 * back)
        new = np.where(inside, np.full_like(sub, level) if flat else np.minimum(sub, bed), outside)
        height[j0:j1, i0:i1] = new
        if biome is not None:
            biome[j0:j1, i0:i1] = np.where(inside, 6 if water is not None else BIOME, biome[j0:j1, i0:i1])
        if water is not None:
            water[j0:j1, i0:i1] = np.where(inside, level, water[j0:j1, i0:i1])


def valley_spawn(cfg, near: tuple | None = None, reach: float = 24000.0) -> dict | None:
    """A place to start by a mountain lake: the lake (1150 to 1820 m) with the most forest around it, in the deepest
    valley, with the most snowy summits 2.5 to 12 km away, within `reach` m of `near` (m of the land; default: the land `find_land` picks),
    and on its shore the point facing those summits across the water. `{x, y, ground, yaw, lake}`: m of the land,
    the ground's altitude there, the azimuth (degrees, clockwise from +y) toward the lake's middle, `(cx, cy, radius,
    level)`; None if no lake fits."""
    from .kernels.kvoxgen import vox_columns
    from .voxels import VoxelWorld, find_land

    if near is None:
        o = find_land(cfg)
        near = (o[0] + cfg.nx * cfg.voxel / 2, o[1] + cfg.ny * cfg.voxel / 2)
    step = 32.0
    n = int(2 * (reach + 12000.0) / step) // 8 * 8
    x0, y0 = near[0] - n * step / 2, near[1] - n * step / 2
    probe = VoxelWorld(replace(cfg, nx=8, ny=8, nz=8, voxel=1.0, floor=0.0, origin=(0.0, 0.0)), generate=False)
    prm = probe._gen_params()
    prm[16], prm[17], prm[18] = x0, y0, step
    h, b = (a.numpy() for a in vox_columns(np.zeros((n, n), np.float32), prm, device=probe.device)[:2])
    h = h.astype(np.float64)
    K = int(12000.0 / step)
    yy, xx = np.ogrid[-K : K + 1, -K : K + 1]
    far_ring = (np.hypot(xx, yy) * step > 2500.0) & (np.hypot(xx, yy) * step < 12000.0)
    yy, xx = np.ogrid[-16:17, -16:17]
    near_ring = np.hypot(xx, yy) * step
    best = []
    for cx, cy, r, level in lakes_over(cfg, near[0] - reach, near[1] - reach, near[0] + reach, near[1] + reach):
        if not 1150.0 < level < 1820.0:
            continue
        i, j = int((cx - x0) / step), int((cy - y0) / step)
        if not (K <= i < n - K and K <= j < n - K):
            continue
        # Forest around (the woods of the hills, the mountains' below the tree line)
        ring = (near_ring > r + 60.0) & (near_ring < 520.0)
        bb, hh = b[j - 16 : j + 17, i - 16 : i + 17][ring], h[j - 16 : j + 17, i - 16 : i + 17][ring]
        forest = float((np.isin(bb, (1, 5)) | ((bb == 4) & (hh < cfg.tree_line - 50.0))).mean())
        rise = float(np.percentile(hh, 70.0)) - level  # (in a valley: the slopes rising around)
        # Snowy summits around, and which way they lie
        sub = h[j - K : j + K + 1, i - K : i + K + 1]
        snow = float(((sub > cfg.snow_line) & far_ring).sum() * step * step / 1e6)
        if snow <= 0.0:
            continue
        pj, pi = np.unravel_index(int(np.argmax(np.where(far_ring, sub, -1e9))), sub.shape)
        toward = math.atan2(pj - K, pi - K)
        score = 2.0 * forest + (0.5 if forest > 0.6 else 0.0) + min(snow / 40.0, 1.5) + min(max(rise, 0.0) / 150.0, 1.0)
        best.append((score, (cx, cy, r, level), toward))
    best.sort(key=lambda c: -c[0])
    for _, (cx, cy, r, level), toward in best[:6]:
        # On the shore across from the summits: a little above the water, nearly flat
        s, m = 8.0, 200
        sx, sy = cx - m * s / 2, cy - m * s / 2
        hs = _heights(cfg, sx, sy, m, m, s)
        gy, gx = np.gradient(hs, s)
        jj, ii = np.indices(hs.shape)
        px, py = sx + ii * s, sy + jj * s
        d = np.hypot(px - cx, py - cy)
        da = np.abs((np.arctan2(py - cy, px - cx) - toward - math.pi + math.pi) % (2.0 * math.pi) - math.pi)
        rel = hs - level
        ok = (d > r + 15.0) & (d < r + 90.0) & (da < math.radians(60.0)) & (rel > 1.5) & (rel < 12.0) & (np.hypot(gx, gy) < 0.3)
        if not ok.any():
            continue
        score = np.where(ok, -np.abs(rel - 4.0) / 4.0 - 1.5 * da - 4.0 * np.hypot(gx, gy) - np.abs(d - r - 35.0) / 40.0, -1e9)
        k = np.unravel_index(int(np.argmax(score)), score.shape)
        x, y = float(px[k]), float(py[k])
        return dict(x=x, y=y, ground=float(hs[k]), yaw=math.degrees(math.atan2(cx - x, cy - y)), lake=(cx, cy, r, level))
    return None
