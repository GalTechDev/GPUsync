"""Waterfalls from the mountain lakes: where a lake (`voxlakes.py`) spills over its lowest shore onto steep ground, its
water falls down the slope, a ribbon of white water rushing down with spray at its foot (`kernels/kfalls.py`).

    falls = Waterfalls(world)
    rgb = falls.apply(rgb, dist, cam, light)       # after the scenery and the water, before the haze of the air

Each lake's fall is traced once (from the noise of the land: the same in every world) and kept: from the lowest point
of its shore, down the steepest way, the steep stretches drawn (a fall, cascades), the gentle ones left out."""

from __future__ import annotations

import math

import numpy as np

from .kernels.k3d import upload_f32
from .kernels.kfalls import waterfalls
from .voxlakes import _heights, lakes_over

_FALLS: dict = {}


def trace(cfg, lake, *, cell: float = 6.0, reach: float = 420.0) -> tuple:
    """The fall of `lake` (cx, cy, radius, level): `(segments (n, 8), feet (m, 4))` in m of the land (segments: x0 y0
    z0 x1 y1 z1, width, how far down the fall it starts; feet: x y z, radius of the spray), or empty arrays."""
    cx, cy, r, level = lake
    key = (cfg.seed, cfg.mountains, round(cx, 1), round(cy, 1))
    if key in _FALLS:
        return _FALLS[key]
    half = r + reach
    n = int(2 * half / cell)
    x0, y0 = cx - half, cy - half
    h = _heights(cfg, x0 + 0.5 * cell, y0 + 0.5 * cell, n, n, cell)
    xs = x0 + (np.arange(n) + 0.5) * cell
    ys = y0 + (np.arange(n) + 0.5) * cell
    rr = np.hypot(xs[None, :] - cx, ys[:, None] - cy) / r
    # The outlet: the lowest ground just beyond the shore
    shore = (rr > 1.1) & (rr < 1.4)
    if not shore.any():
        _FALLS[key] = (np.zeros((0, 8)), np.zeros((0, 4)))
        return _FALLS[key]
    j, i = np.unravel_index(np.argmin(np.where(shore, h, 1e9)), h.shape)
    path = [(i, j)]
    seen = {(i, j)}
    for _ in range(400):
        best, bh = None, h[j, i]
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                a, b = i + di, j + dj
                if (di or dj) and 0 <= a < n and 0 <= b < n and (a, b) not in seen and h[b, a] < bh:
                    best, bh = (a, b), h[b, a]
        if best is None:
            break
        i, j = best
        seen.add(best)
        path.append(best)
    width = 5.0 + r / 22.0
    pts = np.array([(xs[a], ys[b], min(h[b, a], level)) for a, b in path])
    segs, feet = [], []
    down = 0.0
    run_drop = 0.0
    # Pieces of 3 cells; the steep ones drawn (more than about 35°), a foot of spray where a steep run ends
    step = 3
    for k in range(0, len(pts) - step, step):
        p0, p1 = pts[k], pts[k + step]
        hor = math.hypot(*(p1[:2] - p0[:2]))
        drop = p0[2] - p1[2]
        seg_len = math.hypot(hor, drop)
        if drop > 0.7 * hor and drop > 1.0:
            # (the sheet spreads as it falls)
            wk = width * (1.0 + min(down / 250.0, 1.0) * 0.8)
            lift = wk * 0.45
            segs.append((*p0[:2], p0[2] + lift, *p1[:2], p1[2] + lift, wk, down))
            run_drop += drop
        elif run_drop > 0.0:
            if run_drop > 12.0:
                feet.append((*p0[:2], p0[2] + width, width * 4.0))
            run_drop = 0.0
        down += seg_len
    if run_drop > 12.0:
        feet.append((*pts[-1][:2], pts[-1][2] + width, width * 4.0))
    total = sum(s[2] - s[5] for s in segs)
    out = (np.array(segs, float).reshape(-1, 8), np.array(feet, float).reshape(-1, 4)) if total > 30.0 else (np.zeros((0, 8)), np.zeros((0, 4)))
    _FALLS[key] = out
    return out


class Waterfalls:
    """The falls of the lakes within `reach` m of the camera."""

    def __init__(self, world, *, reach: float = 9000.0, haze: float = 6000.0) -> None:
        self.world, self.device = world, world.device
        self.reach, self.haze = reach, haze
        self.time = 0.0
        self._set = None  # (centre, segments, feet) in m of the land

    def _gather(self, centre) -> None:
        cfg = self.world.config
        segs, feet = [], []
        for lake in lakes_over(cfg, centre[0] - self.reach, centre[1] - self.reach, centre[0] + self.reach, centre[1] + self.reach):
            s, f = trace(cfg, lake)
            if len(s):
                segs.append(s)
                feet.append(f)
        S = np.concatenate(segs) if segs else np.zeros((0, 8))
        F = np.concatenate(feet) if feet else np.zeros((0, 4))
        # The nearest first (at most 64 pieces and 32 feet)
        d = np.hypot(S[:, 0] - centre[0], S[:, 1] - centre[1]) if len(S) else np.zeros(0)
        S = S[np.argsort(d)][:64]
        dF = np.hypot(F[:, 0] - centre[0], F[:, 1] - centre[1]) if len(F) else np.zeros(0)
        F = F[np.argsort(dF)][:32]
        self._set = (np.asarray(centre, float), S, F)

    def apply(self, rgb, dist, cam, light: dict, dt: float = 1.0 / 60.0):
        w = self.world
        cfg = w.config
        land = np.array([cfg.origin[0], cfg.origin[1], cfg.floor])
        eye = np.asarray(cam, float)[:3] + land
        if self._set is None or np.abs(eye[:2] - self._set[0]).max() > self.reach / 4:
            self._gather(eye[:2])
        _, S, F = self._set
        if len(S) == 0:
            return rgb
        self.time += dt
        segs = S.copy()
        segs[:, [0, 3]] -= land[0]
        segs[:, [1, 4]] -= land[1]
        segs[:, [2, 5]] -= land[2]
        feet = F.copy() if len(F) else np.zeros((1, 4))
        if len(F):
            feet[:, 0] -= land[0]
            feet[:, 1] -= land[1]
            feet[:, 2] -= land[2]
        prm = np.zeros(16, np.float32)
        prm[0:3], prm[3:6], prm[6:9] = light["dir"], light["irradiance"], light["down"]
        prm[9], prm[10], prm[11], prm[12] = self.time % 3600.0, len(S), len(F), self.haze
        r, g, b = rgb
        cam_gpu = upload_f32(np.asarray(cam, np.float32), device=self.device)
        return waterfalls(r, g, b, dist, upload_f32(segs.astype(np.float32), device=self.device),
                          upload_f32(feet.astype(np.float32), device=self.device), cam_gpu, prm, device=self.device)  # fmt: skip

    def shift(self, dx: float, dy: float, dz: float = 0.0) -> None:
        """Nothing to move: the falls are kept in the coordinates of the land."""
