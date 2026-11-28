"""A landscape of voxels: the detailed world where one plays, and around it a ring of coarser voxels generated from
the same noise, then the far relief to the horizon.

    land = VoxelLandscape(world)                # a ring of 40 cm voxels over 410 m, around the 10 cm world
    r, g, b, cell, dist = land.render(sky, cam, w, h, light=light)     # as `world.render`

The ring is a `VoxelWorld` of its own (voxels four times larger, its corner placed so that the detailed world sits in
its middle, sharing its slope across the land) with the footprint of the detailed world carved out; its sea is a plane
at sea level. Its trees and boulders are its own (coarser), its far relief takes over beyond it."""

from __future__ import annotations

import numpy as np

from .kernels.kvoxel import vox_carve, vox_merge
from .voxels import VoxelConfig, VoxelWorld


class VoxelLandscape:
    """The detailed `world` and its coarse ring (`scale` × its voxels, `extent` × its width)."""

    def __init__(self, world: VoxelWorld, *, scale: int = 4, extent: int = 4) -> None:
        self.world, self.device = world, world.device
        cfg = world.config
        size = np.array([cfg.nx, cfg.ny]) * cfg.voxel
        vs = cfg.voxel * scale
        n = (np.array([cfg.nx, cfg.ny]) * extent // scale) // 8 * 8
        ring_size = n * vs
        origin = (np.array(cfg.origin) + (size - ring_size) / 2.0) // (8 * vs) * (8 * vs)
        nz = max(int(np.ceil(cfg.nz * cfg.voxel / vs / 8)) * 8, 8)
        from dataclasses import replace

        rcfg = replace(cfg, nx=int(n[0]), ny=int(n[1]), nz=nz, voxel=vs, origin=tuple(origin), erosion=0, rivers=0,
                       caves=0.0, headroom=0.05, ramp=cfg.ramp or (cfg.nx * cfg.voxel, cfg.nx * cfg.voxel / 2 + cfg.origin[0],
                                                                   cfg.ny * cfg.voxel / 2 + cfg.origin[1]))  # fmt: skip
        self.ring = VoxelWorld(rcfg, device=self.device)
        # The detailed world's footprint in the ring's frame, carved out (in whole bricks)
        lo = (np.array(cfg.origin) - origin) / vs
        hi = lo + np.array([cfg.nx, cfg.ny]) * cfg.voxel / vs
        rect = np.array([int(np.floor(lo[0] / 8)), int(np.floor(lo[1] / 8)), int(np.ceil(hi[0] / 8)), int(np.ceil(hi[1] / 8))], np.int32)
        # Kept under it: the ring's bricks wholly 1 m or more below the lowest ground of the detailed world there (seen
        # through the sea from outside, instead of a void)
        k = int(round(scale))
        bw = 8 * k  # detailed columns per ring brick
        hm = world.heightmap
        ny_, nx_ = rect[3] - rect[1], rect[2] - rect[0]
        low = np.full((ny_, nx_), 0.0)
        for j in range(ny_):
            for i in range(nx_):
                y0, x0 = j * bw, i * bw
                low[j, i] = hm[y0 : y0 + bw, x0 : x0 + bw].min() if y0 < hm.shape[0] and x0 < hm.shape[1] else 0.0
        floor = np.floor((low - 1.0) / (8 * vs)).astype(np.int32)
        self.ring.index = vox_carve(np.zeros(self.ring.bricks, np.int32), self.ring.dims, rect, floor, out=self.ring.index, device=self.device)
        self.shift = np.array([*(np.array(cfg.origin) - origin), 0.0])  # detailed frame → ring frame
        self.footprint = np.array([*(self.shift[:2]), *(self.shift[:2] + size)], np.float32)
        world.far_enabled = False
        world.landscape = self

    def render(self, sky, cam, width: int, height: int, **kw) -> tuple:
        """Both worlds seen by the same camera (the ring without bounced light), merged by distance."""
        r, g, b, cell, dist = self.world.render(sky, cam, width, height, **kw)
        rcam = np.array(cam, np.float32).copy()
        rcam[0:3] += self.shift
        kw2 = {k: v for k, v in kw.items() if k in ("light", "haze", "jitter")}
        self.ring.sea_footprint = self.footprint
        r2, g2, b2, _, dist2 = self.ring.render(sky, rcam, width, height, gi=False, **kw2)
        return vox_merge(r, g, b, cell, dist, r2, g2, b2, dist2, device=self.device)

    def probe(self, origin, shape) -> np.ndarray:
        """Materials of a block of voxels `(z, y, x)` from voxel `origin`, in the detailed world's voxels: the detailed
        world inside its footprint, the ring's (coarser) voxels outside it. For collisions beyond the edge."""
        w = self.world
        block = w.probe(origin, shape)
        o = np.asarray(origin)
        n = np.array([w.config.nx, w.config.ny])
        zz, yy, xx = np.indices(shape)
        gx, gy = xx + o[0], yy + o[1]
        out = (gx < 0) | (gy < 0) | (gx >= n[0]) | (gy >= n[1])
        if not out.any():
            return block
        vs, rvs = w.config.voxel, self.ring.config.voxel
        # Centres of the cells in the ring's voxels
        cx = np.floor(((gx + 0.5) * vs + self.shift[0]) / rvs).astype(int)
        cy = np.floor(((gy + 0.5) * vs + self.shift[1]) / rvs).astype(int)
        cz = np.floor(((zz + o[2] + 0.5) * vs) / rvs).astype(int)
        lo = np.array([cx[out].min(), cy[out].min(), cz[out].min()])
        hi = np.array([cx[out].max(), cy[out].max(), cz[out].max()]) + 1
        rb = self.ring.probe(lo, tuple((hi - lo)[::-1]))
        block = block.copy()
        block[out] = rb[cz[out] - lo[2], cy[out] - lo[1], cx[out] - lo[0]]
        return block
