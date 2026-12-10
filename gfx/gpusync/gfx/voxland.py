"""A landscape of voxels: the detailed world where one plays, and around it a ring of coarser voxels generated from
the same land, then the far relief to the horizon; all of it streamed around the player through the endless land.

    land = VoxelLandscape(world)                # a ring of 40 cm voxels over 410 m, around the 10 cm world
    offset = land.follow(player_position)       # each frame: the worlds move with the player (move them by −offset)
    r, g, b, cell, dist = land.render(sky, cam, w, h, light=light)     # as `world.render`

The ring is a `VoxelWorld` of its own (voxels four times larger) kept with the detailed world in its middle; where
the detailed world lies, the ring's voxels above the lowest ground of the detailed world are not drawn (a hole that
follows it; below, seen through the sea from outside, instead of a void). Its sea is a plane at sea level. Its trees
and boulders are its own (coarser), its far relief takes over beyond it."""

from __future__ import annotations

import math
import time

import numpy as np

from .kernels.kvoxel import vox_merge
from .voxels import VoxelWorld
from .voxstream import Streamer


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
        # Tall enough for the mountains around (3.2 km at 40 cm above its floor, which follows the player up and down: no summit cut flat at its top), streamed up and down
        # with the detailed world; the far relief answers above it
        nz = max(int(np.ceil(cfg.nz * cfg.voxel / vs / 8)) * 8, int(np.ceil(3200.0 / vs / 8)) * 8 if scale >= 4 else 8)
        from dataclasses import replace

        # Simple trees (drawn by the fill kernel): from 50 m away, at 40 cm, grown branches would not show
        # Its floor: well below the detailed world's (valleys seen from the heights), on its grid of bricks
        floor = np.floor((cfg.floor - 200.0) / (8 * vs)) * (8 * vs)
        rcfg = replace(cfg, nx=int(n[0]), ny=int(n[1]), nz=nz, voxel=vs, origin=tuple(origin), erosion=0, rivers=0,
                       caves=0.0, headroom=0.05, old_trees=True, floor=float(floor))  # fmt: skip
        self.ring = VoxelWorld(rcfg, device=self.device)
        self.ring.sway = False  # its plants stand still (they are far)
        self.size = size
        self.streams = (Streamer(world), Streamer(self.ring, height=200.0 / (nz * vs)))
        self.spent = 0.0  # time spent on the pieces ahead this frame (s)
        self._turn = False
        self._frame()
        world.far_enabled = False
        world.landscape = self

    def _frame(self) -> None:
        """Where the detailed world sits in the ring (after either moved), and the floor of its hole there."""
        w = self.world
        self.shift = np.array([*(np.array(w.config.origin) - np.array(self.ring.config.origin)),
                               w.config.floor - self.ring.config.floor])  # detailed → ring
        self.footprint = np.array([*(self.shift[:2]), *(self.shift[:2] + self.size)], np.float32)
        # (a metre below its lowest ground, so the ring's own ground does not show through; never above its floor:
        # where the ground lies below it, high in the air or over a deep valley, the ring draws it)
        self.ring.hole_floor = max(float(w.heightmap.min()) - 1.0, 0.0) + self.shift[2]
        self.ring.hole_top = float(w.config.nz * w.config.voxel) + self.shift[2]

    def follow(self, position, *, prefetch: bool = True) -> np.ndarray:
        """Keeps the player in the middle of the detailed world and the detailed world in the middle of the ring
        (moving them through the land). Returns the offset of the detailed world's frame (m): move the player and the
        camera by minus it. `prefetch`: works on the pieces ahead now too (False: `work` does, where it costs least)."""
        near, ring = self.streams
        w_h = self.world.config.nz * self.world.config.voxel
        self.spent = 0.0
        offset = near.follow(position, prefetch=False)
        if offset.any():
            self._frame()
        # The ring follows the middle of the detailed world (in its own frame); no move of the ring in the frame the
        # detailed world moved
        elif ring.follow(self.shift + np.array([*(self.size / 2), 0.45 * w_h]), prefetch=False).any():
            self._frame()
        if prefetch:
            self.work()
        return offset

    def work(self, budget: float | None = None, *, reads: bool = True) -> float:
        """Works on the pieces ahead of both worlds for `budget` seconds (None: what is left of this frame's, as the
        streamers ask it, since `follow`); `reads`: also the steps that launch or read back from the GPU
        (`Streamer.work`). Each has the first go every other call, the other what is left (neither waits on the
        other's long way through the land); with `reads`, each does one step at least (those of the GPU come only
        then). Returns the time spent (s)."""
        near, ring = self.streams
        t0 = time.perf_counter()
        if budget is None:
            # (the steps of the GPU are short: a millisecond for them at least)
            budget = max(max(near.hurry, ring.hurry) - self.spent, 0.001 if reads else 0.0)
        self._turn = not self._turn
        for s in (ring, near) if self._turn else (near, ring):
            s.work(budget - (time.perf_counter() - t0), reads=reads, least=reads)
        spent = time.perf_counter() - t0
        self.spent += spent
        return spent

    def ground(self, x: float, y: float) -> float | None:
        """Height (m) of the land at (x, y) of the detailed world's frame: the detailed world, the ring, then the far
        relief (with its woods), or None beyond them."""
        w, ring = self.world, self.ring
        vs = w.config.voxel
        i, j = int(math.floor(x / vs)), int(math.floor(y / vs))
        if 0 <= i < w.config.nx and 0 <= j < w.config.ny:
            return float(w.heightmap[j, i])
        rx, ry = x + self.shift[0], y + self.shift[1]
        rvs = ring.config.voxel
        i, j = int(math.floor(rx / rvs)), int(math.floor(ry / rvs))
        if 0 <= i < ring.config.nx and 0 <= j < ring.config.ny:
            return float(ring.heightmap[j, i]) - self.shift[2]
        far = ring.far_terrain()
        # (read back when the far relief is made again, not each frame its array takes the clouds' shadow beside it)
        key = id(ring._far_land[1])
        if getattr(self, "_far_key", None) != key:
            self._far_h, self._far_key = far[0].numpy()[..., 0], key
        # The fine map near (rows from 0), the coarse one beyond (rows after it)
        nf, nc = ring.FINE_CELLS, ring.FAR_CELLS
        for (x0, y0, cell), row, side in ((far[1], 0, nf), (far[2], nf, nc), (ring._far_vast, nf + nc, ring.VAST_CELLS)):
            i, j = int(math.floor((rx - x0) / cell)), int(math.floor((ry - y0) / cell))
            if 0 <= i < side and 0 <= j < side:
                return float(self._far_h[row + j, i]) + far[3] - self.shift[2]
        return None

    BAND = 9.6  # m: where the two worlds mingle, toward the edge of the detailed one
    RING_BAND = 32.0  # m: where the ring and the far relief mingle, along the edge of the ring

    def render(self, sky, cam, width: int, height: int, **kw) -> tuple:
        """Both worlds seen by the same camera (the ring without bounced light), merged by distance. Along the edge of
        the detailed world they mingle over `BAND` (each block of the land is one or the other's, still from frame to
        frame); along the ring's edge, the ring and the far relief over `RING_BAND`."""
        self._frame_no = getattr(self, "_frame_no", 0) + 1
        for w_ in (self.world, self.ring):
            w_.dither_frame = self._frame_no % 4096
        self.world.band, self.ring.hole_band = self.BAND, self.BAND
        # (around the eye, where the detailed world is sure to reach however far it has yet to move: the edge goes on
        # smoothly with the player instead of jumping with the world)
        reach = max(float(self.size.min()) / 2.0 - self.streams[0].chunk * 8 * self.world.config.voxel, self.BAND)
        self.world.band_reach, self.ring.band_reach, self.world.band_blocks = reach, reach, 1.0
        self.ring.band = self.RING_BAND if self.ring.far_enabled else 0.0
        r, g, b, cell, dist = self.world.render(sky, cam, width, height, **kw)
        rcam = np.array(cam, np.float32).copy()
        rcam[0:3] += self.shift
        kw2 = {k: v for k, v in kw.items() if k in ("light", "haze", "jitter")}
        self.ring.sea_footprint = self.footprint
        # The clouds' shadow, in the ring's frame
        csh = getattr(self.world, "cloud_shadow", None)
        self.ring.cloud_shadow = None if csh is None else (csh[0], csh[1] + self.shift[0], csh[2] + self.shift[1], csh[3], csh[4] + self.shift[2])
        # Its sea: the water layer's (drawn over both worlds), or a plane of its own if there is none
        self.ring.sea_plane = self.world.water is None
        # (the ring stops where the detailed world already met something: what it would find beyond is not kept)
        r2, g2, b2, _, dist2 = self.ring.render(sky, rcam, width, height, gi=False, limit=dist, **kw2)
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
