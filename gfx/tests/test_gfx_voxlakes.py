"""Mountain lakes: a pure function of the land, flat at their level, held by their banks."""

import numpy as np

from gpusync.gfx import voxlakes
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld


def test_lakes_are_the_same_wherever_asked_and_lie_flat():
    cfg = VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64), generate=False).config
    lakes = voxlakes.lakes_over(cfg, -20000.0, -20000.0, 20000.0, 20000.0)
    assert len(lakes) > 5
    voxlakes._CACHE.clear()
    cx, cy, r, level = lakes[0]
    again = voxlakes.lakes_over(cfg, cx - 10.0, cy - 10.0, cx + 10.0, cy + 10.0)
    assert any(abs(a[0] - cx) < 1e-6 and abs(a[1] - cy) < 1e-6 and abs(a[3] - level) <= 0.1 for a in again)
    # Dug into a map of the land: flat at the level within, the shore at or above it all round
    n, cell = 128, 4.0
    corner = (cx - n * cell / 2, cy - n * cell / 2)
    h = np.full((n, n), level - 30.0)  # land falling away everywhere: a moraine must hold it
    bm = np.zeros((n, n), np.int32)
    voxlakes.dig(cfg, h, corner, cell, bm, None, flat=True)
    yy, xx = np.mgrid[0:n, 0:n]
    near = np.hypot(corner[0] + (xx + 0.5) * cell - cx, corner[1] + (yy + 0.5) * cell - cy) < r * 1.7  # (this lake, not another)
    lake = (bm == voxlakes.BIOME) & near
    assert lake.sum() > 100 and np.allclose(h[lake], level)
    ring = np.zeros_like(lake)
    ring[1:-1, 1:-1] = ~lake[1:-1, 1:-1] & (lake[:-2, 1:-1] | lake[2:, 1:-1] | lake[1:-1, :-2] | lake[1:-1, 2:])
    assert (h[ring & near] >= level).all()
