"""Waterfalls: some lakes spill down steep ground; the fall goes down and is drawn over what is behind it."""

import numpy as np

from gpusync.gfx import voxfalls, voxlakes
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld


def test_some_lakes_have_falls_going_down():
    cfg = VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64), generate=False).config
    lakes = voxlakes.lakes_over(cfg, -20000.0, -20000.0, 20000.0, 20000.0)
    falls = [voxfalls.trace(cfg, lk) for lk in lakes]
    falls = [f for f in falls if len(f[0])]
    assert falls
    for segs, feet in falls:
        assert (segs[:, 2] >= segs[:, 5]).all()  # every piece goes down
        assert (segs[:, 2] - segs[:, 5]).sum() > 30.0
        assert (segs[:, 6] > 0).all()
