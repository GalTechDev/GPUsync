"""The underground: caverns deep down, crystals and glowing fungi on their walls, darkness away from the sky."""

import numpy as np

from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxlight import VoxelLight


def _deep():
    return VoxelWorld(VoxelConfig(nx=256, ny=256, nz=512, trees=False, sea_level=-10.0, base_height=45.0, hills=0.0,
                                  mountains=0.0, erosion=0, rivers=0, seed=3))  # fmt: skip


def test_caverns_and_their_walls():
    w = _deep()
    blk = w.probe((0, 0, 0), (300, 256, 256))  # 0 to 30 m, at least 15 m under the ground
    air = (blk[30:] == 0).mean()
    assert air > 0.03  # rooms, not only thin tunnels
    assert (blk == MI["crystal"]).sum() > 0 and (blk == MI["glowshroom"]).sum() > 0
    # The skin of the caves: floors of gravel and clay
    assert (blk == MI["gravel"]).sum() > 1000


def test_no_sky_deep_under_the_ground():
    w = _deep()
    light = VoxelLight(w, size=32, height=32)
    for _ in range(40):
        light.update(np.array([12.8, 12.8, 3.0]))
    sky = light.planes[3].numpy()
    # The window ends 12.8 m up, the ground is at 45 m: no sky comes down from above it
    assert sky.max() < 0.05
