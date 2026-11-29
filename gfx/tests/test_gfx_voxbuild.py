"""Structures: the starting chalet, built and placed on a platform."""

import numpy as np

from gpusync.gfx.voxbuild import chalet, place
from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld


def test_chalet_is_a_house_and_sits_on_the_ground():
    block, door = chalet()
    for name in ("cobblestone", "wood", "planks", "glass", "brick", "lamp"):
        assert (block == MI[name]).sum() > 0, name
    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=512, trees=False))  # (tall enough for the house on the ground there)
    origin = place(w, block, (12.8, 12.8))
    o = np.floor(origin / 0.1).astype(int)
    got = w.probe(o, block.shape)
    assert (got == block).mean() > 0.99  # written whole, its air too
    # The door's threshold is on the platform: walkable ground under it, air above
    d = o + door
    assert got[door[2] - 1, door[1], door[0]] != 0 and got[door[2] + 5, door[1], door[0]] == 0
