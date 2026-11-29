"""Terraforming: raise, lower, smooth and flatten the ground, keeping its layers; undoable."""

import numpy as np
import pytest

from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxterra import terraform


def _world():
    w = VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    return w, w.height(3.2, 3.2)


def test_raise_makes_a_mound_with_grass_on_dirt():
    w, gz = _world()
    top_m = int(w.probe((32, 32, int(round(gz / 0.1)) - 1), (1, 1, 1))[0, 0, 0])
    n = terraform(w, (3.2, 3.2, gz), 1.5, "raise", strength=0.5)
    assert n > 0
    h = w.height(3.25, 3.25)
    assert abs(h - (gz + 0.5)) < 0.15
    # Highest at the middle, nothing changed at the rim
    assert w.height(3.85, 3.25) < h and abs(w.height(4.75, 3.25) - gz) < 0.05
    col = w.probe((32, 32, 0), (64, 1, 1))[:, 0, 0]
    k = int(round(h / 0.1))
    assert col[k - 1] == top_m and col[k - 2] == MI["dirt"]
    w.undo()
    assert abs(w.height(3.25, 3.25) - gz) < 0.05


def test_lower_and_flatten_and_smooth():
    w, gz = _world()
    terraform(w, (3.2, 3.2, gz), 1.5, "lower", strength=0.6)
    assert abs(w.height(3.25, 3.25) - (gz - 0.6)) < 0.15
    terraform(w, (3.2, 3.2, gz), 2.0, "smooth", strength=0.5)
    assert w.height(3.25, 3.25) > gz - 0.55
    terraform(w, (3.2, 3.2, gz), 2.0, "flatten", strength=0.5, level=gz)
    assert abs(w.height(3.25, 3.25) - gz) < 0.15


def test_unknown_kind():
    w, gz = _world()
    with pytest.raises(ValueError):
        terraform(w, (3.2, 3.2, gz), 1.0, "twist")
