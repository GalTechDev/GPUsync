"""Physics of the voxels: sand piles at its repose angle, unsupported blocks fall, fire burns out, explosions."""

import numpy as np
import pytest

from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxsim import VoxelPhysics


def flat(n=96):
    return VoxelWorld(VoxelConfig(nx=n, ny=n, nz=n, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0, mountains=0.0))


def count(w, m, n=96):
    return w.probe((0, 0, 0), (n, n, n)) == m


def run(ph, frames):
    for _ in range(frames):
        ph.step(1 / 60)


def test_sand_falls_and_spreads_to_a_cone():
    w = flat()
    ph = VoxelPhysics(w)
    gz = w.height(4.8, 4.8)
    for k in range(6):
        w.edit_sphere((4.8, 4.8, gz + 0.6 + k * 0.5), 0.5, MI["sand"])
    before = count(w, MI["sand"]).sum()
    run(ph, 400)
    sand = count(w, MI["sand"])
    assert sand.sum() == before, "no grain lost or created"
    heights = sand.sum(0)
    # About 45°: a cone of height H spreads over a radius of about H
    assert heights.max() <= 16
    assert (heights > 0).sum() > 300


def test_floating_block_falls_whole_and_lands():
    w = flat()
    ph = VoxelPhysics(w)
    gz = w.height(3.2, 3.2)
    w.edit_sphere((3.2, 3.2, gz + 2.0), 0.4, MI["brick"])
    n = count(w, MI["brick"]).sum()
    run(ph, 90)
    b = count(w, MI["brick"])
    assert b.sum() == n
    z = np.nonzero(b)[0]
    assert z.min() == int(round(gz / 0.1)), "rests on the ground"


def test_supported_overhang_stays():
    w = flat()
    ph = VoxelPhysics(w)
    gz = w.height(3.2, 3.2)
    # A pillar and a short stone arm out of it: within the span of stone
    for k in range(10):
        w.edit_sphere((3.2, 3.2, gz + 0.15 + k * 0.1), 0.2, MI["stone"])
    for k in range(10):
        w.edit_sphere((3.2 + k * 0.1, 3.2, gz + 1.0), 0.15, MI["brick"])
    n = count(w, MI["brick"]).sum()
    run(ph, 90)
    b = count(w, MI["brick"])
    assert b.sum() == n
    assert np.nonzero(b)[0].min() >= int(gz / 0.1) + 8, "the arm still holds"


def test_fire_burns_wood_to_charcoal():
    w = flat()
    ph = VoxelPhysics(w)
    ph.burn_time, ph.spread_time = 0.5, 0.1
    gz = w.height(3.2, 3.2)
    w.edit_sphere((3.2, 3.2, gz + 0.3), 0.3, MI["planks"])
    from gpusync.gfx.voxwater import VoxelWater

    VoxelWater(w, fill=False)
    ph.ignite((3.2, 3.2, gz + 0.3), 0.1)
    run(ph, 240)
    blk = w.probe((0, 0, 0), (96, 96, 96))
    assert (blk == MI["planks"]).sum() == 0
    assert (blk == MI["burning wood"]).sum() == 0
    assert (blk == MI["charcoal"]).sum() > 0


def test_explosion_makes_a_crater():
    w = flat()
    from gpusync.gfx.voxwater import VoxelWater

    VoxelWater(w, fill=False)
    ph = VoxelPhysics(w)
    gz = w.height(4.8, 4.8)
    ph.explode((4.8, 4.8, gz), 1.0, seed=1)
    run(ph, 30)
    assert w.height(4.8, 4.8) < gz - 0.5
