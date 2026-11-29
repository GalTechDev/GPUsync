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
    run(ph, 780)
    assert not ph.bodies, "it came to rest (a ball may roll a while: 12 s at most)"
    b = count(w, MI["brick"])
    # A rigid body: whole (rotated, so give or take the voxels its turn adds or drops), on the ground
    assert abs(int(b.sum()) - int(n)) < 0.15 * n
    z = np.nonzero(b)[0]
    assert abs(int(z.min()) - int(round(gz / 0.1))) <= 1, "rests on the ground"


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
    # (a voxel or two on the rim may be smothered against the ground: the fire spreads by chance)
    assert (blk == MI["planks"]).sum() <= 3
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


def test_rigid_body_topples_a_cut_pillar():
    w = flat()
    ph = VoxelPhysics(w)
    gz = w.height(4.8, 4.8)
    # A tall pillar with a heavy head on one side, then its foot cut: it falls over, it does not sink
    w.edit((4.8, 4.8, gz + 1.5), (0.15, 0.15, 1.5), MI["planks"], shape="box")
    w.edit((5.6, 4.8, gz + 3.0), (0.8, 0.2, 0.2), MI["planks"], shape="box")
    w.edit((4.8, 4.8, gz + 0.15), (0.3, 0.3, 0.12), 0, shape="box")
    for _ in range(40):
        ph.step(1 / 60)
        if ph.bodies:
            break
    assert ph.bodies, "the cut pillar left as a rigid body"
    run(ph, 600)
    blk = count(w, MI["planks"])
    z = np.nonzero(blk)[0]
    assert z.max() < int(gz / 0.1) + 22, "it fell over (3.3 m tall standing)"


def test_felled_tree_falls_whole_and_smoothly():
    """A tree cut at its foot leaves the world as one body, drawn as a free object while it falls (any angle), and
    rejoins the world with all its wood where it lies."""
    import numpy as np

    from gpusync.gfx.voxels import MATERIAL_INDEX as MI
    from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
    from gpusync.gfx.voxsim import VoxelPhysics

    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=256, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    gz = w.height(12.8, 12.8)
    w.edit((12.85, 12.85, gz + 3.5), (0.15, 0.15, 3.5), MI["beech bark"], shape="cylinder")
    w.edit((13.1, 12.85, gz + 7.5), (1.8, 1.8, 1.4), MI["beech leaves"], shape="sphere")
    bark = int((w.probe((0, 0, 0), (256, 256, 256)) == MI["beech bark"]).sum())
    phys = VoxelPhysics(w)
    w.edit((12.85, 12.85, gz + 0.5), (0.3, 0.3, 0.12), 0, shape="cylinder")
    phys.activate((12.85, 12.85, gz + 0.5), 1.0)
    for _ in range(50):
        w.time += 1 / 30
        phys.step(1 / 30)
    assert len(phys.bodies) == 1 and len(w.objects.bodies) == 1
    body = phys.bodies[0]
    tilt = np.degrees(np.arccos(np.clip(body.R[2, 2], -1.0, 1.0)))
    assert 30.0 < tilt < 100.0  # well on its way down, at an angle the grid could not hold
    # Not in the world while it falls: only the stump's wood is there
    lying = int((w.probe((0, 0, 0), (256, 256, 256)) == MI["beech bark"]).sum())
    assert lying < bark * 0.3
    phys.settle_all()
    assert not phys.bodies and not w.objects.bodies
    after = int((w.probe((0, 0, 0), (256, 256, 256)) == MI["beech bark"]).sum())
    assert after > bark * 0.8
