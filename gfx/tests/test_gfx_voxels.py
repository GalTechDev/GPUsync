"""Micro-voxel world: generation, in-place edits, collisions probe and ray traversal."""

import numpy as np
import pytest

import gpusync.gfx as gfx
from gpusync.gfx.voxels import SOLID, VoxelConfig, VoxelWorld, picked


@pytest.fixture(scope="module")
def world():
    return VoxelWorld(VoxelConfig(nx=256, ny=256, nz=256, sea_level=3.0, base_height=5.0, hills=2.0, mountains=3.0, snow_line=11.0))


@pytest.fixture(scope="module")
def sky():
    atm = gfx.Atmosphere(gfx.AtmosphereConfig(nx=16, ny=16, nz=40, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    return gfx.CloudRenderer(atm, sun_elevation=35.0, sun_azimuth=140.0)


def test_generation_layers_and_storage(world):
    """Ground layers under the surface, stone deep down; only the bricks around the surface (and caves, trees) are
    stored; the biomes all come from the column map."""
    for x, y in ((20, 30), (100, 100), (200, 60)):
        col = world.probe((x, y, 0), (128, 1, 1))[:, 0, 0]
        top = np.flatnonzero(SOLID[col])
        assert len(top)
        surface = top[top <= world.heightmap[y, x] / 0.1 + 1][-1]
        assert col[surface] in (1, 3, 4, 5, 6, 9, 22, 23, 24, 38, 39, 40, 41, 47) and col[0] == 3  # forest floors, logs
    assert 0 < world.stored < world.bricks // 2
    assert set(np.unique(world.biome)) <= set(range(6))


def test_undo_redo_and_save_load(world, tmp_path):
    x, y = 6.0, 20.0
    z = world.height(x, y)
    world.edit_sphere([x, y, z], 0.5, 0)
    dug = world.height(x, y)
    assert dug < z - 0.3
    assert world.undo() and world.height(x, y) == pytest.approx(z)
    assert world.redo() and world.height(x, y) == pytest.approx(dug)
    world.save(tmp_path / "w.npz")
    other = VoxelWorld.load(tmp_path / "w.npz")
    assert other.height(x, y) == pytest.approx(dug)
    assert (other.probe((40, 40, 0), (60, 8, 8)) == world.probe((40, 40, 0), (60, 8, 8))).all()


def test_dig_and_build_in_place(world):
    x, y = 12.0, 12.0
    z = world.height(x, y)
    centre = np.array([x, y, z])
    world.edit_sphere(centre, 0.5, 0)
    block = world.probe(np.floor((centre - 0.5) / 0.1).astype(int), (10, 10, 10))
    assert not block[2:8, 2:8, 2:8].any()
    world.edit_sphere(centre + [0, 0, 2.0], 0.3, 8)  # in the air: new bricks are stored
    assert world.height(x, y) == pytest.approx(z + 2.3, abs=0.11)


def test_a_block_built_in_open_air_is_seen_at_once(sky):
    """The rays cross blocks of 64 voxels of air in one jump (the coarse level of the bricks): a block built in the
    middle of one is seen the next frame, and the image is the same as without the jump."""
    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=256, sea_level=3.0, base_height=5.0, hills=2.0, mountains=0.0, snow_line=11.0))
    top = float(w.heightmap.max())
    centre = np.array([12.8, 12.8, top + 12.0])
    cam = sky.camera(centre + np.array([-8.0, 0.0, 0.0]), 90.0, 0.0, 30.0)
    before = w.render(sky, cam, 32, 32, gi=False)[4].numpy()
    assert before[16, 16] > 1e29 or before[16, 16] > 20.0
    w.edit_sphere(centre, 0.6, 8)
    after = w.render(sky, cam, 32, 32, gi=False)[4].numpy()
    assert after[16, 16] == pytest.approx(7.4, abs=0.3)


def test_every_ray_looking_down_hits_the_ground(world, sky):
    """From many places and headings, a downward view is all ground: no ray lost in the brick walk (f32)."""
    rng = np.random.default_rng(3)
    for _ in range(25):
        eye = np.array([rng.uniform(7, 18), rng.uniform(7, 18), 0.0])
        # Above the ground (not the treetops: from 13 m up, rays at the edge of the view would leave this small world)
        eye[2] = float(world.heightmap[int(eye[1] / 0.1), int(eye[0] / 0.1)]) + rng.uniform(0.3, 3.0)
        cam = sky.camera(eye, rng.uniform(0, 360), rng.uniform(-89, -70), 60.0)
        r, g, b, cell, dist = world.render(sky, cam, 96, 64)
        cells = cell.numpy()
        assert (cells >= 0).all()
        assert np.isfinite(r.numpy()).all() and (dist.numpy() < 1e3).all()
    assert picked(-1) is None


def test_endless_land_is_the_same_wherever_generated_and_has_rivers():
    from dataclasses import replace

    cfg = VoxelConfig(nx=256, ny=256, nz=384, origin=(-1300.0, 2100.0))
    world = VoxelWorld(cfg)
    # The same piece of land, generated as part of a world placed 12.8 m further: same ground, same trees
    other = VoxelWorld(replace(cfg, origin=(-1300.0 + 12.8, 2100.0)))
    a = world.probe((128, 0, 0), (384, 256, 128))
    b = other.probe((0, 0, 0), (384, 256, 128))
    assert (a == b).mean() > 0.999
    # Rivers: somewhere in a large land, a channel whose water lies above its bed and below its banks
    big = VoxelWorld(VoxelConfig(nx=1024, ny=1024, nz=384, trees=False, origin=(-1392.0, 17868.8)))  # a river there
    level = big.river_level
    assert (level > 0).any()
    wet = level > 0
    assert (level[wet] > big.heightmap[wet]).mean() > 0.9
