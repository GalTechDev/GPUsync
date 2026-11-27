"""Micro-voxel world: generation, in-place edits, collisions probe and ray traversal."""

import numpy as np
import pytest

import gpusync.gfx as gfx
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld, picked


@pytest.fixture(scope="module")
def world():
    return VoxelWorld(VoxelConfig(nx=256, ny=256, nz=128, base_height=5.0, relief=3.0, scale=10.0))


@pytest.fixture(scope="module")
def sky():
    atm = gfx.Atmosphere(gfx.AtmosphereConfig(nx=16, ny=16, nz=40, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    return gfx.CloudRenderer(atm, sun_elevation=35.0, sun_azimuth=140.0)


def test_generation_layers_and_storage(world):
    """Grass on top, dirt then stone below; only the bricks around the surface are stored."""
    col = world.probe((100, 100, 0), (128, 1, 1))[:, 0, 0]
    top = np.flatnonzero(col)[-1]
    assert col[top] == 1 and (col[top - 3 : top] == 2).all() and col[0] == 3 and not col[top + 1 :].any()
    assert 0 < world.stored < world.bricks // 2


def test_dig_and_build_in_place(world):
    x, y = 12.0, 12.0
    z = world.height(x, y)
    centre = np.array([x, y, z])
    world.edit_sphere(centre, 0.5, 0)
    block = world.probe(np.floor((centre - 0.5) / 0.1).astype(int), (10, 10, 10))
    assert not block[2:8, 2:8, 2:8].any()
    world.edit_sphere(centre + [0, 0, 2.0], 0.3, 8)  # in the air: new bricks are stored
    assert world.height(x, y) == pytest.approx(z + 2.3, abs=0.11)


def test_every_ray_looking_down_hits_the_ground(world, sky):
    """From many places and headings, a downward view is all ground: no ray lost in the brick walk (f32)."""
    rng = np.random.default_rng(3)
    for _ in range(25):
        eye = np.array([rng.uniform(7, 18), rng.uniform(7, 18), 0.0])
        eye[2] = world.height(*eye[:2]) + rng.uniform(0.3, 3.0)
        cam = sky.camera(eye, rng.uniform(0, 360), rng.uniform(-89, -70), 60.0)
        r, g, b, cell, dist = world.render(sky, cam, 96, 64)
        cells = cell.numpy()
        assert (cells >= 0).all()
        assert np.isfinite(r.numpy()).all() and (dist.numpy() < 1e3).all()
    assert picked(-1) is None
