"""The detailed world and its ring seen together: where they mingle, a still image without dots or holes."""

import numpy as np
import pytest

import gpusync.gfx as gfx
from gpusync.gfx.procedural import sky_light
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxland import VoxelLandscape


@pytest.fixture(scope="module")
def scene():
    # A wood on land: the two worlds' trees differ in outline
    world = VoxelWorld(VoxelConfig(nx=512, ny=512, nz=384, sea_level=-30.0, base_height=12.0, hills=3.0, mountains=0.0, seed=5, caves=0.0))
    land = VoxelLandscape(world)
    sky = gfx.CloudRenderer(gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False)))
    sky_light(sky)
    return world, land, sky


def _distance(scene, yaw: float, pitch: float, up: float, at=(25.0, 25.0)) -> np.ndarray:
    world, land, sky = scene
    eye = np.array([*at, world.height(*at) + up])
    return land.render(sky, sky.camera(eye, yaw, pitch, 70.0), 320, 180)[4].numpy()


def test_the_worlds_mingle_without_dots(scene):
    land = scene[1]
    reach = float(land.size.min()) / 2 - land.streams[0].chunk * 8 * scene[0].config.voxel
    for yaw in (20.0, 140.0, 260.0):
        a, b = _distance(scene, yaw, -5.0, 3.0), _distance(scene, yaw, -5.0, 3.0)
        near = (a < reach * 1.5) | (b < reach * 1.5)
        assert near.any()
        assert np.array_equal(a[near], b[near]), "the same view twice: each pixel sees the same world"


def test_the_worlds_mingle_without_holes(scene):
    for yaw in range(0, 360, 45):
        for at in ((25.0, 25.0), (22.0, 29.0)):
            d = _distance(scene, float(yaw), -50.0, 12.0, at)
            assert (d < 1e4).all(), "the ground goes on from one world to the other"
