"""Half-resolution rendering rebuilt over time, and the far terrain around the voxel world."""

import numpy as np

import gpusync.gfx as gfx
from gpusync.gfx.upscale import TemporalUpscaler
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld


def setup():
    w = VoxelWorld(VoxelConfig(nx=256, ny=256, nz=128, sea_level=3.0, base_height=5.0, hills=2.0, mountains=3.0, snow_line=11.0))
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    return w, gfx.CloudRenderer(small)


def test_still_camera_converges_to_full_resolution():
    w, sky = setup()
    cam = sky.camera(np.array([12.8, 12.8, 9.0]), 30.0, -15.0, 70.0)
    ref = w.render(sky, cam, 64, 48)
    up = TemporalUpscaler()
    for _ in range(6):
        out = up.render(w, sky, cam, 64, 48)
    assert np.allclose(out[0].numpy(), ref[0].numpy(), rtol=1e-3, atol=1e-5)
    assert np.allclose(out[4].numpy(), ref[4].numpy(), rtol=1e-4)


def test_far_terrain_continues_the_world():
    w, sky = setup()
    # From above a corner, looking outward: the far terrain answers where there are no voxels
    cam = sky.camera(np.array([1.0, 1.0, 15.0]), 225.0, -20.0, 60.0)
    _, _, _, cell, dist = w.render(sky, cam, 32, 24)
    d, c = dist.numpy(), cell.numpy()
    lower = d[16:, :]
    assert (lower < 1e29).all(), "no hole to the sky below the horizon"
    assert (c[16:, :] < 0).mean() > 0.5, "mostly far terrain there"
