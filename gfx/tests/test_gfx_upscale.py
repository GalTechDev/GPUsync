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
    # Four frames to sample every pixel, four more to know that nothing moved (the history is then taken whole); after
    # that each new sample is blended in: the image settles to the average of the frames (the sun's disc is
    # sampled anew each frame), near the full-resolution one
    for _ in range(8):
        out = up.render(w, sky, cam, 64, 48)
    a, b = out[0].numpy(), ref[0].numpy()
    assert np.abs(a - b).mean() < 0.0005 * b.mean() + 1e-6  # exact while nothing is blended yet
    for _ in range(12):
        out = up.render(w, sky, cam, 64, 48)
    a = out[0].numpy()
    assert np.abs(a - b).mean() < 0.02 * b.mean()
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


def test_coarse_ring_continues_the_detailed_world():
    from gpusync.gfx.voxland import VoxelLandscape

    w, sky = setup()
    land = VoxelLandscape(w, scale=4, extent=4)
    # The ring's ground just outside the detailed world matches its edge (same noise, same slope)
    vs = land.ring.config.voxel
    s = land.shift
    edge = w.heightmap[:, -1].mean()
    j0 = int((s[1] + 2.0) / vs)
    j1 = int((s[1] + w.size[1] - 2.0) / vs)
    i = int((s[0] + w.size[0] + 0.5) / vs)
    ring = land.ring.heightmap[j0:j1, i].mean() - s[2]  # (the ring's heights are above its own floor)
    assert abs(ring - edge) < 0.6
    # From inside, looking outward over the edge: the ring answers (no hole down to the void)
    cam = sky.camera(np.array([w.size[0] - 1.0, w.size[1] / 2, 12.0]), 90.0, -25.0, 50.0)
    r, g, b, cell, dist = land.render(sky, cam, 32, 24)
    assert (dist.numpy()[12:, :] < 1e29).all()
