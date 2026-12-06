"""Procedural cumulus: shape bounds and a finite image over the clear sky."""

import numpy as np

import gpusync.gfx as gfx
from gpusync.gfx.procedural import Cumulus, ProceduralClouds


def test_bubbles_stay_between_base_and_top():
    for kw in (dict(top=1600.0, radius=1600.0, growth=1.2), dict(top=4500.0, radius=1300.0, growth=2.2, shear=0.15)):
        c = Cumulus(base=800.0, **kw)
        b = c.bubbles()
        assert 3 <= len(b) <= 160
        assert (b[:, 2] + 0.8 * b[:, 3] <= c.top + 1e-3).all() and (b[:, 2] > c.base).all()
        assert np.array_equal(b, c.bubbles())  # same seed, same cloud


def test_cloud_is_drawn_over_the_sky():
    atm = gfx.Atmosphere(gfx.AtmosphereConfig(nx=16, ny=16, nz=40, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(atm, sun_elevation=40.0, sun_azimuth=160.0)
    pc = ProceduralClouds(sky)
    cam = sky.camera(np.array([2000.0, 2000.0, 20.0]), 45.0, 12.0)
    bg = sky.march(cam, 96, 54)
    out = pc.render(cam, bg, [Cumulus(x=6000.0, y=6000.0)])
    img, clear = (np.stack([c.numpy() for c in a], -1) for a in (out, bg))
    assert np.isfinite(img).all() and img.min() >= 0.0
    changed = np.abs(img - clear).sum(-1) > 0.05 * clear.sum(-1)
    assert 0.01 < changed.mean() < 0.6


def test_cloud_shadow_falls_down_sun_of_the_cloud():
    from gpusync.gfx.procedural import CloudShadow

    atm = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    pc = ProceduralClouds(gfx.CloudRenderer(atm))
    sun = np.array([0.6, 0.0, 0.8])
    shadow = CloudShadow(size=256, cell=40.0)
    shadow.update(sun, (0.0, 0.0, 0.0), 900.0, [(pc, [Cumulus(x=0.0, y=0.0, base=900.0, top=2200.0, radius=1000.0)])])
    tau, x0, y0, cell, plane = shadow.frame()
    t = tau.numpy()
    assert np.isfinite(t).all() and t.min() >= 0.0 and t.max() > 10.0
    # On the plane at its base, the cloud's body (above it) lies down-sun of the line toward the sun: about 0.75 m
    # per m of height (the sun 37° from the zenith)
    jj, ii = np.indices(t.shape)
    w = t / t.sum()
    cx = x0 + ((ii + 0.5) * cell * w).sum()
    cy = y0 + ((jj + 0.5) * cell * w).sum()
    assert abs(cy) < 150.0 and -700.0 < cx < -100.0
    assert t[0, 0] == 0.0 and t[-1, -1] == 0.0  # clear sky far from it
    # No cloud, or the sun down: no map
    shadow.update(sun, (0.0, 0.0, 0.0), 900.0, [(pc, [])])
    assert shadow.frame() is None
    shadow.update(np.array([0.6, 0.0, -0.1]), (0.0, 0.0, 0.0), 900.0, [(pc, [Cumulus()])])
    assert shadow.frame() is None


def test_voxels_darken_in_the_clouds_shadow():
    from gpusync.gfx.kernels.k3d import upload_f32
    from gpusync.gfx.voxels import VoxelConfig, VoxelWorld

    w = VoxelWorld(VoxelConfig(nx=128, ny=128, nz=64, sea_level=3.0, base_height=5.0, hills=2.0, mountains=3.0, snow_line=11.0))
    w.gi = None
    sky = gfx.CloudRenderer(gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False)))
    cam = sky.camera(np.array([6.4, 6.4, 12.0]), 30.0, -30.0, 60.0)
    clear = w.render(sky, cam, 48, 32)[1].numpy()
    # A thick cloud over the whole map: the sun goes, the sky's light stays
    w.cloud_shadow = (upload_f32(np.full((64, 64), 500.0, np.float32)), -1280.0, -1280.0, 40.0, 900.0)
    shade = w.render(sky, cam, 48, 32)[1].numpy()
    assert 0.03 * clear.mean() < shade.mean() < 0.8 * clear.mean()
    w.cloud_shadow = None
    assert np.allclose(w.render(sky, cam, 48, 32)[1].numpy(), clear)
