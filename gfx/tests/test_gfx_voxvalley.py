"""Seas of cloud: a layer lying below its top, over the land, seen from above and drawn over what is behind it."""

import numpy as np

import gpusync.gfx as gfx
from gpusync.gfx.daycycle import DayCycle
from gpusync.gfx.kernels.k3d import upload_f32
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxvalley import ValleyClouds


def test_a_layer_of_cloud_seen_from_above():
    w = VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64, trees=False))
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    light = DayCycle(sky, hour=11.0).light()
    v = ValleyClouds(w, cells=64, cell=200.0)
    v.low = v.high = 400.0  # (a layer everywhere, its top at 400 m)
    # Looking down from 2 km over the land: the layer whitens the ground under it
    cam = sky.camera(np.array([3.2, 3.2, 2000.0 - w.config.floor]), 0.0, -60.0, 50.0)
    H, W = 32, 48
    dark = upload_f32(np.full((H, W), 0.02, np.float32))
    far = upload_f32(np.full((H, W), 1e30, np.float32))
    r, g, b = v.apply((dark, dark, dark), far, cam, light, amount=1.0)
    seen = g.numpy()
    assert seen.mean() > 0.1  # a white layer, lit by the sun
    # Nothing in front of the layer (the ground nearer than it): untouched
    near = upload_f32(np.full((H, W), 5.0, np.float32))
    r, g, b = v.apply((dark, dark, dark), near, cam, light, amount=1.0)
    assert np.allclose(g.numpy(), 0.02)
