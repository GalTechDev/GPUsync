"""Bounced light of the voxel world: shadows filled by the light around, a closed room lit only by its door."""

import numpy as np

import gpusync.gfx as gfx
from gpusync.gfx.daycycle import DayCycle
from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxgi import VoxelGI
from gpusync.gfx.voxlight import VoxelLight


def setup():
    w = VoxelWorld(VoxelConfig(nx=128, ny=128, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0, mountains=0.0))
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    return w, sky, DayCycle(sky, hour=13.0)


def lum(img):
    r, g, b = (c.numpy() for c in img[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def test_closed_room_is_dark_open_ground_is_not():
    w, sky, cycle = setup()
    gz = w.height(6.4, 6.4)
    # A closed box of stone, the camera inside
    w.edit((6.4, 6.4, gz + 1.5), (2.0, 2.0, 1.5), MI["stone"], shape="box")
    w.edit((6.4, 6.4, gz + 1.5), (1.8, 1.8, 1.3), 0, shape="box")
    VoxelGI(w, frames=8)
    vol = VoxelLight(w, size=32)
    for _ in range(40):
        vol.update((6.4, 6.4))
    light = cycle.light()
    inside = sky.camera(np.array([6.4, 6.4, gz + 1.0]), 0.0, -30.0, 60.0)
    outside = sky.camera(np.array([2.0, 2.0, gz + 1.0]), 180.0, -30.0, 60.0)
    for _ in range(8):
        a = w.render(sky, inside, 32, 24, light=light)
    w.gi.reset()
    for _ in range(8):
        b = w.render(sky, outside, 32, 24, light=light)
    assert lum(a).mean() < 0.05 * lum(b).mean(), "no sky light leaks into a closed room"


def test_bounce_lights_a_shadow():
    w, sky, cycle = setup()
    gz = w.height(6.4, 6.4)
    # A roof 1 m up: under it no sun; with bounced light, the ground there still gets the light of the sunlit ground
    w.edit((6.4, 6.4, gz + 1.0), (1.5, 1.5, 0.05), MI["stone"], shape="box")
    light = cycle.light()
    cam = sky.camera(np.array([6.4, 3.5, gz + 0.5]), 0.0, -10.0, 40.0)
    plain = lum(w.render(sky, cam, 32, 24, light=light, gi=False))
    VoxelGI(w, frames=16)
    for _ in range(16):
        bounced = lum(w.render(sky, cam, 32, 24, light=light))
    assert np.isfinite(bounced).all() and bounced.mean() > 0.0
    assert abs(bounced.mean() - plain.mean()) < 0.6 * plain.mean(), "same overall level as the plain ambient light"
