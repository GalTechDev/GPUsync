"""Weather of the voxel world: regimes and seasons, snow cover, wet ground, rain into the water layer, the image."""

import numpy as np
import pytest

import gpusync.gfx as gfx
from gpusync.gfx.daycycle import DayCycle
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxwater import VoxelWater
from gpusync.gfx.voxweather import VoxelWeather


@pytest.fixture(scope="module")
def sky():
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    return gfx.CloudRenderer(small)


def world():
    return VoxelWorld(VoxelConfig(nx=128, ny=128, nz=64, trees=False, caves=0.0, sea_level=1.5, base_height=2.0, hills=0.6, mountains=0.0))


def test_snow_covers_the_tops_in_winter_and_melts_in_summer(sky):
    w = world()
    VoxelWater(w)
    cycle = DayCycle(sky, hour=12.0)
    wx = VoxelWeather(w, cycle, season="winter", regime="rain")
    wx.temperature, wx.rain = -5.0, 3.0
    for _ in range(200):
        wx.advance(0.5)
        wx.temperature = -5.0
    snow = wx.snow.numpy()
    dry = w.water.h.numpy() < 0.004
    assert snow[dry].mean() > 0.03
    wx.temperature, wx.rain = 15.0, 0.0
    wx.force("clear")
    for _ in range(400):
        wx.advance(1.0)
        wx.temperature = 15.0
    assert wx.snow.numpy().max() < snow.max()


def test_rain_wets_the_ground_and_fills_the_water(sky):
    w = world()
    water = VoxelWater(w)
    cycle = DayCycle(sky, hour=12.0)
    wx = VoxelWeather(w, cycle, season="summer", regime="storm")
    wx.rain = 18.0
    v0 = water.volume
    for _ in range(100):
        wx.advance(0.2)
        water.step(0.2)
    assert wx.wet.numpy().mean() > 0.3
    assert water.volume > v0


def test_regimes_follow_the_season(sky):
    w = world()
    cycle = DayCycle(sky, hour=12.0)
    wx = VoxelWeather(w, cycle, season="summer", seed=3)
    seen = set()
    for _ in range(400):
        wx.left = 0.0
        wx.advance(0.01)
        seen.add(wx.regime)
    assert {"clear", "fair"} <= seen
    assert wx.next_season() == "autumn"
    assert cycle.declination < 5.0


def test_overcast_image_is_greyer(sky):
    w = world()
    cycle = DayCycle(sky, hour=12.0)
    wx = VoxelWeather(w, cycle, regime="clear")
    cam = sky.camera(np.array([6.4, 6.4, 5.0]), 0.0, 20.0, 60.0)
    light = wx.light(cycle.light())
    r, g, b, _, dist = w.render(sky, cam, 32, 24, light=light)
    clear = np.stack([c.numpy() for c in wx.render((r, g, b), dist, cam, light)])
    wx.cover = 1.0
    light = wx.light(cycle.light())
    r, g, b, _, dist = w.render(sky, cam, 32, 24, light=light)
    grey = np.stack([c.numpy() for c in wx.render((r, g, b), dist, cam, light)])
    sat = lambda im: (im.max(0) - im.min(0)).mean() / im.mean()
    assert sat(grey) < sat(clear)
