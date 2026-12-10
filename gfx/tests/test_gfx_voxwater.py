"""Water of the voxel world: lakes at generation, flow into a dug trench, conservation, pouring, saving."""

import numpy as np
import pytest

from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxwater import VoxelWater

CFG = VoxelConfig(nx=256, ny=256, nz=192, sea_level=4.0, base_height=5.0, hills=2.0, mountains=3.0, snow_line=11.0, seed=3, rivers=0,
                  river_size=0.0, origin=(-632.0, 4632.0))  # a shore: lakes and land (the endless land at that spot)


@pytest.fixture(scope="module")
def world():
    return VoxelWorld(CFG)


def flat_world(level_voxels: int = 20) -> VoxelWorld:
    """A world of stone up to `level_voxels`, with a basin dug in it by the test."""
    w = VoxelWorld(VoxelConfig(nx=64, ny=64, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0,
                               mountains=0.0), generate=True)  # fmt: skip
    return w


def test_lakes_filled_to_sea_level(world):
    water = VoxelWater(world)
    h = water.h.numpy()
    g = water.ground.numpy()
    wet = h > 0.01
    assert wet.any()
    # The surface of every wet cell is the sea level; no water above dry ground higher than it
    assert np.allclose((g + h)[wet], CFG.sea_level, atol=1e-4)
    assert (h[g >= CFG.sea_level] == 0).all()


def test_volume_conserved_and_trench_fills():
    w = flat_world()
    water = VoxelWater(w, fill=False)
    g0 = water.ground.numpy()
    top = float(g0[32, 32])
    # A basin 2 m wide, and a separate trench 1.5 m away, linked later
    for y in np.arange(1.0, 3.0, 0.3):
        w.edit_sphere((2.0, y, top - 0.2), 0.5, 0)
    depth = np.zeros(water.shape, np.float32)
    g1 = water.ground.numpy()
    basin = g1 < top - 0.05
    assert basin.any(), "the edit lowered the ground under the water"
    depth[basin] = (top - g1[basin]) * 0.9
    from gpusync.gfx.kernels.k3d import upload_f32

    water.h = upload_f32(depth)
    v0 = water.volume
    for _ in range(120):
        water.step(1 / 60)
    assert abs(water.volume - v0) < 1e-3 * v0
    # Dig a channel from the basin toward +x: the water spreads into it
    for x in np.arange(2.0, 4.5, 0.3):
        w.edit_sphere((x, 2.0, top - 0.2), 0.5, 0)
    for _ in range(300):
        water.step(1 / 60)
    h = water.h.numpy()
    assert h[20, 40] > 0.02, "the channel took water from the basin"
    assert abs(water.volume - v0) < 1e-3 * v0


def test_pour_adds_its_volume_and_save_load(tmp_path, world):
    water = world.water or VoxelWater(world)
    v0 = water.volume
    sx, sy = world.size[0] / 2, world.size[1] / 2
    for _ in range(60):
        water.pour((sx, sy, 20.0), (0.0, 0.0, -1.0), 1 / 60, rate=0.3)
        water.step(1 / 60)
    for _ in range(300):
        water.step(1 / 60)
    assert abs(water.volume - v0 - 0.3) < 0.01
    path = tmp_path / "w.npz"
    world.save(path)
    back = VoxelWorld.load(path)
    assert back.water is not None
    assert abs(back.water.volume - water.volume) < 0.01 * max(water.volume, 1.0)


def test_render_shows_water(world):
    import gpusync.gfx as gfx
    from gpusync.gfx.procedural import sky_light

    water = world.water or VoxelWater(world)
    h = water.h.numpy()
    j, i = np.unravel_index(np.argmax(h), h.shape)
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    sky_light(sky)
    # Looking straight down from 3 m above the deepest point
    eye = np.array([i * CFG.voxel, j * CFG.voxel, CFG.sea_level + 3.0])
    cam = sky.camera(eye, 0.0, -89.0, 40.0)
    r, g, b, cell, dist = world.render(sky, cam, 64, 48)
    r2, g2, b2, d2 = water.render((r, g, b), dist, sky, cam)
    centre = d2.numpy()[24, 32]
    assert abs(centre - 3.0) < 0.2, "the first thing seen is the surface, 3 m below"
    assert dist.numpy()[24, 32] > centre


def test_water_enters_a_tunnel_open_to_it():
    w = VoxelWorld(VoxelConfig(nx=128, ny=64, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    water = VoxelWater(w, fill=False)
    top = float(water.ground.numpy()[32, 64])
    # A pool dug in the open (x 1-4 m), then a tunnel from it into the ground (x 4-10 m), roofed by 40 cm of soil
    w.edit((2.5, 3.2, top - 0.75), (1.5, 1.0, 0.75), 0, shape="box")
    w.edit((7.0, 3.2, top - 1.05), (3.0, 0.5, 0.45), 0, shape="box")
    from gpusync.gfx.kernels.k3d import upload_f32

    h = water.h.numpy()
    g = water.ground.numpy()
    pool = (np.arange(128)[None, :] * 0.1 < 4.0) & (g < top - 1.0)
    h[pool] = (top - 0.4) - g[pool]
    water.h = upload_f32(h.astype(np.float32))
    for _ in range(1200):
        water.step(1 / 60)
    h = water.h.numpy()
    assert h[32, 60] > 0.05, "the water reached 2 m into the tunnel, under its roof"


def _land(voxels: int = 64) -> tuple:
    """A flat world of stone without caves, its empty layer of water, and the height of its ground (m)."""
    w = VoxelWorld(VoxelConfig(nx=128, ny=64, nz=voxels, trees=False, caves=0.0, sea_level=-10.0, base_height=4.0, hills=0.0,
                               mountains=0.0, erosion=0, rivers=0))  # fmt: skip
    water = VoxelWater(w, fill=False)
    return w, water, float(water.ground.numpy()[32, 64])


def _fill(water, where, level: float) -> None:
    from gpusync.gfx.kernels.k3d import upload_f32

    h, g = water.h.numpy().copy(), water.ground.numpy()
    h[where] = np.maximum(level - g[where], 0.0)
    water.h = upload_f32(h.astype(np.float32))


def test_a_lake_keeps_its_bed_over_a_cave():
    w, water, top = _land()
    # A lake with a deep end (x 1-4 m, 2 m) and a shallow one (x 4-10 m, 0.8 m); under the bed of the shallow end,
    # a cave that opens in the wall of the deep end
    w.edit((2.5, 3.2, top - 1.0), (1.5, 2.0, 1.0), 0, shape="box")
    w.edit((7.0, 3.2, top - 0.4), (3.0, 2.0, 0.4), 0, shape="box")
    bed = water.ground.numpy().copy()
    w.edit((6.8, 3.2, top - 1.6), (3.0, 1.5, 0.4), 0, shape="box")
    assert np.allclose(water.ground.numpy(), bed), "a cave dug under the dry bed leaves it"
    _fill(water, bed < top - 0.05, top - 0.2)
    v0 = water.volume
    for _ in range(300):
        water.step(1 / 60)
    assert np.allclose(water.ground.numpy(), bed), "the bed stays the bed"
    h = water.h.numpy()
    assert np.allclose((bed + h)[h > 0.01], top - 0.2, atol=0.01), "the lake is at rest at its level"
    assert abs(water.volume - v0) < 1e-3 * v0
    # Blocks piled on the bed raise it; the water over them keeps its level
    w.edit((7.0, 3.2, top - 0.7), (0.5, 0.5, 0.2), 3, shape="box")
    assert water.ground.numpy()[32, 70] > bed[32, 70] + 0.2
    for _ in range(120):
        water.step(1 / 60)
    s = (water.ground.numpy() + water.h.numpy())[water.h.numpy() > 0.01]
    assert s.max() < top, "no column of water above the lake"


def test_a_full_tunnel_does_not_rise_through_its_roof():
    w, water, top = _land()
    # Low ground on the right (x > 6 m, 1.5 m down), and a tunnel from the pool on the left that ends under it
    w.edit((9.5, 3.2, top), (3.5, 4.0, 1.5), 0, shape="box")
    w.edit((2.0, 3.2, top - 1.5), (1.0, 2.5, 1.5), 0, shape="box")
    w.edit((5.5, 3.2, top - 2.7), (3.0, 0.4, 0.3), 0, shape="box")
    g = water.ground.numpy()
    _fill(water, (np.arange(128)[None, :] * 0.1 < 3.1) & (g < top - 1.0), top - 0.2)
    for _ in range(900):
        water.step(1 / 60)
    h, g, srf = water.h.numpy(), water.ground.numpy(), water.surface.numpy()
    assert h[32, 75] > 0.5, "the tunnel filled, under pressure"
    assert srf[32, 75] < top - 2.0, "its surface is drawn under its roof"
    low = (np.arange(128)[None, :] * 0.1 > 6.2) & (g > top - 1.8)
    assert low.any() and h[low].max() < 0.01, "no water through the rock onto the low ground"


def test_an_old_save_with_a_sunken_lake_is_mended(tmp_path, world):
    from gpusync.gfx.kernels.k3d import upload_f32

    water = VoxelWater(world)
    h0, g0 = water.h.numpy().copy(), water.ground.numpy().copy()
    # As the old worlds were saved: part of the bed sunk into the caves, its water with it
    sunk = (h0 > 0.02) & (np.arange(h0.shape[1])[None, :] % 2 == 0)
    assert sunk.sum() > 100
    water.ground, water.h = upload_f32(np.where(sunk, 0.0, g0).astype(np.float32)), upload_f32(np.where(sunk, 0.3, h0).astype(np.float32))
    path = tmp_path / "w.npz"
    world.save(path)
    with np.load(path) as d:
        np.savez(tmp_path / "old.npz", **{k: d[k] for k in d.files if k != "water_version"})
    back = VoxelWorld.load(tmp_path / "old.npz").water
    assert np.allclose(back.ground.numpy(), g0, atol=1e-3) and np.allclose(back.h.numpy(), h0, atol=1e-3)
    assert not np.allclose(VoxelWorld.load(path).water.h.numpy(), h0, atol=1e-3), "a world saved since is left as it is"
    VoxelWater(world)
