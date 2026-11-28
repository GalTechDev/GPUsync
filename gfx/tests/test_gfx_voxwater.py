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
