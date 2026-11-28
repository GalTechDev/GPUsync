"""Light of the voxel world: glow of a lamp, sky light under a roof, glass lets the view through, height fog."""

import numpy as np

from gpusync.gfx.voxels import MATERIAL_INDEX as MI
from gpusync.gfx.voxels import VoxelConfig, VoxelWorld
from gpusync.gfx.voxlight import VoxelLight


def flat():
    return VoxelWorld(VoxelConfig(nx=128, ny=128, nz=64, trees=False, caves=0.0, sea_level=-10.0, base_height=2.0, hills=0.0, mountains=0.0))


def settle(light, pos, n=30):
    for _ in range(n):
        light.update(pos)


def cell(light, w, p):
    c = (np.asarray(p) / w.config.voxel / 4).astype(int) - light.origin
    return c[2], c[1], c[0]


def test_lamp_glow_fades_with_distance():
    w = flat()
    light = VoxelLight(w, size=32)
    gz = w.height(6.4, 6.4)
    w.edit_sphere((6.4, 6.4, gz + 0.3), 0.25, MI["lamp"])
    settle(light, (6.4, 6.4))
    lr = light.planes[0].numpy()
    near = lr[cell(light, w, (6.4 + 0.8, 6.4, gz + 0.3))]
    far = lr[cell(light, w, (6.4 + 3.2, 6.4, gz + 0.3))]
    assert near > 0.0 and far < near * 0.5


def test_sky_light_dark_under_a_roof():
    w = flat()
    light = VoxelLight(w, size=32)
    gz = w.height(6.4, 6.4)
    # A slab 4 × 4 m, 1.5 m above the ground
    for x in np.arange(4.4, 8.4, 0.3):
        for y in np.arange(4.4, 8.4, 0.3):
            w.edit_sphere((x, y, gz + 1.6), 0.2, MI["stone"])
    settle(light, (6.4, 6.4))
    ls = light.planes[3].numpy()
    under = ls[cell(light, w, (6.4, 6.4, gz + 0.5))]
    open_ = ls[cell(light, w, (1.0, 1.0, gz + 0.5))]
    assert open_ > 0.9 and under < 0.5


def test_glass_is_seen_through():
    import gpusync.gfx as gfx

    w = flat()
    gz = w.height(6.4, 6.4)
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    cam = sky.camera(np.array([6.4, 3.0, gz + 0.5]), 0.0, 0.0, 30.0)
    _, _, _, _, before = w.render(sky, cam, 32, 24)
    for x in np.arange(5.0, 8.0, 0.15):
        for z in np.arange(0.1, 1.2, 0.15):
            w.edit_sphere((x, 5.0, gz + z), 0.12, MI["glass"])
    r, g, b, _, after = w.render(sky, cam, 32, 24)
    # The distance behind the pane is the same: the view goes through
    assert abs(after.numpy()[12, 16] - before.numpy()[12, 16]) < 0.5


def test_fog_thickens_with_distance():
    from gpusync.gfx.fog import HeightFog

    h, wd = 8, 8
    zero = np.zeros((h, wd), np.float32)
    dist = np.full((h, wd), 10.0, np.float32)
    dist[:, 4:] = 200.0
    cam = np.zeros(16, np.float32)
    cam[2], cam[3], cam[6], cam[11], cam[12] = 1.0, 1.0, 1.0, 1.0, 0.1
    cam[4], cam[7], cam[9] = 0.0, 0.0, 0.0
    cam[8], cam[10] = 0.0, 0.0
    light = {"down": np.ones(3) * 0.1, "irradiance": np.ones(3), "dir": np.array([0.0, 0.0, 1.0])}
    r, g, b = HeightFog(0.05, base=0.0, height=5.0).apply((zero, zero, zero), dist, cam, light)
    out = r.numpy()
    assert 0.0 < out[4, 1] < out[4, 6]


def test_volumetric_fog_is_darker_in_shadow():
    import gpusync.gfx as gfx
    from gpusync.gfx.daycycle import DayCycle
    from gpusync.gfx.volfog import VolumetricFog

    w = flat()
    gz = w.height(6.4, 6.4)
    # A roof 4 m wide, 2.5 m up: the air under it gets no sun
    w.edit((6.4, 6.4, gz + 2.5), (2.0, 2.0, 0.1), MI["stone"], shape="box")
    small = gfx.Atmosphere(gfx.AtmosphereConfig(nx=8, ny=8, nz=20, dx=1000.0, dy=1000.0, dz=150.0, rain=False))
    sky = gfx.CloudRenderer(small)
    light = DayCycle(sky, hour=12.0).light()
    fog = VolumetricFog(w, density=0.05, base=gz, size=64, texel=0.2, steps=16)
    zero = np.zeros((32, 32), np.float32)
    cams = []
    for x in (6.4, 1.2):
        cam = sky.camera(np.array([x, 6.4, gz + 1.2]), 90.0, 0.0, 10.0)
        dist = np.full((32, 32), 1.5, np.float32)
        r, g, b = fog.apply((zero, zero, zero), dist, cam, light)
        cams.append(float(g.numpy().mean()))
    assert cams[0] < 0.7 * cams[1], "the fog under the roof is not lit by the sun"
